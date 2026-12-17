"""Validate complete queue replacements on private balances before publishing them."""

from collections import Counter
from math import isfinite

from ..data.state import MissingFacts
from .models import Action, ActionResult


def validate_queue(ctx, queue, seen):
    snapshot = ctx.snapshot
    stock = Counter({k: max(0, v - ctx.reserve.get(k, 0)) for k, v in snapshot.stock.items()})
    demands = {d.id: d for d in ctx.demands}
    ids = set()
    slots = set()
    used_slots = Counter()
    assigned = Counter()
    for a in queue:
        if not isinstance(a, Action) or not a.id or a.id in seen or a.id in ids:
            raise ValueError("invalid or reused action")
        if a.blocked or "requires_slot" in a.params:
            raise ValueError("blocked action cannot enter executable queue")
        ids.add(a.id)
        if a.behavior not in ("produce", "submit"):
            if a.shares or not a.module or not a.behavior:
                raise ValueError("unallocated business action required")
            continue
        p = a.params
        n = p["quantity"]
        item = p["item"]
        if type(n) is not int or n <= 0 or n != sum(s.quantity for s in a.shares):
            raise ValueError("quantity mismatch")
        if a.behavior == "produce":
            recipe = ctx.recipes.recipes[p["recipe"]]
            if (
                recipe.item != item
                or item in ctx.disabled
                or a.module not in recipe.buildings
                or a.module in snapshot.unavailable
            ):
                raise ValueError("forbidden recipe")
            if a.module not in snapshot.slots or (a.module, recipe.id) not in snapshot.capacity:
                raise MissingFacts("unknown capacity")
            if n > snapshot.capacity[a.module, recipe.id]:
                raise ValueError("invalid slot or capacity")
            if "instance" in p:
                instance = p["instance"]
                known_count = snapshot.buildings.get(a.module)
                if type(instance) is not int or instance < 0 or (known_count is not None and instance >= known_count):
                    raise ValueError("invalid building instance")
                prefix = f"{a.module}#{instance}:"
                used_slots[a.module, instance] += 1
                if used_slots[a.module, instance] > sum(s.startswith(prefix) for s in snapshot.slots[a.module]):
                    raise ValueError("invalid instance capacity")
                if "slot" in p and not p["slot"].startswith(prefix):
                    raise ValueError("slot belongs to another instance")
            if "slot" in p:
                slot = p["slot"]
                if slot in slots or slot not in snapshot.slots[a.module]:
                    raise ValueError("invalid slot or capacity")
                slots.add(slot)
            used_slots[a.module] += 1
            if used_slots[a.module] > len(snapshot.slots[a.module]):
                raise ValueError("invalid slot or capacity")
            costs = recipe.costs(n)
        else:
            if a.module != "orders" or len(a.shares) != 1:
                raise ValueError("invalid order")
            costs = {item: n}
        for k, amount in costs.items():
            if k not in stock:
                raise MissingFacts(f"unknown input {k}")
            stock[k] -= amount
            if stock[k] < 0:
                raise ValueError("overdrawn stock")
        for s in a.shares:
            d = demands[s.demand]
            r = ctx.progress[d.id]
            if r["paused"] or type(s.quantity) is not int or s.quantity <= 0:
                raise ValueError("paused or invalid allocation")
            key = (d.id, s.path)
            assigned[key] += s.quantity
            limit = r["remaining"]
            if s.path:
                if not d.allow_kiln and a.module == "elemental_kiln":
                    raise ValueError("kiln conversion disabled for this request")
                if (
                    a.behavior != "produce"
                    or len(s.path) % 2
                    or not 0 < s.covered <= d.quantity
                    or type(s.target) is not int
                ):
                    raise ValueError("invalid derived allocation")
                parent = d.item
                maximum = s.covered
                for i, (rid, k) in enumerate(zip(s.path[::2], s.path[1::2], strict=True)):
                    if i == 0 and rid == "order" and d.scope == "order" and k == parent:
                        continue
                    edge = ctx.recipes.recipes[rid]
                    if edge.item != parent or k not in edge.inputs:
                        raise ValueError("invalid dependency")
                    maximum = (maximum + edge.output - 1) // edge.output * edge.inputs[k]
                    parent = k
                if parent != item or s.target > maximum:
                    raise ValueError("derived goal mismatch")
                done = next((v["completed"] for v in r["derived"] if tuple(v["path"]) == s.path), 0)
                limit = s.target - done
            elif (
                item != d.item
                or (d.scope == "order") != (a.behavior == "submit")
                or (d.scope == "order" and n != limit)
            ):
                raise ValueError("goal mismatch")
            if assigned[key] > limit:
                raise ValueError("overallocated goal")


def checked_result(action, result):
    expected = action.params.get("quantity", 1)
    if isinstance(result, ActionResult) and result.id == action.id and type(result.confirmed) is int:
        n = result.confirmed
        if (
            (result.status == "SUCCESS" and n == expected)
            or (result.status == "PARTIAL" and action.behavior == "produce" and 0 < n < expected)
            or (result.status in ("FAILED", "UNKNOWN") and n == 0)
        ):
            return result
    return ActionResult(action.id, "UNKNOWN", reason="unverified receipt")


def check_wait(change):
    if (
        not isfinite(change.check_interval)
        or change.check_interval <= 0
        or (change.timeout is not None and (not isfinite(change.timeout) or change.timeout <= 0))
    ):
        raise ValueError("invalid wait")
