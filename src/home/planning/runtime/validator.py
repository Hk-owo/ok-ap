"""Validate complete queue replacements on private balances before publishing them."""

from collections import Counter
from dataclasses import replace
from math import isfinite

from ..data.state import MissingFacts
from .models import Action, ActionResult


def validate_queue(ctx, queue, seen):
    snapshot = ctx.snapshot
    stock = Counter({k: max(0, v - ctx.reserve.get(k, 0)) for k, v in snapshot.stock.items()})
    demands = {d.id: d for d in ctx.demands}
    ids = set()
    free = {b: set(names) for b, names in snapshot.slots.items()}
    capacity = Counter(slot.partition(":")[0] for names in free.values() for slot in names)
    remaining = {b: len(names) for b, names in free.items()}
    queue = tuple(queue)
    for a in queue:
        if isinstance(a, Action) and a.behavior == "produce" and "slot" in a.params:
            slot = a.params["slot"]
            if slot not in free.get(a.module, ()):
                raise ValueError("invalid slot or capacity")
            free[a.module].remove(slot)
            capacity[slot.partition(":")[0]] -= 1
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
            remaining[a.module] -= 1
            if n > snapshot.capacity[a.module, recipe.id] or remaining[a.module] < 0:
                raise ValueError("invalid slot or capacity")
            if "instance" in p:
                instance = p["instance"]
                count = snapshot.buildings.get(a.module)
                if type(instance) is not int or instance < 0 or (count is not None and instance >= count):
                    raise ValueError("invalid building instance")
                prefix = f"{a.module}#{instance}"
                if "slot" in p:
                    if not p["slot"].startswith(prefix + ":"):
                        raise ValueError("slot belongs to another instance")
                else:
                    capacity[prefix] -= 1
                    if capacity[prefix] < 0:
                        raise ValueError("invalid instance capacity")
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
            unit_rate = result.unit_rate
            if unit_rate is not None and not (
                isinstance(unit_rate, tuple)
                and len(unit_rate) == 2
                and isinstance(unit_rate[0], str)
                and unit_rate[0]
                and type(unit_rate[1]) in (int, float)
                and isfinite(unit_rate[1])
                and unit_rate[1] > 0
            ):
                unit_rate = None
            slots = result.observed_free_slots
            if slots is not None and not (
                isinstance(slots, tuple)
                and len(slots) == 3
                and isinstance(slots[0], str)
                and slots[0]
                and type(slots[1]) is int
                and slots[1] >= 0
                and type(slots[2]) is int
                and slots[2] >= 0
            ):
                slots = None
            if unit_rate is not result.unit_rate or slots is not result.observed_free_slots:
                return replace(result, unit_rate=unit_rate, observed_free_slots=slots)
            return result
    return ActionResult(action.id, "UNKNOWN", reason="unverified receipt")


def check_wait(change):
    intervals = (change.check_interval,) if change.timeout is None else (change.check_interval, change.timeout)
    if not all(isfinite(n) and n > 0 for n in intervals):
        raise ValueError("invalid wait")
