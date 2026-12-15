"""Expand only feasible chains. Planned or confirmed production never credits inventory."""

from collections import Counter, defaultdict
from dataclasses import replace
from fractions import Fraction

from src.home.data.state import MissingFacts
from src.home.default_planner.production import Batch, Goal, solve
from src.home.planning.models import Action, QueueChange, Share


def ranked(d):
    return d.scope == "long_term", -d.priority, -Fraction(str(d.weight)) / d.quantity


class Expansion:
    def __init__(self, ctx, d):
        self.ctx = ctx
        self.d = d
        self.record = ctx.progress[d.id]
        self.history = {tuple(x["path"]): x for x in self.record["derived"]}

    def expand(self, item, n, stock, path=()):
        # Bound alternative enumeration independently of batch allocation.
        self.budget = 4096
        fallback = None
        for branch in self.branches(item, n, stock, path, ()):
            if not branch[2]:
                return branch
            if fallback is None or (any(j[2] for j in branch[1]) and not any(j[2] for j in fallback[1])):
                fallback = branch
        return fallback

    def branches(self, item, n, stock, path, ancestors):
        if item in ancestors or item in self.ctx.disabled:
            return
        snap = self.ctx.snapshot
        previous = self.history.get(path)
        covered = self.record["completed"] + self.amount
        target = n
        if previous:
            target = previous["target"]
            if covered > previous["covered"]:
                target += min(n, (covered - previous["covered"]) * self.factor(path))
            n = min(n, max(0, target - previous["completed"]))
            if not n:
                yield stock, [], True
                return
        for recipe in self.ctx.recipes.products.get(item, ()):
            if self.budget <= 0:
                return
            self.budget -= 1
            if n % recipe.output:
                continue
            buildings = [b for b in recipe.buildings if b not in snap.unavailable]
            if any(b not in snap.slots or (b, recipe.id) not in snap.capacity for b in buildings):
                raise MissingFacts(f"unknown building or capacity for {recipe.id}")
            buildings = [b for b in buildings if snap.capacity[b, recipe.id] >= recipe.output]
            if not buildings:
                continue
            trial = stock.copy()
            missing = []
            # Reserve all direct inputs before a nested recipe can take a sibling's share.
            for k, cost in recipe.costs(n).items():
                if k not in trial:
                    raise MissingFacts(f"unknown stock: {k}")
                used = min(trial[k], cost)
                trial[k] -= used
                if used < cost:
                    missing.append(((*path, recipe.id, k), cost - used))
            ready = not missing and any(snap.slots[b] for b in buildings)
            job = recipe, Share(self.d.id, n, path, target, covered), ready
            for left, children in self.combine(missing, trial, (*ancestors, item)):
                yield left, [*children, job], not ready

    def combine(self, missing, stock, ancestors):
        if not missing:
            yield stock, []
            return
        path, n = missing[0]
        for trial, jobs, _ in self.branches(path[-1], n, stock, path, ancestors):
            for remaining, siblings in self.combine(missing[1:], trial, ancestors):
                yield remaining, jobs + siblings

    def factor(self, path):
        scale = Fraction(1)
        for rid, k in zip(path[::2], path[1::2], strict=True):
            if rid == "order" and self.d.scope == "order":
                continue
            r = self.ctx.recipes.recipes[rid]
            scale *= Fraction(r.inputs[k], r.output)
        return max(1, scale.__ceil__())

    def attempt(self, n, stock):
        self.amount = n
        if self.d.scope != "order":
            return self.expand(self.d.item, n, stock)
        item = self.d.item
        if item not in stock:
            raise MissingFacts(f"unknown stock: {item}")
        trial = stock.copy()
        used = min(n, trial[item])
        trial[item] -= used
        if used == n:
            return trial, [], False
        branch = self.expand(item, n - used, trial, ("order", item))
        if branch:
            return branch[0], branch[1], True
        return None

    def feasible(self, stock):
        n = self.record["remaining"]
        result = self.attempt(n, stock)
        if result or self.d.scope == "order":
            return result
        # Search whole output units, without expanding a large target one unit at a time.
        best = 0
        for step in {r.output for r in self.ctx.recipes.products.get(self.d.item, ())}:
            lo, hi = 1, n // step
            while lo <= hi:
                mid = (lo + hi) // 2
                branch = self.attempt(mid * step, stock)
                if branch:
                    if mid * step > best:
                        result, best = branch, mid * step
                    lo = mid + 1
                else:
                    hi = mid - 1
        return result


def portions(shares, n):
    result = []
    for s in shares:
        if not n:
            break
        count = min(s.quantity, n)
        result.append(replace(s, quantity=count))
        n -= count
    if n:
        raise ValueError("not enough assigned shares")
    return tuple(result)


class DefaultPlanner:
    waiting = False

    def generate(self, context):
        snap = context.snapshot
        stock = Counter({k: max(0, n - context.reserve.get(k, 0)) for k, n in snap.stock.items()})
        ready = defaultdict(list)
        alternatives = defaultdict(list)
        direct = []
        self.solution = None
        self.waiting = False
        deferred = []
        tier_stock = stock.copy()
        protected = Counter(context.reserve)
        for d in sorted(context.demands, key=ranked):
            record = context.progress[d.id]
            if record["paused"] or not record["remaining"]:
                continue
            result = Expansion(context, d).feasible(stock)
            independent = Expansion(context, d).feasible(tier_stock)
            if independent and not independent[2]:
                result = independent
            if not result:
                continue
            left, jobs, blocked = result
            if blocked and d.scope != "long_term":
                self.waiting = True
            if blocked and d.scope == "order":
                deferred_order = Action(
                    "orders",
                    "submit",
                    {"item": d.item, "quantity": d.quantity, "requires_stock": {d.item: d.quantity}},
                    (Share(d.id, d.quantity),),
                )
            if not jobs and not blocked:
                direct.append(
                    Action("orders", "submit", {"item": d.item, "quantity": d.quantity}, (Share(d.id, d.quantity),))
                )
            # Direct production alternatives compete inside the solver. Keep
            # reservations for blocked chains and actual order deliveries.
            if blocked:
                held = stock - left
                for recipe, share, can_start in jobs:
                    if can_start:
                        held.subtract(recipe.costs(share.quantity))
                protected.update(+held)
                stock = left
                tier_stock = stock.copy()
            elif not jobs:
                stock[d.item] = max(0, stock[d.item] - d.quantity)
            else:
                for recipe, share, _ in jobs:
                    for k, n in recipe.costs(share.quantity).items():
                        stock[k] = max(0, stock[k] - n)
            for recipe, share, can_start in jobs:
                if can_start:
                    ready[recipe.id].append(share)
                    for alt in context.recipes.products[recipe.item]:
                        if alt.id == recipe.id or not alt.inputs.keys() <= snap.stock.keys():
                            continue
                        if any(
                            b not in snap.unavailable
                            and snap.slots.get(b)
                            and snap.capacity.get((b, alt.id), 0) >= alt.output
                            for b in alt.buildings
                        ):
                            alternatives[alt.id].append(share)
                else:
                    building = next(
                        b
                        for b in recipe.buildings
                        if b not in snap.unavailable and snap.capacity[b, recipe.id] >= recipe.output
                    )
                    cap = snap.capacity[building, recipe.id]
                    unit_limit = cap - cap % recipe.output
                    # One next batch is sufficient when no physical slot exists yet.
                    qty = min(share.quantity, unit_limit)
                    deferred.append(
                        Action(
                            building,
                            "produce",
                            {
                                "item": recipe.item,
                                "recipe": recipe.id,
                                "quantity": qty,
                                "requires_stock": recipe.costs(qty),
                                "requires_slot": True,
                            },
                            (replace(share, quantity=qty),),
                        )
                    )
            if blocked and d.scope == "order":
                deferred.append(deferred_order)
        for rid, shares in alternatives.items():
            ready[rid].extend(shares)
            ready[rid].sort(key=lambda s: ranked(next(d for d in context.demands if d.id == s.demand)))
        return self.allocate(replace(context, reserve=protected), ready, direct) + tuple(deferred)

    def allocate(self, ctx, ready, direct):
        goals = []
        batches = []
        source = {}
        details = {}
        demands = {d.id: d for d in ctx.demands}
        deliveries = {}
        for action in direct:
            d = demands[action.shares[0].demand]
            key = str(len(goals))
            goals.append(Goal(key, d.quantity, d.priority, d.weight, "order"))
            # A delivery consumes stock atomically and does not occupy a building.
            batch = Batch(
                f"order:{action.id}", "order:" + action.id, d.quantity, {d.item: d.quantity}, {key: d.quantity}
            )
            deliveries[id(batch)] = action
            batches.append(batch)
        derived_totals = Counter()
        goal_ids = {}
        for s in {s for group in ready.values() for s in group}:
            if s.path:
                derived_totals[s.demand] += s.target
        for rid, shares in ready.items():
            recipe = ctx.recipes.recipes[rid]
            keys = []
            for s in shares:
                if s in goal_ids:
                    keys.append(goal_ids[s])
                    continue
                d = demands[s.demand]
                key = str(len(goals))
                goal_ids[s] = key
                keys.append(key)
                source[key] = s
                goals.append(
                    Goal(
                        key,
                        s.quantity,
                        d.priority,
                        Fraction(str(d.weight)) * s.quantity / (derived_totals[s.demand] if s.path else d.quantity),
                        "long_term" if d.scope == "long_term" else "short_term",
                    )
                )
            for b in recipe.buildings:
                if (
                    b in ctx.snapshot.unavailable
                    or not ctx.snapshot.slots.get(b)
                    or (b, rid) not in ctx.snapshot.capacity
                ):
                    continue
                cap = ctx.snapshot.capacity[b, rid]
                limit = min(cap, sum(s.quantity for s in shares))
                for slot in ctx.snapshot.slots[b]:
                    for i in range(len(shares)):
                        # Include split points for a later slot after an earlier partial batch.
                        maximum = min(limit, sum(v.quantity for v in shares[i:])) // recipe.output
                        counts = (
                            range(1, maximum + 1)
                            if maximum <= 128
                            else sorted({1, maximum, *(maximum // k for k in range(2, 33))})
                        )
                        for count in counts:
                            n = count * recipe.output
                            spread = portions(shares[i:], n)
                            batch = Batch(
                                slot,
                                recipe.item,
                                cap,
                                recipe.costs(n),
                                {key: part.quantity for key, part in zip(keys[i:], spread, strict=False)},
                            )
                            batches.append(batch)
                            details[id(batch)] = (b, rid)
        if not batches:
            return ()
        self.solution = solve(goals, batches, ctx.snapshot.stock, reserve=ctx.reserve, disabled=ctx.disabled)
        actions = []
        for batch in self.solution.batches:
            if id(batch) in deliveries:
                actions.append(deliveries[id(batch)])
                continue
            building, rid = details[id(batch)]
            parts = tuple(replace(source[key], quantity=n) for key, n in batch.shares.items())
            actions.append(
                Action(
                    building,
                    "produce",
                    {"item": batch.item, "recipe": rid, "slot": batch.slot, "quantity": sum(batch.shares.values())},
                    parts,
                )
            )
        return tuple(actions)

    def detect_events(self, context):
        return []

    def on_event(self, context, event):
        if event.kind in ("DATA_CHANGED", "CYCLE_RESET"):
            return QueueChange("REPLAN")
        if event.kind == "QUEUE_BLOCKED":
            ready = tuple(a for a in context.queue if not a.blocked)
            if ready:
                return QueueChange("REPLACE", ready + tuple(a for a in context.queue if a.blocked))
            if not self.waiting:
                return QueueChange("STOP", reason="no ready long-term actions")
        if event.kind in ("QUEUE_EMPTY", "QUEUE_BLOCKED") and self.waiting:
            return QueueChange("WAIT", timeout=60)
        if event.kind == "WAIT_TIMEOUT":
            return QueueChange("STOP", reason="waiting for confirmed supply")
        return QueueChange()

    def on_action_result(self, context, action, result):
        if result.status == "FAILED":
            return QueueChange("STOP", reason=result.reason)
        return QueueChange("REPLAN")
