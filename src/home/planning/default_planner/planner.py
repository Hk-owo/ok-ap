"""Stateless home production planner with multi-stage pipelining and water-filling slot allocation."""

from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from fractions import Fraction
from math import ceil, gcd

from ..data.state import MissingFacts
from ..default_planner.production import Batch, Goal, solve
from ..runtime.models import Action, Context, Share
from ..runtime.registry import FARM_ADD_SEEDS, HATCH_COLLECT, HATCH_INCUBATE, RANCH_COLLECT
from .timeline import Estimate, Timeline


@dataclass(frozen=True)
class PlanInput:
    context: Context
    rates: Mapping[str, float] = field(default_factory=dict)
    slot_limits: object | None = None
    skipped: frozenset[str] = frozenset()
    daily: tuple[Action, ...] = ()
    timings: Mapping[str, float] = field(default_factory=dict)
    probe_only: bool = False


@dataclass(frozen=True)
class PlanOutput:
    actions: tuple[Action, ...]
    timeline_rows: tuple[Estimate, ...] = ()
    timeline_incomplete: bool = False
    waiting: bool = False
    blocked_by_slots: bool = False
    deferred: tuple = ()
    shortages: tuple = ()
    solution: object | None = None


def ranked(d):
    return d.scope == "long_term", -d.priority, -Fraction(str(d.weight)) / d.quantity


def _water_fill_instances(
    total_runs: int,
    instances: list[tuple[str, int, float, int]],
    unit_seconds: float,
) -> dict[str, int]:
    """Distribute total_runs across (machine, free_slots, rate, initial_load) to minimize makespan."""
    if total_runs <= 0 or not instances:
        return {}
    caps = {m: free for m, free, _, _ in instances}
    total_cap = sum(caps.values())
    target = min(total_runs, total_cap)
    if target <= 0:
        return {}
    if len(instances) == 1:
        return {instances[0][0]: target}
    if unit_seconds <= 0:
        alloc = {}
        rem = target
        for m, free, _, _ in instances:
            if rem <= 0:
                break
            take = min(rem, free)
            if take > 0:
                alloc[m] = take
                rem -= take
        return alloc

    eff = {m: max(0.05, unit_seconds * rate) for m, _, rate, _ in instances}
    loads = {m: float(load) for m, _, _, load in instances}

    lo = min(loads.values())
    hi = max(loads[m] + caps[m] * eff[m] for m in caps)
    for _ in range(48):
        mid = (lo + hi) / 2
        possible = sum(min(caps[m], max(0.0, (mid - loads[m]) / eff[m])) for m in caps)
        if possible < target:
            lo = mid
        else:
            hi = mid

    alloc = {m: min(caps[m], max(0, int((hi - loads[m]) / eff[m]))) for m in caps}
    diff = target - sum(alloc.values())
    while diff > 0:
        cand = [m for m in caps if alloc[m] < caps[m]]
        if not cand:
            break
        best_m = min(cand, key=lambda m: (loads[m] + (alloc[m] + 1) * eff[m], m))
        alloc[best_m] += 1
        diff -= 1
    while diff < 0:
        cand = [m for m in caps if alloc[m] > 0]
        if not cand:
            break
        best_m = max(cand, key=lambda m: (loads[m] + alloc[m] * eff[m], m))
        alloc[best_m] -= 1
        diff += 1
    return {m: n for m, n in alloc.items() if n > 0}


def _split_runs_to_slots(
    runs: int,
    free_slots: int,
    cap_runs: int,
    *,
    unit_seconds: float = 0.0,
    rate: float = 1.0,
    starter_for_downstream: bool = False,
    min_downstream_unit: int = 1,
) -> list[int]:
    """Split runs into <= free_slots slots, each <= cap_runs, with optional 4C starter split."""
    if runs <= 0 or free_slots <= 0 or cap_runs <= 0:
        return []
    runs = min(runs, free_slots * cap_runs)
    chunks: list[int] = []
    rem = runs
    if (
        starter_for_downstream
        and free_slots >= 2
        and unit_seconds > 0
        and min(rem, cap_runs) * unit_seconds * rate >= 60.0
    ):
        first_max = min(rem, cap_runs)
        min_time_runs = max(1, ceil(20.0 / max(0.05, unit_seconds * rate)))
        step = max(1, min_downstream_unit)
        min_starter = ((max(step, min_time_runs) + step - 1) // step) * step
        raw_starter = max(min_starter, ((first_max // 3 + step - 1) // step) * step)
        if raw_starter < first_max and (rem - raw_starter) <= (free_slots - 1) * cap_runs:
            chunks.append(raw_starter)
            rem -= raw_starter
    while rem > 0 and len(chunks) < free_slots:
        take = min(rem, cap_runs)
        chunks.append(take)
        rem -= take
    # Keep the same slot count, but avoid a one-run tail when a neighbour can donate.
    if len(chunks) > 1 and chunks[-1] == 1 and chunks[-2] >= 3:
        chunks[-2] -= 1
        chunks[-1] += 1
    return chunks


class Expansion:
    def __init__(self, ctx, d):
        self.ctx = ctx
        self.d = d
        self.record = ctx.progress[d.id]
        self.shortage = None
        self.history = {tuple(x["path"]): x for x in self.record["derived"]}

    def expand(self, item, n, stock, path=()):
        self.budget = 4096
        self.prefixes = set()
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
        if not self.ctx.recipes.products.get(item) and not self.shortage:
            self.shortage = (item, n, self.d.item)
        snap = self.ctx.snapshot
        previous = self.history.get(path)
        covered = self.record["completed"] + self.amount
        target = n
        if previous:
            target = previous["target"]
            if covered > previous["covered"]:
                target += min(n, (covered - previous["covered"]) * self.factor(path))
            # A smaller feasible prefix does not invalidate previously covered roots.
            covered = max(covered, previous["covered"])
            n = min(n, max(0, target - previous["completed"]))
            if not n:
                yield stock, [], True
                return
        for recipe in self.ctx.recipes.products.get(item, ()):
            if path and not self.d.allow_kiln and "elemental_kiln" in recipe.buildings:
                continue
            if self.budget <= 0:
                return
            self.budget -= 1
            if n % recipe.output:
                if path:
                    self._batch_prefix(path, n, recipe.output)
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
            # Reserve the whole branch once, but expose its immediately
            # craftable prefix at every depth, including intermediate products.
            ready = not missing and any(snap.slots[b] for b in buildings)
            share = Share(self.d.id, n, path, target, covered)
            jobs = [(recipe, share, ready)]
            if missing:
                runs = min(stock[k] // cost for k, cost in recipe.inputs.items())
                slots = sum(len(snap.slots[b]) * (snap.capacity[b, recipe.id] // recipe.output) for b in buildings)
                prefix = min(runs, slots) * recipe.output
                if prefix:
                    jobs = [
                        (recipe, replace(share, quantity=prefix), True),
                        (recipe, replace(share, quantity=n - prefix), False),
                    ]
            for left, children in self.combine(missing, trial, (*ancestors, item)):
                yield left, [*children, *jobs], not ready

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

    def _batch_prefix(self, path, missing, output):
        if self.d.scope == "order":
            return
        # Reduce the root quantity by x so that missing - x * scale
        # becomes a whole intermediate batch, accounting for stock already used.
        scale = Fraction(1)
        for rid, item in zip(path[::2], path[1::2], strict=True):
            recipe = self.ctx.recipes.recipes[rid]
            scale *= Fraction(recipe.inputs[item], recipe.output)
        modulus = output * scale.denominator
        offset = missing * scale.denominator
        divisor = gcd(scale.numerator, modulus)
        if offset % divisor == 0:
            modulus //= divisor
            delta = (offset // divisor * pow(scale.numerator // divisor, -1, modulus)) % modulus
            if 0 < delta < self.amount:
                self.prefixes.add(self.amount - delta)
        # Stock alone can cover a smaller prefix even without a whole batch.
        boundary = self.amount - ceil(missing / scale)
        if boundary > 0:
            self.prefixes.add(boundary)

    def feasible(self, stock):
        n = self.record["remaining"]
        result = self.attempt(n, stock)
        if result or self.d.scope == "order":
            return result
        # Search whole output units, without expanding a large target one unit at a time.
        best = 0
        initial = self.prefixes
        for step in {r.output for r in self.ctx.recipes.products.get(self.d.item, ())}:
            lo, hi = 1, n // step
            candidates = initial.copy()
            while lo <= hi and self.budget:
                mid = (lo + hi) // 2
                aligned = [q // step for q in candidates if lo <= q // step <= hi]
                size = max(aligned, default=mid)
                branch = self.attempt(size * step, stock)
                candidates = self.prefixes
                if branch:
                    if size * step > best:
                        result, best = branch, size * step
                    lo = size + 1
                elif candidates and size < hi and any(lo <= q // step < size for q in candidates):
                    # A gap says nothing about larger prefixes. Probe below it first.
                    continue
                else:
                    hi = size - 1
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
    """Stateless production & timeline planner."""

    # Initial end-to-end seconds include travel. Successful visits refine the estimate per account.
    estimates = {RANCH_COLLECT: 12, HATCH_COLLECT: 30, HATCH_INCUBATE: 55, FARM_ADD_SEEDS: 18}

    def __init__(self):
        self.timeline = Timeline()

    @staticmethod
    def record_duration(timings: dict[str, float], action: Action, seconds: float) -> None:
        key = action.module, action.behavior
        if key in DefaultPlanner.estimates:
            name = ".".join(key)
            prior = timings.get(name, DefaultPlanner.estimates[key])
            timings[name] = round(0.65 * prior + 0.35 * max(seconds, 1), 2)

    @staticmethod
    def pick_idle_daily(
        plan_input: PlanInput,
        *,
        waiting: bool = False,
        verify_terminal: bool = False,
        await_last_receipt: bool = False,
    ) -> Action | None:
        context = plan_input.context
        budget = context.next_completion_seconds if waiting or verify_terminal else None
        if await_last_receipt and context.completions and context.now is not None:
            budget = max((row[0] - context.now).total_seconds() for row in context.completions)
        eligible = []
        for action in plan_input.daily:
            key = (action.module, action.behavior)
            duration = plan_input.timings.get(".".join(key), DefaultPlanner.estimates.get(key, 30))
            eligible.append((duration, action))
        if not eligible:
            return None
        if budget is None:
            return eligible[0][1]
        if budget <= 0:
            return None
        fitting = [(duration, action) for duration, action in eligible if duration + 3 <= budget]
        if fitting:
            return max(fitting, key=lambda pair: pair[0])[1]
        return min(eligible, key=lambda pair: pair[0])[1]

    @staticmethod
    def daily_actions(config):
        """Create one set of optional home-internal visits for the entire run."""
        if config.get("收牧场") is True:
            yield Action(*RANCH_COLLECT)
        if config.get("自动孵蛋") is True:
            yield Action(*HATCH_INCUBATE)
        elif config.get("自动孵化") is True:
            yield Action(*HATCH_COLLECT)
        if config.get("自动添加种子") is True:
            yield Action(*FARM_ADD_SEEDS)

    def generate(self, context: Context) -> tuple[Action, ...]:
        """Stateless convenience entry returning only the executable action queue."""
        return self.plan(PlanInput(context)).actions

    def _apply_slot_limits(self, plan_input: PlanInput) -> PlanInput:
        context = plan_input.context
        snap = context.snapshot
        slot_limits = plan_input.slot_limits
        limit_fn = getattr(slot_limits, "limit", None)
        if slot_limits is not None and callable(limit_fn):
            caps = {
                (b, rid): min(n, int(limit_fn(b, context.recipes.recipes[rid].item, n)))
                for (b, rid), n in snap.capacity.items()
            }
            snap = replace(snap, capacity=caps)
            return replace(plan_input, context=replace(context, snapshot=snap))
        return plan_input

    def plan(self, plan_input: PlanInput) -> PlanOutput:
        plan_input = self._apply_slot_limits(plan_input)
        context = plan_input.context
        if context.now is not None and context.demands and not plan_input.probe_only:
            return self.timeline.plan(self, context, plan_input)
        actions, meta = self._round(context, plan_input, preview=plan_input.probe_only)
        return PlanOutput(
            actions=actions,
            waiting=meta["waiting"],
            blocked_by_slots=meta["blocked_by_slots"],
            deferred=tuple(meta["deferred"]),
            shortages=tuple(meta["shortages"]),
            solution=meta["solution"],
        )

    def retime(self, plan_input: PlanInput, machine: str) -> tuple[Estimate, ...]:
        return self.timeline.retime(self, self._apply_slot_limits(plan_input), machine)

    def _round(self, context: Context, plan_input: PlanInput, *, preview: bool = False):
        snap = context.snapshot
        stock = Counter({k: max(0, n - context.reserve.get(k, 0)) for k, n in snap.stock.items()})
        ready = defaultdict(list)
        alternatives = defaultdict(list)
        direct = []
        deferred = []
        shortages = []
        waiting = False
        blocked_by_slots = False
        upstream_for_blocked: dict[str, int] = {}
        tier_stock = stock.copy()
        protected = Counter(context.reserve)
        required_later_slots = Counter()
        optional_later_slots = Counter()

        # Pre-balance same-tier demands that contend for a scarce shared input.
        demands_sorted = sorted((d for d in context.demands if d.scope != "extra"), key=ranked)
        tier_caps = self._balance_same_tier_caps(context, demands_sorted, stock, plan_input.skipped)

        for d in demands_sorted:
            record = context.progress[d.id]
            if (
                not record["remaining"]
                or d.id in plan_input.skipped
                or (
                    d.item not in context.recipes.products
                    and (d.scope != "order" or stock[d.item] < record["remaining"])
                )
            ):
                continue
            capped_rem = tier_caps.get(d.id)
            if capped_rem is not None and capped_rem < record["remaining"]:
                local_progress = dict(context.progress)
                local_progress[d.id] = {**record, "remaining": capped_rem}
                exp_ctx = replace(context, progress=local_progress)
            else:
                exp_ctx = context
            expansion = Expansion(exp_ctx, d)
            result = expansion.feasible(stock)
            if capped_rem is None:
                independent = Expansion(exp_ctx, d).feasible(tier_stock)
                if independent and not independent[2]:
                    result = independent
            if not result:
                if expansion.shortage:
                    shortages.append(expansion.shortage)
                continue
            left, jobs, blocked = result
            deferred.extend((r.item, share.quantity, d.item) for r, share, ready_now in jobs if not ready_now)
            if blocked:
                reserved = optional_later_slots if d.scope == "long_term" else required_later_slots
                for recipe, share, ready_now in jobs:
                    if ready_now:
                        continue
                    remaining = share.quantity
                    for b in recipe.buildings:
                        cap = snap.capacity.get((b, recipe.id), 0) // recipe.output * recipe.output
                        free = len(snap.slots.get(b, ())) - required_later_slots[b] - optional_later_slots[b]
                        if cap and free > 0 and b not in snap.unavailable:
                            slots = min(free, ceil(remaining / cap))
                            reserved[b] += slots
                            remaining -= slots * cap
                            if remaining <= 0:
                                break
            if blocked and d.scope != "long_term":
                waiting = True
                if any(
                    not can_start and not any(snap.slots.get(b) for b in recipe.buildings if b not in snap.unavailable)
                    for recipe, _, can_start in jobs
                ):
                    blocked_by_slots = True
                # Identify upstream items feeding blocked downstream recipes for 4C starter split.
                for recipe, _, can_start in jobs:
                    if not can_start:
                        for inp_item, inp_cnt in recipe.inputs.items():
                            prev = upstream_for_blocked.get(inp_item)
                            upstream_for_blocked[inp_item] = inp_cnt if prev is None else min(prev, inp_cnt)
            if not jobs and not blocked:
                direct.append(
                    Action("orders", "submit", {"item": d.item, "quantity": d.quantity}, (Share(d.id, d.quantity),))
                )
            if blocked:
                held = stock - left
                for recipe, share, can_start in jobs:
                    if can_start:
                        held.subtract(recipe.costs(share.quantity))
                if d.scope != "long_term":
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
                        if share.path and not d.allow_kiln and "elemental_kiln" in alt.buildings:
                            continue
                        if alt.id == recipe.id or not alt.inputs.keys() <= snap.stock.keys():
                            continue
                        if any(
                            b not in snap.unavailable
                            and snap.slots.get(b)
                            and snap.capacity.get((b, alt.id), 0) >= alt.output
                            for b in alt.buildings
                        ):
                            alternatives[alt.id].append(share)
        for rid, shares in alternatives.items():
            ready[rid].extend(shares)
            ready[rid].sort(key=lambda s: ranked(next(d for d in context.demands if d.id == s.demand)))
        actions, solution = self.allocate(
            replace(context, reserve=protected),
            ready,
            direct,
            plan_input.rates,
            required_later_slots,
            upstream_for_blocked=upstream_for_blocked,
            preview=preview,
        )
        if any(d.scope == "extra" for d in context.demands):
            actions += self._merchandise(
                context, plan_input.skipped, actions, stock, required_later_slots + optional_later_slots
            )
        scheduled = Counter()
        for action in actions:
            for part in action.shares:
                if not part.path:
                    scheduled[part.demand] += part.quantity
        if any(
            d.scope == "short_term" and 0 < scheduled[d.id] < context.progress[d.id]["remaining"]
            for d in context.demands
        ):
            waiting = True
        return actions, {
            "waiting": waiting,
            "blocked_by_slots": blocked_by_slots,
            "deferred": deferred,
            "shortages": shortages,
            "solution": solution,
        }

    @staticmethod
    def _merchandise(ctx, skipped, actions, stock, reserved):
        """Allocate only remaining workshop/workbench slots and uncommitted physical inputs."""
        offers = [d for d in ctx.demands if d.scope == "extra"]
        snap = ctx.snapshot
        candidates = tuple(b for b in ("workshop", "workbench") if b not in snap.unavailable and snap.slots.get(b))
        if not candidates:
            return ()
        budget = offers[0].budget - sum(ctx.progress[d.id]["completed"] * d.unit_price for d in offers)
        slots_by_building = {b: Counter(slot.split(":")[0] for slot in snap.slots[b]) for b in candidates}
        available = Counter(snap.stock)
        available.subtract(ctx.reserve)
        for action in actions:
            p = action.params
            if action.behavior == "submit":
                available[p["item"]] -= p["quantity"]
                continue
            available.subtract(ctx.recipes.recipes[p["recipe"]].costs(p["quantity"]))
            if action.module in slots_by_building:
                slots_by_building[action.module][f"{action.module}#{p.get('instance', 0)}"] -= 1
        available &= stock
        available.subtract(dict(offers[0].protected))
        room_by_building = {b: sum(slots_by_building[b].values()) - reserved[b] for b in candidates}

        def rank(d):
            costs = ctx.recipes.recipes[d.recipe_id].inputs
            scarcity = sum(n / max(1, available[k]) for k, n in costs.items())
            return (d.unit_price / scarcity if scarcity > 0 else float("inf")), d.unit_price, d.grade

        batches = []
        for d in sorted(offers, key=rank, reverse=True):
            record = ctx.progress[d.id]
            if d.id in skipped or d.item in ctx.disabled:
                continue
            recipe = ctx.recipes.recipes[d.recipe_id]
            runs = min(
                record["remaining"] // recipe.output,
                budget // (d.unit_price * recipe.output),
                *(available[k] // n for k, n in recipe.inputs.items()),
            )
            for b in candidates:
                if b not in recipe.buildings or room_by_building[b] <= 0:
                    continue
                cap = snap.capacity.get((b, d.recipe_id), 0)
                cap_runs = cap // recipe.output
                while room_by_building[b] > 0:
                    batch_runs = min(runs, cap_runs)
                    if batch_runs <= 0:
                        break
                    n = batch_runs * recipe.output
                    slots = slots_by_building[b]
                    machine = max(slots, key=lambda name: slots[name])
                    params: dict[str, object] = {
                        "item": d.item,
                        "recipe": d.recipe_id,
                        "quantity": n,
                        "unit_price": d.unit_price,
                    }
                    if "#" in machine:
                        params["instance"] = int(machine.rsplit("#", 1)[1])
                    batches.append(Action(b, "produce", params, (Share(d.id, n),), best_effort=True))
                    slots[machine] -= 1
                    room_by_building[b] -= 1
                    available.subtract(recipe.costs(n))
                    budget -= d.unit_price * n
                    runs -= batch_runs
        return tuple(batches)

    def _balance_same_tier_caps(self, context, demands_sorted, stock, skipped):
        """Proportionally cap same-tier direct demands when they share a scarce raw input."""
        groups = defaultdict(list)
        for d in demands_sorted:
            rec = context.progress[d.id]
            if (
                d.item in context.disabled
                or not rec["remaining"]
                or d.id in skipped
                or d.scope == "order"
                or d.item not in context.recipes.products
            ):
                continue
            recipes = context.recipes.products.get(d.item, ())
            if len(recipes) != 1:
                continue
            r = recipes[0]
            snap = context.snapshot
            if not any(
                b not in snap.unavailable and snap.capacity.get((b, r.id), r.output) >= r.output for b in r.buildings
            ):
                continue
            if all(k not in context.recipes.products for k in r.inputs):
                whole = rec["remaining"] // r.output * r.output
                if whole:
                    groups[(d.scope == "long_term", -d.priority)].append((d, r, whole))
        caps: dict[str, int] = {}
        avail = stock.copy()
        for tier_key in sorted(groups):
            entries = groups[tier_key]
            if len(entries) < 2:
                for _, r, rem in entries:
                    need = r.costs(rem)
                    for k, amt in need.items():
                        avail[k] = max(0, avail[k] - amt)
                continue
            # Check if any single raw input is contended and insufficient for all entries.
            total_need = Counter()
            for _, r, rem in entries:
                for k, amt in r.costs(rem).items():
                    total_need[k] += amt
            contended = any(total_need[k] > avail.get(k, 0) for k in total_need)
            if not contended:
                for _, r, rem in entries:
                    for k, amt in r.costs(rem).items():
                        avail[k] = max(0, avail[k] - amt)
                continue
            # Proportional allocation by weight on the bottleneck input.
            ratios = []
            for _, r, rem in entries:
                max_by_stock = rem
                for k, per_run in r.inputs.items():
                    max_by_stock = min(max_by_stock, (avail.get(k, 0) // per_run) * r.output)
                ratios.append(max_by_stock)
            if all(x > 0 for x in ratios):
                weights: dict[str, Fraction] = defaultdict(Fraction)
                for d, recipe, _ in entries:
                    for material in recipe.inputs:
                        weights[material] += Fraction(str(d.weight))
                alloc = {}
                for d, r, rem in entries:
                    cap_qty = rem
                    for k, per_run in r.inputs.items():
                        if total_need[k] > avail.get(k, 0):
                            share_frac = Fraction(str(d.weight)) / weights[k]
                            unit_budget = int(avail.get(k, 0) * share_frac) // per_run * r.output
                            cap_qty = min(cap_qty, unit_budget)
                    alloc[d.id] = max(r.output, min(rem, cap_qty))
                # Verify total doesn't exceed avail; if it does, fall back without cap.
                used = Counter()
                for d, r, _ in entries:
                    for k, amt in r.costs(alloc[d.id]).items():
                        used[k] += amt
                if all(used[k] <= avail.get(k, 0) for k in used):
                    caps.update(alloc)
                    for k, amt in used.items():
                        avail[k] = max(0, avail[k] - amt)
        return caps

    def allocate(
        self,
        ctx: Context,
        ready,
        direct,
        rates: Mapping[str, float],
        required_later_slots=None,
        *,
        upstream_for_blocked: Mapping[str, int] | None = None,
        preview: bool = False,
    ):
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

        loads: dict[str, int] = {}
        if ctx.now is not None:
            for due, _, _, _, building, slot in ctx.completions:
                machine = slot.split(":")[0] if slot else building
                loads[machine] = max(loads.get(machine, 0), max(0, int((due - ctx.now).total_seconds())))

        required_later_slots = required_later_slots or {}
        spare = {
            b: slots[: max(0, len(slots) - required_later_slots.get(b, 0))] for b, slots in ctx.snapshot.slots.items()
        }

        # Fast-path check: count how many active (recipe, optional) groups target each building.
        groups_to_allocate = [
            (rid, optional, [s for s in group if (demands[s.demand].scope == "long_term") == optional])
            for optional in (False, True)
            for rid, group in ready.items()
        ]
        groups_to_allocate = [(rid, opt, sh) for rid, opt, sh in groups_to_allocate if sh]
        building_group_count: Counter[str] = Counter()
        for rid, opt, _ in groups_to_allocate:
            for b in ctx.recipes.recipes[rid].buildings:
                if (
                    (not opt or spare.get(b))
                    and b not in ctx.snapshot.unavailable
                    and ctx.snapshot.slots.get(b)
                    and (b, rid) in ctx.snapshot.capacity
                ):
                    building_group_count[b] += 1

        # For large competing groups reserve a concrete prefix of slots per
        # machine. The solver still checks materials, shares and alternatives.
        bulk = {
            b
            for rid, _, group in groups_to_allocate
            for b in ctx.recipes.recipes[rid].buildings
            if building_group_count[b] > 1 and sum(s.quantity for s in group) > 128
        }
        # Only compact a water fill when otherwise a later group loses a slot.
        needed = Counter()
        full = Counter()
        for rid, optional, group in groups_to_allocate:
            recipe = ctx.recipes.recipes[rid]
            for b in bulk.intersection(recipe.buildings):
                cap_runs = ctx.snapshot.capacity.get((b, rid), 0) // recipe.output
                if not cap_runs or (optional and not spare.get(b)):
                    continue
                runs = sum(s.quantity for s in group) // recipe.output
                needed[b] += ceil(runs / cap_runs)
                full[b, optional, demands[group[0].demand].priority] += runs // cap_runs
        placed = Counter()
        planned_load = Counter(loads)
        upstream_for_blocked = upstream_for_blocked or {}
        for rid, optional, shares in groups_to_allocate:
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

            total_qty = sum(s.quantity for s in shares)
            total_runs_all = total_qty // recipe.output
            if total_runs_all <= 0:
                continue

            # Collect eligible buildings and their instances.
            for b in recipe.buildings:
                if (
                    (optional and not spare.get(b))
                    or b in ctx.snapshot.unavailable
                    or not ctx.snapshot.slots.get(b)
                    or (b, rid) not in ctx.snapshot.capacity
                ):
                    continue
                cap = ctx.snapshot.capacity[b, rid]
                cap_runs = cap // recipe.output
                if cap_runs <= 0:
                    continue
                building_slots = spare[b] if optional else ctx.snapshot.slots[b]
                by_machine: dict[str, list[str]] = defaultdict(list)
                for slot in building_slots:
                    machine = slot.split(":", 1)[0] if ":" in slot else slot
                    by_machine[machine].append(slot)
                if b in bulk:
                    by_machine = {m: ids[placed[m] :] for m, ids in by_machine.items()}

                inst_info = [
                    (m, len(mslots) * cap_runs, rates.get(m, 1.0), planned_load[m])
                    for m, mslots in sorted(by_machine.items())
                ]
                total_building_cap_runs = sum(x[1] for x in inst_info)
                max_runs = min(total_runs_all, total_building_cap_runs)
                if max_runs <= 0:
                    continue

                # Candidate run totals: full demand (capped by building capacity), plus partial splits if needed.
                cand_totals = {max_runs}
                stock_runs = max_runs
                if total_runs_all > 1:
                    # Also include per-share prefix totals so partial stock/slot fits remain feasible.
                    acc = 0
                    for s in shares:
                        acc += s.quantity // recipe.output
                        if 1 <= acc <= max_runs:
                            cand_totals.add(acc)
                    # Add stock-limited max runs if smaller than max_runs.
                    for k_in, per_run in recipe.inputs.items():
                        avail_in = max(0, ctx.snapshot.stock.get(k_in, 0) - ctx.reserve.get(k_in, 0))
                        stock_runs = min(stock_runs, avail_in // per_run)
                    if 1 <= stock_runs <= max_runs:
                        cand_totals.add(stock_runs)

                # An immediate prefix is already split from its deferred suffix.
                is_upstream = recipe.item in upstream_for_blocked and not any(
                    s.path and s.quantity < s.target for s in shares
                )
                min_down = upstream_for_blocked.get(recipe.item, 1)

                if b in bulk:
                    # Use the exact material-limited quantity, including the final
                    # remainder. Never sample fractions of the slot capacity.
                    if stock_runs <= 0:
                        continue
                    needed[b] -= ceil(total_runs_all / cap_runs)
                    tier = b, optional, demands[shares[0].demand].priority
                    # A saturated tier can use every slot at full capacity.
                    if full[tier] >= len(building_slots) and stock_runs >= cap_runs:
                        stock_runs -= stock_runs % cap_runs
                    cand_totals = {stock_runs}
                elif building_group_count[b] > 1:
                    for slot in building_slots:
                        machine = slot.split(":", 1)[0] if ":" in slot else slot
                        for i in range(len(shares)):
                            total_runs = min(cap_runs, sum(v.quantity for v in shares[i:]) // recipe.output)
                            counts = range(1, total_runs + 1)
                            for count in counts:
                                n = count * recipe.output
                                spread = portions(shares[i:], n)
                                batch = Batch(
                                    slot,
                                    recipe.item,
                                    cap,
                                    recipe.costs(n),
                                    {key: part.quantity for key, part in zip(keys[i:], spread, strict=False)},
                                    duration=round(count * recipe.seconds * rates.get(machine, 1.0)),
                                    machine=machine,
                                )
                                batches.append(batch)
                                details[id(batch)] = (b, rid)
                    continue

                for run_total in sorted(cand_totals, reverse=True):
                    alloc = _water_fill_instances(run_total, inst_info, recipe.seconds)
                    # Competing recipes need spare slots for other groups.
                    # If the water fill uses more slots than the minimum, place
                    # full chunks on the earliest finishing machines instead.
                    if b in bulk and (
                        sum(ceil(n / cap_runs) for n in alloc.values()) + needed[b] > sum(map(len, by_machine.values()))
                    ):
                        alloc = Counter()
                        for chunk in _split_runs_to_slots(run_total, len(building_slots), cap_runs):
                            m = min(
                                (m for m in by_machine if alloc[m] + chunk <= len(by_machine[m]) * cap_runs),
                                key=lambda m: (
                                    planned_load[m] + (alloc[m] + chunk) * recipe.seconds * rates.get(m, 1.0),
                                    m,
                                ),
                            )
                            alloc[m] += chunk
                    remaining_shares = list(shares)
                    remaining_keys = list(keys)
                    for m, m_runs in alloc.items():
                        mslots = by_machine[m]
                        chunks = _split_runs_to_slots(
                            m_runs,
                            len(mslots),
                            cap_runs,
                            unit_seconds=float(recipe.seconds),
                            rate=rates.get(m, 1.0),
                            starter_for_downstream=is_upstream and b not in bulk,
                            min_downstream_unit=min_down,
                        )
                        if b in bulk:
                            placed[m] += len(chunks)
                            planned_load[m] += m_runs * recipe.seconds * rates.get(m, 1.0)
                        for slot_id, chunk_runs in zip(mslots, chunks, strict=False):
                            n = chunk_runs * recipe.output
                            spread = portions(remaining_shares, n)
                            batch_shares = {k: part.quantity for k, part in zip(remaining_keys, spread, strict=False)}
                            batch = Batch(
                                slot_id,
                                recipe.item,
                                cap,
                                recipe.costs(n),
                                batch_shares,
                                duration=round(chunk_runs * recipe.seconds * rates.get(m, 1.0)),
                                machine=m,
                            )
                            batches.append(batch)
                            details[id(batch)] = (b, rid)
                            # Advance remaining_shares for next slot in this run_total.
                            consumed = n
                            while consumed > 0 and remaining_shares:
                                head = remaining_shares[0]
                                if head.quantity <= consumed:
                                    consumed -= head.quantity
                                    remaining_shares.pop(0)
                                    remaining_keys.pop(0)
                                else:
                                    remaining_shares[0] = replace(head, quantity=head.quantity - consumed)
                                    consumed = 0

        if not batches:
            return (), None
        solution = solve(
            goals,
            batches,
            ctx.snapshot.stock,
            reserve=ctx.reserve,
            disabled=ctx.disabled,
            initial_loads=loads,
            seconds=0.015 if preview or bulk else 0.5,
            max_nodes=1200 if preview or bulk else 50000,
        )
        actions = []
        for batch in solution.batches:
            if id(batch) in deliveries:
                actions.append(deliveries[id(batch)])
                continue
            building, rid = details[id(batch)]
            parts = tuple(replace(source[key], quantity=n) for key, n in batch.shares.items())
            params = {"item": batch.item, "recipe": rid, "quantity": sum(batch.shares.values())}
            if "#" in batch.machine_id:
                params["instance"] = int(batch.machine_id.rsplit("#", 1)[1])
            actions.append(
                Action(
                    building,
                    "produce",
                    params,
                    parts,
                    best_effort=all(demands[s.demand].scope == "long_term" for s in parts),
                )
            )
        actions.sort(
            key=lambda a: (
                a.best_effort,
                1 if a.behavior == "submit" else 0,
                a.module,
                a.params.get("instance", 0),
                a.params.get("recipe", ""),
                a.params.get("item", ""),
            )
        )
        # Required work scheduled now also consumes the optional slot allowance.
        room = Counter({b: len(ids) for b, ids in spare.items()})
        accepted = []
        for action in actions:
            if action.best_effort and room[action.module] <= 0:
                continue
            room[action.module] -= 1
            accepted.append(action)
        return tuple(accepted), solution
