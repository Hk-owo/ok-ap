"""Bounded, single-round allocation over prevalidated recipe and slot alternatives."""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from time import perf_counter


@dataclass(frozen=True)
class Goal:
    id: str
    quantity: int
    priority: int = 0
    weight: int | float | Fraction = 1
    scope: str = "short_term"
    completed: int = 0

    @property
    def tier(self):
        return (self.scope == "long_term", -self.priority)


@dataclass(frozen=True)
class Batch:
    """One concrete option for a free slot. Costs are totals, never projected outputs."""

    slot: str
    item: str
    capacity: int
    costs: Mapping[str, int]
    shares: Mapping[str, int]
    preference: int = 0
    duration: int = 0
    machine: str = ""

    @property
    def machine_id(self) -> str:
        return self.machine or (self.slot.split(":", 1)[0] if ":" in self.slot else self.slot)


@dataclass(frozen=True)
class Solution:
    batches: tuple[Batch, ...]
    score: tuple
    status: str
    nodes: int
    makespan: int = 0


def _count(value, minimum=0):
    return type(value) is int and value >= minimum


def _groups(options):
    """Connected components of slots sharing inventory, goal balances or machines."""
    owners = defaultdict(set)
    keys = defaultdict(set)
    for slot, choices in options.items():
        for batch, _ in choices:
            if batch.machine:
                owners["machine", batch.machine].add(slot)
                keys[slot].add(("machine", batch.machine))
            for kind, amounts in enumerate((batch.costs, batch.shares)):
                for key in amounts:
                    owners[kind, key].add(slot)
                    keys[slot].add((kind, key))
    unseen = dict.fromkeys(options)
    while unseen:
        pending = [next(iter(unseen))]
        group = []
        while pending:
            slot = pending.pop()
            if slot not in unseen:
                continue
            del unseen[slot]
            group.append(slot)
            for key in keys[slot]:
                pending.extend(owners.pop(key, ()))
        yield sorted(group, key=lambda s: (len(options[s]), s))


def _add(left, right):
    return tuple(a + b for a, b in zip(left, right, strict=True))


def _fits(batch, stock, remaining):
    return all(stock[k] >= n for k, n in batch.costs.items()) and all(
        remaining[k] >= n for k, n in batch.shares.items()
    )


def _material_bounds(slots, options):
    """Each common input bounds total gain by its best gain per unit."""
    choices = [pair for slot in slots for pair in options[slot]]
    common = set(choices[0][0].costs)
    for batch, _ in choices:
        common.intersection_update(batch.costs)
        if not common:
            return {}
    return {
        key: max(tuple(Fraction(value, batch.costs[key]) for value in gain) for batch, gain in choices)
        for key in common
    }


def solve(
    goals: Sequence[Goal],
    batches: Sequence[Batch],
    stock: Mapping[str, int],
    *,
    reserve: Mapping[str, int] | None = None,
    disabled: frozenset[str] = frozenset(),
    initial_loads: Mapping[str, int] | None = None,
    seconds: float = 0.5,
    max_nodes: int = 50000,
) -> Solution:
    """Maximize incremental weighted progress, then preference, over supplied options.

    Caller supplies legal slot/recipe pairs and complete alternatives (including
    different quantities). An order option must represent a whole delivery.
    Budgets cover improvement search after validation and greedy initialization.
    """
    reserve = reserve or {}
    if not _count(max_nodes) or not isfinite(seconds) or seconds < 0:
        raise ValueError("invalid search budget")
    if any(not _count(n) for amounts in (stock, reserve) for n in amounts.values()):
        raise ValueError("invalid inventory")
    available = Counter({k: max(0, n - reserve.get(k, 0)) for k, n in stock.items()})
    by_id = {}
    remaining = Counter()
    for goal in goals:
        if not goal.id or goal.id in by_id or goal.scope not in ("short_term", "long_term", "order"):
            raise ValueError(f"invalid goal: {goal.id}")
        if not _count(goal.quantity, 1) or not _count(goal.completed) or goal.completed > goal.quantity:
            raise ValueError(f"invalid quantity: {goal.id}")
        if type(goal.priority) is not int or Fraction(str(goal.weight)) <= 0:
            raise ValueError(f"invalid priority or weight: {goal.id}")
        by_id[goal.id] = goal
        remaining[goal.id] = goal.quantity - goal.completed

    tiers = sorted({g.tier for g in goals})
    level = {tier: i for i, tier in enumerate(tiers)}
    zero = (0,) * (len(tiers) + 1)
    options = defaultdict(list)
    for batch in batches:
        if not batch.slot or not batch.item or not _count(batch.capacity, 1) or type(batch.preference) is not int:
            raise ValueError("invalid batch")
        if not _count(batch.duration):
            raise ValueError("invalid duration")
        if not batch.shares or any(not _count(n, 1) for m in (batch.costs, batch.shares) for n in m.values()):
            raise ValueError("invalid costs or shares")
        if not batch.shares.keys() <= by_id.keys() or not batch.costs.keys() <= stock.keys():
            raise ValueError("unknown goal or inventory")
        if (
            batch.item in disabled
            or sum(batch.shares.values()) > batch.capacity
            or not _fits(batch, available, remaining)
        ):
            continue
        gain: list[int | Fraction] = list(zero)
        gain[-1] = batch.preference
        for key, n in batch.shares.items():
            goal = by_id[key]
            if goal.scope == "order" and n != remaining[key]:
                break
            gain[level[goal.tier]] += Fraction(str(goal.weight)) * n / goal.quantity
        else:
            options[batch.slot].append((batch, tuple(gain)))

    def _loads_with(loads, batch):
        if not batch.duration:
            return loads
        machine = batch.machine_id
        updated = dict(loads)
        updated[machine] = updated.get(machine, (initial_loads or {}).get(machine, 0)) + batch.duration
        return updated

    def _makespan(loads):
        return max(loads.values(), default=0)

    def _rank(score, loads, total_dur):
        return (*score[:-1], -_makespan(loads), -total_dur, score[-1])

    for choices in options.values():
        choices.sort(key=lambda pair: (pair[1][:-1], -pair[0].duration, pair[1][-1]), reverse=True)
    groups = list(_groups(options))

    # Seed every component before spending the shared budget on any one of them.
    def greedy(slots, finish_by=None):
        materials, balances = available.copy(), remaining.copy()
        picked, score = [], zero
        loads: dict[str, int] = {}
        total_dur = 0
        for slot in slots:
            best_choice = None
            best_rank = _rank(score, loads, total_dur)
            for batch, gain in options[slot]:
                if finish_by is not None and batch.duration:
                    prior = loads.get(batch.machine_id, (initial_loads or {}).get(batch.machine_id, 0))
                    if prior + batch.duration > finish_by:
                        continue
                if _fits(batch, materials, balances):
                    new_score = _add(score, gain)
                    new_loads = _loads_with(loads, batch)
                    new_dur = total_dur + batch.duration
                    rank = _rank(new_score, new_loads, new_dur)
                    if rank > best_rank:
                        best_choice = (batch, new_score, new_loads, new_dur)
                        best_rank = rank
            if best_choice is not None:
                batch, score, loads, total_dur = best_choice
                materials.subtract(batch.costs)
                balances.subtract(batch.shares)
                picked.append(batch)
        return tuple(picked), score, loads, total_dur

    seeds = []
    for slots in groups:
        seed = greedy(slots)
        # Give the bounded search a parallel incumbent even with four queued slots per building.
        machines = {options[s][0][0].machine_id for s in slots if options[s][0][0].duration}
        if len(machines) > 1 and seed[3]:
            work = seed[3]
            active = 0
            for prior in sorted((initial_loads or {}).get(m, 0) for m in machines):
                if active and prior * active >= work:
                    break
                work += prior
                active += 1
            finish = (work + active - 1) // active
            # Round up to the next feasible recipe cycle for indivisible output.
            step = min(b.duration for s in slots for b, _ in options[s] if b.duration)
            for bound in dict.fromkeys((finish, finish + step - 1)):
                balanced = greedy(slots, bound)
                if _rank(*balanced[1:]) > _rank(*seed[1:]):
                    seed = balanced
                if seed[3] and _makespan(seed[2]) <= finish:
                    break
        seeds.append(seed)

    deadline = perf_counter() + seconds
    nodes = 0
    status = "OPTIMAL"
    for index, slots in enumerate(groups):
        best, high, best_loads, best_dur = seeds[index]
        best_rank = _rank(high, best_loads, best_dur)
        # Relax shared resources: each slot can contribute at most its best option.
        upper = [zero] * (len(slots) + 1)
        for i in reversed(range(len(slots))):
            upper[i] = _add(upper[i + 1], options[slots[i]][0][1])
        if _rank(_add(zero, upper[0]), {}, 0) <= best_rank:
            continue
        rates = _material_bounds(slots, options)
        # Explicit DFS stack. Visit one alternative at a time, including idle.
        stack: list[tuple[int, int, Counter, Counter, dict[str, int], int, tuple[Batch, ...], tuple]] = [
            (0, 0, available, remaining, {}, 0, (), zero)
        ]
        while stack:
            if nodes >= max_nodes or perf_counter() >= deadline:
                status = "FEASIBLE"
                break
            i, j, materials, balances, loads, total_dur, picked, score = stack.pop()
            nodes += 1
            cur_ms = _makespan(loads)
            tier_upper = _add(score, upper[i])
            if (*tier_upper[:-1], -cur_ms, -total_dur, tier_upper[-1]) <= best_rank:
                continue
            if j == 0 and any(
                (bound := _add(score, tuple(value * materials[key] for value in rate)))[:-1] < best_rank[: len(tiers)]
                or (
                    bound[:-1] == best_rank[: len(tiers)]
                    and (-cur_ms, -total_dur, bound[-1]) <= best_rank[len(tiers) :]
                )
                for key, rate in rates.items()
            ):
                continue
            choices = options[slots[i]]
            if j == len(choices):
                stack.append((i + 1, 0, materials, balances, loads, total_dur, picked, score))
                continue
            batch, gain = choices[j]
            candidate = _add(score, gain)
            cand_loads = _loads_with(loads, batch)
            cand_dur = total_dur + batch.duration
            cand_ms = _makespan(cand_loads)
            cand_upper = _add(candidate, upper[i + 1])
            stack.append((i, j + 1, materials, balances, loads, total_dur, picked, score))
            # Remaining alternatives after this slot can only add tier/preference gain, never reduce makespan.
            if (*cand_upper[:-1], -cand_ms, -cand_dur, cand_upper[-1]) <= best_rank:
                continue
            if _fits(batch, materials, balances):
                new_stock, new_balance = materials.copy(), balances.copy()
                new_stock.subtract(batch.costs)
                new_balance.subtract(batch.shares)
                selection = (*picked, batch)
                cand_rank = _rank(candidate, cand_loads, cand_dur)
                if cand_rank > best_rank:
                    best, high, best_loads, best_dur, best_rank = (
                        selection,
                        candidate,
                        cand_loads,
                        cand_dur,
                        cand_rank,
                    )
                stack.append((i + 1, 0, new_stock, new_balance, cand_loads, cand_dur, selection, candidate))
        seeds[index] = (best, high, best_loads, best_dur)
        if status == "FEASIBLE":
            break

    total = zero
    merged_loads: dict[str, int] = {}
    for _, score, loads, _ in seeds:
        total = _add(total, score)
        for m, dur in loads.items():
            # Each independent group already included the machine's initial load.
            prior = (initial_loads or {}).get(m, 0)
            merged_loads[m] = merged_loads.get(m, prior) + dur - prior
    return Solution(
        tuple(batch for picked, _, _, _ in seeds for batch in picked),
        total,
        status,
        nodes,
        _makespan(merged_loads),
    )
