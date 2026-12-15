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


@dataclass(frozen=True)
class Solution:
    batches: tuple[Batch, ...]
    score: tuple
    status: str
    nodes: int


def _count(value, minimum=0):
    return type(value) is int and value >= minimum


def _groups(options):
    """Connected components of slots sharing inventory or goal balances."""
    owners = defaultdict(set)
    keys = defaultdict(set)
    for slot, choices in options.items():
        for batch, _ in choices:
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

    for choices in options.values():
        choices.sort(key=lambda pair: pair[1], reverse=True)
    groups = list(_groups(options))
    # Seed every component before spending the shared budget on any one of them.
    seeds = []
    for slots in groups:
        materials, balances = available.copy(), remaining.copy()
        picked, score = [], zero
        for slot in slots:
            for batch, gain in options[slot]:
                if _fits(batch, materials, balances):
                    materials.subtract(batch.costs)
                    balances.subtract(batch.shares)
                    picked.append(batch)
                    score = _add(score, gain)
                    break
        seeds.append((tuple(picked), score))

    deadline = perf_counter() + seconds
    nodes = 0
    status = "OPTIMAL"
    for index, slots in enumerate(groups):
        best, high = seeds[index]
        # Relax shared resources: each slot can contribute at most its best option.
        upper = [zero] * (len(slots) + 1)
        for i in reversed(range(len(slots))):
            upper[i] = _add(upper[i + 1], options[slots[i]][0][1])
        if high >= upper[0]:
            continue
        rates = _material_bounds(slots, options)
        # Explicit DFS stack. Visit one alternative at a time, including idle.
        stack: list[tuple[int, int, Counter, Counter, tuple[Batch, ...], tuple]] = [
            (0, 0, available, remaining, (), zero)
        ]
        while stack:
            if nodes >= max_nodes or perf_counter() >= deadline:
                status = "FEASIBLE"
                break
            i, j, materials, balances, picked, score = stack.pop()
            nodes += 1
            if _add(score, upper[i]) <= high:
                continue
            if j == 0 and any(
                _add(score, tuple(value * materials[key] for value in rate)) <= high for key, rate in rates.items()
            ):
                continue
            choices = options[slots[i]]
            if j == len(choices):
                stack.append((i + 1, 0, materials, balances, picked, score))
                continue
            batch, gain = choices[j]
            candidate = _add(score, gain)
            # Remaining alternatives are sorted and cannot beat this bound either.
            if _add(candidate, upper[i + 1]) <= high:
                continue
            stack.append((i, j + 1, materials, balances, picked, score))
            if _fits(batch, materials, balances):
                new_stock, new_balance = materials.copy(), balances.copy()
                new_stock.subtract(batch.costs)
                new_balance.subtract(batch.shares)
                selection = (*picked, batch)
                if candidate > high:
                    best, high = selection, candidate
                stack.append((i + 1, 0, new_stock, new_balance, selection, candidate))
        seeds[index] = best, high
        if status == "FEASIBLE":
            break

    total = zero
    for _, score in seeds:
        total = _add(total, score)
    return Solution(tuple(batch for picked, _ in seeds for batch in picked), total, status, nodes)
