# Copyright 2010-2025 Google LLC
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Adapted from ortools/sat/disjunctive.cc (DisjunctiveWithTwoItems::Propagate,
# DisjunctiveOverloadChecker::Propagate, DisjunctiveDetectablePrecedences::Propagate)
# and scheduling_helpers.cc (TaskIsBeforeOrIsOverlapping). Fixed-duration Python
# specialization with independent branch-and-bound search, no SAT reason tracking.
"""Flexible job shop: choose exactly one mode per task and minimize makespan."""

from collections import defaultdict
from collections.abc import Sequence
from graphlib import CycleError, TopologicalSorter
from itertools import product

from .limits import TimeLimit
from .model import Interval, Mode, Result, Task


def _validate(tasks: Sequence[Task], *, allow_optional: bool = False):
    for task in tasks:
        if task.optional and not allow_optional:
            raise ValueError("use solve(Problem(...)) for optional tasks")
        if not task.modes or any(not m.machine or type(m.duration) is not int or m.duration <= 0 for m in task.modes):
            raise ValueError("each task requires a machine and a positive integer duration per mode")
        if (
            type(task.release) is not int
            or task.release < 0
            or (task.deadline is not None and (type(task.deadline) is not int or task.deadline < 0))
        ):
            raise ValueError("time bounds must be nonnegative integers")
        if any(type(p) is not int or not 0 <= p < len(tasks) for p in task.predecessors):
            raise ValueError("invalid predecessor index")


def _bounds(
    tasks: Sequence[Task],
    modes: tuple[Mode, ...],
    edges: tuple[tuple[int, int], ...],
    horizon: int,
    floors: Sequence[int] = (),
):
    parents = [set(t.predecessors) for t in tasks]
    for before, after in edges:
        parents[after].add(before)
    try:
        order = tuple(TopologicalSorter(dict(enumerate(parents))).static_order())
    except CycleError:
        return None

    starts = list(floors) if floors else [t.release for t in tasks]
    latest = [
        min(horizon, t.deadline if t.deadline is not None else horizon) - m.duration
        for t, m in zip(tasks, modes, strict=True)
    ]
    by_machine: dict[str, list[int]] = defaultdict(list)
    for i, m in enumerate(modes):
        by_machine[m.machine].append(i)
    unary = [group for group in by_machine.values() if len(group) > 1]

    def propagate_precedences() -> bool:
        for i in order:
            for p in parents[i]:
                starts[i] = max(starts[i], starts[p] + modes[p].duration)
            if starts[i] > latest[i]:
                return False
        for i in reversed(order):
            for p in parents[i]:
                latest[p] = min(latest[p], latest[i] - modes[p].duration)
            if starts[i] > latest[i]:
                return False
        return True

    if not propagate_precedences():
        return None
    if unary:
        for _ in range(max(4, len(tasks))):
            changed = False
            for group in unary:
                # DisjunctiveOverloadChecker::PropagateSubwindow + TaskSet::ComputeEndMin
                # (ortools/sat/disjunctive.cc): add tasks by increasing end_max and check
                # exact minimum completion time over every end_max prefix.
                by_end_max = sorted(group, key=lambda i: latest[i] + modes[i].duration)
                active: list[int] = []
                for task_idx in by_end_max:
                    start_t = starts[task_idx]
                    pos = len(active)
                    active.append(task_idx)
                    while pos > 0 and starts[active[pos - 1]] > start_t:
                        active[pos] = active[pos - 1]
                        pos -= 1
                    active[pos] = task_idx
                    end_min = -1
                    for a_idx in active:
                        s_a = starts[a_idx]
                        d_a = modes[a_idx].duration
                        end_min = s_a + d_a if s_a >= end_min else end_min + d_a
                    if end_min > latest[task_idx] + modes[task_idx].duration:
                        return None
                ordered = active
                # DisjunctiveDetectablePrecedences: if i cannot precede j, then j must precede i.
                for a_pos in range(len(ordered)):
                    i = ordered[a_pos]
                    dur_i = modes[i].duration
                    for b_pos in range(a_pos + 1, len(ordered)):
                        j = ordered[b_pos]
                        dur_j = modes[j].duration
                        i_before_j = starts[i] + dur_i <= latest[j]
                        j_before_i = starts[j] + dur_j <= latest[i]
                        if not i_before_j and not j_before_i:
                            return None
                        if not i_before_j:
                            new_start = starts[j] + dur_j
                            if new_start > starts[i]:
                                starts[i] = new_start
                                changed = True
                            new_latest = latest[i] - dur_j
                            if new_latest < latest[j]:
                                latest[j] = new_latest
                                changed = True
                        elif not j_before_i:
                            new_start = starts[i] + dur_i
                            if new_start > starts[j]:
                                starts[j] = new_start
                                changed = True
                            new_latest = latest[j] - dur_i
                            if new_latest < latest[i]:
                                latest[i] = new_latest
                                changed = True
                        if starts[i] > latest[i] or starts[j] > latest[j]:
                            return None
            if not changed:
                break
            if not propagate_precedences():
                return None
    if any(starts[p] + modes[p].duration > starts[i] for i in order for p in parents[i]):
        return None
    return starts, latest


def _conflict(modes: tuple[Mode, ...], starts: list[int], latest: list[int]):
    # On a unary machine, some adjacent pair must overlap if any pair overlaps.
    previous: dict[str, int] = {}
    branch = None
    for j in sorted(range(len(modes)), key=starts.__getitem__):
        machine = modes[j].machine
        i = previous.get(machine)
        previous[machine] = j
        if i is None or starts[i] + modes[i].duration <= starts[j]:
            continue
        # A before B is impossible if even A's earliest end exceeds B's latest start.
        forward = starts[i] + modes[i].duration <= latest[j]
        backward = starts[j] + modes[j].duration <= latest[i]
        if not forward and not backward:
            return ()
        if not backward:
            return ((i, j),)
        if not forward:
            return ((j, i),)
        branch = ((i, j), (j, i))
    return branch


def _seed(tasks: Sequence[Task], order: tuple[int, ...], limit: TimeLimit | None = None):
    free = defaultdict(int)
    result = {}
    for count, i in enumerate(order):
        if not count % 128 and limit is not None and limit.reached():
            return ()
        task = tasks[i]
        ready = max((result[p].end for p in task.predecessors), default=0)
        options = []
        for m in task.modes:
            start = max(ready, task.release, free[m.machine])
            options.append((start + m.duration, start, m.machine))
        end, start, machine = min(options)
        if task.deadline is not None and end > task.deadline:
            return ()
        free[machine] = end
        result[i] = Interval(machine, start, end)
    return tuple(result[i] for i in range(len(tasks)))


def schedule(tasks: Sequence[Task], *, node_limit: int | None = 10000, limit: TimeLimit | None = None) -> Result:
    """Return intervals in input order. None removes the node budget (exponential worst case).

    Each machine processes one interval at a time. Deadlines constrain completion.
    A feasible result is an incumbent without an optimality proof. Unknown means
    the budget was exhausted before finding a solution or proving infeasibility.
    """
    if limit is not None and limit.reached():
        return Result("unknown", (), 0)
    _validate(tasks)
    if node_limit is not None and (type(node_limit) is not int or node_limit <= 0):
        raise ValueError("node_limit must be positive or None")
    if not tasks:
        return Result("optimal", (), 0)
    if limit is not None and limit.reached():
        return Result("unknown", (), 0)
    try:
        order = tuple(TopologicalSorter({i: t.predecessors for i, t in enumerate(tasks)}).static_order())
    except CycleError:
        return Result("infeasible", (), 0)

    if limit is not None and limit.reached():
        return Result("unknown", (), 0)
    minimum = [min(m.duration for m in t.modes) for t in tasks]
    machines = {m.machine for t in tasks for m in t.modes}
    lower = (sum(minimum) + len(machines) - 1) // len(machines)
    earliest = [t.release for t in tasks]
    for i in order:
        for p in tasks[i].predecessors:
            earliest[i] = max(earliest[i], earliest[p] + minimum[p])
        lower = max(lower, earliest[i] + minimum[i])

    best = _seed(tasks, order, limit)
    if limit is not None and limit.reached():
        return Result("feasible" if best else "unknown", best, 0)
    horizon = max(t.release for t in tasks) + sum(max(m.duration for m in t.modes) for t in tasks)
    if best:
        horizon = max(j.end for j in best) - 1
    if horizon < lower:
        return Result("optimal", best, 0)

    nodes = 0
    choices = [sorted(set(t.modes), key=lambda m: (m.duration, m.machine)) for t in tasks]
    for modes in product(*choices):
        loads = defaultdict(int)
        for mode in modes:
            loads[mode.machine] += mode.duration
        load = max(loads.values())
        stack: list[tuple[tuple[int, int], ...]] = [()]
        while stack:
            if (node_limit is not None and nodes >= node_limit) or (limit is not None and limit.reached()):
                return Result("feasible" if best else "unknown", best, nodes)
            nodes += 1
            if load > horizon:
                break
            edges = stack.pop()
            bounds = _bounds(tasks, modes, edges, horizon)
            if bounds is None:
                continue
            starts, latest = bounds
            alternatives = _conflict(modes, starts, latest)
            if alternatives is not None:
                stack.extend((*edges, edge) for edge in reversed(alternatives))
                continue
            best = tuple(Interval(m.machine, s, s + m.duration) for m, s in zip(modes, starts, strict=True))
            horizon = max(j.end for j in best) - 1
            if horizon < lower:
                return Result("optimal", best, nodes)
    return Result("optimal" if best else "infeasible", best, nodes)
