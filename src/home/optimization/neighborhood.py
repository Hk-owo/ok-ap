# Copyright 2010-2025 Google LLC
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Adapted from ortools/sat/cp_model_lns.cc, RelaxGivenVariables.
# Python version pins complete intervals and absences outside each neighborhood.
"""Local repairs use stable positional IDs and inventory at the original epoch."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import replace
from math import sqrt
from random import Random

from .limits import TimeLimit
from .list_schedule import list_schedule
from .local_search import tabu
from .model import Problem, Solution
from .search import _check, _validate_hint, solve


def _indices(problem: Problem, ids: Iterable[int]):
    result = set(ids)
    if any(type(i) is not int or not 0 <= i < len(problem.tasks) for i in result):
        raise ValueError("invalid task index")
    return result


def reschedule(
    problem: Problem,
    previous: Solution,
    *,
    now: int,
    changed: Iterable[int],
    node_limit: int | None = 10000,
    limit: TimeLimit | None = None,
) -> Solution:
    """Freeze starts before now, relax changed future tasks, new tasks and descendants.

    Supply updated modes and matching observed intervals for work already running.
    Unchanged tasks retain their previous placements, including absences.
    Use the original initial inventory because fixed events are replayed.
    """
    if previous.makespan is None or len(previous.intervals) > len(problem.tasks) or type(now) is not int or now < 0:
        raise ValueError("invalid prior schedule or time")
    relaxed = _indices(problem, changed) | set(range(len(previous.intervals), len(problem.tasks)))
    children = [[] for _ in problem.tasks]
    for i, t in enumerate(problem.tasks):
        for p in _indices(problem, t.predecessors):
            children[p].append(i)
    todo = list(relaxed)
    while todo:
        for child in children[todo.pop()]:
            if child not in relaxed:
                todo.append(child)
                relaxed.add(child)
    pins = {i: j for i, j in enumerate(previous.intervals) if i not in relaxed or (j is not None and j.start < now)}
    tasks = tuple(t if i in pins else replace(t, release=max(now, t.release)) for i, t in enumerate(problem.tasks))
    return solve(
        replace(problem, tasks=tasks),
        fixed=pins,
        node_limit=node_limit,
        limit=limit,
        hint=dict(enumerate(previous.intervals)),
    )


def _window(ids: list[int], difficulty: float, rng: Random):
    length = min(len(ids), max(1, round(difficulty * len(ids))))
    offset = rng.randrange(len(ids) - length + 1)
    return ids[offset : offset + length]


def _neighborhood(problem: Problem, best: Solution, pool: list[int], difficulty: float, rng: Random, kind: int):
    # SchedulingTimeWindowNeighborhoodGenerator / SchedulingResourceWindowsNeighborhoodGenerator.
    jobs = {i: best.intervals[i] for i in pool}
    ordered = [i for _, i in sorted((j.start, i) for i, j in jobs.items() if j is not None)]
    if not ordered or kind == 0:
        return set(rng.sample(pool, min(len(pool), max(1, round(len(pool) * difficulty)))))
    if kind == 1:
        return set(_window(ordered, difficulty, rng))
    lines = defaultdict(list)
    for i in ordered:
        j = jobs[i]
        if j is not None:
            lines[j.machine].append(i)
    groups = list(lines.values())
    groups.extend([i for i in ordered if r.demands.get(i, 0)] for r in problem.resources)
    return {i for group in groups if group for i in _window(group, difficulty, rng)}


def improve(
    problem: Problem,
    initial: Solution,
    *,
    rounds: int = 20,
    size: int = 6,
    seed: int = 0,
    locked: Iterable[int] = (),
    node_limit: int = 500,
    limit: TimeLimit | None = None,
    tabu_rounds: int = 4,
    dispatch: bool = False,
) -> Solution:
    """Adaptive random, time and resource windows followed by critical-path moves.

    Each LNS round and the entire tabu phase get node_limit trials each.
    All phases share the same cooperative time limit. Zero tabu_rounds disables tabu.
    Dispatch mode fixes quantities and uses event replay instead of exact
    repairs. With a deadline, up to node_limit windows can be explored.
    """
    limit = limit or TimeLimit()
    if type(tabu_rounds) is not int or tabu_rounds < 0:
        raise ValueError("invalid tabu rounds")
    if any(type(v) is not int or v < 1 for v in (rounds, size, node_limit)):
        raise ValueError("invalid search limits")
    if initial.makespan is None or len(initial.intervals) != len(problem.tasks):
        raise ValueError("expected a complete incumbent")
    frozen = _indices(problem, locked)
    pool = [i for i in range(len(problem.tasks)) if i not in frozen]
    rng = Random(seed)
    hint = dict(enumerate(initial.intervals))
    _check(problem, hint)
    best = _validate_hint(problem, hint, {})
    if best is None:
        raise ValueError("incumbent violates constraints")
    if dispatch:
        if frozen:
            raise ValueError("dispatch repair cannot move pinned intervals")
        return _improve_dispatch(problem, best, rng, limit, rounds, size, tabu_rounds, node_limit)
    nodes = 0
    difficulty = min(1.0, size / max(1, len(pool)))
    for step in range(rounds):
        if not pool or limit.reached():
            break
        relaxed = _neighborhood(problem, best, pool, difficulty, rng, step % 3)
        pins = {i: j for i, j in enumerate(best.intervals) if i not in relaxed}
        result = solve(problem, fixed=pins, node_limit=node_limit, limit=limit, hint=dict(enumerate(best.intervals)))
        nodes += result.nodes
        if result.makespan is not None and result.score > best.score:
            best = result
        if not pins and result.status == "optimal":
            return replace(result, nodes=nodes)
        # ortools/util/adaptative_parameter_value.h, Increase/Decrease.
        factor = 1 + 1 / sqrt(step + 2)
        if result.status in ("optimal", "infeasible"):
            difficulty = min(1 - (1 - difficulty) / factor, difficulty * factor)
        else:
            difficulty = max(difficulty / factor, 1 - (1 - difficulty) * factor)
    best = replace(best, status="feasible", nodes=nodes)
    if tabu_rounds and pool and not limit.reached():
        return tabu(problem, best, frozen, rng, limit, tabu_rounds, node_limit)
    return best


def _improve_dispatch(problem, best, rng, limit, rounds, size, tabu_rounds, node_limit):
    """Relax order within windows, replay the entire mix without branching.

    Outside the window relative priority stays fixed, but times can slide to
    absorb changes to shared inventory. Reserve the last third for tabu.
    """
    pool = [i for i, job in enumerate(best.intervals) if job is not None]
    if not pool:
        return best
    # No reorder can beat the mandatory load on an exclusive machine.
    loads = defaultdict(int)
    for i in pool:
        modes = problem.tasks[i].modes
        if len(modes) == 1:
            loads[modes[0].machine] += modes[0].duration
    if max(loads.values(), default=0) == best.makespan:
        return best
    remaining = limit.remaining_ms()
    window_limit = limit
    if tabu_rounds and remaining is not None:
        window_limit = TimeLimit(remaining * 2 / 3, cancel=limit.reached)
    difficulty = min(1.0, size / len(pool))
    trials = 0
    while trials < (rounds if remaining is None else node_limit) and not window_limit.reached():
        relaxed = sorted(_neighborhood(problem, best, pool, difficulty, rng, trials % 3))
        priorities = [(-job.start, -i) if job else () for i, job in enumerate(best.intervals)]
        shuffled = [priorities[i] for i in relaxed]
        rng.shuffle(shuffled)
        for i, rank in zip(relaxed, shuffled, strict=True):
            priorities[i] = rank
        trial = list_schedule(problem, active=pool, priorities=priorities, limit=window_limit)
        trials += 1
        factor = 1 + 1 / sqrt(trials + 1)
        if trial.makespan is not None and trial.score > best.score:
            best = trial
            difficulty = max(2 / len(pool), difficulty / factor)
        else:
            difficulty = min(1.0, difficulty * factor)
    best = replace(best, nodes=trials)
    if tabu_rounds and not limit.reached():
        return tabu(problem, best, set(), rng, limit, tabu_rounds, node_limit, dispatch=True)
    return best
