# Copyright 2010-2025 Google LLC
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Adapted from ortools/sat/scheduling_local_search.cc. Restricted neighborhood:
# adjacent critical swaps and alternative machine insertions; recompute exact
# start times instead of using cached estimates. Keep presence decisions fixed.
"""Critical-path tabu search for makespan with explicit feasibility checks."""

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import replace
from itertools import pairwise
from random import Random

from .limits import TimeLimit
from .list_schedule import _blocks, list_schedule
from .model import Interval, Mode, Problem, Solution
from .profiles import delays
from .solver import _bounds


def _moves(problem: Problem, jobs: dict[int, Interval], locked: set[int]) -> Iterator[tuple[int, Mode, int]]:
    lines = defaultdict(list)
    previous = {}
    for i in sorted(jobs, key=lambda i: jobs[i].start):
        line = lines[jobs[i].machine]
        if line:
            previous[i] = line[-1]
        line.append(i)
    consumers: dict[int, list[int]] = defaultdict(list)
    producers_at: dict[tuple[int, int], int] = {}
    for r_idx, r in enumerate(problem.reservoirs):
        for p, delta in r.ends.items():
            if delta > 0 and p in jobs:
                producers_at.setdefault((r_idx, jobs[p].end), p)
        for c, delta in r.starts.items():
            if delta < 0 and c in jobs:
                consumers[c].append(r_idx)
    current = max(jobs, key=lambda i: jobs[i].end)
    visited = set()
    while current not in visited:
        visited.add(current)
        job = jobs[current]
        t = problem.tasks[current]
        if current not in locked:
            for mode in t.modes:
                if mode.machine != job.machine:
                    for pos in range(len(lines[mode.machine]) + 1):
                        yield current, mode, pos
                elif mode.duration != job.end - job.start:
                    yield current, mode, lines[job.machine].index(current)
        if job.start == t.release:
            return
        parent = next((p for p in t.predecessors if jobs[p].end == job.start), None)
        if parent is None:
            for r_idx in consumers.get(current, ()):
                cand = producers_at.get((r_idx, job.start))
                if cand is not None and cand not in visited:
                    parent = cand
                    break
        if parent is None:
            parent = previous.get(current)
            if parent is None or jobs[parent].end != job.start:
                return
            if current not in locked and parent not in locked:
                yield current, Mode(job.machine, job.end - job.start), lines[job.machine].index(parent)
        current = parent


def _insert(
    problem: Problem,
    jobs: dict[int, Interval],
    locked: set[int],
    i: int,
    mode: Mode,
    pos: int,
    *,
    replay=None,
    symmetry=None,
):
    lines = defaultdict(list)
    for k in sorted(jobs, key=lambda k: jobs[k].start):
        lines[jobs[k].machine].append(k)
    old = lines[jobs[i].machine]
    old_pos = old.index(i)
    old.pop(old_pos)
    target = lines[mode.machine]
    target.insert(pos, i)
    if replay is not None:
        assert symmetry is not None
        if any(symmetry[k] == symmetry[i] and (k < i) != (j < pos) for j, k in enumerate(target) if k != i):
            return None
        # Plain precedence bounds start consumers before their inputs arrive.
        # Replay the proposed machine chains against actual delivery events.
        tasks = list(problem.tasks)
        for line in lines.values():
            previous = ()
            for k in line:
                job = jobs[k]
                assigned = mode if k == i else Mode(job.machine, job.end - job.start)
                preds = tasks[k].predecessors
                if previous and previous[0] not in preds:
                    preds = preds + previous
                tasks[k] = replace(tasks[k], optional=False, modes=(assigned,), predecessors=preds)
                previous = (k,)
        trial = list_schedule(replace(problem, tasks=tuple(tasks)), active=jobs, limit=replay)
        if trial.makespan is None:
            return None
        result = {k: trial.intervals[k] for k in jobs}
    else:
        result = _earliest(problem, jobs, locked, i, mode, lines)
        if result is None:
            return None
    if jobs[i].machine != mode.machine:
        return result, (i, mode.machine), (i, jobs[i].machine)
    key = (min(i, target[pos + 1]), max(i, target[pos + 1])) if old_pos != pos else (i, i)
    return result, key, key


def _earliest(problem, jobs, locked, i, mode, lines):
    local = {k: index for index, k in enumerate(jobs)}
    edges = tuple((local[a], local[b]) for line in lines.values() for a, b in pairwise(line))
    tasks = []
    modes = []
    for k, j in jobs.items():
        task = problem.tasks[k]
        tasks.append(
            replace(
                task,
                predecessors=tuple(local[p] for p in task.predecessors),
                release=j.start if k in locked else task.release,
                deadline=j.end if k in locked else task.deadline,
            )
        )
        modes.append(mode if k == i else Mode(j.machine, j.end - j.start))
    horizon = max(t.release for t in tasks) + sum(m.duration for m in modes)
    bounds = _bounds(tasks, tuple(modes), edges, horizon)
    if bounds is None:
        return None
    starts, _ = bounds
    result = {
        k: Interval(m.machine, start, start + m.duration) for k, m, start in zip(jobs, modes, starts, strict=True)
    }
    if delays(problem, result) is not None:
        return None
    return result


def tabu(
    problem: Problem,
    initial: Solution,
    locked: set[int],
    rng: Random,
    limit: TimeLimit,
    rounds: int,
    budget: int,
    *,
    dispatch=False,
):
    jobs = {i: j for i, j in enumerate(initial.intervals) if j is not None}
    if not jobs:
        return initial
    symmetry = None
    if dispatch:
        _, _, classes = _blocks(problem)
        symmetry = {i: group[0] for group in classes.values() for i in group}
    best = initial
    expiry = {}
    nodes = 0
    baseline = 10 + sum(not problem.tasks[i].predecessors for i in jobs) // len({j.machine for j in jobs.values()})
    tenure = rng.randint(max(5, baseline // 2), baseline * 3 // 2)
    for step in range(rounds):
        if nodes >= budget or limit.reached():
            break
        choice = None
        for i, mode, pos in _moves(problem, jobs, locked):
            if nodes >= budget or limit.reached():
                break
            nodes += 1
            move = _insert(problem, jobs, locked, i, mode, pos, replay=limit if dispatch else None, symmetry=symmetry)
            if move is None:
                continue
            candidate, key, reverse = move
            span = max(j.end for j in candidate.values())
            # Aspiration overrides tabu for a new global best. If boxed in,
            # take the best tabu fallback. Random ties diversify equal moves.
            forbidden = expiry.get(key, 0) > step and span >= (best.makespan or 0)
            rank = forbidden, span, rng.random()
            if choice is None or rank < choice[0]:
                choice = rank, candidate, reverse
        if choice is None:
            break
        _, jobs, reverse = choice
        expiry[reverse] = step + rng.randint(tenure, tenure + tenure // 2)
        if max(j.end for j in jobs.values()) < (best.makespan or 0):
            best = replace(best, intervals=tuple(jobs.get(k) for k in range(len(problem.tasks))), status="feasible")
    return replace(best, nodes=initial.nodes + nodes)
