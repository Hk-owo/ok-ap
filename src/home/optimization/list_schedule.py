"""Event-driven dispatch for a fixed production mix with replenishing inventory."""

from collections import defaultdict
from heapq import heapify, heappop, heappush
from itertools import pairwise

from .limits import TimeLimit
from .model import Interval, Problem, Solution
from .search import _check, _reward


def _components(tasks, active, inputs, outputs):
    """Union tasks through *all* eligible machines, material flows and explicit arcs."""
    parent = {i: i for i in active}
    owners = {}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in active:
        keys = [m.machine for m in tasks[i].modes]
        keys.extend(k for k, _ in inputs[i] + outputs[i])
        for key in keys:
            parent[root(i)] = root(owners.setdefault(key, i))
        for p in tasks[i].predecessors:
            parent[root(i)] = root(p)
    groups = defaultdict(list)
    for i in active:
        groups[root(i)].append(i)
    return groups.values()


def _blocks(problem):
    tasks = problem.tasks
    inputs = [[] for _ in tasks]
    outputs = [[] for _ in tasks]
    for k, r in enumerate(problem.reservoirs):
        if r.maximum is not None or any(n < 0 for n in r.ends.values()):
            raise ValueError("expected replenishing inventory without an upper bound")
        for i, n in r.starts.items():
            if n:
                inputs[i].append((k, -n))
        for i, n in r.ends.items():
            if n:
                outputs[i].append((k, n))

    referenced = {p for t in tasks for p in t.predecessors}
    classes = defaultdict(list)
    for i, t in enumerate(tasks):
        key = i if i in referenced else (t, tuple(inputs[i]), tuple(outputs[i]))
        classes[key].append(i)
    return inputs, outputs, classes


def list_schedule(
    problem: Problem, *, active=None, priorities=None, limit: TimeLimit | None = None, partial: bool = False
) -> Solution:
    """Dispatch every selected block. Larger priority tuples run first.

    The caller chooses optional quantities. Equal blocks use the lowest IDs
    first, even across parallel machines. A stalled heuristic proves nothing.
    """
    unknown = Solution("unknown", (), (), 0)
    if limit and limit.reached():
        return unknown
    _check(problem, {})
    tasks = problem.tasks
    if problem.resources:
        raise ValueError("list scheduling requires unary machines")
    selected = set(range(len(tasks))) if active is None else set(active)
    if any(not t.optional and i not in selected for i, t in enumerate(tasks)):
        return unknown
    inputs, outputs, classes = _blocks(problem)
    following = {}
    heads = []
    ids = []
    for group in classes.values():
        prefix = group[: sum(i in selected for i in group)]
        if prefix:
            heads.append(prefix[0])
            ids.extend(prefix)
            following.update(pairwise(prefix))
    if len(ids) != len(selected) or any(p not in selected for i in ids for p in tasks[i].predecessors):
        return unknown
    jobs = [None] * len(tasks)
    levels = [r.initial - r.minimum for r in problem.reservoirs]
    first = set(heads)

    def dispatch(group):
        if limit and limit.reached():
            return False
        # Each component owns its event clock. Process deliveries and machine
        # completions before starting any consumers at that timestamp.
        keys = {k for i in group for k, _ in inputs[i] + outputs[i]}
        arrivals = [(t, k, n) for k in keys for t, n in problem.reservoirs[k].arrivals.items()]
        heapify(arrivals)
        free_at = []
        busy = {}
        wake = []
        waiting = defaultdict(list)
        children = defaultdict(list)
        pending = {}
        ready = []
        queued = defaultdict(list)
        sleeping = set()
        pools = {i: tuple(m.machine for m in tasks[i].modes) for i in group}
        releases = []
        now = 0

        def enqueue(i):
            if tasks[i].release > now:
                heappush(releases, (tasks[i].release, i))
            else:
                rank = priorities[i] if priorities else ()
                pool = pools[i]
                queue = queued[pool]
                entry = (tuple(-v for v in rank), i)
                heappush(queue, entry)
                if queue[0] == entry and pool not in sleeping:
                    heappush(ready, entry)

        def supply(k, n):
            levels[k] += n
            queue = waiting[k]
            while queue and queue[0][0] <= levels[k]:
                enqueue(heappop(queue)[1])

        for i in group:
            pending[i] = len(tasks[i].predecessors)
            for p in tasks[i].predecessors:
                children[p].append(i)
            if i in first and not pending[i]:
                enqueue(i)
        left = len(group)
        while left:
            if limit and limit.reached():
                return False
            while arrivals and arrivals[0][0] <= now:
                _, k, n = heappop(arrivals)
                supply(k, n)
            while free_at and free_at[0][0] <= now:
                _, machine, i = heappop(free_at)
                del busy[machine]
                for k, n in outputs[i]:
                    supply(k, n)
                for child in children[i]:
                    pending[child] -= 1
                    if not pending[child] and child in first:
                        enqueue(child)
            while releases and releases[0][0] <= now:
                enqueue(heappop(releases)[1])
            while wake and wake[0][0] <= now:
                pool = heappop(wake)[1]
                sleeping.remove(pool)
                heappush(ready, queued[pool][0])
            while ready and left:
                if limit and limit.reached():
                    return False
                entry = heappop(ready)
                i = entry[1]
                pool = pools[i]
                queue = queued[pool]
                # Only the best candidate for an eligible set needs to wake
                # on a machine release. Discard stale heap promotions lazily.
                if pool in sleeping or not queue or queue[0] != entry:
                    continue
                task = tasks[i]
                mode = min((m for m in task.modes if m.machine not in busy), key=lambda m: m.duration, default=None)
                if mode is None:
                    sleeping.add(pool)
                    heappush(wake, (min(busy[m] for m in pool), pool))
                    continue
                heappop(queue)
                if queue:
                    heappush(ready, queue[0])
                missing = next(((k, cost) for k, cost in inputs[i] if levels[k] < cost), None)
                if missing is not None:
                    k, cost = missing
                    heappush(waiting[k], (cost, i))
                    continue
                end = now + mode.duration
                if task.deadline is not None and end > task.deadline:
                    return False
                for k, cost in inputs[i]:
                    if cost < 0:
                        supply(k, -cost)
                    else:
                        levels[k] -= cost
                jobs[i] = Interval(mode.machine, now, end)
                busy[mode.machine] = end
                heappush(free_at, (end, mode.machine, i))
                left -= 1
                if i in following:
                    enqueue(following[i])
            if left:
                if not (arrivals or free_at or wake or releases):
                    if partial and all(tasks[i].optional for i in group if jobs[i] is None):
                        break
                    return False
                now = min(q[0][0] for q in (arrivals, free_at, wake, releases) if q)
        return True

    for group in _components(tasks, ids, inputs, outputs):
        if not dispatch(group):
            return unknown
    scheduled = [i for i in ids if jobs[i] is not None]
    return Solution("feasible", tuple(jobs), _reward(problem, scheduled), 0)
