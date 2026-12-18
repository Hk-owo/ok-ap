"""Project executable rounds on private balances without mutating planner state."""

from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from time import perf_counter

from ..data.state import MissingFacts
from ..runtime.demand import Ledger
from ..runtime.models import Action
from ..runtime.validator import validate_queue


@dataclass(frozen=True)
class Estimate:
    action: Action
    start: datetime
    end: datetime


@dataclass
class Segment:
    facts: tuple
    actions: tuple
    rows: tuple
    waiting: bool
    blocked: bool
    deferred: tuple
    incomplete: bool
    shortages: tuple
    solution: object | None = None


def components(ctx):
    """Join demands sharing any possible material or facility, including alternate recipes."""
    groups = []
    for demand in ctx.demands:
        items, buildings = set(), set()
        if demand.scope == "extra":
            items = {demand.item, *ctx.recipes.recipes[demand.recipe_id].inputs}
            buildings.add("workshop")
        pending = [] if items else [demand.item]
        while pending:
            item = pending.pop()
            if item in items:
                continue
            items.add(item)
            for recipe in ctx.recipes.products.get(item, ()):
                buildings.update(recipe.buildings)
                pending.extend(recipe.inputs)
        ids = {demand.id}
        for group in groups.copy():
            keys, inputs, machines = group
            if items & inputs or buildings & machines:
                ids.update(keys)
                items.update(inputs)
                buildings.update(machines)
                groups.remove(group)
        groups.append((ids, items, buildings))
    yield from groups


def _facts(ctx, items, buildings):
    snap = ctx.snapshot
    return (
        snap.run_id,
        ctx.demands,
        ctx.progress,
        ctx.completions,
        ctx.disabled,
        {k: (snap.stock.get(k), ctx.reserve.get(k)) for k in items},
        {b: (snap.slots.get(b), snap.buildings.get(b), b in snap.unavailable) for b in buildings},
        {k: v for k, v in snap.capacity.items() if k[0] in buildings},
    )


def _critical(ctx, action):
    def tail(part):
        seconds = 0
        for rid in part.path[::2]:
            if rid != "order":
                recipe = ctx.recipes.recipes[rid]
                seconds += recipe.seconds * max(1, part.covered // recipe.output)
        return seconds

    return -max(map(tail, action.shares), default=0)


def _project(planner, ctx, plan_input, actions, deadline):
    stock = dict(ctx.snapshot.stock)
    slots = {b: list(ids) for b, ids in ctx.snapshot.slots.items()}
    records = {k: dict(v, derived=[dict(entry) for entry in v["derived"]]) for k, v in ctx.progress.items()}
    pending = list(ctx.completions)
    scopes = {d.id: d.scope for d in ctx.demands}
    reuse = {}
    optional_due = {}
    rows = []
    now = ctx.now
    for _ in range(128):
        for action in actions:
            p = action.params
            n = p["quantity"]
            for share in action.shares:
                Ledger.credit(records[share.demand], share, share.quantity)
            if action.behavior == "submit":
                stock[p["item"]] -= n
                rows.append(Estimate(action, now, now))
                continue
            recipe = ctx.recipes.recipes[p["recipe"]]
            for item, cost in recipe.costs(n).items():
                stock[item] -= cost
            building = action.module
            instance = p.get("instance")
            prefix = f"{building}#{instance}:"
            slot = next(s for s in slots[building] if instance is None or s.startswith(prefix))
            slots[building].remove(slot)
            start = max(
                [now]
                + [
                    due
                    for due, _, _, _, b, s in pending
                    if b == building and (instance is None or (s and s.startswith(prefix)))
                ]
            )
            machine = slot.split(":")[0]
            start = max(start, optional_due.get(machine, now))
            rate = plan_input.rates.get(machine, 1.0)
            end = start + timedelta(seconds=recipe.seconds * (n // recipe.output) * rate)
            rows.append(Estimate(action, start, end))
            # Match Engine.schedule_completion: final goods stay in their slots
            # unless the same demand still needs capacity.
            required = not action.shares or any(s.path or scopes[s.demand] == "order" for s in action.shares)
            remaining = {
                s.demand for s in action.shares if scopes[s.demand] != "long_term" and records[s.demand]["remaining"]
            }
            if not required and (action.best_effort or not remaining):
                optional_due[machine] = end
            else:
                if not required:
                    reuse[action.id] = remaining
                pending.append((end, action.id, recipe.item, n, building, slot))
        pending = [p for p in pending if p[1] not in reuse or any(records[k]["remaining"] for k in reuse[p[1]])]
        if not pending and not any(
            d.scope not in ("long_term", "extra") and records[d.id]["remaining"] for d in ctx.demands
        ):
            return tuple(rows), False
        if not pending:
            return tuple(rows), False
        if perf_counter() >= deadline or len(rows) >= 512:
            break
        now = max(now, min(p[0] for p in pending))
        for due, _, item, n, b, slot in pending:
            if due <= now:
                stock[item] = stock.get(item, 0) + n
                if slot and slot not in slots[b]:
                    slots[b].append(slot)
        pending = [p for p in pending if p[0] > now]
        snap = replace(ctx.snapshot, stock=stock, slots={b: tuple(ids) for b, ids in slots.items()})
        future = replace(ctx, snapshot=snap, progress=records, now=now, completions=tuple(sorted(pending)), queue=())
        try:
            actions, _ = planner._round(future, plan_input, preview=True)
            validate_queue(future, actions, ())
        except MissingFacts:
            return tuple(rows), False
    return tuple(rows), True


class Timeline:
    def __init__(self):
        self.parts = {}

    @property
    def rows(self):
        return tuple(sorted((row for part in self.parts.values() for row in part.rows), key=lambda row: row.start))

    def plan(self, planner, ctx, plan_input):
        from .planner import PlanOutput

        parts = {}
        deadline = perf_counter() + 0.15
        for ids, items, buildings in components(ctx):
            key = frozenset(ids)
            local = replace(
                ctx,
                demands=tuple(d for d in ctx.demands if d.id in ids),
                progress={k: ctx.progress[k] for k in ids},
                completions=tuple(p for p in ctx.completions if p[4] in buildings),
            )
            facts = (
                *_facts(local, items, buildings),
                plan_input.skipped.intersection(ids),
                tuple((k, value) for k, value in plan_input.rates.items() if k.split("#")[0] in buildings),
            )
            old = self.parts.get(key)
            if old and old.facts == facts:
                if (old.incomplete and not old.rows and perf_counter() < deadline) or any(
                    row.start < ctx.now for row in old.rows
                ):
                    old.rows, old.incomplete = _project(planner, local, plan_input, old.actions, deadline)
                parts[key] = old
                continue
            actions, meta = planner._round(local, plan_input)
            rows, incomplete = _project(planner, local, plan_input, actions, deadline)
            alternate = tuple(
                sorted(
                    actions,
                    key=lambda a: (
                        a.best_effort,
                        "unit_price" in a.params,
                        a.behavior == "submit",
                        _critical(local, a),
                    ),
                )
            )
            if alternate != actions and not incomplete and perf_counter() < deadline:
                trial, partial = _project(planner, local, plan_input, alternate, deadline)
                if not partial and max(r.end for r in trial) < max(r.end for r in rows):
                    rows, actions = trial, alternate
            parts[key] = Segment(
                facts,
                actions,
                rows,
                meta["waiting"],
                meta["blocked_by_slots"],
                tuple(meta["deferred"]),
                incomplete,
                tuple(meta["shortages"]),
                meta["solution"],
            )
        self.parts = parts
        actions = [a for s in parts.values() for a in s.actions]
        actions.sort(
            key=lambda a: (
                a.best_effort,
                "unit_price" in a.params,
                a.behavior == "submit",
                a.module,
                a.params.get("instance", 0),
            )
        )
        timeline_rows = tuple(sorted((row for part in parts.values() for row in part.rows), key=lambda row: row.start))
        return PlanOutput(
            actions=tuple(actions),
            timeline_rows=timeline_rows,
            timeline_incomplete=any(s.incomplete for s in parts.values()),
            waiting=any(s.waiting for s in parts.values()),
            blocked_by_slots=any(s.blocked for s in parts.values()),
            deferred=tuple(d for s in parts.values() for d in s.deferred),
            shortages=tuple(d for s in parts.values() for d in s.shortages),
            solution=next((s.solution for s in parts.values() if s.solution is not None), None),
        )

    def retime(self, planner, plan_input, machine):
        """Reproject the affected component only. Never replace its executable actions."""
        context = plan_input.context
        deadline = perf_counter() + 0.25
        for ids, _, buildings in components(context):
            part = self.parts.get(frozenset(ids))
            if not part or machine.split("#")[0] not in buildings or part.actions:
                continue
            local = replace(
                context,
                demands=tuple(d for d in context.demands if d.id in ids),
                progress={k: context.progress[k] for k in ids},
                completions=tuple(row for row in context.completions if row[4] in buildings),
            )
            part.rows, part.incomplete = _project(planner, local, plan_input, (), deadline)
            part.facts = ()
        return self.rows

    def confirm(self, action, result, now):
        for part in self.parts.values():
            if action not in part.actions:
                continue
            part.facts = ()
            part.actions = tuple(a for a in part.actions if a.id != action.id)
            if result.status != "SUCCESS":
                part.rows = ()
                return
            match = next((r for r in part.rows if r.action.id == action.id), None)
            if match is None:
                return
            delta = max(timedelta(), now - match.start)
            part.rows = tuple(
                replace(r, start=r.start + delta, end=r.end + delta) if delta and r.start >= match.start else r
                for r in part.rows
                if r.action.id != action.id
            )
            return
