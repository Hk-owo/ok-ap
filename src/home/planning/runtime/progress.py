"""Publish immutable, run-local views from the engine thread for the terminal."""

from collections import deque
from dataclasses import dataclass
from datetime import datetime

from .models import Action, ActionResult


@dataclass(frozen=True)
class Step:
    action: Action
    targets: tuple[str, ...]
    result: ActionResult | None = None
    at: datetime | None = None


@dataclass(frozen=True)
class RunView:
    phase: str
    current: Step | None = None
    planned: tuple = ()
    running: tuple = ()
    daily: tuple = ()
    remaining: tuple = ()
    history: tuple = ()
    reason: str = ""
    deferred: tuple = ()
    received: tuple = ()
    ready: tuple = ()
    timeline: tuple = ()
    incomplete: bool = False
    shortages: tuple = ()
    measured: tuple = ()


class RunProgress:
    def __init__(self):
        self.terminal = None
        self.history = deque(maxlen=100)
        self.view = RunView("starting")

    def phase(self, phase, reason=""):
        self.view = RunView(phase, history=tuple(self.history), reason=reason)

    def publish(self, engine, phase, action=None, result=None, reason=""):
        def step(a, receipt=None):
            targets = tuple(dict.fromkeys(engine.ledger.demands[s.demand].item for s in a.shares))
            return Step(a, targets, receipt, engine.clock() if receipt else None)

        if result is not None:
            self.history.appendleft(step(action, result))
        current = step(action) if action is not None and result is None else None
        queued = {a.id for a in engine.queue}
        if action:
            queued.add(action.id)
        rs = engine.run_state
        daily = tuple(step(a) for a in rs.daily.values() if a.id not in queued)
        remaining = tuple(
            (d.item, rec["remaining"])
            for d in engine.ledger.demands.values()
            if d.scope != "extra" and (rec := engine.ledger.records[d.id])["remaining"]
        )
        self.view = RunView(
            phase,
            current,
            () if phase == "finished" else tuple(map(step, engine.queue)),
            tuple(sorted(engine.completions)),
            daily,
            remaining,
            tuple(self.history),
            reason,
            tuple(rs.deferred),
            tuple(self.terminal.received.items()) if self.terminal else (),
            tuple(engine.ready_to_collect),
            tuple((step(row.action), row.start, row.end) for row in rs.timeline_rows),
            bool(rs.timeline_incomplete),
            tuple(rs.shortages),
            tuple((key, f"{p.made}/{p.runs}") for key, p in engine.probes.items() if p.checked),
        )
