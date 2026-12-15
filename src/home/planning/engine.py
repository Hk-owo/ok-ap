"""Single-owner dispatch at building boundaries, with durable settlement before callbacks."""

import logging
from datetime import datetime
from time import perf_counter

from src.core.user_data import HOME_PROGRESS
from src.home.data.state import HomeState, MissingFacts

from .demand import Ledger
from .events import EventEdges
from .loader import planner_package, read_plans
from .models import Context, Event, QueueChange, frozen
from .registry import ActionRegistry
from .validator import check_wait, checked_result, validate_queue

log = logging.getLogger(__name__)


class Engine:
    def __init__(
        self,
        state,
        recipes,
        ledger,
        planner,
        execute,
        *,
        clock=datetime.now,
        reserve=None,
        disabled=(),
        stopped=lambda: False,
    ):
        if state.account != ledger.account:
            raise ValueError("account changed")
        self.state, self.recipes, self.ledger, self.planner = state, recipes, ledger, planner
        self.execute, self.clock, self.stopped = execute, clock, stopped
        self.reserve = frozen(reserve or {})
        if any(type(n) is not int or n < 0 for n in self.reserve.values()):
            raise ValueError("invalid reserve")
        self.disabled = frozenset(disabled)
        self.queue = ()
        self.edges = EventEdges()
        self.wait = None
        self.done = False
        self.empty = False
        self.serial = 0
        self.observed = 0

    def context(self):
        return Context(
            self.state.snapshot(),
            self.recipes,
            tuple(self.ledger.demands.values()),
            frozen(self.ledger.records),
            self.queue,
            self.reserve,
            self.disabled,
        )

    def replace(self, actions):
        actions = tuple(actions)
        validate_queue(self.context(), actions, self.ledger.seen)
        if isinstance(self.execute, ActionRegistry):
            for action in actions:
                self.execute.resolve(action)
        self.queue = actions
        self.wait = None
        if actions:
            self.empty = False

    def replan(self, initial=False):
        start = perf_counter()
        for attempt in range(2):
            try:
                snap = self.state.refresh_all() if initial or attempt else self.state.refresh_partial("planning")
                self.replace(self.planner.generate(self.context()))
                self.observed = snap.version
                log.info(
                    "home run=%s version=%s actions=%s planning_ms=%.2f",
                    snap.run_id,
                    snap.version,
                    len(self.queue),
                    (perf_counter() - start) * 1000,
                )
                return
            except MissingFacts:
                if attempt:
                    raise

    def apply(self, change):
        kind = change.kind
        if kind == "KEEP":
            return
        if kind == "STOP":
            self.done = True
            self.queue = ()
            self.wait = None
            log.info("home stop %s", change.reason)
        elif kind == "WAIT":
            check_wait(change)
            self.wait = change
        elif kind == "REPLAN":
            self.replan()
        elif kind == "REPLACE":
            self.replace(change.actions)
        elif kind == "REMOVE":
            if not set(change.ids) <= {a.id for a in self.queue}:
                raise ValueError("unknown action")
            self.replace(a for a in self.queue if a.id not in change.ids)
        elif kind in ("PREPEND", "APPEND"):
            extra = []
            for a in change.actions:
                if not any(
                    (v.module, v.behavior, v.params, v.shares) == (a.module, a.behavior, a.params, a.shares)
                    for v in (*self.queue, *extra)
                ):
                    extra.append(a)
            self.replace((*extra, *self.queue) if kind == "PREPEND" else (*self.queue, *extra))
        else:
            raise ValueError(f"invalid queue change {kind}")

    def notify(self, kind, target="", payload=None):
        self.serial += 1
        event = Event(f"{kind}-{self.serial}", kind, target, self.state.snapshot().version, payload or {})
        self.handle(event)

    def handle(self, event):
        change = self.planner.on_event(self.context(), event)
        log.info("home event=%s target=%s change=%s reason=%s", event.id, event.target, change.kind, change.reason)
        self.apply(change)

    def reset(self):
        changed = self.ledger.reset(self.clock())
        if changed:
            self.replace(())
            self.empty = False
            self.notify("CYCLE_RESET", payload={"demands": tuple(changed)})
        return bool(changed)

    def observe(self, scope):
        try:
            snap = self.state.refresh_partial(scope)
        except MissingFacts:
            snap = self.state.refresh_all()
        if snap.version != self.observed:
            self.observed = snap.version
            self.notify("DATA_CHANGED", payload={"scope": scope})
        while not self.done:
            event = self.edges.next(self.planner.detect_events(self.context()))
            if event is None:
                break
            self.handle(event)

    def dispatch(self):
        if self.done or self.state.account != self.ledger.account:
            raise RuntimeError("inactive home run")
        validate_queue(self.context(), self.queue, self.ledger.seen)
        action = self.queue[0]
        if action.blocked:
            raise ValueError("blocked action requires a fresh plan")
        self.ledger.begin(action)
        self.queue = self.queue[1:]
        start = perf_counter()
        try:
            result = checked_result(action, self.execute(action))
        except Exception:
            # Keep an evidence gap durable even when the executor throws after a click.
            result = checked_result(action, None)
            self.ledger.settle(result)
            self.done = True
            raise
        self.ledger.settle(result)
        log.info(
            "home run=%s action=%s shares=%s status=%s confirmed=%d elapsed_ms=%.2f",
            self.state.run_id,
            action.id,
            action.shares,
            result.status,
            result.confirmed,
            (perf_counter() - start) * 1000,
        )
        if result.status == "UNKNOWN":
            self.queue = tuple(
                a for a in self.queue if not any(self.ledger.records[s.demand]["paused"] for s in a.shares)
            )
        change = self.planner.on_action_result(self.context(), action, result)
        if not self.reset() and not self.stopped():
            if (
                change.kind == "REPLAN"
                and self.ledger.records
                and all(not r["remaining"] for r in self.ledger.records.values())
            ):
                self.apply(QueueChange("STOP", reason="all demands settled"))
            else:
                self.apply(change)

    def wait_once(self, task):
        wait = self.wait
        if wait is None:
            return
        duration = wait.timeout if wait.timeout is not None else float("inf")
        start = task.active_time()
        for _ in task.loop(time_out=duration, yield_frame=False, raise_if_time_out=False):
            if self.stopped() or self.reset():
                return
            task.sleep(min(wait.check_interval, max(0, duration - (task.active_time() - start))))
            if self.stopped() or self.reset():
                return
            self.observe("wait")
            if self.done or self.wait is not wait:
                return
        self.wait = None
        self.notify("WAIT_TIMEOUT")

    def run(self, task):
        if self.stopped():
            return
        self.replan(initial=True)
        try:
            while not self.done and not self.stopped():
                if self.reset():
                    continue
                if self.wait:
                    self.wait_once(task)
                    continue
                self.observe("dispatch")
                if self.done or self.wait or self.stopped() or self.reset():
                    continue
                if self.queue and self.queue[0].blocked:
                    self.notify("QUEUE_BLOCKED", self.queue[0].id)
                    if not self.wait and self.queue and self.queue[0].blocked:
                        break
                elif self.queue:
                    self.dispatch()
                elif self.empty:
                    break
                else:
                    self.empty = True
                    self.notify("QUEUE_EMPTY")
        finally:
            self.done = True
            self.queue = ()
            self.wait = None


def run_home(
    task,
    account,
    reader,
    recipes,
    execute,
    *,
    plan_ids=(),
    package="default",
    read_orders=None,
    verify_pending=None,
    clock=datetime.now,
    progress_root=HOME_PROGRESS,
    **options,
):
    """Open only a trusted package. The order callback returns (card identity, Demand) pairs."""
    with planner_package(package) as planner:
        plans = read_plans(plan_ids, recipes.products)
        if read_orders:
            orders = {}
            for identity, d in read_orders():
                if d.scope != "order":
                    raise ValueError("expected order")
                orders.setdefault(identity, d)
            if "orders" in plans:
                raise ValueError("reserved plan id")
            plans["orders"] = tuple(orders.values())
        ledger = Ledger(account, plans, clock(), progress_root)
        if verify_pending:
            ledger.recover(verify_pending)
        state = HomeState(account, reader)
        engine = Engine(state, recipes, ledger, planner, execute, clock=clock, **options)
        engine.run(task)
