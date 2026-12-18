"""Single-owner dispatch at building boundaries, with durable settlement before callbacks."""

import heapq
import logging
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from time import perf_counter

from ..data.state import MissingFacts
from ..default_planner.planner import DefaultPlanner, PlanInput
from .models import Action, ActionResult, Context, Event, ProductionMonitor, QueueChange, frozen
from .registry import HOME_COLLECT, PRODUCTION_COLLECT
from .requests import ActionRequests
from .validator import available_slot, check_wait, checked_result, validate_queue

log = logging.getLogger(__name__)

_COALESCE_WINDOW_SECONDS = 10.0


@dataclass
class Probe:
    machine: str
    physical: str
    start: datetime
    submitted: datetime
    runs: int
    seconds: float
    checked: bool = False
    made: int = 0
    stalled: int = 0


@dataclass
class RunState:
    daily: dict[tuple[str, str], Action] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)
    rates: dict[str, float] = field(default_factory=dict)
    skipped: set[str] = field(default_factory=set)
    waiting: bool = False
    rechecked_after_empty: bool = False
    pending_collection: bool = False
    blocked_by_slots: bool = False
    tried_collect_for_slots: bool = False
    collecting_for_slots: bool = False
    rechecked_facilities: bool = False
    verify_terminal: bool = False
    visit_error: str | None = None
    timeline_rows: tuple = ()
    timeline_incomplete: bool = False
    deferred: tuple = ()
    shortages: tuple = ()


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
        requests: ActionRequests | None = None,
        timer=perf_counter,
        progress=None,
        before_action=None,
        monitor: ProductionMonitor | None = None,
        slot_limits=None,
        daily=(),
        timings=None,
        verify_terminal: bool = False,
        log_fn=None,
    ):
        if state.account != ledger.account:
            raise ValueError("account changed")
        self.state, self.recipes, self.ledger, self.planner = state, recipes, ledger, planner
        self.execute, self.clock, self.stopped = execute, clock, stopped
        self.reserve = frozen(reserve or {})
        if any(type(n) is not int or n < 0 for n in self.reserve.values()):
            raise ValueError("invalid reserve")
        self.disabled = frozenset(disabled)
        self.before_action = before_action
        self.monitor = monitor
        self.slot_limits = slot_limits
        self.log_fn = log_fn or (lambda msg: log.info("%s", msg))
        self.run_state = RunState(
            daily={(a.module, a.behavior): a for a in daily},
            timings=dict(timings or {}),
            verify_terminal=verify_terminal,
        )
        self.probes = {}
        self.ready_ids = []
        self.progress = progress
        self.stop_reason = ""
        self.timer = timer
        self.requests = requests
        self.queue = ()
        self.completions = []
        self.slot_reuse = {}
        self.machine_due = {}
        self.ready_to_collect = []
        self.wait = None
        self.done = False
        self.empty = False
        self.serial = 0
        self.observed = 0

    def report(self, phase, *args, **kwargs):
        if self.progress is not None:
            self.progress.publish(self, phase, *args, **kwargs)

    def context(self):
        next_completion = (
            max(0.0, (self.completions[0][0] - self.clock()).total_seconds()) if self.completions else None
        )
        return Context(
            self.state.snapshot(),
            self.recipes,
            tuple(self.ledger.demands.values()),
            frozen(self.ledger.records),
            self.queue,
            self.reserve,
            self.disabled,
            next_completion,
            self.clock(),
            tuple(sorted(self.completions)),
        )

    def _plan_input(self, ctx=None) -> PlanInput:
        rs = self.run_state
        return PlanInput(
            context=ctx or self.context(),
            rates=rs.rates,
            slot_limits=self.slot_limits,
            skipped=frozenset(rs.skipped),
            daily=tuple(rs.daily.values()),
            timings=rs.timings,
        )

    def _collect_action(self, reason: str = "") -> Action:
        return Action(*PRODUCTION_COLLECT, {"expect_output": bool(self.ready_to_collect)})

    def replace(self, actions):
        actions = tuple(actions)
        validate_queue(self.context(), actions, self.ledger.seen)
        if isinstance(self.execute, Mapping):
            for action in actions:
                if (action.module, action.behavior) not in self.execute:
                    raise ValueError(f"unregistered home action: {action.module}.{action.behavior}")
        self.queue = actions
        self.wait = None
        self.report("scheduled")
        if actions:
            self.empty = False

    def _occupied_slots(self):
        return {row[-1] for row in (*self.completions, *self.ready_to_collect) if row[-1]}

    def _reopen_losses(self, previous_stock, stock):
        if self.completions or self.ready_to_collect or self.ledger.inflight:
            return
        # Reopen only paths affected by confirmed external losses.
        # A consumed parent also invalidates its upstream coverage.
        lost = {k for k, n in stock.items() if n < previous_stock.get(k, 0)}
        for d in self.ledger.demands.values():
            rec = self.ledger.records[d.id]
            if d.scope != "long_term" and rec["remaining"]:
                rec["derived"][:] = [entry for entry in rec["derived"] if lost.isdisjoint(entry["path"][1::2])]

    def replan(self, initial=False, *, refresh=True, full=False, scope="planning"):
        self.report(("inventory" if scope == "inventory" else "scanning") if refresh else "planning")
        start = perf_counter()
        for attempt in range(2):
            try:
                rescanning = (refresh or attempt) and (initial or full or attempt or scope in ("planning", "inventory"))
                previous_stock = self.state.snapshot().stock if rescanning and not initial else {}
                if not refresh and not attempt:
                    snap = self.state.snapshot()
                else:
                    # Facility scans report nominal slots. A finished batch still
                    # holds its slot until collection has been confirmed.
                    occupied = self._occupied_slots()
                    if initial or full or attempt:
                        snap = self.state.refresh_all(occupied=occupied)
                    else:
                        snap = self.state.refresh_partial(scope, occupied=occupied)
                if rescanning:
                    self._reopen_losses(previous_stock, snap.stock)
                self.report("planning")
                out = self.planner.plan(self._plan_input())
                rs = self.run_state
                if out.actions:
                    rs.rechecked_after_empty = False
                rs.waiting = out.waiting
                rs.blocked_by_slots = out.blocked_by_slots
                rs.deferred = out.deferred
                rs.shortages = out.shortages
                rs.timeline_rows = out.timeline_rows
                rs.timeline_incomplete = out.timeline_incomplete
                if any(a.behavior == "produce" for a in out.actions):
                    rs.tried_collect_for_slots = False
                self.replace(out.actions)
                self.observed = snap.version
                self.log_fn(
                    f"Home plan: actions={len(self.queue)} shortages={rs.shortages} refresh={refresh} scope={scope}"
                )
                log.info(
                    "home run=%s version=%s actions=%s cached=%s planning_ms=%.2f",
                    snap.run_id,
                    snap.version,
                    len(self.queue),
                    snap.cached,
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
            self.stop_reason = change.reason
            self.done = True
            self.queue = ()
            self.wait = None
            log.info("home stop %s", change.reason)
        elif kind == "WAIT":
            check_wait(change)
            self.wait = change
            self.report("waiting")
        elif kind == "REPLAN":
            if change.reason == "cached":
                self.replan(refresh=False)
            elif change.reason in ("inventory", "facilities"):
                self.replan(scope=change.reason)
            elif change.reason == "verify_stock":
                self.replan(scope="inventory")
            else:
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

    def _await_last_receipt(self, ctx: Context) -> bool:
        return (
            self.run_state.verify_terminal
            and ctx.next_completion_seconds is not None
            and all(d.scope in ("long_term", "extra") or not ctx.progress[d.id]["remaining"] for d in ctx.demands)
        )

    def _within_collect_window(self, ctx: Context) -> bool:
        return ctx.next_completion_seconds is not None and ctx.next_completion_seconds <= _COALESCE_WINDOW_SECONDS

    def _should_collect_now(self, ctx: Context) -> bool:
        """Return False if collecting now would yield no new work while batches remain in flight."""
        if not self.completions:
            return True
        if not self.ready_to_collect:
            return True
        # Simulate applying ready_to_collect to see if any new action becomes runnable.
        snap = ctx.snapshot
        stock = dict(snap.stock)
        slots = {b: list(ids) for b, ids in snap.slots.items()}
        for item, confirmed, building, slot_id in self.ready_to_collect:
            stock[item] = stock.get(item, 0) + confirmed
            if slot_id and building in slots and slot_id not in slots[building]:
                slots[building].append(slot_id)
        sim_snap = replace(
            snap,
            stock=frozen(stock),
            slots=frozen({b: tuple(ids) for b, ids in slots.items()}),
        )
        sim_ctx = replace(ctx, snapshot=sim_snap)
        # A speculative receipt must never replace executable timeline segments.
        probe = replace(self._plan_input(sim_ctx), probe_only=True)
        out = self.planner.plan(probe)
        return any(not action.best_effort for action in out.actions)

    def _on_event(self, ctx: Context, event: Event) -> QueueChange:
        rs = self.run_state
        if event.kind in ("DATA_CHANGED", "CYCLE_RESET"):
            rs.tried_collect_for_slots = False
            return QueueChange("REPLAN")
        if event.kind == "CLOCK_ADVANCED":
            if self._await_last_receipt(ctx):
                rs.pending_collection = False
                return QueueChange("KEEP")
            # Coalescing window: if another batch finishes within ~10s, wait and collect together.
            if not self.queue and self._within_collect_window(ctx):
                rs.pending_collection = True
                return QueueChange("KEEP")
            # Anti-wasted-collect: if other batches remain in flight and collecting now unlocks no new work, defer.
            if self.completions and not self._should_collect_now(ctx):
                rs.pending_collection = True
                return QueueChange("KEEP")
            if self.queue and all(a.best_effort or (a.module, a.behavior) in rs.daily for a in self.queue):
                rs.pending_collection = False
                rs.collecting_for_slots = False
                return QueueChange("REPLACE", (self._collect_action(),))
            if self.queue:
                rs.pending_collection = True
                return QueueChange("KEEP")
            rs.pending_collection = False
            rs.collecting_for_slots = False
            return QueueChange("PREPEND", (self._collect_action(),), reason="item completed")
        if event.kind == "QUEUE_BLOCKED":
            ready = tuple(a for a in ctx.queue if not a.blocked)
            if ready:
                return QueueChange("REPLACE", ready + tuple(a for a in ctx.queue if a.blocked))
            if not rs.waiting:
                return QueueChange("STOP", reason="no ready long-term actions")
            if ctx.next_completion_seconds is not None and (
                visit := DefaultPlanner.pick_idle_daily(
                    self._plan_input(ctx),
                    waiting=rs.waiting,
                    verify_terminal=rs.verify_terminal,
                    await_last_receipt=self._await_last_receipt(ctx),
                )
            ):
                return QueueChange("PREPEND", (visit,), reason="daily visit while blocked")
            return QueueChange("WAIT", check_interval=30.0, timeout=max(60.0, (ctx.next_completion_seconds or 0) + 5))
        if event.kind == "QUEUE_EMPTY":
            if not (rs.pending_collection or rs.daily or self.completions or rs.rechecked_after_empty) and (
                rs.waiting or any(ctx.progress[d.id]["remaining"] and d.id not in rs.skipped for d in ctx.demands)
            ):
                rs.rechecked_after_empty = True
                # Give an empty refreshed plan one pass through the normal
                # blocked-slot and collection guards before ending the run.
                self.empty = False
                return QueueChange("REPLAN", reason="cached")
            if rs.pending_collection and self._await_last_receipt(ctx):
                rs.pending_collection = False
            if rs.pending_collection and not self._within_collect_window(ctx) and self._should_collect_now(ctx):
                rs.pending_collection = False
                rs.collecting_for_slots = False
                return QueueChange("PREPEND", (self._collect_action(),), reason="item completed")
            if (
                rs.waiting
                and ctx.next_completion_seconds is None
                and rs.blocked_by_slots
                and not rs.tried_collect_for_slots
            ):
                rs.tried_collect_for_slots = True
                rs.collecting_for_slots = True
                return QueueChange("PREPEND", (self._collect_action(),), reason="clear finished slots")
            if visit := DefaultPlanner.pick_idle_daily(
                self._plan_input(ctx),
                waiting=rs.waiting,
                verify_terminal=rs.verify_terminal,
                await_last_receipt=self._await_last_receipt(ctx),
            ):
                return QueueChange("PREPEND", (visit,), reason="daily visit")
            # Every tracked batch is needed for a dependency, an order or slot reuse.
            if rs.waiting or ctx.next_completion_seconds is not None:
                if ctx.next_completion_seconds is not None:
                    timeout = max(60.0, ctx.next_completion_seconds + 5.0)
                    return QueueChange("WAIT", check_interval=timeout, timeout=timeout)
                return QueueChange("WAIT", check_interval=30.0, timeout=60.0)
        if event.kind == "WAIT_TIMEOUT":
            return QueueChange("STOP", reason="waiting for confirmed supply")
        return QueueChange()

    def _on_action_result(self, ctx: Context, action: Action, result: ActionResult) -> QueueChange:
        rs = self.run_state
        if action.best_effort and result.status in ("FAILED", "UNKNOWN"):
            rs.skipped.update(s.demand for s in action.shares)
            return QueueChange(
                "REMOVE",
                ids=tuple(a.id for a in ctx.queue if a.best_effort and any(s.demand in rs.skipped for s in a.shares)),
            )
        if self.slot_limits and action.behavior == "produce" and result.status in ("SUCCESS", "PARTIAL"):
            recipe = ctx.recipes.recipes[action.params["recipe"]]
            if "-1" not in recipe.inputs:
                self.slot_limits.observe(action.module, recipe.item, action.params["quantity"], result.confirmed)
        key = action.module, action.behavior
        if key in DefaultPlanner.estimates:
            if result.status != "SUCCESS":
                rs.visit_error = f"{action.module}.{action.behavior}: {result.reason or result.status}"
                return QueueChange("STOP", reason=rs.visit_error)
            rs.daily.pop(key, None)
            return QueueChange("KEEP")
        if result.status == "UNKNOWN":
            return QueueChange("STOP", reason=result.reason or "action not confirmed")
        if result.status == "FAILED":
            if action.behavior == "produce" and (
                result.reason == "queue occupied" or result.reason.startswith("building position changed:")
            ):
                if result.reason == "queue occupied" and result.observed_free_slots is not None:
                    return QueueChange("REPLAN", reason="cached")
                if rs.rechecked_facilities:
                    return QueueChange("STOP", reason=result.reason)
                rs.rechecked_facilities = True
                return QueueChange("REPLAN", reason="facilities")
            if ctx.snapshot.cached and action.behavior in ("produce", "submit"):
                return QueueChange("REPLAN", reason="verify_stock")
            return QueueChange("STOP", reason=result.reason)
        if action.behavior == "produce" and result.status in ("SUCCESS", "PARTIAL"):
            rs.rechecked_facilities = False
        if result.status == "SUCCESS" and (action.behavior in ("produce", "submit") or not ctx.demands):
            return QueueChange("KEEP")
        if result.status == "PARTIAL" and action.behavior == "produce" and ctx.snapshot.cached:
            return QueueChange("REPLAN", reason="cached")
        if result.status == "SUCCESS" and key in (PRODUCTION_COLLECT, HOME_COLLECT):
            if rs.collecting_for_slots:
                rs.collecting_for_slots = False
                return QueueChange("REPLAN", reason="facilities")
            return QueueChange("REPLAN", reason="cached")
        return QueueChange("REPLAN")

    def handle(self, event):
        ctx = self.context()
        change = self._on_event(ctx, event)
        log.info("home event=%s target=%s change=%s reason=%s", event.id, event.target, change.kind, change.reason)
        if change.kind in ("WAIT", "PREPEND", "STOP"):
            self.log_fn(
                f"Home schedule: {event.kind} -> {change.kind} {change.reason} "
                f"next={ctx.next_completion_seconds} daily={tuple(self.run_state.daily)}"
            )
        self.apply(change)

    def schedule_completion(self, action, result):
        if action.behavior == "produce" and result.status in ("SUCCESS", "PARTIAL") and result.confirmed > 0:
            recipe = self.recipes.recipes.get(action.params.get("recipe"))
            if recipe is None:
                return
            snap = self.state.snapshot()
            free_slots = snap.slots.get(action.module, ())
            slot_id = available_slot(action, free_slots)
            if slot_id is None:
                raise MissingFacts("no free slot for confirmed production")
            costs = recipe.costs(result.confirmed)
            updated = self.state.apply_cached_update(
                stock_delta={k: -v for k, v in costs.items()},
                consume_slots={action.module: [slot_id]},
            )
            self.observed = updated.version
            if action.best_effort and not any(s.path for s in action.shares):
                return
            # settle() already applied the confirmed prefix. Keep earlier final
            # batches only while this demand still needs their slots.
            left = result.confirmed
            required = not action.shares
            reuse = set()
            for share in action.shares:
                if not left:
                    break
                left -= min(left, share.quantity)
                scope = self.ledger.demands[share.demand].scope
                if share.path or scope == "order":
                    required = True
                elif scope == "short_term":
                    # Once and terminal targets settle at enqueue. Only hold a
                    # timer if another batch still needs a slot beyond this queue.
                    queued = sum(
                        part.quantity
                        for pending in self.queue
                        if pending.behavior == "produce" and not pending.blocked
                        for part in pending.shares
                        if not part.path and part.demand == share.demand
                    )
                    if self.ledger.records[share.demand]["remaining"] > queued:
                        reuse.add(share.demand)
            retired = {
                key
                for key, demands in self.slot_reuse.items()
                if not any(self.ledger.records[key_id]["remaining"] for key_id in demands)
            }
            if retired:
                self.completions = [row for row in self.completions if row[1] not in retired]
                heapq.heapify(self.completions)
                kept = [
                    (rid, row)
                    for rid, row in zip(self.ready_ids, self.ready_to_collect, strict=True)
                    if rid not in retired
                ]
                self.ready_ids = [rid for rid, _ in kept]
                self.ready_to_collect = [row for _, row in kept]
                if not self.ready_to_collect:
                    self.run_state.pending_collection = False
                for key in retired:
                    self.probes.pop(key, None)
                    del self.slot_reuse[key]
            if recipe.seconds > 0:
                runs = max(1, result.confirmed // recipe.output)
                instance = action.params.get("instance")
                machine = f"{action.module}#{instance}" if instance is not None else action.module
                now = self.clock()
                start_at = max(now, self.machine_due.get(machine, now))
                duration = runs * recipe.seconds
                if self.monitor is not None:
                    physical = f"{action.module}#{instance or 0}"
                    rate = self.run_state.rates.get(physical, 1.0)
                    duration *= rate
                due_at = start_at + timedelta(seconds=duration)
                self.machine_due[machine] = due_at
                if not required:
                    if not reuse:
                        return
                    self.slot_reuse[action.id] = reuse
                if self.monitor is not None:
                    self.probes[action.id] = Probe(machine, physical, start_at, now, runs, recipe.seconds)
                heapq.heappush(
                    self.completions, (due_at, action.id, recipe.item, result.confirmed, action.module, slot_id)
                )
            elif required or reuse:
                # The next clock pass publishes the normal completion event without probing or waiting.
                heapq.heappush(
                    self.completions, (self.clock(), action.id, recipe.item, result.confirmed, action.module, slot_id)
                )
            return
        if action.behavior == "submit" and result.status == "SUCCESS" and result.confirmed > 0:
            item = action.params.get("item")
            if item:
                updated = self.state.apply_cached_update(stock_delta={item: -result.confirmed})
                self.observed = updated.version
            return
        if (action.module, action.behavior) in (PRODUCTION_COLLECT, HOME_COLLECT) and result.status == "SUCCESS":
            if not self.ready_to_collect:
                return
            stock_delta = Counter()
            release_slots = defaultdict(list)
            for item, confirmed, building, slot_id in self.ready_to_collect:
                stock_delta[item] += confirmed
                if slot_id:
                    release_slots[building].append(slot_id)
            if self.monitor is not None:
                self.monitor.on_collected(self.ready_ids, stock_delta)
            self.ready_ids.clear()
            self.ready_to_collect.clear()
            self.run_state.pending_collection = False
            updated = self.state.apply_cached_update(stock_delta=stock_delta, release_slots=release_slots)
            self.observed = updated.version

    def probe_time(self, entry):
        due, key = entry[:2]
        probe = self.probes.get(key)
        if probe and not probe.checked and probe.runs > 1 and (due - probe.start).total_seconds() >= 16:
            return probe.start + (due - probe.start) / 2
        return due

    def check_progress(self, entry):
        if self.monitor is None:
            raise MissingFacts("production monitor unavailable")
        due, key = entry[:2]
        probe = self.probes[key]
        remaining = self.monitor.read_remaining(key)
        now = self.clock()
        if type(remaining) is not int or not 0 <= remaining <= probe.runs:
            raise MissingFacts("invalid remaining production quantity")
        made = probe.runs - remaining
        elapsed = (now - probe.start).total_seconds()
        probe.checked = True
        rate = self.run_state.rates.get(probe.physical, 1.0)
        if 0 < made < probe.runs and elapsed > 0:
            measured = elapsed / (made * probe.seconds)
            if 0.05 <= measured <= 2:
                rate = self.run_state.rates[probe.physical] = measured
        if remaining:
            probe.stalled = probe.stalled + 1 if made <= probe.made else 0
            if probe.stalled >= 4:
                raise MissingFacts(f"production stalled: {probe.physical}")
            probe.made = made
            delay = remaining * probe.seconds * rate if made else min(15, max(1, (due - now).total_seconds()))
            revised = now + timedelta(seconds=max(1, delay))
        else:
            revised = now
        self.log_fn(f"Home progress: {probe.physical} {made}/{probe.runs} rate={rate:.3f} due={revised:%H:%M:%S}")
        tail = revised if remaining else min(revised, due)
        updated = []
        for row in sorted(self.completions):
            other = self.probes.get(row[1])
            if row[1] == key:
                updated.append((revised, *row[1:]))
            elif other is not None and other.machine == probe.machine:
                other.start = max(tail, other.submitted)
                tail = other.start
                tail += timedelta(seconds=other.runs * other.seconds * rate)
                updated.append((tail, *row[1:]))
            else:
                updated.append(row)
        self.machine_due[probe.machine] = tail
        self.completions = updated
        heapq.heapify(self.completions)
        if remaining:
            self.run_state.timeline_rows = self.planner.retime(self._plan_input(), probe.physical)
        return not remaining

    def advance_clock(self):
        if not self.completions or self.done or self.stopped():
            return False
        if (
            self.monitor is not None
            and self.queue
            and self.queue[0].behavior == "produce"
            and not self.queue[0].best_effort
        ):
            return False
        now = self.clock()
        completed = []
        while self.completions:
            head = self.completions[0]
            if head[0] > now and (not self.wait or self.probe_time(head) > now):
                break
            if self.monitor is not None and head[1] in self.probes:
                ready = self.check_progress(head)
                now = self.clock()
                if not ready:
                    self.wait = None
                    self.empty = False
                    self.report("scheduled")
                    if not completed:
                        return True
                    break
                self.completions.remove(next(row for row in self.completions if row[1] == head[1]))
                heapq.heapify(self.completions)
                self.probes.pop(head[1])
                entry = (now, *head[1:])
            else:
                entry = heapq.heappop(self.completions)
            self.slot_reuse.pop(entry[1], None)
            self.ready_ids.append(entry[1])
            completed.append(entry)
            self.ready_to_collect.append((entry[2], entry[3], entry[4], entry[5]))
        if not completed:
            return False
        self.report("waiting" if self.wait else "scheduled")
        self.wait = None
        self.empty = False
        self.notify(
            "CLOCK_ADVANCED",
            target=completed[0][2],
            payload={
                "now": now,
                "due_at": completed[0][0],
                "completed": tuple((entry[1], entry[2]) for entry in completed),
            },
        )
        return True

    def reset(self):
        changed = self.ledger.reset(self.clock())
        if changed:
            self.replace(())
            self.empty = False
            self.notify("CYCLE_RESET", payload={"demands": tuple(changed)})
        return bool(changed)

    def observe(self, scope):
        try:
            previous_stock = self.state.snapshot().stock
        except MissingFacts:
            previous_stock = {}
        occupied = self._occupied_slots()
        try:
            snap = self.state.refresh_partial(scope, occupied=occupied)
        except MissingFacts:
            snap = self.state.refresh_all(occupied=occupied)
        self._reopen_losses(previous_stock, snap.stock)
        if snap.version != self.observed:
            self.observed = snap.version
            self.notify("DATA_CHANGED", payload={"scope": scope})

    def dispatch_request(self):
        """Run one request between actions, without stealing a production allocation."""
        if self.requests is None or self.done or self.stopped():
            return False
        entry = self.requests.take()
        if entry is None:
            return False
        action, future = entry
        try:
            key = action.module, action.behavior
            if key == PRODUCTION_COLLECT and self.ready_to_collect:
                action = replace(action, params={**action.params, "expect_output": True})

            def request_params(candidate):
                if key == PRODUCTION_COLLECT:
                    return {k: v for k, v in candidate.params.items() if k != "expect_output"}
                return candidate.params

            if any((a.module, a.behavior) == key and request_params(a) == request_params(action) for a in self.queue):
                future.set_result(ActionResult(action.id, "FAILED", reason="already scheduled"))
                return True
            daily = self.run_state.daily
            self.replace((action, *(a for a in self.queue if (a.module, a.behavior) not in daily)))
            self.dispatch(future)
        except BaseException as exc:
            if not future.done():
                future.set_exception(exc)
            raise
        return True

    def dispatch(self, receipt=None):
        if self.done or self.state.account != self.ledger.account:
            raise RuntimeError("inactive home run")
        validate_queue(self.context(), self.queue, self.ledger.seen)
        action = self.queue[0]
        if action.blocked:
            raise ValueError("blocked action requires a fresh plan")
        if self.monitor is not None:
            self.monitor.before_action(action)
        if self.before_action:
            self.before_action(action)
        self.report("executing", action)
        start = self.timer()
        self.ledger.begin(action)
        self.queue = self.queue[1:]
        try:
            handler = self.execute
            if isinstance(handler, Mapping):
                handler = handler[action.module, action.behavior]
            result = checked_result(action, handler(action))
            if result.status == "PARTIAL" and result.confirmed % self.recipes.recipes[action.params["recipe"]].output:
                result = checked_result(action, None)
        except BaseException:
            result = checked_result(action, None)
            self.ledger.settle(result)
            self.report("interrupted", action, result)
            self.done = True
            raise
        self.ledger.settle(result)
        elapsed = self.timer() - start
        if result.unit_rate is not None:
            machine, rate = result.unit_rate
            self.run_state.rates[machine] = rate
        self.schedule_completion(action, result)
        queue_overflow = False
        if result.observed_free_slots is not None:
            b_name, inst_idx, free_count = result.observed_free_slots
            previous = self.state.snapshot().slots
            updated = self.state.update_building_slots(b_name, inst_idx, free_count, occupied=self._occupied_slots())
            if previous != updated.slots:
                queued_on_inst = sum(
                    1
                    for a in self.queue
                    if a.behavior == "produce" and a.module == b_name and a.params.get("instance", 0) == inst_idx
                )
                queue_overflow = queued_on_inst > free_count
            self.observed = updated.version
        if hasattr(self.planner, "timeline"):
            self.planner.timeline.confirm(action, result, self.clock())
            self.run_state.timeline_rows = self.planner.timeline.rows
        if result.status == "SUCCESS":
            self.run_state.rechecked_after_empty = False
            DefaultPlanner.record_duration(self.run_state.timings, action, elapsed)
        if receipt is not None:
            receipt.set_result(result)
        log.info(
            "home run=%s action=%s shares=%s status=%s confirmed=%d elapsed_ms=%.2f",
            self.state.run_id,
            action.id,
            action.shares,
            result.status,
            result.confirmed,
            elapsed * 1000,
        )
        self.report("scheduled", action, result)
        change = self._on_action_result(self.context(), action, result)
        # Record skipped optional shares before replacing a stale REMOVE.
        if change.kind not in ("STOP", "REPLAN") and (queue_overflow or result.status == "FAILED"):
            change = QueueChange("REPLAN", reason="cached")
        if change.kind == "REPLAN":
            self.log_fn(
                f"Home replan: {change.reason or 'refresh'} after {action.module}.{action.behavior} {result.status}"
            )
        if not self.reset() and not self.stopped():
            rs = self.run_state
            if (
                change.kind == "REPLAN"
                and not (self.requests is not None and self.requests.pending())
                and not rs.daily
                and not rs.verify_terminal
                and not self.completions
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
        next_check = wait.check_interval
        for _ in task.loop(time_out=duration, yield_frame=False, raise_if_time_out=False):
            if self.stopped() or self.reset():
                return
            if self.advance_clock():
                return
            if self.requests is not None and self.requests.pending():
                return
            now = task.active_time() - start
            delay = max(0, min(next_check, duration) - now)
            if self.completions:
                delay = min(delay, max(0.0, (self.probe_time(self.completions[0]) - self.clock()).total_seconds()))
            task.sleep(delay if self.requests is None else min(0.15, delay))
            if self.stopped() or (self.requests is not None and self.requests.pending()):
                return
            if self.advance_clock():
                return
            if task.active_time() - start < next_check:
                continue
            if self.reset():
                return
            next_check = task.active_time() - start + wait.check_interval
            self.observe("wait")
            if self.done or self.wait is not wait:
                return
        self.wait = None
        self.notify("WAIT_TIMEOUT")

    def run(self, task):
        try:
            if self.stopped():
                return
            seeded = self.state._current is not None
            self.replan(initial=not seeded, refresh=not seeded)
            while not self.done and not self.stopped():
                if self.reset():
                    continue
                if self.advance_clock():
                    continue
                collecting = (
                    self.ready_to_collect
                    and self.queue
                    and (self.queue[0].module, self.queue[0].behavior) in (PRODUCTION_COLLECT, HOME_COLLECT)
                )
                if not collecting and self.dispatch_request():
                    continue
                if self.wait:
                    self.wait_once(task)
                    continue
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
            self.report("finished", reason=self.stop_reason)
        finally:
            try:
                if self.monitor is not None:
                    self.monitor.leave()
            except Exception:
                log.exception("Failed to leave production panel")
            try:
                if self.requests is not None:
                    self.requests.close()
            except Exception:
                log.exception("Failed to close action requests")
            finally:
                self.done = True
                self.queue = ()
                self.wait = None
