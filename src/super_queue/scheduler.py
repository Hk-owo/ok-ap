"""Single-owner scheduling. All decisions are functions of persisted data and an injected wall clock."""

from dataclasses import asdict, dataclass, field
from enum import StrEnum

from src.super_queue.model import PRODUCTION, Plan, digest, new_id, number, valid_id


class Entry(StrEnum):
    START = "start"
    RESUME = "resume"
    WAKE = "wake"


@dataclass(frozen=True)
class Done:
    result: str = "done"
    detail: str = ""


@dataclass(frozen=True)
class Defer:
    due: float
    checkpoint: dict


@dataclass(frozen=True)
class Yield:
    checkpoint: dict


@dataclass
class Run:
    member_id: str
    started: float
    id: str = field(default_factory=new_id)
    entry: Entry = Entry.START
    phase: str = "running"
    checkpoint: dict = field(default_factory=dict)
    fingerprint: str = ""
    due: float = 0
    generation: int = 0
    attempts: int = 0
    active: float = 0
    idle: float = 0
    unsafe: bool = False  # a potentially irreversible action lacks a receipt


@dataclass
class History:
    last_slot: float = -1
    start: float | None = None
    end: float | None = None
    failures: int = 0
    blocked_until: float = 0
    result: str = ""
    detail: str = ""
    isolated: bool = False

    def eligible_at(self, member):
        base = self.start if member.from_start else self.end
        return max(self.blocked_until, base + member.cooldown if base is not None else 0)


@dataclass
class State:
    plan: Plan
    device: str = ""
    cursor: int = 0
    cycle: int = 1
    intent: str = "stopped"
    history: dict[str, History] = field(default_factory=dict)
    runs: dict[str, Run] = field(default_factory=dict)
    revision: int = 1
    events: list = field(default_factory=list)
    archived: dict[str, History] = field(default_factory=dict)

    @property
    def unconfirmed(self):
        return any(run.unsafe for run in self.runs.values())

    def switch_plan(self, plan: Plan, device: str):
        """Keep inactive rows' clocks in the same atomic commit as the active plan."""
        if self.runs:
            raise ValueError("Unfinished queue")

        def identity(p, m):
            s = m.schedule
            # Hidden dialog fields and lateness tolerance don't define an occurrence.
            rule = None
            if s:
                rule = [s.mode, s.clock]
                if s.mode in ("once", "interval"):
                    rule.append(s.day)
                if s.mode == "weekly":
                    rule.append(s.weekday)
                if s.mode == "interval":
                    rule.append(s.interval)
            return digest([p.id, p.account, m.id, m.kind, m.target, rule])

        state = State(plan, device=device, archived=self.archived.copy())
        for m in self.plan.members:
            if m.id in self.history:
                state.archived[identity(self.plan, m)] = self.history[m.id]
        for m in plan.members:
            if m.enabled and (history := state.archived.pop(identity(plan, m), None)):
                state.history[m.id] = history
        return state

    @classmethod
    def parse(cls, raw):
        data = raw.copy()
        plan = Plan.parse(data.pop("plan"))
        state = cls(
            plan,
            history={k: History(**v) for k, v in data.pop("history").items()},
            archived={k: History(**v) for k, v in data.pop("archived", {}).items()},
            runs={k: Run(**v) for k, v in data.pop("runs").items()},
            **data,
        )
        keys = {m.id for m in plan.members if m.enabled} | ({PRODUCTION.id} if plan.production else set())
        if (
            state.revision != 1
            or state.intent not in ("running", "paused", "stopped", "review")
            or not isinstance(state.device, str)
            or not isinstance(state.events, list)
            or len(state.events) > 60
            or any(
                not isinstance(e, list)
                or len(e) != 4
                or not number(e[0])
                or e[1] not in keys
                or not all(isinstance(x, str) for x in e[1:])
                for e in state.events
            )
            or not set(state.history) <= keys
            or any(
                not isinstance(k, str) or len(k) != 64 or not valid_id(k[:32]) or not valid_id(k[32:])
                for k in state.archived
            )
            or not set(state.runs) <= set(state.history)
            or type(state.cursor) is not int
            or not 0 <= state.cursor <= len(plan.members) + int(plan.production)
            or type(state.cycle) is not int
            or state.cycle < 1
            or sum(r.phase == "running" for r in state.runs.values()) > 1
        ):
            raise ValueError("Invalid queue state")
        for h in (*state.history.values(), *state.archived.values()):
            if (
                not number(h.last_slot, -1)
                or not number(h.blocked_until)
                or any(v is not None and not number(v) for v in (h.start, h.end))
                or type(h.failures) is not int
                or h.failures < 0
                or type(h.isolated) is not bool
                or not isinstance(h.detail, str)
                or not isinstance(h.result, str)
            ):
                raise ValueError("Invalid queue history")
        for key, run in state.runs.items():
            run.entry = Entry(run.entry)
            if (
                run.member_id != key
                or not valid_id(run.id)
                or run.phase not in ("running", "waiting", "yielded", "retry", "review")
                or not isinstance(run.checkpoint, dict)
                or not isinstance(run.fingerprint, str)
                or (run.phase == "waiting" and run.entry != Entry.WAKE)
                or type(run.unsafe) is not bool
                or not all(number(n) for n in (run.due, run.started, run.active, run.idle))
                or not all(type(n) is int and n >= 0 for n in (run.attempts, run.generation))
            ):
                raise ValueError("Invalid queue execution")
        return state


class Scheduler:
    def __init__(self, state: State):
        self.state = state
        plan = state.plan
        members = (*plan.members, PRODUCTION) if plan.production else plan.members
        self.members = {m.id: m for m in members if m.enabled}
        self.loop = [m for m in self.members.values() if not m.schedule]
        self.timed = [m for m in self.members.values() if m.schedule]
        for key in self.members:
            state.history.setdefault(key, History())
        self.dirty = False
        self.next_at: float | None = None

    def priority(self, key):
        run = self.state.runs.get(key)
        if run and run.entry == Entry.WAKE:
            return 2
        return 1 if self.members[key].schedule else 0

    def note(self, key, now, result, detail=""):
        history = self.state.history[key]
        history.result, history.detail = result, str(detail)[:300]
        self.state.events.append([now, key, result, history.detail])
        del self.state.events[:-60]
        self.dirty = True

    def _later(self, stamp):
        if stamp is not None and (self.next_at is None or stamp < self.next_at):
            self.next_at = stamp

    def select(self, now, *, production=False, blocked=frozenset(), above=-1):
        """Peek without acquiring work. Record skipped occurrences exactly once."""
        self.next_at = None
        state = self.state
        if any(r.unsafe and r.phase != "running" for r in state.runs.values()):
            return None
        ready = []
        for order, member in enumerate(self.members.values()):
            key = member.id
            h = state.history[key]
            run = state.runs.get(key)
            if member.schedule:
                slot, future = member.schedule.window(now, state.plan.offset)
                self._later(future)
                if slot is not None and slot > h.last_slot:
                    reason = None
                    if run or h.isolated:
                        reason = "overlap"
                    elif member.schedule.is_late(now, slot):
                        reason = "late"
                    elif key in blocked and member.kind == "order":
                        reason = "pending"
                    elif now < h.eligible_at(member):
                        reason = "cooldown"
                    if reason:
                        h.last_slot = slot
                        if h.isolated:
                            # Preserve the error that caused isolation in the recovery view.
                            self.dirty = True
                        else:
                            self.note(key, now, reason)
                    elif key not in blocked and above < 1:
                        ready.append((-1, 1, slot, order, key))
            if key in blocked or h.isolated or self.priority(key) <= above:
                continue
            if run:
                if run.phase in ("running", "review"):
                    continue
                if run.due > now:
                    self._later(run.due)
                else:
                    ready.append((-self.priority(key), 0, run.due, order, key))
        if ready:
            return min(ready)[-1]
        if above >= 0:
            return None
        for index in range(len(self.loop)):
            member = self.loop[(state.cursor + index) % len(self.loop)]
            key = member.id
            h = state.history[key]
            if key in blocked or h.isolated or key in state.runs or (member == PRODUCTION and not production):
                continue
            if (when := h.eligible_at(member)) > now:
                self._later(when)
                if h.result != "cooldown" and member.cooldown and when > h.blocked_until:
                    self.note(key, now, "cooldown")
                continue
            return key
        return None

    def acquire(self, key, now) -> Run:
        state = self.state
        if state.unconfirmed or any(r.phase == "running" for r in state.runs.values()):
            raise RuntimeError("Game already in use")
        member = self.members[key]
        h = state.history[key]
        if key in state.runs:
            run = state.runs[key]
            if run.phase == "review" or run.due > now:
                raise RuntimeError("Execution not ready")
            run.phase = "running"
        else:
            if member.schedule:
                slot, _ = member.schedule.window(now, state.plan.offset)
                if slot is None or slot <= h.last_slot:
                    raise RuntimeError("Occurrence already consumed")
                h.last_slot = slot
            else:
                index = self.loop.index(member)
                if index < state.cursor:
                    state.cycle += 1
                state.cursor = index + 1
            h.start = now
            run = state.runs[key] = Run(key, now)
        self.note(key, now, run.entry.value)
        return run

    def _consume_overlap(self, key, now):
        # A non-cooperative task may have crossed one or many occurrences
        # without a call to select(). They all overlapped this execution.
        if schedule := self.members[key].schedule:
            slot, _ = schedule.window(now, self.state.plan.offset)
            h = self.state.history[key]
            if slot is not None and slot > h.last_slot:
                h.last_slot = slot
                self.note(key, now, "overlap")

    def apply(self, run: Run, result: Done | Defer | Yield, now):
        key = run.member_id
        state = self.state
        h = state.history[key]
        if state.runs.get(key) is not run or run.phase != "running":
            raise RuntimeError("Stale execution")
        if isinstance(result, Done):
            self._consume_overlap(key, now)
            del state.runs[key]
            h.end = now
            if result.result == "failed":
                h.failures += 1
                h.blocked_until = now + (state.plan.isolate_seconds if h.failures >= state.plan.failure_limit else 30)
                if self.members[key].pause_on_failure:
                    state.intent = "paused"
            if result.result == "done":
                h.failures = 0
                h.blocked_until = 0
            self.note(key, now, result.result, result.detail)
            return
        if not isinstance(result, (Defer, Yield)) or not isinstance(result.checkpoint, dict):
            raise ValueError("Invalid execution result")
        if isinstance(result, Defer):
            if not number(result.due) or result.due <= now or result.due > 253402214400:
                raise ValueError("A promise must have a future deadline")
            run.entry = Entry.WAKE
            run.generation += 1
            run.phase = "waiting"
            run.due = result.due
        else:
            run.entry = Entry.RESUME
            run.phase = "yielded"
            run.due = now
        run.checkpoint = result.checkpoint
        run.unsafe = False
        self.note(key, now, run.phase)

    def fail(self, run, now, error, *, permanent=False, retry=True):
        """Unsafe operations are never retried, even after a process restart."""
        state = self.state
        key = run.member_id
        member = self.members[key]
        history = state.history[key]
        if (
            run.unsafe
            or (permanent and run.checkpoint)
            or (member == PRODUCTION and run.checkpoint and run.attempts >= member.retries)
        ):
            run.phase = "review"
            history.isolated = True
            self.note(key, now, "review", error)
            if run.unsafe:
                state.intent = "review"
            elif member.pause_on_failure:
                state.intent = "paused"
            return
        if retry and not permanent and run.attempts < member.retries:
            run.due = now + min(300, 5 * 6**run.attempts)
            run.attempts += 1
            run.phase = "retry"
            if run.entry == Entry.START and run.checkpoint:
                run.entry = Entry.RESUME
            run.idle = 0
            self.note(key, now, "retry", error)
            return
        self.apply(run, Done("failed", str(error)), now)
        history.isolated = permanent

    def recover(self, now):
        for run in list(self.state.runs.values()):
            if run.phase == "running":
                if run.unsafe:
                    self.fail(run, now, "Interrupted during submission")
                else:
                    if run.checkpoint and run.entry == Entry.START:
                        run.entry = Entry.RESUME
                    run.phase = "retry"
                    run.due = now
                    self.note(run.member_id, now, "retry")

    def resolve(self, key, now, *, discard=False):
        h = self.state.history[key]
        run = self.state.runs.get(key)
        if run and run.phase == "running":
            return
        if run and run.unsafe and not discard:
            return
        if run and discard:
            # Even an explicit retry cannot replay an unconfirmed click.
            self._consume_overlap(key, now)
            del self.state.runs[key]
            h.end = now
        elif run:
            run.phase = "retry"
            run.due = now
        h.isolated = False
        h.blocked_until = 0
        h.failures = 0
        self.note(key, now, "skipped" if discard else "ready")

    def recover_production(self, now, due, batch_ids):
        """The terminal receipt can survive a crash before the scheduler writes DEFER."""
        key = PRODUCTION.id
        if key not in self.members or not batch_ids:
            return
        run = self.state.runs.get(key)
        if not run:
            run = self.state.runs[key] = Run(key, now)
            self.state.history[key].start = now
        if run.phase == "review" or run.entry == Entry.WAKE or run.phase == "yielded":
            return
        run.phase = "waiting"
        run.entry = Entry.WAKE
        run.due = due
        run.checkpoint = {"slots": batch_ids}
        run.generation += 1
        self.note(key, now, "waiting")

    def snapshot(self):
        return asdict(self.state)
