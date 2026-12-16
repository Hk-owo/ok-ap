"""Framework entry point and editor capture."""

import math
import time
from dataclasses import dataclass, replace
from pathlib import Path
from queue import SimpleQueue

from ok import FinishedException, TaskDisabledException

from src.account.store import account_key
from src.core.base_mixin.map_mixin import MapLockedError, MapUnavailableError, WaypointLockedError
from src.core.game_window import capture_manual_frame
from src.core.local_meta import local_package
from src.core.user_data import REPORTS_DIR
from src.home.orders.board import OrderBoard
from src.home.scheduler import TerminalRunner
from src.home.terminal import terminal_store
from src.image.map_location import locate_player
from src.interaction.mouse import InputFocusError
from src.patrol import Patrol, PatrolPoint, PatrolScheduler, Progress
from src.patrol.store import patrol_store
from src.route.base_scheduler import RoutePause
from src.route.navigation import RouteInputReleaseError, RouteNavigationError
from src.route.store import route_store
from src.route.task import BaseRouteTask
from src.super_queue.model import PRODUCTION, Plan
from src.super_queue.scheduler import Defer, Done, Entry, Scheduler, State, Yield
from src.super_queue.store import RuntimeStore
from src.tasks.account_session import resolve_ledger_accounts
from src.tasks.queue_members import InvalidMember, MemberSession, ReviewRequired, folder_revision, registered


@dataclass(frozen=True)
class _InterruptedPatrol:
    queue: tuple[str, ...]
    item: int
    progress: Progress

    def matches(self, plan):
        # Workshop snapshots have a fresh temporary parent on every execution.
        return (
            self.queue[self.item - 1] == plan.directory.name
            and replace(self.progress.plan, directory=plan.directory) == plan
        )


class SuperQueueTask(BaseRouteTask):
    """Only this task owns the executor while the queue runs. GUI commands never drive the game."""

    ensure_main_on_start = False
    owns_game = True
    scroll_cursor_delay = 0.06
    once_sleep_time = 0.45

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = self.tr("超级队列")
        self.visible = False
        self.single_kind = ""
        self.pending_plan: Plan | None = None
        self.queue_context: MemberSession | None = None
        self.progress = None
        self.interrupted = None
        self._capturing = False
        self.runtime = RuntimeStore()
        self._queue = None
        self.snapshot = None
        self.blocked = set()
        self.wait_message = ""
        self.skip_id = ""
        self.commands = SimpleQueue()
        self.trial = False
        self.production = False

    def next_frame(self):
        if self._capturing:
            return capture_manual_frame(self.executor.device_manager)
        return super().next_frame()

    def capture_point(self, area_id):
        # The editor may start on an already open regional map or on the ordinary HUD.
        # All map reads, including automatic panning and confirmation, need fresh frames.
        self._capturing = True
        try:
            frame = self.next_frame()
            position = locate_player(frame)
            if position is None:
                position = self.get_player_position()
            if position.area_id != area_id:
                raise ValueError(self.tr("地图与巡游路线不符。"))
            return PatrolPoint(position.x, position.z)
        finally:
            self._capturing = False

    def _single(self, key):
        self.executor.check_enabled()
        self.ensure_main(time_out=self.start_ensure_main_timeout)
        if self.single_kind != "patrol":
            try:
                self.run_route(route_store.load(key))
            except RoutePause:
                return
            return
        self.progress = None
        plan = patrol_store.load(key)
        previous = self.interrupted
        self.interrupted = None
        try:
            if previous and previous.matches(plan):
                self.run_patrol(plan.directory, previous=previous.progress)
            else:
                self.run_patrol(plan.directory)
        except (TaskDisabledException, RouteNavigationError, MapUnavailableError, InputFocusError):
            progress = getattr(self, "progress", None)
            if progress and (progress.completed or progress.in_flight):
                self.interrupted = _InterruptedPatrol((key,), 1, progress)
            raise

    def run_patrol(self, folder, *, previous=None):
        self.progress = None
        with local_package(folder / "meta.py") as (meta, source):
            plan = Patrol.parse(source, (source / "patrol.json").read_bytes())
            factory = meta.get("scheduler")
            if not callable(factory):
                raise ValueError("Patrol META needs a scheduler")
            scheduler = factory(self, plan)
            if not isinstance(scheduler, PatrolScheduler) or scheduler.task is not self or scheduler.plan is not plan:
                raise TypeError("Expected a PatrolScheduler bound to this task and plan")
            if previous is not None:
                scheduler.resume_from(previous)
            try:
                with self._watch_frames(None, None):
                    scheduler.execute()
            except (TaskDisabledException, RouteNavigationError, MapUnavailableError, InputFocusError):
                ctx = vars(self).get("queue_context")
                last = getattr(self, "progress", None)
                if ctx and last and type(scheduler).run is PatrolScheduler.run:
                    ctx.boundary(
                        {
                            "completed": sorted(last.completed),
                            "subroute": last.subroute,
                            "segment": last.segment,
                            "position": last.position,
                            "in_flight": last.in_flight,
                            "report": last.report.name if last.report else "",
                        },
                        final=True,
                    )
                raise

    @property
    def queue(self) -> Scheduler:
        if self._queue is None:
            raise RuntimeError("Queue not initialized")
        return self._queue

    def queue_pause_changed(self, paused):
        """The run bar pauses the executor, the queue tab pauses this task."""
        if not self._queue or self.trial:
            return
        if paused:
            self.runtime.hold.touch()
        elif self.enabled and not self.paused and not self.executor.paused:
            self.runtime.hold.unlink(missing_ok=True)

    def pause(self):
        self.queue_pause_changed(True)
        return super().pause()

    def unpause(self):
        result = super().unpause()
        self.queue_pause_changed(False)
        return result

    def disable(self):
        try:
            self.queue_pause_changed(True)
        finally:
            super().disable()

    def persist(self):
        if self._queue is not None:
            try:
                self.runtime.save(self.queue.state, trial=self.trial)
            except (TypeError, ValueError, OSError) as exc:
                raise ReviewRequired(str(exc)) from exc
            self.snapshot = self.queue.snapshot()
            self.queue.dirty = False

    def _device(self):
        manager = self.executor.device_manager
        preferred = manager.config.get("preferred", "")
        return str(preferred or "")

    @property
    def home_store(self):
        return terminal_store

    def _member_tasks(self):
        if not any(m.kind == "task" for m in self.queue.members.values()):
            return {}
        registered_tasks = registered(self.executor)
        return {m.id: registered_tasks.get(m.target) for m in self.queue.members.values() if m.kind == "task"}

    def _uses_home(self, tasks):
        return (
            self.production
            or any(m.kind == "order" for m in self.queue.members.values())
            or any(getattr(task, "uses_home", False) for task in tasks.values())
        )

    def _check_home(self):
        state = self.queue.state
        if not self.production and not any(m.kind in ("task", "order") for m in self.queue.members.values()):
            return False
        ledger = self.home_store.read()
        tasks = self._member_tasks()
        if ledger.account_review or (self._uses_home(tasks) and ledger.account != state.plan.account):
            raise ReviewRequired(self.tr("请核对账号与家园终端的归属。"))
        # Capabilities belong to registered tasks, not module names or translated labels.
        self.blocked = set()
        for key, task in tasks.items():
            m = self.queue.members[key]
            if (
                ((ledger.running or ledger.uncertain) and not m.target.endswith(".TestScreenshotTask"))
                or (self.production and ledger.deliver_after and getattr(task, "submits_home_orders", False))
                or ((ledger.unsettled or state.runs.keys() - {m.id}) and self._multi_account(m, task))
            ):
                self.blocked.add(m.id)
        if ledger.uncertain or (ledger.running and not ledger.slots):
            self.blocked.add(PRODUCTION.id)
            if self.production:
                raise ReviewRequired(self.tr("有批次尚未核实入包，请检查游戏后更新库存。"))
        if self.production and PRODUCTION.id not in state.runs and ledger.slots:
            history = state.history[PRODUCTION.id]
            if not history.isolated and history.blocked_until <= time.time():
                self.queue.recover_production(time.time(), ledger.next_check, [s.id for s in ledger.slots])
        for req in ledger.pending:
            if req.owner in self.queue.members and req.owner not in state.runs:
                m = self.queue.members[req.owner]
                if m.kind == "order":
                    self.blocked.add(req.owner)
                    if not m.schedule and state.history[req.owner].result != "pending":
                        self.queue.note(req.owner, time.time(), "pending")
        return bool(ledger.pending or ledger.slots or ledger.deliver_after)

    @staticmethod
    def _multi_account(member, task):
        if task is None or not getattr(task, "support_multi_account", False):
            return False
        return member.options.get("多账户模式", (task.config or task.default_config).get("多账户模式", False))

    def _load(self, plan):
        if self.trial and plan.production:
            plan = replace(plan, production=False)
        plan = replace(plan, account=account_key(plan.account))
        previous = self.runtime.latest()
        if previous:
            previous.plan = replace(previous.plan, account=account_key(previous.plan.account))
        if previous and previous.unconfirmed:
            raise ReviewRequired(self.tr("操作结果未确认，请先在「运行与恢复」中核对并结束该次执行。"))
        if self.trial:
            previous = None
        device = self._device()
        if previous and previous.plan.revision == plan.revision:
            if previous.device != device:
                raise ReviewRequired(self.tr("设备已变化，请先核对上次运行。"))
            state = previous
        else:
            if previous and previous.runs:
                raise ReviewRequired(self.tr("请先恢复或结束上次运行的待办。"))
            state = previous.switch_plan(plan, device) if previous else State(plan, device=device)
        self._queue = Scheduler(state)
        self.production = plan.production
        self.queue.recover(time.time())
        ledger = self.home_store.read()
        if ledger.account_review:
            raise ReviewRequired(self.tr("请核对账号与家园终端的归属。"))
        if self._uses_home(self._member_tasks()):
            if ledger.account != plan.account:
                try:
                    with self.home_store.edit(account=ledger.account) as current:
                        resolve_ledger_accounts(current)
                        if current.account != plan.account:
                            current.bind_empty(plan.account)
                        ledger = current
                except ValueError as exc:
                    raise ReviewRequired(self.tr("请核对账号与家园终端的归属。")) from exc
            if ledger.slots and not ledger.uncertain:
                self.queue.recover_production(time.time(), ledger.next_check, [r.id for r in ledger.slots])
        state.intent = "running"
        self.persist()
        if not self.trial:
            # A global pause may have arrived before this host acquired the queue.
            if self.paused or self.executor.paused:
                self.runtime.hold.touch()
            else:
                self.runtime.hold.unlink(missing_ok=True)

    def run(self):
        plan, self.pending_plan = self.pending_plan, None
        key, self.single_route_key = self.single_route_key, None
        if not key and plan is None:
            raise ValueError(self.tr("请从超级队列或家园终端启动。"))
        try:
            with self.runtime.claim():
                if key:
                    return self._single(key)
                self.single_kind = ""
                self.commands = SimpleQueue()
                self.skip_id = ""
                self.wait_message = ""
                self.blocked = set()
                self._load(plan)
                try:
                    self._dispatch()
                except (ReviewRequired, RouteInputReleaseError, InputFocusError, RoutePause):
                    self.queue.state.intent = "review"
                    raise
                finally:
                    self.queue.recover(time.time())
                    if self.queue.state.intent != "review":
                        self.queue.state.intent = "stopped"
                    self.persist()
        finally:
            self.single_kind = ""
            self._queue = None
            self.production = False
            self.trial = False

    def _dispatch(self):
        queue = self.queue
        state = queue.state
        for _ in self.loop(time_out=math.inf, yield_frame=False):
            self.executor.check_enabled()
            if self.paused or self.executor.paused:
                self.executor.sleep(0.1)
                continue
            if self._device() != state.device:
                raise ReviewRequired(self.tr("设备已变化，请先核对上次运行。"))
            if state.unconfirmed:
                raise ReviewRequired(self.tr("操作结果未确认，请先在「运行与恢复」中核对并结束该次执行。"))
            if state.intent == "review":
                raise ReviewRequired(self.tr("请核对账号与家园终端的归属。"))
            if state.intent == "paused":
                self.pause()
                state.intent = "running"
                self.persist()
                continue
            while not self.commands.empty():
                key, discard = self.commands.get()
                if key in state.history:
                    queue.resolve(key, time.time(), discard=discard)
            available = self._check_home()
            now = time.time()
            key = queue.select(now, production=available, blocked=self.blocked)
            if queue.dirty:
                self.persist()
            if self.trial and (not key or (state.history[key].start is not None and key not in state.runs)):
                return
            if not key:
                if queue.next_at:
                    self.wait_message = (
                        self.tr("下次运行") + " " + time.strftime("%m-%d %H:%M:%S", time.localtime(queue.next_at))
                    )
                elif any(h.isolated for h in state.history.values()):
                    self.wait_message = self.tr("待核对")
                elif self.blocked:
                    self.wait_message = self.tr("已有待办")
                else:
                    self.wait_message = self.tr("等待唤醒")
                self.sleep(min(1, max(0.1, (queue.next_at or now + 1) - now)))
                continue
            self.wait_message = ""
            self._run_member(queue.acquire(key, now))
            self.sleep(0.25)

    def _run_member(self, run):
        queue = self.queue
        member = queue.members[run.member_id]
        self.info_set(self.tr("轮次"), queue.state.cycle)
        self.info_set(self.tr("当前成员"), member.label or member.target)
        self.persist()
        ctx = self.queue_context = MemberSession(self, queue, run)
        try:
            try:
                self.executor.check_enabled()
                result = self._execute(ctx)
                ctx.elapsed()
                if self.skip_id == run.id and member != PRODUCTION:
                    result = Done("skipped")
                queue.apply(run, result, time.time())
            except ReviewRequired as exc:
                if run.unsafe:
                    queue.fail(run, time.time(), exc)
                raise
            except (FinishedException, TaskDisabledException, RouteInputReleaseError, InputFocusError):
                raise
            except Exception as exc:
                self.logger.exception(f"Queue member {member.id} failed")
                if member == PRODUCTION:
                    ledger = terminal_store.read()
                    if ledger.uncertain or (ledger.running and not ledger.slots):
                        run.unsafe = True
                    elif ledger.slots:
                        run.checkpoint = {"slots": [row.id for row in ledger.slots]}
                queue.fail(
                    run,
                    time.time(),
                    exc,
                    retry=ctx.retry_allowed,
                    permanent=isinstance(exc, (InvalidMember, FileNotFoundError, MapLockedError, WaypointLockedError)),
                )
            finally:
                self.queue_context = None
            self.persist()
        finally:
            self.skip_id = ""

    def _execute(self, ctx):
        m = ctx.member
        if m.kind == "order":
            with terminal_store.edit() as state:
                added = state.queue_order(
                    m.id, ctx.run.id, int(m.target), m.options.get("quantity", 1), kiln=m.options.get("kiln", False)
                )
            return Done() if added else Done("pending")
        if m.kind == "task":
            return ctx.task()
        if m == PRODUCTION:
            return self._produce(ctx)
        try:
            plan = (route_store if m.kind == "route" else patrol_store).load(m.target)
            if not plan.runnable:
                raise InvalidMember(m.target)
            ctx.verify(folder_revision(plan.directory))
        except (KeyError, ValueError, OSError) as exc:
            raise InvalidMember(str(exc)) from exc
        self._logged_in = False
        self.ensure_main(time_out=self.start_ensure_main_timeout)
        if m.kind == "route":
            self.run_route(plan)
        else:
            previous = None
            saved = ctx.checkpoint
            if saved:
                report = Path(saved.get("report", "")).name
                previous = Progress(
                    plan,
                    "yielded",
                    saved.get("segment"),
                    frozenset(saved["completed"]),
                    tuple(saved["position"]) if saved.get("position") else None,
                    (),
                    None,
                    report=REPORTS_DIR / "patrol" / report if report else None,
                    subroute=saved.get("subroute"),
                    in_flight=saved.get("in_flight", False),
                )
            self.run_patrol(plan.directory, previous=previous)
            if isinstance(ctx.result, Yield) and self.progress and self.progress.report:
                ctx.result.checkpoint["report"] = self.progress.report.name
        return ctx.result or Done()

    def _produce(self, ctx):
        state = terminal_store.read()
        # A manual inventory scan or cancellation can settle a deferred wave while stopped.
        ids = ctx.checkpoint.get("slots")
        if ids and ids != [r.id for r in state.slots]:
            if state.slots or state.running or state.uncertain:
                raise ReviewRequired(self.tr("有批次尚未核实入包，请检查游戏后更新库存。"))
            return Done()
        self._logged_in = False
        self.ensure_main(time_out=self.start_ensure_main_timeout)
        if state.deliver_after and state.delivery <= state.stock and not state.running and not state.stale:
            ctx.before_action()
            # Disarm before clicking. Always reopen the board and verify each current card.
            with terminal_store.edit() as current:
                if current != state:
                    raise ReviewRequired(self.tr("运行记录已变化，请重新核对。"))
                current.deliver_after = 0
                current.stale = True

            def acknowledge(order):
                with terminal_store.edit() as current:
                    current.confirm_delivery(order)

            scan = OrderBoard(self).scan(planned=state.delivery_orders, on_delivery=acknowledge)
            if scan.submitted != state.deliver_after or terminal_store.read().delivery:
                raise ReviewRequired(self.tr("订单未全部确认交付，请核对看板和终端预留。"))
            return Done()
        visit = TerminalRunner(self, terminal_store).advance(
            threshold=ctx.queue.state.plan.threshold,
            should_yield=ctx.should_yield,
            wake=ctx.entry == Entry.WAKE,
        )
        if visit.blocked or (not visit.progressed and not visit.check_at and state.deliver_after):
            # Gathering and harvest can change the backpack without updating the ledger.
            # Recheck once after backoff, unless another member already supplied a fresh scan.
            with terminal_store.edit() as current:
                if current.deliver_after and not current.stale and current.delivery <= current.stock:
                    # The new scan satisfied the reservation. Leave it valid for the board visit.
                    return Done()
                if not current.running and not current.uncertain:
                    current.stale = True
            ctx.queue.state.history[PRODUCTION.id].blocked_until = time.time() + 60
            return Done("materials")
        if visit.check_at:
            pending = terminal_store.read().slots
            slots = {"slots": [r.id for r in pending], "observed": [r.observed for r in pending]}
            if ctx.entry == Entry.WAKE and slots["observed"] == ctx.checkpoint.get("observed"):
                slots["stalls"] = ctx.checkpoint.get("stalls", 0) + 1
                if slots["stalls"] >= 6:
                    raise InvalidMember(self.tr("成员长时间没有进展。"))
            if visit.yielded:
                if self.skip_id == ctx.run.id:
                    return Defer(max(time.time() + 5, visit.check_at), slots)
                return Yield(slots)
            return Defer(max(visit.check_at, time.time() + 1), slots)
        return Done()
