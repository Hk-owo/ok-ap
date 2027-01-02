"""内置默认调度器，协调队伍轴、角色行为、动作队列与切人交接。"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from contextlib import suppress
from inspect import signature
from threading import RLock
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

from src.char.base_char import BaseChar, SwitchPriority
from src.char.behavior import BaseBehavior
from src.char.roles import RoleDPSBehavior
from src.char.roster import resolve_behaviors
from src.combat.base_scheduler import BaseScheduler
from src.combat.combat_events import CombatEvent, PreemptBlockedError
from src.combat.combat_policy import CombatPolicy

from .action_queue import ActionQueue
from .actions import AbilityExecution, AbilityOutcome, AbilityRunner, ActionStep, PerformResult
from .axes.registry import AxisCoordinator
from .effects import EffectManager
from .event_board import EventBoard
from .game_mechanics import GameMechanics
from .handoff import HandoffController, PendingHandoff
from .rules import AxisRule, dispatch_events, merge_rules
from .tags import TAG_BOSS_BROKEN, TAG_BOSS_CAN_BREAK, TAG_BOSS_FURY, TagContainer
from .vision import AsyncSnapshot, update_vision
from .workshop import WorkshopBehavior, has_custom_chars, pick_teammate

if TYPE_CHECKING:
    import numpy as np

    from src.combat.combat import Combat

__all__ = ["DefaultScheduler", "PendingHandoff"]


class DefaultScheduler(BaseScheduler):
    """根据战斗事件、队伍轴和角色状态安排下一步动作。"""

    policy = CombatPolicy(auto_break_shield=True)
    # 派生方案或自定义角色默认保留整段动作；需要官方微动作的派生方案显式设为 False。
    use_character_actions: bool | None = None
    # 切人后僵直窗口内，因瞬时吞键失败（NOT_SENT）的微动作在队列头部做有上限的原地重试；
    # 若本回合尚未成功执行任何动作（常见于入场技 1.2s~2.35s 后摇），放宽首拍重试预算。
    POST_SWITCH_RETRY_WINDOW: float = 0.65
    POST_SWITCH_RETRY_LIMIT: int = 4
    OPENING_STEP_RETRY_WINDOW: float = 2.20
    OPENING_STEP_RETRY_LIMIT: int = 26

    def __init__(self, combat: Combat) -> None:
        super().__init__(combat)
        mode = self.use_character_actions
        if mode is None:
            mode = type(self) is not DefaultScheduler or has_custom_chars(combat)
        self._character_actions = mode
        self._opening = True
        self._rules_loaded = False
        self._behaviors: dict[int, BaseBehavior] = {}
        self._axis_rules: list[AxisRule] = []
        self._stay_index: int | None = None

        self._epoch_lock = RLock()
        self._epoch: int = 0
        self._snapshots: dict[str, AsyncSnapshot] = {}
        self._vision_frame_marks: dict[str, tuple[object, int]] = {}

        self.tags = TagContainer()
        self.effects = EffectManager(self.tags)
        self.board = EventBoard()
        self.mechanics = GameMechanics(combat)
        self.axes = AxisCoordinator(combat)
        self.handoffs = HandoffController(
            combat, self.board, self.tags, useful_turn=lambda char: self.behavior_for(char).has_useful_turn()
        )
        self.runner = AbilityRunner(combat, self.tags)
        self._action_queue = ActionQueue()
        self._trace_sink: Callable[[dict[str, Any]], None] | None = None

        self._retry_after_events_revision: int | None = None
        self._step_retry_counts: dict[int, int] = {}
        self._turn_acted: bool = False
        self._turn_owner_index: int | None = None
        self._turn_start_time: float = -1.0
        self._was_boss_broken: bool = False
        self._break_cycle: int = 0

    @property
    def trace_sink(self) -> Callable[[dict[str, Any]], None] | None:
        return self._trace_sink

    @trace_sink.setter
    def trace_sink(self, sink: Callable[[dict[str, Any]], None] | None) -> None:
        self._trace_sink = sink
        self.handoffs.tracer = sink

    @property
    def epoch(self) -> int:
        with self._epoch_lock:
            return self._epoch

    # ---- 微队列与终止清理 ----

    def clear_actions(self) -> None:
        self._action_queue.clear()
        self._step_retry_counts.clear()

    def enqueue_actions(
        self,
        steps: Sequence[ActionStep],
        *,
        mode: str = "append",
        owner_index: int | None = None,
        event_prepend: bool = False,
    ) -> None:
        self._action_queue.enqueue(
            steps, mode, owner_index, self.combat.state.current_index, event_prepend=event_prepend
        )

    def next_action_name(self) -> str:
        return self._action_queue.next_name()

    def next_action_has_tag(self, prefix: str) -> bool:
        nxt = self._action_queue.peek_next()
        return nxt is not None and nxt.has_tag(prefix)

    def has_queued_action(self, name: str) -> bool:
        return self._action_queue.has_action(name)

    def terminate(
        self,
        reason: str = "",
        *,
        clear_queue: bool = True,
        reset_turn: bool = False,
        advance_epoch: bool = False,
    ) -> None:
        self._stay_index = None
        if reset_turn:
            self._turn_owner_index = None
            self._turn_start_time = -1.0
            self._turn_acted = False
        if advance_epoch:
            self.advance_epoch(reason, clear_queue=clear_queue)
        elif clear_queue:
            self.clear_actions()

    def _record_observed_switch(self, new_char: BaseChar) -> None:
        old_char = None
        if self._turn_owner_index is not None and 0 <= self._turn_owner_index < len(self.combat.chars):
            old_char = self.combat.chars[self._turn_owner_index]
        if old_char is new_char:
            old_char = None
        if old_char is not None:
            self.combat.state.events.drop_source(old_char.index)
            if not self._character_actions:
                self.behavior_for(old_char).on_switch_out()
                for axis in self.axes.axes:
                    axis.on_switch_out(old_char)
        self.mechanics.switch_skills.record_switch(old_char, new_char)

    def _sync_turn_owner(self, current: BaseChar) -> None:
        if self._turn_owner_index is not None and self._turn_owner_index != current.index:
            self._record_observed_switch(current)
            self.advance_epoch("observed_switch")
        elif self._turn_owner_index is None:
            self.mechanics.switch_skills.record_switch(None, current)
        if self._turn_owner_index != current.index or self._turn_start_time < 0:
            self._turn_owner_index = current.index
            self._turn_start_time = self.combat.task.active_time()
            self._turn_acted = False

    def _reset_turn_clock(self, current: BaseChar) -> None:
        self._turn_owner_index = current.index
        self._turn_start_time = self.combat.task.active_time()
        self._turn_acted = False

    def turn_elapsed(self, char: BaseChar) -> float:
        if self._turn_owner_index == char.index and self._turn_start_time >= 0:
            return self.combat.time_elapsed_accounting_for_freeze(self._turn_start_time)
        return (
            0.0
            if char.last_switch_in_time < 0
            else self.combat.time_elapsed_accounting_for_freeze(char.last_switch_in_time)
        )

    # ---- 代际号与异步通道 ----

    def advance_epoch(self, reason: str = "", *, clear_queue: bool = True) -> int:
        with self._epoch_lock:
            self._epoch += 1
            self.handoffs.clear()
            self._vision_frame_marks.clear()
            if clear_queue:
                self.clear_actions()
            return self._epoch

    def update_snapshot(self, key: str, value: object, *, epoch: int | None = None) -> AsyncSnapshot:
        with self._epoch_lock:
            now = (
                self.combat.state.clock.now if self.combat.state.policy.track_timers else self.combat.task.active_time()
            )
            snap = AsyncSnapshot(value=value, epoch=self._epoch if epoch is None else epoch, timestamp=now)
            self._snapshots[key] = snap
            return snap

    def get_snapshot(self, key: str, *, require_current_epoch: bool = True) -> AsyncSnapshot | None:
        with self._epoch_lock:
            snap = self._snapshots.get(key)
            if snap is None or (require_current_epoch and snap.epoch != self._epoch):
                return None
            return snap

    def emit_async(
        self,
        name: str,
        *,
        epoch: int,
        source_index: int | None = None,
        ttl: float | None = None,
        **payload: object,
    ) -> bool:
        with self._epoch_lock:
            if epoch != self._epoch:
                return False
            enriched = {**payload, "_epoch": epoch, **({"_ttl": ttl} if ttl is not None else {})}
            event = CombatEvent(name, source_index, self.combat.state.clock.now, MappingProxyType(enriched))
        self.combat.state.events.emit(event)
        return True

    # ---- 行为与规则装配 ----

    def _register_mark_reservations(self, behaviors: dict[int, BaseBehavior]) -> None:
        self.mechanics.mark_reserves.clear()
        for beh in behaviors.values():
            for elem, minimum in beh.MARK_RESERVATIONS:
                self.mechanics.mark_reserves.reserve(beh.index, elem, minimum, reason=beh.char_name)

    def _ensure_behaviors(self) -> dict[int, BaseBehavior]:
        if not self._behaviors or len(self._behaviors) != len(self.combat.chars):
            self._behaviors = resolve_behaviors(self.combat)
            self._register_mark_reservations(self._behaviors)
        return self._behaviors

    def behavior_for(self, char: BaseChar) -> BaseBehavior:
        if self._character_actions:
            behavior = self._behaviors.get(char.index)
            if behavior is None or behavior.char is not char:
                if behavior is not None:
                    self.clear_actions()
                behavior = self._behaviors[char.index] = WorkshopBehavior(char)
            return behavior
        behaviors = self._ensure_behaviors()
        beh = behaviors.get(char.index)
        if beh is None or beh.char is not char:
            self._behaviors = resolve_behaviors(self.combat)
            self._register_mark_reservations(self._behaviors)
            return self._behaviors[char.index]
        return beh

    def get_default_axis_rules(self) -> tuple[AxisRule, ...]:
        def should_preempt(combat: Combat, _event: CombatEvent) -> bool:
            current = combat.get_current_char()
            if current is None:
                return False
            current_beh = self.behavior_for(current)
            if isinstance(current_beh, RoleDPSBehavior) or current_beh.break_grace_ready():
                return False
            return any(
                ally is not current
                and isinstance(b := self.behavior_for(ally), RoleDPSBehavior)
                and b.can_execute_role_turn()
                for ally in combat.chars
            )

        return (
            AxisRule(
                name="routine.boss_broken_dps",
                event="boss.broken",
                priority=10,
                switch=True,
                target=None,
                require_tags=(TAG_BOSS_BROKEN,),
                condition=should_preempt,
                revalidate=lambda c, t: (
                    c.state.boss.broken
                    and isinstance(b := self.behavior_for(t), RoleDPSBehavior)
                    and b.can_execute_role_turn()
                ),
            ),
        )

    def reload_axis_rules(self) -> list[AxisRule]:
        if self._character_actions:
            self._rules_loaded = True
            return []
        behaviors = self._ensure_behaviors()
        matched_axes = self.axes.resolve(behaviors)
        char_rules = (rule for b in behaviors.values() for rule in b.get_axis_rules())
        team_rules = (rule for ax in matched_axes for rule in ax.get_axis_rules())
        self._axis_rules = merge_rules(
            self.get_default_axis_rules(),
            sorted(char_rules, key=lambda r: not r.enabled),
            sorted(team_rules, key=lambda r: not r.enabled),
            cast(Iterable[AxisRule], self.combat.meta.get("axis_rules", ())),
        )
        self._rules_loaded = True
        return self._axis_rules

    def _ensure_rules_loaded(self) -> None:
        if not self._rules_loaded:
            self.reload_axis_rules()

    # ---- 状态同步、事件分派与交接 ----

    def _resolve_switch_target(self, current: BaseChar, spec: object) -> BaseChar | None:
        if spec is None:
            return self.choose_switch_target(current)
        if isinstance(spec, BaseChar):
            resolved = spec if any(a is spec for a in self.combat.chars) else None
        elif isinstance(spec, str) or (isinstance(spec, type) and issubclass(spec, BaseChar)):
            resolved = self.combat.has_char(spec)
        else:
            return None
        if resolved is None or resolved is current:
            return None
        return resolved if self.behavior_for(resolved).can_execute_role_turn() else None

    def sync_break_cycle(self) -> int:
        boss = self.combat.state.boss
        if boss.present or boss.broken:
            if self._was_boss_broken and not boss.broken:
                self._break_cycle += 1
            self._was_boss_broken = boss.broken
        return self._break_cycle

    def _sync_state(self) -> None:
        now = self.combat.state.clock.now
        self.board.prune(now)
        self.effects.tick(now)
        self.sync_break_cycle()
        boss = self.combat.state.boss
        self.effects.sync_while_active("state.boss_broken", boss.broken, (TAG_BOSS_BROKEN,), now)
        self.effects.sync_while_active("state.boss_fury", boss.fury, (TAG_BOSS_FURY,), now)
        self.effects.sync_while_active("state.boss_can_break", boss.can_break_shield, (TAG_BOSS_CAN_BREAK,), now)
        if not boss.broken:
            self.board.clear("boss.broken")

    def process_events(self) -> bool:
        if self._character_actions:
            return False
        self._ensure_rules_loaded()
        self._sync_state()
        if self.handoffs.switch_in_progress:
            return False
        consumed = dispatch_events(
            self.combat,
            self.board,
            self._axis_rules,
            lambda: self.epoch,
            self._apply_event_rule,
            tags=self.tags,
            tracer=self._trace_sink,
        )
        current = self.combat.get_current_char()
        if self.combat.state.active and current is not None:
            self.handoffs.request_best(current, self._resolve_switch_target)
        return consumed

    def _apply_event_rule(self, rule: AxisRule, event: CombatEvent) -> None:
        if rule.stay and event.source_index == self.combat.state.current_index:
            self._stay_index = event.source_index
        if not rule.switch:
            if rule.steps:
                self.enqueue_actions(
                    rule.steps,
                    mode=rule.step_mode,
                    owner_index=self.combat.state.current_index,
                    event_prepend=rule.step_mode == "prepend",
                )
            return
        self.handoffs.register(rule, event)

    def _on_switched(self, switched: BaseChar, steps: Sequence[ActionStep], target: BaseChar) -> None:
        self._record_observed_switch(switched)
        self.advance_epoch("switch")
        self._reset_turn_clock(switched)
        if steps and switched is target:
            self._start_plan(switched, steps)

    def apply_pending_switch(self, current: BaseChar) -> bool:
        if self._character_actions:
            return False
        if self._turn_owner_index is None:
            self._sync_turn_owner(current)
        self._sync_state()
        return self.handoffs.apply_pending(
            current,
            self._resolve_switch_target,
            on_switched=self._on_switched,
            on_before_switch=lambda: setattr(self, "_stay_index", None),
        )

    def _turn_timed_out(self, current: BaseChar, behavior: BaseBehavior, *, axis_only: bool = False) -> bool:
        overrides = [limit for axis in self.axes.axes if (limit := axis.max_field_duration_for(current)) is not None]
        if len(overrides) == 1:
            return overrides[0] > 0 and behavior.turn_elapsed() >= overrides[0]
        return not axis_only and behavior.turn_timed_out()

    def _handle_flash_preempt(self, current: BaseChar, behavior: BaseBehavior) -> None:
        self.terminate("flash_defense", clear_queue=False, advance_epoch=True)
        if not self.combat.state.active or self.combat.get_current_char() is not current:
            self.clear_actions()
            return
        self._expire_turn(current, behavior)

    def _expire_turn(self, current: BaseChar, behavior: BaseBehavior, *, axis_only: bool = False) -> bool:
        if self._turn_timed_out(current, behavior, axis_only=axis_only):
            self.clear_actions()
            self.combat.slot_state(current).last_perform_end = self.combat.task.active_time()
            behavior._emit_done()
            self._rotate(current)
            return True
        return False

    def _rotate(self, current: BaseChar) -> None:
        if self._turn_owner_index is None:
            self._sync_turn_owner(current)
        target = self.choose_switch_target(current)
        if target is None:
            self._reset_turn_clock(current)
            self.combat.sleep(0.1)
            return
        try:
            self.handoffs.execute_switch(target, on_switched=self._on_switched)
        except PreemptBlockedError:
            self.combat.sleep(0.05)

    def try_break_shield(self) -> bool:
        if not self._character_actions:
            current = self.combat.get_current_char()
            if current is not None and self.behavior_for(current).defer_break_shield():
                return False
        return super().try_break_shield()

    # ---- 主循环与逐拍执行 ----

    def _on_frame(self) -> bool:
        current = self.combat.get_current_char()
        if current is not None and not self.handoffs.switch_in_progress:
            self._sync_turn_owner(current)
        frame = self.combat.task.executor.nullable_frame()
        if frame is not None:
            update_vision(self, frame)
        return self.process_events()

    def run(self) -> None:
        self._ensure_rules_loaded()
        # 只在入战时检查一次签名，不能捕获动作内部的 TypeError 后重试。
        step = self.step
        try:
            signature(step).bind(None)
        except TypeError:
            accepts_frame = False
        else:
            accepts_frame = True
        previous = self.combat.frame_action
        if not self._character_actions:
            self.combat.frame_action = self._on_frame
        try:
            for frame in self.combat.frames():
                if accepts_frame:
                    step(frame)
                else:
                    step()
        finally:
            self.combat.frame_action = previous

    def _pop_next_step(self, current: BaseChar) -> ActionStep | None:
        behavior = self.behavior_for(current)
        return self._action_queue.pop_ready(lambda s: self.runner.can_activate(s, behavior))

    def _execute_switch_step(
        self, current: BaseChar, step: ActionStep, still_current: Callable[[], bool]
    ) -> PerformResult:
        target = self._resolve_switch_target(current, step.target)
        if target is None or not still_current():
            return PerformResult.RETRY
        self._mark_perform_end(current)
        self.handoffs.execute_switch(target, on_switched=self._on_switched)
        if step.on_done_event:
            self.combat.emit(step.on_done_event, source=current, _epoch=self.epoch)
        return PerformResult.COMPLETE

    def step(self, frame: np.ndarray | None = None) -> None:
        current = self._prepare_turn()
        if current is None:
            return
        behavior = self.behavior_for(current)
        # 即使没有闪光打断，持续重排的视觉动作也必须能退出。
        if self._action_queue and self._expire_turn(current, behavior, axis_only=True):
            return
        if not self._action_queue:
            self._plan_turn(current, behavior)

        if not self._is_current(current):
            self.clear_actions()
            return
        if not self._action_queue or self._run_queued_step(current, behavior, frame):
            self._finish_turn(current)

    def _is_current(self, current: BaseChar) -> bool:
        return self.combat.state.active and self.combat.get_current_char() is current

    def _prepare_turn(self) -> BaseChar | None:
        self._ensure_rules_loaded()
        combat = self.combat
        current = combat.get_current_char()
        if current is None:
            self.terminate("no_current_char", clear_queue=True, reset_turn=True)
            combat.raise_not_in_combat("cannot find current char")
        self._sync_turn_owner(current)
        self._action_queue.clear_if_other_owner(current.index)
        if self._stay_index != current.index:
            self._stay_index = None

        if self._opening:
            self._opening = False
            opener = self.choose_opener(current)
            if opener is not current:
                self._stay_index = None
                with suppress(PreemptBlockedError):
                    self.handoffs.execute_switch(opener, on_switched=self._on_switched)
                return None

        self.process_events()
        if not self._is_current(current):
            self.terminate("inactive_or_switched", clear_queue=True, reset_turn=True)
            return None
        if self.apply_pending_switch(current):
            return None
        if self.handoffs.waiting and not self._action_queue:
            if not self.handoffs.pending:
                self.handoffs.waiting = False
                self._rotate(current)
            return None
        self.handoffs.waiting = False
        return current

    def _plan_turn(self, current: BaseChar, behavior: BaseBehavior) -> None:
        team_plan = self.axes.select("plan_conflict", lambda axis: axis.plan_for(current))
        planned = team_plan if team_plan is not None else behavior.plan_actions()
        if planned and self._is_current(current):
            self._start_plan(current, planned)

    def _start_plan(self, current: BaseChar, steps: Sequence[ActionStep]) -> None:
        self.enqueue_actions(steps, mode="replace", owner_index=current.index)
        if steps[0].kind != "rotation":
            self.combat.record_perform(current)

    def _mark_perform_end(self, current: BaseChar) -> None:
        self.combat.slot_state(current).last_perform_end = self.combat.task.active_time()

    def _run_queued_step(self, current: BaseChar, behavior: BaseBehavior, frame: np.ndarray | None) -> bool:
        """仅当本拍完成且可以进入回合收尾时返回 True。"""
        queue = self._action_queue
        queue_rev = queue.revision

        def still() -> bool:
            return queue.revision == queue_rev and self._is_current(current)

        step = self._pop_next_step(current)
        # 条件回调可能切人或重排队列，不能按旧计划继续结算。
        if not still():
            return False
        if step is None:
            if queue:
                return False
            self._mark_perform_end(current)
            return True

        event_insertion = queue.event_insertion
        ex = self.runner.execute_step(
            current,
            behavior,
            step,
            frame=frame,
            still_current=still,
            execute_switch=lambda s: self._execute_switch_step(current, s, still),
            tracer=self._trace_sink,
        )
        if ex.outcome is AbilityOutcome.CANCELLED:
            if ex.reason == "flash_preempt" and step.kind != "rotation":
                self._handle_flash_preempt(current, behavior)
            else:
                self.terminate(ex.reason, clear_queue=(step.kind != "switch"))
            return False
        if not self._is_current(current):
            self.terminate("post_step_switched", clear_queue=(step.kind != "switch"))
            return False
        self.process_events()
        if not self._is_current(current):
            self.terminate("post_step_switched", clear_queue=True)
            return False
        if (
            not queue
            and queue.revision == queue_rev
            and ex.result is PerformResult.COMPLETE
            and step.kind not in ("switch", "rotation")
        ):
            self._mark_perform_end(current)
        if self.apply_pending_switch(current) or queue.revision != queue_rev:
            return False
        if ex.result is PerformResult.RETRY:
            retry_in_place = self._should_retry_step_in_place(current, behavior, step, ex)
            if not still():
                return False
            if retry_in_place:
                self._step_retry_counts[id(step)] = self._step_retry_counts.get(id(step), 0) + 1
                self.enqueue_actions((step,), mode="prepend", owner_index=current.index)
                return False
            self._step_retry_counts.pop(id(step), None)
            if step.on_fail in ("retry", "clear"):
                queue.clear_failed_plan(event_insertion)
                if step.on_fail == "retry":
                    if queue:
                        self._retry_after_events_revision = queue.revision
                    return False
        else:
            self._step_retry_counts.pop(id(step), None)
            if ex.outcome is AbilityOutcome.COMPLETED and step.kind not in ("switch", "sleep"):
                self._turn_acted = True
        return not queue

    def _should_retry_step_in_place(
        self,
        current: BaseChar,
        behavior: BaseBehavior,
        step: ActionStep,
        ex: AbilityExecution,
    ) -> bool:
        """切人僵直期内遇到未发出（FAILED/NOT_SENT）的动作时，允许在队头做有上限的原地重试。"""
        if ex.outcome is not AbilityOutcome.FAILED:
            return False
        if step.kind not in ("skill", "skill_once", "normal", "hold", "char_op", "custom"):
            return False
        if self._turn_start_time < 0.0:
            return False
        window = self.POST_SWITCH_RETRY_WINDOW if self._turn_acted else self.OPENING_STEP_RETRY_WINDOW
        limit = self.POST_SWITCH_RETRY_LIMIT if self._turn_acted else self.OPENING_STEP_RETRY_LIMIT
        if self.turn_elapsed(current) > window:
            return False
        if self._step_retry_counts.get(id(step), 0) >= limit:
            return False
        if step.kind in ("skill", "skill_once") and not behavior.skill_ready(step.key):
            return False
        return self._is_current(current)

    def _finish_turn(self, current: BaseChar) -> None:
        stay = self._stay_index == current.index
        self._stay_index = None
        replan = self._retry_after_events_revision == self._action_queue.revision
        self._retry_after_events_revision = None
        if stay or replan:
            return
        if self.handoffs.pending:
            self.handoffs.waiting = True
            return
        self._rotate(current)

    # ---- 首发与兜底轮换 ----

    def choose_opener(self, current: BaseChar) -> BaseChar:
        if self._character_actions:
            if current.defer_opening:
                return pick_teammate(current, opening=True) or current
            return current
        self._ensure_rules_loaded()
        opener = self.axes.select("opener_conflict", lambda axis: axis.choose_opener())
        if opener is not None and self.behavior_for(opener).can_execute_role_turn(check_switch_cd=False):
            return opener
        for char in sorted(self.combat.chars, key=lambda c: (self.behavior_for(c).role_order, c.index)):
            if self.behavior_for(char).can_execute_role_turn(check_switch_cd=(char is not current)):
                return char
        return current

    def choose_switch_target(self, current: BaseChar) -> BaseChar | None:
        if self._character_actions:
            return None if current.should_stay_on_field() else pick_teammate(current)
        candidates = []
        for char in self.combat.chars:
            if char is current:
                continue
            b = self.behavior_for(char)
            if not b.can_execute_role_turn():
                continue
            prio = b.get_switch_priority(current_char=current)
            if prio > SwitchPriority.NO:
                candidates.append(((-prio, b.role_order, char.last_switch_in_time, char.index), char))
        return min(candidates, key=lambda item: item[0])[1] if candidates else None
