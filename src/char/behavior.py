"""角色行为适配层与职业基类。持有真实 BaseChar 对象，不替换 combat.chars。"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from math import isfinite
from typing import TYPE_CHECKING, Any, cast

from src.char.base_char import BaseChar, SkillCastResult, SwitchPriority
from src.combat.combat_events import FlashDefensePreempted, InterruptKind
from src.combat.default_scheduler.actions import ActionStep, PerformResult, act_skill
from src.combat.default_scheduler.effects import EffectPolicy, GameplayEffect
from src.combat.default_scheduler.game_mechanics import ScopedTimers
from src.combat.default_scheduler.rules import AxisRule

if TYPE_CHECKING:
    import numpy as np

    from src.combat.combat import Combat
    from src.combat.combat_events import CombatEvent
    from src.combat.combat_state import CombatState
    from src.combat.default_scheduler.scheduler import DefaultScheduler
    from src.core.base_game_task import BaseGameTask


class BaseBehavior:
    """角色行为基类：包装真实 BaseChar 实例并代理常用战斗服务。"""

    defer_opening: bool = False
    role_order: int = 60
    DONE_EVENT: str = ""
    BUFF_NAME: str | None = None
    BUFF_DURATION: float = 0.0
    MAX_FIELD_DURATION: float = 6.0
    MARK_RESERVATIONS: tuple[tuple[str, int], ...] = ()

    def __init__(self, char: BaseChar) -> None:
        self._rotation: deque[ActionStep] | None = None
        self._step_preempt = False
        self.char = char
        self.combat = char.combat
        self._timers = ScopedTimers(self.combat)
        self._confirmed_skills: dict[str, float] = {}
        self._step_frame: np.ndarray | None = None

    @contextmanager
    def use_step_frame(self, frame: np.ndarray | None) -> Generator[None]:
        """仅在当前队列动作执行期间提供调度帧。"""
        previous = self._step_frame
        self._step_frame = frame
        try:
            yield
        finally:
            self._step_frame = previous

    @property
    def index(self) -> int:
        return self.char.index

    @property
    def char_name(self) -> str:
        return self.char.char_name

    @property
    def name(self) -> str:
        return self.char.name

    @property
    def task(self) -> BaseGameTask:
        return self.char.task

    @property
    def state(self) -> CombatState:
        return self.combat.state

    @property
    def clock(self):
        return self.combat.state.clock

    def _now(self) -> float:
        return self.clock.now if self.state.policy.track_timers else self.task.active_time()

    @property
    def timers(self):
        return self.combat.state.timers

    @property
    def mechanics(self):
        return getattr(self.combat.scheduler, "mechanics", None)

    def entry_skill_ready(self) -> bool:
        mech = self.mechanics
        if mech is None:
            return True
        return mech.switch_skills.entry_ready(self.index, self.char_name)

    def entry_triggered_this_turn(self) -> bool:
        mech = self.mechanics
        if mech is None:
            return self.last_switch_in_time > self.state.started_at + 0.05
        mech.switch_skills.record_switch(None, self.char)
        return mech.switch_skills.entry_triggered_for(self.index, self.last_switch_in_time)

    def exit_skill_ready(self) -> bool:
        mech = self.mechanics
        if mech is None:
            return True
        return mech.switch_skills.exit_ready(self.index, self.char_name)

    def has_useful_turn(self) -> bool:
        """供交接有用性门控查询；默认 True 保持向后兼容，子类按资源/冷却覆写。"""
        return True

    def break_grace_ready(self) -> bool:
        """破防瞬间是否在场持有高价值破防尾拍（如易伤/星决 R），可暂缓默认破防抢占。"""
        return False

    def defer_break_shield(self) -> bool:
        """在场角色正处于不可被 F 破防打断的重击/收招窗口时返回 True，等完成或切人后再破防。"""
        return False

    @property
    def is_current_char(self) -> bool:
        return self.combat.get_current_char() is self.char

    @property
    def last_switch_time(self) -> float:
        return self.char.last_switch_time

    @property
    def last_switch_in_time(self) -> float:
        return self.char.last_switch_in_time

    @property
    def last_perform(self) -> float:
        return self.char.last_perform

    @property
    def last_perform_end(self) -> float:
        return self.char.last_perform_end

    def uninterruptible(
        self,
        block: InterruptKind | None = None,
        *,
        preempt: bool | None = None,
        frame_action: bool | None = None,
        switch: bool | None = None,
    ):
        return self.combat.uninterruptible(block, preempt=preempt, frame_action=frame_action, switch=switch)

    def emit(self, name: str, *, _ttl: float | None = None, **payload: object) -> CombatEvent:
        scheduler = cast("DefaultScheduler | None", self.combat.scheduler)
        if "_epoch" not in payload and scheduler is not None and hasattr(scheduler, "epoch"):
            payload["_epoch"] = scheduler.epoch
        if _ttl is not None and "_ttl" not in payload:
            payload["_ttl"] = _ttl
        return self.combat.emit(name, source=self.char, **payload)

    def plan_actions(self) -> Sequence[ActionStep] | None:
        """无专属打法的角色也通过动作队列逐拍执行。"""
        return tuple(act_skill(key, on_fail="skip") for key in ("r", "e", "q"))

    def prepend_actions(self, steps: Sequence[ActionStep]) -> None:
        """整段调用在本轮内消化动态追击，普通调度仍交由动作队列处理。"""
        if self._rotation is not None:
            self._rotation.extendleft(reversed(steps))
        else:
            scheduler = cast("DefaultScheduler", self.combat.scheduler)
            scheduler.enqueue_actions(steps, mode="prepend", owner_index=self.index)

    def rotation_steps(self) -> Sequence[ActionStep]:
        return self.plan_actions() or ()

    def rotation_parry_steps(self) -> Sequence[ActionStep]:
        return ()

    def perform_with_step_preemption(self) -> None:
        """只在工坊适配器选中的本次调用内接管抢占，直接调用 perform 仍由调用者管理。"""
        previous = self._step_preempt
        self._step_preempt = True
        try:
            self.char.perform()
        finally:
            self._step_preempt = previous

    def _execute_rotation_step(self, step: ActionStep) -> PerformResult | None:
        if not self._step_preempt or self.combat.flash_monitor is None:
            return self.execute_step(step, still_current=self._can_continue)
        try:
            with self.combat.preempt_perform_on_flash() as signal:
                result = self.execute_step(step, still_current=self._can_continue)
        except FlashDefensePreempted:
            return None
        # 发键后可能直接返回，没有再经过 check_combat。
        return None if signal.is_set() else result

    def perform_rotation(self) -> bool:
        pending = deque(self.rotation_steps())
        self._rotation = pending
        interrupted = False
        try:
            if not pending:
                return self._can_continue()
            for frame in self.char.action_frames(max(self.MAX_FIELD_DURATION, 30.0)):
                if not self._can_continue():
                    return False
                # 黄光也可能落在两步之间。只读取本角色的追击，不分发工坊事件。
                if (
                    self._step_preempt
                    and self.char.preempt_on_parry
                    and self.state.policy.allow_preempt
                    and not self.combat.is_interrupt_blocked(InterruptKind.PREEMPT)
                ):
                    self.prepend_actions(self.rotation_parry_steps())
                if not pending or (interrupted and self.turn_timed_out()):
                    return False
                step = pending.popleft()
                with self.use_step_frame(frame):
                    result = self._execute_rotation_step(step)
                interrupted = result is None
                if interrupted:
                    # 本步可能已发键，下一张有效帧再决定追击和剩余动作，不重放本步。
                    continue
                if result is PerformResult.RETRY and step.on_fail != "skip":
                    return False
                if not pending:
                    return self._can_continue()
            return False
        finally:
            self._rotation = None

    def get_char_ops(self) -> Mapping[str, Callable[..., Any]]:
        """返回角色专属操作映射，供 act_char(op, **params) 调用。"""
        return {}

    def execute_char_op(self, op: str, params: Mapping[str, Any]) -> PerformResult:
        fn = self.get_char_ops().get(op)
        if fn is None:
            fn = getattr(self, f"op_{op}", None)
        if fn is None or not callable(fn):
            raise KeyError(f"Unknown char op {op!r} for {self.char_name}")
        result = fn(**params)
        if result is PerformResult.RETRY or result is False:
            return PerformResult.RETRY
        return PerformResult.COMPLETE

    def execute_step(self, step: ActionStep, *, still_current: Callable[[], bool] | None = None) -> PerformResult:
        """执行单个微动作原子步，支持条件检查、不可打断包裹与完成事件发送。"""
        if step.condition is not None and not step.condition(self.combat, self):
            return PerformResult.COMPLETE
        if still_current is not None and not still_current():
            return PerformResult.RETRY

        guard = self.uninterruptible(step.interrupt_block) if step.interrupt_block else nullcontext()
        with guard:
            ok: PerformResult | bool | None
            if step.kind == "normal":
                ok = self.normal_attack(step.count, interval=step.interval, down_time=step.down_time)
            elif step.kind == "hold":
                ok = self.hold_attack(step.duration, settle=step.settle, stop_when=step.stop_when)
            elif step.kind == "skill":
                ok = self.cast_skill(step.key)
            elif step.kind == "skill_once":
                ok = self.cast_skill_once(step.key, settle=step.settle).sent
            elif step.kind == "dodge":
                ok = self.dodge()
            elif step.kind == "jump":
                ok = self.jump()
            elif step.kind == "block":
                ok = self.block()
            elif step.kind == "sleep":
                self.sleep(step.duration)
                ok = True
            elif step.kind == "char_op":
                ok = self.execute_char_op(step.op, step.params)
            elif step.kind in ("custom", "rotation"):
                if step.fn is None:
                    raise ValueError(f"Custom ActionStep {step.name!r} missing fn")
                ok = step.fn(self.combat, self)
            else:
                raise ValueError(f"Unsupported ActionStep kind: {step.kind!r}")

        result = PerformResult.RETRY if (ok is PerformResult.RETRY or ok is False) else PerformResult.COMPLETE
        if result is PerformResult.COMPLETE and step.on_done_event:
            self.emit(step.on_done_event)
        return result

    def get_axis_rules(self) -> Sequence[AxisRule]:
        return ()

    def on_switch_out(self) -> None:
        """确认已切换到其他角色后清理本次驻场状态。"""

    def can_take_turn(self) -> bool:
        return not self.combat.slot_state(self.char).knocked_out

    def should_defer_skill_turn(self) -> bool:
        return False

    def get_switch_priority(self, current_char: BaseChar | None = None) -> int:
        return SwitchPriority.NORMAL

    def _allies_behaviors(self) -> list[BaseBehavior]:
        return [ally.behavior for ally in self.combat.chars if ally is not self.char]

    def _allies_acted_since(
        self,
        since: float,
        predicate: Callable[[BaseBehavior], bool] | None = None,
    ) -> bool:
        return all(
            ally.last_perform_end >= 0 and ally.last_perform_end > since
            for ally in self._allies_behaviors()
            if predicate is None or predicate(ally)
        )

    def _has_ally(self, predicate: Callable[[BaseBehavior], bool]) -> bool:
        return any(predicate(ally) for ally in self._allies_behaviors())

    def can_execute_role_turn(self, *, check_switch_cd: bool = True) -> bool:
        return (
            self.can_take_turn()
            and (not check_switch_cd or not self.combat.on_switch_cooldown(self.char))
            and not self.should_defer_skill_turn()
        )

    def turn_elapsed(self) -> float:
        if self._rotation is not None and self.last_perform_end >= self.last_switch_in_time and self.last_perform >= 0:
            return self.combat.time_elapsed_accounting_for_freeze(self.last_perform)
        scheduler = cast("DefaultScheduler | None", self.combat.scheduler)
        if scheduler is not None and hasattr(scheduler, "turn_elapsed"):
            return scheduler.turn_elapsed(self.char)
        start = self.last_switch_in_time if self.last_switch_in_time >= 0 else self.last_perform
        if start < 0:
            return 0.0
        return self.combat.time_elapsed_accounting_for_freeze(start)

    def turn_timed_out(self) -> bool:
        return self.MAX_FIELD_DURATION > 0 and self.turn_elapsed() >= self.MAX_FIELD_DURATION

    def apply_effect(self, effect: GameplayEffect) -> None:
        """统一通过调度器 EffectManager 施加 GAS GameplayEffect（计时、标签与事件同源提交）。"""
        scheduler = cast("DefaultScheduler | None", self.combat.scheduler)
        effects = getattr(scheduler, "effects", None)
        if effects is not None:
            effects.apply(effect, self.clock.now, combat=self.combat, behavior=self)
            return
        if effect.buff_timer is not None and self.state.policy.track_timers:
            buff_name, buff_dur = effect.buff_timer
            if buff_name and buff_dur > 0:
                self.timers.set(("team", buff_name), buff_dur)
        for ev_name, ttl in effect.events:
            self.emit(ev_name, _ttl=ttl if ttl > 0 else None)

    def _mark_buff(
        self, combat: Combat | None = None, behavior: BaseBehavior | None = None, *, duration: float | None = None
    ) -> PerformResult:
        duration = self.BUFF_DURATION if duration is None else duration
        if self.BUFF_NAME and duration > 0:
            self.apply_effect(
                GameplayEffect(
                    name=f"buff.{self.BUFF_NAME}",
                    policy=EffectPolicy.DURATION,
                    duration=duration,
                    granted_tags=(f"Buff.Team.{self.BUFF_NAME}",),
                    buff_timer=(self.BUFF_NAME, duration),
                )
            )
        return PerformResult.COMPLETE

    def _emit_done(self, combat: Combat | None = None, behavior: BaseBehavior | None = None) -> PerformResult:
        if self.DONE_EVENT and self._can_continue():
            self.apply_effect(
                GameplayEffect(
                    name=f"done.{self.DONE_EVENT}",
                    policy=EffectPolicy.INSTANT,
                    events=((self.DONE_EVENT, self.BUFF_DURATION or 0.0),),
                )
            )
        return PerformResult.COMPLETE

    def _wait_attack_tick(self, next_at: float) -> None:
        """下一拍已入队。分段等到点击窗口，冻结或中断时交回调度器复核。"""
        for _ in range(4):  # 最长点击间隔 0.2 秒
            now = self._now()
            if now >= next_at or not self.char.wait_action(min(0.05, next_at - now)):
                return
            if self._now() <= now or not self._can_continue():
                return

    def _can_continue(self) -> bool:
        return self.state.active and self.is_current_char and not self.combat.should_yield_perform(self.char)

    def skill_ready(self, key: str, *, frame=None) -> bool:
        return self.char.skill_ready(key, frame=frame)

    def read_skill_state(self, key: str, *, frame=None) -> bool | None:
        """读取技能三态：True=就绪，False=有效在场帧确认未就绪，None=取帧失败或已切出。"""
        if (
            type(self).skill_ready is BaseBehavior.skill_ready
            and "skill_ready" not in self.__dict__
            and type(self.char).skill_ready is BaseChar.skill_ready
            and "skill_ready" not in self.char.__dict__
        ):
            return self.char.skill_state(key, frame=frame)
        if not (self.state.active and self.is_current_char and self.state.hud_visible):
            return None
        if self.skill_ready(key, frame=frame):
            return True
        if not (self.state.active and self.is_current_char and self.state.hud_visible):
            return None
        return False

    def cast_skill_once(self, key: str, *, settle: float = 0.35) -> SkillCastResult:
        result = self.char.cast_skill_once(key, settle=settle)
        if result is SkillCastResult.CONFIRMED:
            self._confirmed_skills[key] = self.clock.now
        return result

    def _cast_single_charge(self, key: str) -> SkillCastResult:
        """入场和星决演出会吞后续输入。只在同一角色的单次充能技能仍亮时补发。"""
        if not self._can_continue() or not self.can_take_turn() or self.turn_timed_out():
            return SkillCastResult.NOT_SENT
        result = self.cast_skill_once(key, settle=0.23)
        if result is SkillCastResult.CONFIRMED:
            return result
        for frame in self.task.loop(time_out=1.0, raise_if_time_out=False):
            if frame is None:
                continue
            if self.combat.update_state(frame) is not self.char or not self._can_continue() or self.turn_timed_out():
                break
            if not self.can_take_turn():
                break
            if not self.skill_ready(key, frame=frame):
                # 冷却可能在上次动作的确认窗口之后才出现。沿用同角色、同画面的确认条件。
                if result.sent:
                    self._confirmed_skills[key] = self.clock.now
                    if key == "e":
                        self.combat.remember_skill_cooldown(self.char, frame=frame)
                    return SkillCastResult.CONFIRMED
                break
            attempt = self.cast_skill_once(key, settle=0.23)
            if attempt is SkillCastResult.CONFIRMED:
                return attempt
            if attempt.sent:
                result = attempt
        return result

    def confirmed_remaining(self, keys: tuple[str, ...], duration: float) -> float:
        """仅按技能确认时间估算铺场剩余窗口，空回合不能延长它。"""
        last = max((self._confirmed_skills[k] for k in keys if k in self._confirmed_skills), default=None)
        if last is None or last > self.clock.now:
            return 0.0
        return max(0.0, duration - (self.clock.now - last))

    def cast_skill(self, key: str) -> bool:
        ok = self.char.cast_skill(key)
        if ok:
            self._confirmed_skills[key] = self.clock.now
        return ok

    def normal_attack(
        self,
        count: int = 1,
        *,
        interval: float | None = None,
        down_time: float | None = None,
        start_segment: int = 0,
    ) -> bool:
        if start_segment == 0:
            return self.char.normal_attack(count, interval=interval, down_time=down_time)
        return self.char.normal_attack(count, interval=interval, down_time=down_time, start_segment=start_segment)

    def hold_attack(
        self,
        duration: float,
        *,
        settle: float = 0.0,
        stop_when: Callable[[np.ndarray], bool] | None = None,
    ) -> bool:
        """保持左键，直到满足停手条件、超时或动作被打断，再在原输入设备上松开。"""
        if stop_when is None:
            return self.char.hold_attack(duration, settle=settle)
        if any(t < 0 or not isfinite(t) for t in (duration, settle)):
            raise ValueError("Hold and settle times must be finite and nonnegative")
        if not self.char.wait_action():
            return False
        interaction = self.task.executor.interaction
        try:
            with self.combat.input_lock:
                interaction.mouse_down(key="left")
            for frame in self.task.loop(time_out=duration, raise_if_time_out=False):
                self.char.check_combat()
                if (
                    self.task.executor.interaction is not interaction
                    or not self.state.active
                    or self.combat.update_state(frame) is not self.char
                    or self.combat.handle_frame_action()
                    or self.combat.should_yield_perform(self.char)
                ):
                    return False
                if frame is not None and stop_when(frame):
                    break
        finally:
            with self.combat.input_lock:
                interaction.mouse_up(key="left")
        return not settle or self.char.wait_action(settle)

    def dodge(self) -> bool:
        return self.char.dodge()

    def jump(self) -> bool:
        return self.char.jump()

    def block(self) -> bool:
        return self.char.block()

    def sleep(self, sec: float, check_combat: bool = True) -> None:
        self.combat.sleep(sec, check_combat=check_combat)
