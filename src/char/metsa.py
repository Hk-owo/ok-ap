"""米砂专属行为：追踪荆棘 24s 减防、风木增伤与 E 冷却，减防有效时跳过重复铺场。"""

from __future__ import annotations

from collections.abc import Sequence

from src.char.base_char import BaseChar
from src.combat.combat_events import InterruptKind
from src.combat.default_scheduler.actions import ActionStep, PerformResult, act_char, act_custom, act_skill_once

from .roles import RoleEndowBehavior


class MetsaBehavior(RoleEndowBehavior):
    HEAVY_DOWN_TIME: float = 0.65
    HEAVY_SETTLE: float = 0.35
    E_CD: float = 24.0
    BUFF_DURATION: float = 24.0
    SHRED_DURATION: float = 24.0
    WIND_BUFF_DURATION: float = 24.0

    def __init__(self, char: BaseChar) -> None:
        super().__init__(char)
        self._last_r_casted: bool = False

    def is_e_on_cd(self) -> bool:
        if self.is_current_char:
            return not self.skill_ready("e")
        return self._timers.active(("char", self.index, "metsa_e_cd"))

    def has_shred_active(self) -> bool:
        return self._timers.active(("team", "metsa_def_shred"))

    def has_wind_buff_active(self) -> bool:
        return self._timers.active(("team", "metsa_wind_buff"))

    def has_useful_turn(self) -> bool:
        return (
            not self.is_e_on_cd()
            or self.combat.slot_state(self.char).burst_ready
            or not self.has_wind_buff_active()
            or not self.has_shred_active()
        )

    def op_metsa_r(self) -> PerformResult:
        self._last_r_casted = False
        if not self.skill_ready("r"):
            return PerformResult.COMPLETE
        if not self.cast_skill("r"):
            return PerformResult.RETRY
        self._last_r_casted = True
        self._timers.set(("team", "metsa_wind_buff"), self.WIND_BUFF_DURATION)
        return PerformResult.COMPLETE if self._can_continue() else PerformResult.RETRY

    def op_metsa_e(self) -> PerformResult:
        if not self.skill_ready("e"):
            return PerformResult.COMPLETE
        if self.cast_skill("e"):
            self._timers.set(("char", self.index, "metsa_e_cd"), self.E_CD)
        return PerformResult.COMPLETE if self._can_continue() else PerformResult.RETRY

    def op_metsa_heavy(self, *, duration: float | None = None, settle: float | None = None) -> PerformResult:
        hold_time = self.HEAVY_DOWN_TIME if duration is None else duration
        wait = self.HEAVY_SETTLE if settle is None else settle
        if not self.hold_attack(hold_time, settle=wait):
            return PerformResult.RETRY
        self._timers.set(("team", "metsa_def_shred"), self.SHRED_DURATION)
        return PerformResult.COMPLETE

    def setup_steps(self) -> tuple[ActionStep, ...]:
        return (
            act_char(
                "metsa_r",
                uninterruptible=True,
                interrupt_block=InterruptKind.PREEMPT,
                condition=lambda c, b: b.skill_ready("r"),
                on_fail="skip",
                name="metsa_r",
            ),
            act_skill_once(
                "q",
                uninterruptible=True,
                interrupt_block=InterruptKind.PREEMPT,
                condition=lambda c, b: b.skill_ready("q"),
                on_fail="skip",
                name="metsa_q",
            ),
            act_char(
                "metsa_e",
                uninterruptible=True,
                interrupt_block=InterruptKind.PREEMPT,
                condition=lambda c, b: b.skill_ready("e"),
                on_fail="skip",
                name="metsa_e",
            ),
            act_char(
                "metsa_heavy",
                uninterruptible=True,
                interrupt_block=InterruptKind.PREEMPT,
                condition=lambda c, b: not b.has_shred_active(),
                on_fail="retry",
                name="metsa_heavy",
            ),
        )

    def _finish_metsa(self, combat=None, behavior=None) -> PerformResult:
        if self._can_continue():
            self._emit_done()
        return PerformResult.COMPLETE

    def plan_actions(self) -> Sequence[ActionStep]:
        return (
            *self.setup_steps(),
            self._endow_buff_step(("e", "q", "r")),
            act_custom(self._finish_metsa, on_fail="skip", name="finish_metsa"),
        )


class Metsa(BaseChar):
    behavior_cls = MetsaBehavior
    display_name = "米砂"
    HEAVY_DOWN_TIME = MetsaBehavior.HEAVY_DOWN_TIME
    HEAVY_SETTLE_TIME = MetsaBehavior.HEAVY_SETTLE
    BUFF_DURATION = MetsaBehavior.BUFF_DURATION
    PASSIVE_TIMER_KEY = ("team", "metsa_passive")
    PASSIVE_DURATION = 24.0
    BURST_TIMER_KEY = ("team", "metsa_burst")
    BURST_DURATION = 24.0
    DEF_SHRED_TIMER_KEY = ("team", "metsa_def_shred")
    DEF_SHRED_DURATION = MetsaBehavior.SHRED_DURATION

    def _can_continue(self) -> bool:
        return self.state.active and self.is_current_char and not self.combat.should_yield_perform(self)

    def _set_timer(self, key: tuple[str, str], duration: float) -> None:
        if self.state.policy.track_timers:
            self.state.timers.set(key, duration)

    def cast_burst(self) -> bool:
        """大招就绪时释放：全队回血、产 3 蓝球 + 3 绿球，并附加 24s 木/风属性增伤。"""
        if not self.skill_ready("r"):
            return True
        behavior = self.behavior
        with self.combat.uninterruptible(InterruptKind.SWITCH):
            result = behavior.execute_char_op("metsa_r", {})
        if result is PerformResult.RETRY or not getattr(behavior, "_last_r_casted", False):
            return False
        self._set_timer(self.BURST_TIMER_KEY, self.BURST_DURATION)
        if self._can_continue():
            self.combat.emit("metsa.burst_ready", source=self)
        return True

    def cast_gather_and_shred(
        self,
        *,
        duration: float | None = None,
        settle: float | None = None,
    ) -> bool:
        """长按重击：大范围聚怪、将场上蓝/绿球拉到身边吃满被动增伤，并直接挂上减防。"""
        with self.combat.uninterruptible(InterruptKind.SWITCH):
            if (
                self.behavior.execute_char_op("metsa_heavy", {"duration": duration, "settle": settle})
                is PerformResult.RETRY
            ):
                return False
        self._set_timer(self.PASSIVE_TIMER_KEY, self.PASSIVE_DURATION)
        return True
