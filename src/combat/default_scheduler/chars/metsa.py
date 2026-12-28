"""米砂专属行为：追踪荆棘 24s 减防、风木增伤与 E 冷却，减防有效时跳过重复铺场。"""

from __future__ import annotations

from collections.abc import Sequence

from src.combat.combat_events import InterruptKind

from ..actions import ActionStep, PerformResult, act_char, act_custom, act_skill_once
from .roles import RoleEndow


class MetsaBehavior(RoleEndow):
    HEAVY_DOWN_TIME: float = 0.65
    HEAVY_SETTLE: float = 0.35
    E_CD: float = 24.0
    SHRED_DURATION: float = 24.0
    WIND_BUFF_DURATION: float = 24.0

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
        if not self.skill_ready("r"):
            return PerformResult.COMPLETE
        if self.cast_skill("r"):
            self._timers.set(("team", "metsa_wind_buff"), self.WIND_BUFF_DURATION)
        return PerformResult.COMPLETE if self._can_continue() else PerformResult.RETRY

    def op_metsa_e(self) -> PerformResult:
        if not self.skill_ready("e"):
            return PerformResult.COMPLETE
        if self.cast_skill("e"):
            self._timers.set(("char", self.index, "metsa_e_cd"), self.E_CD)
        return PerformResult.COMPLETE if self._can_continue() else PerformResult.RETRY

    def op_metsa_heavy(self) -> PerformResult:
        if not self.hold_attack(self.HEAVY_DOWN_TIME, settle=self.HEAVY_SETTLE):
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
            self._mark_buff()
            self._emit_done()
        return PerformResult.COMPLETE

    def plan_actions(self) -> Sequence[ActionStep]:
        return (
            *self.setup_steps(),
            act_custom(self._finish_metsa, on_fail="skip", name="finish_metsa"),
        )
