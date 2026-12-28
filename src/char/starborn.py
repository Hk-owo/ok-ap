"""星临者专属行为：追踪 E 冷却、辉映与离场星辉之环 24s 增益，避免无收益空切。"""

from __future__ import annotations

from src.char.base_char import BaseChar
from src.combat.default_scheduler.actions import PerformResult

from .roles import RoleAmplifyBehavior


class StarbornBehavior(RoleAmplifyBehavior):
    E_CD: float = 24.0
    BUFF_DURATION: float = 10.0
    E_BUFF_DURATION: float = 24.0
    OUTRO_BUFF_DURATION: float = 24.0
    R_RECHECK_INTERVAL: float = 24.0
    R_MISS_BACKOFF: float = 8.0

    def _e_cd_key(self) -> tuple[str, int, str]:
        return ("char", self.index, "starborn_e_cd")

    def _r_used_key(self) -> tuple[str, int, str]:
        return ("char", self.index, "starborn_r_used")

    def _outro_key(self) -> tuple[str, str]:
        return ("team", "starborn_outro")

    def is_e_on_cd(self) -> bool:
        if self.is_current_char:
            return not self.skill_ready("e")
        return self._timers.active(self._e_cd_key())

    def has_outro_active(self) -> bool:
        return self._timers.active(self._outro_key())

    def has_useful_turn(self) -> bool:
        return (
            not self.is_e_on_cd()
            or self.combat.slot_state(self.char).burst_ready
            or not self._timers.active(self._r_used_key())
            or not self.has_outro_active()
        )

    def mark_outro_buff(self) -> None:
        self._timers.set(self._outro_key(), self.OUTRO_BUFF_DURATION)

    def op_starborn_e(self) -> PerformResult:
        if not self.skill_ready("e"):
            return PerformResult.COMPLETE
        if self.cast_skill_once("e").sent:
            self._timers.set(self._e_cd_key(), self.E_CD)
        return PerformResult.COMPLETE if self._can_continue() else PerformResult.RETRY

    def op_starborn_r(self) -> PerformResult:
        if not self.skill_ready("r"):
            if not self._timers.active(self._r_used_key()):
                self._timers.set(self._r_used_key(), self.R_MISS_BACKOFF)
            return PerformResult.COMPLETE
        if self.cast_skill_once("r").sent:
            self._timers.set(self._r_used_key(), self.R_RECHECK_INTERVAL)
        return PerformResult.COMPLETE if self._can_continue() else PerformResult.RETRY

    def op_starborn_mark_outro(self) -> PerformResult:
        if not self._timers.active(self._r_used_key()) and not self.skill_ready("r"):
            self._timers.set(self._r_used_key(), self.R_MISS_BACKOFF)
        self.mark_outro_buff()
        return PerformResult.COMPLETE


__all__ = ["StarbornBehavior"]


class Starborn(BaseChar):
    behavior_cls = StarbornBehavior
    display_name = "星临者"
