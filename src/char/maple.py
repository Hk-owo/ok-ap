from __future__ import annotations

from src.char.base_char import BaseChar, SkillCastResult, SwitchPriority
from src.combat.combat_events import InterruptKind


class Maple(BaseChar):
    """枫糖默认调度器专属逻辑：通过 R 或重击获得喵喵连击，解锁二段 E 并跳过无效冷却回合。"""

    display_name = "枫糖"

    HEAVY_DOWN_TIME = 0.65
    HEAVY_SETTLE = 0.2
    FIRST_E_SETTLE = 0.35
    CAT_DURATION = 10.0
    E2_WINDOW_DURATION = 10.0

    def _cat_timer_key(self) -> tuple[str, int, str]:
        return ("char", self.index, "maple_cat")

    def _e2_timer_key(self) -> tuple[str, int, str]:
        return ("char", self.index, "maple_e2")

    def _has_cat(self) -> bool:
        return self.state.policy.track_timers and self.state.timers.is_active(self._cat_timer_key())

    def _has_e2_window(self) -> bool:
        return self.state.policy.track_timers and self.state.timers.is_active(self._e2_timer_key())

    def _mark_timer(self, key: tuple[str, int, str], duration: float) -> None:
        if self.state.policy.track_timers:
            self.state.timers.set(key, duration)

    def _can_continue(self) -> bool:
        return self.state.active and self.is_current_char and not self.combat.should_yield_perform(self)

    def get_switch_priority(self, current_char: BaseChar | None = None) -> int:
        if self._has_e2_window():
            return SwitchPriority.NORMAL
        return super().get_switch_priority(current_char=current_char)

    def do_perform(self) -> None:
        if self.skill_ready("r"):
            with self.combat.uninterruptible(InterruptKind.PREEMPT):
                if self.cast_skill("r"):
                    self._mark_timer(self._cat_timer_key(), self.CAT_DURATION)
        if not self._can_continue():
            return

        if not self._has_cat() and self.skill_ready("e"):
            with self.combat.uninterruptible(InterruptKind.PREEMPT):
                if not self.hold_attack(self.HEAVY_DOWN_TIME, settle=self.HEAVY_SETTLE):
                    return
            self._mark_timer(self._cat_timer_key(), self.CAT_DURATION)
        if not self._can_continue():
            return

        if self.skill_ready("q"):
            with self.combat.uninterruptible(InterruptKind.PREEMPT):
                self.cast_skill_once("q")
        if not self._can_continue():
            return

        if self.skill_ready("e") and not self._has_e2_window():
            had_cat = self._has_cat()
            with self.combat.uninterruptible(InterruptKind.PREEMPT):
                if self.cast_skill_once("e", settle=self.FIRST_E_SETTLE) is SkillCastResult.CONFIRMED and had_cat:
                    self._mark_timer(self._e2_timer_key(), self.E2_WINDOW_DURATION)
        if not self._can_continue():
            return

        if self._has_e2_window() and self.skill_ready("e"):
            with self.combat.uninterruptible(InterruptKind.PREEMPT):
                if self.cast_skill_once("e") is SkillCastResult.CONFIRMED and self.state.policy.track_timers:
                    self.state.timers.cancel(self._e2_timer_key())
