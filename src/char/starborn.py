"""星临者专属行为：追踪 E 冷却、辉映与离场星辉之环 24s 增益，避免无收益空切。"""

from __future__ import annotations

from collections.abc import Sequence

from src.char.base_char import BaseChar, SkillCastResult
from src.combat.combat_events import InterruptKind
from src.combat.default_scheduler.actions import (
    ActionStep,
    PerformResult,
    act_char,
    act_custom,
    act_hold,
    act_normal,
    act_skill,
)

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

    def op_starborn_e(self, *, quick_swap: bool = False) -> PerformResult:
        ready = self.read_skill_state("e")
        if ready is not True:
            if ready is False and not self._timers.active(self._e_cd_key()):
                self._timers.set(self._e_cd_key(), self.R_MISS_BACKOFF)
            return PerformResult.COMPLETE
        result = self._cast_single_charge("e") if quick_swap else self.cast_skill_once("e")
        if result is SkillCastResult.CONFIRMED:
            self._timers.set(self._e_cd_key(), self.E_CD)
        if not result.sent:
            return PerformResult.RETRY
        return PerformResult.COMPLETE if self._can_continue() else PerformResult.RETRY

    def op_starborn_r(self, *, quick_swap: bool = False) -> PerformResult:
        ready = self.read_skill_state("r")
        if ready is not True:
            if ready is False and not self._timers.active(self._r_used_key()):
                self._timers.set(self._r_used_key(), self.R_MISS_BACKOFF)
            return PerformResult.COMPLETE
        result = self._cast_single_charge("r") if quick_swap else self.cast_skill_once("r")
        if result is SkillCastResult.CONFIRMED:
            self._timers.set(self._r_used_key(), self.R_RECHECK_INTERVAL)
        elif result is SkillCastResult.SENT:
            self._timers.set(self._r_used_key(), self.R_MISS_BACKOFF)
        if not result.sent:
            return PerformResult.RETRY
        return PerformResult.COMPLETE if self._can_continue() else PerformResult.RETRY

    def op_starborn_mark_outro(self) -> PerformResult:
        if not self._timers.active(self._e_cd_key()) and self.read_skill_state("e") is False:
            self._timers.set(self._e_cd_key(), self.R_MISS_BACKOFF)
        if not self._timers.active(self._r_used_key()) and self.read_skill_state("r") is False:
            self._timers.set(self._r_used_key(), self.R_MISS_BACKOFF)
        self.mark_outro_buff()
        return PerformResult.COMPLETE

    def plan_actions(self, *, quick_swap: bool = False) -> Sequence[ActionStep]:
        # 辉映可由 E 直接提供，短轴优先把增益交给主输出。
        combo = (
            ()
            if quick_swap
            else (
                act_normal(4),
                # 解包 19900110：可取消点 55f(0.92s)，0.80 + 0.18 = 0.98s 保留适度余量。
                act_hold(0.80, settle=0.18, interrupt_block=InterruptKind.ALL),
            )
        )
        return (
            act_char(
                "starborn_e",
                quick_swap=quick_swap,
                interrupt_block=InterruptKind.PREEMPT | InterruptKind.FRAME_ACTION,
                condition=lambda c, b: b.skill_ready("e"),
                on_fail="skip",
                name="starborn_e",
            ),
            act_skill(
                "q",
                interrupt_block=InterruptKind.ALL,
                condition=lambda c, b: b.skill_ready("q"),
                on_fail="skip",
                name="starborn_q",
            ),
            *combo,
            act_char(
                "starborn_r",
                quick_swap=quick_swap,
                interrupt_block=InterruptKind.ALL,
                on_fail="skip",
                name="starborn_r",
            ),
            self._amplify_buff_step(("e", "q", "r")),
            act_char("starborn_mark_outro", on_fail="skip", name="starborn_outro"),
            act_custom(self._emit_done, on_fail="skip", name="emit_amplify_ready"),
        )


__all__ = ["StarbornBehavior"]


class Starborn(BaseChar):
    behavior_cls = StarbornBehavior
    display_name = "星临者"
    ATTACK_STEP_INTERVALS = (0.46, 0.66, 0.78, 0.51, 0.41)
