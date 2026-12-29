"""枫糖专属行为：追踪喵喵连击、E 冷却与 24s 全队增幅，保留合法二段 E 并跳过冷却期无效尝试。"""

from __future__ import annotations

from collections.abc import Sequence

from src.char.base_char import BaseChar, SkillCastResult, SwitchPriority
from src.combat.combat_events import InterruptKind
from src.combat.default_scheduler.actions import ActionStep, PerformResult, act_char, act_custom, act_skill_once

from .roles import RoleAmplifyBehavior


class MapleBehavior(RoleAmplifyBehavior):
    HEAVY_DOWN_TIME: float = 0.65
    HEAVY_SETTLE: float = 0.2
    FIRST_E_SETTLE: float = 0.35
    E_CD: float = 24.0
    CAT_DURATION: float = 10.0
    E2_WINDOW_DURATION: float = 10.0
    TEAM_BUFF_DURATION: float = 24.0
    BUFF_DURATION: float = 10.0
    R_MISS_BACKOFF: float = 8.0

    def is_e_on_cd(self) -> bool:
        if self.is_current_char:
            return not self.skill_ready("e")
        return self._timers.active(("char", self.index, "maple_e_cd"))

    def has_cat(self) -> bool:
        return self._timers.active(("char", self.index, "maple_cat"))

    def has_e2_window(self) -> bool:
        return self._timers.active(("char", self.index, "maple_e2"))

    def has_team_buff_active(self) -> bool:
        return self._timers.active(("team", "maple_buff"))

    def has_useful_turn(self) -> bool:
        return (
            not self.is_e_on_cd()
            or self.has_e2_window()
            or self.combat.slot_state(self.char).burst_ready
            or not self._timers.active(("char", self.index, "maple_r_used"))
            or not self.has_team_buff_active()
        )

    def op_maple_r(self) -> PerformResult:
        if not self.skill_ready("r"):
            if not self._timers.active(("char", self.index, "maple_r_used")):
                self._timers.set(("char", self.index, "maple_r_used"), self.R_MISS_BACKOFF)
            return PerformResult.COMPLETE
        if self.cast_skill("r"):
            self._timers.set(("char", self.index, "maple_cat"), self.CAT_DURATION)
            self._timers.set(("char", self.index, "maple_r_used"), self.TEAM_BUFF_DURATION)
            self._timers.set(("team", "maple_buff"), self.TEAM_BUFF_DURATION)
        return PerformResult.COMPLETE if self._can_continue() else PerformResult.RETRY

    def op_maple_heavy(self) -> PerformResult:
        if not self.hold_attack(self.HEAVY_DOWN_TIME, settle=self.HEAVY_SETTLE):
            return PerformResult.RETRY
        self._timers.set(("char", self.index, "maple_cat"), self.CAT_DURATION)
        return PerformResult.COMPLETE

    def op_maple_e1(self) -> PerformResult:
        if not self.skill_ready("e"):
            return PerformResult.COMPLETE
        had_cat = self.has_cat()
        if self.cast_skill_once("e", settle=self.FIRST_E_SETTLE) is SkillCastResult.CONFIRMED:
            self._timers.set(("char", self.index, "maple_e_cd"), self.E_CD)
            self._timers.set(("team", "maple_buff"), self.TEAM_BUFF_DURATION)
            if had_cat:
                self._timers.set(("char", self.index, "maple_e2"), self.E2_WINDOW_DURATION)
        return PerformResult.COMPLETE if self._can_continue() else PerformResult.RETRY

    def op_maple_e2(self) -> PerformResult:
        if not self.has_e2_window() or not self.skill_ready("e"):
            return PerformResult.COMPLETE
        if self.cast_skill("e"):
            self._timers.cancel(("char", self.index, "maple_e2"))
            self._timers.set(("team", "maple_buff"), self.TEAM_BUFF_DURATION)
        return PerformResult.COMPLETE if self._can_continue() else PerformResult.RETRY

    def setup_steps(self) -> tuple[ActionStep, ...]:
        """R 或重击获取喵喵连击后释放合法二段 E；E 不可用时跳过无效重击与 E 尝试。"""
        return (
            act_char(
                "maple_r",
                uninterruptible=True,
                interrupt_block=InterruptKind.PREEMPT,
                on_fail="skip",
                name="maple_r",
            ),
            act_char(
                "maple_heavy",
                uninterruptible=True,
                interrupt_block=InterruptKind.PREEMPT,
                condition=lambda c, b: not b.has_cat() and b.skill_ready("e"),
                on_fail="skip",
                name="maple_heavy",
            ),
            act_skill_once(
                "q",
                uninterruptible=True,
                interrupt_block=InterruptKind.PREEMPT,
                condition=lambda c, b: b.skill_ready("q"),
                on_fail="skip",
                name="maple_q",
            ),
            act_char(
                "maple_e1",
                uninterruptible=True,
                interrupt_block=InterruptKind.PREEMPT,
                condition=lambda c, b: b.skill_ready("e") and not b.has_e2_window(),
                on_fail="skip",
                name="maple_e1",
            ),
            act_char(
                "maple_e2",
                uninterruptible=True,
                interrupt_block=InterruptKind.PREEMPT,
                condition=lambda c, b: b.has_e2_window() and b.skill_ready("e"),
                on_fail="skip",
                name="maple_e2",
            ),
        )

    def _finish_rotation(self, combat=None, behavior=None) -> PerformResult:
        if not self._can_continue():
            return PerformResult.COMPLETE
        self._emit_done()
        self.emit("maple.rotation_done", _ttl=self.BUFF_DURATION)
        return PerformResult.COMPLETE

    def plan_actions(self) -> Sequence[ActionStep]:
        return (
            *self.setup_steps(),
            self._amplify_buff_step(("e", "q", "r")),
            act_custom(self._finish_rotation, on_fail="skip", name="finish_maple_rotation"),
        )


class Maple(BaseChar):
    behavior_cls = MapleBehavior
    display_name = "枫糖"

    def get_switch_priority(self, current_char: BaseChar | None = None) -> int:
        if self.state.timers.is_active(("char", self.index, "maple_e2")):
            return SwitchPriority.NORMAL
        return super().get_switch_priority(current_char)
