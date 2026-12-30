"""米蒂专属行为：追踪「蓄电」与「追猎」层数，按蓄电状态协调 R 与三段满蓄重击顺序。"""

from __future__ import annotations

from collections.abc import Sequence

from src.char.base_char import BaseChar, SkillCastResult, SwitchPriority
from src.combat.combat_events import InterruptKind
from src.combat.default_scheduler.actions import ActionStep, PerformResult, act_char, act_custom, act_skill_once

from .roles import RoleAmplifyBehavior


class MittyBehavior(RoleAmplifyBehavior):
    E_CD: float = 24.0
    CHARGED_DURATION: float = 24.0
    HUNT_DURATION: float = 24.0
    HUNT_MAX_STACKS: int = 3
    R_BUFF_DURATION: float = 24.0
    Q_RECHECK_CD: float = 8.0
    BUFF_DURATION: float = 10.0

    def __init__(self, char: BaseChar) -> None:
        super().__init__(char)
        self._hunt_stacks: int = 0

    def _e_cd_key(self) -> tuple[str, int, str]:
        return ("char", self.index, "mitty_e_cd")

    def _charged_key(self) -> tuple[str, int, str]:
        return ("char", self.index, "mitty_charged")

    def _hunt_key(self) -> tuple[str, str]:
        return ("team", "mitty_hunt")

    def _r_buff_key(self) -> tuple[str, str]:
        return ("team", "mitty_r_buff")

    def has_charged(self) -> bool:
        return self._timers.active(self._charged_key())

    def has_full_hunt(self) -> bool:
        if not self._timers.active(self._hunt_key()):
            self._hunt_stacks = 0
            return False
        return self._hunt_stacks >= self.HUNT_MAX_STACKS

    def is_e_on_cd(self) -> bool:
        if self.is_current_char:
            return not self.skill_ready("e")
        return self._timers.active(self._e_cd_key())

    def has_r_buff_active(self) -> bool:
        return self._timers.active(self._r_buff_key())

    def has_useful_turn(self) -> bool:
        return (
            not self.is_e_on_cd()
            or self.combat.slot_state(self.char).burst_ready
            or not self.has_r_buff_active()
            or not self.has_full_hunt()
            or (
                self.has_charged()
                and self.state.policy.collect_element_marks
                and self.state.element_marks.get("lightning", 0) < 2
            )
        )

    def needs_heavy(self) -> bool:
        if not self.has_full_hunt():
            return True
        return self.has_charged() and (
            not self.state.policy.collect_element_marks or self.state.element_marks.get("lightning", 0) < 3
        )

    def op_mitty_e(self) -> PerformResult:
        ready = self.read_skill_state("e")
        if ready is not True:
            if ready is False and not self._timers.active(self._e_cd_key()):
                self._timers.set(self._e_cd_key(), self.Q_RECHECK_CD)
            return PerformResult.COMPLETE
        result = self.cast_skill_once("e")
        if result is SkillCastResult.CONFIRMED:
            self._timers.set(self._e_cd_key(), self.E_CD)
            self._timers.set(self._charged_key(), self.CHARGED_DURATION)
        if not result.sent:
            return PerformResult.RETRY
        return PerformResult.COMPLETE if self._can_continue() else PerformResult.RETRY

    def op_mitty_r(self) -> PerformResult:
        ready = self.read_skill_state("r")
        if ready is not True:
            # 在场有效帧确认 R 尚未就绪时，设置短暂复检间隔，避免下一拍立刻重复空切复查。
            if ready is False and not self.has_r_buff_active():
                self._timers.set(self._r_buff_key(), self.Q_RECHECK_CD)
            return PerformResult.COMPLETE
        result = self.cast_skill_once("r")
        if result is SkillCastResult.CONFIRMED:
            self._timers.set(self._r_buff_key(), self.R_BUFF_DURATION)
            self._timers.set(self._charged_key(), self.CHARGED_DURATION)
        elif result is SkillCastResult.SENT and not self.has_r_buff_active():
            self._timers.set(self._r_buff_key(), self.Q_RECHECK_CD)
        if not result.sent:
            return PerformResult.RETRY
        return PerformResult.COMPLETE if self._can_continue() else PerformResult.RETRY

    def op_mitty_hold(self) -> PerformResult:
        had_charged = self.has_charged()
        if not self.hold_attack(Mitty.HOLD_ATTACK_TIME, settle=Mitty.HOLD_SETTLE_TIME):
            return PerformResult.RETRY
        if not self._timers.active(self._hunt_key()):
            self._hunt_stacks = 0
        gain = self.HUNT_MAX_STACKS if had_charged else 1
        self._hunt_stacks = min(self.HUNT_MAX_STACKS, self._hunt_stacks + gain)
        self._timers.set(self._hunt_key(), self.HUNT_DURATION)
        if had_charged:
            self._timers.cancel(self._charged_key())
        return PerformResult.COMPLETE

    def setup_steps(self, prefix: str, *, include_e: bool = True) -> tuple[ActionStep, ...]:
        """根据蓄电与追猎状态动态编排 E / Q / R / 满蓄重击顺序。"""
        steps: list[ActionStep] = []
        if include_e:
            steps.append(
                act_char(
                    "mitty_e",
                    interrupt_block=InterruptKind.PREEMPT | InterruptKind.FRAME_ACTION,
                    condition=lambda c, b: b.skill_ready("e"),
                    on_fail="skip",
                    name=f"{prefix}_e",
                )
            )
        steps.extend(
            (
                act_skill_once(
                    "q",
                    interrupt_block=InterruptKind.ALL,
                    condition=lambda c, b: b.skill_ready("q"),
                    on_fail="skip",
                    name=f"{prefix}_q",
                ),
                # 已有蓄电且 R 就绪时先重击消耗蓄电，避免 R 覆盖已有蓄电；随后 R 补充新蓄电。
                act_char(
                    "mitty_hold",
                    interrupt_block=InterruptKind.ALL,
                    condition=lambda c, b: b.has_charged() and b.needs_heavy(),
                    on_fail="skip",
                    name=f"{prefix}_pre_hold",
                ),
                act_char(
                    "mitty_r",
                    interrupt_block=InterruptKind.ALL,
                    condition=lambda c, b: b.skill_ready("r"),
                    on_fail="skip",
                    name=f"{prefix}_r",
                ),
                act_custom(
                    self._finish_mitty_r_check,
                    on_fail="skip",
                    name=f"{prefix}_r_backoff",
                ),
                # 若此前无蓄电而刚开出 R（获得蓄电），或追猎未叠满，再打满蓄重击。
                act_char(
                    "mitty_hold",
                    interrupt_block=InterruptKind.ALL,
                    condition=lambda c, b: b.needs_heavy(),
                    on_fail="skip",
                    name=f"{prefix}_post_hold",
                ),
            )
        )
        return tuple(steps)

    def _finish_mitty_r_check(self, combat=None, behavior=None) -> PerformResult:
        if not self._timers.active(self._e_cd_key()) and self.read_skill_state("e") is False:
            self._timers.set(self._e_cd_key(), self.Q_RECHECK_CD)
        if not self.has_r_buff_active() and self.read_skill_state("r") is False:
            self._timers.set(self._r_buff_key(), self.Q_RECHECK_CD)
        return PerformResult.COMPLETE

    def _finish_mitty(self, combat=None, behavior=None) -> PerformResult:
        if self._can_continue():
            self._finish_mitty_r_check()
            self._emit_done()
        return PerformResult.COMPLETE

    def plan_actions(self) -> Sequence[ActionStep]:
        return (
            *self.setup_steps("mitty", include_e=True),
            self._amplify_buff_step(("e", "q", "r")),
            act_custom(self._finish_mitty, on_fail="skip", name="finish_mitty"),
        )


class Mitty(BaseChar):
    behavior_cls = MittyBehavior
    display_name = "米蒂"
    ATTACK_STEP_INTERVALS = (0.78, 0.22, 0.78)
    HOLD_ATTACK_TIME = 1.6
    HOLD_SETTLE_TIME = 0.18

    def get_switch_priority(self, current_char: BaseChar | None = None) -> int:
        """让其他先手辅助（如米砂）先行动，米蒂再上场蓄力叠雷印记并把离场技留给主 C。"""
        ready = self.combat.allies_acted_since(
            self, self.last_perform_end, predicate=lambda ally: not ally.defer_opening
        )
        return SwitchPriority.NORMAL if ready else SwitchPriority.LOW
