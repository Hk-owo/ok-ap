"""Morwyn 的角色动作和连招。"""

from __future__ import annotations

from collections.abc import Sequence

from src.char.base_char import BaseChar
from src.char.roles import RoleAssault
from src.combat.combat_events import InterruptKind
from src.combat.default_scheduler.actions import (
    ActionStep,
    PerformResult,
    act_char,
    act_custom,
    act_normal,
    act_skill_once,
)

from .roles import RoleAssaultBehavior


class MorwynBehavior(RoleAssaultBehavior):
    E_CD: float = 15.0
    E_MAX_CHARGES: int = 2
    ENTRY_SKILL_CD: float = 24.0
    ENTRY_CHASE_WINDOW: float = 2.0
    POST_SKILL_DELAY: float = 0.35
    POST_BURST_DELAY: float = 0.45
    MAX_FIELD_DURATION: float = 15.0
    DONE_EVENT: str = "morwyn.rotation_ended"
    BUFF_DURATION: float = 10.0

    def __init__(self, char: BaseChar) -> None:
        super().__init__(char)
        self._saw_marks_this_turn: bool = False
        self._e_casted_for_followup: bool = False
        self._e_casted_this_turn: bool = False
        self._r_casted: bool = False
        self._e_recharges: list[float] = []
        self._last_entry_switch_time: float = -1.0
        self._entry_chase_available: bool = False

    def _prune_e_recharges(self) -> None:
        now = self.clock.now
        while self._e_recharges and self._e_recharges[0] <= now + 1e-9:
            self._e_recharges.pop(0)

    def estimated_e_charges(self) -> int:
        self._prune_e_recharges()
        charges = max(0, self.E_MAX_CHARGES - len(self._e_recharges))
        if self.is_current_char:
            ready = self.skill_ready("e")
            if ready and charges == 0:
                if self._e_recharges:
                    self._e_recharges.pop(0)
                charges = max(1, self.E_MAX_CHARGES - len(self._e_recharges))
            elif not ready:
                charges = 0
        return charges

    def _record_e_spent(self) -> None:
        self._prune_e_recharges()
        now = self.clock.now
        base = self._e_recharges[-1] if self._e_recharges else now
        if len(self._e_recharges) < self.E_MAX_CHARGES:
            self._e_recharges.append(base + self.E_CD)

    def _record_r_e_refresh(self) -> None:
        self._prune_e_recharges()
        if self._e_recharges:
            self._e_recharges.pop(0)
            if self._e_recharges:
                self._e_recharges[0] = self.clock.now + self.E_CD

    def _sync_entry_chase(self) -> None:
        switch_in = self.last_switch_in_time
        if switch_in >= 0 and switch_in != self._last_entry_switch_time:
            self._last_entry_switch_time = switch_in
            self._entry_chase_available = self.entry_triggered_this_turn()

    def has_entry_chase(self) -> bool:
        self._sync_entry_chase()
        return self._entry_chase_available and self.turn_elapsed() <= self.ENTRY_CHASE_WINDOW

    def _has_usable_marks(self, *, default_when_untracked: bool = False) -> bool:
        if not self.state.policy.collect_element_marks:
            return default_when_untracked
        marks = self.state.element_marks
        if marks.get("lightning", 0) > 0 or marks.get("wind", 0) > 0:
            self._saw_marks_this_turn = True
            return True
        if self._saw_marks_this_turn:
            return False
        return default_when_untracked

    def op_morwyn_entry_chase(self, *, count: int = 3) -> PerformResult:
        """入场追击获得「璀璨」，并衔接普攻第四、第五段。"""
        self._sync_entry_chase()
        if not self.has_entry_chase():
            return PerformResult.COMPLETE
        self._entry_chase_available = False
        return PerformResult.COMPLETE if self.normal_attack(count) else PerformResult.RETRY

    def op_morwyn_e_cast(self, *, require_marks: bool = False) -> PerformResult:
        """施放 E 并记录充能状态，供后续普攻连段微动作步衔接。"""
        self._sync_entry_chase()
        self._e_casted_for_followup = False
        if require_marks and not self._has_usable_marks(default_when_untracked=False):
            return PerformResult.COMPLETE
        self.char.check_combat()
        if not self.cast_skill_once("e", settle=self.POST_SKILL_DELAY).sent:
            return PerformResult.COMPLETE if self._can_continue() else PerformResult.RETRY
        self._entry_chase_available = False
        self._record_e_spent()
        self._e_casted_for_followup = True
        self._e_casted_this_turn = True
        return PerformResult.COMPLETE

    def _should_cast_dynamic_r(self) -> bool:
        """在 E -> 3A -> Q 后动态重读 R 就绪、E 充能、印记与破防状态决定是否开 R。"""
        if not self.skill_ready("r"):
            return False
        if self.state.boss.broken:
            return True
        if not self.state.policy.collect_element_marks:
            return True
        marks = self.state.element_marks
        has_marks = int(marks.get("lightning", 0)) > 0 or int(marks.get("wind", 0)) > 0
        # 已有可用雷/风印记或 E 已耗尽（R 立即刷新 1 层 E）时开 R；不空等 R。
        return has_marks or self.estimated_e_charges() == 0

    def op_morwyn_r_cast(self) -> PerformResult:
        """施放 R 并在确认发出后刷新一层 E 充能与后摇等待。"""
        self._sync_entry_chase()
        self._r_casted = False
        if not self.skill_ready("r"):
            return PerformResult.COMPLETE
        if not self.cast_skill("r"):
            return PerformResult.COMPLETE if self._can_continue() else PerformResult.RETRY
        self._r_casted = True
        self._entry_chase_available = False
        self._record_r_e_refresh()
        if self.POST_BURST_DELAY > 0 and not self.char.wait_action(self.POST_BURST_DELAY):
            return PerformResult.RETRY
        return PerformResult.COMPLETE

    @classmethod
    def e_followup_steps(
        cls,
        name_prefix: str,
        *,
        count: int = 3,
        require_marks: bool = False,
        condition=None,
        on_fail: str = "retry",
    ) -> tuple[ActionStep, ...]:
        def _cond(combat, behavior) -> bool:
            return condition is None or bool(condition(combat, behavior))

        def _reset_e_followup(_combat, behavior) -> PerformResult:
            behavior._e_casted_for_followup = False
            return PerformResult.COMPLETE

        normal_steps = tuple(
            act_normal(
                1,
                uninterruptible=True,
                interrupt_block=InterruptKind.PREEMPT,
                condition=lambda c, b: b._e_casted_for_followup,
                on_fail=on_fail,
                name=f"{name_prefix}_a{idx}",
            )
            for idx in range(1, count + 1)
        )
        return (
            act_custom(_reset_e_followup, on_fail="skip", name=f"{name_prefix}_reset"),
            act_char(
                "morwyn_e_cast",
                require_marks=require_marks,
                uninterruptible=True,
                interrupt_block=InterruptKind.PREEMPT,
                condition=_cond,
                on_fail=on_fail,
                name=f"{name_prefix}_e",
            ),
            *normal_steps,
        )

    def _emit_morwyn_done(self, combat=None, behavior=None) -> PerformResult:
        if self._can_continue():
            self.emit("morwyn.rotation_ended", _ttl=self.BUFF_DURATION)
            self.emit("role.dps_done", _ttl=self.BUFF_DURATION)
        return PerformResult.COMPLETE

    def plan_actions(self) -> Sequence[ActionStep]:
        self._saw_marks_this_turn = self._has_usable_marks(default_when_untracked=False)
        self._e_casted_for_followup = False
        self._e_casted_this_turn = False
        if self.skill_ready("r"):
            return (
                act_skill_once(
                    "q",
                    uninterruptible=True,
                    interrupt_block=InterruptKind.PREEMPT,
                    condition=lambda c, b: b.skill_ready("q"),
                    on_fail="skip",
                    name="morwyn_q_burst",
                ),
                act_normal(3, name="morwyn_burst_entry"),
                *self.e_followup_steps(
                    "morwyn_burst_e1",
                    count=3,
                    condition=lambda c, b: b.skill_ready("e"),
                    on_fail="retry",
                ),
                act_char(
                    "morwyn_r_cast",
                    uninterruptible=True,
                    interrupt_block=InterruptKind.PREEMPT,
                    on_fail="skip",
                    name="morwyn_burst_r",
                ),
                *self.e_followup_steps(
                    "morwyn_burst_e2",
                    count=3,
                    condition=lambda c, b: b.skill_ready("e"),
                    on_fail="retry",
                ),
                *self.e_followup_steps(
                    "morwyn_burst_e3",
                    count=3,
                    require_marks=True,
                    condition=lambda c, b: b.skill_ready("e") and b._has_usable_marks(default_when_untracked=False),
                    on_fail="skip",
                ),
                act_custom(self._emit_morwyn_done, on_fail="skip", name="emit_morwyn_done"),
            )
        return (
            act_skill_once(
                "q",
                uninterruptible=True,
                interrupt_block=InterruptKind.PREEMPT,
                condition=lambda c, b: b.skill_ready("q"),
                on_fail="skip",
                name="morwyn_q_sustain",
            ),
            act_normal(2, name="morwyn_sustain_entry"),
            *self.e_followup_steps(
                "morwyn_sustain_e1",
                count=2,
                condition=lambda c, b: b.skill_ready("e"),
                on_fail="skip",
            ),
            *self.e_followup_steps(
                "morwyn_sustain_e2",
                count=2,
                condition=lambda c, b: b.skill_ready("e"),
                on_fail="skip",
            ),
            act_normal(
                5,
                condition=lambda c, b: b._has_usable_marks(default_when_untracked=True),
                name="morwyn_sustain_5a",
            ),
            act_custom(self._emit_morwyn_done, on_fail="skip", name="emit_morwyn_done"),
        )


def quickswap_warmup_steps() -> tuple[ActionStep, ...]:
    return (
        act_char("morwyn_entry_chase", count=1, on_fail="skip", name="morwyn_qs_entry_chase"),
        *MorwynBehavior.e_followup_steps("morwyn_qs_warmup_e", count=3, on_fail="retry"),
    )


def quickswap_sustain_steps() -> tuple[ActionStep, ...]:
    """无 E、无 R 时的短续航与回能轴：优先利用入场追击接 4A/5A，再打一轮 5A 回能补雷印记。"""
    return (
        act_skill_once(
            "q",
            uninterruptible=True,
            interrupt_block=InterruptKind.PREEMPT,
            condition=lambda c, b: b.skill_ready("q"),
            on_fail="skip",
            name="morwyn_qs_sustain_q",
        ),
        act_char(
            "morwyn_entry_chase",
            count=3,
            condition=lambda c, b: b.has_entry_chase(),
            on_fail="skip",
            name="morwyn_qs_sustain_entry_3a",
        ),
        *MorwynBehavior.e_followup_steps(
            "morwyn_qs_sustain_e",
            count=3,
            condition=lambda c, b: b.skill_ready("e"),
            on_fail="skip",
        ),
        act_normal(
            5,
            condition=lambda c, b: not b._e_casted_for_followup,
            on_fail="skip",
            name="morwyn_qs_sustain_5a",
        ),
    )


def quickswap_burst_steps(
    *,
    burst_ready: bool | None = None,
    require_marks_for_tail: bool = False,
) -> tuple[ActionStep, ...]:
    """末音爆发/短轴步：先打 E1->3A->Q（若有 2 层 E 先耗 1 层避免 R 刷新浪费），再动态重读 R 状态。"""

    def _can_r(c, b: MorwynBehavior) -> bool:
        if burst_ready is False:
            return False
        return b._should_cast_dynamic_r()

    return (
        *MorwynBehavior.e_followup_steps(
            "morwyn_qs_burst_e1",
            count=3,
            condition=lambda c, b: b.skill_ready("e"),
            on_fail="retry",
        ),
        act_skill_once(
            "q",
            uninterruptible=True,
            interrupt_block=InterruptKind.PREEMPT,
            condition=lambda c, b: b.skill_ready("q"),
            on_fail="skip",
            name="morwyn_qs_burst_q",
        ),
        act_char(
            "morwyn_r_cast",
            uninterruptible=True,
            interrupt_block=InterruptKind.PREEMPT,
            condition=_can_r,
            on_fail="skip",
            name="morwyn_qs_burst_r",
        ),
        *MorwynBehavior.e_followup_steps(
            "morwyn_qs_burst_e2",
            count=3,
            condition=lambda c, b: b._r_casted and b.skill_ready("e"),
            on_fail="retry",
        ),
        *MorwynBehavior.e_followup_steps(
            "morwyn_qs_burst_e3",
            count=3,
            require_marks=require_marks_for_tail,
            condition=lambda c, b: b._r_casted and b.skill_ready("e"),
            on_fail="skip",
        ),
        *MorwynBehavior.e_followup_steps(
            "morwyn_qs_sustain_e2",
            count=3,
            condition=lambda c, b: not b._r_casted and b.skill_ready("e"),
            on_fail="retry",
        ),
        act_char(
            "morwyn_entry_chase",
            count=3,
            condition=lambda c, b: not b._r_casted and not b._e_casted_this_turn and b.has_entry_chase(),
            on_fail="skip",
            name="morwyn_qs_fallback_entry_3a",
        ),
        act_normal(
            5,
            condition=lambda c, b: not b._r_casted and not b._e_casted_this_turn,
            on_fail="skip",
            name="morwyn_qs_fallback_5a",
        ),
    )


class Morwyn(RoleAssault):
    behavior_cls = MorwynBehavior
    display_name = "末音"
    defer_opening = True
