"""Shared turn selection and follow-up steps for mark-dependent breakers."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, TypedDict, cast

from src.char.base_char import SwitchPriority
from src.combat.combat_events import InterruptKind
from src.combat.default_scheduler.actions import ActionStep, PerformResult, act_char, act_normal, act_sleep
from src.combat.default_scheduler.rules import AxisRule
from src.combat.default_scheduler.tags import TAG_ACTION_PARRY_COUNTER

from .roles import RoleAmplifyBehavior, RoleBreakBehavior, RoleDPSBehavior, RoleEndowBehavior

if TYPE_CHECKING:
    from src.char.base_char import BaseChar
    from src.combat.combat import Combat
    from src.combat.combat_events import CombatEvent
    from src.combat.default_scheduler.scheduler import DefaultScheduler


class _HeavyParams(TypedDict, total=False):
    heavy_kind: int


class MarkedBreakBehavior(RoleBreakBehavior):
    MAX_FIELD_DURATION = 10.0
    MARK_ELEMENTS: tuple[str, ...]
    MARKS_WITHOUT_TRACKING: int
    ROTATION_DONE_EVENT: str

    def _consume_recent_parry_event(self) -> CombatEvent | None:
        event = self.state.events.take_latest("combat.flash_yellow", self.index)
        return event if event is not None and 0 <= self._now() - event.timestamp <= 1.5 else None

    def rotation_parry_steps(self) -> tuple[ActionStep, ...]:
        event = self._consume_recent_parry_event()
        if event is None or not self._can_follow_parry(self.combat, event):
            return ()
        if self._rotation and self._rotation[0].has_tag(TAG_ACTION_PARRY_COUNTER):
            return ()
        return self._parry_steps()

    def _parry_steps(self) -> tuple[ActionStep, ...]:
        for rule in self.get_axis_rules():
            if rule.event == "combat.flash_yellow" and not rule.switch:
                return rule.steps
        return ()

    def rotation_steps(self):
        if self._consume_recent_parry_event() and (steps := self._parry_steps()):
            return steps
        return super().rotation_steps()

    def _usable_marks(self) -> int:
        if not self.state.policy.collect_element_marks:
            return self.MARKS_WITHOUT_TRACKING
        return sum(int(self.state.element_marks.get(element, 0)) for element in self.MARK_ELEMENTS)

    def _finish_rotation(self, combat=None, behavior=None) -> PerformResult:
        if self._can_continue():
            self._emit_done()
            self.emit(self.ROTATION_DONE_EVENT, _ttl=self.BUFF_DURATION)
        return PerformResult.COMPLETE

    def should_defer_skill_turn(self) -> bool:
        if self._usable_marks() > 0 or self.last_perform_end < 0 or not super().should_defer_skill_turn():
            return False
        # Keep acting when no support can take over, even if skills are on cooldown.
        return self._has_ally(
            lambda ally: isinstance(ally, (RoleEndowBehavior, RoleAmplifyBehavior)) and ally.can_execute_role_turn()
        )

    def get_switch_priority(self, current_char: BaseChar | None = None) -> int:
        if (
            self.state.boss.broken
            and not self._has_ally(lambda ally: isinstance(ally, RoleDPSBehavior))
            and self._allies_acted_since(self.last_perform_end, predicate=lambda ally: not ally.defer_opening)
        ):
            return SwitchPriority.HIGH + 15
        return super().get_switch_priority(current_char=current_char)

    def _can_follow_parry(self, combat: Combat, event: CombatEvent) -> bool:
        if (
            (event.source_index is not None and event.source_index != self.index)
            or not self.state.active
            or combat.get_current_char() is not self.char
            or self.turn_timed_out()
        ):
            return False
        # Boss 已破防且队内有输出位时，不再追加破盾位弹反重击抢占爆发窗口。
        return not (combat.state.boss.broken and self._has_ally(lambda ally: isinstance(ally, RoleDPSBehavior)))


class HeavyBreakBehavior(MarkedBreakBehavior):
    PARRY_PREFIX: str
    PARRY_SETTLE_TIME: float
    PARRY_HEAVY_OP: str
    PARRY_HEAVY_PARAMS: ClassVar[_HeavyParams] = {}

    def op_cast_e_for_heavy(self) -> PerformResult:
        """Record whether E was sent so the queued heavy attack can follow."""
        self._e_casted_for_heavy = False
        if not self.skill_ready("e"):
            return PerformResult.COMPLETE
        if not self.cast_skill("e"):
            return PerformResult.COMPLETE if self._can_continue() else PerformResult.RETRY
        self._e_casted_for_heavy = True
        return PerformResult.COMPLETE

    def _should_parry_heavy3(self, combat: Combat, event: CombatEvent) -> bool:
        if not self._can_follow_parry(combat, event):
            return False
        return not cast("DefaultScheduler", combat.scheduler).next_action_has_tag(TAG_ACTION_PARRY_COUNTER)

    def get_axis_rules(self) -> tuple[AxisRule, ...]:
        return (
            AxisRule(
                name=f"{self.PARRY_PREFIX}.parry_heavy3",
                event="combat.flash_yellow",
                switch=False,
                condition=self._should_parry_heavy3,
                steps=(
                    act_sleep(
                        self.PARRY_SETTLE_TIME,
                        condition=lambda c, b: b.PARRY_SETTLE_TIME > 0,
                        name=f"{self.PARRY_PREFIX}_parry_settle",
                        tags=(TAG_ACTION_PARRY_COUNTER,),
                    ),
                    act_char(
                        self.PARRY_HEAVY_OP,
                        interrupt_block=InterruptKind.PREEMPT | InterruptKind.FRAME_ACTION,
                        on_fail="skip",
                        name=f"{self.PARRY_PREFIX}_parry_heavy3",
                        tags=(TAG_ACTION_PARRY_COUNTER,),
                        **self.PARRY_HEAVY_PARAMS,
                    ),
                ),
                step_mode="prepend",
                priority=35,
            ),
        )

    def _normal_combo_steps(self, name_prefix: str, hits: int, condition) -> tuple[ActionStep, ...]:
        return tuple(
            act_normal(
                1,
                interval=self.char.attack_interval_for(idx - 1),
                condition=condition,
                name=f"{name_prefix}_a{idx}",
            )
            for idx in range(1, hits + 1)
        )
