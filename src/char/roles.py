"""角色行为适配层与职业基类。持有真实 BaseChar 对象，不替换 combat.chars。"""

from __future__ import annotations

from collections.abc import Sequence

from src.char.base_char import BaseChar, SwitchPriority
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

from .behavior import BaseBehavior


def _ready_skills(keys: str) -> tuple[ActionStep, ...]:
    """按顺序展开，执行到每一步时才检查对应技能。"""
    return tuple(
        act_skill(
            key, interrupt_block=InterruptKind.ALL, condition=lambda c, b, k=key: b.skill_ready(k), on_fail="skip"
        )
        for key in keys
    )


class RoleEndowBehavior(BaseBehavior):
    """赋予职业行为基类。"""

    role_order = 10
    defer_opening = False
    BUFF_NAME = "endow_buff"
    BUFF_DURATION = 12.0
    DONE_EVENT = "role.endow_ready"
    MAX_FIELD_DURATION = 6.0

    def should_defer_skill_turn(self) -> bool:
        return self.combat.skill_cooldown_blocks_turn(self.char)

    def get_switch_priority(self, current_char: BaseChar | None = None) -> int:
        if self.state.boss.broken:
            return SwitchPriority.LOW
        if (
            self.last_perform_end < 0
            or self._allies_acted_since(self.last_perform_end)
            or (self.state.policy.track_timers and not self.timers.is_active(("team", "endow_buff")))
        ):
            return SwitchPriority.HIGH + 30
        return SwitchPriority.LOW

    def _endow_buff_step(self, keys: tuple[str, ...]) -> ActionStep:
        previous = self._confirmed_skills.copy()

        def mark(_combat, _behavior) -> PerformResult:
            confirmed = tuple(k for k in keys if self._confirmed_skills.get(k) != previous.get(k))
            return self._mark_buff(duration=self.confirmed_remaining(confirmed, self.BUFF_DURATION))

        return act_custom(mark, on_fail="skip", name="mark_endow_buff")

    def _endow_heavy_step(self) -> ActionStep:
        return act_hold(0.6, settle=0.25, interrupt_block=InterruptKind.ALL)

    def plan_actions(self) -> Sequence[ActionStep] | None:
        return (
            *_ready_skills("req"),
            self._endow_buff_step(("r", "e", "q")),
            act_normal(4),
            self._endow_heavy_step(),
            act_custom(self._emit_done, on_fail="skip", name="emit_endow_ready"),
        )


class RoleAmplifyBehavior(BaseBehavior):
    """增幅职业行为基类。"""

    role_order = 20
    defer_opening = False
    BUFF_NAME = "amplify_buff"
    BUFF_DURATION = 10.0
    DONE_EVENT = "role.amplify_ready"
    MAX_FIELD_DURATION = 6.0

    def should_defer_skill_turn(self) -> bool:
        return self.combat.skill_cooldown_blocks_turn(self.char)

    def get_switch_priority(self, current_char: BaseChar | None = None) -> int:
        if self.state.boss.broken:
            return SwitchPriority.LOW
        endow_ready = self._allies_acted_since(
            self.last_perform_end,
            predicate=lambda ally: isinstance(ally, RoleEndowBehavior),
        )
        if endow_ready and (
            self.last_perform_end < 0
            or self._allies_acted_since(
                self.last_perform_end,
                predicate=lambda ally: not isinstance(ally, RoleAmplifyBehavior),
            )
            or (self.state.policy.track_timers and not self.timers.is_active(("team", "amplify_buff")))
        ):
            return SwitchPriority.HIGH + 20
        if endow_ready:
            return SwitchPriority.NORMAL
        return SwitchPriority.NORMAL - 10

    def _amplify_buff_step(self, keys: tuple[str, ...]) -> ActionStep:
        previous = self._confirmed_skills.copy()

        def mark(_combat, _behavior) -> PerformResult:
            confirmed = tuple(k for k in keys if self._confirmed_skills.get(k) != previous.get(k))
            return self._mark_buff(duration=self.confirmed_remaining(confirmed, self.BUFF_DURATION))

        return act_custom(mark, on_fail="skip", name="mark_amplify_buff")

    def plan_actions(self) -> Sequence[ActionStep] | None:
        return (
            *_ready_skills("eq"),
            act_normal(4),
            act_hold(0.85, settle=0.25, interrupt_block=InterruptKind.ALL),
            *_ready_skills("r"),
            self._amplify_buff_step(("e", "q", "r")),
            act_custom(self._emit_done, on_fail="skip", name="emit_amplify_ready"),
        )


class RoleBreakBehavior(BaseBehavior):
    """破坏职业行为基类。"""

    role_order = 30
    defer_opening = True
    DONE_EVENT = "role.break_done"
    MAX_FIELD_DURATION = 6.0

    def should_defer_skill_turn(self) -> bool:
        return self.combat.skill_cooldown_blocks_turn(self.char)

    def get_switch_priority(self, current_char: BaseChar | None = None) -> int:
        if self.state.boss.broken:
            return SwitchPriority.LOW
        has_openers = self._has_ally(lambda ally: not ally.defer_opening)
        openers_acted = self._allies_acted_since(
            self.last_perform_end,
            predicate=lambda ally: not ally.defer_opening,
        )
        if has_openers and not openers_acted:
            return SwitchPriority.NORMAL - 20
        if self._allies_acted_since(self.last_perform_end) or has_openers:
            return SwitchPriority.HIGH + 10
        return SwitchPriority.NORMAL

    def plan_actions(self) -> Sequence[ActionStep] | None:
        return (
            *_ready_skills("eq"),
            act_normal(3),
            act_hold(0.8, settle=0.25, interrupt_block=InterruptKind.ALL),
            *_ready_skills("r"),
            act_custom(self._emit_done, on_fail="skip", name="emit_break_done"),
        )


class RoleDPSBehavior(BaseBehavior):
    """输出职业行为基类（覆盖爆发/猛攻）。"""

    role_order = 45
    defer_opening = True
    DONE_EVENT = "role.dps_done"

    def get_switch_priority(self, current_char: BaseChar | None = None) -> int:
        if self.state.boss.broken:
            return SwitchPriority.HIGH + 15
        if self._allies_acted_since(
            self.last_perform_end,
            predicate=lambda ally: not ally.defer_opening,
        ):
            return SwitchPriority.HIGH
        return SwitchPriority.NORMAL - 30


class RoleBurstBehavior(RoleDPSBehavior):
    """爆发职业行为基类。"""

    role_order = 40
    defer_opening = True
    DONE_EVENT = "role.dps_done"
    MAX_FIELD_DURATION = 7.0

    def should_defer_skill_turn(self) -> bool:
        return self.combat.skill_cooldown_blocks_turn(self.char)

    def get_switch_priority(self, current_char: BaseChar | None = None) -> int:
        if self.state.boss.broken:
            return SwitchPriority.HIGH + 25
        if self._allies_acted_since(
            self.last_perform_end,
            predicate=lambda ally: not ally.defer_opening,
        ):
            return SwitchPriority.HIGH + 5
        return SwitchPriority.NORMAL - 25

    def plan_actions(self) -> Sequence[ActionStep] | None:
        return (
            *_ready_skills("qre"),
            act_normal(4),
            act_hold(0.75, settle=0.25, interrupt_block=InterruptKind.ALL),
            act_normal(4),
            act_custom(self._emit_done, on_fail="skip", name="emit_dps_done"),
        )


class RoleAssaultBehavior(RoleDPSBehavior):
    """猛攻职业行为基类。"""

    role_order = 50
    defer_opening = True
    DONE_EVENT = "role.dps_done"
    FIELD_DURATION = 8.0
    MAX_FIELD_DURATION = FIELD_DURATION
    ATTACK_STEP_INTERVAL = 0.18
    HEAVY_CYCLE_INTERVAL = 1.8
    HEAVY_DOWN_TIME = 0.65
    SKILL_CHECK_INTERVAL = 1.5

    def should_defer_skill_turn(self) -> bool:
        return False

    def get_switch_priority(self, current_char: BaseChar | None = None) -> int:
        if self.state.boss.broken:
            return SwitchPriority.HIGH + 15
        if self._allies_acted_since(
            self.last_perform_end,
            predicate=lambda ally: not ally.defer_opening,
        ):
            return SwitchPriority.HIGH
        return SwitchPriority.NORMAL - 30

    def plan_actions(self) -> Sequence[ActionStep] | None:
        return (
            act_char(
                "assault_opener",
                condition=lambda c, b: b.turn_elapsed() < 1.5,
                interrupt_block=InterruptKind.ALL,
                on_fail="retry",
                name="assault_opener",
            ),
            act_char(
                "assault_init",
                condition=lambda c, b: b.state.policy.track_timers and b.turn_elapsed() < b.FIELD_DURATION,
                on_fail="retry",
                name="assault_init",
            ),
            act_char(
                "assault_tick",
                condition=lambda c, b: b.state.policy.track_timers and b.turn_elapsed() < b.FIELD_DURATION,
                on_fail="retry",
                name="assault_tick",
            ),
            act_custom(self._finish_assault, on_fail="skip", name="assault_finish"),
        )

    def _finish_assault(self, combat=None, behavior=None) -> PerformResult:
        if not self._can_continue():
            return PerformResult.RETRY
        if self.state.pending_preempt is None:
            self._emit_done()
        return PerformResult.COMPLETE

    def _enqueue_assault_tick_if_remaining(self) -> None:
        if self.FIELD_DURATION - self.turn_elapsed() <= 0:
            return
        self.prepend_actions(
            (
                act_char(
                    "assault_tick",
                    condition=lambda c, b: b.state.policy.track_timers and b.turn_elapsed() < b.FIELD_DURATION,
                    on_fail="retry",
                    name="assault_tick",
                ),
            ),
        )

    def op_assault_opener(self) -> PerformResult:
        if self.turn_elapsed() >= 1.5:
            return PerformResult.COMPLETE
        self.char.cast_rotation()
        return PerformResult.COMPLETE if self._can_continue() else PerformResult.RETRY

    def op_assault_init(self) -> PerformResult:
        if not self.state.policy.track_timers or self.FIELD_DURATION - self.turn_elapsed() <= 0:
            return PerformResult.COMPLETE
        self._assault_combo_step = 0
        attack_key = ("action", self.index, "attack_cd")
        heavy_key = ("action", self.index, "heavy_cd")
        self.timers.cancel(attack_key)
        self.timers.set(heavy_key, 1.0)
        for key in ("r", "e"):
            self.timers.set(("action", self.index, f"skill_cd_{key}"), self.SKILL_CHECK_INTERVAL)
        return PerformResult.COMPLETE

    def op_assault_tick(self) -> PerformResult:
        if not self._can_continue():
            return PerformResult.RETRY
        if not self.state.policy.track_timers:
            return PerformResult.COMPLETE
        remaining = self.FIELD_DURATION - self.turn_elapsed()
        if remaining <= 0:
            return PerformResult.COMPLETE

        attack_key = ("action", self.index, "attack_cd")
        heavy_key = ("action", self.index, "heavy_cd")
        skill_keys = {key: ("action", self.index, f"skill_cd_{key}") for key in ("r", "e")}

        frame = self._step_frame
        for key, timer_key in skill_keys.items():
            if frame is not None and not self.timers.is_active(timer_key) and self.skill_ready(key, frame=frame):
                with self.uninterruptible(InterruptKind.ALL):
                    self.cast_skill(key)
                self._assault_combo_step = 0
                self.timers.set(timer_key, self.SKILL_CHECK_INTERVAL)
                if not self._can_continue():
                    return PerformResult.RETRY
                self._enqueue_assault_tick_if_remaining()
                return PerformResult.COMPLETE

        if self.timers.is_active(attack_key):
            wait_time = min(0.05, max(0.0, remaining))
            if wait_time > 0 and not self.char.wait_action(wait_time):
                return PerformResult.RETRY
            self._enqueue_assault_tick_if_remaining()
            return PerformResult.COMPLETE

        if not self.timers.is_active(heavy_key):
            with self.uninterruptible(InterruptKind.ALL):
                ok = self.hold_attack(self.HEAVY_DOWN_TIME)
            if not ok:
                return PerformResult.RETRY
            self._assault_combo_step = 0
            self.timers.set(heavy_key, self.HEAVY_CYCLE_INTERVAL)
            next_interval = self.ATTACK_STEP_INTERVAL
        else:
            if not self.normal_attack(interval=0):
                return PerformResult.RETRY
            step = getattr(self, "_assault_combo_step", 0)
            next_interval = self.char.attack_interval_for(step)
            self._assault_combo_step = step + 1
        self.timers.set(attack_key, next_interval)
        self._enqueue_assault_tick_if_remaining()
        return PerformResult.COMPLETE


class RoleEndow(BaseChar):
    behavior_cls = RoleEndowBehavior
    defer_opening = behavior_cls.defer_opening
    BUFF_DURATION = behavior_cls.BUFF_DURATION


class RoleAmplify(BaseChar):
    behavior_cls = RoleAmplifyBehavior
    defer_opening = behavior_cls.defer_opening
    BUFF_DURATION = behavior_cls.BUFF_DURATION


class RoleBreak(BaseChar):
    behavior_cls = RoleBreakBehavior
    defer_opening = behavior_cls.defer_opening

    def get_switch_priority(self, current_char: BaseChar | None = None) -> int:
        """先手队友完成铺场后切入破架势；Boss 破防后若无其他爆发/猛攻位则继续输出。"""
        has_openers = any(ally is not self and not ally.defer_opening for ally in self.combat.chars)
        openers_acted = self.combat.allies_acted_since(
            self,
            self.last_perform_end,
            predicate=lambda ally: not ally.defer_opening,
        )
        if self.state.boss.broken:
            has_other_carry = any(
                ally is not self and ally.defer_opening and not isinstance(ally, RoleBreak)
                for ally in self.combat.chars
            )
            if not has_other_carry and (not has_openers or openers_acted):
                return SwitchPriority.HIGH + 15
            return SwitchPriority.NO if has_other_carry else SwitchPriority.LOW
        if has_openers and not openers_acted:
            return SwitchPriority.LOW
        if self.combat.allies_acted_since(self, self.last_perform_end) or has_openers:
            return SwitchPriority.HIGH + 10
        return SwitchPriority.NORMAL


class RoleBurst(BaseChar):
    behavior_cls = RoleBurstBehavior
    defer_opening = behavior_cls.defer_opening

    def get_switch_priority(self, current_char: BaseChar | None = None) -> int:
        """破防窗口或队友铺垫结束后切入角色爆发。"""
        if self.state.boss.broken:
            return SwitchPriority.HIGH + 10
        if self.combat.allies_acted_since(self, self.last_perform_end):
            return SwitchPriority.HIGH
        return SwitchPriority.LOW


class RoleAssault(BaseChar):
    behavior_cls = RoleAssaultBehavior
    FIELD_DURATION = RoleAssaultBehavior.FIELD_DURATION
    ATTACK_STEP_INTERVAL = RoleAssaultBehavior.ATTACK_STEP_INTERVAL
    HEAVY_CYCLE_INTERVAL = RoleAssaultBehavior.HEAVY_CYCLE_INTERVAL
    HEAVY_DOWN_TIME = RoleAssaultBehavior.HEAVY_DOWN_TIME
    SKILL_CHECK_INTERVAL = RoleAssaultBehavior.SKILL_CHECK_INTERVAL
    defer_opening = behavior_cls.defer_opening

    def get_switch_priority(self, current_char: BaseChar | None = None) -> int:
        """队友各完成一次行动后轮到输出角色，下一轮从她这次行动结束重新计起。"""
        return (
            SwitchPriority.HIGH if self.combat.allies_acted_since(self, self.last_perform_end) else SwitchPriority.LOW
        )
