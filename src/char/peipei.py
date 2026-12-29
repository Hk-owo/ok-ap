"""Peipei 的角色动作和连招。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from src.char.base_char import SkillCastResult
from src.char.roles import RoleBurst
from src.combat.combat_events import InterruptKind
from src.combat.default_scheduler.actions import (
    ActionStep,
    PerformResult,
    act_char,
    act_custom,
    act_normal,
    act_skill_once,
)
from src.combat.default_scheduler.tags import TAG_ACTION_SETUP_REPLACEABLE

from .roles import RoleBurstBehavior

if TYPE_CHECKING:
    from src.combat.combat import Combat


class PeipeiBehavior(RoleBurstBehavior):
    HEAVY_DOWN_TIME = 0.70
    HEAVY_SETTLE = 0.25
    ENHANCED_WINDOW_DURATION = 15.0
    MAX_FIELD_DURATION = 10.0

    @staticmethod
    def earth_light_marks(combat: Combat) -> int:
        # 佩佩强化重击与大招要求「地印记 ≥ 2 或光印记 ≥ 2」，取同属性最大值。
        marks = combat.state.element_marks
        return max(int(marks.get("earth", 0)), int(marks.get("light", 0)))

    @classmethod
    def has_earth_light_marks(cls, combat: Combat, minimum: int = 2) -> bool:
        if not combat.state.policy.collect_element_marks:
            return True
        return cls.earth_light_marks(combat) >= minimum

    def should_defer_skill_turn(self) -> bool:
        return False

    def _has_enhanced_window(self) -> bool:
        return self._timers.active(("char", self.index, "peipei_enhanced"))

    def _mark_enhanced_window(self, combat=None, behavior=None) -> PerformResult:
        self._timers.set(("char", self.index, "peipei_enhanced"), self.ENHANCED_WINDOW_DURATION)
        return PerformResult.COMPLETE

    def _cast_e_and_mark_window(self, combat: Combat, behavior: PeipeiBehavior) -> PerformResult:
        return self._cast_and_mark_window("e")

    def _cast_r_and_mark_window(self, combat: Combat, behavior: PeipeiBehavior) -> PerformResult:
        return self._cast_and_mark_window("r")

    def _cast_and_mark_window(self, key: str) -> PerformResult:
        if self.cast_skill_once(key) is SkillCastResult.CONFIRMED:
            self._mark_enhanced_window()
            if self._can_continue():
                self.emit("peipei.enhanced_ready", _ttl=self.ENHANCED_WINDOW_DURATION)
            return PerformResult.COMPLETE
        return PerformResult.COMPLETE if self._can_continue() else PerformResult.RETRY

    def _finish_rotation(self, combat: Combat, behavior: PeipeiBehavior) -> PerformResult:
        if not self._can_continue():
            return PerformResult.COMPLETE
        self.emit("peipei.rotation_ended", _ttl=10.0)
        self.emit("role.dps_done", _ttl=10.0)
        return PerformResult.COMPLETE

    def op_heavy(
        self,
        *,
        duration: float | None = None,
        settle: float | None = None,
    ) -> PerformResult:
        """执行一段强化重击（默认 0.70s 长按 + 0.25s 结算）。"""
        hold_time = self.HEAVY_DOWN_TIME if duration is None else duration
        wait = self.HEAVY_SETTLE if settle is None else settle
        return PerformResult.COMPLETE if self.hold_attack(hold_time, settle=wait) else PerformResult.RETRY

    def burst_tail(self, *, prioritize_break: bool = False) -> tuple[ActionStep, ...]:
        def can_cast_r(combat: Combat, behavior: PeipeiBehavior) -> bool:
            if prioritize_break and not (
                combat.state.boss.broken
                and combat.state.policy.collect_element_marks
                and self.has_earth_light_marks(combat)
            ):
                return False
            return behavior.skill_ready("r") and (combat.state.boss.broken or self.has_earth_light_marks(combat))

        # 破防高收益窗口内（原地变招 R 后）连续打出多段强化重击，快速叠满 3 层防御穿透。
        heavy_count = 4 if prioritize_break else 1
        heavies = tuple(
            act_char(
                "heavy",
                uninterruptible=True,
                interrupt_block=InterruptKind.PREEMPT,
                condition=lambda c, b: (
                    c.state.boss.broken and self.has_earth_light_marks(c, 2) and b._has_enhanced_window()
                ),
                on_fail="skip",
                name="peipei_broken_mark_heavy" if idx == 1 else f"peipei_broken_mark_heavy_{idx}",
            )
            for idx in range(1, heavy_count + 1)
        )
        return (
            act_custom(
                self._cast_r_and_mark_window,
                uninterruptible=True,
                interrupt_block=InterruptKind.PREEMPT,
                condition=can_cast_r,
                on_fail="skip",
                name="peipei_r",
            ),
            *heavies,
            act_custom(self._finish_rotation, on_fail="skip", name="finish_peipei_rotation"),
        )

    def plan_actions(self) -> Sequence[ActionStep] | None:
        mode = self.combat.meta.get("peipei_combo_mode", "continuous_heavy")
        if mode not in ("aa_hh", "3a_h", "continuous_heavy"):
            raise ValueError(f"Invalid peipei_combo_mode: {mode!r}; expected 'aa_hh', '3a_h', or 'continuous_heavy'")

        steps: list[ActionStep] = [
            act_skill_once(
                "q",
                uninterruptible=True,
                interrupt_block=InterruptKind.PREEMPT,
                condition=lambda c, b: b.skill_ready("q"),
                on_fail="skip",
                name="peipei_q",
            ),
            act_custom(
                self._cast_e_and_mark_window,
                uninterruptible=True,
                interrupt_block=InterruptKind.PREEMPT,
                condition=lambda c, b: b.skill_ready("e"),
                on_fail="skip",
                name="peipei_e",
            ),
            act_custom(
                self._cast_r_and_mark_window,
                uninterruptible=True,
                interrupt_block=InterruptKind.PREEMPT,
                condition=lambda c, b: (
                    b.skill_ready("r")
                    and (c.state.boss.broken or not b._has_enhanced_window() or not self.has_earth_light_marks(c, 2))
                ),
                on_fail="skip",
                name="peipei_r_opener",
            ),
        ]

        setup_tags = (TAG_ACTION_SETUP_REPLACEABLE,)

        def has_window(c, b) -> bool:
            return b._has_enhanced_window()

        def heavy(name: str) -> ActionStep:
            return act_char(
                "heavy",
                uninterruptible=True,
                interrupt_block=InterruptKind.PREEMPT,
                condition=has_window,
                on_fail="skip",
                name=name,
                tags=setup_tags,
            )

        # 每一步重新检查强化窗口，过期后跳过剩余重击。
        if mode == "aa_hh":
            for idx in (1, 2):
                steps.append(
                    act_normal(2, condition=has_window, on_fail="skip", name=f"peipei_aa_{idx}", tags=setup_tags)
                )
                steps.extend((heavy(f"peipei_hh_{idx}_a"), heavy(f"peipei_hh_{idx}_b")))
        elif mode == "3a_h":
            for idx in range(1, 5):
                steps.append(
                    act_normal(3, condition=has_window, on_fail="skip", name=f"peipei_3a_{idx}", tags=setup_tags)
                )
                steps.append(heavy(f"peipei_3a_heavy_{idx}"))
        else:
            steps.extend(heavy(f"peipei_cont_heavy_{idx}") for idx in range(1, 5))

        # 无强化窗且 E/R 均不可用时，打一套轻量普攻回能后尽快切人。
        steps.append(
            act_normal(
                4,
                condition=lambda c, b: not b._has_enhanced_window(),
                on_fail="skip",
                name="peipei_no_window_4a",
                tags=setup_tags,
            )
        )
        steps.extend(self.burst_tail())
        return tuple(steps)


class Peipei(RoleBurst):
    behavior_cls = PeipeiBehavior
    display_name = "佩佩"
    defer_opening = True

    def should_stay_on_field(self) -> bool:
        """破防窗口内持续留在场上倾泻强化重击。"""
        return self.state.boss.broken
