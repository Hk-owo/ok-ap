from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from src.char.base_char import BaseChar, SwitchPriority
from src.char.roles import RoleAssault

if TYPE_CHECKING:
    from src.combat.combat_events import AxisRule


class Morwyn(RoleAssault):
    display_name = "末音"
    defer_opening = True

    POST_SKILL_DELAY = 0.35
    POST_BURST_DELAY = 0.45

    def get_switch_priority(self, current_char: BaseChar | None = None) -> int:
        """队友各完成一次行动后轮到末音，下一轮从她这次行动结束重新计起。"""
        return (SwitchPriority.HIGH if self.combat.allies_acted_since(self, self.last_perform_end)
                else SwitchPriority.LOW)

    def do_perform(self) -> None:
        # 入场触发星携技的同时施放奇波技 Q
        with self.uninterruptible():
            self.cast_skill("q")
        if self.skill_ready("r"):
            self._perform_burst_rotation()
        else:
            self._perform_sustain_rotation()
        if self.state.active and self.is_current_char and self.state.pending_preempt is None:
            self.emit("morwyn.rotation_ended")
            self.emit("role.dps_done")

    def get_axis_rules(self) -> Sequence[AxisRule]:
        from src.combat.combat_events import AxisRule

        return (
            AxisRule(
                name=f"morwyn.rotation_ended:{self.index}",
                event="morwyn.rotation_ended",
                source_index=self.index,
                target=None,
                switch=True,
                priority=0,
            ),
        )

    def _perform_burst_rotation(self) -> None:
        """有大招爆发轴：Q -> A*3 -> E -> A*3 -> R(重置1层E) -> E -> A*3。"""
        if not self.normal_attack(3):
            return
        with self.uninterruptible():
            cast_e = self.cast_skill_once("e", settle=self.POST_SKILL_DELAY).sent
        if cast_e and not self.normal_attack(3):
            return
        with self.uninterruptible():
            cast_r = self.cast_skill("r")
        if cast_r:
            self.emit("morwyn.burst_started")
            if not self.wait_action(self.POST_BURST_DELAY):
                return
            with self.uninterruptible():
                cast_e2 = self.cast_skill_once("e", settle=self.POST_SKILL_DELAY).sent
            if cast_e2:
                self.normal_attack(3)

    def _perform_sustain_rotation(self) -> None:
        """无大招续航轴：Q -> A*2 -> (E -> A*2)*2 -> A*5。"""
        if not self.normal_attack(2):
            return
        for _ in range(2):
            with self.uninterruptible():
                cast_e = self.cast_skill_once("e", settle=self.POST_SKILL_DELAY).sent
            if cast_e and not self.normal_attack(2):
                return
        self.normal_attack(5)
