from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from src.char.roles import RoleAssault

if TYPE_CHECKING:
    from src.combat.combat_events import AxisRule


class Ruby(RoleAssault):
    display_name = "红宝石"
    HEAVY_DOWN_TIME = 0.65

    def do_perform(self) -> None:
        # 进场先 E（获取霸体与仇恨）+ Q（奇波协同），随后 4A 消耗火印记并衔接重击与大招
        self._cast_skills("e", "q")
        if not self.normal_attack(4):
            return
        with self.uninterruptible():
            ok = self.hold_attack(self.HEAVY_DOWN_TIME, settle=0.25)
        if not ok:
            return
        with self.uninterruptible():
            self.cast_skill("r")
        if not self.normal_attack(2):
            return
        if self.state.active and self.is_current_char and self.state.pending_preempt is None:
            self.emit("ruby.rotation_ended")
            self.emit("role.dps_done")

    def get_axis_rules(self) -> Sequence[AxisRule]:
        from src.combat.combat_events import AxisRule

        return (
            *super().get_axis_rules(),
            AxisRule(
                name=f"ruby.rotation_ended:{self.index}",
                event="ruby.rotation_ended",
                source_index=self.index,
                target=None,
                switch=True,
                priority=0,
            ),
        )
