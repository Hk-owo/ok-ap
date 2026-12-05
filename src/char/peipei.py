from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from src.char.roles import RoleBurst

if TYPE_CHECKING:
    from src.combat.combat_events import AxisRule


class Peipei(RoleBurst):
    display_name = "佩佩"
    HEAVY_DOWN_TIME = 0.65

    def do_perform(self) -> None:
        # 奇波技 Q 接战技 E 加速真气运转，A*3 + 重击叠满后开大招收尾
        self._cast_skills("q", "e")
        if not self.normal_attack(3):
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
            self.emit("peipei.burst_ended")
            self.emit("role.dps_done")

    def get_axis_rules(self) -> Sequence[AxisRule]:
        from src.combat.combat_events import AxisRule

        return (
            *super().get_axis_rules(),
            AxisRule(
                name=f"peipei.burst_ended:{self.index}",
                event="peipei.burst_ended",
                source_index=self.index,
                target=None,
                switch=True,
                priority=0,
            ),
        )
