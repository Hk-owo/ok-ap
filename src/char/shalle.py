from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from src.char.base_char import PerformResult
from src.char.roles import RoleBurst

if TYPE_CHECKING:
    from src.combat.combat_events import AxisRule


class Shalle(RoleBurst):
    display_name = "夏儿"
    HEAVY_DOWN_TIME = 0.75

    def do_perform(self) -> PerformResult | None:
        # 爆发窗口内先 Q + R + E 倾泻爆发，再衔接重击与强化普攻循环
        self._cast_skills("q", "r", "e")
        with self.uninterruptible():
            ok = self.hold_attack(self.HEAVY_DOWN_TIME, settle=0.25)
        if not ok:
            return PerformResult.RETRY
        if not self.normal_attack(3):
            return PerformResult.RETRY
        if self.state.active and self.is_current_char and self.state.pending_preempt is None:
            self.emit("shalle.burst_ended")
            self.emit("role.dps_done")

    def get_axis_rules(self) -> Sequence[AxisRule]:
        from src.combat.combat_events import AxisRule

        return (
            *super().get_axis_rules(),
            AxisRule(
                name=f"shalle.burst_ended:{self.index}",
                event="shalle.burst_ended",
                source_index=self.index,
                target=None,
                switch=True,
                priority=0,
            ),
        )
