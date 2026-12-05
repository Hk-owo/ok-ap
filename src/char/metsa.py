from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from src.char.roles import RoleEndow

if TYPE_CHECKING:
    from src.combat.combat_events import AxisRule


class Metsa(RoleEndow):
    display_name = "米砂"
    HEAVY_DOWN_TIME = 0.65
    HEAVY_SETTLE_TIME = 0.35

    def do_perform(self) -> None:
        # 顺序与 BaseChar.cast_rotation() 一致：R(回血+风印记) -> E(聚怪+减防) -> Q(奇波技)
        with self.uninterruptible():
            buff_applied = self.cast_rotation()
        with self.uninterruptible():
            ok = self.hold_attack(self.HEAVY_DOWN_TIME, settle=self.HEAVY_SETTLE_TIME)
        if not ok or not self.state.active or not self.is_current_char:
            return
        if buff_applied:
            self.timers.set(("team", "endow_buff"), self.BUFF_DURATION)
        self.emit("metsa.buff_ready")
        self.emit("role.endow_ready")

    def get_axis_rules(self) -> Sequence[AxisRule]:
        from src.combat.combat_events import AxisRule

        return (
            AxisRule(
                name=f"metsa.buff_ready:{self.index}",
                event="metsa.buff_ready",
                source_index=self.index,
                condition=lambda combat, _ev: combat.get_current_char() is self,
                target=None,
                switch=True,
                priority=0,
            ),
        )
