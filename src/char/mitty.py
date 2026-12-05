from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from src.char.base_char import BaseChar, SwitchPriority
from src.char.roles import RoleAmplify

if TYPE_CHECKING:
    from src.combat.combat_events import AxisRule


class Mitty(RoleAmplify):
    display_name = "米蒂"
    # 蓄力至 3 段才会产生雷印记，按实机攻速可微调此按住时长（单位：秒）
    HOLD_ATTACK_TIME = 1.4
    HOLD_SETTLE_TIME = 0.25

    def get_switch_priority(self, current_char: BaseChar | None = None) -> int:
        """让其他先手辅助（如米砂）先行动，米蒂再上场蓄力叠雷印记并把离场技留给主 C。"""
        ready = self.combat.allies_acted_since(self, self.last_perform_end, predicate=lambda ally: not ally.defer_opening)
        return SwitchPriority.NORMAL if ready else SwitchPriority.LOW

    def do_perform(self) -> None:
        # 先 E/Q + 按住普攻蓄力 3 段叠加雷印记，再开 R 给全队超限会心，最后切人触发离场技
        with self.uninterruptible():
            cast_e = self.cast_skill("e")
        with self.uninterruptible():
            cast_q = self.cast_skill("q")
        with self.uninterruptible():
            ok = self.hold_attack(self.HOLD_ATTACK_TIME, settle=self.HOLD_SETTLE_TIME)
        if not ok:
            return
        with self.uninterruptible():
            cast_r = self.cast_skill("r")
        if not self.state.active or not self.is_current_char:
            return
        if cast_e or cast_q or cast_r:
            self.timers.set(("team", "amplify_buff"), self.BUFF_DURATION)
        self.emit("mitty.marks_ready")
        self.emit("role.amplify_ready")

    def get_axis_rules(self) -> Sequence[AxisRule]:
        from src.combat.combat_events import AxisRule

        return (
            AxisRule(
                name=f"mitty.marks_ready:{self.index}",
                event="mitty.marks_ready",
                source_index=self.index,
                target=None,
                switch=True,
                priority=0,
            ),
        )
