from src.char.base_char import PerformResult, SkillCastResult
from src.char.default.roles import RoleEndow


class Luruka(RoleEndow):
    display_name = "璐璐卡"
    HEAVY_DOWN_TIME = 2.0

    def prepare_support_turn(self) -> PerformResult:
        """短铺场，行动完成后交给队伍调度器。"""
        e = self.cast_skill_once("e")
        if e is SkillCastResult.CONFIRMED:
            self.timers.set(("team", "endow_buff"), self.BUFF_DURATION)
        if not e.sent and not self.normal_attack(3):
            return PerformResult.RETRY
        if not self.hold_attack(self.HEAVY_DOWN_TIME, settle=0.25):
            return PerformResult.RETRY
        if self.cast_skill_once("r") is SkillCastResult.CONFIRMED:
            self.timers.set(("team", "endow_buff"), self.BUFF_DURATION)
        if not self.state.active or not self.is_current_char or self.state.pending_preempt is not None:
            return PerformResult.RETRY
        self.emit("role.endow_ready")
        return PerformResult.COMPLETE
