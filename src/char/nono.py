from src.char.base_char import PerformResult, SkillCastResult
from src.char.roles import RoleBreak


class Nono(RoleBreak):
    display_name = "诺诺"

    def break_for_peipei(self) -> PerformResult:
        """优先用 E 派生蓄力重击，削韧一轮后交还佩佩。"""
        if self.state.boss.present and not self.state.boss.broken:
            if self.cast_skill_once("e") is SkillCastResult.CONFIRMED:
                heavy = self.normal_attack()
            else:
                heavy = self._combo_attacks(self.ATTACK_COUNT, self.HEAVY_DOWN_TIME)
            if not heavy:
                return PerformResult.RETRY
            if self.state.boss.present and not self.state.boss.broken:
                self.cast_skill_once("q")
            if self.state.boss.present and not self.state.boss.broken:
                self.cast_skill_once("r")
        if not self.state.active or not self.is_current_char or self.state.pending_preempt is not None:
            return PerformResult.RETRY
        self.emit("role.break_done")
        return PerformResult.COMPLETE
