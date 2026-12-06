from src.char.base_char import PerformResult
from src.char.default.roles import RoleEndow


class Starborn(RoleEndow):
    display_name = "星临者"
    HEAVY_DOWN_TIME = 0.55
    BUFF_DURATION = 10.0

    def do_perform(self) -> PerformResult:
        self._cast_skills("e", "q", buff="endow_buff")
        if not self._combo_attacks(self.ATTACK_COUNT, self.HEAVY_DOWN_TIME):
            return PerformResult.RETRY
        self._cast_skills("r", buff="endow_buff")
        if not self.state.active or not self.is_current_char:
            return PerformResult.RETRY
        self.emit("role.endow_ready")
        return PerformResult.COMPLETE
