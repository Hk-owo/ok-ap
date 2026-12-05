from src.char.base_char import PerformResult
from src.char.roles import RoleEndow


class Luruka(RoleEndow):
    display_name = "璐璐卡"


class _StandLuruka(Luruka):
    """Short setup used before handing field time to a main damage dealer."""

    def do_perform(self) -> PerformResult:
        # E can retain a second charge, so the HUD may only confirm the input.
        e = self.cast_skill_once("e")
        if not e.sent and not self.normal_attack(3):
            return PerformResult.RETRY
        if not self.hold_attack(self.HEAVY_DOWN_TIME, settle=0.25):
            return PerformResult.RETRY
        self.cast_skill_once("r")
        if not self.state.active or not self.is_current_char or self.state.pending_preempt is not None:
            return PerformResult.RETRY
        self.emit("role.endow_ready")
        return PerformResult.COMPLETE
