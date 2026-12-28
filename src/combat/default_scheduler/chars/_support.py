"""Support roles that use the host character's own rotation."""

from ..actions import PerformResult
from .base import BaseBehavior


class CoreSupportBehavior(BaseBehavior):
    def plan_actions(self) -> None:
        return None

    def do_perform(self) -> PerformResult | None:
        result = super().do_perform()
        if result is PerformResult.COMPLETE:
            self._mark_buff()
            self._emit_done()
        return result
