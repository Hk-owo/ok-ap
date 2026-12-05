"""Standing Peipei rotation for the Luruka / Abby team."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.char.abby import Abby
from src.char.base_char import BaseChar
from src.char.luruka import Luruka, _StandLuruka
from src.char.peipei import Peipei
from src.combat.combat_events import AxisRule, CombatEvent
from src.combat.default_scheduler import DefaultScheduler

if TYPE_CHECKING:
    from src.combat.combat import Combat


class PeipeiStandScheduler(DefaultScheduler):
    # The off-field treatment's crit-damage buff lasts 24 seconds once applied.
    # Until its icon is calibrated, time from the confirmed switch is an estimate.
    SUPPORT_REFRESH_INTERVAL = 24.0

    def __init__(self, combat: Combat) -> None:
        super().__init__(combat)
        self.peipei = combat.require_char(Peipei)
        self.support = combat.require_char(Luruka)
        self.breaker = combat.require_char(Abby)
        self._fury_serviced = False

    def get_team_axis_rules(self) -> tuple[AxisRule, ...]:
        return (
            AxisRule(event="role.dps_done", name=f"role.endow_refresh:{self.support.index}", enabled=False),
            AxisRule(event="role.endow_ready", name="peipei.stand.setup", source_index=self.support.index,
                     target=self.peipei, condition=self._peipei_can_switch, priority=10),
            AxisRule(event="role.break_done", name="peipei.stand.return", source_index=self.breaker.index,
                     target=self.peipei, condition=self._peipei_can_switch, priority=10),
            AxisRule(event="peipei.burst_ended", name="peipei.stand.check_handoff", source_index=self.peipei.index,
                     switch=False, action=self._check_handoff),
            AxisRule(event="boss.break_help_needed", name="peipei.stand.break_help", source_index=self.peipei.index,
                     target=self.breaker, condition=self._needs_break_help, priority=15),
            AxisRule(event="support.refresh_due", name="peipei.stand.refresh", source_index=self.peipei.index,
                     target=self.support, condition=self._needs_support, priority=12),
        )

    def choose_opener(self, current: BaseChar) -> BaseChar:
        return self.support if not self.combat.on_switch_cooldown(self.support) else current

    def step(self) -> None:
        combat = self.combat
        current = combat.get_current_char()
        if (not self._opening and (current is self.support or current is self.breaker)
                and current.last_perform_end >= current.last_switch_in_time >= 0):
            self.process_events()
            if combat.state.pending_preempt is None:
                if combat.on_switch_cooldown(self.peipei):
                    return
                combat.request_preempt(self.peipei, reason="peipei.stand.handoff")
        super().step()

    def choose_switch_target(self, current: BaseChar) -> BaseChar | None:
        # With no handoff event Peipei stays on field. Other roles return to her
        # when the slot is available, including after a missed handoff on cooldown.
        if current is not self.peipei and not self.combat.on_switch_cooldown(self.peipei):
            return self.peipei
        return None

    def _on_frame(self) -> bool:
        boss = self.combat.state.boss
        if boss.present:
            if not boss.fury or boss.broken:
                self._fury_serviced = False
            elif self.combat.get_current_char() is self.breaker:
                self._fury_serviced = True
        return super()._on_frame()

    def _peipei_can_switch(self, combat: Combat, _event: CombatEvent) -> bool:
        return not combat.on_switch_cooldown(self.peipei)

    def _needs_break_help(self, combat: Combat, _event: CombatEvent) -> bool:
        boss = combat.state.boss
        return (combat.get_current_char() is self.peipei and boss.present and boss.fury and not boss.broken
                and not self._fury_serviced and not combat.on_switch_cooldown(self.breaker))

    def _needs_support(self, combat: Combat, _event: CombatEvent) -> bool:
        return (combat.get_current_char() is self.peipei and not combat.state.boss.broken
                and self.support.last_switch_time >= 0
                and combat.time_elapsed_accounting_for_freeze(self.support.last_switch_time)
                >= self.SUPPORT_REFRESH_INTERVAL
                and not combat.on_switch_cooldown(self.support))

    def _check_handoff(self, combat: Combat, event: CombatEvent) -> None:
        if self._needs_break_help(combat, event):
            self.peipei.emit("boss.break_help_needed")
        elif self._needs_support(combat, event):
            self.peipei.emit("support.refresh_due")


STAND_META = {
    "name": "佩佩站场（璐璐卡、阿比）",
    "scheduler": PeipeiStandScheduler,
    "chars": (Peipei, _StandLuruka, Abby),
}
