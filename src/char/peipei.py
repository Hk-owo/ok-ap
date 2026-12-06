from __future__ import annotations

from math import inf
from typing import TYPE_CHECKING

from src.char.base_char import BaseChar, PerformResult, SkillCastResult
from src.char.roles import RoleAmplify, RoleBreak, RoleBurst, RoleEndow
from src.combat.combat_events import AxisRule, CombatEvent

if TYPE_CHECKING:
    from src.combat.combat import Combat


class Peipei(RoleBurst):
    display_name = "佩佩"
    HEAVY_DOWN_TIME = 0.70
    HEAVY_SETTLE = 0.25
    ENHANCEMENT_DURATION = 15.0
    RECOVERY_CHECK = 0.15
    ROLE_ORDER = (RoleEndow, RoleAmplify, RoleBreak)
    HANDOFF_EVENTS = ("role.endow_ready", "role.amplify_ready", "role.break_done", "role.dps_done")

    def can_take_turn(self) -> bool:
        return not self.should_defer_skill_turn()

    def should_defer_skill_turn(self) -> bool:
        return (not self.state.boss.broken
                and not self.timers.is_active(("buff", self.index, "peipei.enhancement"))
                and super().should_defer_skill_turn())

    def get_axis_rules(self) -> tuple[AxisRule, ...]:
        rules = tuple(super().get_axis_rules())
        if any(isinstance(ally, self.ROLE_ORDER) for ally in self.combat.chars if ally is not self):
            return (*rules, AxisRule("*", name=f"peipei.role_handoff:{self.index}", switch=False,
                                     condition=lambda _combat, event: event.name in self.HANDOFF_EVENTS,
                                     action=self._request_role_handoff))
        return rules

    def _request_role_handoff(self, combat: Combat, event: CombatEvent) -> None:
        current = combat.get_current_char()
        if current is None or current.index != event.source_index:
            return
        if current is not self and not isinstance(current, self.ROLE_ORDER):
            return
        if current is self and event.name != "role.dps_done":
            return

        boss = self.state.boss
        candidates = [ally for ally in combat.chars
                      if ally is not current and ally is not self and isinstance(ally, self.ROLE_ORDER)
                      and (not isinstance(ally, RoleBreak) or (boss.present and not boss.broken))
                      and ally.last_perform_end <= self.last_perform_end and not combat.on_switch_cooldown(ally)]
        ordered = sorted(candidates, key=self._role_handoff_order)
        # 削韧位可以用重击完成当前回合。
        target = next((ally for ally in ordered
                       if isinstance(ally, RoleBreak) or not combat.skill_cooldown_blocks_turn(ally)), None)
        if (current is not self and (boss.broken or target is None)
                and not combat.on_switch_cooldown(self) and self.can_take_turn()):
            target = self
        if target is not None:
            combat.request_preempt(target, reason=f"event:{event.name}", priority=8,
                                   rule_name=f"peipei.role_handoff:{self.index}")

    def _role_handoff_order(self, ally: BaseChar) -> tuple[int, float, int]:
        tier = next(i for i, role in enumerate(self.ROLE_ORDER) if isinstance(ally, role))
        return tier, ally.last_switch_in_time, ally.index

    def do_perform(self) -> PerformResult:
        window = ("buff", self.index, "peipei.enhancement")
        recovery = ("action", self.index, "peipei.recovery")
        if self.timers.is_active(recovery):
            if not self.wait_action(self.RECOVERY_CHECK):
                return PerformResult.RETRY
            self.timers.cancel(recovery)
            self.emit("action.recovered")
            if not self.wait_action():
                return self._interrupted(recovery)
        elif not self.state.boss.broken:
            self.cast_skill_once("q")

        if not self._can_continue():
            return self._interrupted(recovery)
        if not self.timers.is_active(window):
            self._cast_enhancement("e", window)

        on_break = self.state.boss.broken
        enhanced = self.timers.is_active(window)
        if enhanced and not self._attack_window(window, on_break):
            return self._interrupted(recovery)

        if not self._can_continue():
            return self._interrupted(recovery)
        if not (on_break and self.state.boss.present and not self.state.boss.broken):
            refreshed = self._cast_enhancement("r", window)
            if refreshed and not self._attack_window(window, self.state.boss.broken):
                return self._interrupted(recovery)
            if not enhanced and not refreshed and not self.normal_attack(2):
                return self._interrupted(recovery)

        if not self._can_continue():
            return self._interrupted(recovery)
        self.emit("peipei.burst_ended")
        self.emit("role.dps_done")
        return PerformResult.COMPLETE

    def _can_continue(self) -> bool:
        return self.state.active and self.is_current_char and self.state.pending_preempt is None

    def _interrupted(self, recovery: tuple[str, int, str]) -> PerformResult:
        if self._can_continue():
            self.timers.set(recovery, inf)
            self.emit("action.interrupted")
        return PerformResult.RETRY

    def _cast_enhancement(self, key: str, window: tuple[str, int, str]) -> bool:
        result = self.cast_skill_once(key)
        if result is SkillCastResult.SENT and self._can_continue() and self.wait_action(self.RECOVERY_CHECK):
            result = self.cast_skill_once(key)
        if result is SkillCastResult.CONFIRMED:
            self.timers.set(window, self.ENHANCEMENT_DURATION)
            return True
        return False

    def _attack_window(self, window: tuple[str, int, str], on_break: bool) -> bool:
        for _ in range(2 if on_break else 4):
            if not self._can_continue():
                return False
            boss = self.state.boss
            if on_break and boss.present and not boss.broken:
                return True
            if self.timers.remaining(window) < self.HEAVY_DOWN_TIME:
                return True

            short_window = on_break or boss.broken
            normal_count = 2 if short_window else 0 if boss.present else 3
            if normal_count and not self.normal_attack(normal_count):
                return False
            for _ in range(2 if short_window else 1):
                if not self._can_continue():
                    return False
                boss = self.state.boss
                if on_break and boss.present and not boss.broken:
                    return True
                if self.timers.remaining(window) < self.HEAVY_DOWN_TIME:
                    return True
                if not self.hold_attack(self.HEAVY_DOWN_TIME, settle=self.HEAVY_SETTLE):
                    return False
        return True
