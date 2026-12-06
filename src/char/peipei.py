from __future__ import annotations

from collections.abc import Callable
from math import inf
from typing import TYPE_CHECKING

from src.char.base_char import BaseChar, PerformResult, SkillCastResult
from src.char.luruka import Luruka
from src.char.nono import Nono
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
    SUPPORT_REFRESH_INTERVAL = 24.0
    ROLE_ORDER = (RoleEndow, RoleAmplify, RoleBreak)
    HANDOFF_EVENTS = ("role.endow_ready", "role.amplify_ready", "role.break_done", "role.dps_done")

    def _named_teammates(self) -> tuple[Luruka, Nono] | None:
        if len(self.combat.chars) != 3:
            return None
        support = self.combat.has_char(Luruka)
        breaker = self.combat.has_char(Nono)
        if isinstance(support, Luruka) and isinstance(breaker, Nono):
            return support, breaker
        return None

    def team_opener(self) -> BaseChar | None:
        teammates = self._named_teammates()
        return teammates[0] if teammates else None

    def can_take_turn(self) -> bool:
        return not self.should_defer_skill_turn()

    def should_defer_skill_turn(self) -> bool:
        return (not self.state.boss.broken
                and not self.timers.is_active(("buff", self.index, "peipei.enhancement"))
                and super().should_defer_skill_turn())

    def team_action_for(self, current: BaseChar) -> Callable[[], PerformResult] | None:
        if (teammates := self._named_teammates()) is None:
            return None
        support, breaker = teammates
        if current is support:
            return support.prepare_support_turn
        if current is breaker:
            return breaker.break_for_peipei
        return None

    def get_axis_rules(self) -> tuple[AxisRule, ...]:
        rules = tuple(super().get_axis_rules())
        if (teammates := self._named_teammates()) is None:
            if any(isinstance(ally, self.ROLE_ORDER) for ally in self.combat.chars if ally is not self):
                return (*rules, AxisRule("*", name=f"peipei.role_handoff:{self.index}", switch=False,
                                         condition=lambda _combat, event: event.name in self.HANDOFF_EVENTS,
                                         action=self._request_role_handoff))
            return rules

        support, breaker = teammates

        def can_receive(combat, event):
            return (combat.state.current_index == event.source_index
                    and not combat.on_switch_cooldown(self) and self.can_take_turn())

        def can_handoff(combat, target):
            boss = combat.state.boss
            return (combat.get_current_char() is self and combat.state.hud_visible
                    and not boss.broken and not boss.can_break_shield and not combat.on_switch_cooldown(target))

        def support_due(combat, _event):
            return (can_handoff(combat, support) and not combat.skill_cooldown_blocks_turn(support)
                    and support.last_switch_time >= 0
                    and combat.time_elapsed_accounting_for_freeze(support.last_switch_time)
                    >= self.SUPPORT_REFRESH_INTERVAL)

        def breaker_needed(combat, _event):
            # A full Peipei turn left the boss unbroken. Give Nono one turn
            # per support cycle; avoid inferring the last stagger segment.
            return (can_handoff(combat, breaker) and combat.state.boss.present
                    and support.last_switch_time >= 0
                    and breaker.last_switch_in_time < support.last_switch_time)

        default_rotation = f"role.burst_done:{self.index}"
        return (
            *(rule for rule in rules if rule.name != default_rotation),
            AxisRule("role.dps_done", name=f"role.endow_refresh:{support.index}", enabled=False),
            AxisRule("role.endow_ready", name="peipei.team.support_done", source_index=support.index,
                     target=self, condition=can_receive, priority=12),
            AxisRule("role.break_done", name="peipei.team.breaker_done", source_index=breaker.index,
                     target=self, condition=can_receive, priority=12),
            AxisRule("peipei.burst_ended", name="peipei.team.refresh_support", source_index=self.index,
                     target=support, condition=support_due, priority=12),
            AxisRule("peipei.burst_ended", name="peipei.team.request_breaker", source_index=self.index,
                     target=breaker, condition=breaker_needed, priority=10),
            AxisRule("role.dps_done", name=default_rotation, source_index=self.index, switch=False, stay=True),
        )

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
