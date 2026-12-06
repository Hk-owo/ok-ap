from __future__ import annotations

from collections.abc import Callable
from functools import partial

from src.char.base_char import BaseChar, PerformResult, SwitchPriority
from src.char.roles import RoleAssault, team_setup_tier
from src.combat.combat_events import AxisRule, CombatEvent


class Morwyn(RoleAssault):
    display_name = "末音"
    defer_opening = True

    POST_SKILL_DELAY = 0.35
    POST_BURST_DELAY = 0.45
    THUNDER_SUPPLIERS = ("Mitty", "Cathbelle")
    WIND_SUPPLIERS = ("Starborn", "Lily", "Metsa", "Faridah")
    # 顺序为末音退场后的铺场优先级，匹配时忽略槽位。
    TEAM_ORDERS = (
        ("Mitty", "Starborn"),
        ("Mitty", "Lily"),
        ("Metsa", "Mitty"),
        ("Faridah", "Mitty"),
        ("Cathbelle", "Lily"),
        ("Cathbelle", "Metsa"),
        ("Cathbelle", "Starborn"),
    )
    _last_entry_attack = -1.0

    def get_switch_priority(self, current_char: BaseChar | None = None) -> int:
        return (SwitchPriority.HIGH if self.combat.allies_acted_since(self, self.last_perform_end)
                else SwitchPriority.LOW)

    def get_axis_rules(self) -> tuple[AxisRule, ...]:
        handoff = partial(self._handoff, order=self._team_order())
        return (
            AxisRule(
                name="morwyn.on_boss_break",
                event="boss.broken",
                target=self,
                condition=lambda combat, _event: not combat.on_switch_cooldown(self),
                priority=25,
            ),
            AxisRule(
                name="morwyn.team_handoff",
                event="*",
                condition=lambda _combat, event: event.source_index != self.index and event.name in (
                    "mitty.marks_ready", "role.endow_ready", "role.amplify_ready",
                    "role.break_done", "role.dps_done", "morwyn.support_done",
                ),
                action=handoff,
                switch=False,
            ),
            AxisRule(
                name="morwyn.rotation_ended",
                event="morwyn.rotation_ended",
                source_index=self.index,
                action=handoff,
                switch=False,
            ),
        )

    def _team_order(self) -> tuple[str, ...]:
        teammates = {ally.char_name for ally in self.combat.chars if ally is not self}
        return next((order for order in self.TEAM_ORDERS if teammates == set(order)), ())

    def team_opener(self) -> BaseChar | None:
        order = self._team_order()
        return self.combat.has_char(order[0]) if order else None

    def team_action_for(self, current: BaseChar) -> Callable[[], PerformResult] | None:
        if current.char_name in self._team_order():
            return partial(self._support_turn, current)
        return None

    def _support_turn(self, char: BaseChar) -> PerformResult:
        if not char.wait_action():
            return PerformResult.RETRY

        marks = self.state.element_marks
        name = char.char_name
        if name == "Mitty":
            if marks["lightning"] < 2:
                char.cast_skill_once("e")
                if not char.hold_attack(char.HOLD_ATTACK_TIME, settle=char.HOLD_SETTLE_TIME):
                    return PerformResult.RETRY
                if self.state.element_marks["lightning"] < 2:
                    char.cast_skill_once("r")
                if self.state.element_marks["lightning"] < 2:
                    char.cast_skill_once("q")
        elif name == "Starborn":
            wind_before = marks["wind"]
            if wind_before < 2:
                char.cast_skill_once("q")
                char.cast_skill_once("e")
                if self.state.element_marks["wind"] > wind_before:
                    char.cast_skill_once("r")
        elif name in self.THUNDER_SUPPLIERS or name == "Faridah":
            char.cast_skill_once("e")
            if self.state.boss.present and not self.state.boss.broken:
                if not char.hold_attack(char.HEAVY_DOWN_TIME, settle=0.25):
                    return PerformResult.RETRY
        elif marks["wind"] < 2:
            char.cast_skill_once("e")
            if self.state.element_marks["wind"] < 2:
                char.cast_skill_once("r")

        if not self.state.active or not char.is_current_char or self.state.pending_preempt is not None:
            return PerformResult.RETRY
        char.emit("morwyn.support_done")
        return PerformResult.COMPLETE

    def _handoff(self, combat, event: CombatEvent, *, order: tuple[str, ...]) -> None:
        current = combat.get_current_char()
        if current is None or current.index != event.source_index or not self.state.hud_visible:
            return

        eligible = [
            ally for ally in combat.chars if ally is not current and not combat.on_switch_cooldown(ally)
        ]
        teammates = [ally for ally in eligible if ally is not self]
        unplayed = [ally for ally in teammates if ally.last_perform_end <= self.last_perform_end]
        boss = self.state.boss
        marks = self.state.element_marks
        thunder, wind = marks["lightning"], marks["wind"]
        if self in eligible and (boss.broken or (thunder and (wind >= 2 or not boss.present)) or not unplayed):
            target = self
        else:
            target = min(
                unplayed if current is not self else teammates,
                key=lambda ally: self._setup_order(ally, order),
                default=None,
            )
        if target is not None:
            combat.request_preempt(target, reason=f"event:{event.name}", priority=9)

    def _setup_order(self, ally: BaseChar, order: tuple[str, ...]) -> tuple[int, float, int]:
        boss = self.state.boss
        marks = self.state.element_marks
        if ally.char_name in order:
            tier = order.index(ally.char_name)
        elif not marks["lightning"] and ally.char_name in self.THUNDER_SUPPLIERS:
            tier = -2
        elif boss.present and marks["wind"] < 2 and ally.char_name in self.WIND_SUPPLIERS:
            tier = -1
        else:
            tier = team_setup_tier(ally, unbroken_boss=boss.present and not boss.broken)
        return tier, ally.last_switch_in_time, ally.index

    def do_perform(self) -> PerformResult | None:
        """每个动作段结束后按新帧判断，R 前后各最多打两套 E。"""
        if self.last_switch_in_time != self._last_entry_attack:
            self._last_entry_attack = self.last_switch_in_time
            if not self.normal_attack():
                return PerformResult.RETRY

        used_e = 0
        used_r = False
        used_q = False
        for frame in self.action_frames(8):
            marks = self.state.element_marks
            thunder = marks["lightning"]
            r_ready = not used_r and self.skill_ready("r", frame=frame)
            e_ready = used_e < 2 and thunder and self.skill_ready("e", frame=frame)
            if r_ready and (self.state.boss.broken or (not e_ready and (thunder or marks["wind"]))):
                used_r = True
                if self.cast_skill("r"):
                    used_e = 0
                    self.emit("morwyn.burst_started")
                    if not self.wait_action(self.POST_BURST_DELAY):
                        return PerformResult.RETRY
            elif e_ready:
                with self.uninterruptible(frame_action=False):
                    result = self.cast_skill_once("e", settle=self.POST_SKILL_DELAY)
                    if not result.sent:
                        return PerformResult.RETRY
                    if not self.normal_attack(3):
                        return PerformResult.RETRY
                used_e += 1
            elif not used_q and thunder < 2 and self.skill_ready("q", frame=frame):
                used_q = True
                self.cast_skill_once("q")
            else:
                if not (used_e or used_r) and not self.normal_attack(5 if not thunder else 1):
                    return PerformResult.RETRY
                break

        if self.state.active and self.is_current_char and self.state.pending_preempt is None:
            self.emit("morwyn.rotation_ended")
            self.emit("role.dps_done")
