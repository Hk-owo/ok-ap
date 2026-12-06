from collections.abc import Callable
from functools import partial
from math import inf
from typing import TYPE_CHECKING

from src.char.base_char import BaseChar, PerformResult, SkillCastResult, SwitchPriority
from src.char.roles import RoleAssault, team_setup_tier
from src.combat.combat_events import AxisRule
from src.image.xiaoyu_fan import FanReading, read_xiaoyu_fan

if TYPE_CHECKING:
    from src.combat.combat import Combat
    from src.combat.combat_events import CombatEvent


class TushanXiaoyu(RoleAssault):
    display_name = "涂山小玉"
    defer_opening = True
    BOND_DURATION = 10.0
    CHARGE_DURATION = 22.0
    BURST_WINDOW = 6.0
    MAX_HANDOFF_WAIT = 3.0
    # 先匹配具名配队，其次按小玉队友的职业和当前战况铺场。
    TEAM_ORDERS = (
        ("Metsa", "Maple"),
        ("Maple", "Lily"),
        ("Maple", "Starborn"),
    )

    def get_switch_priority(self, current_char: BaseChar | None = None) -> int:
        """队友各完成一次行动后轮到小玉，下一轮从她这次行动结束重新计起。"""
        return (SwitchPriority.HIGH if self.combat.allies_acted_since(self, self.last_perform_end)
                else SwitchPriority.LOW)

    def get_axis_rules(self) -> tuple[AxisRule, ...]:
        """通过现有事件接口衔接队友铺场、首领破刃和小玉退场。"""
        handoff = partial(self._request_handoff, order=self._team_order())
        return (
            AxisRule(
                name="xiaoyu.on_boss_break",
                event="boss.broken",
                target=self,
                condition=lambda combat, _ev: not combat.on_switch_cooldown(self),
                priority=25,
            ),
            AxisRule(
                name="xiaoyu.team_handoff",
                event="*",
                condition=lambda _combat, ev: ev.source_index != self.index and ev.name in (
                    "role.endow_ready", "role.amplify_ready", "role.break_done", "role.dps_done", "xiaoyu.support_done",
                ),
                action=handoff,
                switch=False,
            ),
            AxisRule(
                name="xiaoyu.default_bond_end",
                event="xiaoyu.bond_ended",
                source_index=self.index,
                action=handoff,
                switch=False,
                stay=True,
            ),
            AxisRule(
                name="xiaoyu.charge_fallback",
                event="xiaoyu.charge_expired",
                source_index=self.index,
                action=handoff,
                switch=False,
                stay=True,
            ),
        )

    def _team_order(self) -> tuple[str, ...]:
        teammates = {ally.char_name for ally in self.combat.chars if ally is not self}
        return next((order for order in self.TEAM_ORDERS if teammates == set(order)), ())

    def team_action_for(self, current: BaseChar) -> Callable[[], PerformResult] | None:
        if current.char_name in self._team_order():
            return partial(self._support_turn, current)
        return None

    def _support_turn(self, char: BaseChar) -> PerformResult:
        if not char.wait_action():
            return PerformResult.RETRY

        name = char.char_name
        if name == "Maple":
            if char.cast_skill("r"):
                self.timers.set(("team", "amplify_buff"), 10.0)
            elif not char.hold_attack(0.75, settle=0.25):
                return self._complete_support_turn(char, interrupted_hold=True)
            char.cast_skill_once("q")
            first_e = char.cast_skill_once("e")
            if first_e is SkillCastResult.CONFIRMED:
                self.timers.set(("team", "amplify_buff"), 10.0)
            if first_e.sent:
                char.cast_skill_once("e")
        elif name == "Metsa":
            if char.cast_skill("r"):
                self.timers.set(("team", "endow_buff"), 12.0)
            char.cast_skill_once("q")
            char.cast_skill_once("e")
            if not char.hold_attack(0.65, settle=0.35):
                return self._complete_support_turn(char, interrupted_hold=True)
        elif name == "Lily":
            char.cast_skill_once("e")
            if self.state.element_marks["wind"] < 4:
                char.cast_skill_once("r")
            if self.state.element_marks["wind"] < 4:
                char.cast_skill_once("q")
        elif not self._has_burst_marks():
            # 星临者复制最后获得的元素，按实际印记变化判断是否继续投入 R。
            char.cast_skill_once("q")
            before = self.state.element_marks.copy()
            char.cast_skill_once("e")
            if any(before[element] < 3 and self.state.element_marks[element] > before[element]
                   for element in ("wind", "light")) and not self._has_burst_marks():
                char.cast_skill_once("r")

        return self._complete_support_turn(char)

    def _complete_support_turn(self, char: BaseChar, *, interrupted_hold: bool = False) -> PerformResult:
        if (
            interrupted_hold
            and self.state.active
            and char.is_current_char
            and self.state.pending_preempt is None
            and not char.normal_attack(interval=0)
        ):
            return PerformResult.RETRY
        if (not self.state.active or not self.state.hud_visible or not char.is_current_char
                or self.state.pending_preempt is not None):
            return PerformResult.RETRY
        char.emit("xiaoyu.support_done")
        return PerformResult.COMPLETE

    def _select_handoff_target(self, current: BaseChar, order: tuple[str, ...]) -> BaseChar | None:
        eligible = [ally for ally in self.combat.chars if ally is not current and not self.combat.on_switch_cooldown(ally)]
        ordered = sorted((ally for ally in eligible if ally is not self),
                         key=lambda ally: self._teammate_order(ally, order))
        ready = [ally for ally in ordered if not self.combat.skill_cooldown_blocks_turn(ally)]
        unplayed = [ally for ally in ready if ally.last_perform_end <= self.last_perform_end]
        if self in eligible and (self.state.boss.broken or not unplayed):
            return self
        return next(iter(unplayed or ready), None)

    def _request_handoff(self, combat: "Combat", event: "CombatEvent", *, order: tuple[str, ...]) -> None:
        current = combat.get_current_char()
        if current is None or event.source_index != current.index:
            return
        target = self._select_handoff_target(current, order)
        if target is not None:
            combat.request_preempt(target, reason=f"event:{event.name}", priority=9)

    def _wait_handoff_ready(self) -> bool:
        """若暂无可接棒队友但很快有人转好冷却，短暂等待并穿插普攻后再交棒。"""
        order = self._team_order()
        if self._select_handoff_target(self, order) is not None:
            return True
        waits = []
        for ally in self.combat.chars:
            if ally is self:
                continue
            skill_rem = self.timers.remaining(("skill_cd", ally.index, "e"))
            switch_rem = self.combat.switch_cd if self.combat.on_switch_cooldown(ally) else 0.0
            wait_for = max(skill_rem, switch_rem)
            if 0.0 < wait_for <= self.MAX_HANDOFF_WAIT:
                waits.append(wait_for)
        if not waits:
            return True
        attack_at = self.clock.now
        for _ in self.action_frames(min(min(waits) + 0.25, self.MAX_HANDOFF_WAIT)):
            if self.state.boss.broken or self._select_handoff_target(self, order) is not None:
                return True
            if self.clock.now >= attack_at:
                self.normal_attack(interval=0)
                self.clock.advance(frozen=self.clock._frozen)
                attack_at = self.clock.now + 0.15
        return bool(self.state.active and self.is_current_char and self.state.pending_preempt is None)

    def _teammate_order(self, ally: BaseChar, order: tuple[str, ...]) -> tuple[int, float, int]:
        if ally.char_name in order:
            tier = order.index(ally.char_name)
        else:
            boss = self.state.boss
            tier = team_setup_tier(ally, unbroken_boss=boss.present and not boss.broken)
        return tier, ally.last_switch_in_time, ally.index

    def cast_rotation(self) -> bool:
        """紧急窗口可直接开大，其余开大时机由蓄缘循环决定。"""
        if self._burst_is_urgent() and not self.timers.is_active(("buff", self.index, "bond")):
            return self._confirm_burst()
        return False

    def do_perform(self) -> PerformResult | None:
        burst_key = ("buff", self.index, "burst_window")
        if self.cast_rotation():
            self._start_burst_window(burst_key)
        heavy_at = self.clock.now + 0.45
        attack_at = self.clock.now
        check_burst_at = self.clock.now
        prepared_burst = False
        used_q = False

        saw_bond = False
        for frame in self.action_frames(self.CHARGE_DURATION):
            fan = read_xiaoyu_fan(frame)
            # 星决技触发后，扇面刚亮起时也可能完全展开。自然蓄满要看到扇面合拢。
            burst_active = self.timers.is_active(burst_key)
            bonded = fan is not None and (fan.bonded or (burst_active and fan.lit))
            if bonded and saw_bond:
                if not self.timers.is_active(("buff", self.index, "bond")):
                    self.emit("xiaoyu.bond_started", duration=self.BOND_DURATION * fan.angle / 60)
                return self._finish_bond(fan, burst_key, allow_refresh=not burst_active)
            saw_bond = bonded
            if bonded:
                continue

            r_ready = not burst_active and self.clock.now >= check_burst_at and self.skill_ready("r", frame=frame)
            urgent = self._burst_is_urgent()
            if (not burst_active and not used_q and not (r_ready and urgent)
                    and (not r_ready or not self._has_burst_marks()) and self.skill_ready("q", frame=frame)):
                used_q = True
                self.cast_skill("q")
                continue

            if r_ready and (urgent or prepared_burst or (fan is not None and fan.lit)):
                if self._confirm_burst():
                    self._start_burst_window(burst_key)
                check_burst_at = self.clock.now + 2.0
                continue

            if self.clock.now >= attack_at:
                if not burst_active and self.clock.now >= heavy_at:
                    prepared_burst = True
                    if self.hold_attack(0.65):
                        self.emit("xiaoyu.heavy_done")
                    heavy_at = self.clock.now + 1.6
                else:
                    self.normal_attack(interval=0)
                self.clock.advance(frozen=self.clock._frozen)
                attack_at = self.clock.now + 0.15

        if self.state.active and self.is_current_char and self.state.pending_preempt is None:
            if not self._wait_handoff_ready():
                return PerformResult.RETRY
            if self.state.active and self.is_current_char and self.state.pending_preempt is None:
                self.emit("xiaoyu.charge_expired")

    def _has_burst_marks(self) -> bool:
        return all(self.state.element_marks.get(element, 0) >= 3 for element in ("wind", "light"))

    def _burst_is_urgent(self) -> bool:
        return self.state.boss.broken or any(
            0 < self.timers.remaining(("team", buff)) <= 2.0
            for buff in ("amplify_buff", "endow_buff")
        )

    def _confirm_burst(self) -> bool:
        with self.uninterruptible(frame_action=False):
            return self.cast_skill("r")

    def _start_burst_window(self, burst_key: tuple[str, int, str]) -> None:
        self.timers.set(burst_key, self.BURST_WINDOW)
        self.emit("xiaoyu.burst_started", duration=self.BURST_WINDOW)
        self.normal_attack(interval=0)

    def _finish_bond(
        self, fan: FanReading, burst_key: tuple[str, int, str], *, allow_refresh: bool,
    ) -> PerformResult:
        """持续普攻至折扇复位，短暂遮挡时沿用最后一次可信的开度。"""
        bond_key = ("buff", self.index, "bond")
        obscured_key = ("buff", self.index, "bond_obscured")
        self.timers.set(obscured_key, self.BOND_DURATION)
        self.timers.set_until(bond_key, self.clock.now + self.BOND_DURATION * fan.angle / 60)
        unreadable_deadline = self.task.active_time() + self.BOND_DURATION
        max_bond_deadline = self.task.active_time() + self.BOND_DURATION * 1.5
        attack_at = self.clock.now
        used_e = False
        empty_frames = 0
        # 结缘按战斗时钟推进。HUD 隐藏期间不消耗结缘时间。
        for frame in self.action_frames(inf):
            if self.task.active_time() >= max_bond_deadline:
                break
            fan = read_xiaoyu_fan(frame)
            if fan is not None and (fan.bonded or (self.timers.is_active(burst_key) and fan.lit)):
                remaining = self.BOND_DURATION * fan.angle / 60
                self.timers.set_until(bond_key, self.clock.now + remaining)
                unreadable_deadline = self.task.active_time() + self.BOND_DURATION
                empty_frames = 0
                if (allow_refresh and remaining <= 2.0 and self.state.boss.broken
                        and self._has_burst_marks() and self.skill_ready("r", frame=frame)):
                    allow_refresh = False
                    if self._confirm_burst():
                        self._start_burst_window(burst_key)
                        self.timers.set(bond_key, self.BOND_DURATION)
                        self.timers.set(obscured_key, self.BOND_DURATION)
                        unreadable_deadline = self.task.active_time() + self.BOND_DURATION
                        max_bond_deadline = self.task.active_time() + self.BOND_DURATION * 1.5
                    continue
                if not used_e and remaining > 2.0 and self.skill_ready("e", frame=frame):
                    used_e = True
                    if self.cast_skill_once("e").sent:
                        self.normal_attack(interval=0)
                        attack_at = self.clock.now + 0.15
                    continue
            else:
                empty = fan is not None and not fan.lit and fan.angle >= 58
                empty_frames = empty_frames + 1 if empty else 0
                if (self.task.active_time() >= unreadable_deadline
                        or empty_frames >= 2
                        or (not self.timers.is_active(bond_key) and not self.timers.is_active(obscured_key))):
                    break

            if self.clock.now >= attack_at:
                self.normal_attack(interval=0)
                self.clock.advance(frozen=self.clock._frozen)
                attack_at = self.clock.now + 0.15
        else:
            return PerformResult.RETRY

        self.timers.cancel(bond_key)
        self.timers.cancel(obscured_key)
        if not self._wait_handoff_ready():
            return PerformResult.RETRY
        self.emit("xiaoyu.bond_ended")
        self.emit("role.dps_done")
        return PerformResult.COMPLETE
