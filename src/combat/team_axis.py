from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from functools import partial
from typing import TYPE_CHECKING

from src.char.base_char import BaseChar, PerformResult, SkillCastResult
from src.char.luruka import Luruka
from src.char.nono import Nono
from src.char.roles import RoleBreak, team_setup_tier
from src.combat.combat_events import AxisRule, CombatEvent

if TYPE_CHECKING:
    from src.char.morwyn import Morwyn
    from src.char.peipei import Peipei
    from src.char.ruby import Ruby
    from src.char.tushan_xiaoyu import TushanXiaoyu
    from src.combat.combat import Combat


class TeamAxis(ABC):
    """基于当前实机队伍组合激活的队伍轴策略。"""

    priority: int = 0

    def __init__(self, combat: Combat) -> None:
        self.combat = combat

    @classmethod
    @abstractmethod
    def matches(cls, combat: Combat) -> bool:
        """当前队伍是否匹配该队伍轴。"""

    def choose_opener(self) -> BaseChar | None:
        """返回本队伍轴指定的首发角色，未指定则返回 None。"""
        return None

    def action_for(self, current: BaseChar) -> Callable[[], PerformResult | None] | None:
        """返回本队伍轴为当前出战角色指定的本轮动作，未覆盖则返回 None。"""
        return None

    def get_axis_rules(self) -> Sequence[AxisRule]:
        """返回本队伍轴附加或覆写的事件规则。"""
        return ()


class PeipeiTeamAxis(TeamAxis):
    """佩佩 + 璐璐卡 + 诺诺专属队伍轴。"""

    priority = 20
    SUPPORT_REFRESH_INTERVAL = 24.0

    @classmethod
    def matches(cls, combat: Combat) -> bool:
        return (
            len(combat.chars) == 3
            and combat.has_char("Peipei") is not None
            and combat.has_char(Luruka) is not None
            and combat.has_char(Nono) is not None
        )

    def _members(self) -> tuple[Peipei, Luruka, Nono]:
        peipei = self.combat.require_char("Peipei")
        support = self.combat.require_char(Luruka)
        breaker = self.combat.require_char(Nono)
        return peipei, support, breaker  # type: ignore[return-value]

    def choose_opener(self) -> BaseChar | None:
        _, support, _ = self._members()
        return support

    def action_for(self, current: BaseChar) -> Callable[[], PerformResult | None] | None:
        _, support, breaker = self._members()
        if current is support:
            return support.prepare_support_turn
        if current is breaker:
            return partial(self._nono_turn, breaker)
        return None

    def _nono_turn(self, nono: Nono) -> PerformResult:
        """优先用 E 派生蓄力重击，削韧一轮后交还佩佩。"""
        if nono.state.boss.present and not nono.state.boss.broken:
            if nono.cast_skill_once("e") is SkillCastResult.CONFIRMED:
                heavy = nono.normal_attack()
            else:
                heavy = nono._combo_attacks(nono.ATTACK_COUNT, nono.HEAVY_DOWN_TIME)
            if not heavy:
                return PerformResult.RETRY
            if nono.state.boss.present and not nono.state.boss.broken:
                nono.cast_skill_once("q")
            if nono.state.boss.present and not nono.state.boss.broken:
                nono.cast_skill_once("r")
        if not nono.state.active or not nono.is_current_char or nono.state.pending_preempt is not None:
            return PerformResult.RETRY
        nono.emit("role.break_done")
        return PerformResult.COMPLETE

    def get_axis_rules(self) -> tuple[AxisRule, ...]:
        peipei, support, breaker = self._members()

        def can_receive(combat: Combat, event: CombatEvent) -> bool:
            return (
                combat.state.current_index == event.source_index
                and not combat.on_switch_cooldown(peipei)
                and peipei.can_take_turn()
            )

        def can_handoff(combat: Combat, target: BaseChar) -> bool:
            boss = combat.state.boss
            return (
                combat.get_current_char() is peipei
                and combat.state.hud_visible
                and not boss.broken
                and not boss.can_break_shield
                and not combat.on_switch_cooldown(target)
            )

        def support_due(combat: Combat, _event: CombatEvent) -> bool:
            return (
                can_handoff(combat, support)
                and not combat.skill_cooldown_blocks_turn(support)
                and support.last_switch_time >= 0
                and combat.time_elapsed_accounting_for_freeze(support.last_switch_time)
                >= self.SUPPORT_REFRESH_INTERVAL
            )

        def breaker_needed(combat: Combat, _event: CombatEvent) -> bool:
            # A full Peipei turn left the boss unbroken. Give Nono one turn
            # per support cycle; avoid inferring the last stagger segment.
            return (
                can_handoff(combat, breaker)
                and combat.state.boss.present
                and support.last_switch_time >= 0
                and breaker.last_switch_in_time < support.last_switch_time
            )

        default_rotation = f"role.burst_done:{peipei.index}"
        return (
            AxisRule("*", name=f"peipei.role_handoff:{peipei.index}", enabled=False),
            AxisRule("role.dps_done", name=f"role.endow_refresh:{support.index}", enabled=False),
            AxisRule(
                "role.endow_ready",
                name="peipei.team.support_done",
                source_index=support.index,
                target=peipei,
                condition=can_receive,
                priority=12,
            ),
            AxisRule(
                "role.break_done",
                name="peipei.team.breaker_done",
                source_index=breaker.index,
                target=peipei,
                condition=can_receive,
                priority=12,
            ),
            AxisRule(
                "peipei.burst_ended",
                name="peipei.team.refresh_support",
                source_index=peipei.index,
                target=support,
                condition=support_due,
                priority=12,
            ),
            AxisRule(
                "peipei.burst_ended",
                name="peipei.team.request_breaker",
                source_index=peipei.index,
                target=breaker,
                condition=breaker_needed,
                priority=10,
            ),
            AxisRule("role.dps_done", name=default_rotation, source_index=peipei.index, switch=False, stay=True),
        )


class MorwynTeamAxis(TeamAxis):
    """末音风雷感电队伍轴。"""

    priority = 10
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

    @classmethod
    def matches(cls, combat: Combat) -> bool:
        return combat.has_char("Morwyn") is not None

    def _morwyn(self) -> Morwyn:
        return self.combat.require_char("Morwyn")  # type: ignore[return-value]

    def _team_order(self) -> tuple[str, ...]:
        morwyn = self._morwyn()
        teammates = {ally.char_name for ally in self.combat.chars if ally is not morwyn}
        return next((order for order in self.TEAM_ORDERS if teammates == set(order)), ())

    def choose_opener(self) -> BaseChar | None:
        order = self._team_order()
        return self.combat.has_char(order[0]) if order else None

    def action_for(self, current: BaseChar) -> Callable[[], PerformResult | None] | None:
        morwyn = self._morwyn()
        if current is morwyn:
            return partial(self._morwyn_turn, morwyn)
        if current.char_name in self._team_order():
            return partial(self._support_turn, current)
        return None

    def _morwyn_turn(self, morwyn: Morwyn) -> PerformResult | None:
        from src.char.morwyn import Morwyn

        if getattr(morwyn.do_perform, "__func__", None) is not Morwyn._DO_PERFORM:
            return morwyn.do_perform()
        result = morwyn.run_solo_rotation(emit_done=False)
        if result is PerformResult.RETRY:
            return result
        if (
            self.combat.state.active
            and morwyn.is_current_char
            and self.combat.state.pending_preempt is None
        ):
            order = self._team_order()
            if (
                self._handoff_target(morwyn, order) is None
                and any(self._skill_blocks_handoff(ally) for ally in self.combat.chars if ally is not morwyn)
            ):
                return PerformResult.RETRY
            morwyn.emit("morwyn.rotation_ended")
            morwyn.emit("role.dps_done")
        return result

    def _support_turn(self, char: BaseChar) -> PerformResult:
        if not char.wait_action():
            return PerformResult.RETRY

        handler = self._support_handler_for(char.char_name)
        if handler(char) is PerformResult.RETRY:
            return PerformResult.RETRY

        state = self.combat.state
        if (
            not state.active
            or not state.hud_visible
            or not char.is_current_char
            or state.pending_preempt is not None
        ):
            return PerformResult.RETRY
        order = self._team_order()
        target = self._handoff_target(char, order)
        if target is None or self.combat.on_switch_cooldown(target):
            # 接力目标暂不可用时留场，等技能或切人冷却刷新。
            for _ in char.action_frames(self.combat.switch_cd + 1):
                target = self._handoff_target(char, order)
                if target is not None and not self.combat.on_switch_cooldown(target):
                    break
            else:
                return PerformResult.RETRY
        char.emit("morwyn.support_done")
        return PerformResult.COMPLETE

    def _support_handler_for(self, name: str) -> Callable[[BaseChar], PerformResult | None]:
        if name == "Mitty":
            return self._mitty_support
        if name == "Starborn":
            return self._starborn_support
        if name in self.THUNDER_SUPPLIERS or name == "Faridah":
            return self._heavy_thunder_support
        return self._wind_support

    def _mitty_support(self, char: BaseChar) -> PerformResult | None:
        hold_time = getattr(char, "HOLD_ATTACK_TIME", None)
        settle_time = getattr(char, "HOLD_SETTLE_TIME", None)
        if hold_time is None or settle_time is None:
            return char.do_perform()
        marks = self.combat.state.element_marks
        if marks["lightning"] < 2:
            char.cast_skill_once("e")
            if not char.hold_attack(hold_time, settle=settle_time):
                return PerformResult.RETRY
            if self.combat.state.element_marks["lightning"] < 2:
                char.cast_skill_once("r")
            if self.combat.state.element_marks["lightning"] < 2:
                char.cast_skill_once("q")
        return None

    def _starborn_support(self, char: BaseChar) -> PerformResult | None:
        marks = self.combat.state.element_marks
        wind_before = marks["wind"]
        if wind_before < 2:
            char.cast_skill_once("q")
            char.cast_skill_once("e")
            if self.combat.state.element_marks["wind"] > wind_before:
                char.cast_skill_once("r")
        return None

    def _heavy_thunder_support(self, char: BaseChar) -> PerformResult | None:
        char.cast_skill_once("e")
        boss = self.combat.state.boss
        if boss.present and not boss.broken and not char.hold_attack(char.HEAVY_DOWN_TIME, settle=0.25):
            return PerformResult.RETRY
        return None

    def _wind_support(self, char: BaseChar) -> PerformResult | None:
        if self.combat.state.element_marks["wind"] < 2:
            char.cast_skill_once("e")
            if self.combat.state.element_marks["wind"] < 2:
                char.cast_skill_once("r")
        return None

    def get_axis_rules(self) -> tuple[AxisRule, ...]:
        morwyn = self._morwyn()
        handoff = partial(self._handoff, order=self._team_order())
        return (
            AxisRule("boss.broken", name=f"role.assault_on_break:{morwyn.index}", enabled=False),
            AxisRule("role.dps_done", name=f"role.assault_done:{morwyn.index}", enabled=False),
            AxisRule(
                name="morwyn.on_boss_break",
                event="boss.broken",
                target=morwyn,
                condition=lambda combat, _event: not combat.on_switch_cooldown(morwyn),
                priority=25,
            ),
            AxisRule(
                name="morwyn.team_handoff",
                event="*",
                condition=lambda _combat, event: event.source_index != morwyn.index and event.name in (
                    "mitty.marks_ready",
                    "role.endow_ready",
                    "role.amplify_ready",
                    "role.break_done",
                    "role.dps_done",
                    "morwyn.support_done",
                ),
                action=handoff,
                switch=False,
            ),
            AxisRule(
                name="morwyn.rotation_ended",
                event="morwyn.rotation_ended",
                source_index=morwyn.index,
                action=handoff,
                switch=False,
            ),
        )

    def _handoff(self, combat: Combat, event: CombatEvent, *, order: tuple[str, ...]) -> None:
        current = combat.get_current_char()
        if current is None or current.index != event.source_index or not combat.state.hud_visible:
            return
        target = self._handoff_target(current, order)
        if target is not None and not combat.on_switch_cooldown(target):
            combat.request_preempt(target, reason=f"event:{event.name}", priority=9)

    def _handoff_target(self, current: BaseChar, order: tuple[str, ...]) -> BaseChar | None:
        morwyn = self._morwyn()
        wait_for_target = bool(order) and current is not morwyn
        eligible = [
            ally for ally in self.combat.chars
            if ally is not current and (wait_for_target or not self.combat.on_switch_cooldown(ally))
        ]
        boss = self.combat.state.boss
        if boss.broken and morwyn in eligible:
            return morwyn
        ordered = sorted((ally for ally in eligible if ally is not morwyn), key=lambda ally: self._setup_order(ally, order))
        teammates = [ally for ally in ordered if not self._skill_blocks_handoff(ally)]
        unplayed = [ally for ally in teammates if ally.last_perform_end <= morwyn.last_perform_end]
        marks = self.combat.state.element_marks
        thunder, wind = marks["lightning"], marks["wind"]
        if (
            morwyn in eligible
            and not self._skill_blocks_handoff(morwyn)
            and ((thunder and (wind >= 2 or not boss.present)) or not unplayed)
        ):
            return morwyn
        return next(iter(unplayed if current is not morwyn else teammates), None)

    def _skill_blocks_handoff(self, ally: BaseChar) -> bool:
        name = ally.char_name
        boss = self.combat.state.boss
        if name == "Mitty" or (name in ("Cathbelle", "Faridah") and boss.present and not boss.broken):
            # 米蒂可以蓄力补雷，击破位可以重击削架势。
            return False
        return self.combat.skill_cooldown_blocks_turn(
            ally, allow_burst=name not in ("Starborn", "Cathbelle", "Faridah"),
        )

    def _setup_order(self, ally: BaseChar, order: tuple[str, ...]) -> tuple[int, float, int]:
        boss = self.combat.state.boss
        marks = self.combat.state.element_marks
        if ally.char_name in order:
            tier = order.index(ally.char_name)
        elif not marks["lightning"] and ally.char_name in self.THUNDER_SUPPLIERS:
            tier = -2
        elif boss.present and marks["wind"] < 2 and ally.char_name in self.WIND_SUPPLIERS:
            tier = -1
        else:
            tier = team_setup_tier(ally, unbroken_boss=boss.present and not boss.broken)
        return tier, ally.last_switch_in_time, ally.index


class TushanXiaoyuTeamAxis(TeamAxis):
    """涂山小玉队伍轴。"""

    priority = 10
    MAX_HANDOFF_WAIT = 3.0
    # 先匹配具名配队，其次按小玉队友的职业和当前战况铺场。
    TEAM_ORDERS = (
        ("Metsa", "Maple"),
        ("Maple", "Lily"),
        ("Maple", "Starborn"),
    )

    @classmethod
    def matches(cls, combat: Combat) -> bool:
        return combat.has_char("TushanXiaoyu") is not None

    def _xiaoyu(self) -> TushanXiaoyu:
        return self.combat.require_char("TushanXiaoyu")  # type: ignore[return-value]

    def _team_order(self) -> tuple[str, ...]:
        xiaoyu = self._xiaoyu()
        teammates = {ally.char_name for ally in self.combat.chars if ally is not xiaoyu}
        return next((order for order in self.TEAM_ORDERS if teammates == set(order)), ())

    def action_for(self, current: BaseChar) -> Callable[[], PerformResult | None] | None:
        xiaoyu = self._xiaoyu()
        if current is xiaoyu:
            return partial(self._xiaoyu_turn, xiaoyu)
        if current.char_name in self._team_order():
            return partial(self._support_turn, current)
        return None

    def _xiaoyu_turn(self, xiaoyu: TushanXiaoyu) -> PerformResult | None:
        from src.char.tushan_xiaoyu import TushanXiaoyu

        if getattr(xiaoyu.do_perform, "__func__", None) is not TushanXiaoyu._DO_PERFORM:
            return xiaoyu.do_perform()
        return xiaoyu.run_solo_rotation(wait_handoff=lambda: self._wait_handoff_ready(xiaoyu))

    def _support_turn(self, char: BaseChar) -> PerformResult:
        if not char.wait_action():
            return PerformResult.RETRY

        handler = self._support_handler_for(char.char_name)
        interrupted_hold = handler(char)
        return self._complete_support_turn(char, interrupted_hold=bool(interrupted_hold))

    def _support_handler_for(self, name: str) -> Callable[[BaseChar], bool]:
        if name == "Maple":
            return self._maple_support
        if name == "Metsa":
            return self._metsa_support
        if name == "Lily":
            return self._lily_support
        return self._default_support

    def _maple_support(self, char: BaseChar) -> bool:
        if char.cast_skill("r"):
            self.combat.state.timers.set(("team", "amplify_buff"), 10.0)
        elif not char.hold_attack(0.75, settle=0.25):
            return True
        char.cast_skill_once("q")
        first_e = char.cast_skill_once("e")
        if first_e is SkillCastResult.CONFIRMED:
            self.combat.state.timers.set(("team", "amplify_buff"), 10.0)
        if first_e.sent:
            char.cast_skill_once("e")
        return False

    def _metsa_support(self, char: BaseChar) -> bool:
        if char.cast_skill("r"):
            self.combat.state.timers.set(("team", "endow_buff"), 12.0)
        char.cast_skill_once("q")
        char.cast_skill_once("e")
        return not char.hold_attack(0.65, settle=0.35)

    def _lily_support(self, char: BaseChar) -> bool:
        char.cast_skill_once("e")
        if self.combat.state.element_marks["wind"] < 4:
            char.cast_skill_once("r")
        if self.combat.state.element_marks["wind"] < 4:
            char.cast_skill_once("q")
        return False

    def _has_xiaoyu_burst_marks(self) -> bool:
        return all(self.combat.state.element_marks.get(element, 0) >= 3 for element in ("wind", "light"))

    def _default_support(self, char: BaseChar) -> bool:
        if not self._has_xiaoyu_burst_marks():
            # 星临者复制最后获得的元素，按实际印记变化判断是否继续投入 R。
            char.cast_skill_once("q")
            before = self.combat.state.element_marks.copy()
            char.cast_skill_once("e")
            if (
                any(
                    before[element] < 3 and self.combat.state.element_marks[element] > before[element]
                    for element in ("wind", "light")
                )
                and not self._has_xiaoyu_burst_marks()
            ):
                char.cast_skill_once("r")
        return False

    def _complete_support_turn(self, char: BaseChar, *, interrupted_hold: bool = False) -> PerformResult:
        state = self.combat.state
        if (
            interrupted_hold
            and state.active
            and char.is_current_char
            and state.pending_preempt is None
            and not char.normal_attack(interval=0)
        ):
            return PerformResult.RETRY
        if not state.active or not state.hud_visible or not char.is_current_char or state.pending_preempt is not None:
            return PerformResult.RETRY
        char.emit("xiaoyu.support_done")
        return PerformResult.COMPLETE

    def get_axis_rules(self) -> tuple[AxisRule, ...]:
        xiaoyu = self._xiaoyu()
        handoff = partial(self._request_handoff, order=self._team_order())
        return (
            AxisRule("boss.broken", name=f"role.assault_on_break:{xiaoyu.index}", enabled=False),
            AxisRule("role.dps_done", name=f"role.assault_done:{xiaoyu.index}", enabled=False),
            AxisRule(
                name="xiaoyu.on_boss_break",
                event="boss.broken",
                target=xiaoyu,
                condition=lambda combat, _ev: not combat.on_switch_cooldown(xiaoyu),
                priority=25,
            ),
            AxisRule(
                name="xiaoyu.team_handoff",
                event="*",
                condition=lambda _combat, ev: ev.source_index != xiaoyu.index and ev.name in (
                    "role.endow_ready",
                    "role.amplify_ready",
                    "role.break_done",
                    "role.dps_done",
                    "xiaoyu.support_done",
                ),
                action=handoff,
                switch=False,
            ),
            AxisRule(
                name="xiaoyu.default_bond_end",
                event="xiaoyu.bond_ended",
                source_index=xiaoyu.index,
                action=handoff,
                switch=False,
                stay=True,
            ),
            AxisRule(
                name="xiaoyu.charge_fallback",
                event="xiaoyu.charge_expired",
                source_index=xiaoyu.index,
                action=handoff,
                switch=False,
                stay=True,
            ),
        )

    def _select_handoff_target(self, current: BaseChar, order: tuple[str, ...]) -> BaseChar | None:
        xiaoyu = self._xiaoyu()
        eligible = [
            ally for ally in self.combat.chars
            if ally is not current and not self.combat.on_switch_cooldown(ally)
        ]
        ordered = sorted((ally for ally in eligible if ally is not xiaoyu), key=lambda ally: self._teammate_order(ally, order))
        ready = [ally for ally in ordered if not self.combat.skill_cooldown_blocks_turn(ally)]
        unplayed = [ally for ally in ready if ally.last_perform_end <= xiaoyu.last_perform_end]
        if xiaoyu in eligible and (self.combat.state.boss.broken or not unplayed):
            return xiaoyu
        return next(iter(unplayed or ready), None)

    def _request_handoff(self, combat: Combat, event: CombatEvent, *, order: tuple[str, ...]) -> None:
        current = combat.get_current_char()
        if current is None or event.source_index != current.index:
            return
        target = self._select_handoff_target(current, order)
        if target is not None:
            combat.request_preempt(target, reason=f"event:{event.name}", priority=9)

    def _wait_handoff_ready(self, xiaoyu: TushanXiaoyu) -> bool:
        """若暂无可接棒队友但很快有人转好冷却，短暂等待并穿插普攻后再交棒。"""
        order = self._team_order()
        if self._select_handoff_target(xiaoyu, order) is not None:
            return True
        waits = []
        for ally in self.combat.chars:
            if ally is xiaoyu:
                continue
            skill_rem = self.combat.state.timers.remaining(("skill_cd", ally.index, "e"))
            switch_rem = self.combat.switch_cd if self.combat.on_switch_cooldown(ally) else 0.0
            wait_for = max(skill_rem, switch_rem)
            if 0.0 < wait_for <= self.MAX_HANDOFF_WAIT:
                waits.append(wait_for)
        if not waits:
            return True
        clock = self.combat.state.clock
        attack_at = clock.now
        for _ in xiaoyu.action_frames(min(min(waits) + 0.25, self.MAX_HANDOFF_WAIT)):
            if self.combat.state.boss.broken or self._select_handoff_target(xiaoyu, order) is not None:
                return True
            if clock.now >= attack_at:
                xiaoyu.normal_attack(interval=0)
                clock.advance(frozen=clock._frozen)
                attack_at = clock.now + 0.15
        state = self.combat.state
        return bool(state.active and xiaoyu.is_current_char and state.pending_preempt is None)

    def _teammate_order(self, ally: BaseChar, order: tuple[str, ...]) -> tuple[int, float, int]:
        if ally.char_name in order:
            tier = order.index(ally.char_name)
        else:
            boss = self.combat.state.boss
            tier = team_setup_tier(ally, unbroken_boss=boss.present and not boss.broken)
        return tier, ally.last_switch_in_time, ally.index


class RubyTeamAxis(TeamAxis):
    """红宝石火/破韧队伍轴。"""

    priority = 0
    FIRE_SUPPLIERS = ("HanYouyou", "Terara")
    BREAKERS = ("Faridah", "Cathbelle", "Abby")
    BREAK_SUPPORTS = ("Luruka", "Starborn", "LanXiangzi", "Pengpeng", "Anais")
    SHORT_SUPPORTS = (*FIRE_SUPPLIERS, "Starborn", "Anais", "LanXiangzi", "Faridah")
    E_DEPENDENT_SUPPORTS = (*FIRE_SUPPLIERS, "Starborn", "Faridah")
    BURST_ALTERNATIVES = ("HanYouyou", "Starborn", "Faridah")
    MAX_SUPPORT_COOLDOWN = 60

    @classmethod
    def matches(cls, combat: Combat) -> bool:
        return (
            combat.has_char("Ruby") is not None
            and not any(combat.has_char(name) is not None for name in ("Morwyn", "TushanXiaoyu", "Peipei"))
        )

    def _ruby(self) -> Ruby:
        return self.combat.require_char("Ruby")  # type: ignore[return-value]

    def _team_order(self) -> tuple[BaseChar, ...]:
        ruby = self._ruby()
        allies = [ally for ally in self.combat.chars if ally is not ruby]
        teammates = {ally.char_name: ally for ally in allies}
        if len(teammates) == 2:
            for name in self.BREAKERS:
                if name in teammates:
                    for support in self.BREAK_SUPPORTS:
                        if support in teammates:
                            return teammates[support], teammates[name]
            for name in self.FIRE_SUPPLIERS:
                if name in teammates:
                    for support in ("Starborn", "Anais"):
                        if support in teammates:
                            return teammates[name], teammates[support]

        return tuple(
            sorted(
                allies,
                key=lambda ally: (
                    isinstance(ally, RoleBreak),
                    team_setup_tier(ally, unbroken_boss=False),
                    ally.index,
                ),
            )
        )

    def choose_opener(self) -> BaseChar | None:
        order = self._team_order()
        return order[0] if order else None

    def action_for(self, current: BaseChar) -> Callable[[], PerformResult | None] | None:
        ruby = self._ruby()
        if current is ruby:
            return partial(self._ruby_turn, ruby)
        if current not in self._team_order():
            return None
        if current.char_name in self.SHORT_SUPPORTS:
            return partial(self._support_turn, current)
        action = current.prepare_support_turn if isinstance(current, Luruka) else current.do_perform
        return partial(self._complete_support_turn, current, action)

    def _ruby_turn(self, ruby: Ruby) -> PerformResult | None:
        from src.char.ruby import Ruby

        if getattr(ruby.do_perform, "__func__", None) is not Ruby._DO_PERFORM:
            return ruby.do_perform()
        result, burst_cast = ruby.run_solo_rotation()
        if result is PerformResult.RETRY:
            return result
        if not ruby.wait_action() or not self._wait_handoff(ruby, allow_burst_interrupt=not burst_cast):
            return PerformResult.RETRY
        ruby.emit("ruby.rotation_ended")
        ruby.emit("role.dps_done")
        return PerformResult.COMPLETE

    def _complete_support_turn(
        self, char: BaseChar, action: Callable[[], PerformResult | None],
    ) -> PerformResult | None:
        result = action()
        state = self.combat.state
        if (
            result is not PerformResult.RETRY
            and state.active
            and char.is_current_char
            and state.pending_preempt is None
        ):
            return self._finish_support_turn(char)
        return result

    def _support_turn(self, char: BaseChar) -> PerformResult:
        if not char.wait_action():
            return PerformResult.RETRY
        char.cast_skill_once("q")
        if char.char_name == "Faridah":
            char.cast_skill_once("r")
            # 战技后的追击窗口允许直接连点。
            if char.cast_skill_once("e").sent and not char.normal_attack(4, interval=0.2):
                return PerformResult.RETRY
        else:
            char.cast_skill_once("e")
            # 忒拉拉的星决最多会吃两枚火印，先留给红宝石续弹。
            if char.char_name != "Terara" or self.combat.state.element_marks["fire"] >= 4:
                char.cast_skill_once("r")
        if not char.wait_action():
            return PerformResult.RETRY
        return self._finish_support_turn(char)

    def _finish_support_turn(self, char: BaseChar) -> PerformResult:
        if not self._wait_handoff(char):
            return PerformResult.RETRY
        char.emit("ruby.support_done")
        return PerformResult.COMPLETE

    def get_axis_rules(self) -> Sequence[AxisRule]:
        ruby = self._ruby()
        order = self._team_order()
        rotation_ended = AxisRule(
            name=f"ruby.rotation_ended:{ruby.index}",
            event="ruby.rotation_ended",
            source_index=ruby.index,
            action=partial(self._handoff, order=order) if order else None,
            switch=not order,
            stay=bool(order),
        )
        if not order:
            return (rotation_ended,)
        return (
            AxisRule("boss.broken", name=f"role.assault_on_break:{ruby.index}", enabled=False),
            AxisRule("role.dps_done", name=f"role.assault_done:{ruby.index}", enabled=False),
            AxisRule(
                name="ruby.on_boss_break",
                event="boss.broken",
                target=ruby,
                condition=lambda combat, _event: not combat.on_switch_cooldown(ruby),
                priority=25,
            ),
            AxisRule(
                name="ruby.team_handoff",
                event="*",
                condition=lambda _combat, event: event.name == "ruby.support_done",
                action=partial(self._handoff, order=order),
                switch=False,
                stay=True,
            ),
            # 这些职业交棒由红宝石的就绪检查统一处理。
            *(
                AxisRule(rule.event, name=rule.name, enabled=False)
                for ally in order
                for rule in ally.get_axis_rules()
                if rule.name
                and rule.switch
                and rule.event in (
                    "role.dps_done",
                    "role.endow_ready",
                    "role.amplify_ready",
                    "role.break_done",
                    "mitty.marks_ready",
                )
            ),
            rotation_ended,
        )

    def _handoff(self, combat: Combat, event: CombatEvent, *, order: tuple[BaseChar, ...]) -> None:
        current = combat.get_current_char()
        if current is None or current.index != event.source_index or not combat.state.hud_visible:
            return
        target = self._handoff_target(current, order)
        if target is not None and not combat.on_switch_cooldown(target):
            combat.request_preempt(target, reason=f"event:{event.name}", priority=9)

    def _handoff_target(self, current: BaseChar, order: tuple[BaseChar, ...]) -> BaseChar | None:
        ruby = self._ruby()
        cycle = (*order, ruby)
        if current not in cycle:
            return None
        if self.combat.state.boss.broken and current is not ruby and not self.combat.on_switch_cooldown(ruby):
            return ruby
        index = cycle.index(current)
        candidates = (*cycle[index + 1:], *cycle[:index])
        return next(
            (
                ally
                for ally in candidates
                if ally.char_name not in self.E_DEPENDENT_SUPPORTS
                or not self.combat.skill_cooldown_blocks_turn(
                    ally, allow_burst=ally.char_name in self.BURST_ALTERNATIVES,
                )
            ),
            None,
        )

    def _wait_handoff(self, current: BaseChar, *, allow_burst_interrupt: bool = True) -> bool:
        ruby = self._ruby()
        if allow_burst_interrupt and current is ruby and self.combat.state.boss.broken and ruby.skill_ready("r"):
            return False
        order = self._team_order()
        target = self._handoff_target(current, order)
        if not order or (target is not None and not self.combat.on_switch_cooldown(target)):
            return True
        timeout = max(self.MAX_SUPPORT_COOLDOWN, self.combat.switch_cd) + 1
        for frame in current.action_frames(timeout):
            if (
                allow_burst_interrupt
                and current is ruby
                and self.combat.state.boss.broken
                and ruby.skill_ready("r", frame=frame)
            ):
                return False
            target = self._handoff_target(current, order)
            if target is not None and not self.combat.on_switch_cooldown(target):
                return True
        return False


BUILTIN_TEAM_AXES: tuple[type[TeamAxis], ...] = (
    PeipeiTeamAxis,
    MorwynTeamAxis,
    TushanXiaoyuTeamAxis,
    RubyTeamAxis,
)


def resolve_team_axes(combat: Combat) -> list[TeamAxis]:
    """根据当前实机队伍匹配内置队伍轴。"""
    matched = [axis_cls(combat) for axis_cls in BUILTIN_TEAM_AXES if axis_cls.matches(combat)]
    return sorted(matched, key=lambda axis: -axis.priority)
