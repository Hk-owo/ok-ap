"""重构前后的五套队伍轴与核心角色行为基线对照测试。"""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock, patch

from src.char.base_char import BaseChar
from src.combat.combat import Combat
from src.combat.combat_state import BossState, CombatState, SlotState
from src.combat.event_scheduler.actions import act_char, act_normal
from src.combat.event_scheduler.axes.morwyn_team import MorwynTeamAxis
from src.combat.event_scheduler.axes.peipei_team import PeipeiTeamAxis
from src.combat.event_scheduler.axes.registry import resolve_team_axes_with_report
from src.combat.event_scheduler.axes.ruby_team import RubyTeamAxis
from src.combat.event_scheduler.axes.shalle_team import ShalleTeamAxis
from src.combat.event_scheduler.axes.tushan_team import TushanXiaoyuTeamAxis
from src.combat.event_scheduler.chars.roles import RoleEndow
from src.combat.event_scheduler.chars.roster import resolve_behaviors
from src.combat.event_scheduler.chars.tushan_xiaoyu import TushanXiaoyuBehavior
from src.combat.event_scheduler.meta import META
from src.combat.event_scheduler.scheduler import EventScheduler
from src.combat.event_scheduler.vision.ruby_ammo import RUBY_AMMO_SNAPSHOT_KEY
from src.combat.event_scheduler.vision.xiaoyu_fan import XIAOYU_FAN_SNAPSHOT_KEY


class FiveTeamsBaselineTest(unittest.TestCase):
    def setup_team(self, *names: str):
        task = MagicMock()
        task.click.return_value = True
        c = Combat(task, meta=META)
        c.chars = [BaseChar(c, i, n) for i, n in enumerate(names)]
        c.state = CombatState(
            active=True,
            hud_visible=True,
            current_index=0,
            slots=tuple(SlotState() for _ in c.chars),
        )
        c.state.boss = BossState(present=True, broken=False)
        s = EventScheduler(c)
        c._scheduler = s
        s._opening = False
        task.active_time.side_effect = lambda: 1.0 + c.state.clock.now
        blocked: set[int] = set()

        def switch(target: BaseChar, *, post_action=None, abort_on_unexpected_switch=False) -> BaseChar:
            c.state.current_index = target.index
            if post_action:
                post_action(target)
            return target

        self.enterContext(patch.object(c, "switch_to", side_effect=switch))
        self.enterContext(patch.object(c, "on_switch_cooldown", side_effect=lambda char: char.index in blocked))
        s.reload_axis_rules()
        axis = s.axes.axes[0]
        self.c, self.s, self.axis, self.blocked = c, s, axis, blocked
        return c, s, axis

    def emit(self, index: int, event: str, ttl: float | None = 12.0) -> None:
        self.c.state.current_index = index
        payload = {"_ttl": ttl} if ttl is not None else {}
        self.c.emit(event, source=self.c.chars[index], **payload)
        self.s.process_events()

    def handoff(self, index: int, event: str, target: int) -> None:
        self.emit(index, event)
        self.assertTrue(self.s.apply_pending_switch(self.c.chars[index]), f"{event} -> {target}")
        self.assertEqual(self.c.state.current_index, target)

    def broken_handoff(self, current: int, target: int) -> None:
        self.c.state.current_index = current
        self.c.state.boss = BossState(present=True, broken=True)
        self.c.emit("boss.broken")
        self.s.process_events()
        self.assertTrue(self.s.apply_pending_switch(self.c.chars[current]), f"boss.broken -> {target}")
        self.assertEqual(self.c.state.current_index, target)

    # ---- 互斥优先级 ----

    def test_role_skills_check_readiness_at_execution(self) -> None:
        behavior = MagicMock()
        steps = (RoleEndow.plan_actions(behavior) or ())[:3]
        behavior.skill_ready.assert_not_called()
        self.assertEqual([step.key for step in steps], list("req"))
        behavior.skill_ready.side_effect = lambda key: key == "e"
        self.assertEqual(
            [step.condition(MagicMock(), behavior) for step in steps if step.condition], [False, True, False]
        )

    def test_support_cooldowns(self) -> None:
        for core, ally, namespace in (("Ruby", "Abby", "ruby_support"), ("Morwyn", "Mitty", "morwyn_wind")):
            with self.subTest(core=core):
                c, scheduler, axis = self.setup_team(core, ally, "LanXiangzi")
                char = c.chars[2]
                behavior = scheduler.behavior_for(char)
                with patch.object(behavior, "skill_ready", side_effect=lambda key: key != "e"):
                    steps = axis.plan_for(char)
                self.assertEqual([step.key for step in steps[:-1]], ["q", "r"])
                timers = c.state.timers
                self.assertEqual([timers.remaining(("char", 2, f"{namespace}_{k}_cd")) for k in "qer"], [8, 8, 20])
                self.assertFalse(axis._support_available(char, namespace))
                c.slot_state(char).burst_ready = True
                self.assertTrue(axis._support_available(char, namespace))

    def test_support_method_preserves_independent_timers(self) -> None:
        combat, scheduler, axis = self.setup_team("Peipei", "Pengpeng", "Cathbelle")
        combat.state.current_index = 1
        support = combat.chars[1]
        behavior = scheduler.behavior_for(support)
        steps = axis.plan_for(support)
        skills = [step for step in steps if step.key]
        self.assertEqual(
            [(step.key, bool(step.condition)) for step in skills], [("q", False), ("e", False), ("r", True)]
        )
        self.assertEqual(steps[-1].name, "finish_peipei_bp_pengpeng")
        with patch.object(behavior, "apply_effect") as apply:
            steps[-1].fn(combat, behavior)
        apply.assert_called_once()
        effect = apply.call_args.args[0]
        self.assertEqual(effect.events, (("peipei.pengpeng_done", 12.0), ("role.amplify_ready", 10.0)))
        self.assertEqual(effect.buff_timer, ("amplify_buff", 12.0))

    def test_exclusivity_priority(self) -> None:
        cases = [
            (("TushanXiaoyu", "Peipei", "Morwyn"), TushanXiaoyuTeamAxis),
            (("Peipei", "Morwyn", "Ruby"), PeipeiTeamAxis),
            (("Morwyn", "Ruby", "Shalle"), MorwynTeamAxis),
            (("Ruby", "Shalle", "MinamotoChiyo"), RubyTeamAxis),
            (("Shalle", "MinamotoChiyo", "Abby"), ShalleTeamAxis),
        ]
        for names, expected_cls in cases:
            with self.subTest(names=names):
                self.setup_team(*names)
                res = resolve_team_axes_with_report(self.c, resolve_behaviors(self.c))
                self.assertFalse(res.conflicts or res.load_errors)
                self.assertEqual(len(res.matched), 1)
                self.assertIsInstance(res.matched[0], expected_cls)

    # ---- 涂山小玉 ----

    def test_tushan_modes_openers_and_handoffs(self) -> None:
        cases = [
            ("Maple", "Metsa", "maple_metsa", 1, "tushan.maple_ready", "tushan.metsa_ready"),
            ("Maple", "Starborn", "maple_starborn", 1, "tushan.maple_ready", "tushan.starborn_ready"),
            ("Maple", "Lily", "maple_lily", 1, "tushan.maple_ready", "tushan.lily_ready"),
            ("Lily", "Starborn", "lily_starborn", 1, "tushan.lily_ready", "tushan.starborn_ready"),
        ]
        for a, b, mode, opener, ev1, ev2 in cases:
            with self.subTest(mode=mode):
                self.setup_team("TushanXiaoyu", a, b)
                self.assertIsInstance(self.axis, TushanXiaoyuTeamAxis)
                self.assertEqual(cast(TushanXiaoyuTeamAxis, self.axis)._resolve_mode(), mode)
                self.assertIs(self.axis.choose_opener(), self.c.chars[opener])
                self.assertEqual(self.s.behavior_for(self.c.chars[0]).MAX_FIELD_DURATION, 15.0)
                self.assertEqual(self.axis.max_field_duration_for(self.c.chars[0]), 24.0)
                self.assertIsNone(self.axis.max_field_duration_for(self.c.chars[1]))
                self.handoff(1, ev1, 2)
                self.handoff(2, ev2, 0)
                self.handoff(0, "tushan.bond_done", 1)

    def test_tushan_generic_relay_and_break(self) -> None:
        # 辅助 + 爆发：接力三连 sup -> TushanXiaoyu -> burst -> sup
        self.setup_team("TushanXiaoyu", "Anais", "Peipei")
        # 佩佩轴排除涂山小玉，此处由涂山小玉轴接管。
        self.assertIsInstance(self.axis, TushanXiaoyuTeamAxis)
        self.assertEqual(cast(TushanXiaoyuTeamAxis, self.axis)._resolve_mode(), "generic_roles")
        self.handoff(1, "role.endow_ready", 0)
        self.handoff(0, "tushan.bond_done", 2)
        self.handoff(2, "role.dps_done", 1)

        # 辅助 + 破盾
        self.setup_team("TushanXiaoyu", "Anais", "Abby")
        self.handoff(1, "role.endow_ready", 2)
        self.handoff(2, "role.break_done", 0)
        self.handoff(0, "tushan.bond_done", 1)
        self.c.state.boss = BossState(present=True, broken=True)
        self.handoff(1, "role.endow_ready", 0)

    # ---- 末音 ----

    def test_morwyn_mitty_starborn_quickswap(self) -> None:
        self.setup_team("Morwyn", "Mitty", "Starborn")
        self.assertIsInstance(self.axis, MorwynTeamAxis)
        self.assertIs(self.axis.choose_opener(), self.c.chars[1])

        # 完整小合轴：Mitty E -> Morwyn warmup -> Mitty setup -> Starborn setup -> Morwyn full burst -> Mitty
        self.handoff(1, "morwyn.qs_mitty_e", 0)
        self.assertEqual(self.axis._phase, "morwyn_warmup")
        self.handoff(0, "morwyn.warmup_done", 1)
        self.assertEqual(self.axis._phase, "mitty_setup")

        self.c.emit("morwyn.qs_mitty_setup_done", source=self.c.chars[1], _ttl=10.0)
        self.handoff(1, "morwyn.mitty_ready", 2)
        self.assertEqual(self.axis._phase, "starborn_setup")

        self.c.state.clock.now += 1.0
        self.handoff(2, "morwyn.wind_ready", 0)
        self.assertEqual(self.axis._phase, "morwyn_burst")

        self.handoff(0, "morwyn.rotation_ended", 1)
        self.assertEqual(self.axis._phase, "idle")

        # 残缺铺场（无 qs_mitty_setup_done）-> morwyn_burst_partial
        self.axis._phase = "starborn_setup"
        self.handoff(2, "morwyn.wind_ready", 0)
        self.assertEqual(self.axis._phase, "morwyn_burst_partial")

        # Mitty 冷却时 warmup_done 备选切 Starborn
        self.axis._phase = "morwyn_warmup"
        self.blocked.add(1)
        self.handoff(0, "morwyn.warmup_done", 2)

    def test_morwyn_other_modes_and_generic_relay(self) -> None:
        self.setup_team("Morwyn", "Mitty", "Lily")
        self.assertIs(self.axis.choose_opener(), self.c.chars[1])
        self.handoff(1, "morwyn.mitty_ready", 2)
        self.handoff(2, "morwyn.wind_ready", 0)
        self.handoff(0, "morwyn.rotation_ended", 1)

        self.setup_team("Morwyn", "Mitty")
        self.handoff(1, "morwyn.mitty_ready", 0)
        self.handoff(0, "morwyn.rotation_ended", 1)

        # 通用轴：辅助 + 爆发 -> 接力三连
        self.setup_team("Morwyn", "Anais", "Shalle")
        self.handoff(1, "role.endow_ready", 0)
        self.handoff(0, "morwyn.rotation_ended", 2)
        self.handoff(2, "role.dps_done", 1)

    # ---- 佩佩 ----

    def test_peipei_modes_handoffs_and_on_field_break(self) -> None:
        for sup, brk, sup_ev, brk_ev in (
            ("Luruka", "Abby", "peipei.luruka_done", "peipei.abby_done"),
            ("Anais", "Nono", "peipei.anais_done", "peipei.breaker_done"),
            ("Pengpeng", "Cathbelle", "peipei.pengpeng_done", "peipei.breaker_done"),
        ):
            with self.subTest(sup=sup, brk=brk):
                self.setup_team("Peipei", sup, brk)
                self.assertIsInstance(self.axis, PeipeiTeamAxis)
                self.assertIs(self.axis.choose_opener(), self.c.chars[1])
                self.handoff(1, sup_ev, 2)
                self.handoff(2, brk_ev, 0)
                self.handoff(0, "peipei.rotation_ended", 1)

                # 破防跳过破盾位直切佩佩
                self.c.state.boss = BossState(present=True, broken=True)
                self.handoff(1, sup_ev, 0)
                # 辅助冷却时佩佩收尾备选切破盾位
                self.blocked.add(1)
                self.handoff(0, "peipei.rotation_ended", 2)

        # 在场破防变招
        self.setup_team("Peipei", "Luruka", "Abby")
        self.c.state.current_index = 0
        self.c.state.element_marks["earth"] = 2
        peipei_b = self.s.behavior_for(self.c.chars[0])
        self.s.enqueue_actions((peipei_b.plan_actions() or ())[3:], owner_index=0)
        self.c.task.executor.nullable_frame.return_value = object()
        with patch.object(peipei_b, "skill_ready", return_value=True):
            self.c.state.boss = BossState(present=True, broken=True)
            self.c.emit("boss.broken")
            self.s.process_events()
        self.assertEqual(self.s.next_action_name(), "peipei_r")

    def test_peipei_generic_alternate(self) -> None:
        self.setup_team("Peipei", "Anais", "Shalle")
        self.c.slot_state(self.c.chars[0]).last_perform_end = 1.0
        self.c.slot_state(self.c.chars[2]).last_perform_end = 5.0
        self.handoff(1, "role.endow_ready", 0)
        self.handoff(0, "peipei.rotation_ended", 1)
        self.c.slot_state(self.c.chars[0]).last_perform_end = 10.0
        self.handoff(1, "role.endow_ready", 2)
        self.handoff(2, "role.dps_done", 1)

    # ---- 红宝石 ----

    def test_ruby_modes_and_generic_relay(self) -> None:
        # break_team
        self.setup_team("Ruby", "Luruka", "Faridah")
        self.assertIsInstance(self.axis, RubyTeamAxis)
        self.assertIs(self.axis.choose_opener(), self.c.chars[1])
        self.handoff(1, "ruby.support_done", 2)
        self.handoff(2, "ruby.support_done", 0)
        self.handoff(0, "ruby.rotation_ended", 1)
        self.broken_handoff(2, 0)

        # fire_team
        self.setup_team("Ruby", "HanYouyou", "Starborn")
        self.assertIs(self.axis.choose_opener(), self.c.chars[1])
        self.handoff(1, "ruby.supplier_done", 2)
        self.handoff(2, "ruby.support_done", 0)
        self.handoff(0, "ruby.rotation_ended", 1)

        # generic_roles: 辅助 + 爆发 -> 接力三连
        self.setup_team("Ruby", "Anais", "Shalle")
        self.handoff(1, "role.endow_ready", 0)
        self.handoff(0, "ruby.rotation_ended", 2)
        self.handoff(2, "role.dps_done", 1)

    # ---- 夏儿 ----

    def test_shalle_abby_luruka_phases_and_break(self) -> None:
        self.setup_team("Shalle", "Abby", "Luruka")
        self.assertIsInstance(self.axis, ShalleTeamAxis)
        self.assertIs(self.axis.choose_opener(), self.c.chars[1])

        self.handoff(1, "shalle.abby_open_done", 2)
        self.assertEqual(self.axis._phase, "luruka_setup")
        self.handoff(2, "shalle.luruka_setup_done", 1)
        self.assertEqual(self.axis._phase, "abby_consume")
        self.handoff(1, "shalle.abby_consume_done", 0)
        self.assertEqual(self.axis._phase, "shalle_refill")
        self.handoff(0, "shalle.warmup_done", 2)
        self.assertEqual(self.axis._phase, "luruka_ult")
        self.handoff(2, "shalle.luruka_ult_done", 1)
        self.assertEqual(self.axis._phase, "abby_break")

        # 未破防切回 Luruka
        self.handoff(1, "shalle.abby_break_done", 2)
        self.assertEqual(self.axis._phase, "luruka_setup")

        # 破防切夏儿爆发
        self.c.state.boss = BossState(present=True, broken=True)
        self.handoff(1, "shalle.abby_break_done", 0)
        self.assertEqual(self.axis._phase, "shalle_burst")
        self.handoff(0, "shalle.rotation_ended", 1)
        self.assertEqual(self.axis._phase, "abby_open")

        # 在场暖机遇破防原地转爆发
        self.axis._phase = "shalle_refill"
        self.c.state.current_index = 0
        self.c.state.boss = BossState(present=True, broken=False)
        self.s.enqueue_actions(self.axis.plan_for(self.c.chars[0]) or (), owner_index=0)
        self.c.state.boss = BossState(present=True, broken=True)
        self.c.emit("boss.broken")
        self.s.process_events()
        self.assertEqual(self.axis._phase, "shalle_burst")
        self.assertEqual(self.s.next_action_name(), "shalle_al_burst_q")

    def test_shalle_abby_anais_and_generic_alternate(self) -> None:
        self.setup_team("Shalle", "Abby", "Anais")
        self.assertIs(self.axis.choose_opener(), self.c.chars[2])
        self.handoff(2, "shalle.anais_done", 1)
        self.handoff(1, "shalle.abby_done", 0)
        self.handoff(0, "shalle.rotation_ended", 2)

        self.setup_team("Shalle", "Anais", "MinamotoChiyo")
        self.c.slot_state(self.c.chars[0]).last_perform_end = 1.0
        self.c.slot_state(self.c.chars[2]).last_perform_end = 5.0
        self.handoff(1, "role.endow_ready", 0)
        self.handoff(0, "shalle.rotation_ended", 1)
        self.c.slot_state(self.c.chars[0]).last_perform_end = 10.0
        self.handoff(1, "role.endow_ready", 2)
        self.handoff(2, "role.dps_done", 1)

    # ---- 红宝石 & 涂山小玉持续续拍行为 ----

    def test_ruby_fire_tick_stops_on_empty_ammo(self) -> None:
        self.setup_team("Ruby", "Anais")
        ruby_b = self.s.behavior_for(self.c.chars[0])
        with patch.object(ruby_b.char, "wait_action", return_value=True):
            self.s.enqueue_actions(
                (
                    act_char(
                        "ruby_fire_tick",
                        duration=4.0,
                        stop_on_empty=True,
                        prioritize_burst=False,
                        on_fail="retry",
                        name="ruby_fire_tick",
                    ),
                    act_normal(name="stop"),
                ),
                owner_index=0,
            )
            for idx, ammo in enumerate((6, 4, 2, 0)):
                self.c.state.clock.now = idx * 0.25
                self.s.update_snapshot(RUBY_AMMO_SNAPSHOT_KEY, ammo)
                self.s.step()
            self.assertEqual(self.s.next_action_name(), "stop")
            self.assertEqual(cast(MagicMock, self.c.task.click).call_count, 3)

    def test_tushan_charge_and_bond_tick_with_fan_snapshots(self) -> None:
        self.setup_team("TushanXiaoyu", "Anais")
        xiaoyu_b = self.s.behavior_for(self.c.chars[0])
        with (
            patch.object(xiaoyu_b, "normal_attack", return_value=True) as mock_atk,
            patch.object(xiaoyu_b, "hold_attack", return_value=True),
            patch.object(xiaoyu_b, "skill_ready", return_value=False),
        ):
            # 充能：连续两帧 bonded 后结束并记录角度
            self.s.enqueue_actions(
                (act_char("xiaoyu_charge_tick", on_fail="retry", name="xiaoyu_charge_tick"), act_normal(name="stop")),
                owner_index=0,
            )
            for idx, (bonded, angle) in enumerate(((False, 20.0), (True, 45.0), (True, 42.0))):
                self.c.state.clock.now = idx * 0.2
                self.s.update_snapshot(XIAOYU_FAN_SNAPSHOT_KEY, SimpleNamespace(bonded=bonded, lit=bonded, angle=angle))
                self.s.step()
            self.assertEqual(self.s.next_action_name(), "stop")
            self.assertEqual(cast(TushanXiaoyuBehavior, xiaoyu_b)._bonded_angle, 42.0)

            # 结缘：超时后连续两帧空扇补一刀并结束
            self.s.clear_actions()
            self.s.enqueue_actions(
                (act_char("xiaoyu_bond_tick", on_fail="retry", name="xiaoyu_bond_tick"), act_normal(name="stop")),
                owner_index=0,
            )
            mock_atk.reset_mock()
            for t, (bonded, lit, angle) in (
                (0.5, (True, True, 30.0)),
                (7.0, (False, False, 60.0)),
                (7.2, (False, False, 60.0)),
            ):
                self.c.state.clock.now = t
                self.s.update_snapshot(XIAOYU_FAN_SNAPSHOT_KEY, SimpleNamespace(bonded=bonded, lit=lit, angle=angle))
                self.s.step()
            self.assertEqual(self.s.next_action_name(), "stop")
            self.assertGreaterEqual(mock_atk.call_count, 2)


if __name__ == "__main__":
    unittest.main()
