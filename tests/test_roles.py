from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.char.abby import Abby
from src.char.anais import Anais
from src.char.base_char import PerformResult
from src.char.cathbelle import Cathbelle
from src.char.faridah import Faridah
from src.char.han_youyou import HanYouyou
from src.char.katalua import Katalua
from src.char.lan_xiangzi import LanXiangzi
from src.char.lily import Lily
from src.char.luruka import Luruka
from src.char.maple import Maple
from src.char.metsa import Metsa
from src.char.minamoto_chiyo import MinamotoChiyo
from src.char.mitty import Mitty
from src.char.morwyn import Morwyn
from src.char.nono import Nono
from src.char.peipei import Peipei
from src.char.pengpeng import Pengpeng
from src.char.roles import RoleAmplify, RoleAssault, RoleBreak, RoleBurst, RoleEndow
from src.char.ruby import Ruby
from src.char.shalle import Shalle
from src.char.starborn import Starborn
from src.char.symphoria import Symphoria
from src.char.terara import Terara
from src.char.tushan_xiaoyu import TushanXiaoyu
from src.combat import CharFactory, Combat, CombatScene, EventDrivenScheduler, TeamManager
from src.combat.team_manager import TeamSlot
from src.core.base_game_task import BaseGameTask
from src.image.combat_hud import BossState


class SynergyTestTask(BaseGameTask):
    def __init__(self) -> None:
        executor = SimpleNamespace(
            frame=object(),
            scene=CombatScene(),
            debug=False,
            interaction=Mock(),
            reset_scene=Mock(),
        )
        super().__init__(executor, SimpleNamespace(tr=str))
        self.now = 100.0
        self.hud = (True, 0, 3)
        self.battle_visible = True
        self.sent_keys: list[str] = []

    def active_time(self) -> float:
        return self.now

    def detect_in_combat(self) -> bool:
        return self.battle_visible

    def next_frame(self):
        self.now += 0.05
        if self.scene is not None:
            self.scene.reset()
        return self.frame

    def sleep(self, seconds: float) -> None:
        self.now += seconds
        for check in self._sleep_checks:
            check()

    def send_key(self, key: str, down_time: float = 0.02) -> None:
        self.sent_keys.append(key)
        if key in ("1", "2", "3"):
            self.hud = (True, int(key) - 1, self.hud[2])

    def click(self, *args, **kwargs) -> bool:
        return True


def make_synergy_combat(slots, *, meta=None):
    task = SynergyTestTask()
    manager = TeamManager()
    manager.team_state = lambda frame: task.hud
    manager.observe = Mock(return_value=slots)
    if meta is None:
        meta = {"scheduler": EventDrivenScheduler, "chars": (None, None, None)}
    return Combat(task, meta, team_manager=manager)


class TestRoleInheritanceAndSynergy(unittest.TestCase):
    def test_all_characters_inherit_expected_wiki_role(self):
        expected = {
            Abby: RoleBreak,
            Cathbelle: RoleBreak,
            Faridah: RoleBreak,
            Nono: RoleBreak,
            Anais: RoleEndow,
            Katalua: RoleEndow,
            Luruka: RoleEndow,
            Metsa: RoleEndow,
            HanYouyou: RoleAmplify,
            LanXiangzi: RoleAmplify,
            Lily: RoleAmplify,
            Pengpeng: RoleAmplify,
            Mitty: RoleAmplify,
            Maple: RoleAmplify,
            Starborn: RoleEndow,
            MinamotoChiyo: RoleBurst,
            Shalle: RoleBurst,
            Peipei: RoleBurst,
            Symphoria: RoleAssault,
            Terara: RoleAssault,
            Morwyn: RoleAssault,
            TushanXiaoyu: RoleAssault,
            Ruby: RoleAssault,
        }
        for char_cls, role_cls in expected.items():
            with self.subTest(char=char_cls.__name__):
                self.assertTrue(issubclass(char_cls, role_cls))

    def test_event_driven_role_chain_and_endow_refresh(self):
        combat = make_synergy_combat(
            (TeamSlot(char_name="Anais"), TeamSlot(char_name="Lily"), TeamSlot(char_name="Shalle"))
        )
        order: list[str] = []

        def fake_do_perform(self_char):
            order.append(type(self_char).__name__)
            if isinstance(self_char, RoleEndow):
                self_char.timers.set(("team", "endow_buff"), 12.0)
                self_char.emit("role.endow_ready")
            elif isinstance(self_char, RoleAmplify):
                self_char.timers.set(("team", "amplify_buff"), 10.0)
                self_char.emit("role.amplify_ready")
            elif isinstance(self_char, RoleBurst):
                if len(order) == 3:
                    # Simulate buff expiring while DPS was on field so Endow refreshes next
                    self_char.timers.cancel(("team", "endow_buff"))
                self_char.emit("role.dps_done")
                if len(order) >= 4:
                    self_char.task.battle_visible = False

        scheduler = EventDrivenScheduler(combat)
        with (
            patch.object(Anais, "do_perform", fake_do_perform),
            patch.object(Lily, "do_perform", fake_do_perform),
            patch.object(Shalle, "do_perform", fake_do_perform),
        ):
            self.assertTrue(combat.in_combat())
            combat.frame_action = scheduler._on_frame
            for _ in range(4):
                if combat.task.battle_visible:
                    combat.task.now += 1.5
                    scheduler.step()

        self.assertEqual(order, ["Anais", "Lily", "Shalle", "Anais"])

    def test_ordinary_rotation_skips_cooling_slots_and_stays_if_none_can_take_over(self):
        combat = make_synergy_combat(
            (TeamSlot(char_name="Abby"), TeamSlot(char_name="Anais"), TeamSlot(char_name="Starborn"))
        )
        self.assertTrue(combat.in_combat())
        current, anais, starborn = combat.chars
        scheduler = EventDrivenScheduler(combat)
        combat.state.timers.set(("skill_cd", anais.index, "e"), 2.0)
        self.assertIs(scheduler.choose_switch_target(current), starborn)

        combat.slot_state(anais).burst_ready = True
        self.assertIs(scheduler.choose_switch_target(current), anais)
        combat.slot_state(anais).burst_ready = False
        combat.state.timers.set(("skill_cd", starborn.index, "e"), 10.0)
        self.assertIsNone(scheduler.choose_switch_target(current))
        with patch.object(current, "perform"), patch.object(combat, "switch_to") as switch_to:
            scheduler.step()
        switch_to.assert_not_called()

        combat.task.now += 2.1
        combat.update_state()
        self.assertIs(scheduler.choose_switch_target(current), anais)

    def test_ordinary_rotation_skips_cooling_support_after_first_setup(self):
        combat = make_synergy_combat(
            (TeamSlot(char_name="HanYouyou"), TeamSlot(char_name="Anais"), TeamSlot(char_name="Shalle"))
        )
        self.assertTrue(combat.in_combat())
        current, support, burst = combat.chars
        scheduler = EventDrivenScheduler(combat)
        combat.state.timers.set(("skill_cd", support.index, "e"), 10.0)
        self.assertIsNone(scheduler.choose_switch_target(current))

        combat.slot_state(support).last_perform_end = combat.task.active_time() - 1
        self.assertIs(scheduler.choose_switch_target(current), burst)

    def test_refresh_handoff_uses_ready_amplify_when_endow_skill_is_on_cooldown(self):
        combat = make_synergy_combat(
            (TeamSlot(char_name="Shalle"), TeamSlot(char_name="Anais"), TeamSlot(char_name="Lily"))
        )
        self.assertTrue(combat.in_combat())
        dps, anais, lily = combat.chars
        scheduler = EventDrivenScheduler(combat)
        combat.state.timers.set(("skill_cd", anais.index, "e"), 10.0)

        dps.emit("role.dps_done")
        scheduler.process_events()
        self.assertIs(combat.consume_preempt().target, lily)

        combat.slot_state(anais).burst_ready = True
        dps.emit("role.dps_done")
        scheduler.process_events()
        self.assertIs(combat.consume_preempt().target, anais)

    def test_boss_broken_preempts_breaker_to_burst_after_uninterruptible_but_not_opener(self):
        class ChannelingBreaker(RoleBreak):
            def do_perform(self) -> None:
                with self.uninterruptible():
                    self.hold_attack(0.15)
                for _ in self.action_frames(3.0):
                    pass

        combat = make_synergy_combat(
            (TeamSlot(char_name="Abby"), TeamSlot(char_name="Shalle"), TeamSlot(char_name="Anais"))
        )
        combat.team_manager.factory.default_char_cls = ChannelingBreaker
        combat.team_manager.observe = Mock(
            return_value=(TeamSlot(), TeamSlot(char_name="Shalle"), TeamSlot(char_name="Anais"))
        )
        self.assertTrue(combat.in_combat())

        scheduler = EventDrivenScheduler(combat)
        scheduler._opening = False
        combat.frame_action = scheduler._on_frame
        combat.state.timers.set(("skill_cd", combat.chars[1].index, "e"), 10.0)

        boss_state = BossState(broken=True)
        with patch("src.combat.combat_state.read_boss_state", return_value=boss_state):
            scheduler.step()

        self.assertIs(combat.get_current_char(), combat.chars[1])

        # Opener (RoleAmplify) must NOT be preempted mid-rotation by boss.broken
        class OpenerWithFollowup(RoleAmplify):
            def __init__(self, c, i, **kw):
                super().__init__(c, i, **kw)
                self.finished = False

            def do_perform(self) -> None:
                self.normal_attack(1)
                for _ in self.action_frames(0.15):
                    pass
                self.finished = True

        combat2 = make_synergy_combat(
            (TeamSlot(char_name="Maple"), TeamSlot(char_name="Shalle"), TeamSlot(char_name="Anais"))
        )
        combat2.team_manager.factory.default_char_cls = OpenerWithFollowup
        combat2.team_manager.observe = Mock(
            return_value=(TeamSlot(), TeamSlot(char_name="Shalle"), TeamSlot(char_name="Anais"))
        )
        self.assertTrue(combat2.in_combat())
        scheduler2 = EventDrivenScheduler(combat2)
        scheduler2._opening = False
        combat2.frame_action = scheduler2._on_frame
        with patch("src.combat.combat_state.read_boss_state", return_value=boss_state):
            scheduler2.step()
        self.assertTrue(combat2.chars[0].finished)

    def test_xiaoyu_maple_starborn_runs_full_three_char_cycle_without_skipping(self):
        combat = make_synergy_combat(
            (TeamSlot(char_name="TushanXiaoyu"), TeamSlot(char_name="Maple"), TeamSlot(char_name="Starborn"))
        )
        order: list[str] = []

        def fake_do_perform(self_char):
            order.append(type(self_char).__name__)
            self_char.sleep(combat.switch_cd + 0.05)
            if isinstance(self_char, TushanXiaoyu):
                self_char.emit("xiaoyu.bond_ended")
                self_char.emit("role.dps_done")
            elif isinstance(self_char, (Maple, Starborn)):
                self_char.timers.set(("team", "amplify_buff"), 10.0)
                self_char.emit("xiaoyu.support_done")
            if len(order) >= 6:
                self_char.task.battle_visible = False

        from src.combat.team_axis import TushanXiaoyuTeamAxis

        with (
            patch.object(TushanXiaoyu, "do_perform", fake_do_perform),
            patch.object(TushanXiaoyuTeamAxis, "_support_turn", lambda _axis, char: fake_do_perform(char)),
            patch.object(Maple, "do_perform", side_effect=AssertionError("expected Xiaoyu's support action")),
            patch.object(Starborn, "do_perform", side_effect=AssertionError("expected Xiaoyu's support action")),
        ):
            self.assertTrue(combat.combat_once())

        self.assertEqual(len(order), 6)
        self.assertCountEqual(order[:3], ["Maple", "Starborn", "TushanXiaoyu"])
        self.assertEqual(order[2], "TushanXiaoyu")
        self.assertCountEqual(order[3:6], ["Maple", "Starborn", "TushanXiaoyu"])
        self.assertEqual(order[5], "TushanXiaoyu")

    def test_xiaoyu_makes_progress_when_maple_heavy_is_interrupted(self):
        combat = make_synergy_combat(
            (TeamSlot(char_name="Maple"), TeamSlot(char_name="TushanXiaoyu"), TeamSlot(char_name="Starborn"))
        )
        self.assertTrue(combat.in_combat())
        from src.combat.team_axis import TushanXiaoyuTeamAxis

        maple, _, _ = combat.chars
        axis = TushanXiaoyuTeamAxis(combat)
        with (
            patch.object(maple, "wait_action", return_value=True),
            patch.object(maple, "cast_skill", return_value=False),
            patch.object(maple, "hold_attack", return_value=False),
            patch.object(maple, "normal_attack", return_value=True) as attack,
        ):
            self.assertIs(axis._support_turn(maple), PerformResult.COMPLETE)
        attack.assert_called_once_with(interval=0)
        self.assertIn("xiaoyu.support_done", [event.name for event in combat.state.events.drain()])

    def test_xiaoyu_skips_cooling_supports_in_axis_order_and_stays_if_all_are_cooling(self):
        combat = make_synergy_combat(
            (TeamSlot(char_name="TushanXiaoyu"), TeamSlot(char_name="Maple"), TeamSlot(char_name="Lily"))
        )
        self.assertTrue(combat.in_combat())
        xiaoyu, maple, lily = combat.chars
        scheduler = EventDrivenScheduler(combat)
        scheduler._opening = False

        def finish_turn():
            xiaoyu.emit("xiaoyu.bond_ended")

        finish_turn()
        scheduler.process_events()
        self.assertIs(combat.consume_preempt().target, maple)
        combat.state.timers.set(("skill_cd", maple.index, "e"), 8)
        finish_turn()
        scheduler.process_events()
        self.assertIs(combat.consume_preempt().target, lily)

        combat.state.timers.set(("skill_cd", lily.index, "e"), 8)
        with patch.object(xiaoyu, "do_perform", side_effect=finish_turn), patch.object(combat, "switch_to") as switch_to:
            scheduler.step()
        switch_to.assert_not_called()

        combat.slot_state(maple).burst_ready = True
        finish_turn()
        scheduler.process_events()
        self.assertIs(combat.consume_preempt().target, maple)

    def test_role_classes_excluded_from_char_factory_and_bindings(self):
        factory = CharFactory()
        names = {spec.canonical_name for spec in factory.characters}
        self.assertEqual(len(names), 23)
        for role_name in ("RoleEndow", "RoleAmplify", "RoleBreak", "RoleBurst", "RoleAssault"):
            self.assertNotIn(role_name, names)
            self.assertIsNone(factory.get_spec(role_name))
        self.assertEqual(factory.name_for_behavior(Shalle), "Shalle")

    def test_metsa_does_not_emit_or_switch_after_manual_switch_interrupts_hold(self):
        combat = make_synergy_combat(
            (TeamSlot(char_name="Metsa"), TeamSlot(char_name="Mitty"), TeamSlot(char_name="Morwyn"))
        )
        self.assertTrue(combat.in_combat())
        metsa = combat.chars[0]
        mitty = combat.chars[1]
        scheduler = EventDrivenScheduler(combat)
        scheduler._opening = False

        def switch_during_hold(*args, **kwargs):
            combat.task.hud = (True, 1, 3)
            return False

        with (
            patch.object(metsa, "cast_skill", return_value=False),
            patch.object(metsa, "hold_attack", side_effect=switch_during_hold),
        ):
            scheduler.step()

        self.assertIs(combat.get_current_char(), mitty)
        self.assertEqual(combat.state.events.drain(), [])

        # Even if metsa.buff_ready were emitted externally while mitty is active, the rule will not fire
        metsa.emit("metsa.buff_ready")
        scheduler.process_events()
        self.assertIsNone(combat.state.pending_preempt)

    def test_role_burst_does_not_skip_unacted_opener_when_boss_already_broken(self):
        combat = make_synergy_combat(
            (TeamSlot(char_name="HanYouyou"), TeamSlot(char_name="Anais"), TeamSlot(char_name="Shalle"))
        )
        self.assertTrue(combat.in_combat())
        combat.state.boss = BossState(broken=True)
        han, anais, _shalle = combat.chars
        self.assertIs(EventDrivenScheduler(combat).choose_switch_target(han), anais)

    def test_ordinary_handoff_does_not_skip_unacted_support_during_break(self):
        for opener, event in (("HanYouyou", "role.amplify_ready"), ("Abby", "role.break_done")):
            with self.subTest(event=event):
                combat = make_synergy_combat(
                    (TeamSlot(char_name=opener), TeamSlot(char_name="Anais"), TeamSlot(char_name="Shalle"))
                )
                self.assertTrue(combat.in_combat())
                current, support, _burst = combat.chars
                combat.state.boss = BossState(present=True, broken=True)
                scheduler = EventDrivenScheduler(combat)
                scheduler._opening = False
                current.emit(event)
                with patch.object(combat, "switch_to") as switch_to:
                    scheduler.step()
                self.assertIs(switch_to.call_args.args[0], support)

    def test_boss_broken_does_not_reemit_after_hidden_hud_gap(self):
        combat = make_synergy_combat(
            (TeamSlot(char_name="Abby"), TeamSlot(char_name="Shalle"), TeamSlot(char_name="Anais"))
        )
        self.assertTrue(combat.in_combat())
        scheduler = EventDrivenScheduler(combat)

        with patch("src.combat.combat_state.read_boss_state", return_value=BossState(broken=True)):
            combat.update_state()
            self.assertFalse(scheduler._on_frame())
            self.assertIsNotNone(combat.consume_preempt())

            # Hide HUD (e.g. cutscene): boss.broken becomes False on CombatState, must NOT reset edge tracker
            combat.task.hud = (False, -1, 0)
            combat.update_state()
            self.assertFalse(combat.state.hud_visible)
            self.assertFalse(scheduler._on_frame())
            self.assertIsNone(combat.consume_preempt())

            # HUD returns during the SAME broken window: must NOT emit duplicate boss.broken
            combat.task.hud = (True, 0, 3)
            combat.update_state()
            self.assertTrue(combat.state.hud_visible)
            self.assertFalse(scheduler._on_frame())
            self.assertIsNone(combat.consume_preempt())

    def test_role_burst_and_assault_do_not_emit_dps_done_after_manual_switch(self):
        # RoleBurst switched out during POST_HEAVY_ATTACKS
        combat = make_synergy_combat(
            (TeamSlot(char_name="MinamotoChiyo"), TeamSlot(char_name="Anais"), TeamSlot(char_name="Lily"))
        )
        self.assertTrue(combat.in_combat())
        burst = combat.chars[0]
        anais = combat.chars[1]
        scheduler = EventDrivenScheduler(combat)
        scheduler._opening = False

        def switch_on_post_attack(*args, **kwargs):
            combat.task.hud = (True, 1, 3)
            return False

        with (
            patch.object(burst, "_cast_skills"),
            patch.object(burst, "_combo_attacks", return_value=True),
            patch.object(burst, "normal_attack", side_effect=switch_on_post_attack),
        ):
            scheduler.step()

        self.assertIs(combat.get_current_char(), anais)
        self.assertEqual(combat.state.events.drain(), [])

        # RoleAssault switched out during action_frames loop
        combat2 = make_synergy_combat(
            (TeamSlot(char_name="Symphoria"), TeamSlot(char_name="Anais"), TeamSlot(char_name="Lily"))
        )
        self.assertTrue(combat2.in_combat())
        assault = combat2.chars[0]
        anais2 = combat2.chars[1]
        scheduler2 = EventDrivenScheduler(combat2)
        scheduler2._opening = False

        def switch_during_assault(*args, **kwargs):
            combat2.task.hud = (True, 1, 3)
            combat2.update_state()
            return iter(())

        with (
            patch.object(assault, "cast_rotation"),
            patch.object(assault, "action_frames", side_effect=switch_during_assault),
        ):
            scheduler2.step()

        self.assertIs(combat2.get_current_char(), anais2)
        self.assertEqual(combat2.state.events.drain(), [])

    def test_peipei_shalle_morwyn_skip_completion_events_when_final_attack_fails(self):
        for char_cls, expected_counts, click_results, completion_events in (
            (Peipei, [2], [True, False], {"peipei.burst_ended", "role.dps_done"}),
            (Shalle, [3], [True, True, False], {"shalle.burst_ended", "role.dps_done"}),
            (Morwyn, [1, 5], [True] * 5 + [False], {"morwyn.rotation_ended", "role.dps_done"}),
        ):
            with self.subTest(char=char_cls.__name__):
                combat = make_synergy_combat(
                    (TeamSlot(char_name=char_cls.__name__), TeamSlot(), TeamSlot())
                )
                self.assertTrue(combat.in_combat())
                char = combat.chars[0]
                attack_counts: list[int] = []
                orig_normal_attack = char.normal_attack

                def tracked_normal_attack(
                    count=1,
                    *,
                    _attack_counts=attack_counts,
                    _orig=orig_normal_attack,
                    **kwargs,
                ):
                    _attack_counts.append(count)
                    return _orig(count, **kwargs)

                combat.task.click = Mock(side_effect=click_results)

                with (
                    patch.object(char, "normal_attack", side_effect=tracked_normal_attack),
                    patch.object(char, "cast_skill", return_value=True),
                    patch.object(char, "hold_attack", return_value=True),
                    patch("src.char.base_char.skill_ready", return_value=False),
                ):
                    char.perform()

                self.assertEqual(attack_counts, expected_counts)
                self.assertEqual(combat.task.click.call_count, len(click_results))
                emitted_names = {ev.name for ev in combat.state.events.drain()}
                self.assertTrue(emitted_names.isdisjoint(completion_events), f"{char_cls.__name__} emitted {emitted_names}")

    def test_support_roles_do_not_set_buff_timer_when_skills_unconfirmed(self):
        for char_cls, timer_key in (
            (Anais, ("team", "endow_buff")),
            (Lily, ("team", "amplify_buff")),
        ):
            with self.subTest(char=char_cls.__name__):
                combat = make_synergy_combat(
                    (TeamSlot(char_name=char_cls.__name__), TeamSlot(), TeamSlot())
                )
                self.assertTrue(combat.in_combat())
                char = combat.chars[0]
                with (
                    patch.object(char, "cast_skill", return_value=False),
                    patch.object(char, "hold_attack", return_value=True),
                ):
                    char.perform()
                self.assertFalse(combat.state.timers.is_active(timer_key))

    def test_confirmed_buff_timer_starts_before_attack_and_survives_interruption(self):
        for char_cls, confirmed_key, buff in (
            (Anais, "e", "endow_buff"),
            (Lily, "e", "amplify_buff"),
            (Starborn, "e", "endow_buff"),
            (Maple, "e", "amplify_buff"),
            (Metsa, "r", "endow_buff"),
            (Mitty, "e", "amplify_buff"),
        ):
            with self.subTest(char=char_cls.__name__):
                combat = make_synergy_combat(
                    (TeamSlot(char_name=char_cls.__name__), TeamSlot(), TeamSlot())
                )
                self.assertTrue(combat.in_combat())
                char = combat.chars[0]
                timer_key = ("team", buff)
                confirmed_at = None

                def cast_skill(key, *, _combat=combat, _confirmed_key=confirmed_key):
                    nonlocal confirmed_at
                    _combat.state.clock.now += 0.5
                    if key != _confirmed_key:
                        return False
                    confirmed_at = _combat.state.clock.now
                    return True

                def interrupt_attack(*_args, _combat=combat, _timer_key=timer_key, **_kwargs):
                    self.assertTrue(_combat.state.timers.is_active(_timer_key))
                    _combat.state.clock.now += 1
                    return False

                with (
                    patch.object(char, "cast_skill", side_effect=cast_skill),
                    patch.object(char, "normal_attack", side_effect=interrupt_attack),
                    patch.object(char, "hold_attack", side_effect=interrupt_attack),
                ):
                    char.perform()

                self.assertIsNotNone(confirmed_at)
                elapsed = combat.state.clock.now - confirmed_at
                self.assertAlmostEqual(combat.state.timers.remaining(timer_key), char.BUFF_DURATION - elapsed)
                self.assertEqual(combat.state.events.drain(), [])

    def test_wiki_custom_rotations_emit_events_and_run_cleanly(self):
        for char_cls, expected_events in (
            (Ruby, ("ruby.rotation_ended", "role.dps_done")),
            (Shalle, ("shalle.burst_ended", "role.dps_done")),
            (Peipei, ("peipei.burst_ended", "role.dps_done")),
            (Maple, ("maple.marks_ready", "role.amplify_ready")),
            (Starborn, ("role.endow_ready",)),
        ):
            with self.subTest(char=char_cls.__name__):
                combat = make_synergy_combat(
                    (TeamSlot(char_name=char_cls.__name__), TeamSlot(), TeamSlot())
                )
                self.assertTrue(combat.in_combat())
                char = combat.chars[0]
                emitted: list[str] = []
                orig_emit = char.emit
                char.emit = (
                    lambda name, _emitted=emitted, _orig=orig_emit, **kw: (_emitted.append(name), _orig(name, **kw))[1]
                )

                with patch(
                    "src.char.base_char.skill_ready",
                    side_effect=lambda _f, k, _combat=combat: k not in _combat.task.sent_keys,
                ):
                    char.perform()

                for ev in expected_events:
                    self.assertIn(ev, emitted)

    def test_shalle_returns_retry_on_failed_heavy_or_normal_attack(self):
        combat = make_synergy_combat((TeamSlot(char_name="Shalle"), TeamSlot(), TeamSlot()))
        self.assertTrue(combat.in_combat())
        shalle = combat.chars[0]
        with (
            patch.object(shalle, "_cast_skills"),
            patch.object(shalle, "hold_attack", return_value=False),
        ):
            self.assertIs(shalle.do_perform(), PerformResult.RETRY)
        with (
            patch.object(shalle, "_cast_skills"),
            patch.object(shalle, "hold_attack", return_value=True),
            patch.object(shalle, "normal_attack", return_value=False),
        ):
            self.assertIs(shalle.do_perform(), PerformResult.RETRY)
