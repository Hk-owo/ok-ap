from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.char.base_char import PerformResult
from src.char.default.abby import Abby
from src.char.default.anais import Anais
from src.char.default.cathbelle import Cathbelle
from src.char.default.faridah import Faridah
from src.char.default.han_youyou import HanYouyou
from src.char.default.katalua import Katalua
from src.char.default.lan_xiangzi import LanXiangzi
from src.char.default.lily import Lily
from src.char.default.luruka import Luruka
from src.char.default.maple import Maple
from src.char.default.metsa import Metsa
from src.char.default.minamoto_chiyo import MinamotoChiyo
from src.char.default.mitty import Mitty
from src.char.default.morwyn import Morwyn
from src.char.default.nono import Nono
from src.char.default.peipei import Peipei
from src.char.default.pengpeng import Pengpeng
from src.char.default.roles import RoleAmplify, RoleAssault, RoleBreak, RoleBurst, RoleEndow
from src.char.default.ruby import Ruby
from src.char.default.shalle import Shalle
from src.char.default.starborn import Starborn
from src.char.default.symphoria import Symphoria
from src.char.default.terara import Terara
from src.char.default.tushan_xiaoyu import TushanXiaoyu
from src.combat import CharFactory, Combat, CombatScene, DefaultScheduler, TeamManager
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
        meta = {"scheduler": DefaultScheduler, "chars": (None, None, None)}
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
        scheduler = DefaultScheduler(combat)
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

        self.assertIsNone(combat.state.pending_preempt)

    def test_role_burst_does_not_skip_unacted_opener_when_boss_already_broken(self):
        combat = make_synergy_combat(
            (TeamSlot(char_name="HanYouyou"), TeamSlot(char_name="Anais"), TeamSlot(char_name="Shalle"))
        )
        self.assertTrue(combat.in_combat())
        combat.state.boss = BossState(broken=True)
        han, anais, _shalle = combat.chars
        self.assertIs(DefaultScheduler(combat).choose_switch_target(han), anais)

    def test_ordinary_handoff_does_not_skip_unacted_support_during_break(self):
        for opener, event in (("HanYouyou", "role.amplify_ready"), ("Abby", "role.break_done")):
            with self.subTest(event=event):
                combat = make_synergy_combat(
                    (TeamSlot(char_name=opener), TeamSlot(char_name="Anais"), TeamSlot(char_name="Shalle"))
                )
                self.assertTrue(combat.in_combat())
                current, support, _burst = combat.chars
                combat.state.boss = BossState(present=True, broken=True)
                scheduler = DefaultScheduler(combat)
                scheduler._opening = False
                current.emit(event)
                with patch.object(combat, "switch_to") as switch_to:
                    scheduler.step()
                self.assertIs(switch_to.call_args.args[0], support)

    def test_role_burst_and_assault_do_not_emit_dps_done_after_manual_switch(self):
        # RoleBurst switched out during POST_HEAVY_ATTACKS
        combat = make_synergy_combat(
            (TeamSlot(char_name="MinamotoChiyo"), TeamSlot(char_name="Anais"), TeamSlot(char_name="Lily"))
        )
        self.assertTrue(combat.in_combat())
        burst = combat.chars[0]
        anais = combat.chars[1]
        scheduler = DefaultScheduler(combat)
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
        scheduler2 = DefaultScheduler(combat2)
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
