from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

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
from src.char.roles import RoleAmplify, RoleAssault, RoleBreak, RoleBurst, RoleEndow, RoleProtagonist
from src.char.ruby import Ruby
from src.char.shalle import Shalle
from src.char.starborn import Starborn
from src.char.symphoria import Symphoria
from src.char.terara import Terara
from src.char.tushan_xiaoyu import TushanXiaoyu
from src.combat import CharFactory, Combat, CombatScene, DefaultScheduler, TeamManager
from src.combat.event_scheduler import EventDrivenScheduler
from src.combat.team_manager import TeamSlot
from src.core.base_game_task import BaseGameTask
from src.data.char_templates import BUILTIN_CHAR_PORTRAITS_DIR, CharTemplateStore, load_builtin_char_templates
from src.image.combat_hud import BossState
from src.image.team_portraits import PORTRAIT_SIZE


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


class TestBuiltinWikiPortraits(unittest.TestCase):
    def test_builtin_portraits_load_with_expected_size(self):
        templates = load_builtin_char_templates(BUILTIN_CHAR_PORTRAITS_DIR)
        self.assertEqual(len(templates), 24)
        for template in templates:
            self.assertEqual(template.uuid, "")
            self.assertIsNotNone(template.image)
            self.assertEqual(template.image.shape, (PORTRAIT_SIZE, PORTRAIT_SIZE, 3))

    def test_team_manager_auto_identifies_from_builtin_and_saves_local_uuid(self):
        portrait = cv2.imdecode(
            np.frombuffer((BUILTIN_CHAR_PORTRAITS_DIR / "TushanXiaoyu.png").read_bytes(), np.uint8),
            cv2.IMREAD_COLOR,
        )
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            manager = TeamManager(CharTemplateStore(folder), builtin_dir=BUILTIN_CHAR_PORTRAITS_DIR)
            with (
                patch("src.combat.team_manager.valid_frame", return_value=True),
                patch("src.combat.team_manager.read_team_hud", return_value=(100.0, 0.0, 0.0)),
                patch("src.combat.team_manager.slot_portrait", return_value=portrait),
            ):
                slots = manager.observe(np.zeros((10, 10, 3), dtype=np.uint8), capture=True)

            self.assertEqual(slots[0].char_name, "TushanXiaoyu")
            self.assertIsNotNone(slots[0].template_id)
            bindings = json.loads((folder / "bindings.json").read_text(encoding="utf-8"))
            self.assertEqual(bindings[slots[0].template_id], "TushanXiaoyu")
            self.assertTrue((folder / f"{slots[0].template_id}.png").is_file())

    def test_builtin_portraits_recognize_existing_ingame_screenshots(self):
        user_bindings_path = Path("user_data/char/bindings.json")
        if not user_bindings_path.is_file():
            self.skipTest("No local user_data/char/bindings.json present")
        bindings = json.loads(user_bindings_path.read_text(encoding="utf-8"))
        candidates = {
            uuid: name
            for uuid, name in bindings.items()
            if name in {"TushanXiaoyu", "Ruby", "Mitty", "Starborn"} and (Path("user_data/char") / f"{uuid}.png").is_file()
        }
        if not candidates:
            self.skipTest("No target in-game portraits present in user_data/char")
        with TemporaryDirectory() as tmp:
            manager = TeamManager(CharTemplateStore(Path(tmp)), builtin_dir=BUILTIN_CHAR_PORTRAITS_DIR)
            builtin = manager._builtin()
            for uuid, expected in candidates.items():
                img = cv2.imdecode(
                    np.frombuffer((Path("user_data/char") / f"{uuid}.png").read_bytes(), np.uint8),
                    cv2.IMREAD_COLOR,
                )
                matched = manager._match(img, (), capture=False, extra_names=())
                self.assertGreater(len(builtin), 0)
                self.assertEqual(matched.char_name, expected, f"uuid={uuid} matched {matched.char_name} ({matched.similarity})")
                self.assertGreaterEqual(matched.similarity, TeamManager.BUILTIN_MATCH_THRESHOLD)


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
            Starborn: RoleProtagonist,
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
            if isinstance(self_char, TushanXiaoyu):
                self_char.emit("xiaoyu.bond_ended")
                self_char.emit("role.dps_done")
            elif isinstance(self_char, (Maple, Starborn)):
                self_char.timers.set(("team", "amplify_buff"), 10.0)
                self_char.emit("xiaoyu.support_done")
            if len(order) >= 6:
                self_char.task.battle_visible = False

        with (
            patch.object(TushanXiaoyu, "do_perform", fake_do_perform),
            patch.object(TushanXiaoyu, "_support_turn", lambda _xiaoyu, char: fake_do_perform(char)),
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
        maple, xiaoyu, _ = combat.chars
        with (
            patch.object(maple, "wait_action", return_value=True),
            patch.object(maple, "cast_skill", return_value=False),
            patch.object(maple, "hold_attack", return_value=False),
            patch.object(maple, "normal_attack", return_value=True) as attack,
        ):
            self.assertIs(xiaoyu._support_turn(maple), PerformResult.COMPLETE)
        attack.assert_called_once_with(interval=0)
        self.assertIn("xiaoyu.support_done", [event.name for event in combat.state.events.drain()])

    def test_role_classes_excluded_from_char_factory_and_bindings(self):
        factory = CharFactory()
        names = {spec.canonical_name for spec in factory.characters}
        self.assertEqual(len(names), 23)
        for role_name in ("RoleEndow", "RoleAmplify", "RoleProtagonist", "RoleBreak", "RoleBurst", "RoleAssault"):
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

                def tracked_normal_attack(count=1, **kwargs):
                    attack_counts.append(count)
                    return orig_normal_attack(count, **kwargs)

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
            (Starborn, "e", "amplify_buff"),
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

                def cast_skill(key):
                    nonlocal confirmed_at
                    combat.state.clock.now += 0.5
                    if key != confirmed_key:
                        return False
                    confirmed_at = combat.state.clock.now
                    return True

                def interrupt_attack(*_args, **_kwargs):
                    self.assertTrue(combat.state.timers.is_active(timer_key))
                    combat.state.clock.now += 1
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
        ):
            with self.subTest(char=char_cls.__name__):
                combat = make_synergy_combat(
                    (TeamSlot(char_name=char_cls.__name__), TeamSlot(), TeamSlot())
                )
                self.assertTrue(combat.in_combat())
                char = combat.chars[0]
                emitted: list[str] = []
                orig_emit = char.emit
                char.emit = lambda name, **kw: (emitted.append(name), orig_emit(name, **kw))[1]

                with patch("src.char.base_char.skill_ready", side_effect=lambda _f, k: k not in combat.task.sent_keys):
                    char.perform()

                for ev in expected_events:
                    self.assertIn(ev, emitted)
