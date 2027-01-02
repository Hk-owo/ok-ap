import unittest
from unittest.mock import Mock, patch

from src.char.metsa import Metsa
from src.char.mitty import Mitty
from src.char.morwyn import Morwyn
from src.combat.combat import NotInCombatException
from src.combat.default_scheduler import DefaultScheduler
from src.combat.flash_defense import CombatFlashDefense, FlashDefenseSettings
from src.combat.team_manager import TeamSlot
from tests.test_combat_framework import make_combat, make_rotation_combat


class TestMorwynTeam(unittest.TestCase):
    def test_morwyn_burst_rotation_uses_single_e_charges_around_r(self):
        combat = make_rotation_combat(Morwyn)
        self.assertTrue(combat.in_combat())
        task = combat.task
        task.click = Mock()

        def ready(frame, key):
            if key == "e":
                # 模拟 2 层充能：施放第 1 次 E 后图标依然处于就绪状态
                return True
            return key not in task.sent_keys

        with patch("src.char.base_char.skill_ready", side_effect=ready):
            combat.chars[0].perform()

        self.assertEqual(task.sent_keys, ["q", "e", "r", "e"])
        self.assertEqual(task.click.call_count, 9)
        for call in task.click.call_args_list:
            self.assertEqual(call.kwargs.get("down_time"), Morwyn.ATTACK_DOWN_TIME)

    def test_morwyn_sustain_rotation_spends_two_e_and_finishes_five_hit_combo(self):
        combat = make_rotation_combat(Morwyn)
        self.assertTrue(combat.in_combat())
        task = combat.task
        task.click = Mock()

        def ready(frame, key):
            if key == "r":
                return False
            if key == "e":
                return True
            return key not in task.sent_keys

        with patch("src.char.base_char.skill_ready", side_effect=ready):
            combat.chars[0].perform()

        self.assertEqual(task.sent_keys, ["q", "e", "e"])
        self.assertEqual(task.click.call_count, 11)

    def test_flash_after_e_does_not_restart_morwyn_before_follow_up_attacks(self):
        combat = make_rotation_combat(Morwyn)
        self.assertTrue(combat.in_combat())
        task = combat.task
        defense = CombatFlashDefense(combat, FlashDefenseSettings(enabled=True))
        monitor = combat.flash_monitor = defense._make_monitor()
        original_send = task.send_key
        actions = []

        def send_key(key, *args, **kwargs):
            original_send(key, *args, **kwargs)
            actions.append(key)
            if key == "e" and task.sent_keys.count("e") == 1:
                self.assertTrue(defense._execute_flash_defense("red", monitor=monitor))
                actions.append("flash")

        def ready(frame, key):
            return key == "e" or (key == "q" and key not in task.sent_keys)

        with (
            patch.object(task, "click", side_effect=lambda **_: actions.append("attack")),
            patch.object(task, "send_key", side_effect=send_key),
            patch.object(defense, "_is_game_foreground", return_value=True),
            patch.object(defense, "_send_flash_key", return_value=True),
            patch("src.char.base_char.skill_ready", side_effect=ready),
        ):
            combat.chars[0].perform()

        self.assertEqual(
            actions,
            [
                "q",
                "attack",
                "attack",
                "e",
                "flash",
                "attack",
                "attack",
                "e",
                "attack",
                "attack",
                "attack",
                "attack",
                "attack",
                "attack",
                "attack",
            ],
        )

    def test_morwyn_stops_on_external_switch_or_combat_end(self):
        for end_battle in (False, True):
            with self.subTest(end_battle=end_battle):
                combat = make_rotation_combat(Morwyn)
                self.assertTrue(combat.in_combat())
                task = combat.task

                def interrupt(**kwargs):
                    if end_battle:
                        task.battle_visible = False
                    else:
                        task.hud = (True, 2, 3)

                task.click = Mock(side_effect=interrupt)
                with patch("src.char.base_char.skill_ready", return_value=False):
                    if end_battle:
                        with self.assertRaises(NotInCombatException):
                            combat.chars[0].perform()
                    else:
                        combat.chars[0].perform()

                task.click.assert_called_once()
                self.assertEqual(task.sent_keys, [])
                self.assertLess(combat.chars[0].last_perform_end, 0)

    def test_morwyn_resolves_opener_for_each_team_size_and_slot(self):
        for size in (1, 2, 3):
            for morwyn_slot in range(size):
                for opener in range(size):
                    with self.subTest(size=size, morwyn=morwyn_slot, opener=opener):
                        combat = make_combat()
                        combat.task.hud = (True, opener, size)
                        slots = [TeamSlot() for _ in range(size)]
                        slots[morwyn_slot] = TeamSlot(char_name="Morwyn", similarity=1)
                        combat.team_manager.observe = Mock(return_value=slots)
                        self.assertTrue(combat.in_combat())
                        scheduler = DefaultScheduler(combat)
                        current = combat.get_current_char()
                        first = scheduler.choose_opener(current)
                        self.assertIs(first, next((ch for ch in combat.chars if ch.index != morwyn_slot), current))
                        if size == 1:
                            self.assertIsNone(scheduler.choose_switch_target(first))

    def test_metsa_casts_rotation_then_heavy_attack(self):
        combat = make_rotation_combat(Metsa)
        self.assertTrue(combat.in_combat())
        task = combat.task
        events = []

        orig_send_key = task.send_key

        def record_key(key):
            events.append(key)
            orig_send_key(key)

        task.send_key = record_key
        task.executor.interaction.mouse_down.side_effect = lambda key: events.append((key, task.now))
        task.executor.interaction.mouse_up.side_effect = lambda key: events.append((key, task.now))

        def ready(frame, key):
            return key not in task.sent_keys

        with patch("src.char.base_char.skill_ready", side_effect=ready):
            combat.chars[0].perform()

        self.assertEqual(events[:3], ["r", "q", "e"])
        down, up = events[3:]
        self.assertEqual((down[0], up[0]), ("left", "left"))
        self.assertAlmostEqual(up[1] - down[1], Metsa.HEAVY_DOWN_TIME, delta=0.051)

    def test_mitty_consumes_charges_before_and_after_burst(self):
        combat = make_rotation_combat(Mitty)
        self.assertTrue(combat.in_combat())
        task = combat.task
        events = []

        orig_send_key = task.send_key

        def record_key(key):
            events.append(key)
            orig_send_key(key)

        task.send_key = record_key
        task.executor.interaction.mouse_down.side_effect = lambda key: events.append((key, task.now))
        task.executor.interaction.mouse_up.side_effect = lambda key: events.append((key, task.now))

        def ready(frame, key):
            return key not in task.sent_keys

        with patch("src.char.base_char.skill_ready", side_effect=ready):
            combat.chars[0].perform()

        self.assertEqual(events[:2], ["e", "q"])
        down, up, burst, second_down, second_up = events[2:]
        self.assertAlmostEqual(second_up[1] - second_down[1], Mitty.HOLD_ATTACK_TIME, delta=0.051)
        self.assertEqual((down[0], up[0], burst), ("left", "left", "r"))
        self.assertAlmostEqual(up[1] - down[1], Mitty.HOLD_ATTACK_TIME, delta=0.051)

    def test_morwyn_team_opens_with_metsa_even_when_slotted_morwyn_mitty_metsa(self):
        combat = make_combat()
        combat.task.hud = (True, 0, 3)
        slots = [
            TeamSlot(char_name="Morwyn", similarity=1),
            TeamSlot(char_name="Mitty", similarity=1),
            TeamSlot(char_name="Metsa", similarity=1),
        ]
        combat.team_manager.observe = Mock(return_value=slots)
        self.assertTrue(combat.in_combat())
        scheduler = DefaultScheduler(combat)
        self.assertIs(scheduler.choose_opener(combat.get_current_char()), combat.require_char(Metsa))
        self.assertIsInstance(scheduler.behavior_for(combat.require_char(Mitty)).char, Mitty)

    def test_morwyn_e_followup_3a_uses_per_segment_intervals(self):
        from src.char.morwyn import Morwyn, MorwynBehavior

        steps = MorwynBehavior.e_followup_steps("morwyn_test", count=3)
        normal_intervals = [s.interval for s in steps if s.kind == "normal"]
        self.assertEqual(normal_intervals, list(Morwyn.ATTACK_STEP_INTERVALS[:3]))


if __name__ == "__main__":
    unittest.main()
