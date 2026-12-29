from __future__ import annotations

import unittest
from unittest.mock import patch

from src.char.base_char import SwitchPriority
from src.char.minamoto_chiyo import MinamotoChiyo
from src.combat.default_scheduler import DefaultScheduler
from src.combat.default_scheduler.actions import act_char, act_normal
from src.combat.team_manager import TeamSlot
from src.image.combat_hud import BossState
from tests.test_combat_framework import GameTask, make_combat


class TestMinamotoChiyo(unittest.TestCase):
    def setUp(self) -> None:
        self.task = GameTask()
        self.combat = make_combat(self.task)
        self.combat.team_manager.observe.return_value = tuple(
            TeamSlot(char_name=name) for name in ("MinamotoChiyo", "Abby", "Luruka")
        )
        self.assertTrue(self.combat.in_combat())
        char = self.combat.chars[0]
        assert isinstance(char, MinamotoChiyo)
        self.char = char
        self.combat.state.boss = BossState(present=True)

    def test_priority_and_default_scheduler(self) -> None:
        c = self.char
        scheduler = DefaultScheduler(self.combat)
        self.assertTrue(c.defer_opening)
        self.assertEqual(c.behavior.HEAVY_DURATION, 1.4)
        self.assertEqual(c.behavior.BURST_SETTLE, 5.7)
        self.assertEqual(c.behavior.MAX_FIELD_DURATION, 20.0)
        self.assertEqual(c.get_switch_priority(), SwitchPriority.LOW)
        self.assertIs(scheduler.choose_opener(c), self.combat.chars[2])
        for ally in self.combat.chars[1:]:
            self.combat.slot_state(ally).last_perform_end = self.task.active_time()
        self.assertEqual(c.get_switch_priority(), SwitchPriority.HIGH)
        abby = self.combat.chars[1]
        self.combat.switch_to(abby)
        self.combat.state.boss = BossState(present=True, broken=True)
        self.assertEqual(c.get_switch_priority(), SwitchPriority.HIGH + 10)
        self.assertIs(scheduler.choose_switch_target(abby), self.combat.chars[2])
        self.combat.task.now += 2
        self.combat.update_state()
        self.combat.state.boss = BossState(present=True, broken=True)
        self.assertIs(scheduler.choose_switch_target(abby), c)

    def test_dark_marks_and_hidden_hud(self):
        b = self.char.behavior
        with patch.object(b, "_fire", return_value=6):
            self.combat.state.element_marks["dark"] = 1
            self.assertTrue(b._needs_e())
            self.combat.state.element_marks["dark"] = 2
            self.assertFalse(b._needs_e())
        self.combat.state.hud_visible = False
        self.assertIsNone(b._fire())

    def spend(self, readings, *, interrupt=False):
        b = self.char.behavior
        values = iter(readings)
        attacks = []

        def attack(count=1, **kwargs):
            attacks.append((count, kwargs.get("interval")))
            if interrupt:
                self.task.hud = (True, 1, 3)
            return True

        steps = (act_char("fire_attack", prefix="open", on_fail="skip"), act_normal(3))
        with (
            patch.object(b, "plan_actions", return_value=steps),
            patch(
                "src.image.minamoto_chiyo_fire.read_minamoto_chiyo_fire", side_effect=lambda frame: next(values, None)
            ),
            patch.object(self.char, "normal_attack", side_effect=attack),
        ):
            self.char.perform()
        self.assertIsNone(b._rotation)
        return attacks

    def test_spend_speeds_up_after_decrease_and_stops_at_zero(self):
        self.assertEqual(self.spend([4, 5, 3, 0]), [(1, None), (1, None), (1, 0.22), (3, None)])

    def test_zero_grace_then_positive(self):
        self.assertEqual(self.spend([0, 0, 1, 0]), [(1, None), (3, None)])

    def test_unknown_fire_is_bounded(self):
        attacks = self.spend([])
        self.assertEqual(len(attacks), self.char.behavior.UNKNOWN_LIMIT + 1)
        self.assertEqual(attacks[-1][0], 3)

    def test_fire_stall_is_bounded(self):
        start = self.task.now
        attacks = self.spend([4] * 200)
        self.assertGreater(len(attacks), 1)
        self.assertLess(self.task.now - start, 4.5)
        self.assertEqual(attacks[-1][0], 3)

    def test_external_switch_drops_dynamic_and_remaining_actions(self):
        self.assertEqual(self.spend([4, 3, 0], interrupt=True), [(1, None)])
        self.assertLess(self.char.last_perform_end, 0)
