import unittest
from unittest.mock import Mock, patch

from src.char.base_char import SkillCastResult, SwitchPriority
from src.char.ruby import Ruby
from src.combat.combat import Combat
from src.combat.default_scheduler import DefaultScheduler
from src.combat.default_scheduler.actions import act_char, act_normal
from src.combat.team_manager import TeamSlot
from src.image.combat_hud import BossState
from tests.test_combat_framework import make_combat


def _make_ruby_team(*names: str) -> tuple[Combat, Ruby]:
    combat = make_combat()
    combat.team_manager.observe.return_value = tuple(TeamSlot(char_name=name) for name in names)
    assert combat.in_combat()
    ruby = next(char for char in combat.chars if isinstance(char, Ruby))
    return combat, ruby


class TestRuby(unittest.TestCase):
    def test_switch_priority_prefers_broken_boss_and_acted_allies(self) -> None:
        combat, ruby = _make_ruby_team("Ruby", "Mitty", "Luruka")
        self.assertTrue(ruby.defer_opening)
        self.assertEqual(ruby.get_switch_priority(), SwitchPriority.LOW)

        for ally in combat.chars[1:]:
            combat.slot_state(ally).last_perform_end = combat.task.active_time() + 1.0
        self.assertEqual(ruby.get_switch_priority(), SwitchPriority.HIGH)

        combat.state.boss = BossState(present=True, broken=True)
        self.assertEqual(ruby.get_switch_priority(), SwitchPriority.HIGH + 10)

    def test_choose_opener_skips_deferred_ruby_and_picks_support_when_boss_broken(self) -> None:
        combat, ruby = _make_ruby_team("TushanXiaoyu", "Ruby", "Luruka")
        xiaoyu, _, luruka = combat.chars
        combat.state.boss = BossState(present=True, broken=True)
        scheduler = DefaultScheduler(combat)
        self.assertIs(scheduler.choose_opener(xiaoyu), luruka)
        self.assertIs(scheduler.choose_switch_target(xiaoyu), ruby)

    def fire(self, ammo, *, click=None, duration=4.0, prioritize=False):
        combat, ruby = _make_ruby_team("Ruby", "Mitty", "Luruka")
        start = combat.task.active_time()
        times = []

        def clicked(**kwargs):
            times.append(combat.task.active_time() - start)
            return click(combat, len(times)) if click else True

        self.enterContext(patch.object(combat.task, "click", side_effect=clicked))
        steps = (
            act_char(
                "ruby_fire_tick", duration=duration, stop_on_empty=True, prioritize_burst=prioritize, on_fail="retry"
            ),
            act_normal(3),
        )
        with (
            patch.object(ruby.behavior, "plan_actions", return_value=steps),
            patch.object(ruby, "normal_attack", return_value=True) as tail,
            patch.object(ruby, "skill_ready", return_value=True),
            patch(
                "src.combat.default_scheduler.vision.ruby_ammo.sample_ammo",
                side_effect=lambda c, f: ammo(c, c.task.now - start),
            ),
        ):
            ruby.perform()
        self.assertIsNone(ruby.behavior._rotation)
        return times, tail.call_count

    def test_unreadable_ammo_falls_back_to_timed_firing(self):
        times, tail = self.fire(lambda c, t: None)
        self.assertTrue(3.5 < times[-1] < 4.3)
        self.assertEqual(tail, 1)

    def test_zero_ammo_skips_existing(self):
        self.assertEqual(self.fire(lambda c, t: 0), ([], 1))

    def test_early_zero_then_unreadable_ammo_falls_back_to_firing(self):
        times, _ = self.fire(lambda c, t: 0 if t < 0.25 else None)
        self.assertTrue(times)
        self.assertGreaterEqual(times[0], 0.25)

    def test_firing_rechecks_actor_after_refused_click(self):
        def click(combat, n):
            if n == 2:
                combat.task.hud = (True, 1, 3)
            return False

        times, tail = self.fire(lambda c, t: 5, click=click)
        self.assertEqual((len(times), tail), (2, 0))

    def test_ammo_decreases_reset_stall_timer_and_stop_at_zero(self):
        times, tail = self.fire(lambda c, t: max(0, 7 - int(t)))
        self.assertTrue(6.5 < times[-1] < 7.3)
        self.assertEqual(tail, 1)

    def test_manual_switch_during_ocr_aborts_click(self):
        def ammo(c, t):
            c.task.hud = (True, 1, 3)
            return 5

        self.assertEqual(self.fire(ammo), ([], 0))

    def test_fire_rounds_rechecks_time_after_ocr_delay(self):
        def ammo(c, t):
            c.task.now += 0.45
            return 4

        times, _ = self.fire(ammo, duration=1.2)
        self.assertTrue(times)
        self.assertLess(times[-1], 1.3)

    def test_broken_boss_stops_firing_for_burst(self):
        with patch("src.combat.combat_state.read_boss_state", return_value=BossState(present=True, broken=True)):
            self.assertEqual(self.fire(lambda c, t: 4, prioritize=True), ([], 1))

    def test_full_rotation_uses_same_magazine_and_burst_steps(self):
        for broken in (True, False):
            combat, ruby = _make_ruby_team("Ruby", "Mitty", "Luruka")
            combat.state.boss = BossState(present=True, broken=broken)
            combat.state.element_marks["fire"] = 2
            combat.task.click = Mock(return_value=True)
            actions = []

            def cast(key, **kwargs):
                actions.append(key)
                return SkillCastResult.CONFIRMED

            with (
                patch("src.combat.combat_state.read_boss_state", return_value=combat.state.boss),
                patch("src.combat.default_scheduler.vision.ruby_ammo.sample_ammo", return_value=0),
                patch.object(ruby, "skill_ready", side_effect=lambda k, **kw: k not in actions),
                patch.object(ruby, "cast_skill_once", side_effect=cast),
                patch.object(ruby, "cast_skill", side_effect=lambda key: actions.append(key) or True),
                patch("src.combat.combat_state.read_element_marks", return_value=combat.state.element_marks.copy()),
                patch.object(ruby, "hold_attack", return_value=True),
            ):
                ruby.perform()
            self.assertIn("q", actions)
            self.assertIn("r", actions)
            self.assertTrue(combat.task.click.called)
            self.assertGreaterEqual(ruby.last_perform_end, 0)
