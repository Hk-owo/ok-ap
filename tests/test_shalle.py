import unittest
from unittest.mock import patch

from src.char.base_char import SkillCastResult, SwitchPriority
from src.char.shalle import Shalle, ShalleBehavior
from src.combat.combat import Combat
from src.combat.default_scheduler import DefaultScheduler
from src.combat.team_manager import TeamSlot
from src.image.combat_hud import BossState
from tests.test_combat_framework import make_combat


def _make_shalle_team(*names: str) -> tuple[Combat, Shalle]:
    combat = make_combat()
    combat.team_manager.observe.return_value = tuple(TeamSlot(char_name=name) for name in names)
    assert combat.in_combat()
    shalle = next(char for char in combat.chars if isinstance(char, Shalle))
    return combat, shalle


class TestShalle(unittest.TestCase):
    def test_switch_priority_prefers_broken_boss_and_acted_allies(self) -> None:
        combat, shalle = _make_shalle_team("Shalle", "Abby", "Luruka")
        self.assertTrue(shalle.defer_opening)
        self.assertEqual(shalle.get_switch_priority(), SwitchPriority.LOW)

        for ally in combat.chars[1:]:
            combat.slot_state(ally).last_perform_end = combat.task.active_time() + 1.0
        self.assertEqual(shalle.get_switch_priority(), SwitchPriority.HIGH)

        combat.state.boss = BossState(present=True, broken=True)
        self.assertEqual(shalle.get_switch_priority(), SwitchPriority.HIGH + 10)

    def test_full_burst_rotation_with_two_marks_skips_filler_2a(self) -> None:
        combat, shalle = _make_shalle_team("Shalle", "Abby", "Luruka")
        combat.switch_to(shalle)
        combat.state.element_marks.update(water=1, light=1)
        actions: list[str] = []

        def cast_once(key: str, settle: float = 0.0) -> SkillCastResult:
            actions.append(f"once:{key}")
            return SkillCastResult.CONFIRMED

        def cast_skill(key: str) -> bool:
            actions.append(f"skill:{key}")
            return True

        def normal(count: int = 1, **kwargs) -> bool:
            actions.append(f"normal:{count}")
            return True

        def hold(duration: float, settle: float = 0.0) -> bool:
            actions.append(f"hold:{duration}")
            return True

        with (
            patch.object(shalle, "wait_action", return_value=True),
            patch.object(shalle, "cast_skill_once", side_effect=cast_once),
            patch.object(shalle, "skill_ready", return_value=True),
            patch.object(shalle, "cast_skill", side_effect=cast_skill),
            patch.object(shalle, "normal_attack", side_effect=normal),
            patch.object(shalle, "hold_attack", side_effect=hold),
        ):
            shalle.perform()

        self.assertEqual(
            actions,
            [
                "once:q",
                "once:e",
                f"hold:{ShalleBehavior.SPEAR_HOLD_DURATION}",
                "once:r",
                "hold:0.85",
                "normal:2",
                "hold:0.85",
            ],
        )

    def test_low_marks_spends_courage_before_burst(self) -> None:
        combat, shalle = _make_shalle_team("Shalle", "Abby", "Luruka")
        combat.switch_to(shalle)
        combat.state.element_marks.update(water=1, light=0)
        actions: list[str] = []

        with (
            patch.object(shalle, "wait_action", return_value=True),
            patch.object(
                shalle,
                "cast_skill_once",
                side_effect=lambda k, **_kw: actions.append(f"once:{k}") or SkillCastResult.CONFIRMED,
            ),
            patch.object(shalle, "skill_ready", return_value=True),
            patch.object(
                shalle,
                "cast_skill",
                side_effect=lambda k: actions.append(f"skill:{k}") or True,
            ),
            patch.object(
                shalle,
                "normal_attack",
                side_effect=lambda c=1, **kwargs: actions.append(f"normal:{c}") or True,
            ),
            patch.object(
                shalle,
                "hold_attack",
                side_effect=lambda d, **_kw: actions.append(f"hold:{d}") or True,
            ),
        ):
            shalle.perform()

        self.assertEqual(
            actions,
            [
                "once:q",
                "once:e",
                f"hold:{ShalleBehavior.SPEAR_HOLD_DURATION}",
                "once:r",
                "hold:0.85",
                "normal:2",
                "hold:0.85",
            ],
        )

    def test_no_ult_with_enough_marks_does_followup_spear(self) -> None:
        combat, shalle = _make_shalle_team("Shalle", "Abby", "Luruka")
        combat.switch_to(shalle)
        combat.state.element_marks.update(water=2, light=0)
        actions: list[str] = []

        with (
            patch.object(shalle, "wait_action", return_value=True),
            patch.object(
                shalle,
                "cast_skill_once",
                side_effect=lambda k, **_kw: actions.append(f"once:{k}") or SkillCastResult.CONFIRMED,
            ),
            patch.object(shalle, "skill_ready", side_effect=lambda key, **kwargs: key != "r"),
            patch.object(
                shalle,
                "normal_attack",
                side_effect=lambda c=1, **kwargs: actions.append(f"normal:{c}") or True,
            ),
            patch.object(
                shalle,
                "hold_attack",
                side_effect=lambda d, **_kw: actions.append(f"hold:{d}") or True,
            ),
        ):
            shalle.perform()

        self.assertEqual(
            actions,
            [
                "once:q",
                "once:e",
                f"hold:{ShalleBehavior.SPEAR_HOLD_DURATION}",
                f"normal:{ShalleBehavior.FOLLOWUP_ATTACKS}",
                f"hold:{ShalleBehavior.SPEAR_HOLD_DURATION}",
            ],
        )

    def test_no_ult_low_marks_uses_followup_after_first_spear(self) -> None:
        combat, shalle = _make_shalle_team("Shalle", "Abby", "Luruka")
        combat.switch_to(shalle)
        combat.state.element_marks.update(water=0, light=0)
        actions: list[str] = []

        with (
            patch.object(shalle, "wait_action", return_value=True),
            patch.object(
                shalle,
                "cast_skill_once",
                side_effect=lambda k, **_kw: actions.append(f"once:{k}") or SkillCastResult.CONFIRMED,
            ),
            patch.object(shalle, "skill_ready", side_effect=lambda key, **kwargs: key != "r"),
            patch.object(
                shalle,
                "normal_attack",
                side_effect=lambda c=1, **kwargs: actions.append(f"normal:{c}") or True,
            ),
            patch.object(
                shalle,
                "hold_attack",
                side_effect=lambda d, **_kw: actions.append(f"hold:{d}") or True,
            ),
        ):
            shalle.perform()

        self.assertEqual(
            actions,
            [
                "once:q",
                "once:e",
                "hold:0.85",
                "normal:2",
                f"hold:{ShalleBehavior.SPEAR_HOLD_DURATION}",
            ],
        )

    def test_default_scheduler_switches_to_shalle_on_broken_boss(self) -> None:
        combat, shalle = _make_shalle_team("Shalle", "Abby", "Luruka")
        scheduler = DefaultScheduler(combat)
        abby = combat.chars[1]
        combat.switch_to(abby)
        combat.state.boss = BossState(present=True, broken=True)
        combat.slot_state(abby).last_perform_end = combat.task.active_time() + 1.0
        combat.slot_state(combat.chars[2]).last_perform_end = combat.task.active_time() + 1.0
        self.assertIs(scheduler.choose_switch_target(abby), combat.chars[2])
        combat.task.sleep(2)
        combat.update_state()
        combat.state.boss = BossState(present=True, broken=True)
        target = scheduler.choose_switch_target(abby)
        self.assertIs(target, shalle)

    def test_can_land_boosted_spear_respects_track_timers_setting(self) -> None:
        from dataclasses import replace

        for track_timers in (True, False):
            with self.subTest(track_timers=track_timers):
                combat, shalle = _make_shalle_team("Shalle", "Abby", "Luruka")
                combat.state.policy = replace(combat.state.policy, track_timers=track_timers)
                beh = shalle.behavior
                assert isinstance(beh, ShalleBehavior)
                key = beh._spear_window_timer_key()

                # 剩余时间充足（2.0s > 0.85 + 0.35 = 1.20s）
                beh._timers.set(key, 2.0)
                self.assertTrue(beh.has_spear_window())
                self.assertTrue(beh.can_land_boosted_spear())
                self.assertAlmostEqual(beh._timers.remaining(key), 2.0, places=2)

                # 剩余时间不足以覆盖蓄力+后摇偏差（1.0s < 1.20s），但 has_spear_window 仍为 True
                beh._timers.set(key, 1.0)
                self.assertTrue(beh.has_spear_window())
                self.assertFalse(beh.can_land_boosted_spear())
                self.assertAlmostEqual(beh._timers.remaining(key), 1.0, places=2)

                # 关闭战斗后 remaining 归零
                combat.state.active = False
                if not track_timers:
                    self.assertEqual(beh._timers.remaining(key), 0.0)
                    self.assertFalse(beh.has_spear_window())
                    self.assertFalse(beh.can_land_boosted_spear())
