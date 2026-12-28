import unittest
from unittest.mock import Mock, patch

from src.char.base_char import SkillCastResult, SwitchPriority
from src.char.faridah import Faridah, FaridahBehavior
from src.combat.combat_events import FlashDefensePreempted
from src.combat.combat_policy import CombatPolicy
from src.combat.default_scheduler import DefaultScheduler
from src.combat.flash_defense import CombatFlashDefense, FlashDefenseSettings
from src.combat.team_manager import TeamSlot
from src.image.combat_hud import BossState
from tests.test_combat_framework import make_combat, make_rotation_combat


class TestFaridah(unittest.TestCase):
    def test_switch_in_qte_rotation_with_existing_marks_chains_pursuit(self):
        combat = make_combat()
        combat.task.hud = (True, 0, 3)
        slots = (
            TeamSlot(char_name="Starborn", similarity=1.0),
            TeamSlot(char_name="Mitty", similarity=1.0),
            TeamSlot(char_name="Faridah", similarity=1.0),
        )
        combat.team_manager.observe = Mock(return_value=slots)
        self.assertTrue(combat.in_combat())

        faridah = combat.require_char(Faridah)
        task = combat.task
        task.now += 0.2
        task.hud = (True, 2, 3)
        combat.update_state()
        combat.state.element_marks["wind"] = 2

        actions = []
        e_casts = [0]

        def ready(key, *, frame=None):
            if key == "q":
                return "q" not in actions
            if key == "e":
                return e_casts[0] < 2
            if key == "r":
                return "r" not in actions
            return False

        def cast_skill(key):
            actions.append(key)
            if key == "e":
                e_casts[0] += 1
            return True

        def cast_once(key, *, settle=0.35):
            actions.append(key)
            return SkillCastResult.CONFIRMED

        def normal(count=1, *, interval=None, down_time=None):
            actions.append(f"normal:{count}:{interval}")
            return True

        with (
            patch.object(faridah, "skill_ready", side_effect=ready),
            patch.object(faridah, "cast_skill", side_effect=cast_skill),
            patch.object(faridah, "cast_skill_once", side_effect=cast_once),
            patch.object(faridah, "normal_attack", side_effect=normal),
            patch.object(faridah, "wait_action", return_value=True),
        ):
            faridah.perform()

        self.assertEqual(
            actions,
            [
                "normal:1:0.5",
                "normal:1:0.5",
                "q",
                "e",
                "r",
                *(["normal:1:0.28"] * 4),
                "normal:1:0.5",
                "normal:1:0.5",
                "normal:1:0.5",
                "e",
                "normal:1:0.5",
                "normal:1:0.5",
                "normal:1:0.5",
            ],
        )
        self.assertEqual(faridah.behavior._wing_stacks, FaridahBehavior.WING_MAX_STACKS)
        self.assertTrue(combat.state.timers.is_active(("team", "faridah_wing_buff")))
        self.assertTrue(combat.state.timers.is_active(("team", "faridah_brand")))

    def test_e_preserves_wind_marks_for_r_when_marks_below_two(self):
        combat = make_rotation_combat(Faridah)
        self.assertTrue(combat.in_combat())
        faridah = combat.require_char(Faridah)
        actions = []

        def ready(key, *, frame=None):
            if key == "e":
                return "e" not in actions
            if key == "r":
                return "r" not in actions
            return False

        def cast_skill(key):
            actions.append(key)
            if key == "e":
                combat.state.element_marks["wind"] += 2
            elif key == "r":
                combat.state.element_marks["wind"] = max(0, combat.state.element_marks["wind"] - 2)
            return True

        with (
            patch.object(faridah, "skill_ready", side_effect=ready),
            patch.object(faridah, "cast_skill", side_effect=cast_skill),
            patch.object(
                faridah,
                "normal_attack",
                side_effect=lambda count=1, interval=None, **_: actions.append(f"normal:{count}:{interval}") or True,
            ),
        ):
            faridah.perform()

        self.assertEqual(
            actions,
            [
                "e",
                "r",
                *(["normal:1:0.28"] * 4),
                "normal:1:0.5",
                "normal:1:0.5",
                "normal:1:0.5",
            ],
        )
        self.assertEqual(combat.state.element_marks["wind"], 0)
        self.assertEqual(faridah.behavior._wing_stacks, 3)

    def test_wing_buff_fallback_expires_and_invalidates_across_combats(self):
        combat = make_rotation_combat(Faridah)
        self.assertTrue(combat.in_combat())
        combat.state.set_policy(CombatPolicy(track_timers=False))
        faridah = combat.require_char(Faridah)

        faridah.behavior._record_pursuit(3)
        self.assertTrue(faridah.behavior._is_wing_active())
        self.assertEqual(faridah.behavior._wing_stacks, 3)

        # clock.now 保持 0.0 时，task.active_time() 推进超过 WING_DURATION 应正常过期
        combat.task.now += FaridahBehavior.WING_DURATION + 0.1
        self.assertEqual(combat.state.clock.now, 0.0)
        self.assertFalse(faridah.behavior._is_wing_active())

        faridah.behavior._record_pursuit(2)
        self.assertTrue(faridah.behavior._is_wing_active())
        self.assertEqual(faridah.behavior._wing_stacks, 2)

        # 切换到新战斗后，即便间隔短于 WING_DURATION 且复用同一 Faridah 实例也应失效
        combat.combat_end()
        self.assertFalse(faridah.behavior._is_wing_active())

        combat.task.now += 1.0
        self.assertTrue(combat.in_combat())
        combat.state.set_policy(CombatPolicy(track_timers=False))
        self.assertIs(combat.require_char(Faridah), faridah)
        self.assertFalse(faridah.behavior._is_wing_active())

    def test_yellow_flash_parry_triggers_pursuit_chain_after_interruption(self):
        combat = make_rotation_combat(Faridah)
        self.assertTrue(combat.in_combat())
        faridah = combat.require_char(Faridah)
        defense = CombatFlashDefense(combat, FlashDefenseSettings(enabled=True))
        monitor = combat.flash_monitor = defense._make_monitor()
        actions = []

        def normal(count=1, interval=None, **kwargs):
            actions.append(f"normal:{count}:{interval}")
            if len(actions) == 1:
                self.assertTrue(defense._execute_flash_defense("yellow", monitor=monitor))
                combat.check_combat()
            return True

        with (
            patch.object(defense, "_is_game_foreground", return_value=True),
            patch.object(defense, "_send_flash_key", return_value=True),
            patch.object(faridah, "skill_ready", return_value=False),
            patch.object(faridah, "normal_attack", side_effect=normal),
            patch.object(faridah, "wait_action", return_value=True),
        ):
            with self.assertRaises(FlashDefensePreempted), combat.preempt_perform_on_flash():
                faridah.perform()
            faridah.perform()

        self.assertEqual(
            actions,
            [
                "normal:1:0.28",
                "normal:1:0.5",
                "normal:1:0.5",
                "normal:1:0.5",
            ],
        )

    def test_faridah_team_opener_and_broken_priority(self):
        combat = make_combat()
        combat.task.hud = (True, 2, 3)
        combat.team_manager.observe = Mock(
            return_value=(
                TeamSlot(char_name="Starborn", similarity=1.0),
                TeamSlot(char_name="Mitty", similarity=1.0),
                TeamSlot(char_name="Faridah", similarity=1.0),
            )
        )
        self.assertTrue(combat.in_combat())
        scheduler = DefaultScheduler(combat)
        self.assertIs(scheduler.choose_opener(combat.get_current_char()), combat.chars[0])

        # 无其他主 C 时，破防后法兰塔保持高优先级；有其他爆发/猛攻位时让位
        combat2 = make_combat()
        combat2.team_manager.observe = Mock(
            return_value=(
                TeamSlot(char_name="Starborn", similarity=1.0),
                TeamSlot(char_name="Mitty", similarity=1.0),
                TeamSlot(char_name="Faridah", similarity=1.0),
            )
        )
        self.assertTrue(combat2.in_combat())
        faridah2 = combat2.require_char(Faridah)
        combat2.state.boss = BossState(present=True, broken=True)
        combat2.slot_state(combat2.chars[0]).last_perform_end = combat2.task.now + 1.0
        combat2.slot_state(combat2.chars[1]).last_perform_end = combat2.task.now + 2.0
        self.assertEqual(faridah2.get_switch_priority(), SwitchPriority.HIGH + 15)

        combat3 = make_combat()
        combat3.team_manager.observe = Mock(
            return_value=(
                TeamSlot(char_name="Mitty", similarity=1.0),
                TeamSlot(char_name="Faridah", similarity=1.0),
                TeamSlot(char_name="Morwyn", similarity=1.0),
            )
        )
        self.assertTrue(combat3.in_combat())
        faridah3 = combat3.require_char(Faridah)
        combat3.state.boss = BossState(present=True, broken=True)
        self.assertEqual(faridah3.get_switch_priority(), SwitchPriority.NO)

    def test_parry_event_age_uses_active_time_when_track_timers_disabled(self):
        combat = make_rotation_combat(Faridah)
        self.assertTrue(combat.in_combat())
        combat.state.set_policy(CombatPolicy(track_timers=False))
        faridah = combat.require_char(Faridah)
        defense = CombatFlashDefense(combat, FlashDefenseSettings(enabled=True))
        monitor = combat.flash_monitor = defense._make_monitor()

        with (
            patch.object(defense, "_is_game_foreground", return_value=True),
            patch.object(defense, "_send_flash_key", return_value=True),
        ):
            self.assertTrue(defense._execute_flash_defense("yellow", monitor=monitor))
            combat.task.now += 0.5
            self.assertEqual(combat.state.clock.now, 0.0)
            self.assertTrue(faridah.behavior._consume_recent_parry_event())

            self.assertTrue(defense._execute_flash_defense("yellow", monitor=monitor))
            combat.task.now += 1.6
            self.assertEqual(combat.state.clock.now, 0.0)
            self.assertFalse(faridah.behavior._consume_recent_parry_event())


if __name__ == "__main__":
    unittest.main()
