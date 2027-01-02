import unittest
from unittest.mock import Mock, patch

from src.char.abby import Abby, AbbyBehavior
from src.char.base_char import SkillCastResult, SwitchPriority
from src.combat.combat_events import CombatEvent, FlashDefensePreempted
from src.combat.combat_policy import CombatPolicy
from src.combat.default_scheduler import DefaultScheduler
from src.combat.flash_defense import CombatFlashDefense, FlashDefenseSettings
from src.combat.team_manager import TeamSlot
from src.image.combat_hud import BossState
from tests.test_combat_framework import make_combat, make_rotation_combat


class TestAbby(unittest.TestCase):
    def test_switch_in_qte_rotation_without_marks_uses_q_e_gather_r_combo_and_refreshed_e(self):
        combat = make_combat()
        combat.task.hud = (True, 0, 3)
        slots = (
            TeamSlot(char_name="Starborn", similarity=1.0),
            TeamSlot(char_name="Mitty", similarity=1.0),
            TeamSlot(char_name="Abby", similarity=1.0),
        )
        combat.team_manager.observe = Mock(return_value=slots)
        self.assertTrue(combat.in_combat())

        abby = combat.require_char(Abby)
        combat.task.now += 0.2
        combat.task.hud = (True, 2, 3)
        combat.update_state()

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

        with (
            patch.object(abby, "skill_ready", side_effect=ready),
            patch.object(abby, "cast_skill", side_effect=cast_skill),
            patch.object(abby, "cast_skill_once", side_effect=cast_once),
            patch.object(
                abby,
                "hold_attack",
                side_effect=lambda dur, settle=0.0: actions.append(f"hold:{dur}") or True,
            ),
            patch.object(
                abby,
                "normal_attack",
                side_effect=lambda count=1, **_: actions.append(f"normal:{count}") or True,
            ),
        ):
            abby.perform()

        self.assertEqual(
            actions,
            [
                "hold:0.85",
                "q",
                "e",
                "hold:0.85",
                "r",
                *(["normal:1"] * 3),
                "hold:1.35",
                "e",
                "hold:0.85",
            ],
        )
        self.assertTrue(combat.state.timers.is_active(("team", "abby_dragon_breath")))

    def test_switch_in_qte_with_water_marks_casts_r_after_e_gather(self):
        combat = make_combat()
        combat.task.hud = (True, 0, 3)
        slots = (
            TeamSlot(char_name="Starborn", similarity=1.0),
            TeamSlot(char_name="Mitty", similarity=1.0),
            TeamSlot(char_name="Abby", similarity=1.0),
        )
        combat.team_manager.observe = Mock(return_value=slots)
        self.assertTrue(combat.in_combat())

        abby = combat.require_char(Abby)
        combat.task.now += 0.2
        combat.task.hud = (True, 2, 3)
        combat.update_state()
        combat.state.element_marks["water"] = 2

        actions = []

        def ready(key, *, frame=None):
            return key in ("q", "e", "r") and key not in actions

        with (
            patch.object(abby, "skill_ready", side_effect=ready),
            patch.object(abby, "cast_skill", side_effect=lambda key: actions.append(key) or True),
            patch.object(
                abby,
                "cast_skill_once",
                side_effect=lambda key, settle=0.35: actions.append(key) or SkillCastResult.CONFIRMED,
            ),
            patch.object(
                abby,
                "hold_attack",
                side_effect=lambda dur, settle=0.0: actions.append(f"hold:{dur}") or True,
            ),
            patch.object(
                abby,
                "normal_attack",
                side_effect=lambda count=1, **_: actions.append(f"normal:{count}") or True,
            ),
        ):
            abby.perform()

        self.assertEqual(
            actions,
            [
                "hold:0.85",
                "q",
                "e",
                "hold:0.85",
                "r",
                *(["normal:1"] * 3),
                "hold:1.35",
            ],
        )

    def test_on_field_without_qte_or_skills_gains_dragon_breath_before_charge3(self):
        combat = make_rotation_combat(Abby)
        self.assertTrue(combat.in_combat())
        abby = combat.require_char(Abby)
        actions = []

        with (
            patch.object(abby, "skill_ready", return_value=False),
            patch.object(
                abby,
                "hold_attack",
                side_effect=lambda dur, settle=0.0: actions.append(f"hold:{dur}") or True,
            ),
            patch.object(
                abby,
                "normal_attack",
                side_effect=lambda count=1, **_: actions.append(f"normal:{count}") or True,
            ),
        ):
            abby.perform()

        self.assertEqual(actions, [*(["normal:1"] * 2), "hold:0.85", *(["normal:1"] * 3), "hold:1.35"])

    def test_meta_overrides_combo_hits_and_hold_durations_and_rejects_invalid_hits(self):
        combat = make_rotation_combat(Abby)
        combat.meta = {
            **combat.meta,
            "abby_combo_hits": 4,
            "abby_charge3_hold": 1.5,
            "abby_gather_hold": 0.75,
        }
        self.assertTrue(combat.in_combat())
        abby = combat.require_char(Abby)
        actions = []

        with (
            patch.object(abby, "skill_ready", return_value=False),
            patch.object(
                abby,
                "hold_attack",
                side_effect=lambda dur, settle=0.0: actions.append(f"hold:{dur}") or True,
            ),
            patch.object(
                abby,
                "normal_attack",
                side_effect=lambda count=1, **_: actions.append(f"normal:{count}") or True,
            ),
        ):
            abby.perform()

        self.assertEqual(actions, [*(["normal:1"] * 2), "hold:0.75", *(["normal:1"] * 4), "hold:1.5"])

        combat.meta["abby_combo_hits"] = 5
        with self.assertRaises(ValueError):
            abby.behavior._combo_hits()

    def test_yellow_flash_parry_triggers_special_heavy3_and_preserves_other_events(self):
        combat = make_rotation_combat(Abby)
        self.assertTrue(combat.in_combat())
        abby = combat.require_char(Abby)
        defense = CombatFlashDefense(combat, FlashDefenseSettings(enabled=True))
        monitor = combat.flash_monitor = defense._make_monitor()
        actions = []

        def normal(count=1, **kwargs):
            actions.append(f"normal:{count}")
            if len(actions) == 4:
                self.assertTrue(defense._execute_flash_defense("yellow", monitor=monitor))
                combat.state.events.emit(CombatEvent(name="custom.keep", timestamp=combat.state.clock.now))
                combat.check_combat()
            return True

        with (
            patch.object(defense, "_is_game_foreground", return_value=True),
            patch.object(defense, "_send_flash_key", return_value=True),
            patch.object(abby, "skill_ready", return_value=False),
            patch.object(
                abby,
                "hold_attack",
                side_effect=lambda dur, settle=0.0: actions.append(f"hold:{dur}") or True,
            ),
            patch.object(abby, "normal_attack", side_effect=normal),
        ):
            with self.assertRaises(FlashDefensePreempted), combat.preempt_perform_on_flash():
                abby.perform()
            abby.perform()

        self.assertEqual(actions, [*(["normal:1"] * 2), "hold:0.85", "normal:1", "hold:0.85"])
        kept = combat.state.events.drain()
        self.assertEqual([ev.name for ev in kept], ["abby.gather_heavy_done", "custom.keep", "abby.parry_heavy3_done"])

    def test_fallback_dragon_breath_expires_and_invalidates_across_combats(self):
        combat = make_rotation_combat(Abby)
        self.assertTrue(combat.in_combat())
        combat.state.set_policy(CombatPolicy(track_timers=False))
        abby = combat.require_char(Abby)

        abby.behavior._mark_dragon_breath()
        self.assertTrue(abby.behavior._has_dragon_breath_active())

        combat.task.now += AbbyBehavior.DRAGON_BREATH_DURATION + 0.1
        self.assertEqual(combat.state.clock.now, 0.0)
        self.assertFalse(abby.behavior._has_dragon_breath_active())

        abby.behavior._mark_dragon_breath()
        self.assertTrue(abby.behavior._has_dragon_breath_active())
        combat.combat_end()
        self.assertFalse(abby.behavior._has_dragon_breath_active())

        combat.task.now += 1.0
        self.assertTrue(combat.in_combat())
        combat.state.set_policy(CombatPolicy(track_timers=False))
        self.assertIs(combat.require_char(Abby), abby)
        self.assertFalse(abby.behavior._has_dragon_breath_active())

    def test_abby_team_opener_and_broken_priority(self):
        combat = make_combat()
        combat.task.hud = (True, 2, 3)
        combat.team_manager.observe = Mock(
            return_value=(
                TeamSlot(char_name="Starborn", similarity=1.0),
                TeamSlot(char_name="Mitty", similarity=1.0),
                TeamSlot(char_name="Abby", similarity=1.0),
            )
        )
        self.assertTrue(combat.in_combat())
        scheduler = DefaultScheduler(combat)
        self.assertIs(scheduler.choose_opener(combat.get_current_char()), combat.chars[0])

        combat2 = make_combat()
        combat2.team_manager.observe = Mock(
            return_value=(
                TeamSlot(char_name="Starborn", similarity=1.0),
                TeamSlot(char_name="Mitty", similarity=1.0),
                TeamSlot(char_name="Abby", similarity=1.0),
            )
        )
        self.assertTrue(combat2.in_combat())
        abby2 = combat2.require_char(Abby)
        combat2.state.boss = BossState(present=True, broken=True)
        combat2.slot_state(combat2.chars[0]).last_perform_end = combat2.task.now + 1.0
        combat2.slot_state(combat2.chars[1]).last_perform_end = combat2.task.now + 2.0
        self.assertEqual(abby2.get_switch_priority(), SwitchPriority.HIGH + 15)

        combat3 = make_combat()
        combat3.team_manager.observe = Mock(
            return_value=(
                TeamSlot(char_name="Mitty", similarity=1.0),
                TeamSlot(char_name="Abby", similarity=1.0),
                TeamSlot(char_name="Peipei", similarity=1.0),
            )
        )
        self.assertTrue(combat3.in_combat())
        abby3 = combat3.require_char(Abby)
        combat3.state.boss = BossState(present=True, broken=True)
        self.assertEqual(abby3.get_switch_priority(), SwitchPriority.NO)

    def test_dual_breakers_do_not_mutually_yield_on_broken_boss(self):
        from src.char.cathbelle import Cathbelle

        combat = make_combat()
        combat.team_manager.observe = Mock(
            return_value=(
                TeamSlot(char_name="Abby", similarity=1.0),
                TeamSlot(char_name="Cathbelle", similarity=1.0),
                TeamSlot(char_name="Luruka", similarity=1.0),
            )
        )
        self.assertTrue(combat.in_combat())
        abby = combat.require_char(Abby)
        cath = combat.require_char(Cathbelle)
        combat.state.boss = BossState(present=True, broken=True)
        self.assertGreater(abby.get_switch_priority(), SwitchPriority.NO)
        self.assertGreater(cath.get_switch_priority(), SwitchPriority.NO)

    def test_solo_abby_continues_combos_across_subsequent_performs_after_max_field_duration(self):
        combat = make_rotation_combat(Abby)
        self.assertTrue(combat.in_combat())
        abby = combat.require_char(Abby)

        with (
            patch.object(abby, "skill_ready", return_value=False),
            patch.object(abby, "hold_attack", return_value=True),
            patch.object(abby, "normal_attack", return_value=True),
        ):
            abby.perform()

        combat.task.now += AbbyBehavior.MAX_FIELD_DURATION + 2.0
        actions = []
        with (
            patch.object(abby, "skill_ready", return_value=False),
            patch.object(
                abby,
                "hold_attack",
                side_effect=lambda dur, settle=0.0: actions.append(f"hold:{dur}") or True,
            ),
            patch.object(
                abby,
                "normal_attack",
                side_effect=lambda count=1, **_: actions.append(f"normal:{count}") or True,
            ),
        ):
            abby.perform()

        self.assertEqual(actions, [*(["normal:1"] * 3), "hold:1.35"])

        # 若正常切入首轮内已超时，仍应跳过后续普攻连段
        combat2 = make_combat()
        combat2.task.hud = (True, 0, 3)
        combat2.team_manager.observe = Mock(
            return_value=(
                TeamSlot(char_name="Starborn", similarity=1.0),
                TeamSlot(char_name="Mitty", similarity=1.0),
                TeamSlot(char_name="Abby", similarity=1.0),
            )
        )
        self.assertTrue(combat2.in_combat())
        abby2 = combat2.require_char(Abby)
        combat2.task.now += 0.2
        combat2.task.hud = (True, 2, 3)
        combat2.update_state()
        combat2.task.now += AbbyBehavior.MAX_FIELD_DURATION + 0.5

        actions2 = []
        with (
            patch.object(abby2, "skill_ready", return_value=False),
            patch.object(
                abby2,
                "hold_attack",
                side_effect=lambda dur, settle=0.0: actions2.append(f"hold:{dur}") or True,
            ),
            patch.object(
                abby2,
                "normal_attack",
                side_effect=lambda count=1, **_: actions2.append(f"normal:{count}") or True,
            ),
        ):
            abby2.perform()

        self.assertEqual(actions2, [])

    def test_abby_started_combo_finishes_even_if_turn_times_out_mid_combo(self):
        combat = make_rotation_combat(Abby)
        self.assertTrue(combat.in_combat())
        abby = combat.require_char(Abby)
        combat.task.now += AbbyBehavior.MAX_FIELD_DURATION - 2.0

        actions = []

        def normal_and_timeout(count=1, **_):
            actions.append(f"normal:{count}")
            combat.task.now += 3.0
            return True

        with (
            patch.object(abby, "skill_ready", return_value=False),
            patch.object(abby.behavior, "_has_dragon_breath_active", return_value=True),
            patch.object(abby, "normal_attack", side_effect=normal_and_timeout),
            patch.object(
                abby,
                "hold_attack",
                side_effect=lambda dur, settle=0.0: actions.append(f"hold:{dur}") or True,
            ),
        ):
            abby.perform()

        self.assertEqual(actions, [*(["normal:1"] * 3), "hold:1.35"])

    def test_perform_e_gather_heavy_keeps_uninterruptible_during_heavy_hold(self):
        from src.combat.combat_events import InterruptKind

        combat = make_rotation_combat(Abby)
        self.assertTrue(combat.in_combat())
        abby = combat.require_char(Abby)
        blocked_during_heavy = []

        def check_hold(dur, settle=0.0):
            blocked_during_heavy.append(combat.blocked_interrupts)
            return True

        with (
            patch.object(abby, "skill_ready", return_value=True),
            patch.object(abby, "cast_skill", return_value=True),
            patch.object(abby, "hold_attack", side_effect=check_hold),
        ):
            self.assertTrue(abby._perform_e_gather_heavy())

        self.assertEqual(blocked_during_heavy, [InterruptKind.ALL])

    def test_default_scheduler_prioritizes_abby_when_boss_broken_without_other_carry(self):
        combat = make_combat()
        combat.task.hud = (True, 2, 3)
        combat.team_manager.observe = Mock(
            return_value=(
                TeamSlot(char_name="Starborn", similarity=1.0),
                TeamSlot(char_name="Mitty", similarity=1.0),
                TeamSlot(char_name="Abby", similarity=1.0),
            )
        )
        self.assertTrue(combat.in_combat())
        abby = combat.require_char(Abby)
        combat.slot_state(combat.chars[0]).last_perform_end = combat.task.now + 0.5
        combat.slot_state(combat.chars[1]).last_perform_end = combat.task.now + 1.0
        combat.state.boss = BossState(present=True, broken=True)

        scheduler = DefaultScheduler(combat)
        combat._scheduler = scheduler
        behavior = scheduler.behavior_for(abby)
        self.assertEqual(behavior.get_switch_priority(), SwitchPriority.HIGH + 15)
        combat.state.boss = BossState(present=True, broken=False)
        self.assertLess(behavior.get_switch_priority(), SwitchPriority.HIGH + 15)

    def test_default_scheduler_selects_other_carry_when_boss_broken(self):
        combat = make_combat()
        combat.task.hud = (True, 1, 3)
        combat.team_manager.observe = Mock(
            return_value=(
                TeamSlot(char_name="Mitty", similarity=1.0),
                TeamSlot(char_name="Abby", similarity=1.0),
                TeamSlot(char_name="Peipei", similarity=1.0),
            )
        )
        self.assertTrue(combat.in_combat())
        abby = combat.require_char(Abby)
        peipei = combat.chars[2]
        combat.slot_state(combat.chars[0]).last_perform_end = combat.task.now + 0.5
        combat.state.boss = BossState(present=True, broken=True)

        scheduler = DefaultScheduler(combat)
        combat._scheduler = scheduler
        self.assertIs(scheduler.choose_switch_target(abby), peipei)

    def test_cast_e_for_heavy_waits_for_e_cancel_frame_from_actual_press(self):
        combat = make_rotation_combat(Abby)
        self.assertTrue(combat.in_combat())
        abby = combat.require_char(Abby)
        beh = abby.behavior
        assert isinstance(beh, AbbyBehavior)
        waits: list[float] = []

        def fake_cast_e(_key):
            combat.task.now += 0.80
            abby._last_cast_press_time = combat.task.now
            combat.task.now += 0.05
            return True

        with (
            patch.object(abby, "skill_ready", return_value=True),
            patch.object(abby, "cast_skill", side_effect=fake_cast_e),
            patch.object(abby, "wait_action", side_effect=lambda sec: waits.append(sec) or True),
        ):
            beh.op_cast_e_for_heavy()

        self.assertEqual(len(waits), 1)
        self.assertAlmostEqual(waits[0], beh.E_CANCEL_SETTLE - 0.05, places=3)
