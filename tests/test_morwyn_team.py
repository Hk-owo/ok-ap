import unittest
from unittest.mock import Mock, patch

from src.char.base_char import BaseChar, PerformResult, SkillCastResult
from src.char.metsa import Metsa
from src.char.mitty import Mitty
from src.char.morwyn import Morwyn
from src.combat.combat import NotInCombatException
from src.combat.event_scheduler import EventDrivenScheduler
from src.combat.team_manager import TeamSlot
from src.image.combat_hud import BossState
from tests.test_combat_framework import make_combat, make_rotation_combat


class TestMorwynTeam(unittest.TestCase):
    def test_support_e_cooldown_is_skipped_unless_burst_is_ready(self):
        combat = make_combat()
        combat.task.hud = (True, 2, 3)
        combat.team_manager.observe.return_value = tuple(
            TeamSlot(char_name=name) for name in ("Mitty", "Morwyn", "Lily")
        )
        self.assertTrue(combat.in_combat())
        from src.combat.team_axis import MorwynTeamAxis

        mitty, morwyn, lily = combat.chars
        axis = MorwynTeamAxis(combat)
        order = ("Mitty", "Lily")
        combat.state.timers.set(("skill_cd", lily.index, "e"), 5)
        self.assertIs(axis._handoff_target(mitty, order), morwyn)
        combat.slot_state(lily).burst_ready = True
        self.assertIs(axis._handoff_target(mitty, order), lily)

    def test_starborn_uses_q_first_only_in_matching_morwyn_team(self):
        for partner, matched in (("Mitty", True), ("Maple", False)):
            with self.subTest(partner=partner):
                combat = make_combat()
                combat.team_manager.observe.return_value = tuple(
                    TeamSlot(char_name=name) for name in ("Starborn", "Morwyn", partner)
                )
                self.assertTrue(combat.in_combat())
                starborn, _, _ = combat.chars
                scheduler = EventDrivenScheduler(combat)
                scheduler._opening = False
                with (patch.object(starborn, "wait_action", return_value=True),
                      patch.object(starborn, "cast_skill_once") as cast,
                      patch.object(starborn, "do_perform") as own_action):
                    scheduler.step()

                if matched:
                    self.assertEqual([call.args for call in cast.call_args_list], [("q",), ("e",)])
                    own_action.assert_not_called()
                else:
                    cast.assert_not_called()
                    own_action.assert_called_once_with()

    def test_default_event_axis_uses_wind_support_until_boss_breaks(self):
        combat = make_combat()
        combat.team_manager.observe.return_value = tuple(
            TeamSlot(char_name=name) for name in ("Mitty", "Morwyn", "Lily")
        )
        self.assertTrue(combat.in_combat())
        scheduler = EventDrivenScheduler(combat)
        mitty, morwyn, lily = combat.chars
        combat.state.boss = BossState(present=True)
        combat.state.element_marks["lightning"] = 2

        mitty.emit("mitty.marks_ready")
        scheduler.process_events()
        self.assertIs(combat.consume_preempt().target, lily)

        from src.combat.team_axis import MorwynTeamAxis

        combat.state.timers.set(("skill_cd", morwyn.index, "e"), 10)
        combat.state.boss = BossState(present=True, broken=True)
        axis = MorwynTeamAxis(combat)
        self.assertIs(axis._handoff_target(mitty, axis._team_order()), morwyn)
        mitty.emit("boss.broken")
        scheduler.process_events()
        self.assertIs(combat.consume_preempt().target, morwyn)

    def test_mitty_waits_for_morwyn_when_marks_are_ready(self):
        combat = make_combat()
        combat.task.hud = (True, 1, 3)
        combat.team_manager.observe.return_value = tuple(
            TeamSlot(char_name=name) for name in ("Mitty", "Morwyn", "Starborn")
        )
        with patch("src.combat.combat_state.read_element_marks", return_value={"lightning": 2, "wind": 2}):
            self.assertTrue(combat.in_combat())
            scheduler = EventDrivenScheduler(combat)
            scheduler.step()
            self.assertTrue(combat.on_switch_cooldown(combat.chars[1]))
            scheduler.step()

        self.assertEqual(combat.task.sent_keys, ["1", "2"])
        self.assertIs(combat.get_current_char(), combat.chars[1])

    def test_morwyn_stays_after_handoff_with_marks_until_skill_is_ready(self):
        combat = make_combat()
        combat.task.click = Mock()
        combat.team_manager.observe.return_value = tuple(
            TeamSlot(char_name=name) for name in ("Mitty", "Morwyn", "Lily")
        )
        marks = {"lightning": 2, "wind": 2}
        e_ready = False

        def skill_ready(_frame, key):
            return key == "e" and e_ready and "e" not in combat.task.sent_keys

        with (patch("src.combat.combat_state.read_element_marks", return_value=marks),
              patch("src.char.base_char.skill_ready", side_effect=skill_ready)):
            self.assertTrue(combat.in_combat())
            scheduler = EventDrivenScheduler(combat)
            scheduler.step()
            morwyn = combat.chars[1]
            self.assertIs(combat.get_current_char(), morwyn)

            for _ in range(3):
                scheduler.step()
                self.assertIs(combat.get_current_char(), morwyn)
            self.assertEqual(combat.task.sent_keys, ["2"])
            self.assertLess(morwyn.last_perform_end, 0)

            e_ready = True
            scheduler.step()
            self.assertEqual(combat.task.sent_keys[:2], ["2", "e"])
            self.assertGreaterEqual(morwyn.last_perform_end, 0)

    def test_morwyn_burst_rotation_uses_single_e_charges_around_r(self):
        combat = make_rotation_combat(Morwyn)
        self.assertTrue(combat.in_combat())
        task = combat.task
        task.click = Mock()

        def ready(frame, key):
            if key == "e":
                # 进场只有一层 E，R 施放后再补回一层。
                return task.sent_keys.count("e") <= task.sent_keys.count("r")
            return key not in task.sent_keys

        with (patch("src.char.base_char.skill_ready", side_effect=ready),
              patch("src.combat.combat_state.read_element_marks", return_value={"lightning": 2})):
            combat.get_current_char().perform()

        self.assertEqual(task.sent_keys, ["e", "r", "e"])
        self.assertEqual(task.click.call_count, 7)
        for call in task.click.call_args_list:
            self.assertEqual(call.kwargs.get("down_time"), Morwyn.ATTACK_DOWN_TIME)

    def test_morwyn_sustain_rotation_spends_two_e_without_forcing_filler(self):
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

        with (patch("src.char.base_char.skill_ready", side_effect=ready),
              patch("src.combat.combat_state.read_element_marks", return_value={"lightning": 2})):
            combat.get_current_char().perform()

        self.assertEqual(task.sent_keys, ["e", "e"])
        self.assertEqual(task.click.call_count, 7)

    def test_unsent_e_retries_without_finishing_the_rotation(self):
        combat = make_rotation_combat(Morwyn)
        self.assertTrue(combat.in_combat())
        morwyn = combat.get_current_char()
        combat.state.element_marks["lightning"] = 2
        with (patch.object(morwyn, "normal_attack", return_value=True),
              patch.object(morwyn, "action_frames", return_value=iter([combat.task.frame])),
              patch.object(morwyn, "skill_ready", side_effect=lambda key, **_: key == "e"),
              patch.object(morwyn, "cast_skill_once", return_value=SkillCastResult.NOT_SENT)):
            self.assertIs(morwyn.perform(), PerformResult.RETRY)
        self.assertEqual(combat.state.events.drain(), [])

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
                            EventDrivenScheduler(combat).step()
                    else:
                        EventDrivenScheduler(combat).step()

                task.click.assert_called_once()
                self.assertEqual(task.sent_keys, [])
                self.assertLess(combat.chars[0].last_perform_end, 0)

    def test_morwyn_follows_every_teammate_each_round_from_any_slot_and_opener(self):
        for size in (1, 2, 3):
            for morwyn_slot in range(size):
                for opener in range(size):
                    with self.subTest(size=size, morwyn=morwyn_slot, opener=opener):
                        combat = make_combat()
                        combat.task.hud = (True, opener, size)
                        slots = [TeamSlot() for _ in range(size)]
                        slots[morwyn_slot] = TeamSlot(char_name="Morwyn", similarity=1)
                        combat.team_manager.observe = Mock(return_value=slots)
                        turns = []

                        def act(char):
                            turns.append(char.index)
                            if len(turns) == size * 3:
                                char.task.battle_visible = False

                        with (patch.object(BaseChar, "do_perform", act),
                              patch.object(Morwyn, "do_perform", act)):
                            self.assertTrue(combat.combat_once())
                        for start in range(0, len(turns), size):
                            self.assertCountEqual(turns[start:start + size], range(size))
                            self.assertEqual(turns[start + size - 1], morwyn_slot)
                        if opener != morwyn_slot:
                            self.assertEqual(turns[0], opener)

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
            EventDrivenScheduler(combat).step()

        self.assertEqual(events[:3], ["r", "e", "q"])
        down, up, switch = events[3:]
        self.assertEqual((down[0], up[0], switch), ("left", "left", "2"))
        self.assertAlmostEqual(up[1] - down[1], Metsa.HEAVY_DOWN_TIME, delta=.051)

    def test_mitty_casts_skills_hold_attack_then_burst(self):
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
            EventDrivenScheduler(combat).step()

        self.assertEqual(events[:2], ["e", "q"])
        down, up, burst, switch = events[2:]
        self.assertEqual((down[0], up[0], burst, switch), ("left", "left", "r", "2"))
        self.assertAlmostEqual(up[1] - down[1], Mitty.HOLD_ATTACK_TIME, delta=.051)

    def test_morwyn_team_runs_metsa_mitty_morwyn_even_when_slotted_morwyn_mitty_metsa(self):
        combat = make_combat()
        combat.task.hud = (True, 0, 3)
        slots = [
            TeamSlot(char_name="Morwyn", similarity=1),
            TeamSlot(char_name="Mitty", similarity=1),
            TeamSlot(char_name="Metsa", similarity=1),
        ]
        combat.team_manager.observe = Mock(return_value=slots)
        order = []

        from src.combat.team_axis import MorwynTeamAxis

        def record_turn(char):
            order.append(type(char).__name__)
            if len(order) == 6:
                char.task.battle_visible = False

        with (patch.object(MorwynTeamAxis, "_support_turn", lambda _axis, char: record_turn(char)),
              patch.object(Morwyn, "do_perform", record_turn)):
            self.assertTrue(combat.combat_once())

        self.assertEqual(order, ["Metsa", "Mitty", "Morwyn", "Metsa", "Mitty", "Morwyn"])

    def test_unconfirmed_r_does_not_count_as_completed_output(self):
        combat = make_rotation_combat(Morwyn)
        combat.task.hud = (True, 2, 3)
        self.assertTrue(combat.in_combat())
        morwyn = combat.chars[2]
        marks = {"lightning": 2, "wind": 0, "fire": 0, "water": 0, "ice": 0, "earth": 0, "light": 0, "dark": 0}
        combat.state.element_marks.update(marks)
        combat.state._previous_marks = marks.copy()
        with (
            patch("src.combat.combat_state.read_element_marks", return_value=marks),
            patch.object(morwyn, "normal_attack", return_value=True) as normal_attack,
            patch.object(morwyn, "skill_ready", side_effect=lambda k, frame=None: k == "r"),
            patch.object(morwyn, "cast_skill", return_value=False) as cast_r,
        ):
            result = morwyn.perform()
        cast_r.assert_called_once_with("r")
        self.assertGreaterEqual(normal_attack.call_count, 2)
        self.assertIs(result, PerformResult.RETRY)


if __name__ == "__main__":
    unittest.main()
