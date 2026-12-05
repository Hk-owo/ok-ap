import unittest
from unittest.mock import patch

from src.char.base_char import PerformResult, SkillCastResult
from src.combat.event_scheduler import EventDrivenScheduler
from src.combat.team_manager import TeamSlot
from src.image.combat_hud import BossState
from tests.test_combat_framework import make_combat


class TestRubyTeam(unittest.TestCase):
    def make_team(self, *names):
        combat = make_combat()
        combat.team_manager.observe.return_value = tuple(TeamSlot(char_name=name) for name in names)
        self.assertTrue(combat.in_combat())
        return combat

    def test_fire_team_starts_with_supplier_and_hands_off_to_starborn(self):
        combat = self.make_team("Starborn", "Ruby", "Terara")
        starborn, ruby, terara = combat.chars
        scheduler = EventDrivenScheduler(combat)
        scheduler.step()
        self.assertIs(combat.get_current_char(), terara)

        combat.state.element_marks["fire"] = 2
        with (patch.object(terara, "wait_action", return_value=True),
              patch.object(terara, "cast_skill_once") as cast):
            self.assertIs(terara.perform(ruby.team_action_for(terara)), PerformResult.COMPLETE)
        self.assertEqual([call.args[0] for call in cast.call_args_list], ["q", "e"])
        scheduler.process_events()
        self.assertIs(combat.consume_preempt().target, starborn)

    def test_fire_rotation_refills_around_burst(self):
        combat = self.make_team("Ruby", "HanYouyou", "Starborn")
        ruby = combat.chars[0]
        combat.state.element_marks.update(fire=4, lightning=1)
        actions = []

        def cast_once(key):
            actions.append(key)
            return SkillCastResult.CONFIRMED

        def cast_burst(key):
            actions.append(key)
            return True

        def fire(duration, **_kwargs):
            actions.append(duration)
            return True

        with (patch.object(ruby, "wait_action", return_value=True),
              patch.object(ruby, "action_frames", return_value=iter([combat.task.frame])),
              patch.object(ruby, "cast_skill_once", side_effect=cast_once),
              patch.object(ruby, "cast_skill", side_effect=cast_burst),
              patch.object(ruby, "hold_attack", side_effect=fire)):
            self.assertIs(ruby.perform(), PerformResult.COMPLETE)
        self.assertEqual(actions, ["q", "e", 4.0, "r", 10.0, "e", 4.0])

    def test_break_team_reserves_burst_and_switches_on_break_event(self):
        combat = self.make_team("Ruby", "Faridah", "Starborn")
        ruby, faridah, starborn = combat.chars
        combat.state.boss = BossState(present=True)
        combat.state.element_marks["fire"] = 2
        scheduler = EventDrivenScheduler(combat)
        self.assertIs(scheduler.choose_opener(ruby), starborn)
        with (patch.object(ruby, "wait_action", return_value=True),
              patch.object(ruby, "action_frames", return_value=iter([combat.task.frame])),
              patch.object(ruby, "cast_skill_once", return_value=SkillCastResult.CONFIRMED),
              patch.object(ruby, "hold_attack", return_value=True),
              patch.object(ruby, "cast_skill") as burst):
            self.assertIs(ruby.perform(), PerformResult.COMPLETE)
        burst.assert_not_called()
        combat.state.events.drain()
        combat.switch_to(faridah)
        with patch.object(combat, "on_switch_cooldown", return_value=False):
            faridah.emit("boss.broken")
            scheduler.process_events()
        self.assertIs(combat.consume_preempt().target, ruby)

    def test_interrupted_shooting_leaves_no_completion_event(self):
        combat = self.make_team("Ruby", "HanYouyou", "Starborn")
        ruby = combat.chars[0]
        combat.state.element_marks["fire"] = 2
        with (patch.object(ruby, "wait_action", return_value=True),
              patch.object(ruby, "cast_skill_once", return_value=SkillCastResult.CONFIRMED),
              patch.object(ruby, "hold_attack", return_value=False)):
            self.assertIs(ruby.perform(), PerformResult.RETRY)
        self.assertEqual(combat.state.events.drain(), [])

    def test_first_empty_read_stops_magazine_before_reload_can_restart_it(self):
        combat = self.make_team("Ruby", "HanYouyou", "Starborn")
        ruby = combat.chars[0]
        combat.state.element_marks["fire"] = 2
        interaction = combat.task.executor.interaction
        with (patch.object(ruby, "cast_skill_once", return_value=SkillCastResult.CONFIRMED),
              patch("src.char.ruby.ruby_ammo_empty", side_effect=[False, None, True, False]) as empty):
            self.assertTrue(ruby._shoot_magazine())
        self.assertEqual(empty.call_count, 3)
        interaction.mouse_down.assert_called_once_with(key="left")
        interaction.mouse_up.assert_called_once_with(key="left")

    def test_existing_ammo_fires_without_fire_marks_or_e(self):
        combat = self.make_team("Ruby", "HanYouyou", "Starborn")
        ruby = combat.chars[0]
        with (patch("src.char.ruby.ruby_ammo_empty", return_value=False),
              patch.object(ruby, "cast_skill_once", return_value=SkillCastResult.NOT_SENT) as cast,
              patch.object(ruby, "hold_attack", return_value=True) as hold):
            self.assertTrue(ruby._shoot_magazine(use_existing=True))
        cast.assert_not_called()
        hold.assert_called_once()
        self.assertEqual(hold.call_args.args, (ruby.MAGAZINE_FIRE_TIME,))

    def test_break_team_dispatches_luruka_short_support(self):
        combat = self.make_team("Luruka", "Ruby", "Cathbelle")
        luruka, ruby, cathbelle = combat.chars
        scheduler = EventDrivenScheduler(combat)
        self.assertIs(scheduler.choose_opener(ruby), luruka)
        with (patch.object(luruka, "prepare_support_turn", return_value=PerformResult.COMPLETE) as support,
              patch.object(luruka, "do_perform") as default):
            scheduler.step()
        support.assert_called_once_with()
        default.assert_not_called()
        self.assertIs(combat.get_current_char(), cathbelle)

    def test_role_match_uses_endow_then_break_with_each_characters_action(self):
        combat = self.make_team("Nono", "Ruby", "Katalua")
        nono, ruby, katalua = combat.chars
        scheduler = EventDrivenScheduler(combat)
        scheduler.step()
        self.assertIs(combat.get_current_char(), katalua)
        with patch.object(katalua, "do_perform") as own_action:
            scheduler.step()
        own_action.assert_called_once_with()
        self.assertIs(combat.get_current_char(), nono)
        with patch.object(nono, "do_perform") as own_action:
            scheduler.step()
        own_action.assert_called_once_with()
        self.assertIs(combat.get_current_char(), ruby)

    def test_unknown_teammates_use_generic_actions_and_slot_order(self):
        combat = self.make_team("Ruby", None, None)
        ruby, first, second = combat.chars
        scheduler = EventDrivenScheduler(combat)
        scheduler.step()
        self.assertIs(combat.get_current_char(), first)
        with patch.object(first, "do_perform") as own_action:
            scheduler.step()
        own_action.assert_called_once_with()
        self.assertIs(combat.get_current_char(), second)
