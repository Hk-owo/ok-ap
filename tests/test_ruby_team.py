import unittest
from unittest.mock import Mock, patch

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
        starborn, _, terara = combat.chars
        scheduler = EventDrivenScheduler(combat)
        scheduler.step()
        self.assertIs(combat.get_current_char(), terara)

        from src.combat.team_axis import RubyTeamAxis

        combat.state.element_marks["fire"] = 2
        axis = RubyTeamAxis(combat)
        with (patch.object(terara, "wait_action", return_value=True),
              patch.object(terara, "cast_skill_once") as cast):
            self.assertIs(terara.perform(axis.action_for(terara)), PerformResult.COMPLETE)
        self.assertEqual([call.args[0] for call in cast.call_args_list], ["q", "e"])
        scheduler.process_events()
        self.assertIs(combat.consume_preempt().target, starborn)

    def test_handoff_skips_support_on_observed_cooldown_then_restores_order(self):
        combat = self.make_team("Ruby", "HanYouyou", "Starborn")
        ruby, supplier, starborn = combat.chars
        combat.switch_to(supplier)
        crop = object()
        ocr = Mock()
        ocr.ocr.return_value = [[("15", 0.99)]]
        with (patch("src.combat.combat.valid_frame", return_value=True),
              patch("src.combat.combat.skill_e_cooldown_crop", return_value=crop),
              patch("src.combat.combat.skill_ready", return_value=False),
              patch.object(combat.task.executor, "ocr_lib", return_value=ocr, create=True)):
            combat.switch_to(ruby)
        ocr.ocr.assert_called_once_with(crop, det=False, cls=False)
        from src.combat.team_axis import RubyTeamAxis

        axis = RubyTeamAxis(combat)
        self.assertTrue(combat.skill_cooldown_blocks_turn(supplier))
        self.assertIs(axis._handoff_target(ruby, axis._team_order()), starborn)

        combat.task.now += 16
        combat.update_state()
        self.assertIs(axis._handoff_target(ruby, axis._team_order()), supplier)

    def test_all_supports_cooling_hold_ruby_until_first_ready(self):
        combat = self.make_team("Ruby", "HanYouyou", "Starborn")
        ruby, supplier, starborn = combat.chars
        scheduler = EventDrivenScheduler(combat)
        combat.state.timers.set(("skill_cd", supplier.index, "e"), 1.0)
        combat.state.timers.set(("skill_cd", starborn.index, "e"), 3.0)

        ruby.emit("ruby.rotation_ended")
        scheduler.process_events()
        self.assertIsNone(combat.consume_preempt())
        self.assertEqual(scheduler._stay_index, ruby.index)

        from src.combat.team_axis import RubyTeamAxis

        self.assertTrue(RubyTeamAxis(combat)._wait_handoff(ruby))
        ruby.emit("ruby.rotation_ended")
        scheduler.process_events()
        self.assertIs(combat.consume_preempt().target, supplier)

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
              patch.object(ruby, "action_frames", side_effect=lambda _: iter([combat.task.frame])),
              patch.object(ruby, "cast_skill_once", side_effect=cast_once),
              patch.object(ruby, "cast_skill", side_effect=cast_burst),
              patch.object(ruby, "_fire_rounds", side_effect=fire)):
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
              patch.object(ruby, "_fire_rounds", return_value=True),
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
              patch.object(ruby, "_ammo_count", return_value=4),
              patch.object(ruby, "cast_skill_once", return_value=SkillCastResult.CONFIRMED),
              patch.object(ruby, "_fire_rounds", return_value=False)):
            self.assertIs(ruby.perform(), PerformResult.RETRY)
        self.assertEqual(combat.state.events.drain(), [])

    def test_break_during_magazine_prioritizes_r_while_ammo_remains(self):
        combat = self.make_team("Ruby", "Faridah", "Starborn")
        ruby = combat.chars[0]
        combat.state.boss = BossState(present=True)
        combat.state.element_marks["fire"] = 2
        actions = []

        def frames(duration):
            for _ in range(int(duration * 20)):
                combat.task.now += 0.05
                yield combat.task.frame

        def click(**_):
            actions.append("attack")
            combat.state.boss = BossState(present=True, broken=True)

        def cast_burst(key):
            actions.append(key)
            combat.state.element_marks["fire"] = 0
            return True

        combat.task.click = Mock(side_effect=click)
        with (patch.object(ruby, "wait_action", return_value=True),
              patch.object(ruby, "action_frames", side_effect=frames),
              patch.object(ruby, "_ammo_count", side_effect=lambda _: 0 if "r" in actions else 4),
              patch.object(ruby, "skill_ready", return_value=True),
              patch.object(ruby, "cast_skill_once", return_value=SkillCastResult.CONFIRMED) as cast_once,
              patch.object(ruby, "cast_skill", side_effect=cast_burst)):
            self.assertIs(ruby.perform(), PerformResult.COMPLETE)
        self.assertEqual(actions[:3], ["attack", "r", "attack"])
        cast_once.assert_called_once_with("q")

    def test_first_empty_read_stops_magazine_before_reload_can_restart_it(self):
        combat = self.make_team("Ruby", "HanYouyou", "Starborn")
        ruby = combat.chars[0]
        combat.state.element_marks["fire"] = 2
        combat.task.click = Mock()
        interaction = combat.task.executor.interaction
        with (patch.object(ruby, "cast_skill_once", return_value=SkillCastResult.CONFIRMED),
              patch.object(ruby, "_ammo_count", side_effect=[4, None, 0, 1]) as empty):
            self.assertTrue(ruby._shoot_magazine())
        self.assertEqual(empty.call_count, 3)
        self.assertGreater(combat.task.click.call_count, 1)
        interaction.mouse_down.assert_not_called()

    def test_burst_fires_repeated_short_clicks(self):
        combat = self.make_team("Ruby", "HanYouyou", "Starborn")
        ruby = combat.chars[0]
        combat.task.click = Mock(return_value=True)
        with patch.object(ruby, "_ammo_count") as empty:
            self.assertTrue(ruby._fire_rounds(1.0))
        self.assertGreater(combat.task.click.call_count, 1)
        self.assertTrue(all(call.kwargs == {"down_time": ruby.ATTACK_DOWN_TIME}
                            for call in combat.task.click.call_args_list))
        empty.assert_not_called()
        combat.task.executor.interaction.mouse_down.assert_not_called()

    def test_magazine_waits_for_refill_and_keeps_firing_past_four_seconds_if_loaded(self):
        combat = self.make_team("Ruby", "HanYouyou", "Starborn")
        ruby = combat.chars[0]
        started = combat.task.active_time()
        clicks = []
        combat.task.click = Mock(side_effect=lambda **_: clicks.append(combat.task.active_time() - started))

        def ammo_count(_frame):
            elapsed = combat.task.active_time() - started
            if elapsed < 0.4 or elapsed >= 5.0:
                return 0
            return 5 if elapsed < 3.0 else 4

        with patch.object(ruby, "_ammo_count", side_effect=ammo_count) as read:
            self.assertTrue(ruby._fire_rounds(ruby.MAGAZINE_FIRE_TIME, stop_on_empty=True))
        self.assertGreaterEqual(clicks[0], 0.4)
        self.assertGreater(clicks[-1], ruby.MAGAZINE_FIRE_TIME)
        self.assertLess(clicks[-1], 5.0 + ruby.AMMO_SAMPLE_INTERVAL)
        self.assertLess(read.call_count, 24)

    def test_existing_ammo_fires_without_fire_marks_or_e(self):
        combat = self.make_team("Ruby", "HanYouyou", "Starborn")
        ruby = combat.chars[0]
        with (patch.object(ruby, "_ammo_count", return_value=4),
              patch.object(ruby, "cast_skill_once", return_value=SkillCastResult.NOT_SENT) as cast,
              patch.object(ruby, "_fire_rounds", return_value=True) as fire):
            self.assertTrue(ruby._shoot_magazine(use_existing=True))
        cast.assert_not_called()
        fire.assert_called_once_with(ruby.MAGAZINE_FIRE_TIME, stop_on_empty=True, prioritize_burst=False)

    def test_existing_ammo_can_be_followed_by_one_e_refill(self):
        combat = self.make_team("Ruby", "HanYouyou", "Starborn")
        ruby = combat.chars[0]
        combat.state.element_marks["fire"] = 2
        with (patch.object(ruby, "action_frames", return_value=iter([combat.task.frame])),
              patch.object(ruby, "_ammo_count", return_value=4),
              patch.object(ruby, "cast_skill_once", return_value=SkillCastResult.CONFIRMED) as cast,
              patch.object(ruby, "_fire_rounds", return_value=True) as fire):
            self.assertTrue(ruby._shoot_magazine(use_existing=True))
        cast.assert_called_once_with("e")
        self.assertEqual(fire.call_count, 2)

    def test_empty_magazine_falls_back_to_attack_when_e_is_not_sent(self):
        combat = self.make_team("Ruby", "Starborn", "Abby")
        ruby = combat.get_current_char()
        combat.state.element_marks["fire"] = 2
        with (patch.object(ruby, "action_frames", return_value=iter([combat.task.frame])),
              patch.object(ruby, "_ammo_count", return_value=0),
              patch.object(ruby, "cast_skill_once", return_value=SkillCastResult.NOT_SENT),
              patch.object(ruby, "normal_attack", return_value=True) as attack):
            self.assertTrue(ruby._shoot_magazine(use_existing=True, allow_heavy=True))
        attack.assert_called_once_with(3)

    def test_ammo_decreases_after_refill_restart_stall_timer(self):
        combat = self.make_team("Ruby", "Starborn", "Abby")
        ruby = combat.get_current_char()
        started = combat.task.active_time()
        clicks = []
        combat.task.click = Mock(side_effect=lambda **_: clicks.append(combat.task.active_time() - started))

        def ammo_count(_frame):
            elapsed = combat.task.active_time() - started
            return 2 if elapsed < 1 else max(0, 7 - int(elapsed))

        with patch.object(ruby, "_ammo_count", side_effect=ammo_count):
            self.assertTrue(ruby._fire_rounds(ruby.MAGAZINE_FIRE_TIME, stop_on_empty=True))
        self.assertGreater(clicks[-1], 6.5)
        self.assertLess(clicks[-1], 7.3)

    def test_interrupted_breaker_does_not_handoff_to_ruby(self):
        from src.combat.team_axis import RubyTeamAxis

        combat = self.make_team("Abby", "Anais", "Ruby")
        breaker, _, _ = combat.chars
        action = RubyTeamAxis(combat).action_for(breaker)
        with (patch.object(breaker, "cast_skill", return_value=False),
              patch.object(breaker, "normal_attack", return_value=False)):
            self.assertIs(breaker.perform(action), PerformResult.RETRY)
        self.assertEqual(combat.state.events.drain(), [])

    def test_luruka_holds_heavy_attack_for_two_seconds(self):
        combat = self.make_team("Luruka", "Ruby", "Cathbelle")
        luruka = combat.get_current_char()
        with (patch.object(luruka, "cast_skill_once", return_value=SkillCastResult.CONFIRMED),
              patch.object(luruka, "hold_attack", return_value=True) as hold):
            self.assertIs(luruka.prepare_support_turn(), PerformResult.COMPLETE)
        hold.assert_called_once_with(2.0, settle=0.25)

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
        _ruby, first, second = combat.chars
        scheduler = EventDrivenScheduler(combat)
        scheduler.step()
        self.assertIs(combat.get_current_char(), first)
        with patch.object(first, "do_perform") as own_action:
            scheduler.step()
        own_action.assert_called_once_with()
        self.assertIs(combat.get_current_char(), second)

    def test_heavy_reload_resamples_ammo_and_wait_handoff_catches_new_break(self):
        combat = self.make_team("Ruby", "Nono", "HanYouyou")
        ruby = combat.chars[0]
        combat.state.boss = BossState(present=True)
        combat.state.element_marks["fire"] = 0
        with (
            patch.object(ruby, "hold_attack", return_value=True),
            patch.object(ruby, "_ammo_count", return_value=4),
            patch.object(ruby, "_fire_rounds", return_value=True) as fire_rounds,
        ):
            self.assertTrue(ruby._shoot_magazine(allow_heavy=True, prioritize_burst=True))
        fire_rounds.assert_called_once()

        from src.combat.team_axis import RubyTeamAxis

        combat.state.boss = BossState(present=True, broken=True)
        with patch.object(ruby, "skill_ready", return_value=True):
            self.assertFalse(RubyTeamAxis(combat)._wait_handoff(ruby))

    def test_recognize_text_handles_empty_or_failing_ocr_and_wait_handoff_respects_burst_flag(self):
        combat = self.make_team("Ruby", "HanYouyou", "Starborn")
        ruby, han, starborn = combat.chars
        combat.task.executor.ocr_lib = Mock(return_value=Mock(ocr=Mock(return_value=[])))
        self.assertEqual(ruby._recognize_text(combat.task.frame), ("", 0.0))

        combat.task.executor.ocr_lib = Mock(side_effect=RuntimeError("ocr init failed"))
        self.assertEqual(ruby._recognize_text(combat.task.frame), ("", 0.0))

        from src.combat.team_axis import RubyTeamAxis

        axis = RubyTeamAxis(combat)
        combat.state.boss = BossState(present=True, broken=True)
        combat.state.timers.set(("skill_cd", han.index, "e"), 5.0)
        combat.state.timers.set(("skill_cd", starborn.index, "e"), 5.0)
        with (
            patch.object(ruby, "skill_ready", return_value=True) as skill_ready,
            patch.object(ruby, "action_frames", return_value=[combat.task.frame]),
        ):
            self.assertFalse(axis._wait_handoff(ruby, allow_burst_interrupt=False))
        skill_ready.assert_not_called()

        combat.state.timers.cancel(("skill_cd", han.index, "e"))
        with patch.object(ruby, "skill_ready", return_value=True):
            self.assertTrue(axis._wait_handoff(ruby, allow_burst_interrupt=False))
