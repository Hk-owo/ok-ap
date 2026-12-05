from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ok import TaskDisabledException

from src.char.base_char import PerformResult, SkillCastResult
from src.char.starborn import Starborn
from src.char.tushan_xiaoyu import TushanXiaoyu
from src.combat import (
    AxisRule,
    BaseChar,
    CharDeadException,
    Combat,
    CombatScene,
    DefaultScheduler,
    InterruptKind,
    NotInCombatException,
    PreemptBlockedError,
    TeamManager,
)
from src.combat.team_manager import TeamSlot
from src.combat.peipei_axis import STAND_META, PeipeiStandScheduler
from src.core.base_game_task import BaseGameTask
from src.image.combat_hud import BossState
from src.image.xiaoyu_fan import FanReading


class EventTestTask(BaseGameTask):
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


def make_combat(meta=None, slots=None, task=None):
    task = EventTestTask() if task is None else task
    manager = TeamManager()
    manager.team_state = lambda frame: task.hud
    if slots is None:
        slots = (TeamSlot(), TeamSlot(), TeamSlot(char_name="Starborn"))
    manager.observe = Mock(return_value=slots)
    if meta is None:
        meta = {"scheduler": DefaultScheduler, "chars": (None, None, None)}
    return Combat(task, meta, team_manager=manager)


class TestUninterruptibleAndGuards(unittest.TestCase):
    def test_uninterruptible_defaults_to_all_and_supports_selective_unblocking(self):
        combat = make_combat()
        self.assertTrue(combat.in_combat())
        char = combat.chars[0]
        self.assertEqual(char.blocked_interrupts, InterruptKind.NONE)

        with char.uninterruptible():
            self.assertEqual(char.blocked_interrupts, InterruptKind.ALL)
            self.assertTrue(char.is_interrupt_blocked(InterruptKind.PREEMPT))
            self.assertTrue(char.is_interrupt_blocked(InterruptKind.FRAME_ACTION))
            self.assertTrue(char.is_interrupt_blocked(InterruptKind.SWITCH))

            with char.uninterruptible(InterruptKind.PREEMPT):
                self.assertEqual(char.blocked_interrupts, InterruptKind.ALL)

        self.assertEqual(char.blocked_interrupts, InterruptKind.NONE)

        with char.uninterruptible(frame_action=False):
            self.assertTrue(char.is_interrupt_blocked(InterruptKind.PREEMPT))
            self.assertFalse(char.is_interrupt_blocked(InterruptKind.FRAME_ACTION))
            self.assertTrue(char.is_interrupt_blocked(InterruptKind.SWITCH))

        with char.uninterruptible(InterruptKind.PREEMPT):
            self.assertTrue(char.is_interrupt_blocked(InterruptKind.PREEMPT))
            self.assertFalse(char.is_interrupt_blocked(InterruptKind.FRAME_ACTION))
            self.assertFalse(char.is_interrupt_blocked(InterruptKind.SWITCH))

        try:
            with char.uninterruptible():
                raise ValueError("boom")
        except ValueError:
            pass
        self.assertEqual(char.blocked_interrupts, InterruptKind.NONE)

    def test_frame_action_blocked_by_default_and_allowed_when_selective(self):
        combat = make_combat()
        self.assertTrue(combat.in_combat())
        char = combat.chars[0]
        scheduler = DefaultScheduler(combat)
        combat.frame_action = scheduler._on_frame

        with (
            patch("src.combat.combat_state.read_element_marks", return_value={}),
            patch("src.combat.combat_state.read_boss_state", return_value=BossState(can_break_shield=True)),
        ):
            combat.update_state()
            with char.uninterruptible():
                self.assertFalse(combat.handle_frame_action())
                self.assertEqual(combat.task.sent_keys, [])

            with char.uninterruptible(frame_action=False):
                self.assertTrue(combat.handle_frame_action())
                self.assertEqual(combat.task.sent_keys, ["f"])

    def test_switch_to_guard_blocks_switch_unless_selective_switch_false(self):
        combat = make_combat()
        self.assertTrue(combat.in_combat())
        char = combat.chars[0]
        target = combat.chars[2]

        with char.uninterruptible():
            with self.assertRaises(PreemptBlockedError):
                combat.switch_to(target)

        with char.uninterruptible(switch=False):
            switched = combat.switch_to(target)
            self.assertIs(switched, target)

    def test_hold_attack_cannot_be_preempted_while_uninterruptible_and_yields_after(self):
        class GuardedHeavyChar(BaseChar):
            def __init__(self, combat, index, **kwargs):
                super().__init__(combat, index, **kwargs)
                self.after_heavy_reached = False

            def do_perform(self) -> None:
                with self.uninterruptible():
                    self.hold_attack(0.20)
                for _ in self.action_frames(5.0):
                    self.after_heavy_reached = True

        meta = {
            "scheduler": DefaultScheduler,
            "chars": (None, None, None),
            "axis_rules": (
                AxisRule(
                    name="switch_on_tick",
                    event="heavy_tick",
                    target=Starborn,
                    switch=True,
                ),
            ),
        }
        combat = make_combat(meta=meta, slots=(TeamSlot(), TeamSlot(), TeamSlot(char_name="Starborn")))
        combat.team_manager.factory.default_char_cls = GuardedHeavyChar
        self.assertTrue(combat.in_combat())
        char = combat.chars[0]
        scheduler = DefaultScheduler(combat)
        combat.frame_action = scheduler._on_frame

        combat.state.timers.set("trigger", 0.08, on_expire=lambda: char.emit("heavy_tick"))
        with patch(
            "src.combat.combat_state.read_boss_state",
            side_effect=lambda _frame: BossState(can_break_shield=char.is_interrupt_blocked(InterruptKind.FRAME_ACTION)),
        ):
            scheduler.step()

        # hold_attack finished cleanly without mid-hold mouse_up or F-key interruption,
        # and once uninterruptible() exited, the queued preempt yielded before after_heavy_reached
        # and switched to Starborn.
        interaction = combat.task.executor.interaction
        interaction.mouse_down.assert_called_once_with(key="left")
        interaction.mouse_up.assert_called_once_with(key="left")
        self.assertFalse(char.after_heavy_reached)
        self.assertNotIn("f", combat.task.sent_keys)
        self.assertIs(combat.get_current_char(), combat.chars[2])
        self.assertLess(char.last_perform_end, 0)

    def test_system_exceptions_still_abort_inside_uninterruptible(self):
        for exc_cls, setup in (
            (NotInCombatException, lambda combat: setattr(combat.task, "battle_visible", False)),
            (CharDeadException, lambda combat: (setattr(combat.task, "battle_visible", False), setattr(combat, "is_char_dead", lambda: True))),
            (TaskDisabledException, lambda combat: setattr(combat.task, "next_frame", Mock(side_effect=TaskDisabledException()))),
        ):
            with self.subTest(exc_cls=exc_cls.__name__):
                combat = make_combat()
                self.assertTrue(combat.in_combat())
                char = combat.chars[0]
                setup(combat)
                with self.assertRaises(exc_cls):
                    with char.uninterruptible():
                        for _ in char.action_frames(1.0):
                            pass
                self.assertEqual(char.blocked_interrupts, InterruptKind.NONE)

    def test_timer_on_expire_in_sleep_check_never_calls_switch_to_reentrantly(self):
        switch_calls_during_sleep = []

        class SleepChar(BaseChar):
            def do_perform(self) -> None:
                self.timers.set("swap", 0.05, on_expire=lambda: self.emit("timer_swap"))
                for _ in self.action_frames(1.0):
                    pass

        meta = {
            "scheduler": DefaultScheduler,
            "chars": (None, None, None),
            "axis_rules": (
                AxisRule(name="swap_on_timer", event="timer_swap", target=Starborn, switch=True),
            ),
        }
        combat = make_combat(meta=meta)
        combat.team_manager.factory.default_char_cls = SleepChar
        self.assertTrue(combat.in_combat())

        orig_switch_to = combat.switch_to
        in_sleep_check = False

        orig_sleep_check = combat.sleep_check

        def tracked_sleep_check():
            nonlocal in_sleep_check
            in_sleep_check = True
            try:
                return orig_sleep_check()
            finally:
                in_sleep_check = False

        def tracked_switch_to(*args, **kwargs):
            switch_calls_during_sleep.append(in_sleep_check)
            return orig_switch_to(*args, **kwargs)

        combat.sleep_check = tracked_sleep_check
        combat.switch_to = tracked_switch_to

        scheduler = DefaultScheduler(combat)
        combat.frame_action = scheduler._on_frame
        scheduler.step()

        self.assertEqual(switch_calls_during_sleep, [False])
        self.assertIs(combat.get_current_char(), combat.chars[2])

    def test_absent_or_current_rule_target_does_not_interrupt_and_slot_change_clears_stale_preempt(self):
        from src.char.maple import Maple
        from src.char.symphoria import Symphoria

        class LoopChar(BaseChar):
            def __init__(self, combat, index, **kwargs):
                super().__init__(combat, index, **kwargs)
                self.completed = False

            def do_perform(self) -> None:
                self.emit("missing_target_ev")
                self.emit("self_target_ev")
                for _ in self.action_frames(0.1):
                    pass
                self.completed = True

        meta = {
            "scheduler": DefaultScheduler,
            "chars": (None, None, None),
            "axis_rules": (
                AxisRule(name="missing", event="missing_target_ev", target=Maple, switch=True),
                AxisRule(name="self", event="self_target_ev", target=LoopChar, switch=True),
            ),
        }
        combat = make_combat(meta=meta)
        combat.team_manager.factory.default_char_cls = LoopChar
        self.assertTrue(combat.in_combat())
        char = combat.chars[0]
        scheduler = DefaultScheduler(combat)
        combat.frame_action = scheduler._on_frame
        scheduler._opening = False

        scheduler.step()
        self.assertTrue(char.completed)
        self.assertIsNone(combat.state.pending_preempt)

        # Changing slots clears stale pending_preempt
        combat.request_preempt(combat.chars[2], reason="stale")
        self.assertIsNotNone(combat.state.pending_preempt)
        combat.task.hud = (True, 2, 3)
        combat.update_state()
        self.assertIsNone(combat.state.pending_preempt)

        # Preempted RoleAssault must NOT emit role.dps_done
        combat2 = make_combat(slots=(TeamSlot(char_name="Symphoria"), TeamSlot(), TeamSlot(char_name="Starborn")))
        self.assertTrue(combat2.in_combat())
        assault = combat2.chars[0]
        self.assertIsInstance(assault, Symphoria)
        combat2.request_preempt(combat2.chars[2], reason="preempt")
        with patch.object(assault, "cast_rotation"):
            assault.perform()
        self.assertEqual(combat2.state.events.drain(), [])

    def test_resolve_switch_target_requires_object_identity_and_slot_change_drops_stale_slot_events(self):
        from src.combat.combat_events import CombatEvent

        combat = make_combat(slots=(TeamSlot(char_name="Starborn"), TeamSlot(), TeamSlot()))
        self.assertTrue(combat.in_combat())
        scheduler = DefaultScheduler(combat)
        current = combat.chars[0]
        live_ally = combat.chars[1]
        stale_equal_ally = BaseChar(combat, live_ally.index, char_name=live_ally.char_name)
        self.assertEqual(stale_equal_ally, live_ally)
        self.assertIsNot(stale_equal_ally, live_ally)

        self.assertIs(scheduler._resolve_switch_target(current, live_ally), live_ally)
        self.assertIsNone(scheduler._resolve_switch_target(current, stale_equal_ally))

        # Slot change drops stale events from previous_index (0) but keeps global events (source_index=None)
        current.emit("combat.flash_red")
        combat.state.events.emit(CombatEvent(name="boss.broken", source_index=None, timestamp=1.0))
        combat.task.hud = (True, 1, 3)
        combat.update_state()
        remaining_names = [ev.name for ev in combat.state.events.drain()]
        self.assertEqual(remaining_names, ["boss.broken"])

    def test_event_switch_to_cancels_when_manual_override_takes_third_slot(self):
        post_action = Mock()
        combat = make_combat(slots=(TeamSlot(char_name="Starborn"), TeamSlot(), TeamSlot()))
        self.assertTrue(combat.in_combat())
        scheduler = DefaultScheduler(combat)
        scheduler._opening = False

        # Event rule requests switching from slot 0 -> slot 2 with post_action
        combat.request_preempt(combat.chars[2], reason="event", post_action=post_action)

        # Simulate operator manually switching to slot 1 before slot 2 appears
        def manual_override_on_key(key, down_time=0.02):
            combat.task.sent_keys.append(key)
            combat.task.hud = (True, 1, 3)

        combat.task.send_key = manual_override_on_key
        scheduler.step()

        self.assertIs(combat.get_current_char(), combat.chars[1])
        post_action.assert_not_called()


class TestPeipeiEventDrivenAxis(unittest.TestCase):
    def test_team_scheduler_hands_off_from_breaker_to_peipei(self):
        combat = make_combat(slots=(TeamSlot(char_name="Nono"), TeamSlot(char_name="Peipei"), TeamSlot()))
        self.assertTrue(combat.in_combat())
        breaker, peipei, _ = combat.chars
        scheduler = DefaultScheduler(combat)
        scheduler._opening = False
        combat.state.boss = BossState(broken=True, present=True)
        combat.state.hud_visible = True

        with (patch.object(breaker, "perform") as perform,
              patch.object(combat, "switch_to") as switch_to):
            scheduler._on_frame()
            scheduler.step()
        perform.assert_not_called()
        switch_to.assert_called_once_with(peipei, post_action=None, abort_on_unexpected_switch=True)

    def test_confirmed_break_uses_short_combo_and_unconfirmed_cast_does_not_open_window(self):
        for result, expected_combo, heavy_count in (
            (SkillCastResult.CONFIRMED, [2, 2], 4),
            (SkillCastResult.SENT, [2], 0),
        ):
            with self.subTest(result=result):
                combat = make_combat(slots=(TeamSlot(char_name="Peipei"), TeamSlot(), TeamSlot(char_name="Starborn")))
                self.assertTrue(combat.in_combat())
                combat.state.boss = BossState(broken=True, present=True)
                peipei = combat.chars[0]
                casts = [result, SkillCastResult.NOT_SENT]
                if result is SkillCastResult.SENT:
                    casts.append(SkillCastResult.NOT_SENT)
                with (patch.object(peipei, "cast_skill_once", side_effect=casts),
                      patch.object(peipei, "wait_action", return_value=True),
                      patch.object(peipei, "normal_attack", return_value=True) as normal,
                      patch.object(peipei, "hold_attack", return_value=True) as heavy):
                    self.assertIs(peipei.perform(), PerformResult.COMPLETE)
                self.assertEqual([call.args[0] for call in normal.call_args_list], expected_combo)
                self.assertEqual(heavy.call_count, heavy_count)

    def test_interrupted_heavy_retries_and_keeps_confirmed_enhancement(self):
        combat = make_combat(slots=(TeamSlot(char_name="Peipei"), TeamSlot(), TeamSlot(char_name="Starborn")))
        self.assertTrue(combat.in_combat())
        peipei = combat.chars[0]
        scheduler = DefaultScheduler(combat)
        scheduler._opening = False
        events = []
        original_emit = peipei.emit

        def emit(name, **payload):
            events.append(name)
            return original_emit(name, **payload)

        def cast(key):
            return SkillCastResult.CONFIRMED if key == "e" else SkillCastResult.NOT_SENT

        window = ("buff", peipei.index, "peipei.enhancement")
        with (patch.object(peipei, "emit", side_effect=emit),
              patch.object(peipei, "cast_skill_once", side_effect=cast) as cast_skill,
              patch.object(peipei, "normal_attack", return_value=True) as normal,
              patch.object(peipei, "hold_attack", side_effect=[False, True, True, True, True]),
              patch.object(peipei, "wait_action", return_value=True),
              patch.object(combat, "switch_to") as switch_to):
            scheduler.step()
            switch_to.assert_not_called()
            self.assertEqual(peipei.last_perform_end, -1)
            self.assertTrue(peipei.timers.is_active(window))
            self.assertEqual(events, ["action.interrupted"])

            scheduler.step()
            switch_to.assert_called_once()
            self.assertGreater(peipei.last_perform_end, 0)
            self.assertEqual([call.args[0] for call in cast_skill.call_args_list], ["q", "e", "r"])
            self.assertEqual([call.args[0] for call in normal.call_args_list], [3] * 5)
            self.assertEqual(events, ["action.interrupted", "action.recovered",
                                      "peipei.burst_ended", "role.dps_done"])

    def test_pending_event_switch_takes_precedence_over_retry(self):
        combat = make_combat(slots=(TeamSlot(char_name="Peipei"), TeamSlot(), TeamSlot(char_name="Starborn")))
        self.assertTrue(combat.in_combat())
        peipei, _, target = combat.chars
        scheduler = DefaultScheduler(combat)
        scheduler._opening = False

        def interrupted():
            combat.request_preempt(target, priority=20)
            return PerformResult.RETRY

        with (patch.object(peipei, "do_perform", side_effect=interrupted),
              patch.object(combat, "switch_to") as switch_to):
            scheduler.step()
        switch_to.assert_called_once_with(target, post_action=None, abort_on_unexpected_switch=True)
        self.assertEqual(peipei.last_perform_end, -1)


class TestPeipeiStandAxis(unittest.TestCase):
    def setUp(self):
        self.combat = make_combat(meta=STAND_META, slots=(
            TeamSlot(char_name="Luruka"), TeamSlot(char_name="Peipei"), TeamSlot(char_name="Abby"),
        ))
        self.assertTrue(self.combat.in_combat())
        self.support, self.peipei, self.breaker = self.combat.chars
        self.scheduler = PeipeiStandScheduler(self.combat)

    def test_setup_hands_off_to_peipei_who_stays_when_no_other_work_is_due(self):
        self.assertIs(self.scheduler.choose_opener(self.peipei), self.support)
        self.support.emit("role.endow_ready")
        self.scheduler.process_events()
        self.assertIs(self.combat.consume_preempt().target, self.peipei)

        self.combat.state.set_current(self.peipei.index, self.combat.task.active_time())
        self.peipei.emit("peipei.burst_ended")
        self.peipei.emit("role.dps_done")
        self.scheduler.process_events()
        self.scheduler.process_events()
        self.assertIsNone(self.combat.consume_preempt())
        self.assertIsNone(self.scheduler.choose_switch_target(self.peipei))

    def test_fury_handoff_is_once_per_phase_and_returns_to_peipei(self):
        self.combat.state.set_current(self.peipei.index, self.combat.task.active_time())
        self.combat.state.hud_visible = True
        self.combat.state.boss = BossState(present=True, fury=True)
        self.peipei.emit("peipei.burst_ended")
        self.scheduler.process_events()
        self.scheduler.process_events()
        self.assertIs(self.combat.consume_preempt().target, self.breaker)

        self.combat.state.set_current(self.breaker.index, self.combat.task.active_time())
        self.scheduler._on_frame()
        self.combat.task.now += self.combat.switch_cd + 0.1
        self.breaker.emit("role.break_done")
        self.scheduler.process_events()
        self.assertIs(self.combat.consume_preempt().target, self.peipei)

        self.combat.state.set_current(self.peipei.index, self.combat.task.active_time())
        self.peipei.emit("peipei.burst_ended")
        self.scheduler.process_events()
        self.scheduler.process_events()
        self.assertIsNone(self.combat.consume_preempt())

    def test_support_refresh_waits_for_the_break_window_to_end(self):
        self.combat.state.set_current(self.peipei.index, self.combat.task.active_time())
        self.combat.task.now += self.scheduler.SUPPORT_REFRESH_INTERVAL + 1
        self.combat.state.boss = BossState(present=True, broken=True)
        self.peipei.emit("peipei.burst_ended")
        self.scheduler.process_events()
        self.assertIsNone(self.combat.consume_preempt())

        self.combat.state.boss = BossState(present=True)
        self.peipei.emit("peipei.burst_ended")
        self.scheduler.process_events()
        self.scheduler.process_events()
        self.assertIs(self.combat.consume_preempt().target, self.support)


class TestXiaoyuEventDrivenAxis(unittest.TestCase):
    def test_xiaoyu_default_axis_emits_events_and_finishes_bond(self):
        combat = make_combat(slots=(TeamSlot(char_name="TushanXiaoyu"), TeamSlot(), TeamSlot(char_name="Starborn")))
        self.assertTrue(combat.in_combat())
        xiaoyu = combat.chars[0]
        self.assertIsInstance(xiaoyu, TushanXiaoyu)

        emitted = []
        orig_emit = xiaoyu.emit

        def record_emit(name, **payload):
            emitted.append(name)
            return orig_emit(name, **payload)

        xiaoyu.emit = record_emit

        fans = [
            FanReading(angle=15.0, lit=False),
            FanReading(angle=45.0, lit=True),
            FanReading(angle=45.0, lit=True),
            FanReading(angle=60.0, lit=False),
            FanReading(angle=60.0, lit=False),
        ]

        def next_fan(_frame):
            return fans.pop(0) if fans else FanReading(angle=60.0, lit=False)

        def fake_cast_rotation():
            return True

        scheduler = DefaultScheduler(combat)
        combat.frame_action = scheduler._on_frame
        combat.task.hud = (True, 0, 3)

        with (
            patch.object(TushanXiaoyu, "cast_rotation", side_effect=fake_cast_rotation),
            patch("src.char.tushan_xiaoyu.read_xiaoyu_fan", side_effect=next_fan),
            patch("src.char.base_char.skill_ready", return_value=False),
        ):
            # Force bond_key expiration immediately when fans are empty
            orig_set_until = xiaoyu.timers.set_until

            def quick_bond_set_until(key, expires_at, **kwargs):
                if key == ("buff", xiaoyu.index, "bond"):
                    return orig_set_until(key, xiaoyu.clock.now, **kwargs)
                return orig_set_until(key, expires_at, **kwargs)

            xiaoyu.timers.set_until = quick_bond_set_until
            scheduler._opening = False
            scheduler.step()

        self.assertIn("xiaoyu.burst_started", emitted)
        self.assertIn("xiaoyu.bond_started", emitted)
        self.assertIn("xiaoyu.bond_ended", emitted)
        self.assertGreater(xiaoyu.last_perform_end, 0)
        self.assertIs(combat.get_current_char(), combat.chars[1])

    def test_external_meta_axis_preempts_xiaoyu_on_bond_started_and_keeps_bond_timer_frozen_off_hud(self):
        meta = {
            "scheduler": DefaultScheduler,
            "chars": (TushanXiaoyu, None, Starborn),
            "axis_rules": (
                AxisRule(name="xiaoyu.default_bond_end", event="xiaoyu.bond_ended", enabled=False),
                AxisRule(
                    name="quickswap_on_bond",
                    event="xiaoyu.bond_started",
                    target=Starborn,
                    switch=True,
                    priority=10,
                ),
            ),
        }
        combat = make_combat(
            meta=meta,
            slots=(TeamSlot(char_name="TushanXiaoyu"), TeamSlot(), TeamSlot(char_name="Starborn")),
        )
        self.assertTrue(combat.in_combat())
        xiaoyu = combat.chars[0]
        bond_key = ("buff", xiaoyu.index, "bond")

        fans = [
            FanReading(angle=45.0, lit=True),
            FanReading(angle=45.0, lit=True),
            FanReading(angle=45.0, lit=True),
        ]

        def next_fan(_frame):
            return fans.pop(0) if fans else FanReading(angle=45.0, lit=True)

        scheduler = DefaultScheduler(combat)
        combat.frame_action = scheduler._on_frame
        scheduler._opening = False

        with (
            patch.object(TushanXiaoyu, "cast_rotation", return_value=True),
            patch("src.char.tushan_xiaoyu.read_xiaoyu_fan", side_effect=next_fan),
            patch("src.char.base_char.skill_ready", return_value=False),
        ):
            scheduler.step()

        # Preempted out of _finish_bond() into Starborn while bond timer remains active
        self.assertIs(combat.get_current_char(), combat.chars[2])
        self.assertTrue(combat.state.timers.is_active(bond_key))
        remaining_before_cutscene = combat.state.timers.remaining(bond_key)
        self.assertGreater(remaining_before_cutscene, 6.0)

        # Simulate cutscene / burst animation with hidden HUD: bond timer stays frozen
        combat.task.hud = (False, -1, 0)
        combat.task.now += 3.0
        self.assertIsNone(combat.update_state())
        self.assertAlmostEqual(combat.state.timers.remaining(bond_key), remaining_before_cutscene, places=6)

        # Disabled default rule is not loaded
        self.assertFalse(any(rule.name == "xiaoyu.default_bond_end" for rule in scheduler._axis_rules))
