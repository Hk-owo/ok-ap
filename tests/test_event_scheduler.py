from __future__ import annotations

import unittest
from types import MappingProxyType, SimpleNamespace
from unittest.mock import Mock, patch

from ok import TaskDisabledException

from src.char.base_char import PerformResult, SkillCastResult, SwitchPriority
from src.char.starborn import Starborn
from src.combat import (
    AxisRule,
    BaseChar,
    CharDeadException,
    Combat,
    CombatScene,
    EventDrivenScheduler,
    InterruptKind,
    NotInCombatException,
    PreemptBlockedError,
    TeamManager,
)
from src.combat.meta import META
from src.combat.team_manager import TeamSlot
from src.core.base_game_task import BaseGameTask
from src.image.combat_hud import BossState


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
        meta = META
    return Combat(task, meta, team_manager=manager)


class TestUninterruptibleAndGuards(unittest.TestCase):
    def test_default_scheduler_retries_without_switching(self):
        combat = make_combat()
        self.assertTrue(combat.in_combat())
        current = combat.get_current_char()
        scheduler = EventDrivenScheduler(combat)
        with patch.object(current, "perform", side_effect=[PerformResult.RETRY, PerformResult.COMPLETE]) as perform:
            scheduler.step()
            self.assertEqual(combat.task.sent_keys, [])
            scheduler.step()
        self.assertEqual(perform.call_count, 2)
        self.assertEqual(combat.task.sent_keys, ["2"])

    def test_event_fallback_respects_no_switch_priority_but_explicit_target_can_override(self):
        combat = make_combat()
        self.assertTrue(combat.in_combat())
        current, excluded, fallback = combat.chars
        scheduler = EventDrivenScheduler(combat)
        with patch.object(excluded, "get_switch_priority", return_value=SwitchPriority.NO):
            self.assertIs(scheduler.choose_switch_target(current), fallback)
            self.assertIs(scheduler._resolve_switch_target(current, None), fallback)
            self.assertIs(scheduler._resolve_switch_target(current, excluded), excluded)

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
        scheduler = EventDrivenScheduler(combat)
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
            "scheduler": EventDrivenScheduler,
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
        scheduler = EventDrivenScheduler(combat)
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
            "scheduler": EventDrivenScheduler,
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

        scheduler = EventDrivenScheduler(combat)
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
            "scheduler": EventDrivenScheduler,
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
        scheduler = EventDrivenScheduler(combat)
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
        scheduler = EventDrivenScheduler(combat)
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
        scheduler = EventDrivenScheduler(combat)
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

    def test_combat_event_copies_payload_and_boss_broken_survives_slot_switch(self):
        from src.combat.combat_events import CombatEvent

        raw = {"count": 1}
        ev = CombatEvent(name="test.ev", payload=raw)
        proxy_ev = CombatEvent(name="test.ev", payload=MappingProxyType(raw))
        raw["count"] = 999
        self.assertEqual(ev.payload["count"], 1)
        self.assertEqual(proxy_ev.payload["count"], 1)

        combat = make_combat(slots=(TeamSlot(char_name="Starborn"), TeamSlot(), TeamSlot()))
        self.assertTrue(combat.in_combat())
        with patch("src.combat.combat_state.read_boss_state", return_value=BossState(broken=True, present=True)):
            combat.update_state()
        combat.task.hud = (True, 1, 3)
        combat.update_state()
        self.assertIn("boss.broken", [item.name for item in combat.state.events.drain()])

    def test_stay_index_from_on_frame_prevents_rotation_once_without_leaking(self):
        meta = {
            "scheduler": EventDrivenScheduler,
            "chars": (None, None, None),
            "axis_rules": (
                AxisRule(name="stay_once", event="pre_step_stay", stay=True, switch=False, priority=5),
            ),
        }
        combat = make_combat(meta=meta)
        self.assertTrue(combat.in_combat())
        scheduler = EventDrivenScheduler(combat)
        scheduler._opening = False
        combat.frame_action = scheduler._on_frame

        combat.chars[0].emit("pre_step_stay")
        self.assertTrue(scheduler._on_frame() is False)
        self.assertEqual(scheduler._stay_index, 0)
        with patch.object(combat.chars[0], "do_perform"):
            scheduler.step()
        self.assertIs(combat.get_current_char(), combat.chars[0])
        self.assertIsNone(scheduler._stay_index)

        with patch.object(combat.chars[0], "do_perform"):
            scheduler.step()
        self.assertIs(combat.get_current_char(), combat.chars[1])

    def test_process_events_drops_invalidated_slot_events_and_step_aborts_on_switch(self):
        switched_to_c = Mock()
        meta = {
            "scheduler": EventDrivenScheduler,
            "chars": (None, None, None),
            "axis_rules": (
                AxisRule(
                    name="a1_action_switches_to_b",
                    event="a1",
                    source_index=0,
                    action=lambda c, _ev: setattr(c.task, "hud", (True, 1, 3)) or bool(c.update_state()) or True,
                    priority=10,
                ),
                AxisRule(
                    name="a2_switch_to_c",
                    event="a2",
                    source_index=0,
                    target=None,
                    action=lambda _c, _ev: switched_to_c(),
                    switch=True,
                    priority=5,
                ),
            ),
        }
        combat = make_combat(meta=meta)
        self.assertTrue(combat.in_combat())
        scheduler = EventDrivenScheduler(combat)
        scheduler._opening = False

        combat.chars[0].emit("a1")
        combat.chars[0].emit("a2")
        with patch.object(combat.chars[0], "do_perform") as old_perform:
            scheduler.step()
        switched_to_c.assert_not_called()
        old_perform.assert_not_called()
        self.assertIs(combat.get_current_char(), combat.chars[1])

    def test_update_state_clears_old_slot_action_timers_before_tick(self):
        combat = make_combat()
        self.assertTrue(combat.in_combat())
        fired = []
        combat.state.timers.set(("action", 0, "delayed"), 0.5, on_expire=lambda: fired.append("stale"))
        combat.task.now += 1.0
        combat.task.hud = (True, 1, 3)
        combat.update_state()
        self.assertEqual(fired, [])

