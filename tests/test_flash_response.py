from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.combat import Combat, CombatScene, DefaultScheduler, TeamManager
from src.combat.flash_response import FlashResponse
from src.combat.team_manager import TeamSlot
from src.tasks.trigger.auto_combat_task import (
    FLASH_DEFENSE,
    FLASH_DODGE_KEY,
    FLASH_PARRY_KEY,
    AutoCombatTask,
)


class TestFlashResponseUnit(unittest.TestCase):
    def test_requires_two_distinct_frames_and_fires_once_per_flash(self):
        resp = FlashResponse(60)
        f1, f2, f3, f4 = object(), object(), object(), object()
        detect = Mock(side_effect=["red", "red", "red", None, "yellow", "yellow"])

        self.assertIsNone(resp.observe(f1, 1.00, detect))
        # Same frame object ignored
        self.assertIsNone(resp.observe(f1, 1.03, detect))
        # Second distinct frame confirms red
        self.assertEqual(resp.observe(f2, 1.03, detect), "red")
        # Third frame of same flash does not re-trigger
        self.assertIsNone(resp.observe(f3, 1.06, detect))
        # Single None then gap resets for next flash
        self.assertIsNone(resp.observe(f4, 1.10, detect))
        f5, f6 = object(), object()
        self.assertIsNone(resp.observe(f5, 1.35, detect))
        self.assertEqual(resp.observe(f6, 1.38, detect), "yellow")

    def test_low_sample_rate_1hz_confirms_within_adaptive_window(self):
        resp = FlashResponse(1)
        f1, f2, f3 = object(), object(), object()
        detect = Mock(side_effect=["red", "red", "red"])

        self.assertIsNone(resp.observe(f1, 1.0, detect))
        self.assertEqual(resp.observe(f2, 2.05, detect), "red")
        self.assertIsNone(resp.observe(f3, 3.10, detect))


class TestCombatInterruptActionAndAutoCombatFlash(unittest.TestCase):
    def _make_task(self):
        hwnd_window = SimpleNamespace(hwnd=1001, top_hwnd=1001)
        executor = SimpleNamespace(
            frame=object(),
            scene=CombatScene(),
            debug=False,
            interaction=SimpleNamespace(hwnd_window=hwnd_window),
            reset_scene=Mock(),
        )
        task = AutoCombatTask(executor, SimpleNamespace(tr=str))
        task.now = 10.0
        task.active_time = lambda: task.now
        task.send_key = Mock(return_value=True)
        task.click = Mock(return_value=True)
        return task

    def test_interrupt_action_respects_uninterruptible_frame_action_guard(self):
        triggered = []

        def fake_interrupt():
            triggered.append("flash")
            return True

        task = self._make_task()
        manager = TeamManager()
        manager.team_state = lambda _frame: (True, 0, 3)
        manager.observe = Mock(return_value=(TeamSlot(char_name="Starborn"), TeamSlot(), TeamSlot()))
        combat = Combat(task, team_manager=manager, interrupt_action=fake_interrupt)
        combat.detect_in_combat = lambda: True
        self.assertTrue(combat.in_combat())

        char = combat.chars[0]
        with char.uninterruptible():
            self.assertFalse(combat.handle_frame_action())
        self.assertEqual(triggered, [])

        with char.uninterruptible(frame_action=False):
            self.assertTrue(combat.handle_frame_action())
        self.assertEqual(triggered, ["flash"])

    def test_respond_to_flash_sends_dodge_or_parry_and_emits_event(self):
        task = self._make_task()
        task.config = {
            FLASH_DEFENSE: True,
            FLASH_DODGE_KEY: "lshift",
            FLASH_PARRY_KEY: "mouse_right",
        }
        task._flash_response = FlashResponse(60)
        task.combat.state.active = True
        task.combat.state.reset_team(3)
        task.combat.state.set_current(0, 10.0)

        with (
            patch("src.tasks.trigger.auto_combat_task.win32gui.GetForegroundWindow", return_value=1001),
            patch("src.tasks.trigger.auto_combat_task.read_combat_flash", side_effect=["red", "red", "yellow", "yellow"]),
        ):
            # Red flash -> 2 frames -> dodge key + combat.flash_red
            task.executor.frame = object()
            self.assertFalse(task._respond_to_flash())
            task.now += 0.03
            task.executor.frame = object()
            self.assertTrue(task._respond_to_flash())
            task.send_key.assert_called_once_with("lshift", down_time=0.08, after_sleep=0)

            events = task.combat.state.events.drain()
            self.assertEqual([e.name for e in events], ["combat.flash_red"])

            # Gap > 0.2s then Yellow flash -> mouse_right + combat.flash_yellow
            task.now += 0.25
            task.executor.frame = object()
            self.assertFalse(task._respond_to_flash())
            task.now += 0.03
            task.executor.frame = object()
            self.assertTrue(task._respond_to_flash())
            task.click.assert_called_once_with(key="right", down_time=0.08, after_sleep=0)

            events = task.combat.state.events.drain()
            self.assertEqual([e.name for e in events], ["combat.flash_yellow"])

    def test_respond_to_flash_retries_when_input_send_fails_and_blocks_after_success(self):
        task = self._make_task()
        task.config = {
            FLASH_DEFENSE: True,
            FLASH_DODGE_KEY: "lshift",
            FLASH_PARRY_KEY: "mouse_right",
        }
        task._flash_response = FlashResponse(60)
        task.combat.state.active = True
        task.combat.state.reset_team(3)
        task.combat.state.set_current(0, 10.0)
        task.send_key = Mock(side_effect=[False, True, True])

        with (
            patch("src.tasks.trigger.auto_combat_task.win32gui.GetForegroundWindow", return_value=1001),
            patch("src.tasks.trigger.auto_combat_task.read_combat_flash", return_value="red"),
        ):
            # Sample 1: seen, not confirmed
            task.executor.frame = object()
            self.assertFalse(task._respond_to_flash())
            # Sample 2: confirmed, send_key returns False -> resets confirmation for retry
            task.now += 0.03
            task.executor.frame = object()
            self.assertFalse(task._respond_to_flash())
            # Sample 3: same flash still visible -> retries and succeeds
            task.now += 0.03
            task.executor.frame = object()
            self.assertTrue(task._respond_to_flash())
            # Sample 4: already responded successfully -> does not re-trigger
            task.now += 0.03
            task.executor.frame = object()
            self.assertFalse(task._respond_to_flash())

        self.assertEqual(task.send_key.call_count, 2)
        self.assertEqual([e.name for e in task.combat.state.events.drain()], ["combat.flash_red"])

    def test_respond_to_flash_withholds_input_and_resets_if_focus_lost_before_send(self):
        task = self._make_task()
        task.config = {
            FLASH_DEFENSE: True,
            FLASH_DODGE_KEY: "lshift",
            FLASH_PARRY_KEY: "mouse_right",
        }
        task._flash_response = FlashResponse(60)
        task.combat.state.active = True
        task.combat.state.reset_team(3)
        task.combat.state.set_current(0, 10.0)

        fg_values = iter([1001, 1001, 9999, 1001, 1001])

        with (
            patch("src.tasks.trigger.auto_combat_task.win32gui.GetForegroundWindow", side_effect=lambda: next(fg_values)),
            patch("src.tasks.trigger.auto_combat_task.read_combat_flash", return_value="red"),
        ):
            # Sample 1: foreground ok
            task.executor.frame = object()
            self.assertFalse(task._respond_to_flash())
            # Sample 2: foreground ok before observe, lost (9999) right before send -> withheld & reset
            task.now += 0.03
            task.executor.frame = object()
            self.assertFalse(task._respond_to_flash())
            task.send_key.assert_not_called()
            # Sample 3: foreground back (1001) -> retries and succeeds
            task.now += 0.03
            task.executor.frame = object()
            self.assertTrue(task._respond_to_flash())
            task.send_key.assert_called_once_with("lshift", down_time=0.08, after_sleep=0)
