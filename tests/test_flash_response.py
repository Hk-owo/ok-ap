from __future__ import annotations

import threading
import time
import unittest
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from src.combat import META, BaseChar, Combat, CombatPolicy, CombatScene, TeamManager
from src.combat.flash_defense import (
    DEFAULT_FLASH_SAMPLE_HZ,
    FLASH_DEFENSE,
    FLASH_DODGE_ENABLED,
    FLASH_DODGE_KEY,
    FLASH_PARRY_ENABLED,
    FLASH_PARRY_KEY,
    FLASH_SAMPLE_HZ,
    CombatFlashDefense,
    FlashDefenseSettings,
    register_flash_settings_provider,
)
from src.combat.flash_response import FlashDefenseMonitor, FlashResponse, FlashSignal, FlashSignalKind
from src.combat.team_manager import TeamSlot
from src.core.config_migration import migrate_flash_defense_config
from src.tasks.trigger.auto_combat_task import AutoCombatTask
from src.tasks.trigger.auto_flash_defense_task import AutoFlashDefenseTask


class TestFlashResponseUnit(unittest.TestCase):
    def test_fires_on_first_frame_and_ignores_repeated_frames_and_cues(self):
        resp = FlashResponse(60)
        f1, f2, f3, f4 = object(), object(), object(), object()
        detect = Mock(side_effect=["red", "red", "red", None, "yellow", "yellow"])

        self.assertEqual(resp.observe(f1, 1.00, detect), "red")
        self.assertIsNone(resp.observe(object(), 1.01, detect))
        # Same frame object ignored
        self.assertIsNone(resp.observe(f1, 1.03, detect))
        # Later samples of the same flash do not re-trigger.
        self.assertIsNone(resp.observe(f2, 1.03, detect))
        self.assertIsNone(resp.observe(f3, 1.06, detect))
        # Single None then gap resets for next flash
        self.assertIsNone(resp.observe(f4, 1.10, detect))
        f5, f6 = object(), object()
        self.assertEqual(resp.observe(f5, 1.35, detect), "yellow")
        self.assertIsNone(resp.observe(f6, 1.38, detect))
        self.assertEqual(detect.call_count, 6)

    def test_low_sample_rate_1hz_suppresses_repeats_within_adaptive_window(self):
        resp = FlashResponse(1)
        f1, f2, f3 = object(), object(), object()
        detect = Mock(return_value="red")

        self.assertEqual(resp.observe(f1, 1.0, detect), "red")
        self.assertIsNone(resp.observe(f2, 2.05, detect))
        self.assertIsNone(resp.observe(f3, 3.10, detect))
        self.assertEqual(resp.observe(object(), 5.0, detect), "red")


class _TimedAutoCombatTask(AutoCombatTask):
    now: float


class TestCombatInterruptActionAndAutoCombatFlash(unittest.TestCase):
    def _make_task(self):
        hwnd_window = SimpleNamespace(hwnd=1001, top_hwnd=1001)
        executor = SimpleNamespace(
            _frame=object(),
            frame=object(),
            scene=CombatScene(),
            debug=False,
            interaction=SimpleNamespace(hwnd_window=hwnd_window, click=Mock()),
            reset_scene=Mock(),
        )
        task = _TimedAutoCombatTask(executor, SimpleNamespace(tr=str))
        task.now = 10.0
        task.active_time = lambda: task.now
        task.send_key = Mock(return_value=True)
        task.click = Mock(return_value=True)
        return task

    def test_auto_combat_locks_once_before_scheduler_when_entry_is_unlocked(self):
        for entered, already_locked in ((False, False), (True, True), (True, False)):
            with self.subTest(entered=entered, already_locked=already_locked):
                task = self._make_task()
                actions = Mock()
                task.middle_click = actions.middle_click
                task.next_frame = actions.next_frame
                task.use_sleep_check = Mock(side_effect=lambda *_: nullcontext())
                task.combat.detect_enter_combat = Mock(return_value=entered)
                task.combat.load_chars = Mock(return_value=True)
                task.combat._create_scheduler = Mock(
                    return_value=SimpleNamespace(policy=CombatPolicy(), run=actions.run)
                )
                task.combat.combat_end = Mock()

                with patch(
                    "src.combat.combat.has_kibo_target_lock",
                    return_value=already_locked,
                ) as check_lock:
                    task.run()

                locking = (
                    [
                        call.middle_click(name="acquire target", down_time=0.05, after_sleep=0.20),
                        call.next_frame(),
                    ]
                    if entered and not already_locked
                    else []
                )
                self.assertEqual(actions.mock_calls, locking + ([call.run()] if entered else []))
                self.assertEqual(check_lock.call_count, int(entered))

    def test_interrupt_action_respects_uninterruptible_frame_action_guard(self):
        triggered = []

        def fake_interrupt():
            triggered.append("flash")
            return True

        task = self._make_task()
        manager = TeamManager()
        manager.team_state = lambda frame: (True, 0, 3)
        manager.observe = Mock(return_value=(TeamSlot(char_name="Starborn"), TeamSlot(), TeamSlot()))
        combat = Combat(task, meta=META, team_manager=manager, interrupt_action=fake_interrupt)
        combat.detect_in_combat = lambda: True
        self.assertTrue(combat.in_combat())

        with combat.uninterruptible():
            self.assertFalse(combat.handle_frame_action())
        self.assertEqual(triggered, [])

        with combat.uninterruptible(frame_action=False):
            self.assertTrue(combat.handle_frame_action())
        self.assertEqual(triggered, ["flash"])

    def test_respond_to_flash_sends_dodge_or_parry_and_emits_event(self):
        task = self._make_task()
        defense = CombatFlashDefense(task.combat, FlashDefenseSettings(enabled=True))
        task.combat.state.active = True
        task.combat.state.reset_team(3)
        task.combat.state.set_current(0, 10.0)

        with (
            patch("src.combat.flash_defense.win32gui.GetForegroundWindow", return_value=1001),
            patch("src.combat.flash_defense.read_combat_flash", side_effect=["red", "yellow"]),
        ):
            monitor = defense._make_monitor()
            task.combat.flash_monitor = monitor
            task.executor._frame = object()
            self.assertTrue(monitor.step_once())
            task.send_key.assert_called_once_with("lshift", down_time=0.08, after_sleep=0)

            events = task.combat.state.events.drain()
            self.assertEqual([e.name for e in events], ["combat.flash_red"])

            task.now += 0.25
            shared_frame = task.executor._frame = object()
            self.assertTrue(monitor.step_once())
            task.executor.interaction.click.assert_called_once_with(key="right", down_time=0.08)
            task.click.assert_not_called()
            task.executor.reset_scene.assert_not_called()
            self.assertIs(task.executor._frame, shared_frame)

            events = task.combat.state.events.drain()
            self.assertEqual([e.name for e in events], ["combat.flash_yellow"])

    def test_flash_send_rechecks_mask_when_character_enters_protected_action(self):
        task = self._make_task()
        combat = task.combat
        defense = CombatFlashDefense(combat, task._flash_settings())
        combat.state.active = True
        combat.state.reset_team(1)
        combat.state.set_current(0, task.active_time())
        current = BaseChar(combat, 0)
        combat.chars = [current]
        ready_to_send = threading.Event()
        results = []

        def defend():
            if defense._can_run_flash_monitor():
                ready_to_send.set()
                results.append(defense._execute_flash_defense("red"))

        with patch.object(defense, "_is_game_foreground", return_value=True), ExitStack() as protection:
            with combat.input_lock:
                worker = threading.Thread(target=defend, daemon=True)
                worker.start()
                self.assertTrue(ready_to_send.wait(timeout=1))
                protection.enter_context(combat.uninterruptible())
            worker.join(timeout=1)
            self.assertFalse(worker.is_alive())
            self.assertEqual(results, [False])
            task.send_key.assert_not_called()
            self.assertEqual(combat.state.events.drain(), [])

    def test_respond_to_flash_retries_when_input_send_fails_and_blocks_after_success(self):
        task = self._make_task()
        defense = CombatFlashDefense(task.combat, FlashDefenseSettings(enabled=True))
        task.combat.state.active = True
        task.combat.state.reset_team(3)
        task.combat.state.set_current(0, 10.0)
        task.send_key = Mock(side_effect=[False, True, True])

        with (
            patch("src.combat.flash_defense.win32gui.GetForegroundWindow", return_value=1001),
            patch("src.combat.flash_defense.read_combat_flash", return_value="red"),
        ):
            monitor = defense._make_monitor()
            task.combat.flash_monitor = monitor
            # Sample 1: send fails; allow a retry on a new frame.
            task.executor._frame = object()
            self.assertFalse(monitor.step_once())
            # Sample 2: same flash still visible; retry succeeds.
            task.now += 0.03
            task.executor._frame = object()
            self.assertTrue(monitor.step_once())
            # Sample 3: successful response is not repeated.
            task.now += 0.03
            task.executor._frame = object()
            self.assertFalse(monitor.step_once())

        self.assertEqual(task.send_key.call_count, 2)
        self.assertEqual([e.name for e in task.combat.state.events.drain()], ["combat.flash_red"])

    def test_respond_to_flash_withholds_input_and_resets_if_focus_lost_before_send(self):
        task = self._make_task()
        defense = CombatFlashDefense(task.combat, FlashDefenseSettings(enabled=True))
        task.combat.state.active = True
        task.combat.state.reset_team(3)
        task.combat.state.set_current(0, 10.0)

        fg_values = iter([1001, 9999, 1001, 1001])

        with (
            patch("src.combat.flash_defense.win32gui.GetForegroundWindow", side_effect=lambda: next(fg_values)),
            patch("src.combat.flash_defense.read_combat_flash", return_value="red"),
        ):
            monitor = defense._make_monitor()
            task.combat.flash_monitor = monitor
            # Focus is lost before input and then restored on the next frame.
            task.executor._frame = object()
            self.assertFalse(monitor.step_once())
            task.send_key.assert_not_called()
            task.now += 0.03
            task.executor._frame = object()
            self.assertTrue(monitor.step_once())
            task.send_key.assert_called_once_with("lshift", down_time=0.08, after_sleep=0)


class TestAsyncFlashDefenseMonitor(unittest.TestCase):
    def test_signals_control_pause_mode_and_manual_trigger(self):
        triggered: list[str] = []
        now = 1.0
        frames = iter([object(), object(), object(), object(), object(), object()])

        monitor = FlashDefenseMonitor(
            FlashResponse(60),
            get_frame=lambda: next(frames, None),
            get_time=lambda: now,
            detect=lambda _f: "red",
            on_flash=lambda color: triggered.append(color) or True,
        )

        # Pause suppresses visual observation, resume restores it
        monitor.pause("cutscene")
        self.assertFalse(monitor.step_once())
        self.assertTrue(monitor.paused)
        self.assertEqual(triggered, [])

        monitor.resume("done")
        monitor.set_mode(allow_red=False, allow_yellow=True)
        # Visual red is suppressed by mode
        self.assertFalse(monitor.step_once())
        now += 0.05
        self.assertFalse(monitor.step_once())
        self.assertEqual(triggered, [])

        # Manual trigger respects mode: red ignored, yellow fires
        monitor.trigger("red")
        self.assertFalse(monitor.step_once())
        monitor.trigger("yellow")
        self.assertTrue(monitor.step_once())
        self.assertEqual(triggered, ["yellow"])

        # Re-enable red and fire on the first frame after reset.
        monitor.set_mode(allow_red=True)
        monitor.reset()
        now += 0.05
        self.assertTrue(monitor.step_once())
        self.assertEqual(triggered, ["yellow", "red"])

    def test_auto_combat_runs_flash_defense_async_while_char_perform_is_blocked(self):
        hwnd_window = SimpleNamespace(hwnd=1001, top_hwnd=1001)
        executor = SimpleNamespace(
            _frame=object(),
            frame=object(),
            scene=CombatScene(),
            debug=False,
            paused=False,
            exit_event=threading.Event(),
            interaction=SimpleNamespace(hwnd_window=hwnd_window, click=Mock()),
            reset_scene=Mock(),
        )
        task = AutoCombatTask(executor, SimpleNamespace(tr=str))
        flash_settings = FlashDefenseSettings(enabled=True, sample_hz=120)
        register_flash_settings_provider(lambda: flash_settings)
        self.addCleanup(register_flash_settings_provider, None)
        task.send_key = Mock(return_value=True)
        task.click = Mock(return_value=True)
        task.active_time = time.monotonic

        perform_started = threading.Event()
        release_perform = threading.Event()
        combat_active = True

        def enter_combat():
            task.combat.state.active = True
            task.combat.state.reset_team(3)
            task.combat.state.set_current(0, task.active_time())
            return True

        def perform():
            perform_started.set()
            release_perform.wait(timeout=2.0)

        task.use_sleep_check = Mock(side_effect=lambda *_: nullcontext())
        task.combat.in_combat = enter_combat
        task.combat._create_scheduler = Mock(
            return_value=SimpleNamespace(
                policy=CombatPolicy(auto_lock=False),
                run=perform,
            )
        )
        task.combat.combat_end = Mock()

        def next_frame_gen():
            while combat_active:
                executor._frame = object()
                yield "red"

        colors = next_frame_gen()
        with (
            patch("src.combat.flash_defense.win32gui.GetForegroundWindow", return_value=1001),
            patch("src.combat.flash_defense.read_combat_flash", side_effect=lambda _f: next(colors)),
        ):
            runner = threading.Thread(target=task.run, daemon=True)
            runner.start()
            self.assertTrue(perform_started.wait(timeout=1.0))

            # Wait for background monitor to detect red flash while perform is blocked
            deadline = time.monotonic() + 1.0
            while task.send_key.call_count == 0 and time.monotonic() < deadline:
                executor._frame = object()
                time.sleep(0.01)

            self.assertGreaterEqual(task.send_key.call_count, 1)
            task.send_key.assert_called_with("lshift", down_time=0.08, after_sleep=0)

            # Send an explicit parry signal into the running monitor while perform is still blocked
            self.assertTrue(task.send_flash_signal(FlashSignal(FlashSignalKind.TRIGGER, color="yellow")))
            events = []
            deadline = time.monotonic() + 1.0
            while "combat.flash_yellow" not in events and time.monotonic() < deadline:
                events.extend(e.name for e in task.combat.state.events.drain())
                time.sleep(0.01)

            executor.interaction.click.assert_called_once_with(key="right", down_time=0.08)
            task.click.assert_not_called()
            self.assertIn("combat.flash_red", events)
            self.assertIn("combat.flash_yellow", events)

            combat_active = False
            release_perform.set()
            runner.join(timeout=2.0)
            self.assertFalse(runner.is_alive())
            self.assertIsNone(task.combat.flash_monitor)

    def test_disallowed_color_and_pre_send_exception_reset_confirmation(self):
        response = FlashResponse(60)
        on_flash = Mock(side_effect=[RuntimeError("before send"), True])
        t = [0.0]

        def next_t():
            t[0] += 0.05
            return t[0]

        monitor = FlashDefenseMonitor(
            response,
            get_frame=object,
            get_time=next_t,
            detect=lambda _f: "red",
            on_flash=on_flash,
        )
        monitor.send_signal(FlashSignal(FlashSignalKind.SET_MODE, allow_red=False, allow_yellow=True))
        self.assertFalse(monitor.step_once())
        self.assertFalse(response._confirmed)

        monitor.send_signal(FlashSignal(FlashSignalKind.SET_MODE, allow_red=True, allow_yellow=True))
        with self.assertRaises(RuntimeError):
            monitor.step_once()
        self.assertFalse(response._confirmed)
        self.assertTrue(monitor.step_once())
        self.assertTrue(response._confirmed)

    def test_capture_flash_frame_avoids_self_frame_invalidates_scene_and_blocks_stale_monitor(self):
        hwnd_window = SimpleNamespace(hwnd=1001, top_hwnd=1001)
        scene = CombatScene()
        executor = SimpleNamespace(
            _frame=None,
            scene=scene,
            debug=False,
            paused=False,
            exit_event=threading.Event(),
            interaction=SimpleNamespace(hwnd_window=hwnd_window),
            reset_scene=Mock(),
        )
        task = AutoCombatTask(executor, SimpleNamespace(tr=str))
        task.send_key = Mock(return_value=True)
        task.click = Mock(return_value=True)
        defense = CombatFlashDefense(task.combat, task._flash_settings())
        scene.checked.add(task.combat)
        task.executor.can_capture = Mock(return_value=False)
        task.next_frame = Mock(side_effect=AssertionError("must not call next_frame"))
        self.assertIsNone(defense._capture_flash_frame())

        stale_monitor = FlashDefenseMonitor(
            FlashResponse(60),
            get_frame=lambda: None,
            get_time=lambda: 1.0,
            detect=lambda _f: None,
            on_flash=lambda _c: False,
        )
        stale_monitor._stop_event.set()
        new_frame = object()
        task.executor.can_capture = Mock(return_value=True)
        task.executor.method = SimpleNamespace(get_frame=Mock(return_value=new_frame))
        self.assertIsNone(defense._capture_flash_frame(stale_monitor))
        self.assertIsNone(task.executor._frame)

        self.assertIs(defense._capture_flash_frame(), new_frame)
        self.assertIs(task.executor._frame, new_frame)
        self.assertNotIn(task.combat, scene.checked)

        task.combat.state.active = True
        with patch("src.combat.flash_defense.win32gui.GetForegroundWindow", return_value=1001):
            self.assertFalse(defense._execute_flash_defense("red", monitor=stale_monitor))
        task.send_key.assert_not_called()

    def test_execute_flash_defense_propagates_send_key_down_failure(self):
        hwnd_window = SimpleNamespace(hwnd=1001, top_hwnd=1001)
        interaction = SimpleNamespace(
            hwnd_window=hwnd_window,
            send_key_down=Mock(return_value=False),
            send_key_up=Mock(),
        )
        executor = SimpleNamespace(
            _frame=None,
            scene=CombatScene(),
            debug=False,
            paused=False,
            exit_event=threading.Event(),
            interaction=interaction,
            reset_scene=Mock(),
        )
        task = AutoCombatTask(executor, SimpleNamespace(tr=str))
        task.combat.state.active = True
        defense = CombatFlashDefense(task.combat, task._flash_settings())
        with patch("src.combat.flash_defense.win32gui.GetForegroundWindow", return_value=1001):
            self.assertFalse(defense._execute_flash_defense("red"))
        interaction.send_key_down.assert_called_once_with("lshift")
        interaction.send_key_up.assert_not_called()
        self.assertEqual(task.combat.state.events.drain(), [])


class TestFlashDefenseSettingsAndLifecycle(unittest.TestCase):
    def _make_executor(self):
        hwnd_window = SimpleNamespace(hwnd=1001, top_hwnd=1001)
        executor = SimpleNamespace(
            _frame=object(),
            frame=object(),
            scene=CombatScene(),
            debug=False,
            paused=False,
            exit_event=threading.Event(),
            interaction=SimpleNamespace(hwnd_window=hwnd_window, click=Mock(return_value=True)),
            reset_scene=Mock(),
        )
        executor.can_capture = Mock(return_value=True)
        executor.method = SimpleNamespace(get_frame=Mock(side_effect=lambda **_: executor._frame))
        return executor

    def _make_combat_task(self, executor):
        task = AutoCombatTask(executor, SimpleNamespace(tr=str))
        task.active_time = Mock(return_value=10.0)
        task.use_sleep_check = Mock(side_effect=lambda *_: nullcontext())
        task.combat.load_chars = Mock(return_value=True)
        return task

    def test_settings_task_waits_for_battle_evidence_before_starting_monitor(self):
        executor = self._make_executor()
        task = AutoFlashDefenseTask(executor, SimpleNamespace(tr=str))
        task.config = task.default_config | {"_enabled": True, FLASH_SAMPLE_HZ: 90}
        task.combat.detect_enter_combat = Mock(return_value=False)
        self.addCleanup(task.on_destroy)

        with patch.object(FlashDefenseMonitor, "start") as start:
            task.on_create()
            self.assertTrue(task.should_trigger())
            task.run()
            task.combat.detect_enter_combat.assert_called_once()
            self.assertEqual(self._make_combat_task(executor)._flash_settings(), task.flash_settings())
            self.assertTrue(task.flash_settings().enabled)
            self.assertEqual(task.flash_settings().sample_hz, 90)
            task.disable()
            self.assertFalse(task.flash_settings().enabled)
            task.enable()
            self.assertTrue(task.flash_settings().enabled)
            start.assert_not_called()

        executor.method.get_frame.assert_not_called()
        executor.interaction.click.assert_not_called()
        for bad_hz in ("invalid", ""):
            task.config[FLASH_SAMPLE_HZ] = bad_hz
            self.assertEqual(task.flash_settings().sample_hz, DEFAULT_FLASH_SAMPLE_HZ)

    def test_manual_battle_uses_combat_detection_without_loading_characters(self):
        executor = self._make_executor()
        task = AutoFlashDefenseTask(executor, SimpleNamespace(tr=str))
        task.config = task.default_config | {"_enabled": True}
        task.active_time = Mock(return_value=10.0)
        task.send_key = Mock(return_value=True)
        task.on_create()
        self.addCleanup(task.on_destroy)
        combat = task.combat
        cached_frame = executor._frame
        executor.method.get_frame.side_effect = lambda **_: object()
        auto_combat = self._make_combat_task(executor)
        self.assertFalse(auto_combat.enabled)
        with (
            patch("src.combat.combat.battle_visible", return_value=False) as visible,
            patch.object(combat.team_manager, "team_state", return_value=(True, 0, 3)),
            patch.object(combat, "load_chars") as load_chars,
            patch.object(FlashDefenseMonitor, "start") as start,
            patch("src.combat.flash_defense.win32gui.GetForegroundWindow", return_value=1001),
            patch("src.combat.flash_defense.read_combat_flash", side_effect=["red", "yellow"]) as detect,
        ):
            task.run()
            start.assert_not_called()
            detect.assert_not_called()
            self.assertIsNone(combat.flash_monitor)

            visible.return_value = True
            task.run()
            monitor = combat.flash_monitor
            assert monitor is not None
            self.assertTrue(monitor.step_once())
            task.send_key.assert_called_once_with("lshift", down_time=0.08, after_sleep=0)
            task.active_time.return_value += 0.25
            self.assertTrue(monitor.step_once())
            executor.interaction.click.assert_called_once_with(key="right", down_time=0.08)
            self.assertIs(executor._frame, cached_frame)
            self.assertFalse(auto_combat.enabled)
            load_chars.assert_not_called()

            visible.return_value = False
            task.active_time.return_value += combat.COMBAT_EXIT_DELAY + 0.1
            task.run()
            self.assertTrue(monitor.is_stopped)
            self.assertIsNone(combat.flash_monitor)
            self.assertFalse(monitor.step_once())
            self.assertEqual(detect.call_count, 2)
            self.assertEqual(combat.state.events.drain(), [])

    def test_scheduled_policy_takes_over_manual_defense_even_when_disabled(self):
        for allowed in (False, True):
            with self.subTest(allowed=allowed), ExitStack() as cleanup:
                executor = self._make_executor()
                manual = AutoFlashDefenseTask(executor, SimpleNamespace(tr=str))
                manual.config = manual.default_config | {"_enabled": True}
                manual.on_create()
                cleanup.callback(manual.on_destroy)
                manual.combat.detect_enter_combat = Mock(return_value=True)
                auto = self._make_combat_task(executor)
                auto.combat.detect_enter_combat = Mock(return_value=True)

                def run_scheduler(current=auto, manual_task=manual, expect_monitor=allowed):
                    manual_task.run()
                    self.assertIsNone(manual_task.combat.flash_monitor)
                    self.assertEqual(current.combat.flash_monitor is not None, expect_monitor)

                scheduler = SimpleNamespace(
                    policy=CombatPolicy(auto_lock=False, auto_dodge=allowed, auto_parry=allowed),
                    run=Mock(side_effect=run_scheduler),
                )
                auto.combat._create_scheduler = Mock(return_value=scheduler)
                with patch.object(FlashDefenseMonitor, "start") as start:
                    manual.run()
                    first_monitor = manual.combat.flash_monitor
                    assert first_monitor is not None
                    self.assertTrue(auto.combat.combat_once())
                    scheduler.run.assert_called_once()
                    self.assertTrue(first_monitor.is_stopped)
                    self.assertFalse(first_monitor.step_once())
                    self.assertIsNone(auto.combat.flash_monitor)
                    self.assertEqual(start.call_count, 1 + int(allowed))

                    manual.combat.detect_enter_combat.return_value = False
                    manual.run()
                    self.assertIsNone(manual.combat.flash_monitor)
                    manual.combat.detect_enter_combat.return_value = True
                    manual.run()
                    self.assertIsNotNone(manual.combat.flash_monitor)
                    self.assertIsNot(manual.combat.flash_monitor, first_monitor)
                    self.assertEqual(start.call_count, 2 + int(allowed))
                    self.assertEqual(manual.combat.detect_enter_combat.call_count, 3)

                    manual.disable()
                    self.assertIsNone(manual.combat.flash_monitor)
                    executor.interaction.click.assert_not_called()

    def test_entry_result_from_before_scheduler_takeover_is_discarded(self):
        executor = self._make_executor()
        manual = AutoFlashDefenseTask(executor, SimpleNamespace(tr=str))
        manual.config = manual.default_config | {"_enabled": True}
        manual.on_create()
        self.addCleanup(manual.on_destroy)
        auto = self._make_combat_task(executor)
        auto.combat.detect_enter_combat = Mock(return_value=True)
        auto.combat._create_scheduler = Mock(
            return_value=SimpleNamespace(
                policy=CombatPolicy(auto_lock=False, auto_dodge=False, auto_parry=False),
                run=Mock(),
            )
        )

        def entry_result():
            self.assertTrue(auto.combat.combat_once())
            return True

        manual.combat.detect_enter_combat = Mock(side_effect=entry_result)
        with patch.object(FlashDefenseMonitor, "start") as start:
            manual.run()
            start.assert_not_called()
            self.assertIsNone(manual.combat.flash_monitor)

    def test_monitor_runs_only_from_combat_entry_until_leave(self):
        executor = self._make_executor()
        flash_task = AutoFlashDefenseTask(executor, SimpleNamespace(tr=str))
        flash_task.config = flash_task.default_config | {
            "_enabled": True,
            FLASH_DODGE_ENABLED: False,
            FLASH_SAMPLE_HZ: 90,
        }
        flash_task.on_create()
        self.addCleanup(flash_task.on_destroy)
        combat_task = self._make_combat_task(executor)
        combat = combat_task.combat
        combat.detect_enter_combat = Mock(return_value=False)
        combat.detect_in_combat = Mock(return_value=False)
        combat_task.send_key = Mock()

        colors = iter(("red", "yellow"))

        def detect_flash(_frame):
            color = next(colors, None)
            if color is not None:
                return color
            self.assertFalse(combat.in_combat())
            return "yellow"

        def run_scheduler():
            monitor = combat.flash_monitor
            self.assertIsNotNone(monitor)
            self.assertTrue(combat.state.active)
            self.assertAlmostEqual(monitor.response.interval, 1 / 90)
            # Red is disabled, while yellow sends the configured right mouse button.
            self.assertFalse(monitor.step_once())
            combat_task.send_key.assert_not_called()
            executor.interaction.click.assert_not_called()
            combat_task.active_time.return_value += 0.25
            executor._frame = object()
            self.assertTrue(monitor.step_once())
            executor.interaction.click.assert_called_once_with(key="right", down_time=0.08)

            # A result that arrives after the same frame's combat check ended the
            # session must be discarded, even while the scheduler is still running.
            combat_task.active_time.return_value += 0.25
            executor._frame = object()
            self.assertFalse(monitor.step_once())
            self.assertFalse(combat.state.active)
            self.assertTrue(monitor.is_stopped)
            self.assertIsNone(combat.flash_monitor)
            self.assertFalse(monitor.step_once())
            self.assertFalse(combat.send_flash_signal(FlashSignal(FlashSignalKind.TRIGGER, color="yellow")))
            executor.interaction.click.assert_called_once()

        scheduler = SimpleNamespace(policy=CombatPolicy(auto_lock=False), run=Mock(side_effect=run_scheduler))
        combat._create_scheduler = Mock(return_value=scheduler)

        with (
            patch.object(FlashDefenseMonitor, "start", autospec=True) as start,
            patch("src.combat.flash_defense.win32gui.GetForegroundWindow", return_value=1001),
            patch("src.combat.flash_defense.read_combat_flash", side_effect=detect_flash) as detect,
        ):
            self.assertFalse(combat.combat_once(raise_if_not_found=False))
            start.assert_not_called()
            detect.assert_not_called()
            executor.method.get_frame.assert_not_called()
            executor.interaction.click.assert_not_called()

            combat.detect_enter_combat.return_value = True
            self.assertTrue(combat.combat_once())
            start.assert_called_once()
            scheduler.run.assert_called_once()
            self.assertEqual(detect.call_count, 3)
            self.assertIsNone(combat.flash_monitor)
            executor.interaction.click.assert_called_once()

    def test_monitor_exit_does_not_wait_for_in_flight_input(self):
        for leave_combat in (False, True):
            with self.subTest(leave_combat=leave_combat):
                executor = self._make_executor()
                task = self._make_combat_task(executor)
                combat = task.combat
                combat.state.active = True
                defense = CombatFlashDefense(combat, FlashDefenseSettings(enabled=True))
                input_started = threading.Event()
                release_input = threading.Event()
                context_exited = threading.Event()
                monitors = []

                def delayed_click(**_kwargs):
                    input_started.set()
                    return release_input.wait(timeout=3)

                def run_defense():
                    with defense.running(dodge=False, parry=True):
                        monitors.append(combat.flash_monitor)
                        if input_started.wait(timeout=2) and leave_combat:
                            combat._leave("test combat ended")
                    context_exited.set()

                executor.interaction.click.side_effect = delayed_click
                with (
                    patch.object(defense, "_is_game_foreground", return_value=True),
                    patch("src.combat.flash_defense.read_combat_flash", return_value="yellow"),
                ):
                    runner = threading.Thread(target=run_defense, daemon=True)
                    runner.start()
                    try:
                        self.assertTrue(input_started.wait(timeout=2))
                        self.assertTrue(context_exited.wait(timeout=1))
                        monitor = monitors[0]
                        self.assertTrue(monitor.is_stopped)
                        self.assertIsNone(combat.flash_monitor)
                    finally:
                        release_input.set()
                        runner.join(timeout=2)

                monitors[0].stop()
                self.assertFalse(monitors[0].is_running)
                self.assertEqual(combat.state.events.drain(), [])
                executor.interaction.click.assert_called_once()

    def test_retiring_monitor_releases_a_pressed_key_without_waiting_for_hold(self):
        executor = self._make_executor()
        task = self._make_combat_task(executor)
        combat = task.combat
        combat.state.active = True
        defense = CombatFlashDefense(combat, FlashDefenseSettings(enabled=True))
        executor.interaction.send_key_down = Mock(return_value=True)
        executor.interaction.send_key_up = Mock(return_value=True)
        monitor = defense._make_monitor()
        combat.flash_monitor = monitor

        def cancel_when_waiting(timeout):
            self.assertEqual(timeout, 0.08)
            self.assertFalse(combat._leave("test combat ended"))
            return monitor.is_stopped

        with (
            patch.object(monitor, "wait_until_stopped", side_effect=cancel_when_waiting),
            patch.object(defense, "_is_game_foreground", return_value=True),
        ):
            self.assertFalse(defense._execute_flash_defense("red", monitor=monitor))

        executor.interaction.send_key_down.assert_called_once_with("lshift")
        executor.interaction.send_key_up.assert_called_once_with("lshift")
        self.assertEqual(combat.state.events.drain(), [])

    def test_combat_monitor_reports_unsuccessful_key_release(self):
        executor = self._make_executor()
        executor.interaction.send_key_down = Mock(return_value=True)
        executor.interaction.send_key_up = Mock(return_value=False)
        task = self._make_combat_task(executor)
        task.combat.state.active = True
        defense = CombatFlashDefense(task.combat, FlashDefenseSettings(enabled=True))
        with (
            patch.object(defense, "_is_game_foreground", return_value=True),
            patch("src.combat.flash_defense.read_combat_flash", return_value="red"),
            patch("src.combat.flash_defense.time.sleep"),
        ):
            monitor = defense._make_monitor()
            task.combat.flash_monitor = monitor
            self.assertFalse(monitor.step_once())
        executor.interaction.send_key_down.assert_called_once_with("lshift")
        executor.interaction.send_key_up.assert_called_once_with("lshift")

    def test_scheduler_error_stops_the_combat_monitor(self):
        executor = self._make_executor()
        task = self._make_combat_task(executor)
        combat = task.combat
        combat.detect_enter_combat = Mock(return_value=True)
        monitors = []

        def run_scheduler():
            monitors.append(combat.flash_monitor)
            raise RuntimeError("scheduler failed")

        scheduler = SimpleNamespace(policy=CombatPolicy(auto_lock=False, auto_parry=True), run=run_scheduler)
        combat._create_scheduler = Mock(return_value=scheduler)
        with (
            patch.object(FlashDefenseMonitor, "start", autospec=True) as start,
            self.assertRaisesRegex(RuntimeError, "scheduler failed"),
        ):
            combat.combat_once()

        start.assert_called_once_with(monitors[0])
        self.assertTrue(monitors[0].is_stopped)
        self.assertIsNone(combat.flash_monitor)
        self.assertFalse(combat.state.active)

    def test_migrate_flash_defense_config_copies_legacy_autocombat_settings(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            (tmp_dir / "AutoCombatTask.json").write_text(
                json.dumps(
                    {
                        FLASH_DEFENSE: True,
                        FLASH_SAMPLE_HZ: 90,
                        FLASH_DODGE_KEY: "space",
                        FLASH_PARRY_KEY: "mouse_left",
                    }
                ),
                encoding="utf-8",
            )
            with patch(
                "src.core.config_migration.get_relative_path", side_effect=lambda _folder, name: str(tmp_dir / name)
            ):
                migrate_flash_defense_config()
            migrated = json.loads((tmp_dir / "AutoFlashDefenseTask.json").read_text(encoding="utf-8"))
            self.assertEqual(
                migrated,
                {
                    "_enabled": True,
                    FLASH_SAMPLE_HZ: 90,
                    FLASH_DODGE_KEY: "space",
                    FLASH_PARRY_KEY: "mouse_left",
                },
            )

    def test_migrate_flash_defense_preserves_per_color_preferences(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            source = tmp_dir / "AutoCombatTask.json"
            target = tmp_dir / "AutoFlashDefenseTask.json"
            options = {FLASH_DODGE_ENABLED: False, FLASH_PARRY_ENABLED: True, FLASH_SAMPLE_HZ: 90}
            source.write_text(json.dumps(options | {"_enabled": False, FLASH_DEFENSE: True}), encoding="utf-8")
            with patch(
                "src.core.config_migration.get_relative_path", side_effect=lambda _folder, name: str(tmp_dir / name)
            ):
                migrate_flash_defense_config()
                self.assertEqual(json.loads(target.read_text(encoding="utf-8")), options | {"_enabled": False})
                source.write_text(json.dumps({"_enabled": True, FLASH_DEFENSE: True}), encoding="utf-8")
                migrate_flash_defense_config()
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), options | {"_enabled": False})

    def test_scheduler_policy_controls_a_single_combat_monitor(self):
        for required in (False, True):
            with self.subTest(required=required):
                task = self._make_combat_task(self._make_executor())
                combat = task.combat
                combat._flash_settings = Mock(return_value=FlashDefenseSettings(enabled=not required))
                combat.detect_enter_combat = Mock(return_value=True)

                scheduler = SimpleNamespace(
                    policy=CombatPolicy(auto_dodge=required, auto_parry=required, auto_lock=False),
                    run=Mock(),
                )
                combat._create_scheduler = Mock(return_value=scheduler)

                with patch.object(FlashDefenseMonitor, "start") as start:
                    self.assertTrue(combat.combat_once())

                self.assertEqual(start.call_count, int(required))
                scheduler.run.assert_called_once()
                self.assertIsNone(combat.flash_monitor)

    def test_migrate_flash_defense_does_not_enable_when_autocombat_was_disabled(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            (tmp_dir / "AutoCombatTask.json").write_text(
                json.dumps({"_enabled": False, FLASH_DEFENSE: True, FLASH_SAMPLE_HZ: 90}),
                encoding="utf-8",
            )
            with patch(
                "src.core.config_migration.get_relative_path", side_effect=lambda _folder, name: str(tmp_dir / name)
            ):
                migrate_flash_defense_config()
            migrated = json.loads((tmp_dir / "AutoFlashDefenseTask.json").read_text(encoding="utf-8"))
            self.assertEqual(migrated, {"_enabled": False, FLASH_SAMPLE_HZ: 90})

    def test_trigger_tasks_registers_flash_defense_before_auto_combat(self):
        from src.config import config

        trigger_names = [class_name for _, class_name in config["trigger_tasks"]]
        self.assertLess(
            trigger_names.index("AutoFlashDefenseTask"),
            trigger_names.index("AutoCombatTask"),
        )
