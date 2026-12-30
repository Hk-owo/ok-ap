"""Tests for closing, waiting offline, and relaunching the game during home revisit waits."""

import os
import threading
import time
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ok import FinishedException, TaskDisabledException, og
from ok.capture.windows.python_wgc import PythonWGCSession
from ok.device.capture_methods.windows_graphics import WindowsGraphicsCaptureMethod

from src.core import game_lifecycle, game_process
from src.core.game_lifecycle import (
    GameBackend,
    close_game,
    detect_backend,
    lifecycle_for,
    relaunch_game,
    wait_until_wake,
    wait_with_game_closed,
)
from src.home.terminal import HomeTerminal
from src.super_queue.model import Member, Plan
from src.tasks.home_production import ProductionJob, run_production
from src.tasks.onetime.daily_task import DailyTask
from src.tasks.onetime.home_daily_task import HomeDailyTask
from src.tasks.onetime.home_inventory_task import HomeInventoryTask, HomeProductionTask
from src.tasks.onetime.super_queue_task import SuperQueueTask


def _make_task(dm=None):
    exit_event = threading.Event()
    executor = SimpleNamespace(
        device_manager=dm,
        exit_event=exit_event,
        paused=False,
        current_task=None,
        current_job=None,
        interaction=getattr(dm, "interaction", None) if dm is not None else None,
        _frame=object(),
        _last_frame=object(),
        check_enabled=Mock(),
        reset_scene=Mock(),
        _wait_for_activity=Mock(side_effect=lambda t: time.sleep(min(t, 0.01))),
        blocked_by_pause=lambda: executor.paused,
    )
    task = SimpleNamespace(
        executor=executor,
        _app=SimpleNamespace(tr=str, start_controller=None),
        _enabled=True,
        paused=False,
        _logged_in=True,
        start_ensure_main_timeout=90.0,
        tr=lambda msg: msg,
        log_info=Mock(),
        log_warning=Mock(),
        info_set=Mock(),
        ensure_main=Mock(),
    )
    return task


class GameStartupTests(unittest.TestCase):
    def setUp(self):
        self.exe = Path(self.enterContext(TemporaryDirectory())) / "AzurPromilia.exe"
        self.exe.touch()
        self.device = {"device": "windows", "connected": False}
        self.dm = SimpleNamespace(
            get_preferred_device=lambda: self.device,
            get_exe_path=Mock(return_value=str(self.exe)),
            hwnd_window=None,
            uses_child_session=Mock(return_value=False),
            do_refresh=Mock(),
            config={},
        )
        self.controller = Mock(exit_event=threading.Event(), start_method="os.startfile")
        self.controller._cancelled.return_value = False
        self.controller._wait_until_started_window_stable.return_value = True
        self.controller._wait_until_device_ready.return_value = True
        self.bus = self.enterContext(patch.object(game_lifecycle.framework, "communicate"))
        self.admin = self.enterContext(patch.object(game_lifecycle.framework, "is_admin", return_value=True))
        self.execute = self.enterContext(patch.object(game_lifecycle, "execute", return_value=True))
        self.processes = self.enterContext(patch.object(game_process.psutil, "process_iter", return_value=[]))
        self.lifecycle = lifecycle_for(self.dm)

    def test_windows_wgc_close_wait_and_relaunch_at_revisit(self):
        window = self.dm.hwnd_window = Mock(hwnd=73, exe_full_path=str(self.exe))
        with patch.object(WindowsGraphicsCaptureMethod, "start_or_stop"):
            capture = self.dm.capture_method = WindowsGraphicsCaptureMethod(window, backend="python")
        session = capture.session = PythonWGCSession()
        texture = session.cputex = Mock()
        game = Mock(pid=123)
        task = _make_task(self.dm)
        now = 100.0
        due = now + 45 * 60 + 20
        clock = SimpleNamespace(time=lambda: now, monotonic=time.monotonic)
        events = []
        texture.Release.side_effect = lambda: events.append("release")
        window.stop.side_effect = lambda: events.append("stop_window")
        game.kill.side_effect = lambda: events.append("kill")
        self.execute.side_effect = lambda *a, **kw: events.append(("launch", now)) or True
        task.ensure_main.side_effect = lambda **kw: events.append("main")

        def advance(seconds):
            nonlocal now
            self.assertTrue(self.lifecycle.offline)
            self.assertIsNone(self.dm.capture_method)
            self.execute.assert_not_called()
            self.assertGreater(seconds, 0)
            now += seconds

        task.executor._wait_for_activity = advance
        with (
            patch.object(game_lifecycle, "_matching_local_processes", side_effect=[[game], [], []]),
            patch.object(game_lifecycle, "_can_terminate_pid", return_value=True),
            patch.object(game_lifecycle, "_resolve_start_controller", return_value=self.controller),
            patch.object(game_lifecycle, "time", clock),
        ):
            self.assertTrue(wait_with_game_closed(task, due, on_closed=lambda at: events.append(("closed", at))))
        self.assertEqual(events, ["release", "stop_window", "kill", ("closed", due), ("launch", due), "main"])
        self.assertTrue(session.closed)
        self.assertFalse(self.lifecycle.offline)

    def test_existing_client_without_window_in_this_session_only(self):
        self.processes.return_value = [
            Mock(info={"pid": 1, "name": "other.exe"}),
            Mock(info={"pid": 2, "name": "AZURPROMILIAJP.EXE"}),
        ]
        self.admin.return_value = False
        with patch.object(game_process.win_api, "process_session_id", return_value=self.lifecycle.local.session) as sid:
            self.assertEqual(self.lifecycle.start(self.controller), (True, False))
            self.controller._wait_until_started_window_stable.assert_called_once()
            self.controller._wait_until_device_ready.assert_called_once_with(refresh_first=True)
            sid.assert_called_once_with(2)
            self.admin.assert_not_called()
            self.execute.assert_not_called()
        self.admin.return_value = True
        with patch.object(game_process.win_api, "process_session_id", return_value=self.lifecycle.local.session + 1):
            self.assertEqual(self.lifecycle.start(self.controller), (True, True))
            self.execute.assert_called_once()

    def test_exit_after_task_only_stops_same_session_and_exact_path(self):
        matches = Mock(info={"pid": 11, "name": self.exe.name, "exe": str(self.exe)})
        remote = Mock(info={"pid": 12, "name": self.exe.name, "exe": str(self.exe)})
        hidden = Mock(info={"pid": 13, "name": self.exe.name, "exe": None})
        other = Mock(info={"pid": 14, "name": self.exe.name, "exe": "D:/other/AzurPromilia.exe"})
        self.processes.return_value = [remote, hidden, matches, other]
        with (
            patch.object(game_lifecycle, "current_session_id", return_value=1),
            patch.object(game_lifecycle, "_process_session_id", side_effect=lambda pid: 2 if pid == 12 else 1),
        ):
            self.lifecycle.stop_window(SimpleNamespace(exe_full_path=str(self.exe)))
        matches.kill.assert_called_once()
        for proc in (remote, hidden, other):
            proc.kill.assert_not_called()

    def test_capture_disconnected_with_live_window_only_waits(self):
        self.dm.hwnd_window = Mock(exists=True)
        self.controller._wait_until_started_window_stable.return_value = False
        self.assertEqual(self.lifecycle.start(self.controller), (False, False))
        self.execute.assert_not_called()
        self.controller._wait_until_device_ready.assert_not_called()
        self.dm.hwnd_window.bring_to_front.assert_not_called()

    def test_cancel_missing_path_and_admin_check_never_dispatch(self):
        self.controller._cancelled.return_value = True
        self.assertEqual(self.lifecycle.start(self.controller), (False, False))
        self.controller._cancelled.return_value = False
        self.dm.get_exe_path.return_value = None
        self.assertEqual(self.lifecycle.start(self.controller), (False, False))
        self.dm.get_exe_path.return_value = str(self.exe)
        self.admin.return_value = False
        self.assertEqual(self.lifecycle.start(self.controller), (False, False))
        self.bus.restart_admin.emit.assert_called_once()
        self.execute.assert_not_called()

    def test_cancel_during_argument_build_prevents_dispatch(self):
        def arguments(device):
            self.controller._cancelled.return_value = True
            return "-test"

        self.controller._launch_arguments.side_effect = arguments
        self.assertEqual(self.lifecycle.start(self.controller), (False, False))
        self.execute.assert_not_called()
        self.controller._wait_until_started_window_stable.assert_not_called()

    def test_cancel_during_resize_preserves_dispatch_but_not_readiness(self):
        self.controller.resize_to_requested_size.side_effect = self.controller.exit_event.set
        self.assertEqual(self.lifecycle.start(self.controller), (False, True))
        self.execute.assert_called_once()
        self.bus.starting_emulator.emit.assert_not_called()

    def test_cancel_during_child_focus_does_not_report_ready(self):
        client = Mock()
        client.try_call.return_value = {"session": 9}
        self.dm.child_session_client = lambda: client
        self.dm.uses_child_session.return_value = True
        self.dm.hwnd_window = Mock(is_child_session=True)
        self.dm.hwnd_window.info.return_value = {"session": 9, "exists": True}
        self.dm.hwnd_window.bring_to_front.side_effect = self.controller.exit_event.set
        self.assertEqual(self.lifecycle.start(self.controller), (False, False))
        self.dm.hwnd_window.bring_to_front.assert_called_once()
        self.bus.starting_emulator.emit.assert_not_called()

    def test_concurrent_starts_share_dispatch_and_failure_then_allow_retry(self):
        for result in (False, True):
            with self.subTest(result=result), ThreadPoolExecutor(max_workers=2) as pool:
                entered, joined = threading.Event(), threading.Event()

                def dispatch(*args, **kwargs):
                    entered.set()
                    self.assertTrue(joined.wait(3))
                    return result

                def joining(*args, **kwargs):
                    joined.set()
                    return real_wait(*args, **kwargs)

                self.execute.reset_mock()
                self.execute.side_effect = dispatch
                real_wait = game_lifecycle.wait
                with patch.object(game_lifecycle, "wait", side_effect=joining):
                    first = pool.submit(self.lifecycle.start, self.controller)
                    self.assertTrue(entered.wait(3))
                    second = pool.submit(lifecycle_for(self.dm).start, self.controller)
                    self.assertEqual(first.result(timeout=4), (result, result))
                    self.assertEqual(second.result(timeout=4), (result, result))
                self.execute.assert_called_once()
        self.controller._wait_until_device_ready.assert_called_once()

    def test_cancelling_a_waiter_does_not_cancel_owner(self):
        entered, release = threading.Event(), threading.Event()

        def dispatch(*args, **kwargs):
            entered.set()
            return release.wait(3)

        self.execute.side_effect = dispatch
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(self.lifecycle.start, self.controller)
            try:
                self.assertTrue(entered.wait(3))
                waiter = Mock(exit_event=threading.Event())
                waiter._cancelled.return_value = True
                self.assertEqual(self.lifecycle.start(waiter), (False, False))
            finally:
                release.set()
            self.assertEqual(first.result(timeout=4), (True, True))
        self.execute.assert_called_once()

    def test_waiter_cancelled_as_owner_finishes_does_not_inherit_success(self):
        waiter = Mock(exit_event=threading.Event())
        waiter._cancelled.return_value = False
        flight = Future()

        def finish(flights, timeout):
            waiter.exit_event.set()
            flights[0].set_result((True, True))

        with (
            patch.object(self.lifecycle, "_flight", flight),
            patch.object(self.lifecycle, "_backend", GameBackend.WINDOWS),
            patch.object(game_lifecycle, "wait", side_effect=finish),
        ):
            self.assertEqual(self.lifecycle.start(waiter), (False, False))
            self.assertEqual(flight.result(timeout=0), (True, True))

    def test_delayed_process_after_timeout_and_explicit_close(self):
        self.controller._wait_until_started_window_stable.return_value = False
        with patch.object(game_process, "time") as clock:
            clock.monotonic.return_value = 100
            self.assertEqual(self.lifecycle.start(self.controller), (False, True))
            clock.monotonic.return_value = 101
            self.assertEqual(self.lifecycle.start(self.controller), (False, False))
            self.execute.assert_called_once()
            clock.monotonic.return_value = 111
            self.assertEqual(self.lifecycle.start(self.controller), (False, True))
            with patch.object(game_lifecycle, "_close_windows", return_value=True):
                self.assertEqual(close_game(_make_task(self.dm)), GameBackend.WINDOWS)
            self.assertEqual(self.lifecycle.start(self.controller, revisit=True), (False, True))
            self.assertEqual(self.execute.call_count, 3)

    def test_offline_wait_reserves_device_and_releases_after_exception(self):
        with self.assertRaisesRegex(ValueError, "stop"), self.lifecycle.offline_wait() as reserved:
            self.assertTrue(reserved)
            with ThreadPoolExecutor(max_workers=1) as pool:
                self.assertEqual(pool.submit(self.lifecycle.start, self.controller).result(timeout=3), (False, False))
            self.lifecycle.auto_start_child(3, {}, {}, lambda: True)
            self.execute.assert_not_called()
            raise ValueError("stop")
        self.assertFalse(self.lifecycle.offline)
        self.assertEqual(self.lifecycle.start(self.controller), (True, True))

    def test_child_auto_start_hands_off_to_task_and_ignores_stale_tab(self):
        client = Mock()
        client.try_call.return_value = {"ok": True, "session": 9}
        client.call.return_value = {"ok": True}
        self.dm.child_session_client = lambda: client
        self.dm.uses_child_session.return_value = True
        self.dm.hwnd_window = Mock(is_child_session=True, exists=False)
        self.dm.hwnd_window.info.return_value = {"session": 9, "exists": False}
        with patch.object(game_lifecycle, "child_session_launch_arguments", return_value="-test"):
            self.lifecycle.auto_start_child(9, {}, {}, Mock(side_effect=[True, False]))
            client.call.assert_not_called()
            self.lifecycle.auto_start_child(9, {}, {}, lambda: True)
        self.assertEqual(self.lifecycle.start(self.controller), (True, False))
        client.call.assert_called_once_with(
            "launch", session=9, path=str(self.exe), args="-test", cwd=str(self.exe.parent)
        )
        self.controller._wait_until_started_window_stable.assert_called_once()
        self.execute.assert_not_called()
        self.processes.assert_not_called()

    def test_child_session_change_during_connection_or_window_wait_fails_closed(self):
        client = Mock()
        client.try_call.return_value = {"ok": True, "session": 9}
        client.call.return_value = {"ok": True}
        self.dm.child_session_client = lambda: client
        self.dm.uses_child_session.return_value = True
        self.dm.hwnd_window = Mock(is_child_session=True)
        self.dm.hwnd_window.info.return_value = {"session": 10}
        self.assertEqual(self.lifecycle.start(self.controller), (False, False))
        client.call.assert_not_called()
        self.dm.hwnd_window.info.side_effect = [{"session": 9}, {"session": 9}, {"session": 10}]
        self.assertEqual(self.lifecycle.start(self.controller), (False, True))
        self.controller._wait_until_device_ready.assert_not_called()
        self.dm.hwnd_window.bring_to_front.assert_not_called()

    def test_close_requires_confirmation_from_the_same_agent(self):
        self.dm.uses_child_session.return_value = True
        client = Mock()
        self.dm.child_session_client = lambda: client
        self.dm.hwnd_window = Mock(is_child_session=True, exe_full_path=str(self.exe))
        before = {"session": 8, "exists": True}
        for after in ({}, {"session": 9, "exists": False}):
            with self.subTest(after=after):
                client.try_call.reset_mock()
                client.try_call.side_effect = [{"session": 8}, {"ok": True}]
                self.dm.hwnd_window.info.side_effect = [before, after]
                self.assertIsNone(close_game(_make_task(self.dm)))
                client.try_call.assert_called_with("kill_game", session=8)
        client.try_call.side_effect = [{"ok": True, "running": True}, None]
        self.assertFalse(self.lifecycle.stop_child(8))
        self.assertFalse(self.lifecycle.stop_child(8))

    def test_child_connection_cancel_or_backend_change_blocks_dispatch(self):
        client = Mock()
        client.try_call.return_value = None
        client.wait_until_reachable.return_value = False
        self.dm.child_session_client = lambda: client
        self.dm.uses_child_session.return_value = True
        self.controller.start_timeout = 1
        self.assertEqual(self.lifecycle.start(self.controller), (False, False))
        self.bus.child_session_connect.emit.assert_called_once()
        client.try_call.return_value = {"ok": True, "session": 9}
        self.dm.do_refresh.side_effect = lambda _: setattr(self.dm.uses_child_session, "return_value", False)
        self.assertEqual(self.lifecycle.start(self.controller), (False, False))
        client.call.assert_not_called()
        self.execute.assert_not_called()


class HomeProductionCloseGameTests(unittest.TestCase):
    def test_defaults_and_validation(self):
        task = HomeProductionTask(Mock(), SimpleNamespace(tr=str))
        self.assertIsNone(task.close_game_after(task.default_config))
        self.assertEqual(task.config_type["等待回访时关闭游戏"]["sub_configs"][True], ["关闭游戏等待分钟数"])
        self.assertEqual(task.close_game_after({"等待回访时关闭游戏": True}), 1800)
        self.assertEqual(task.close_game_after({"等待回访时关闭游戏": True, "关闭游戏等待分钟数": 45}), 2700)
        for bad in (0, -5, 1441, True, "30", 1.5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                task.close_game_after({"等待回访时关闭游戏": True, "关闭游戏等待分钟数": bad})


class GameLifecycleBackendTests(unittest.TestCase):
    def test_process_session_id_returns_current_session_int(self):
        sid = game_lifecycle._process_session_id(os.getpid())
        self.assertIsInstance(sid, int)

    def test_windows_close_tears_down_hwnd_and_capture_before_killing(self):
        with TemporaryDirectory() as tmp:
            exe = Path(tmp) / "AzurPromiliaJP.exe"
            exe.write_bytes(b"")
            events = []
            proc = Mock(pid=4321)
            proc.kill.side_effect = lambda: events.append("kill")
            capture = Mock()
            capture.close.side_effect = lambda: events.append("capture_close")
            hwnd_window = Mock(hwnd=999, exe_full_path=str(exe))
            hwnd_window.stop.side_effect = lambda: events.append("hwnd_stop")
            interaction = Mock()
            interaction.release_inputs.side_effect = lambda: events.append("release_inputs")
            interaction.on_destroy.side_effect = lambda: events.append("interaction_destroy")
            dm = SimpleNamespace(
                config={"pc_full_path": "", "selected_hwnd": 999, "preferred": "pc_999"},
                hwnd_window=hwnd_window,
                capture_method=capture,
                interaction=interaction,
                device_dict={"pc": {"device": "windows", "connected": False}},
                get_preferred_device=Mock(return_value={"device": "windows", "connected": True, "full_path": str(exe)}),
                get_exe_path=Mock(return_value=str(exe)),
                uses_child_session=Mock(return_value=False),
                do_refresh=Mock(side_effect=lambda current=False: events.append("refresh")),
                do_start=Mock(),
            )
            task = _make_task(dm)
            with (
                patch.object(game_lifecycle, "_matching_local_processes", side_effect=[[proc], [], []]),
                patch.object(game_lifecycle, "_can_terminate_pid", return_value=True),
            ):
                backend = close_game(task)
            self.assertEqual(backend, GameBackend.WINDOWS)
            self.assertEqual(dm.config["pc_full_path"], str(exe))
            self.assertEqual(dm.config["selected_hwnd"], 0)
            self.assertIsNone(dm.capture_method)
            self.assertIsNone(dm.hwnd_window)
            self.assertIsNone(dm.interaction)
            self.assertEqual(
                events,
                ["release_inputs", "interaction_destroy", "capture_close", "hwnd_stop", "kill", "refresh"],
            )

    def test_windows_close_skips_cleanly_when_lacking_terminate_permission(self):
        with TemporaryDirectory() as tmp:
            exe = Path(tmp) / "AzurPromilia.exe"
            exe.write_bytes(b"")
            proc = Mock(pid=8888)
            capture = Mock()
            hwnd_window = Mock(hwnd=555, exe_full_path=str(exe))
            interaction = Mock()
            dm = SimpleNamespace(
                config={"pc_full_path": str(exe), "selected_hwnd": 555},
                hwnd_window=hwnd_window,
                capture_method=capture,
                interaction=interaction,
                get_preferred_device=Mock(return_value={"device": "windows", "connected": True, "full_path": str(exe)}),
                get_exe_path=Mock(return_value=str(exe)),
                uses_child_session=Mock(return_value=False),
            )
            task = _make_task(dm)
            with (
                patch.object(game_lifecycle, "_matching_local_processes", return_value=[proc]),
                patch.object(game_lifecycle, "_can_terminate_pid", return_value=False),
            ):
                self.assertIsNone(close_game(task))
            proc.kill.assert_not_called()
            capture.close.assert_not_called()
            hwnd_window.stop.assert_not_called()
            self.assertIs(dm.capture_method, capture)
            self.assertIs(dm.hwnd_window, hwnd_window)
            task.log_warning.assert_called_once()

    def test_child_session_close_and_relaunch(self):
        with TemporaryDirectory() as tmp:
            exe = Path(tmp) / "AzurPromiliaJP.exe"
            exe.write_bytes(b"")
            client = Mock()
            client.try_call.return_value = {"ok": True, "session": 8}
            window = Mock(is_child_session=True, exe_full_path=str(exe))
            window.info.side_effect = [{"session": 8, "exists": True}, {"session": 8, "exists": False}]
            interaction = Mock()
            dm = SimpleNamespace(
                config={"pc_full_path": ""},
                hwnd_window=window,
                capture_method=Mock(),
                interaction=interaction,
                device_dict={"pc": {"device": "windows", "connected": False}},
                get_preferred_device=Mock(return_value={"device": "windows", "connected": True, "full_path": str(exe)}),
                get_exe_path=Mock(return_value=str(exe)),
                uses_child_session=Mock(return_value=True),
                child_session_client=Mock(return_value=client),
                do_refresh=Mock(),
                do_start=Mock(),
            )
            task = _make_task(dm)
            self.assertEqual(detect_backend(dm), GameBackend.CHILD_SESSION)
            self.assertEqual(close_game(task), GameBackend.CHILD_SESSION)
            client.try_call.assert_called_with("kill_game", session=8)
            self.assertEqual(dm.config["pc_full_path"], str(exe))

            controller = Mock(starting=False, _cancel_requested=threading.Event(), exit_event=task.executor.exit_event)
            controller._cancelled.return_value = False
            controller._launch_arguments.return_value = "-popupwindow"
            client.try_call.return_value = {"ok": True, "session": 8}
            client.call.return_value = {"ok": True}
            window.info.side_effect = None
            window.info.return_value = {"session": 8, "exists": False}
            task._app.start_controller = controller
            with patch.object(og, "app", None), patch.object(game_lifecycle.framework, "communicate"):
                relaunch_game(task, GameBackend.CHILD_SESSION)
            client.call.assert_called_once_with("launch", session=8, path=str(exe), args="-popupwindow", cwd=tmp)
            controller._wait_until_started_window_stable.assert_called_once()
            controller._wait_until_device_ready.assert_called_once_with(refresh_first=True)
            interaction.on_run.assert_called_once()
            self.assertFalse(task._logged_in)
            task.ensure_main.assert_called_once_with(time_out=120.0)

    def test_cloud_close_wait_with_none_interaction_and_relaunch(self):
        session = Mock(hwnd=0)
        capture = Mock(connected=Mock(return_value=True))
        dm = SimpleNamespace(
            cloud_selected=True,
            _session=session,
            capture_method=capture,
            interaction=Mock(),
            device_dict={"browser": {"device": "browser", "connected": True}},
            get_preferred_device=Mock(return_value={"device": "browser", "connected": True}),
            ensure_cloud_connected=Mock(return_value=True),
            _browser_executable=Mock(return_value=None),
            do_refresh=Mock(),
            do_start=Mock(),
        )

        def disconnect():
            dm._session = None
            dm.capture_method = None
            dm.interaction = None
            dm.device_dict["browser"]["connected"] = False

        dm.stop_hwnd = Mock(side_effect=disconnect)
        task = _make_task(dm)
        self.assertEqual(detect_backend(dm), GameBackend.CLOUD)

        controller = Mock(starting=False, _cancel_requested=threading.Event())

        def fake_start_device(initial_refresh_done=False):
            dm._session = Mock(hwnd=1234)
            dm.capture_method = Mock(connected=Mock(return_value=True))
            dm.interaction = Mock()
            task.executor.interaction = dm.interaction
            return True

        controller.start_device.side_effect = fake_start_device
        task._app.start_controller = controller

        now = [100.0]

        def advance(_t):
            now[0] += 0.5

        task.executor._wait_for_activity = Mock(side_effect=advance)
        with (
            patch.object(og, "app", None),
            patch.object(game_lifecycle.time, "time", side_effect=lambda: now[0]),
        ):
            result = wait_with_game_closed(task, 101.0)

        self.assertTrue(result)
        dm.stop_hwnd.assert_called_once()
        self.assertIsNotNone(dm.interaction)
        controller.start_device.assert_called_once_with(initial_refresh_done=True)
        task.ensure_main.assert_called_once_with(time_out=120.0)

    def test_windows_relaunch_without_admin_avoids_restart_admin(self):
        with TemporaryDirectory() as tmp:
            exe = Path(tmp) / "AzurPromiliaJP.exe"
            exe.write_bytes(b"")
            dm = SimpleNamespace(
                config={"pc_full_path": str(exe)},
                hwnd_window=None,
                capture_method=Mock(connected=Mock(return_value=True)),
                interaction=Mock(),
                device_dict={"pc": {"device": "windows", "connected": False, "full_path": str(exe)}},
                get_preferred_device=Mock(
                    return_value={"device": "windows", "connected": False, "full_path": str(exe)}
                ),
                get_exe_path=Mock(return_value=str(exe)),
                do_refresh=Mock(),
                do_start=Mock(),
            )
            task = _make_task(dm)
            controller = Mock(
                starting=False,
                start_method="os.startfile",
                _cancel_requested=threading.Event(),
                _wait_login_page_after_ready=False,
                _wait_allow_main=False,
            )
            controller.exit_event = task.executor.exit_event
            controller._cancelled.return_value = False
            controller._launch_arguments.return_value = "-start=azurpromilia_launcher"
            controller._wait_until_started_window_stable.return_value = True
            controller._wait_until_device_ready.return_value = True
            task._app.start_controller = controller
            with (
                patch.object(og, "app", None),
                patch.object(game_lifecycle, "is_admin", return_value=False),
                patch("src.core.game_process.game_running", return_value=False),
                patch.object(game_lifecycle, "execute", return_value=True) as mock_exec,
            ):
                relaunch_game(task, GameBackend.WINDOWS)
            mock_exec.assert_called_once_with(
                str(exe), arguments="-start=azurpromilia_launcher", start_method="os.startfile"
            )
            controller.start_device.assert_not_called()
            controller._wait_until_started_window_stable.assert_called_once()
            controller._wait_until_device_ready.assert_called_once_with(refresh_first=True)
            controller.resize_to_requested_size.assert_called_once()
            task.ensure_main.assert_called_once_with(time_out=120.0)

    def test_wait_until_wake_respects_pause_stop_and_exit(self):
        task = _make_task()
        task.executor.paused = True
        ticks = [0]

        def unpause_later(_t):
            ticks[0] += 1
            if ticks[0] >= 2:
                task.executor.paused = False

        task.executor._wait_for_activity = Mock(side_effect=unpause_later)
        wait_until_wake(task, time.time() - 1)
        self.assertGreaterEqual(ticks[0], 2)

        task._enabled = False
        with self.assertRaises(TaskDisabledException):
            wait_until_wake(task, time.time() + 100)

        # Delegated sub-tasks (e.g. HomeDailyTask under DailyTask/SuperQueueTask) have
        # _enabled=False while executor.current_task is the active enabled parent task.
        task.executor.current_task = SimpleNamespace(_enabled=True, paused=False)
        wait_until_wake(task, time.time() - 1)
        task.executor.current_task._enabled = False
        with self.assertRaises(TaskDisabledException):
            wait_until_wake(task, time.time() + 100)
        task.executor.current_task = None

        task._enabled = True
        task.executor.exit_event.set()
        with self.assertRaises(FinishedException):
            wait_until_wake(task, time.time() + 100)

    def test_relaunch_cancels_start_controller_when_task_stopped(self):
        dm = SimpleNamespace(
            cloud_selected=True,
            get_preferred_device=Mock(return_value={"device": "browser", "connected": False}),
            do_refresh=Mock(),
            do_start=Mock(),
        )
        task = _make_task(dm)
        cancel_event = threading.Event()
        controller = Mock(starting=False, _cancel_requested=cancel_event)

        def block_until_cancelled(initial_refresh_done=False):
            task._enabled = False
            self.assertTrue(cancel_event.wait(timeout=1.0))
            return False

        controller.start_device.side_effect = block_until_cancelled
        task._app.start_controller = controller
        with patch.object(og, "app", None), self.assertRaises(TaskDisabledException):
            relaunch_game(task, GameBackend.CLOUD)
        task.ensure_main.assert_not_called()

    def test_early_wake_without_relaunch_does_not_restart_game(self):
        task = _make_task(SimpleNamespace())
        lifecycle = game_lifecycle.lifecycle_for(task.executor.device_manager)
        suppressed_during_wait = []

        def check_suppressed():
            suppressed_during_wait.append(lifecycle.offline)
            return True

        with (
            patch.object(game_lifecycle, "close_game", return_value=GameBackend.CLOUD),
            patch.object(game_lifecycle, "relaunch_game") as relaunch,
        ):
            res = wait_with_game_closed(
                task,
                time.time() + 3600,
                should_wake=check_suppressed,
                should_relaunch=lambda: False,
            )
        self.assertIsNone(res)
        self.assertEqual(suppressed_during_wait, [True])
        self.assertFalse(lifecycle.offline)
        relaunch.assert_not_called()


class HomeHibernationIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("src.home.terminal.HOME_TERMINAL_FILE", self.root / "terminal.json"))
        self.enterContext(patch("src.super_queue.store.QUEUE_TIMING_FILE", self.root / "timing.json"))
        self.terminal = HomeTerminal("")

    def test_run_production_closes_game_only_above_threshold_and_clears_scanned(self):
        now = [100.0]
        executor = Mock(pause_start=None)
        task = HomeDailyTask(executor, Mock(tr=str))
        task.tr = lambda message: message
        task.info_set = Mock()
        task.sleep = Mock(side_effect=lambda d: now.__setitem__(0, now[0] + d))
        task.loop = Mock(side_effect=lambda *a, **kw: iter(range(50)))
        scanned = {300000}
        seen_scanned = []

        def fake_run_once(_task, _terminal, *, scanned, **kwargs):
            seen_scanned.append(set(scanned))
            if len(seen_scanned) == 1:
                return "waiting", 120.0  # 20s <= 30s threshold: stay open
            if len(seen_scanned) == 2:
                return "waiting", 300.0  # 180s > 30s threshold: close game
            return "done", None

        def fake_wait(_task, wake_at, **kwargs):
            now[0] = wake_at
            return True

        with (
            patch("src.tasks.home_production.time.time", side_effect=lambda: now[0]),
            patch("src.tasks.home_production.run_once", side_effect=fake_run_once),
            patch("src.tasks.home_production.wait_with_game_closed", side_effect=fake_wait) as hibernate,
        ):
            self.assertTrue(run_production(task, self.terminal, scanned, close_game_after=30.0))

        hibernate.assert_called_once()
        self.assertEqual(hibernate.call_args.args[1], 300.0)
        self.assertEqual(seen_scanned, [{300000}, {300000}, set()])

    def test_daily_queue_runs_other_tasks_before_closing_game_for_long_revisit(self):
        now = [100.0]
        clock = SimpleNamespace(time=lambda: now[0])
        executor = Mock(pause_start=None)
        app = SimpleNamespace(tr=str)
        daily = DailyTask(executor, app)
        home = HomeDailyTask(executor, app)
        inventory = HomeInventoryTask(executor, app)
        production = HomeProductionTask(executor, app)
        executor.onetime_tasks = [daily, home, inventory, production]
        daily.config = {**daily.default_config, "生成汇总文件": False, "孵化奇波": True, "更新背包库存": True}
        home.config = {
            **home.default_config,
            "家园订单": True,
        }
        production.config = {
            **production.default_config,
            "等待回访时关闭游戏": True,
            "关闭游戏等待分钟数": 30,
        }
        inventory.config = dict(inventory.default_config)
        daily.ensure_main = Mock()
        daily.info_set = Mock()
        daily.screenshot = Mock()
        daily.log_info = Mock()
        daily.sleep = Mock(side_effect=lambda d: now.__setitem__(0, now[0] + d))
        daily.loop = Mock(side_effect=lambda *a, **kw: iter(range(30)))

        events = []
        daily.incubate.run = lambda *args, **kwargs: events.append("hatch")

        def fake_home_prepare(*, issued, recover_farm):
            self.assertEqual(recover_farm, daily._recover_farm)
            events.append("home_prepare")
            self.terminal.add_request(350000, 1)
            return True

        def fake_inv_prepare(*, issued=None, scanned):
            events.append("inventory_prepare")
            scanned.add(351000)
            return True

        home.prepare = Mock(side_effect=fake_home_prepare)
        inventory.prepare = Mock(side_effect=fake_inv_prepare)

        def fake_run_once(_task, _terminal, *, scanned, **kwargs):
            events.append(("visit", now[0], set(scanned)))
            return ("waiting", 2500.0) if now[0] < 2500.0 else ("done", None)

        def fake_hibernate(_task, wake_at, **kwargs):
            events.append(("hibernate", wake_at))
            now[0] = wake_at
            return True

        with (
            patch("src.tasks.daily.daily_queue.time", clock),
            patch("src.tasks.home_production.time", clock),
            patch("src.tasks.home_production.run_once", side_effect=fake_run_once),
            patch("src.tasks.daily.daily_queue.wait_with_game_closed", side_effect=fake_hibernate) as hibernate,
        ):
            daily.run()

        hibernate.assert_called_once()
        # Other tasks ran before hibernation, the final step inherited close_game_after,
        # and after relaunch scanned was cleared before final revisit.
        self.assertEqual(
            events,
            [
                "home_prepare",
                "hatch",
                "inventory_prepare",
                ("visit", 100.0, {351000}),
                ("hibernate", 2500.0),
                ("visit", 2500.0, set()),
            ],
        )

    def test_super_queue_closes_game_when_idle_waiting_for_home_revisit(self):
        now = [100.0]
        executor = Mock(current_task=None, current_job=None, exclusive_owner=None, paused=False, pause_start=None)
        executor.trigger_tasks = []
        app = SimpleNamespace(tr=str)
        host = SuperQueueTask(executor, app)
        home = HomeDailyTask(executor, app)
        production = HomeProductionTask(executor, app)
        executor.onetime_tasks = [host, home, production]
        host.sleep = Mock(side_effect=lambda d: now.__setitem__(0, now[0] + d))
        host.ensure_main = Mock()
        host.loop = Mock(side_effect=lambda *a, **kw: iter(range(30)))
        home.ensure_main = Mock()
        home.config = {
            **home.default_config,
            "家园订单": True,
        }
        production.config = {
            **production.default_config,
            "等待回访时关闭游戏": True,
            "关闭游戏等待分钟数": 30,
        }
        home._orders = Mock(side_effect=lambda s, t, i, sc, c: t.add_request(350000, 1))
        member = Member("task", f"{HomeDailyTask.__module__}.{HomeDailyTask.__name__}", cooldown=86400)
        plan = Plan((member,), production=True, threshold=3600)
        host.pending_plan = plan

        calls = []

        def fake_advance(_self, _task, **kwargs):
            calls.append(now[0])
            if len(calls) == 1:
                return "waiting", 2500.0  # 2400s > 1800s close_game_after (even though <= 3600s threshold)
            self.terminal.cancel_request(self.terminal.read()["requests"][0]["id"])
            host.executor.check_enabled.side_effect = TaskDisabledException()
            return "done", None

        def fake_hibernate(_task, wake_at, **kwargs):
            now[0] = wake_at
            return True

        with (
            patch("src.tasks.onetime.home_daily_task.claim_home"),
            patch("src.tasks.onetime.super_queue_task.time.time", side_effect=lambda: now[0]),
            patch("src.tasks.onetime.super_queue_task.check_terminal_account"),
            patch("src.tasks.onetime.super_queue_task.switch_home", side_effect=lambda task, target: target) as travel,
            patch.object(host, "ui_goto", return_value=True) as open_terminal,
            patch.object(ProductionJob, "advance", fake_advance),
            patch("src.tasks.onetime.super_queue_task.wait_with_game_closed", side_effect=fake_hibernate) as hibernate,
            self.assertRaises(TaskDisabledException),
        ):
            host.run()

        hibernate.assert_called_once()
        self.assertEqual(hibernate.call_args.args[1], 2500.0)
        self.assertEqual(calls, [100.25, 2500.0])
        self.assertEqual(open_terminal.call_count, 2)
        self.assertEqual([call.kwargs["target"] for call in travel.call_args_list], ["home", "world"] * 2)


if __name__ == "__main__":
    unittest.main()
