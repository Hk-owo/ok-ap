import ctypes
import unittest
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np
import ok
import win32con
from ok.capture.windows.python_wgc import PythonHDRSession, PythonWGCSession
from ok.device.capture_methods import bitblt, bitblt_utils, hwnd_window, update
from ok.device.capture_methods.windows_graphics import WindowsGraphicsCaptureMethod
from ok.feature.Box import Box
from ok.util import window

from src.patches import window_capture_patch as capture


class TestWindowMonitor(unittest.TestCase):
    normal = (320, 191, 1936, 1119, 1920, 1080, 1.0)
    minimized = (-32000, -32000, 160, 28, 0, 0, 1.0)
    offscreen = (3000, 191, 1936, 1119, 1920, 1080, 1.0)

    def setUp(self):
        capture.install_window_capture_patch()
        self.device = Mock(capture_method=None, executor=Mock(paused=False))
        self.device.get_preferred_device.return_value = None
        self.events = self.enterContext(patch.object(hwnd_window, "communicate"))
        self.enterContext(patch.object(hwnd_window, "logger"))
        self.enterContext(patch.object(hwnd_window.HwndWindow, "update_window_size"))
        self.enterContext(patch.object(hwnd_window.HwndWindow, "handle_mute"))
        self.enterContext(patch.object(hwnd_window, "get_monitors_bounds", return_value=[(0, 0, 2560, 1440)]))
        self.enterContext(patch.object(hwnd_window, "is_foreground_window", return_value=False))
        self.enterContext(patch.object(hwnd_window, "find_hwnd", return_value=("game", 73, "", 0, 0, 1920, 1080, [])))
        self.bounds = self.enterContext(patch.object(window, "get_window_bounds", return_value=self.normal))
        self.gui = self.enterContext(patch.object(hwnd_window, "win32gui"))
        self.enterContext(patch.object(capture, "win32gui", self.gui))
        self.gui.IsWindow.return_value = True
        self.gui.IsIconic.side_effect = lambda _: self.bounds.return_value[4:6] == (0, 0)
        self.gui.ShowWindow.side_effect = lambda *_: setattr(self.bounds, "return_value", self.normal)
        self.target = hwnd_window.HwndWindow(Event(), "game", global_config=Mock(), device_manager=self.device)
        self.target.thread.join()
        self.device.capture_method = bitblt.BitBltCaptureMethod(self.target)
        self.assertTrue(self.target.pos_valid)
        self.bounds.return_value = self.minimized

    def test_monitor_keeps_minimized_window_geometry_without_restoring_or_pausing(self):
        for bounds in (self.minimized, (0, 1412, 160, 28, 0, 0, 1.0)):
            with self.subTest(bounds=bounds):
                self.bounds.return_value = bounds
                for _ in range(3):
                    self.target.do_update_window_size()
                self.assertTrue(self.target.pos_valid)
                self.assertEqual((self.target.x, self.target.y), (320, 191))
                self.assertEqual((self.target.client_width, self.target.client_height), (1920, 1080))
                self.gui.ShowWindow.assert_not_called()
                self.gui.SetForegroundWindow.assert_not_called()
                self.device.executor.pause.assert_not_called()
                self.events.notification.emit.assert_not_called()

    def test_bitblt_restores_only_when_requested_after_waiting(self):
        self.target.do_update_window_size()
        self.gui.ShowWindow.assert_not_called()
        pixels = np.zeros((32, 32, 3), np.uint8)
        with patch.object(bitblt, "capture_by_bitblt", return_value=pixels):
            self.assertIs(self.device.capture_method.do_get_frame(), pixels)
        self.gui.ShowWindow.assert_called_once_with(73, win32con.SW_SHOWNOACTIVATE)
        self.device.executor.pause.assert_not_called()

    def test_monitor_rechecks_stale_bounds_after_concurrent_restore(self):
        self.bounds.side_effect = [self.minimized, self.normal]
        self.gui.IsIconic.side_effect = None
        self.gui.IsIconic.return_value = False
        self.target.do_update_window_size()
        self.gui.ShowWindow.assert_not_called()
        self.device.executor.pause.assert_not_called()
        self.assertTrue(self.target.pos_valid)

    def test_restored_window_still_outside_screen_pauses(self):
        self.target.do_update_window_size()
        self.device.executor.pause.assert_not_called()
        self.bounds.return_value = self.offscreen
        self.target.do_update_window_size()
        self.gui.ShowWindow.assert_not_called()
        self.device.executor.pause.assert_called_once_with()
        self.events.notification.emit.assert_called_once()
        self.assertFalse(self.target.pos_valid)

    def test_wgc_stays_connected_while_minimized_and_rebuilds_on_frame_request(self):
        self.bounds.return_value = self.normal
        first, second = Mock(closed=False, stale=False), Mock(closed=False, stale=False)
        second.wait.return_value = np.zeros((1080, 1920, 3), np.uint8)
        with (
            patch("ok.device.capture_methods.windows_graphics.win32gui", self.gui),
            patch.object(WindowsGraphicsCaptureMethod, "_open_session", side_effect=[first, second]),
        ):
            method = WindowsGraphicsCaptureMethod(self.target)
            self.device.capture_method = method
            self.bounds.return_value = self.minimized
            self.target.do_update_window_size()
            self.device.executor.pause.assert_not_called()
            first.close.assert_not_called()
            self.assertTrue(method.connected())
            self.gui.ShowWindow.assert_not_called()
            self.assertIsNotNone(method.get_frame())
            self.gui.ShowWindow.assert_called_once_with(73, win32con.SW_SHOWNOACTIVATE)
            first.close.assert_called_once_with()
            self.assertIs(method.session, second)
            method.close()

    def test_failed_capture_restore_does_not_trigger_monitor_pause_or_background_retries(self):
        self.gui.ShowWindow.side_effect = OSError("restore failed")
        self.assertIsNone(self.device.capture_method.do_get_frame())
        self.target.do_update_window_size()
        self.gui.ShowWindow.assert_called_once_with(73, win32con.SW_SHOWNOACTIVATE)
        self.device.executor.pause.assert_not_called()
        self.events.notification.emit.assert_not_called()

    def test_monitor_does_not_restore_paused_or_unrelated_windows(self):
        self.device.executor.paused = True
        self.target.do_update_window_size()
        self.device.executor.paused = False
        self.target.pos_valid = True
        self.device.capture_method = Mock()
        self.target.do_update_window_size()
        self.target.pos_valid = True
        self.device.capture_method = bitblt.BitBltCaptureMethod(Mock())
        self.target.do_update_window_size()
        self.gui.ShowWindow.assert_not_called()


class TestWindowCapturePatch(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(ok, "windows_graphics_available"))
        self.enterContext(patch.object(update, "windows_graphics_available"))
        self.enterContext(patch.object(bitblt, "capture_by_bitblt"))
        self.enterContext(patch.object(bitblt_utils, "capture_by_bitblt"))

    def test_wgc_close_allows_late_frame_callback_during_native_release(self):
        capture.install_window_capture_patch()
        session = PythonWGCSession()
        pool = session.frame_pool = Mock()
        texture = session.cputex = Mock()
        session.request()
        callback = Thread(target=session.frame_arrived_callback)

        def release():
            # 模拟原生 Release 等待已派发的回调退出，超时只为防止回归时卡住测试。
            callback.start()
            callback.join(timeout=2)
            self.assertFalse(callback.is_alive(), "Release 持有回调所需的会话锁")

        texture.Release.side_effect = release
        session.close()
        self.assertTrue(session.closed)
        self.assertTrue(session.frame_event.is_set())
        self.assertFalse(session.frame_requested.is_set())
        pool.TryGetNextFrame.assert_not_called()
        session.close()
        pool.Close.assert_called_once_with()
        texture.Release.assert_called_once_with()

    def test_wgc_closed_event_and_pool_failure_still_release_remaining_resources_once(self):
        capture.install_window_capture_patch()
        session = PythonHDRSession()
        pool = session.frame_pool = Mock()
        pool.Close.side_effect = RuntimeError("pool closed")
        native = session.session = Mock()
        device = session.dxdevice = Mock()
        texture = session.cputex = Mock()
        session._on_closed()
        with self.assertRaisesRegex(RuntimeError, "pool closed"):
            session.close()
        session.close()
        pool.Close.assert_called_once_with()
        native.Close.assert_called_once_with()
        texture.Release.assert_called_once_with()
        device.Release.assert_called_once_with()

    def test_wgc_reopens_after_restore_for_probe_frame_region_and_gpu(self):
        capture.install_window_capture_patch()
        target = SimpleNamespace(
            app_exit_event=Event(),
            exists=True,
            hwnd=73,
            width=32,
            height=32,
            capture_target_signature=(73, 0, 32, 32),
            do_update_window_size=Mock(),
        )
        pixels = np.full((32, 32, 3), 12, np.uint8)
        box = Box(0, 0, 4, 4)
        sessions = [Mock(closed=False, stale=False) for _ in range(5)]
        for session in sessions:
            session.wait.return_value = pixels
        sessions[3].wait.return_value = pixels[:4, :4]
        sessions[4].wait.return_value = [(0, 0)]
        with (
            patch.object(capture.win32gui, "IsWindow", return_value=True),
            patch.object(capture.win32gui, "IsIconic", return_value=False) as iconic,
            patch.object(capture.win32gui, "ShowWindow") as show,
            patch.object(WindowsGraphicsCaptureMethod, "_open_session", side_effect=sessions),
        ):
            method = WindowsGraphicsCaptureMethod(target)
            show.side_effect = lambda *_: setattr(iconic, "return_value", False)
            iconic.return_value = True
            self.assertIs(method.get_frame_for_probe(1), pixels)
            iconic.return_value = True
            self.assertIs(method.get_frame(), pixels)
            iconic.return_value = True
            self.assertIs(method.get_region(box, (32, 32)), sessions[3].wait.return_value)
            iconic.return_value = True
            self.assertEqual(method.recognize_gpu(templates=[(box, pixels[:4, :4])])[1][0].confidence, 1)
            sessions[0].request.assert_not_called()
            for session in sessions[:-1]:
                session.close.assert_called_once_with()
            self.assertTrue(method.connected())
            self.assertEqual(show.call_args_list, [call(73, win32con.SW_SHOWNOACTIVATE)] * 4)
            self.assertEqual(target.do_update_window_size.call_count, 4)
            method.close()

    def test_bitblt_waits_for_restore_before_using_updated_client_size(self):
        capture.install_window_capture_patch()
        target = SimpleNamespace(
            hwnd=73,
            width=0,
            height=0,
            real_x_offset=0,
            real_y_offset=0,
            real_width=0,
            real_height=0,
            window_width=34,
            window_height=36,
        )

        def refresh():
            target.width = target.height = 32

        target.do_update_window_size = refresh
        method = bitblt.BitBltCaptureMethod(target)
        pixels = np.zeros((32, 32, 3), np.uint8)
        with (
            patch.object(capture.win32gui, "IsWindow", return_value=True),
            patch.object(capture.win32gui, "IsIconic", side_effect=[True, True, False, False, False]),
            patch.object(capture.win32gui, "ShowWindow") as show,
            patch.object(bitblt, "capture_by_bitblt", return_value=pixels) as read,
        ):
            self.assertIs(method.do_get_frame(), pixels)
        show.assert_called_once_with(73, win32con.SW_SHOWNOACTIVATE)
        read.assert_called_once_with(method, 73, 32, 32, 1, 3, bitblt.render_full)

    def test_restore_only_resets_the_matching_wgc_session(self):
        target = SimpleNamespace(
            app_exit_event=Event(), exists=True, hwnd=73, capture_target_signature=(73, 0, 1920, 1080)
        )
        first = Mock(closed=False, stale=False)
        second = Mock(closed=False, stale=False)
        with (
            patch.object(ok.og, "device_manager") as device,
            patch.object(capture.win32gui, "IsWindow", return_value=True),
            patch.object(WindowsGraphicsCaptureMethod, "_open_session", side_effect=[first, second]),
        ):
            method = WindowsGraphicsCaptureMethod(target)
            device.capture_method = method
            capture.reset_restored_wgc(74)
            first.close.assert_not_called()
            capture.reset_restored_wgc(73)
            first.close.assert_called_once_with()
            self.assertTrue(method.connected())
            self.assertIs(method.session, second)
            method.close()
            capture.reset_restored_wgc(73)
            self.assertIsNone(method.session)
            device.capture_method = Mock(capture_target_signature=(73,))
            capture.reset_restored_wgc(73)
            device.capture_method.close.assert_not_called()

    def test_windows_10_probes_wgc_at_startup_and_connection(self):
        with patch.object(window, "WINDOWS_BUILD_NUMBER", 19045):
            capture.install_window_capture_patch()
            capture.install_window_capture_patch()
        self.assertIs(ok.windows_graphics_available, capture._bordered_wgc_available)
        self.assertIs(update.windows_graphics_available, capture._bordered_wgc_available)
        with patch("ok.rotypes.roapi.GetActivationFactory", return_value=Mock()):
            self.assertTrue(ok.windows_graphics_available())
        with patch("ok.rotypes.roapi.GetActivationFactory", side_effect=OSError("unavailable")):
            self.assertFalse(update.windows_graphics_available())

    def test_other_builds_keep_framework_probe(self):
        original = ok.windows_graphics_available, update.windows_graphics_available
        for build in (19040, 20348, 26100):
            with patch.object(window, "WINDOWS_BUILD_NUMBER", build):
                capture.install_window_capture_patch()
            self.assertEqual((ok.windows_graphics_available, update.windows_graphics_available), original)

    def mock_drawing(self):
        capture.install_window_capture_patch()
        self.assertIs(bitblt.capture_by_bitblt, bitblt_utils.capture_by_bitblt)
        gui = self.enterContext(patch.object(capture, "win32gui"))
        gui.IsIconic.return_value = False
        gui.CreateBitmap.return_value.Detach.return_value = 32
        gui.CreateCompatibleDC.return_value = 45
        gui.SelectObject.return_value = 56
        draw = self.enterContext(patch.object(capture, "_print_window", return_value=True))
        read = self.enterContext(patch.object(capture, "_get_bits"))
        return gui, draw, read

    def test_render_full_reads_private_bitmap_and_crops_client_pixels(self):
        gui, draw, read = self.mock_drawing()
        image = np.arange(5 * 6 * 4, dtype=np.uint8).reshape(5, 6, 4)

        def copy(bitmap, size, address):
            self.assertEqual((bitmap, size), (32, image.nbytes))
            ctypes.memmove(address, image.ctypes.data, size)
            return size

        read.side_effect = copy
        frame = bitblt.capture_by_bitblt(None, 73, 4, 2, 2, 3, True)
        np.testing.assert_array_equal(frame, image[3:, 2:])
        draw.assert_called_once_with(73, 45, bitblt_utils.PW_RENDERFULLCONTENT)
        self.assertEqual(gui.SelectObject.call_args_list, [call(45, 32), call(45, 56)])
        gui.DeleteDC.assert_called_once_with(45)
        gui.DeleteObject.assert_called_once_with(32)

    def test_access_denied_never_reads_desktop_or_old_pixels(self):
        gui, draw, read = self.mock_drawing()

        def denied(*args):
            ctypes.set_last_error(5)
            return False

        draw.side_effect = denied
        with self.assertRaisesRegex(OSError, "WinError 5"):
            bitblt.capture_by_bitblt(None, 73, 4, 2, 0, 0, True)
        read.assert_not_called()
        gui.GetWindowDC.assert_not_called()
        gui.DeleteDC.assert_called_once_with(45)
        gui.DeleteObject.assert_called_once_with(32)

    def test_minimized_overlay_is_restored_before_drawing(self):
        gui, draw, read = self.mock_drawing()
        gui.IsIconic.side_effect = [True, False]
        read.return_value = 32
        frame = bitblt_utils.capture_by_bitblt(None, 73, 4, 2, 0, 0, True)
        self.assertEqual(frame.shape, (2, 4, 4))
        gui.ShowWindow.assert_called_once_with(73, win32con.SW_SHOWNOACTIVATE)
        draw.assert_called_once()

    def test_failed_restore_or_incomplete_capture_does_not_return_pixels(self):
        gui, draw, read = self.mock_drawing()
        gui.IsIconic.return_value = True
        gui.ShowWindow.side_effect = OSError("window disappeared")
        self.assertIsNone(bitblt.capture_by_bitblt(None, 73, 4, 2, 0, 0, True))
        draw.assert_not_called()
        gui.IsIconic.return_value = False
        read.return_value = 1
        with self.assertRaisesRegex(OSError, "incomplete"):
            bitblt.capture_by_bitblt(None, 73, 4, 2, 0, 0, True)
        gui.DeleteDC.assert_called_once_with(45)
        gui.DeleteObject.assert_called_once_with(32)
