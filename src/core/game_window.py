import time
from collections.abc import Mapping
from contextlib import contextmanager

import numpy as np
import psutil
import pywintypes
import win32gui
import win32process
from ok.device.capture import CAPTURE_BUSY_WAIT
from ok.task.exceptions import CaptureException

from src.interaction.child_session import child_session_window_id, is_child_session_window
from src.interaction.cloud_game import CloudCapture
from src.patches.window_capture_patch import local_capture_hwnd


class ManualCaptureError(RuntimeError):
    """本次截图未取得当前游戏窗口的可用画面。"""


def _child_in_front(window) -> bool:
    info = window.info()
    return bool(window.exists and window.is_foreground() and not info.get("iconic"))


def _child_capture_hwnd(window, *, prepare: bool) -> int:
    hwnd = child_session_window_id(window)
    if not hwnd:
        return 0
    if _child_in_front(window):
        return hwnd
    if not prepare or not window.bring_to_front():
        return 0
    for _ in range(5):
        window.do_update_window_size()
        if child_session_window_id(window) != hwnd:
            return 0
        if _child_in_front(window):
            return hwnd
        time.sleep(0.02)
    return 0


def capture_target_hwnd(window, method, *, prepare=False, refresh_child=False) -> int:
    """仅取帧前允许还原。云游戏读取视频流，远端句柄不能交给本机 Win32。"""
    if window is None or method is None:
        return 0
    if isinstance(method, CloudCapture):
        return window.hwnd if window is method.hwnd_window and method.connected() else 0
    if is_child_session_window(window):
        try:
            if refresh_child:
                window.do_update_window_size()
            return _child_capture_hwnd(window, prepare=prepare)
        except (OSError, pywintypes.error):
            return 0
    return local_capture_hwnd(window, prepare=prepare)


@contextmanager
def capture_window(device, method):
    """取帧前后核对连接和窗口。只有子会话需要激活并复核远端焦点。"""
    cloud = isinstance(method, CloudCapture)
    window = method.hwnd_window if cloud else getattr(device, "hwnd_window", None)

    def still_connected():
        return (
            device.capture_method is method and method.hwnd_window is window and (cloud or device.hwnd_window is window)
        )

    if method is None or window is None or not still_connected():
        raise ManualCaptureError("请先连接云游戏窗口。" if cloud else "请先连接游戏窗口，再截图。")
    child = not cloud and is_child_session_window(window)

    hwnd = capture_target_hwnd(window, method, prepare=True, refresh_child=True)
    if child and not hwnd:
        raise ManualCaptureError("无法将游戏窗口置于前台，已取消截图。")
    if not hwnd or not still_connected():
        raise ManualCaptureError("请先连接云游戏窗口。" if cloud else "未能获取游戏画面，请重试。")
    # 取帧期间若同一窗口被其他取帧请求还原，仅核对句柄无法排除旧帧。
    restored = getattr(window, "_capture_restore", None)
    yield method
    current = capture_target_hwnd(window, method, refresh_child=True)
    if child and not current:
        raise ManualCaptureError("截图时游戏窗口已失去焦点，请重试。")
    if not still_connected() or current != hwnd or restored is not getattr(window, "_capture_restore", None):
        raise ManualCaptureError("截图时云游戏连接已断开。" if cloud else "未能获取游戏画面，请重试。")


def capture_manual_frame(device):
    """从当前连接请求新帧，不使用执行器缓存。"""
    with capture_window(device, getattr(device, "capture_method", None)) as method:
        try:
            frame = method.get_frame(busy_wait=CAPTURE_BUSY_WAIT)
        except CaptureException as exc:
            raise ManualCaptureError("未能获取游戏画面，请重试。") from exc
    if frame is None:
        raise ManualCaptureError("未能获取游戏画面，请重试。")
    return frame


def matches_window_sample(previous: tuple[int | None, np.ndarray] | None, hwnd: int | None, pixels: np.ndarray) -> bool:
    """窗口相同、采样像素也相同时，画面仍停在上次中断的位置。"""
    return previous is not None and previous[0] == hwnd and np.array_equal(previous[1], pixels)


def find_game_hwnd(
    window_config: Mapping[str, object],
    timeout: float = 10.0,
    interval: float = 0.2,
    *,
    preferred_hwnd: int | None = None,
) -> int:
    """Find the visible top-level game window matching the configured features."""
    exe_config = window_config.get("exe", ())
    if isinstance(exe_config, str):
        exe_items: tuple[object, ...] = (exe_config,)
    elif isinstance(exe_config, (list, tuple, set)):
        exe_items = tuple(exe_config)
    else:
        exe_items = ()
    exe_names = {str(name).casefold() for name in exe_items if name}

    class_config = window_config.get("hwnd_class", ())
    if isinstance(class_config, str):
        class_items: tuple[object, ...] = (class_config,)
    elif isinstance(class_config, (list, tuple, set)):
        class_items = tuple(class_config)
    else:
        class_items = ()
    class_names = {str(name) for name in class_items if name}

    if not exe_names and not class_names:
        return 0

    deadline = time.monotonic() + timeout

    while True:
        candidates = []
        foreground_hwnd = win32gui.GetForegroundWindow()

        def collect(hwnd, _, candidates=candidates, foreground_hwnd=foreground_hwnd):
            """Collect candidate window handles matching the configured criteria."""
            try:
                if not win32gui.IsWindowVisible(hwnd):
                    return True

                if class_names and win32gui.GetClassName(hwnd) not in class_names:
                    return True

                if exe_names:
                    _, pid = win32process.GetWindowThreadProcessId(hwnd)
                    if psutil.Process(pid).name().casefold() not in exe_names:
                        return True

                left, top, right, bottom = win32gui.GetWindowRect(hwnd)
                area = max(0, right - left) * max(0, bottom - top)
                candidates.append((hwnd == preferred_hwnd, hwnd == foreground_hwnd, area, hwnd))
            except (OSError, psutil.Error, pywintypes.error):
                pass
            return True

        win32gui.EnumWindows(collect, None)

        if candidates:
            return max(candidates)[-1]

        if time.monotonic() >= deadline:
            return 0

        time.sleep(interval)
