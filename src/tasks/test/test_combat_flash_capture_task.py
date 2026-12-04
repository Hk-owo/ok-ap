"""从同一个游戏捕获设备采集一段连续帧，用于核对战斗闪光。"""

import json
import time
from collections import deque
from pathlib import Path
from uuid import uuid4

import cv2
import win32gui

from src.config import make_bottom_left_black
from src.core.base_game_task import BaseGameTask
from src.core.game_window import ManualCaptureError, foreground_capture_window
from src.icons import Icons
from src.image.team_portraits import valid_frame
from src.tasks.trigger.auto_combat_task import DEFAULT_FLASH_SAMPLE_HZ, AutoCombatTask

CAPTURE_DURATION = 3.0
BUFFER_SIZE = 96
SAMPLE_WIDTH = 960


class TestCombatFlashCaptureTask(BaseGameTask):
    needs_frame = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = self.tr("战斗闪光采样")
        self.description = self.tr("连续采集三秒，用于检查格挡提示。")
        self.icon = Icons.Test
        self.visible = self.debug

    def run(self):
        auto_combat = self.executor.get_task_by_class(AutoCombatTask)
        hz = auto_combat.flash_sample_hz() if auto_combat else DEFAULT_FLASH_SAMPLE_HZ
        device = self.executor.device_manager
        method = device.capture_method
        samples = deque(maxlen=BUFFER_SIZE)
        interrupted = False
        try:
            with foreground_capture_window(device, method):
                self._capture(device, method, hz, samples)
        except ManualCaptureError as error:
            interrupted = True
            self.log_warning(self.tr(str(error)), notify=True)
            if not samples:
                return
        if not samples:
            self.log_warning(self.tr("未能获取游戏画面，请重试。"), notify=True)
            return
        folder, rate = self._save(samples, hz, interrupted=interrupted)
        self.log_info(f"Combat flash samples: {len(samples)} at {rate:.1f} Hz, {folder}", notify=True)

    @staticmethod
    def _check_capture_window(device, method, window, hwnd):
        if (device.capture_method is not method or device.hwnd_window is not window
                or window.hwnd != hwnd or win32gui.GetForegroundWindow() not in (hwnd, window.top_hwnd)):
            raise ManualCaptureError("截图时游戏窗口已失去焦点，请重试。")

    def _capture(self, device, method, hz, samples):
        delay = 1 / hz
        window = device.hwnd_window
        hwnd = window.hwnd
        next_capture = time.perf_counter()
        last_timestamp = None
        for _ in self.loop(time_out=CAPTURE_DURATION, yield_frame=False, raise_if_time_out=False):
            self.sleep(next_capture - time.perf_counter())
            self._check_capture_window(device, method, window, hwnd)
            next_capture = time.perf_counter() + delay
            frame = self.executor.next_frame(time_out=0.15)
            self._check_capture_window(device, method, window, hwnd)
            if not valid_frame(frame):
                continue
            timestamp = getattr(method, "frame_timestamp", None)
            if timestamp is None:
                timestamp = time.perf_counter()
            if last_timestamp is not None and timestamp <= last_timestamp:
                continue
            last_timestamp = timestamp
            height, width = frame.shape[:2]
            size = (min(width, SAMPLE_WIDTH), round(height * min(width, SAMPLE_WIDTH) / width))
            samples.append((timestamp, cv2.resize(frame[:, :, :3], size, interpolation=cv2.INTER_AREA)))

    def _save(self, samples, hz, *, interrupted):
        folder = Path("screenshots") / "combat-flash" / uuid4().hex
        folder.mkdir(parents=True)
        start = samples[0][0]
        elapsed = samples[-1][0] - start
        rate = (len(samples) - 1) / elapsed if elapsed > 0 else 0.0
        entries = []
        for index, (timestamp, image) in enumerate(samples):
            self.executor.check_enabled()
            name = f"{index:03}.png"
            success, encoded = cv2.imencode(".png", make_bottom_left_black(image))
            if not success:
                raise OSError(f"Could not encode combat flash frame {name}")
            (folder / name).write_bytes(encoded.tobytes())
            entries.append({"file": name, "offset_ms": round((timestamp - start) * 1000, 2)})
        (folder / "frames.json").write_text(
            json.dumps({"requested_hz": hz, "observed_hz": rate, "interrupted": interrupted,
                        "frames": entries}, indent=2),
            encoding="utf-8",
        )
        return folder.resolve(), rate
