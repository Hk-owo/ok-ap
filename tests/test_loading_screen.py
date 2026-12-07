import unittest
from pathlib import Path

import cv2
import numpy as np

from src.core.base_mixin.ui_mixin import UIMixin
from src.image.loading_screen import loading_screen_visible

FIXTURE = Path(__file__).parent / "fixtures" / "loading" / "ornaments.png"


class TestLoadingScreen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 两张实机加载图中同一位置的原始裁片，徽标填充和装饰线亮度不同。
        image = cv2.imread(str(FIXTURE))
        assert image is not None
        cls.strips = np.vsplit(image, 2)

    def loading_frame(self, index=0):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[915:985] = self.strips[index]
        return frame

    def test_game_frames_at_different_progress_and_resolutions(self):
        for index in range(len(self.strips)):
            for size in ((1280, 720), (1920, 1080), (2560, 1440)):
                with self.subTest(sample=index, size=size):
                    frame = cv2.resize(self.loading_frame(index), size, interpolation=cv2.INTER_AREA)
                    self.assertTrue(loading_screen_visible(frame))
                    self.assertTrue(loading_screen_visible(cv2.cvtColor(frame, cv2.COLOR_BGR2BGRA)))

    def test_recolored_dim_lines_and_partial_fill(self):
        frame = self.loading_frame()
        # 反转明暗并把对比度限制在蓝通道，再模拟扫光使左侧一段细线部分不可见。
        frame[:, :, 0] = (255 - frame[:, :, 0]) // 3
        frame[:, :, 1:] = (125, 180)
        frame[:, 650:750] = frame[:, 260:261]
        self.assertTrue(loading_screen_visible(frame))

    def test_unrelated_bars_and_missing_frames(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        self.assertFalse(loading_screen_visible(None))
        self.assertFalse(loading_screen_visible(frame))
        cv2.line(frame, (305, 949), (1615, 949), (220, 160, 90), 2)
        self.assertFalse(loading_screen_visible(frame))
        frame = self.loading_frame()
        frame[:, 960:] = 0
        self.assertFalse(loading_screen_visible(frame))

    def test_task_can_check_current_or_supplied_frame(self):
        class _Task(UIMixin):
            frame: np.ndarray

        task = _Task()
        task.frame = self.loading_frame()
        self.assertTrue(task.is_loading_screen())
        self.assertFalse(task.is_loading_screen(np.zeros_like(task.frame)))
