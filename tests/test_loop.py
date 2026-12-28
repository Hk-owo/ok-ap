import unittest
from typing import TYPE_CHECKING, assert_type
from unittest.mock import patch

import numpy as np
from ok import WaitFailedException

from src.core.base_game_task import BaseGameTask

if TYPE_CHECKING:
    from src.core.base_mixin._typing import TaskMixinBase

    def check_mixin_loop(task: TaskMixinBase) -> None:
        assert_type(next(task.loop()), np.ndarray | None)
        assert_type(next(task.loop(yield_frame=True)), np.ndarray | None)
        assert_type(next(task.loop(yield_frame=False)), None)
        assert_type(next(task.loop(1, False)), None)


class DummyLoopTask(BaseGameTask):
    """用于测试 BaseGameTask.loop 生成器的轻量任务 stub。"""

    def __init__(self):
        self.now = 0.0
        self.frames = []
        self.frame_index = 0

    def next_frame(self):
        if not self.frames:
            return None
        frame = self.frames[self.frame_index % len(self.frames)]
        self.frame_index += 1
        return frame

    def active_time(self):
        return self.now

    def advance(self, timeout: float):
        self.now += timeout


class TestLoop(unittest.TestCase):
    """测试 self.loop 的超时、帧产出与异常控制。"""

    def setUp(self):
        self.task = DummyLoopTask()
        self.task.frames = ["frame_0", "frame_1", "frame_2"]

    def test_interrupt_returns_blocked_frame_and_restarts_timeout(self):
        self.task.sleep = self.task.advance
        self.task.frames = [None, "notice", "ready", "done"]
        yielded = []
        with patch(
            "src.core.base_game_task.raid_notice_visible", side_effect=lambda frame: frame == "notice"
        ) as notice:
            for frame, blocked in self.task.loop_with_raid_notice(1):
                yielded.append((frame, blocked))
                if not blocked:
                    self.task.advance(0.75)
        self.assertEqual(notice.call_count, 3)
        self.assertEqual(yielded, [(None, False), ("notice", True), ("ready", False), ("done", False)])
        self.assertAlmostEqual(self.task.now, 2.45)

    def test_notice_restarts_timeout_without_an_extra_round(self):
        self.task.sleep = self.task.advance
        self.task.frames = ["notice", "waiting", "late"]
        with patch("src.core.base_game_task.raid_notice_visible", side_effect=lambda frame: frame == "notice"):
            frames = self.task.loop_with_raid_notice(10)
            self.assertEqual(next(frames), ("notice", True))
            self.assertEqual(next(frames), ("waiting", False))
            self.task.advance(14)
            self.assertIsNone(next(frames, None))
            self.assertEqual(self.task.frame_index, 2)

    def test_loop_yields_frames(self):
        yielded = []
        for frame in self.task.loop(time_out=5.0):
            yielded.append(frame)
            self.task.advance(2.0)
            if len(yielded) == 3:
                break
        self.assertEqual(yielded, ["frame_0", "frame_1", "frame_2"])

    def test_loop_yield_frame_false(self):
        yielded = []
        for item in self.task.loop(time_out=5.0, yield_frame=False):
            yielded.append(item)
            self.task.advance(2.0)
            if len(yielded) == 2:
                break
        self.assertEqual(yielded, [None, None])

    def test_capture_timeout_yields_none_and_next_iteration_can_recover(self):
        frame = np.zeros((1, 1, 3), dtype=np.uint8)
        self.task.frames = [None, frame]
        frames = self.task.loop()
        self.assertIsNone(assert_type(next(frames), np.ndarray | None))
        self.assertIs(next(frames), frame)

    def test_loop_early_break(self):
        count = 0
        for _frame in self.task.loop(time_out=10.0):
            count += 1
            if count == 2:
                break
        self.assertEqual(count, 2)

    def test_loop_timeout_default_raises_timeout_error(self):
        iterations = 0
        with self.assertRaises(TimeoutError) as ctx:
            for _ in self.task.loop(time_out=3.0):
                iterations += 1
                self.task.advance(1.0)
        self.assertEqual(iterations, 3)
        self.assertIn("Loop time out.", str(ctx.exception))

    def test_loop_raise_if_time_out_false(self):
        iterations = 0
        for _ in self.task.loop(time_out=3.0, raise_if_time_out=False):
            iterations += 1
            self.task.advance(1.0)
        self.assertEqual(iterations, 3)

    def test_loop_raise_custom_exception_instance(self):
        with self.assertRaises(WaitFailedException) as ctx:
            for _ in self.task.loop(
                time_out=2.0,
                raise_if_time_out=WaitFailedException("Custom timeout"),
            ):
                self.task.advance(1.0)
        self.assertEqual(str(ctx.exception), "Custom timeout")

    def test_loop_raise_custom_exception_class(self):
        with self.assertRaises(RuntimeError) as ctx:
            for _ in self.task.loop(time_out=2.0, raise_if_time_out=RuntimeError):
                self.task.advance(1.0)
        self.assertIn("Loop time out.", str(ctx.exception))

    def test_loop_pause_awareness(self):
        """模拟任务暂停期间 active_time 不增长，循环总帧数增加。"""
        iterations = 0
        for _ in self.task.loop(time_out=2.0, raise_if_time_out=False):
            iterations += 1
            # 前两次迭代期间任务处于暂停状态，active_time 不增加
            if iterations > 2:
                self.task.advance(1.0)
        # 0s 跑两次（暂停），随后 1s 两次（达到 2s 超时），共 4 次
        self.assertEqual(iterations, 4)


if __name__ == "__main__":
    unittest.main()
