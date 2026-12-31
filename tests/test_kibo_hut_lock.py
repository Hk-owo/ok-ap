"""奇波管理任务的纯逻辑与配置回归测试。"""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

from src.config import config as app_config
from src.tasks.onetime.kibo_hut_lock_task import (
    GRADE_OPTIONS,
    MODE_ATTR,
    MODE_CLEAN,
    NAME_CONFIG_KEY,
    NEVER_UNLOCK_KEY,
    RARE_PRESET_KEY,
    RARE_PRESET_NAMES,
    SLOT_LOCKED,
    SLOT_UNCHANGED,
    SLOT_UNLOCKED,
    STAT_KEYS,
    WEEKLY_BOSS_KEY,
    WEEKLY_BOSS_NAMES,
    WORK_MODE_KEY,
    KiboHutLockTask,
    grade_from_pixels,
    is_rare_from_pixels,
    lock_state,
    locked_from_pixels,
    matches_requirement,
    name_matches,
    normalize_name,
    parse_grade,
    parse_name_targets,
    parse_page,
)


class TestGradeParsing(unittest.TestCase):
    def test_parse_grade(self):
        cases = {
            "A16,850": "A",
            "S1.970": "S",
            "SS29,687": "SS",
            "SSS1,032": "SSS",
            "D220": "D",
            "C21.0%": "C",
            "": None,
            "战斗信息": None,
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(parse_grade(text), expected)

    def test_parse_page(self):
        self.assertEqual(parse_page("01奇波小屋"), 1)
        self.assertEqual(parse_page("20奇波小屋"), 20)
        self.assertIsNone(parse_page("奇波小屋"))

    def test_parse_page_when_hut_is_renamed(self):
        """回归：小屋名字可被玩家任意改名，页码必须只读开头两位数字。"""
        # 名字改成数字、文字、空，或在名字里含数字，都不能影响页码。
        cases = {
            "8": None,
            "16 123": 16,  # 名字改成 "123"
            "08 奇波小屋": 8,  # 名字保持默认
            "08123": 8,  # OCR 去掉空格，32 位数字连写
            "15奇波小屋": 15,
            "20仓库": 20,  # 名字改成别处
            "07": 7,  # 名字留空
            "47msUID": 47,  # 调试叠字噪声仍取开头数字
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(parse_page(text), expected)

    def test_old_lock_icon_prefix_no_longer_used(self):
        """回归：旧页码框把锁定图标 OCR 成 '8' 拼出 '815...'，解析取前两位得到 81。"""
        # 现在页码框从图标右侧起且 det=False，输入里不应再有该前缀。
        self.assertEqual(parse_page("15奇波小屋"), 15)
        self.assertNotEqual(parse_page("815奇波小屋"), 15)  # 证实旧输入确实会被误读

    def test_parse_page_requires_leading_prefix_and_valid_range(self):
        """审查回归：页码必须锚定标题开头且在 01-80，别处的数字/越界不当页码。"""
        self.assertIsNone(parse_page("仓库16"))  # 数字不在开头
        self.assertIsNone(parse_page("99"))  # 越界
        self.assertIsNone(parse_page("81奇波小屋"))  # 81 越界
        self.assertIsNone(parse_page("00奇波小屋"))  # 0 越界
        self.assertEqual(parse_page("80奇波小屋"), 80)  # 边界内
        self.assertEqual(parse_page("01"), 1)  # 边界内


class TestGradeFromPixels(unittest.TestCase):
    @staticmethod
    def _glyph(hues, width, digits=0):
        """构造花体区域：金色花体带深棕描边，右侧可附纯金色数值像素。"""
        pixels = np.zeros((20, width + digits, 3), dtype=np.uint8)
        # 花体描边（深棕 BGR 40,80,120），满足 outline 检测条件
        pixels[:, :width] = (40, 80, 120)
        # 花体内部填充，按指定色相
        for h in hues:
            bgr = cv2.cvtColor(np.array([[[h, 200, 200]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
            pixels[3:17, :width] = bgr
        # 数值：纯金色，无深棕描边
        if digits:
            pixels[5:15, width:] = (30, 160, 220)
        return pixels

    def test_gold_single_s(self):
        pixels = self._glyph([20], 6)  # 单花体，窄描边
        self.assertEqual(grade_from_pixels("S", pixels, 1)[0], "S")

    def test_gold_double_s(self):
        pixels = self._glyph([20], 11)  # 双花体，宽描边
        self.assertEqual(grade_from_pixels("S", pixels, 1)[0], "SS")

    def test_purple_is_sss(self):
        pixels = self._glyph([150, 160], 12)  # 紫/粉花体
        self.assertEqual(grade_from_pixels("S", pixels, 1)[0], "SSS")

    def test_digits_do_not_inflate_single_s(self):
        """回归：单花体紧贴纯金色数值时，不得因数值金色误判为 SS。"""
        pixels = self._glyph([20], 6, digits=12)
        self.assertEqual(grade_from_pixels("S", pixels, 1)[0], "S")

    def test_non_s_grade_bypasses_pixels(self):
        pixels = self._glyph([150], 12)
        self.assertEqual(grade_from_pixels("A", pixels, 1)[0], "A")

    def test_digits_only_ocr_falls_back_to_outline(self):
        """回归：OCR 漏读花体只返回数字时，用描边宽度兜底判级。"""
        pixels = self._glyph([20], 11, digits=12)  # 双花体+数值
        self.assertEqual(grade_from_pixels("209", pixels, 1)[0], "SS")
        pixels_single = self._glyph([20], 6, digits=12)  # 单花体+数值
        self.assertEqual(grade_from_pixels("427", pixels_single, 1)[0], "S")


class TestRequirement(unittest.TestCase):
    def test_any_stat_reaching_grade_locks(self):
        grades = {"生命": "A", "攻击": "S", "防御": "A"}
        requirement = dict.fromkeys(STAT_KEYS, "S")
        self.assertTrue(matches_requirement(grades, requirement))

    def test_higher_grade_satisfies_lower_threshold(self):
        self.assertTrue(matches_requirement({"攻击": "SSS"}, {"攻击": "S"}))
        self.assertTrue(matches_requirement({"攻击": "SS"}, {"攻击": "SS"}))

    def test_lower_grade_does_not_satisfy(self):
        self.assertFalse(matches_requirement({"攻击": "A"}, {"攻击": "SS"}))
        self.assertFalse(matches_requirement({"攻击": "S"}, {"攻击": "SSS"}))

    def test_off_never_satisfies(self):
        self.assertFalse(matches_requirement({"攻击": "SSS"}, {"攻击": "关闭"}))
        self.assertFalse(matches_requirement({}, {}))


def _bright_lock_icon(locked: bool, size=(70, 67)) -> np.ndarray:
    """1080p 小屋实机锁按钮。未锁时框内 98.8% 的像素都符合旧灰色阈值。"""
    path = Path(__file__).parent / "fixtures/kibo" / ("hut_locked.png" if locked else "hut_unlocked.png")
    pixels = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    assert pixels is not None, path
    return cv2.resize(pixels, size)


class TestLockIcon(unittest.TestCase):
    @staticmethod
    def _pixels(color, size=(24, 24)):
        pixels = np.zeros((*size, 3), dtype=np.uint8)
        pixels[:] = color
        return pixels

    def test_gold_icon_is_locked(self):
        # BGR: gold lock has high R/G and low B.
        self.assertTrue(locked_from_pixels(self._pixels((40, 180, 255))))

    def test_gray_icon_is_unlocked(self):
        self.assertFalse(locked_from_pixels(self._pixels((160, 160, 160))))

    def test_unexpected_shape_is_unlocked(self):
        self.assertFalse(locked_from_pixels(np.zeros((10, 10), dtype=np.uint8)))

    def test_lock_on_light_backdrop_at_different_resolutions(self):
        for size in ((54, 51), (70, 67), (106, 101)):
            for state in (False, True):
                with self.subTest(size=size, state=state):
                    self.assertIs(lock_state(_bright_lock_icon(state, size)), state)

    def test_partial_gold_and_occlusions_are_not_unlocked(self):
        partial = _bright_lock_icon(False)
        partial[32:38, 24:28] = (53, 191, 255)
        plate = self._pixels((196, 207, 203), size=(67, 70))
        for color in ((154, 155, 151), (255, 255, 255)):
            cv2.circle(plate, (32, 34), 20, color, -1)
            self.assertIsNone(lock_state(plate))
        edge = self._pixels((205, 205, 205))
        edge[:, :5] = 70
        stripe = self._pixels((150, 150, 150))
        stripe[10:12, :] = 215
        for pixels in (partial, edge, stripe):
            self.assertIsNone(lock_state(pixels))


class TestSetLocked(unittest.TestCase):
    def setUp(self):
        self.task = KiboHutLockTask(mock.MagicMock(), mock.MagicMock())
        self.task.executor.method.width = 800
        self.task.executor.method.height = 450
        self.task.executor.device_manager.supported_ratio = 16 / 9
        self.click = mock.Mock(return_value=True)
        self.task.click_relative = self.click
        self.task.active_time = mock.Mock(side_effect=iter(i * 0.6 for i in range(100)))
        self.blank = np.full((450, 800, 3), 72, np.uint8)
        self.unlocked = self.blank.copy()
        self.unlocked[62:74, 647:661] = 160
        self.locked = self.blank.copy()
        self.locked[62:74, 647:661] = (40, 180, 255)

    def toggle(self, target, frames, guard=lambda frame: True):
        self.task.loop = mock.Mock(return_value=iter(frames))
        return self.task._set_locked(target, guard)

    def test_unreadable_icon_is_unknown(self):
        for pixels in (None, self.blank, self.blank[:0], np.full_like(self.blank, 160)):
            self.assertIsNone(lock_state(pixels))

    def test_guard_rejects_write_without_click(self):
        self.assertFalse(self.toggle(False, [self.locked], lambda f: False))
        self.click.assert_not_called()

    def test_no_valid_fresh_frame_skips_click_on_both_paths(self):
        for target in [False, True]:
            self.assertFalse(self.toggle(target, [None, self.blank]))
        self.click.assert_not_called()

    def test_already_at_target(self):
        self.assertFalse(self.toggle(True, [self.locked]))
        self.assertFalse(self.toggle(False, [self.unlocked]))
        self.click.assert_not_called()

    def test_guard_uses_exact_write_frame(self):
        calls = []
        self.assertTrue(self.toggle(False, [self.locked, self.unlocked], lambda f: calls.append(f) or True))
        self.assertIs(calls[0], self.locked)
        self.assertIs(calls[1], self.unlocked)
        self.click.assert_called_once()

    def test_unknown_frame_after_unlock_does_not_confirm(self):
        self.task.log_warning = mock.Mock()
        self.assertFalse(self.toggle(False, [self.locked, self.blank, None]))
        self.click.assert_called_once()
        self.task.log_warning.assert_called_once()

    def test_unlock_animation_temporarily_obscures_rare_icon(self):
        # 实机解锁时灰锁先出现，奇特标记区域稍后才恢复。遮挡帧不能确认或重发。
        task = self.task
        grades = dict.fromkeys(STAT_KEYS, "C")
        task._wait_detail = mock.Mock(return_value=(self.locked, grades, {}))
        task._selected = mock.Mock(return_value=True)
        task._read_name = mock.Mock(return_value="岩甲蜥")
        task._read_grade_info = mock.Mock(return_value=(grades, {}))
        task._is_rare = mock.Mock(side_effect=[False, False, None, None, False])
        task.loop = mock.Mock(return_value=[self.locked, self.locked, self.unlocked, self.unlocked])
        action = task._scan_slot(67, 133, {"生命": "SSS"}, 0.35, unlock_enabled=True, page=1)
        self.assertEqual(action, SLOT_UNLOCKED)
        self.assertEqual(task._is_rare.call_count, 5)
        self.click.assert_called_once()

    def test_uncertain_guard_cannot_authorize_or_confirm_unlock(self):
        self.assertFalse(self.toggle(False, [self.locked], lambda _: None))
        self.click.assert_not_called()
        guard = mock.Mock(side_effect=[True, None, False, True])
        self.assertFalse(self.toggle(False, [self.locked, self.unlocked, self.unlocked, self.unlocked], guard))
        self.assertEqual(guard.call_count, 3)
        self.click.assert_called_once()

    def test_changed_target_after_click_does_not_confirm(self):
        self.assertFalse(self.toggle(True, [self.unlocked, self.locked], lambda frame: frame is self.unlocked))

    def test_late_response_does_not_repeat(self):
        self.assertTrue(self.toggle(True, [self.unlocked, self.unlocked, self.locked]))
        self.click.assert_called_once()

    def test_retries_swallowed_input_on_same_card(self):
        self.click.side_effect = [False, True, True]
        self.assertTrue(self.toggle(True, [self.unlocked] * 5 + [self.locked]))
        self.assertEqual(self.click.call_count, 3)

    def test_lock_with_missing_stats_and_bright_button_at_1440p(self):
        # #463 第 5 页：攻击、防御漏读，破韧值和暴击率均已达到 S。
        task = self.task
        task.executor.method.width = 2560
        task.executor.method.height = 1440
        frame = np.full((1440, 2560, 3), 200, np.uint8)
        frame[340:470, 580:755] = (235, 235, 200)  # 第 2 行第 3 格高亮
        frame[478:510, 628:730] = 65
        frame[483:504, 650:675] = 250
        frame[185:252, 2054:2124] = _bright_lock_icon(False)
        locked = frame.copy()
        locked[185:252, 2054:2124] = _bright_lock_icon(True)
        task._read_page = mock.Mock(return_value=5)
        task._read_name = mock.Mock(return_value="普通甲")
        task.log_info = mock.Mock()
        grades = ["B2,684", "", "", "S224", "S49.7%", "C52"]
        task.ocr_batch = mock.Mock(return_value=[SimpleNamespace(name=g) if g else None for g in grades])
        task.loop = mock.Mock(side_effect=[iter([frame, frame]), iter([frame, locked])])
        action = task._scan_slot(208, 133, dict.fromkeys(STAT_KEYS, "S"), 0.35, page=5)
        self.assertEqual(action, SLOT_LOCKED)
        self.click.assert_called_once_with(653 / 800, 70 / 450)

    def test_partial_grades_on_write_frame_block_unlock(self):
        task = self.task
        task._wait_detail = mock.Mock(return_value=(self.locked, dict.fromkeys(STAT_KEYS, "C"), {}))
        task._selected = mock.Mock(return_value=True)
        task._read_name = mock.Mock(return_value="普通甲")
        task._is_rare = mock.Mock(return_value=False)
        task._read_grade_info = mock.Mock(return_value=(dict.fromkeys(STAT_KEYS[:-1], "C"), {}))
        task.loop = mock.Mock(return_value=[self.locked])
        action = task._scan_slot(208, 133, {"超限强度": "S"}, 0.35, unlock_enabled=True, page=5)
        self.assertEqual(action, SLOT_UNCHANGED)
        self.click.assert_not_called()

    def test_selected_card_disappears_before_protective_lock(self):
        self.task._wait_detail = mock.Mock(return_value=(self.unlocked, None, {}))
        self.task._read_name = mock.Mock(return_value="阿玛尔蒂亚")
        self.task.loop = mock.Mock(return_value=[self.blank])
        self.task._selected = mock.Mock(return_value=False)
        self.task._scan_slot(67, 59, {}, 0.35, name_targets=["阿玛尔蒂亚"], page=1)
        self.click.assert_not_called()


class TestGotoNextPage(unittest.TestCase):
    """回归：翻页必须等页码到位，不能连续按键翻过头直到报错。"""

    def setUp(self):
        self.task = KiboHutLockTask(mock.MagicMock(), mock.MagicMock())
        self.frame = np.zeros((10, 10, 3), dtype=np.uint8)

    def test_stops_when_target_page_reached(self):
        pages = [2, 2, 3]
        now = 0.0

        def frames():
            nonlocal now
            for timestamp in (0, 0.01, 0.05, 0.1, 0.2, 0.3):
                now = timestamp
                yield self.frame

        with (
            mock.patch.object(self.task, "next_frame", return_value=self.frame),
            mock.patch.object(self.task, "_read_page", side_effect=pages) as read,
            mock.patch.object(self.task, "is_loading_screen", return_value=False),
            mock.patch.object(self.task, "active_time", side_effect=lambda: now),
            mock.patch.object(self.task, "loop", return_value=frames()),
            mock.patch.object(self.task, "send_key") as send_key,
        ):
            self.assertTrue(self.task._goto_next_page(3))
            self.assertEqual(now, 0.3)
            self.assertEqual(read.call_count, 3)
        self.assertEqual(send_key.call_count, 1)

    def test_returns_false_when_page_jumps_past_target(self):
        with (
            mock.patch.object(self.task, "next_frame", return_value=self.frame),
            mock.patch.object(self.task, "_read_page", side_effect=[4]),
            mock.patch.object(self.task, "is_loading_screen", return_value=False),
            mock.patch.object(self.task, "active_time", return_value=0),
            mock.patch.object(self.task, "loop", return_value=[self.frame] * 2),
            mock.patch.object(self.task, "send_key") as send_key,
        ):
            self.assertFalse(self.task._goto_next_page(3))
        # 页码已变化（2->4）即停止，不继续盲按。
        self.assertEqual(send_key.call_count, 0)


class TestTryEnterHut(unittest.TestCase):
    """回归：不在小屋界面时先按 P，改键后按住 Alt 点击右上角图标兜底。"""

    def setUp(self):
        self.task = KiboHutLockTask(mock.MagicMock(), mock.MagicMock())
        self.frame = np.zeros((10, 10, 3), dtype=np.uint8)
        self.task.active_time = mock.Mock(side_effect=iter(i * 2 for i in range(20)))

    def test_already_in_hut_does_nothing(self):
        with (
            mock.patch.object(self.task, "loop", return_value=[self.frame]),
            mock.patch.object(self.task, "_is_in_hut", return_value=True),
            mock.patch.object(self.task, "send_key") as send_key,
            mock.patch.object(self.task, "send_key_down") as key_down,
            mock.patch.object(self.task, "click_relative") as click,
        ):
            self.assertTrue(self.task._try_enter_hut())
        send_key.assert_not_called()
        key_down.assert_not_called()
        click.assert_not_called()

    def test_initial_confirm_window_is_long_enough_for_window_restore(self):
        """回归：启动瞬间窗口未恢复可见读不到页码，确认窗口必须够长。

        若初始确认窗口太短（如 2 秒，短于 ok-ap 激活窗口所需时间），会误判
        "不在小屋"并按 P，把已打开的小屋关掉。这里断言首次确认 loop 的超时
        至少 5 秒，覆盖窗口恢复 + OCR 时间。
        """
        with (
            mock.patch.object(self.task, "loop", return_value=[self.frame]) as loop,
            mock.patch.object(self.task, "_is_in_hut", return_value=True),
            mock.patch.object(self.task, "send_key"),
        ):
            self.assertTrue(self.task._try_enter_hut())
        first_timeout = loop.call_args_list[0].args[0]
        self.assertGreaterEqual(first_timeout, 5)

    def test_enters_by_p(self):
        # 首个有效帧未在小屋 -> 按 P；同一 loop 的下一帧读到页码。
        with (
            mock.patch.object(self.task, "loop", return_value=[self.frame, self.frame]),
            mock.patch.object(self.task, "_hut_entry_visible", return_value=True),
            mock.patch.object(self.task, "_is_in_hut", side_effect=[False, True]),
            mock.patch.object(self.task, "send_key") as send_key,
            mock.patch.object(self.task, "send_key_down") as key_down,
        ):
            self.assertTrue(self.task._try_enter_hut())
        send_key.assert_called_once_with("p", down_time=0.09)
        key_down.assert_not_called()

    def test_enters_by_alt_icon_when_key_remapped(self):
        # 按 P 无效；同一 loop 下一帧按住 Alt 点击图标，再下一帧进入。
        with (
            mock.patch.object(self.task, "loop", return_value=[self.frame] * 4),
            mock.patch.object(self.task, "_hut_entry_visible", return_value=True),
            mock.patch.object(self.task, "_is_in_hut", side_effect=[False, False, False, True]),
            mock.patch.object(self.task, "send_key") as send_key,
            mock.patch.object(self.task, "send_key_down") as key_down,
            mock.patch.object(self.task, "send_key_up") as key_up,
            mock.patch.object(self.task, "click_relative") as click,
            mock.patch.object(self.task, "sleep"),
        ):
            self.assertTrue(self.task._try_enter_hut())
        send_key.assert_called_once_with("p", down_time=0.09)
        key_down.assert_called_once_with("alt")
        key_up.assert_called_once_with("alt")
        click.assert_called_once()
        # 点击坐标为正比相对坐标，且不依赖红点。
        x, y = click.call_args.args
        self.assertAlmostEqual(x, 742 / 800)
        self.assertAlmostEqual(y, 20 / 450)

    def test_alt_is_released_even_if_click_fails(self):
        with (
            mock.patch.object(self.task, "loop", return_value=[self.frame] * 4),
            mock.patch.object(self.task, "_hut_entry_visible", return_value=True),
            mock.patch.object(self.task, "_is_in_hut", return_value=False),
            mock.patch.object(self.task, "send_key"),
            mock.patch.object(self.task, "send_key_down") as key_down,
            mock.patch.object(self.task, "send_key_up") as key_up,
            mock.patch.object(self.task, "click_relative", side_effect=RuntimeError("boom")),
            mock.patch.object(self.task, "sleep"),
            self.assertRaisesRegex(RuntimeError, "boom"),
        ):
            self.task._try_enter_hut()
        key_down.assert_called_once_with("alt")
        key_up.assert_called_once_with("alt")

    def test_all_empty_frames_no_input(self):
        """审查回归(P2)：全程空帧时不按 P、不按 Alt、不点击坐标。"""
        with (
            mock.patch.object(self.task, "loop", return_value=[None, None]),
            mock.patch.object(self.task, "send_key") as send_key,
            mock.patch.object(self.task, "send_key_down") as key_down,
            mock.patch.object(self.task, "click_relative") as click,
        ):
            self.assertFalse(self.task._try_enter_hut())
        send_key.assert_not_called()
        key_down.assert_not_called()
        click.assert_not_called()

    def test_alt_press_rejected_skips_icon_click(self):
        """审查回归(P2)：Alt 按下被拒绝时不点击图标，且已松键。"""
        with (
            mock.patch.object(self.task, "loop", return_value=[self.frame, self.frame]),
            mock.patch.object(self.task, "_hut_entry_visible", return_value=True),
            mock.patch.object(self.task, "_is_in_hut", return_value=False),
            mock.patch.object(self.task, "send_key"),
            mock.patch.object(self.task, "send_key_down", return_value=False) as key_down,
            mock.patch.object(self.task, "send_key_up") as key_up,
            mock.patch.object(self.task, "click_relative") as click,
        ):
            self.assertFalse(self.task._try_enter_hut())
        key_down.assert_called_once_with("alt")
        click.assert_not_called()
        key_up.assert_not_called()  # 未按下成功，无需松键

    def test_one_valid_frame_then_empty_frames_do_not_send_alt_or_click(self):
        """审查回归(P2)：曾见过一张未知画面，后续全空帧也不能继续盲按 Alt/点击。"""
        with (
            mock.patch.object(self.task, "loop", return_value=[self.frame, None, None, None, None]),
            mock.patch.object(self.task, "_hut_entry_visible", return_value=True),
            mock.patch.object(self.task, "_is_in_hut", return_value=False),
            mock.patch.object(self.task, "send_key") as send_key,
            mock.patch.object(self.task, "send_key_down") as key_down,
            mock.patch.object(self.task, "send_key_up") as key_up,
            mock.patch.object(self.task, "click_relative") as click,
        ):
            self.assertFalse(self.task._try_enter_hut())
        send_key.assert_called_once_with("p", down_time=0.09)
        key_down.assert_not_called()
        key_up.assert_not_called()
        click.assert_not_called()

    def test_entry_requires_visible_icon(self):
        """审查回归(P2)：入口区域无内容（纯色）时不发送任何输入。"""

        def fake_box(_coords):
            box = mock.MagicMock()
            box.crop_frame.side_effect = lambda frame: frame[4:40, 722:764]
            return box

        blank = np.full((450, 800, 3), 120, dtype=np.uint8)
        with mock.patch.object(self.task, "_box", side_effect=fake_box):
            self.assertFalse(self.task._hut_entry_visible(blank))
            # 同一区域有可见图标内容时才允许按 P。
            visible = blank.copy()
            visible[10:30, 730:750] = (255, 255, 255)
            with mock.patch.object(self.task, "_ui_page_appear_in_frame", return_value=False):
                self.assertFalse(self.task._hut_entry_visible(visible))
            with mock.patch.object(self.task, "_ui_page_appear_in_frame", return_value=True):
                self.assertTrue(self.task._hut_entry_visible(visible))
            with (
                mock.patch.object(self.task, "loop", return_value=[blank, blank]),
                mock.patch.object(self.task, "_is_in_hut", return_value=False),
                mock.patch.object(self.task, "send_key") as send_key,
                mock.patch.object(self.task, "send_key_down") as key_down,
                mock.patch.object(self.task, "click_relative") as click,
            ):
                self.assertFalse(self.task._try_enter_hut())
        send_key.assert_not_called()
        key_down.assert_not_called()
        click.assert_not_called()

    def test_cancel_during_alt_releases_key_and_propagates(self):
        from ok import TaskDisabledException

        def frames():
            yield self.frame
            yield self.frame
            raise TaskDisabledException()

        self.task.loop = mock.Mock(return_value=frames())
        self.task._is_in_hut = mock.Mock(return_value=False)
        self.task._hut_entry_visible = mock.Mock(return_value=True)
        self.task.send_key = mock.Mock()
        self.task.send_key_down = mock.Mock(return_value=True)
        self.task.send_key_up = mock.Mock()
        self.task.click_relative = mock.Mock()
        with self.assertRaises(TaskDisabledException):
            self.task._try_enter_hut()
        self.task.send_key_up.assert_called_once_with("alt")
        self.task.click_relative.assert_not_called()

    def test_delayed_entry_during_alt_sends_no_click(self):
        self.task.loop = mock.Mock(return_value=iter([self.frame] * 3))
        self.task._is_in_hut = mock.Mock(side_effect=[False, False, True])
        self.task._hut_entry_visible = mock.Mock(return_value=True)
        self.task.send_key = mock.Mock()
        self.task.send_key_down = mock.Mock(return_value=True)
        self.task.send_key_up = mock.Mock()
        self.task.click_relative = mock.Mock()
        self.assertTrue(self.task._try_enter_hut())
        self.task.send_key_up.assert_called_once_with("alt")
        self.task.click_relative.assert_not_called()

    def test_hut_number_requires_hut_controls(self):
        self.task.ocr = mock.Mock(return_value=[])
        self.task._page_text = mock.Mock(return_value="58")
        self.assertFalse(self.task._is_in_hut(self.frame))
        self.task._page_text.return_value = "08 自定义名字"
        self.task.ocr.return_value = [mock.Mock()]
        self.task.ocr.return_value[0].name = "移动奇波"
        self.assertTrue(self.task._is_in_hut(self.frame))

    def test_is_in_hut_false_on_loading(self):
        with mock.patch.object(self.task, "is_loading_screen", return_value=True):
            self.assertFalse(self.task._is_in_hut(self.frame))


class TestRunStartup(unittest.TestCase):
    """回归：启动检测只读页码，不要求六维，避免点选奇波后卡在启动。"""

    def setUp(self):
        self.task = KiboHutLockTask(mock.MagicMock(), mock.MagicMock())
        self.frame = np.zeros((10, 10, 3), dtype=np.uint8)

    def test_start_does_not_wait_for_grades(self):
        # 页码可读=2，六维永远读不到；run 应照常进入扫描（而非卡在启动检测）。
        self.task.config_str = mock.Mock(return_value="SS")
        self.task.config_int = mock.Mock(return_value=1)  # 只扫 1 页，避免翻页
        self.task.config_float = mock.Mock(return_value=0.1)
        self.task.info_set = mock.Mock()
        self.task.log_info = mock.Mock()
        with (
            mock.patch.object(self.task, "_try_enter_hut", return_value=True),
            mock.patch.object(self.task, "loop", return_value=[self.frame]),
            mock.patch.object(self.task, "is_loading_screen", return_value=False),
            mock.patch.object(self.task, "_read_page", return_value=1),
            mock.patch.object(self.task, "_read_grades", return_value=None),
            mock.patch.object(self.task, "_scan_slot", return_value=False) as scan,
        ):
            self.task.run()
        self.assertEqual(scan.call_count, len((67, 137, 208, 278, 348, 419)) * len((59, 133, 208, 282, 356)))

    def test_start_past_last_page_explains_empty_range(self):
        task = self.task
        task.tr = lambda message: message
        task.config_str = mock.Mock(side_effect=lambda k, d="": "S" if k in STAT_KEYS else d)
        task.config_int = mock.Mock(side_effect=lambda k, d=0: 2 if k == "扫描页数" else d)
        task.config_float = mock.Mock(return_value=0.35)
        task._try_enter_hut = mock.Mock(return_value=True)
        task.loop = mock.Mock(return_value=[self.frame])
        task._read_page = mock.Mock(return_value=5)
        task.log_info = mock.Mock()
        task._scan_slot = mock.Mock()
        task._goto_next_page = mock.Mock()
        task.run()
        task._scan_slot.assert_not_called()
        task._goto_next_page.assert_not_called()
        message = task.log_info.call_args.args[0]
        self.assertIn("第 5 页", message)
        self.assertIn("第 2 页", message)
        self.assertIn("未扫描", message)


class TestAttributeCounter(unittest.TestCase):
    """审查回归：上锁与解锁必须分别统计，不能都算作「已锁定」。"""

    def test_lock_and_unlock_are_reported_separately(self):
        task = KiboHutLockTask(mock.MagicMock(), mock.MagicMock())
        task.config_str = mock.Mock(side_effect=lambda k, d="": "S" if k in STAT_KEYS else d)
        task.config_int = mock.Mock(side_effect=lambda k, d=0: {"扫描页数": 1}.get(k, d))
        task.config_float = mock.Mock(return_value=0.1)
        task.info_set = mock.Mock()
        task.log_info = mock.Mock()
        task.tr = lambda message: message
        # 用不同的上锁/解锁计数（2 上锁、1 解锁），确保两个键分别上报：
        # 若都写到同一键，按具体键的断言必然失败。
        actions = iter([SLOT_LOCKED, SLOT_LOCKED, SLOT_UNLOCKED, SLOT_UNCHANGED])
        with (
            mock.patch.object(task, "_try_enter_hut", return_value=True),
            mock.patch.object(task, "loop", return_value=[mock.MagicMock()]),
            mock.patch.object(task, "is_loading_screen", return_value=False),
            mock.patch.object(task, "_read_page", return_value=1),
            mock.patch.object(task, "_scan_slot", side_effect=lambda *a, **k: next(actions, SLOT_UNCHANGED)),
        ):
            task.run()
        task.info_set.assert_any_call("已锁定奇波", "2")
        task.info_set.assert_any_call("已解锁奇波", "1")
        self.assertTrue(any("上锁 2 只，解锁 1 只" in str(c) for c in task.log_info.call_args_list))


class TestRareIcon(unittest.TestCase):
    """奇特图标识别：普通奇波图标行为空，异色/闪光/星彩任一即判奇特。"""

    @staticmethod
    def _blank():
        # 实机普通奇波图标行是纯背景灰绿 BGR(187,195,189)，HSV 饱和度约 10。
        return np.full((40, 80, 3), (187, 195, 189), dtype=np.uint8)

    def test_plain_kibo_is_not_rare(self):
        self.assertFalse(is_rare_from_pixels(self._blank()))

    def test_incomplete_icon_is_unknown(self):
        icon = self._blank()
        icon[5:10, 5:10] = (40, 180, 240)
        self.assertIsNone(is_rare_from_pixels(icon))
        self.assertIsNone(is_rare_from_pixels(np.zeros_like(icon)))

    def test_gold_flash_is_rare(self):
        pixels = self._blank()
        pixels[5:35, 5:35] = (40, 180, 240)  # 金色闪光星
        self.assertTrue(is_rare_from_pixels(pixels))

    def test_pale_purple_shiny_is_rare(self):
        """回归：异色淡紫兔子头饱和度低（实测均值约77），不能被漏检。"""
        pixels = self._blank()
        # 淡紫蓝 BGR，饱和度约 80（H≈120）
        hsv = np.array([[[120, 80, 200]]], dtype=np.uint8)
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
        pixels[5:35, 5:35] = bgr
        self.assertTrue(is_rare_from_pixels(pixels))

    def test_blue_star_is_rare(self):
        pixels = self._blank()
        pixels[5:35, 5:35] = (230, 200, 140)  # 蓝紫黄渐变星彩
        self.assertTrue(is_rare_from_pixels(pixels))

    def test_combined_flash_shiny_is_rare(self):
        """防呆需覆盖组合：闪光星+异色兔头同时出现仍判奇特（闪光异色）。"""
        pixels = self._blank()
        pixels[5:35, 5:18] = (40, 180, 240)  # 金色闪光星
        hsv = np.array([[[120, 80, 200]]], dtype=np.uint8)
        pixels[5:35, 20:35] = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]  # 淡紫异色
        self.assertTrue(is_rare_from_pixels(pixels))

    def test_combined_flash_star_is_rare(self):
        """防呆需覆盖组合：闪光星+星彩同时出现仍判奇特（闪光星彩）。"""
        pixels = self._blank()
        pixels[5:35, 5:18] = (40, 180, 240)  # 金色闪光星
        pixels[5:35, 20:35] = (230, 200, 140)  # 蓝紫星彩
        self.assertTrue(is_rare_from_pixels(pixels))

    def test_invalid_pixels_not_rare(self):
        self.assertFalse(is_rare_from_pixels(np.zeros((10, 10), dtype=np.uint8)))
        self.assertFalse(is_rare_from_pixels(None))


class TestUnlockLogic(unittest.TestCase):
    """解锁分支：奇特永不解锁、双重确认缺失不解锁、普通未达标确认后解锁。"""

    def setUp(self):
        self.task = KiboHutLockTask(mock.MagicMock(), mock.MagicMock())
        self.task._read_name = mock.Mock(return_value="普通甲")
        self.task.loop = mock.Mock(side_effect=lambda *a, **kw: iter([np.zeros((10, 10, 3), np.uint8)] * 2))
        self.task._read_grade_info = mock.Mock(return_value=(dict.fromkeys(STAT_KEYS, "C"), {}))
        self.task._selected = mock.Mock(return_value=True)

    def _run_scan(self, grades, rare, unlock_enabled):
        req = dict.fromkeys(STAT_KEYS, "S")
        details = {s: (g, g) for s, g in grades.items()}
        result = (mock.MagicMock(), grades, details)
        with (
            mock.patch.object(self.task, "click_relative", return_value=True),
            mock.patch.object(self.task, "sleep"),
            mock.patch.object(self.task, "_wait_detail", return_value=result),
            mock.patch.object(self.task, "_is_rare", return_value=rare),
            mock.patch.object(self.task, "log_info"),
            mock.patch.object(self.task, "_set_locked") as set_locked,
        ):
            self.task._scan_slot(100, 100, req, 0.35, unlock_enabled, page=1)
        return set_locked

    def test_rare_under_grade_never_unlocked(self):
        """奇特奇波未达标：即便开启解锁也不解锁，而是防呆上锁。"""
        grades = dict.fromkeys(STAT_KEYS, "C")
        set_locked = self._run_scan(grades, rare=True, unlock_enabled=True)
        set_locked.assert_called_once()
        self.assertTrue(set_locked.call_args.args[0])  # target=True 上锁

    def test_rare_under_grade_locked_even_without_unlock_switch(self):
        """防呆上锁与解锁开关无关：未开启解锁时未达标奇特奇波也强制上锁。"""
        grades = dict.fromkeys(STAT_KEYS, "D")
        set_locked = self._run_scan(grades, rare=True, unlock_enabled=False)
        set_locked.assert_called_once()
        self.assertTrue(set_locked.call_args.args[0])

    def test_rare_at_grade_still_locked(self):
        grades = dict.fromkeys(STAT_KEYS, "S")
        set_locked = self._run_scan(grades, rare=True, unlock_enabled=True)
        set_locked.assert_called_once()
        self.assertTrue(set_locked.call_args.args[0])

    def test_plain_under_grade_no_confirm_no_unlock(self):
        grades = dict.fromkeys(STAT_KEYS, "C")
        set_locked = self._run_scan(grades, rare=False, unlock_enabled=False)
        set_locked.assert_not_called()

    def test_unknown_rare_state_cannot_unlock(self):
        self._run_scan(dict.fromkeys(STAT_KEYS, "C"), rare=None, unlock_enabled=True).assert_not_called()

    def test_special_name_with_missed_icon_cannot_unlock(self):
        self.task._read_name = mock.Mock(return_value="闪光甲")
        self._run_scan(dict.fromkeys(STAT_KEYS, "C"), rare=False, unlock_enabled=True).assert_not_called()

    def test_plain_under_grade_confirmed_unlocked(self):
        grades = dict.fromkeys(STAT_KEYS, "C")
        set_locked = self._run_scan(grades, rare=False, unlock_enabled=True)
        set_locked.assert_called_once()
        self.assertFalse(set_locked.call_args.args[0])

    def test_unlock_requires_both_config_switches(self):
        # 双重确认：两个开关同时开启才返回 True。
        for unlock, confirm, expected in [(0, 0, False), (1, 0, False), (0, 1, False), (1, 1, True)]:
            with self.subTest(unlock=unlock, confirm=confirm):
                self.task.config_str = mock.Mock(return_value="S")
                self.task.config_int = mock.Mock(
                    side_effect=lambda k, d=0: {
                        "扫描页数": 1,
                        "⚠️解锁未达标奇波": unlock,
                        "⚠️我已了解解锁风险": confirm,
                    }.get(k, d)
                )
                self.task.config_float = mock.Mock(return_value=0.1)
                self.task.info_set = mock.Mock()
                with (
                    mock.patch.object(self.task, "_try_enter_hut", return_value=True),
                    mock.patch.object(self.task, "loop", return_value=[mock.MagicMock()]),
                    mock.patch.object(self.task, "is_loading_screen", return_value=False),
                    mock.patch.object(self.task, "_read_page", return_value=1),
                    mock.patch.object(self.task, "_scan_slot", return_value=False) as scan,
                    mock.patch.object(self.task, "log_info"),
                ):
                    self.task.run()
                self.assertEqual(scan.call_args.args[4], expected)


class TestScanSlot(unittest.TestCase):
    """回归：每只奇波只读一次六维，六维相同不得跳过，失败也要记日志。"""

    def setUp(self):
        self.task = KiboHutLockTask(mock.MagicMock(), mock.MagicMock())
        self.frame = np.zeros((10, 10, 3), dtype=np.uint8)
        self.task._read_name = mock.Mock(return_value="普通甲")

    @staticmethod
    def _result(grades=None):
        grades = grades or dict.fromkeys(STAT_KEYS, "C")
        details = {stat: (grade, f"{grade}123") for stat, grade in grades.items()}
        return (mock.MagicMock(), grades, details)

    def test_identical_grades_locked_in_single_ocr_pass(self):
        """相邻两只六维完全相同：不得因内容相同而重试/跳过，仍要判定锁定。"""
        grades = dict.fromkeys(STAT_KEYS, "C")
        requirement = dict.fromkeys(STAT_KEYS, "C")
        with (
            mock.patch.object(self.task, "click_relative", return_value=True) as click,
            mock.patch.object(self.task, "sleep"),
            mock.patch.object(self.task, "_wait_detail", return_value=self._result(grades)) as wait,
            mock.patch.object(self.task, "_is_rare", return_value=False),
            mock.patch.object(self.task, "log_info") as log_info,
            mock.patch.object(self.task, "_set_locked", return_value=True) as set_locked,
        ):
            locked = self.task._scan_slot(100, 100, requirement, 0.35, page=1)
        self.assertTrue(locked)
        click.assert_not_called()
        self.assertEqual(wait.call_count, 1)
        set_locked.assert_called_once()
        # 每只奇波都记录了原始六维和判定结果。
        self.assertTrue(any("判定等级" in str(c) for c in log_info.call_args_list))

    def test_read_failure_does_not_blindly_click_again(self):
        """详情辅助方法读取失败后，不能再次盲点，且必须留下跳过日志。"""
        with (
            mock.patch.object(self.task, "click_relative", return_value=True) as click,
            mock.patch.object(self.task, "sleep"),
            mock.patch.object(self.task, "_wait_detail", return_value=None),
            mock.patch.object(self.task, "log_info") as log_info,
        ):
            locked = self.task._scan_slot(100, 100, dict.fromkeys(STAT_KEYS, "S"), 0.35, page=1)
        self.assertFalse(locked)
        click.assert_not_called()
        self.assertTrue(any("读取失败" in str(c) for c in log_info.call_args_list))

    def test_grade_failure_still_applies_name_protection(self):
        """审查回归：六维读不到时，名字命中的奇波仍必须被强制上锁。"""
        # _wait_detail 返回 (frame, None, {}) 模拟六维 OCR 失败但帧有效。
        result = (mock.MagicMock(), None, {})
        targets = parse_name_targets("森彩灵蝶")
        with (
            mock.patch.object(self.task, "click_relative", return_value=True),
            mock.patch.object(self.task, "sleep"),
            mock.patch.object(self.task, "_wait_detail", return_value=result),
            mock.patch.object(self.task, "_is_rare", return_value=False),
            mock.patch.object(self.task, "_read_name", return_value="星彩森彩灵蝶"),
            mock.patch.object(self.task, "log_info"),
            mock.patch.object(self.task, "_set_locked", return_value=True) as set_locked,
        ):
            self.task._scan_slot(
                100, 100, dict.fromkeys(STAT_KEYS, "S"), 0.35, unlock_enabled=True, name_targets=targets, page=1
            )
        set_locked.assert_called_once()
        self.assertTrue(set_locked.call_args.args[0])  # 上锁

    def test_grade_failure_name_miss_never_unlocks(self):
        """审查回归：六维读不到时不得走解锁分支（无从判断是否未达标）。"""
        result = (mock.MagicMock(), None, {})
        with (
            mock.patch.object(self.task, "click_relative", return_value=True),
            mock.patch.object(self.task, "sleep"),
            mock.patch.object(self.task, "_wait_detail", return_value=result),
            mock.patch.object(self.task, "_is_rare", return_value=False),
            mock.patch.object(self.task, "log_info"),
            mock.patch.object(self.task, "_set_locked") as set_locked,
        ):
            self.task._scan_slot(100, 100, dict.fromkeys(STAT_KEYS, "S"), 0.35, unlock_enabled=True, page=1)
        set_locked.assert_not_called()

    def test_incomplete_grades_cannot_authorize_unlock(self):
        grades = dict.fromkeys(STAT_KEYS[:-1], "C")
        self.task._wait_detail = mock.Mock(return_value=self._result(grades))
        self.task._is_rare = mock.Mock(return_value=False)
        self.task._set_locked = mock.Mock()
        self.task._scan_slot(208, 133, {"超限强度": "S"}, 0.35, unlock_enabled=True, page=5)
        self.task._set_locked.assert_not_called()

    def test_read_grade_info_recognizes_all_six_boxes_in_one_batch(self):

        def fake_box(_coords):
            box = mock.MagicMock()
            box.crop_frame.return_value = np.zeros((10, 10, 3), dtype=np.uint8)
            return box

        results = [SimpleNamespace(name="C123") for _ in STAT_KEYS]
        with (
            mock.patch.object(self.task, "_box", side_effect=fake_box),
            mock.patch.object(self.task, "ocr_batch", return_value=results) as ocr,
        ):
            grades, details = self.task._read_grade_info(self.frame)
        ocr.assert_called_once()
        self.assertEqual(len(ocr.call_args.args[0]), len(STAT_KEYS))
        self.assertIs(ocr.call_args.kwargs["frame"], self.frame)
        self.assertIsNotNone(grades)
        assert grades is not None
        self.assertEqual(len(grades), len(STAT_KEYS))
        self.assertEqual(len(details), len(STAT_KEYS))


class TestNameParsing(unittest.TestCase):
    """名字解析：中文/英文逗号分隔、繁简归一、英文大小写、前缀子串匹配。"""

    def test_name_crop_excludes_level_digits(self):
        # 等级 27 的首位被截断时，相邻帧曾分别读到“岩甲蜥2”和“岩甲蜥27”。
        task = KiboHutLockTask(mock.MagicMock(), mock.MagicMock())
        task.executor.method.width = 1920
        task.executor.method.height = 1080
        task.executor.device_manager.supported_ratio = 16 / 9
        task.ocr = mock.Mock(return_value=[])
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[160, 1305:1440] = 128  # 名字
        frame[160, 1478:1500] = 255  # 等级
        task._read_name(frame)
        crop = task.ocr.call_args.kwargs["box"].crop_frame(frame)
        self.assertEqual(np.count_nonzero(crop[:, :, 0] == 128), 135)
        self.assertFalse(np.any(crop == 255))

    def test_split_by_both_commas(self):
        self.assertEqual(
            parse_name_targets("森彩灵蝶,阿玛尔蒂亚，柯瑞夏"),
            [normalize_name("森彩灵蝶"), normalize_name("阿玛尔蒂亚"), normalize_name("柯瑞夏")],
        )

    def test_empty_and_blank_items_dropped(self):
        self.assertEqual(parse_name_targets(""), [])
        self.assertEqual(parse_name_targets("  ， ,  "), [])

    def test_traditional_and_simplified_match(self):
        """繁体玩家填「阿瑪爾蒂亞」，简中 OCR「阿玛尔蒂亚」应视为同一只。"""
        targets = parse_name_targets("阿瑪爾蒂亞")
        self.assertTrue(name_matches("阿玛尔蒂亚", targets))
        self.assertTrue(name_matches("阿瑪爾蒂亞", targets))  # 简填繁显也匹配

    def test_english_case_and_space_insensitive(self):
        targets = parse_name_targets("Star Light,MOON")
        self.assertTrue(name_matches("star light", targets))
        self.assertTrue(name_matches("STARLIGHT", targets))
        self.assertTrue(name_matches("moon", targets))

    def test_prefix_matches(self):
        """填基础名，命中带前缀的显示名（星彩/异色）。"""
        targets = parse_name_targets("森彩灵蝶")
        self.assertTrue(name_matches("森彩灵蝶", targets))
        self.assertTrue(name_matches("星彩森彩灵蝶", targets))
        self.assertTrue(name_matches("异色森彩灵蝶", targets))
        self.assertFalse(name_matches("森彩灵", targets))
        self.assertFalse(name_matches("其他奇波", targets))

    def test_noise_symbols_stripped(self):
        self.assertEqual(normalize_name("星彩雷灵仔 ✎ ♀"), normalize_name("星彩雷灵仔"))


class TestNameLocking(unittest.TestCase):
    """名字命中：不论属性达标与否都上锁，已锁定保持，且永不解锁。"""

    def setUp(self):
        self.task = KiboHutLockTask(mock.MagicMock(), mock.MagicMock())
        self.task._read_name = mock.Mock(return_value="普通甲")
        self.task.loop = mock.Mock(side_effect=lambda *a, **kw: iter([np.zeros((10, 10, 3), np.uint8)] * 2))
        self.task._read_grade_info = mock.Mock(return_value=(dict.fromkeys(STAT_KEYS, "C"), {}))
        self.task._selected = mock.Mock(return_value=True)

    def _run_scan(self, grades, name, targets, unlock_enabled=True, rare=False):
        req = dict.fromkeys(STAT_KEYS, "SSS")  # 最高阈值，确保属性不达标
        details = {s: (g, g) for s, g in grades.items()}
        result = (mock.MagicMock(), grades, details)
        with (
            mock.patch.object(self.task, "click_relative", return_value=True),
            mock.patch.object(self.task, "sleep"),
            mock.patch.object(self.task, "_wait_detail", return_value=result),
            mock.patch.object(self.task, "_is_rare", return_value=rare),
            mock.patch.object(self.task, "_read_name", return_value=name),
            mock.patch.object(self.task, "log_info"),
            mock.patch.object(self.task, "_set_locked", return_value=True) as set_locked,
        ):
            self.task._scan_slot(100, 100, req, 0.35, unlock_enabled, name_targets=targets, page=1)
        return set_locked

    def test_under_grade_name_hit_locks(self):
        grades = dict.fromkeys(STAT_KEYS, "C")  # 属性不达标
        targets = parse_name_targets("森彩灵蝶")
        set_locked = self._run_scan(grades, "星彩森彩灵蝶", targets)
        set_locked.assert_called_once()
        self.assertTrue(set_locked.call_args.args[0])  # 上锁

    def test_name_hit_never_unlocked_even_with_unlock_on(self):
        grades = dict.fromkeys(STAT_KEYS, "C")
        targets = parse_name_targets("森彩灵蝶")
        set_locked = self._run_scan(grades, "森彩灵蝶", targets, unlock_enabled=True)
        set_locked.assert_called_once()
        self.assertTrue(set_locked.call_args.args[0])  # True=上锁，不是解锁

    def test_name_hit_rare_still_locks(self):
        """奇特奇波名字命中也应上锁（锁定不受奇特保护影响）。"""
        grades = dict.fromkeys(STAT_KEYS, "C")
        targets = parse_name_targets("阿玛尔蒂亚")
        set_locked = self._run_scan(grades, "星彩阿玛尔蒂亚", targets, rare=True)
        set_locked.assert_called_once()
        self.assertTrue(set_locked.call_args.args[0])

    def test_name_miss_under_grade_can_unlock(self):
        grades = dict.fromkeys(STAT_KEYS, "C")
        targets = parse_name_targets("森彩灵蝶")
        set_locked = self._run_scan(grades, "别的奇波", targets, unlock_enabled=True)
        set_locked.assert_called_once()
        self.assertFalse(set_locked.call_args.args[0])  # 普通未达标走解锁

    def test_name_read_failure_under_grade_never_unlocks(self):
        """审查回归：名字读取失败不能当成「未命中保护名单」而解锁。"""
        grades = dict.fromkeys(STAT_KEYS, "C")
        targets = parse_name_targets("森彩灵蝶")
        set_locked = self._run_scan(grades, "", targets, unlock_enabled=True)
        set_locked.assert_not_called()

    def test_name_read_failure_retries_then_succeeds(self):
        """审查回归：名字首次 OCR 失败，有界重试读到保护名单后应上锁。"""
        grades = dict.fromkeys(STAT_KEYS, "C")
        targets = parse_name_targets("森彩灵蝶")
        details = {s: (g, g) for s, g in grades.items()}
        result = (mock.MagicMock(), grades, details)
        with (
            mock.patch.object(self.task, "click_relative", return_value=True),
            mock.patch.object(self.task, "sleep"),
            mock.patch.object(self.task, "next_frame", return_value=mock.MagicMock()),
            mock.patch.object(self.task, "_wait_detail", return_value=result),
            mock.patch.object(self.task, "_is_rare", return_value=False),
            mock.patch.object(self.task, "_read_name", side_effect=["", "森彩灵蝶"]),
            mock.patch.object(self.task, "log_info"),
            mock.patch.object(self.task, "_set_locked", return_value=True) as set_locked,
        ):
            self.task._scan_slot(
                100, 100, dict.fromkeys(STAT_KEYS, "SSS"), 0.35, unlock_enabled=True, name_targets=targets, page=1
            )
        set_locked.assert_called_once()
        self.assertTrue(set_locked.call_args.args[0])

    def test_never_unlock_list_hit_keeps_current_state(self):
        """审查回归：永不解锁名单命中时保持原状，绝不调用解锁。"""
        grades = dict.fromkeys(STAT_KEYS, "C")
        details = {s: (g, g) for s, g in grades.items()}
        result = (mock.MagicMock(), grades, details)
        with (
            mock.patch.object(self.task, "click_relative", return_value=True),
            mock.patch.object(self.task, "sleep"),
            mock.patch.object(self.task, "next_frame", return_value=mock.MagicMock()),
            mock.patch.object(self.task, "_wait_detail", return_value=result),
            mock.patch.object(self.task, "_is_rare", return_value=False),
            mock.patch.object(self.task, "_read_name", return_value="手动锁定的奇波"),
            mock.patch.object(self.task, "log_info"),
            mock.patch.object(self.task, "_set_locked") as set_locked,
        ):
            self.task._scan_slot(
                100,
                100,
                dict.fromkeys(STAT_KEYS, "S"),
                0.35,
                unlock_enabled=True,
                never_unlock_targets=parse_name_targets("手动锁定"),
                page=1,
            )
        set_locked.assert_not_called()

    def test_never_unlock_name_read_failure_never_unlocks(self):
        """审查回归：永不解锁名单已配置但名字读不到时，不得按未命中处理。"""
        grades = dict.fromkeys(STAT_KEYS, "C")
        details = {s: (g, g) for s, g in grades.items()}
        result = (mock.MagicMock(), grades, details)
        with (
            mock.patch.object(self.task, "click_relative", return_value=True),
            mock.patch.object(self.task, "sleep"),
            mock.patch.object(self.task, "next_frame", return_value=mock.MagicMock()),
            mock.patch.object(self.task, "_wait_detail", return_value=result),
            mock.patch.object(self.task, "_is_rare", return_value=False),
            mock.patch.object(self.task, "_read_name", return_value=""),
            mock.patch.object(self.task, "log_info"),
            mock.patch.object(self.task, "_set_locked") as set_locked,
        ):
            self.task._scan_slot(
                100,
                100,
                dict.fromkeys(STAT_KEYS, "S"),
                0.35,
                unlock_enabled=True,
                never_unlock_targets=parse_name_targets("手动锁定"),
                page=1,
            )
        set_locked.assert_not_called()

    def test_write_frame_name_target_blocks_unlock_real_set_locked(self):
        task = self.task
        grades = dict.fromkeys(STAT_KEYS, "C")
        task._wait_detail = mock.Mock(return_value=(mock.MagicMock(), grades, {}))
        task._read_name = mock.Mock(side_effect=["普通甲", "阿玛尔蒂亚"])
        task._selected = mock.Mock(return_value=True)
        task._is_rare = mock.Mock(return_value=False)
        task._is_locked = mock.Mock(return_value=True)
        task.click_relative = mock.Mock()
        task._scan_slot(100, 100, dict.fromkeys(STAT_KEYS, "S"), 0.35, True, ["阿玛尔蒂亚"], page=1)
        task.click_relative.assert_not_called()

    def test_write_frame_name_read_failure_recomputes_all_on_new_frame(self):
        task = self.task
        grades = dict.fromkeys(STAT_KEYS, "C")
        task._wait_detail = mock.Mock(return_value=(mock.MagicMock(), grades, {}))
        task._read_name = mock.Mock(side_effect=["", "普通甲"])
        task._is_rare = mock.Mock(return_value=False)
        task._read_grade_info = mock.Mock(return_value=(dict.fromkeys(STAT_KEYS, "S"), {}))
        task._set_locked = mock.Mock(return_value=True)
        task._scan_slot(100, 100, dict.fromkeys(STAT_KEYS, "S"), 0.35, True, ["阿玛尔蒂亚"], page=1)
        self.assertTrue(task._set_locked.call_args.args[0])

    def test_run_passes_never_unlock_list_to_scan(self):
        """永不解锁名单从配置解析后传给每格扫描。"""
        self.task.config_str = mock.Mock(
            side_effect=lambda k, d="": {
                NEVER_UNLOCK_KEY: "手动锁定",
                **dict.fromkeys(STAT_KEYS, "S"),
            }.get(k, d)
        )
        self.task.config_int = mock.Mock(side_effect=lambda k, d=0: {"扫描页数": 1}.get(k, d))
        self.task.config_float = mock.Mock(return_value=0.1)
        self.task.info_set = mock.Mock()
        with (
            mock.patch.object(self.task, "_try_enter_hut", return_value=True),
            mock.patch.object(self.task, "loop", return_value=[mock.MagicMock()]),
            mock.patch.object(self.task, "is_loading_screen", return_value=False),
            mock.patch.object(self.task, "_read_page", return_value=1),
            mock.patch.object(self.task, "_scan_slot", return_value=False) as scan,
            mock.patch.object(self.task, "log_info"),
        ):
            self.task.run()
        self.assertEqual(
            scan.call_args.kwargs["never_unlock_targets"],
            [normalize_name("手动锁定")],
        )

    def test_weekly_boss_preset_names(self):
        self.assertIn("阿玛尔蒂亚", WEEKLY_BOSS_NAMES)
        self.assertIn("柯瑞夏", WEEKLY_BOSS_NAMES)
        targets = [normalize_name(n) for n in WEEKLY_BOSS_NAMES]
        self.assertTrue(name_matches("阿玛尔蒂亚", targets))
        self.assertTrue(name_matches("柯瑞夏", targets))
        # 审查回归(P1)：日服客户端原文必须命中，否则已锁周本会被解锁。
        self.assertTrue(name_matches("アマルテイア", targets))
        self.assertTrue(name_matches("幻域獣・アマルテイア", targets))
        self.assertTrue(name_matches("セレーシャ", targets))
        self.assertFalse(name_matches("森彩灵蝶", targets))

    def test_rare_preset_names(self):
        self.assertIn("绒心布里尼", RARE_PRESET_NAMES)
        self.assertIn("星云伊欧", RARE_PRESET_NAMES)
        targets = [normalize_name(n) for n in RARE_PRESET_NAMES]
        self.assertTrue(name_matches("绒心布里尼", targets))
        self.assertTrue(name_matches("星云伊欧", targets))
        # 审查回归(P1)：日服 pet 表原文（モフリーネ/ネビュリオン）必须命中。
        self.assertTrue(name_matches("モフリーネ", targets))
        self.assertTrue(name_matches("ネビュリオン", targets))
        self.assertFalse(name_matches("阿玛尔蒂亚", targets))

    def test_japanese_weekly_boss_preset_never_unlocked(self):
        """审查回归(P1)：日服周本「アマルテイア」只启用周本预设+解锁双开关、
        六维全关时，必须因命中预设而保持上锁，绝不发出解锁点击。"""
        grades = dict.fromkeys(STAT_KEYS, "C")
        details = {s: (g, g) for s, g in grades.items()}
        result = (mock.MagicMock(), grades, details)
        targets = [normalize_name(n) for n in WEEKLY_BOSS_NAMES]
        with (
            mock.patch.object(self.task, "click_relative", return_value=True),
            mock.patch.object(self.task, "sleep"),
            mock.patch.object(self.task, "next_frame", return_value=mock.MagicMock()),
            mock.patch.object(self.task, "_wait_detail", return_value=result),
            mock.patch.object(self.task, "_is_rare", return_value=False),
            mock.patch.object(self.task, "_read_name", return_value="アマルテイア"),
            mock.patch.object(self.task, "log_info"),
            mock.patch.object(self.task, "_set_locked") as set_locked,
        ):
            # 六维全关（不要求任何等级）+ 解锁开启；命中日服预设应上锁并保持。
            self.task._scan_slot(
                100, 100, dict.fromkeys(STAT_KEYS, "关闭"), 0.35, unlock_enabled=True, name_targets=targets, page=1
            )
        # 命中预设 -> 走名字命中上锁分支，_set_locked 只会被 target=True 调用，
        # 绝不进入解锁分支（target=False）。
        self.assertTrue(set_locked.called)
        for call in set_locked.call_args_list:
            self.assertIs(call.args[0], True)

    def test_run_builds_targets_from_name_and_presets(self):
        """run() 把用户输入名字、周本预设与珍迹预设合并传给 _scan_slot。"""
        self.task.config_str = mock.Mock(side_effect=lambda k, d="": "森彩灵蝶" if k == NAME_CONFIG_KEY else d)
        self.task.config_int = mock.Mock(
            side_effect=lambda k, d=0: {
                "扫描页数": 1,
                WEEKLY_BOSS_KEY: 1,
                RARE_PRESET_KEY: 1,
                "⚠️解锁未达标奇波": 0,
                "⚠️我已了解解锁风险": 0,
            }.get(k, d)
        )
        self.task.config_float = mock.Mock(return_value=0.1)
        self.task.info_set = mock.Mock()
        with (
            mock.patch.object(self.task, "_try_enter_hut", return_value=True),
            mock.patch.object(self.task, "loop", return_value=[mock.MagicMock()]),
            mock.patch.object(self.task, "is_loading_screen", return_value=False),
            mock.patch.object(self.task, "_read_page", return_value=1),
            mock.patch.object(self.task, "_scan_slot", return_value=False) as scan,
            mock.patch.object(self.task, "log_info"),
        ):
            self.task.run()
        passed = scan.call_args.args[5]
        self.assertIn(normalize_name("森彩灵蝶"), passed)
        for name in (*WEEKLY_BOSS_NAMES, *RARE_PRESET_NAMES):
            self.assertIn(normalize_name(name), passed)

    def test_presets_off_do_not_add_targets(self):
        """两个预设都关闭时，名字目标只含用户输入。"""
        self.task.config_str = mock.Mock(side_effect=lambda k, d="": "森彩灵蝶" if k == NAME_CONFIG_KEY else d)
        self.task.config_int = mock.Mock(side_effect=lambda k, d=0: {"扫描页数": 1}.get(k, d))
        self.task.config_float = mock.Mock(return_value=0.1)
        self.task.info_set = mock.Mock()
        with (
            mock.patch.object(self.task, "_try_enter_hut", return_value=True),
            mock.patch.object(self.task, "loop", return_value=[mock.MagicMock()]),
            mock.patch.object(self.task, "is_loading_screen", return_value=False),
            mock.patch.object(self.task, "_read_page", return_value=1),
            mock.patch.object(self.task, "_scan_slot", return_value=False) as scan,
            mock.patch.object(self.task, "log_info"),
        ):
            self.task.run()
        passed = scan.call_args.args[5]
        self.assertEqual(passed, [normalize_name("森彩灵蝶")])

    def test_name_only_without_grade_can_run(self):
        """只配名字、不配任何属性等级，也应能运行（不被提前返回）。"""
        self.task.config_str = mock.Mock(side_effect=lambda k, d="": "森彩灵蝶" if k == NAME_CONFIG_KEY else "关闭")
        self.task.config_int = mock.Mock(side_effect=lambda k, d=0: {"扫描页数": 1}.get(k, d))
        self.task.config_float = mock.Mock(return_value=0.1)
        self.task.info_set = mock.Mock()
        with (
            mock.patch.object(self.task, "_try_enter_hut", return_value=True),
            mock.patch.object(self.task, "loop", return_value=[mock.MagicMock()]),
            mock.patch.object(self.task, "is_loading_screen", return_value=False),
            mock.patch.object(self.task, "_read_page", return_value=1),
            mock.patch.object(self.task, "_scan_slot", return_value=False) as scan,
            mock.patch.object(self.task, "log_info"),
        ):
            self.task.run()
        self.assertGreater(scan.call_count, 0)


class TestTaskConfig(unittest.TestCase):
    def setUp(self):
        self.task = KiboHutLockTask(mock.MagicMock(), mock.MagicMock())

    def test_task_name_and_description_multiline(self):
        """任务名「奇波管理」；顶部说明按用户要求为三模式多行文案。"""
        import json
        from pathlib import Path

        self.task.tr = lambda message: message
        self.task.name = self.task.tr("奇波管理")
        self.assertEqual(self.task.name, "奇波管理")

        i18n_path = Path(__file__).resolve().parents[1] / "i18n_src" / "kibo_hut.json"
        entries = json.loads(i18n_path.read_text(encoding="utf-8"))
        key = (
            "管理奇波专用，不会放生奇波，现有三种工作模式：\n"
            "属性管理：根据自己设置的属性来锁定奇波，奇特奇波会强制上锁\n"
            "筛选清理：专门用于解锁没有闪光的异色/星彩奇波\n"
            "奇波进化：逐只核对下一形态，默认跳过需要材料的进化"
        )
        self.assertIn(key, entries)
        # zh_CN 默认即 msgid，规范格式工具会省略与 msgid 相同的 zh_CN 覆盖。
        desc = entries[key].get("zh_CN", key)
        self.assertIn("不会放生奇波", desc)
        for line in ("属性管理：", "筛选清理：", "奇波进化："):
            self.assertIn(line, desc)

    def test_all_six_stats_are_configurable(self):
        for stat in STAT_KEYS:
            with self.subTest(stat=stat):
                self.assertIn(stat, self.task.default_config)
                self.assertEqual(self.task.config_type[stat]["options"], list(GRADE_OPTIONS))

    def test_page_limit_defaults_to_20_and_supports_80(self):
        self.assertEqual(self.task.default_config["扫描页数"], 20)
        self.assertEqual(self.task.config_type["扫描页数"]["max"], 80)

    def test_unlock_is_gated_by_double_confirm(self):
        # ALLOW_UNLOCK 只是总闸；真正解锁还需 run() 里两个配置开关同时开启。
        self.assertTrue(self.task.ALLOW_UNLOCK)
        for key in ("⚠️解锁未达标奇波", "⚠️我已了解解锁风险"):
            self.assertIn(key, self.task.default_config)
            self.assertFalse(self.task.default_config[key])

    def test_name_config_defaults_and_types(self):
        self.assertEqual(self.task.default_config[NAME_CONFIG_KEY], "")
        self.assertEqual(self.task.config_type[NAME_CONFIG_KEY]["type"], "line_edit")
        self.assertFalse(self.task.default_config[WEEKLY_BOSS_KEY])
        self.assertFalse(self.task.default_config[RARE_PRESET_KEY])

    def test_never_unlock_config_is_attr_mode_only(self):
        """审查回归：永不解锁名单是显式保护规则，仅属性模式可见。"""
        self.assertEqual(self.task.default_config[NEVER_UNLOCK_KEY], "")
        self.assertEqual(self.task.config_type[NEVER_UNLOCK_KEY]["type"], "line_edit")
        rule = self.task.config_type[WORK_MODE_KEY]["sub_configs"]
        self.assertIn(NEVER_UNLOCK_KEY, rule[MODE_ATTR])
        self.assertNotIn(NEVER_UNLOCK_KEY, rule[MODE_CLEAN])

    def test_unlock_warning_no_longer_promises_manual_lock_detection(self):
        """警告文案改为显式「永不解锁名单」，不再声称自动识别手动锁定。"""
        import json
        from pathlib import Path

        i18n_path = Path(__file__).resolve().parents[1] / "i18n_src" / "kibo_hut.json"
        entries = json.loads(i18n_path.read_text(encoding="utf-8"))
        self.assertIn("永不解锁名单，逗号分隔。", entries)
        self.assertIn(
            "【警告】已开启解锁：未达标的普通奇波将被解锁（奇特奇波与永不解锁名单除外）！",
            entries,
        )
        self.assertNotIn(
            "【警告】已开启解锁：未达标的普通奇波将被解锁（奇特奇波与手动锁定除外）！",
            entries,
        )

    def test_config_descriptions_are_short(self):
        """回归：配置项描述必须简短，否则窄窗口下被挤成竖排（见用户反馈截图）。

        任务用 mock 的 app 构造时 tr() 返回 MagicMock，故直接读 i18n 源文件里
        的中文原文校验长度（这才是界面实际显示的描述）。
        """
        import json
        from pathlib import Path

        i18n_path = Path(__file__).resolve().parents[1] / "i18n_src" / "kibo_hut.json"
        entries = json.loads(i18n_path.read_text(encoding="utf-8"))
        # 这几条是配置项描述（窄栏显示），必须短；任务顶部说明不受此限。
        short_keys = [
            "奇波管理",
            "可根据需求选择不同工作模式。",
            "默认跳过消耗材料的进化。开启后允许按游戏表中的数量消耗专属材料。",
            "达到就锁定。",
            "从当前页扫到该页，最多 80 页。",
            "点击后等待详情刷新的秒数。",
            "名字逗号分隔，扫到即上锁。",
            "永不解锁名单，逗号分隔。",
            "上锁阿玛尔蒂亚、柯瑞夏。",
            "上锁绒心布里尼、星云伊欧。",
            "危险：解锁未达标的普通奇波！",
        ]
        for key in short_keys:
            with self.subTest(key=key):
                self.assertIn(key, entries, "描述文案需同步到 i18n 源文件")
                self.assertLessEqual(len(key), 40, f"描述过长会竖排: {key}")

    def test_unlock_confirm_description_synced(self):
        """属性模式解锁二次确认的长文案需同步到 i18n 源文件（窄栏可换行，不受短描述 40 字限制）。"""
        import json
        from pathlib import Path

        i18n_path = Path(__file__).resolve().parents[1] / "i18n_src" / "kibo_hut.json"
        entries = json.loads(i18n_path.read_text(encoding="utf-8"))
        self.assertIn(
            "二次确认：我已知晓解锁属性未达标的奇波的风险，需同时开启才可正常使用解锁功能",
            entries,
        )
        self.assertNotIn("二次确认：我已知晓风险，需同时开启。", entries)

    def test_task_registered_in_config(self):
        self.assertIn(
            ["src.tasks.onetime.kibo_hut_lock_task", "KiboHutLockTask"],
            app_config["onetime_tasks"],
        )


if __name__ == "__main__":
    unittest.main()
