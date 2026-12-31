"""奇波管理「筛选清理」模式与工作模式合并的回归测试。

筛选清理已合并进 KiboHutLockTask，由「工作模式」下拉切换，与属性模式互斥。
"""

import json
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from ok import Box

from src.config import config as app_config
from src.tasks.onetime.kibo_hut_lock_task import (
    BOTH_TYPES,
    FILTER_CONFIRM_KEY,
    FILTER_NAME_KEY,
    FILTER_TYPE_KEY,
    FILTER_TYPES,
    FILTER_UNLOCK_KEY,
    MODE_ATTR,
    MODE_CLEAN,
    MODE_EVOLVE,
    WORK_MODE_KEY,
    WORK_MODES,
    HutSlot,
    KiboHutLockTask,
    bottom_row_centers,
    detect_badge_centers,
    filter_type_selected_from_pixels,
    flash_from_pixels,
    flash_state_from_pixels,
    grid_changed,
    grid_settled,
    selected_card_from_pixels,
    slot_has_kibo,
    slot_has_number_badge,
)


def _synthetic_badge_frame(centers, width=800, height=450):
    """构造含若干数字牌的合成帧（浅色草地 + 深色横条 + 白色数字）。"""
    img = np.full((height, width, 3), (170, 200, 190), dtype=np.uint8)  # BGR 浅草地
    for cx, cy in centers:
        x1, x2 = int(cx - 18), int(cx + 18)
        y1, y2 = int(cy - 6), int(cy + 6)
        img[y1:y2, x1:x2] = (35, 35, 35)  # 低饱和深色条
        # 画几个离散的小白块模拟数字（闭运算可填补的小空洞，与实机一致）。
        for d in range(4):
            dx = x1 + 4 + d * 7
            img[y1 + 3 : y2 - 3, dx : dx + 3] = (240, 240, 240)
    return img


def _gold_icon() -> np.ndarray:
    """模拟金色闪光星图标（BGR），首位有金色像素。"""
    img = np.zeros((55, 40, 3), dtype=np.uint8)
    img[:, :] = (120, 130, 130)
    img[8:48, 6:36] = (40, 190, 220)  # BGR 金色：H≈22 S 高 V 高
    return img


def _purple_icon() -> np.ndarray:
    """模拟无闪光星（淡紫异色兔头/蓝紫星彩），无金色像素。"""
    img = np.zeros((55, 40, 3), dtype=np.uint8)
    img[:, :] = (120, 130, 130)
    img[8:48, 6:36] = (200, 150, 90)  # 蓝紫，不在金色 H 区间
    return img


def _task() -> KiboHutLockTask:
    task = KiboHutLockTask(mock.MagicMock(), mock.MagicMock())
    task.executor.method.width = 800
    task.executor.method.height = 450
    task.executor.device_manager.supported_ratio = 16 / 9
    # 默认让所有点击都命中选中态；需要测试偏移重试的用例自行覆盖。
    task._card_selected = mock.Mock(return_value=True)
    # 保护名单分支会先读当前锁态以区分「已锁」与「点击被拒」。
    task._is_locked = mock.Mock(return_value=False)
    return task


class TestFlashDetection(unittest.TestCase):
    def test_gold_first_icon_is_flash(self):
        self.assertTrue(flash_from_pixels(_gold_icon()))

    def test_purple_first_icon_is_not_flash(self):
        self.assertFalse(flash_from_pixels(_purple_icon()))

    def test_plain_background_is_not_flash(self):
        img = np.full((55, 40, 3), (120, 130, 130), dtype=np.uint8)
        self.assertFalse(flash_from_pixels(img))

    def test_none_and_wrong_shape_are_safe(self):
        self.assertFalse(flash_from_pixels(None))
        self.assertFalse(flash_from_pixels(np.zeros((10, 10), dtype=np.uint8)))

    def test_gold_threshold_is_robust(self):
        img = np.full((55, 40, 3), (120, 130, 130), dtype=np.uint8)
        img[0:4, 0:4] = (40, 190, 220)
        self.assertFalse(flash_from_pixels(img))


class TestGridDiff(unittest.TestCase):
    def test_identical_frames_mean_no_change(self):
        a = np.full((100, 100, 3), 60, dtype=np.uint8)
        self.assertFalse(grid_changed(a, a.copy()))

    def test_scrolled_content_detects_change(self):
        a = np.zeros((200, 200, 3), dtype=np.uint8)
        b = np.zeros((200, 200, 3), dtype=np.uint8)
        a[20:180, 20:180] = 180
        b[20:180, 20:180] = 20
        self.assertTrue(grid_changed(a, b))

    def test_small_animation_does_not_count_as_scroll(self):
        a = np.full((200, 200, 3), 60, dtype=np.uint8)
        b = a.copy()
        b[100:102, 100:102] = 70
        self.assertFalse(grid_changed(a, b))

    def test_none_frames_are_treated_as_changed(self):
        self.assertTrue(grid_changed(None, None))
        self.assertTrue(grid_changed(np.zeros((10, 10, 3), dtype=np.uint8), None))


class TestSlotOccupied(unittest.TestCase):
    """点击前识别格子是否有奇波，避免固定坐标点空气。"""

    def _slot(self, dark_ratio: float) -> np.ndarray:
        """构造深色像素占比约 dark_ratio 的格子帧。"""
        img = np.full((40, 40, 3), 200, dtype=np.uint8)  # 浅色背景 V=200
        n = int(40 * 40 * dark_ratio)
        # 前 n 个像素三通道都设为 30 -> V≈30（深色描边）
        flat = img.reshape(-1, 3)
        flat[:n] = 30
        return img

    def test_empty_slot_is_not_occupied(self):
        # 实机空格严格 0% 深色像素。
        self.assertFalse(slot_has_kibo(self._slot(0.0)))

    def test_occupied_slot_detected(self):
        # 实机有奇波最低 1.5%、多数 8-25%。
        self.assertTrue(slot_has_kibo(self._slot(0.08)))
        self.assertTrue(slot_has_kibo(self._slot(0.015)))

    def test_threshold_separates_empty_and_occupied(self):
        self.assertFalse(slot_has_kibo(self._slot(0.005)))
        self.assertTrue(slot_has_kibo(self._slot(0.02)))

    def test_none_and_wrong_shape_are_safe(self):
        self.assertFalse(slot_has_kibo(None))
        self.assertFalse(slot_has_kibo(np.zeros((10, 10), dtype=np.uint8)))

    def test_bright_grass_is_not_occupied(self):
        # 草地高饱和但明亮（V 高），深色占比为 0，不应误判为占用。
        grass = np.full((40, 40, 3), (40, 200, 180), dtype=np.uint8)
        self.assertFalse(slot_has_kibo(grass))


class TestNumberBadge(unittest.TestCase):
    """数字牌判占用：深色圆角条 + 白色数字，空格/草地都没有。"""

    @staticmethod
    def _badge(with_number: bool = True) -> np.ndarray:
        # 浅色背景（草地 高饱和绿）
        img = np.full((40, 60, 3), (40, 200, 180), dtype=np.uint8)
        # 深色圆角条（V<110）
        img[12:30, 5:55] = (30, 30, 30)
        if with_number:
            # 白色数字：V>190 且低饱和
            img[16:26, 10:50] = (240, 240, 240)
        return img

    def test_badge_with_number_is_occupied(self):
        self.assertTrue(slot_has_number_badge(self._badge(True)))

    def test_dark_bar_without_digits_is_not_occupied(self):
        self.assertFalse(slot_has_number_badge(self._badge(False)))

    def test_plain_grass_is_not_occupied(self):
        grass = np.full((40, 60, 3), (40, 200, 180), dtype=np.uint8)
        self.assertFalse(slot_has_number_badge(grass))

    def test_white_only_without_dark_bar_is_not_occupied(self):
        img = np.full((40, 60, 3), (40, 200, 180), dtype=np.uint8)
        img[16:26, 10:50] = (240, 240, 240)
        self.assertFalse(slot_has_number_badge(img))

    def test_none_and_wrong_shape_are_safe(self):
        self.assertFalse(slot_has_number_badge(None))
        self.assertFalse(slot_has_number_badge(np.zeros((10, 10), dtype=np.uint8)))


class TestSelectedCardPixels(unittest.TestCase):
    """选中卡片高亮检测：用卡片状态确认点击，不依赖详情名字变化。"""

    def test_selected_highlight_is_detected(self):
        # 实机选中背景是淡青高亮（BGR 约 240,240,190），中央有少量深色立绘。
        img = np.full((40, 60, 3), (240, 240, 190), dtype=np.uint8)
        img[12:28, 24:36] = (40, 40, 40)
        self.assertTrue(selected_card_from_pixels(img))

    def test_unselected_grass_is_not_detected(self):
        # 草地虽偏青但饱和度高、亮度不足，不满足「淡青高亮」双条件。
        grass = np.full((40, 60, 3), (40, 200, 180), dtype=np.uint8)
        self.assertFalse(selected_card_from_pixels(grass))

    def test_blue_creature_on_grass_is_not_detected(self):
        img = np.full((40, 60, 3), (40, 200, 180), dtype=np.uint8)
        img[8:32, 20:40] = (230, 150, 40)  # 高饱和蓝立绘，cyan 单条件会命中
        self.assertFalse(selected_card_from_pixels(img))

    def test_cyan_backdrop_beside_unselected_card(self):
        # #463 小屋第二行第二格：左侧青色背景和亮色草地同时存在，但没有选中光效。
        img = np.full((40, 60, 3), (216, 223, 220), np.uint8)
        img[:, :15] = (220, 230, 190)
        self.assertFalse(selected_card_from_pixels(img))
        img[30:, :15] = (240, 245, 200)
        self.assertTrue(selected_card_from_pixels(img))

    def test_none_and_wrong_shape_are_safe(self):
        self.assertFalse(selected_card_from_pixels(None))
        self.assertFalse(selected_card_from_pixels(np.zeros((10, 10), dtype=np.uint8)))

    def test_empty_crop_is_safe(self):
        """空裁剪图必须在 OpenCV 之前被拒绝（审查回归）。"""
        self.assertFalse(selected_card_from_pixels(np.zeros((0, 0, 3), dtype=np.uint8)))


class TestCardSelectedClip(unittest.TestCase):
    """审查回归：顶部数字牌 y=40-49 时高亮 ROI 必须钳制到画面内。"""

    def test_negative_crop_returns_false_without_exception(self):
        task = _task()
        task._card_selected = KiboHutLockTask._card_selected.__get__(task)
        task.box_of_screen = mock.Mock(
            side_effect=lambda x1, y1, x2, y2: mock.Mock(crop_frame=lambda _frame: np.zeros((0, 0, 3), dtype=np.uint8))
        )
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        # badge_y=46 -> 顶部 y1=-4；钳制后必须走空图守卫，而不是抛 OpenCV 断言。
        self.assertFalse(task._card_selected(frame, 67, 26, badge_y=46))
        coords = task.box_of_screen.call_args.args
        self.assertGreaterEqual(coords[1], 0.0)

    def test_normal_badge_y_keeps_full_roi(self):
        task = _task()
        task._card_selected = KiboHutLockTask._card_selected.__get__(task)
        task.box_of_screen = mock.Mock(
            side_effect=lambda x1, y1, x2, y2: mock.Mock(crop_frame=lambda _frame: np.zeros((0, 0, 3), dtype=np.uint8))
        )
        task._card_selected(np.zeros((1080, 1920, 3), dtype=np.uint8), 67, 70, badge_y=90)
        coords = task.box_of_screen.call_args.args
        self.assertAlmostEqual(coords[1], (90 - 50) / 450)


class TestFlashState(unittest.TestCase):
    """审查回归：图标读不到必须返回 None，不能当「确认不闪光」。"""

    def test_uncertain_states(self):
        self.assertIsNone(flash_state_from_pixels(None))
        self.assertIsNone(flash_state_from_pixels(np.zeros((0, 0, 3), dtype=np.uint8)))
        self.assertIsNone(flash_state_from_pixels(np.full((55, 40, 3), (120, 130, 130), dtype=np.uint8)))

    def test_known_states(self):
        self.assertIs(flash_state_from_pixels(_gold_icon()), True)
        self.assertIs(flash_state_from_pixels(_purple_icon()), False)


class TestBottomRowCenters(unittest.TestCase):
    """只扫最下面 N 行：防漏扫的核心（新露出的行必在扫描范围内）。"""

    @staticmethod
    def _centers(rows):
        """每个行 y 放 6 个数字牌（六列）。"""
        return [(x, y) for y in rows for x in (67, 137, 208, 278, 348, 419)]

    def test_keeps_only_bottom_two_rows(self):
        """6 行时只保留最下面两行。"""
        centers = self._centers([90, 158, 226, 294, 362, 430])
        out = bottom_row_centers(centers, 2)
        self.assertEqual(len(out), 12)
        self.assertEqual({round(y) for _, y in out}, {362, 430})

    def test_scroll_half_row_new_row_is_included(self):
        """半排露出：上一屏行上移后仍取最下两行，新露出的行必被覆盖。"""
        prev = self._centers([90, 158, 226, 294, 362])
        cur = self._centers([40, 108, 176, 244, 312, 380])  # 380 为新露出
        out_prev = bottom_row_centers(prev, 2)
        out_cur = bottom_row_centers(cur, 2)
        self.assertEqual({round(y) for _, y in out_prev}, {294, 362})
        self.assertEqual({round(y) for _, y in out_cur}, {312, 380})
        # 新露出的 380 行进入当前扫描范围，不会被漏掉。
        self.assertIn(380, {round(y) for _, y in out_cur})

    def test_phase_jitter_does_not_split_row(self):
        """相位抖动（同 y 相邻 1-2px）不应把一行拆成两组而漏扫。"""
        centers = [(67.0, 90.0), (137.0, 91.0), (208.0, 90.0), (67.0, 158.0), (137.0, 159.0)]
        out = bottom_row_centers(centers, 1)
        self.assertEqual(len(out), 2)  # 只取 y~158 那一行

    def test_none_scans_all(self):
        """scan_rows=None 时全扫（首屏行为）。"""
        centers = self._centers([90, 158, 226])
        self.assertEqual(bottom_row_centers(centers, None), centers)

    def test_empty_is_safe(self):
        self.assertEqual(bottom_row_centers([], 2), [])


class TestGridSettled(unittest.TestCase):
    def test_identical_frames_are_settled(self):
        a = np.full((100, 100, 3), 60, dtype=np.uint8)
        self.assertTrue(grid_settled(a, a.copy()))

    def test_scrolling_frames_are_not_settled(self):
        a = np.zeros((200, 200, 3), dtype=np.uint8)
        b = np.zeros((200, 200, 3), dtype=np.uint8)
        a[20:180, 20:180] = 180
        b[20:180, 20:180] = 20
        self.assertFalse(grid_settled(a, b))

    def test_none_frames_are_not_settled(self):
        self.assertFalse(grid_settled(None, None))
        self.assertFalse(grid_settled(np.zeros((10, 10, 3), dtype=np.uint8), None))


class TestCleanGridRows(unittest.TestCase):
    """筛选清理须覆盖实机的 6 行网格，不能漏掉最后一行。"""

    def test_clean_rows_cover_all_six(self):
        from src.tasks.onetime.kibo_hut_lock_task import _CLEAN_GRID_ROWS

        self.assertEqual(len(_CLEAN_GRID_ROWS), 6)


class TestBadgeDetection(unittest.TestCase):
    """从实时帧动态检测数字牌：不受固定行、滚动平移、矮奇波影响。"""

    def test_detects_all_badges(self):
        centers = [(67, 90), (137, 90), (208, 90), (67, 158), (137, 158)]
        frame = _synthetic_badge_frame(centers)
        detected = detect_badge_centers(frame)
        self.assertEqual(len(detected), len(centers))
        for cx, cy in centers:
            self.assertTrue(
                any(abs(x - cx) < 4 and abs(y - cy) < 4 for x, y in detected),
                f"未检测到数字牌 ({cx},{cy})，实际={detected}",
            )

    def test_all_five_paged_rows(self):
        centers = [(x, y) for y in (79, 153, 228, 302, 376) for x in (67, 137, 208, 278, 348, 419)]
        detected = detect_badge_centers(_synthetic_badge_frame(centers), paged=True)
        self.assertEqual(len(detected), 30)
        for (cx, cy), (x, y) in zip(centers, detected, strict=True):
            self.assertAlmostEqual(cx, x, delta=1)
            self.assertAlmostEqual(cy, y, delta=1)

    def test_scroll_shift_moves_detected_positions(self):
        """网格整体平移任意距离后，检测结果同步移动（固定坐标会点错）。"""
        centers = [(67, 90), (137, 90), (208, 158), (278, 158)]
        frame = _synthetic_badge_frame(centers)
        shift = 31  # 非整行距离的平移
        scrolled = np.roll(frame, -shift, axis=0)
        detected = detect_badge_centers(scrolled)
        self.assertEqual(len(detected), len(centers))
        for cx, cy in centers:
            self.assertTrue(
                any(abs(x - cx) < 4 and abs(y - (cy - shift)) < 5 for x, y in detected),
                f"平移后未检测到 ({cx},{cy - shift})，实际={detected}",
            )

    def test_no_badges_returns_empty(self):
        frame = _synthetic_badge_frame([])
        self.assertEqual(detect_badge_centers(frame), [])

    def test_counter_and_filter_status_below_grid_do_not_create_cards(self):
        for paged in (False, True):
            with self.subTest(paged=paged):
                frame = _synthetic_badge_frame([(67, 415), (137, 410)])
                self.assertEqual(detect_badge_centers(frame, paged=paged), [])
                frame = _synthetic_badge_frame([(67, 79), (67, 415), (137, 410)])
                self.assertEqual(len(detect_badge_centers(frame, paged=paged)), 1)

    def test_short_kibo_badge_is_detected(self):
        """矮奇波立绘很小，但数字牌存在就能检测到（可点击）。"""
        # 只放一个位于底行附近、间距合法的数字牌。
        frame = _synthetic_badge_frame([(67, 294)])
        detected = detect_badge_centers(frame)
        self.assertTrue(any(abs(x - 67) < 4 and abs(y - 294) < 4 for x, y in detected))

    def test_none_and_wrong_shape_are_safe(self):
        self.assertEqual(detect_badge_centers(None), [])
        self.assertEqual(detect_badge_centers(np.zeros((10, 10), dtype=np.uint8)), [])

    def test_uniform_gray_frame_has_no_badges(self):
        """审查回归(P1)：纯灰加载画面不得被当成 36 张数字牌触发 288 次空点。

        复现：1920x1080 全填灰度 72（深灰、满足旧"暗像素占比"判据），加载检测
        返回 False。真实数字牌是"暗底 + 白数字"有局部对比，纯色屏极差为 0。
        """
        frame = np.full((1080, 1920, 3), 72, dtype=np.uint8)
        self.assertEqual(detect_badge_centers(frame), [])

    def test_uniform_gray_screen_causes_no_clicks(self):
        """审查回归(P1)：纯灰屏进清理扫描时一个点击都不发。"""
        task = _task()
        frame = np.full((1080, 1920, 3), 72, dtype=np.uint8)
        task.next_frame = mock.Mock(return_value=frame)
        task.is_loading_screen = mock.Mock(return_value=False)
        task.click_relative = mock.Mock(return_value=True)
        task.log_info = mock.Mock()
        task._stable_grid = mock.Mock(return_value=frame)
        with mock.patch.object(task, "_click_slot_until_selected") as click_slot:
            task._scan_clean_screen(0.35)
        click_slot.assert_not_called()
        task.click_relative.assert_not_called()


class TestScanCleanScreen(unittest.TestCase):
    """_scan_clean_screen 用动态数字牌检测 + 详情名字校验点击生效。"""

    def _task(self):
        task = _task_helper()
        task.is_loading_screen = mock.Mock(return_value=False)
        task.sleep = mock.Mock()
        task.log_info = mock.Mock()
        task._is_flash = mock.Mock(return_value=False)
        task._set_locked = mock.Mock(return_value=False)
        click = mock.Mock(return_value=True)
        task.click_relative = click
        next_frame = mock.Mock()
        task.next_frame = next_frame
        task._stable_grid = mock.Mock(side_effect=lambda **kw: task.next_frame())
        task._filter_type = "异色"
        task._filter_active = mock.Mock(return_value=True)
        # 逐格回放一次未选中和后续高亮，选择后仍需等待连续帧。
        task._card_selected = mock.Mock(
            side_effect=lambda *a: (
                click.call_count > 0
                and a[1] == round(click.call_args.args[0] * 800)
                and abs(a[2] - click.call_args.args[1] * 450) < 1
            )
        )
        task.active_time = mock.Mock(side_effect=iter(range(1000)))
        task.loop = mock.Mock(side_effect=lambda *a, **kw: iter([next_frame.return_value] * 8))
        return task

    def test_empty_screen_is_not_clicked(self):
        """没有数字牌时不应点击任何坐标（不点空气）。"""
        task = self._task()
        task.next_frame.return_value = _synthetic_badge_frame([])
        task._read_detail_name = mock.Mock(return_value="上一只")
        task._scan_clean_screen(0.35)
        self.assertEqual(task.click_relative.call_count, 0)

    def test_only_detected_badge_is_clicked(self):
        """只点击检测到的数字牌对应的奇波。"""
        task = self._task()
        task.next_frame.return_value = _synthetic_badge_frame([(67, 90)])
        task._read_detail_name = mock.Mock(return_value="异色菇噜噜")
        task._set_locked = mock.Mock(return_value=True)
        changed = task._scan_clean_screen(0.35)
        self.assertEqual(changed, 1)
        self.assertEqual(task.click_relative.call_count, 1)

    def test_first_slot_selected_once(self):
        """首格：卡片选中态即使详情名字不变也只点一次，不反复偏移。"""
        task = self._task()
        task.next_frame.return_value = _synthetic_badge_frame([(67, 90)])
        task._read_detail_name = mock.Mock(return_value="异色当前这只")  # 始终不变
        task._set_locked = mock.Mock(return_value=True)
        changed = task._scan_clean_screen(0.35)
        # 选择判定完全来自卡片高亮，名字不变不再触发 8 次偏移重试。
        self.assertEqual(task.click_relative.call_count, 1)
        task._set_locked.assert_called_once()
        self.assertEqual(changed, 1)

    def test_same_name_different_kibo_both_processed(self):
        """审查回归：两个不同个体同名也必须都处理，不能按名字 seen 跳过。"""
        task = self._task()
        task.next_frame.return_value = _synthetic_badge_frame([(67, 90), (137, 90)])
        # 两只都叫「异色菇噜噜」，名字恒定；选择来自卡片高亮，不再是名字变化。
        task._read_detail_name = mock.Mock(return_value="异色菇噜噜")
        task._set_locked = mock.Mock(return_value=True)
        changed = task._scan_clean_screen(0.35)
        self.assertEqual(changed, 2)
        self.assertEqual(task._set_locked.call_count, 2)
        self.assertEqual(task.click_relative.call_count, 2)

    def test_unselected_card_retries_offsets(self):
        """点空气（卡片未出现选中高亮）时，在卡片附近上下偏移重试多个候选点。"""
        task = self._task()
        task.next_frame.return_value = _synthetic_badge_frame([(67, 90)])
        task._card_selected = mock.Mock(return_value=False)
        task._scan_clean_screen(0.35)
        self.assertEqual(task.click_relative.call_count, 8)

    def test_retries_never_click_toolbar_for_partial_rows(self):
        task = self._task()
        task._card_selected = mock.Mock(return_value=False)
        for y in (43, 393):
            task.next_frame.return_value = _synthetic_badge_frame([(67, y)])
            task._scan_clean_screen(0.35)
        self.assertTrue(task.click_relative.called)
        self.assertTrue(all(40 <= c.args[1] * 450 < 400 for c in task.click_relative.call_args_list))

    def test_scans_only_bottom_rows(self):
        """传 scan_rows=2 时只点最下两行，避免每屏从头重扫（但仍防漏）。"""
        task = self._task()
        centers = [(67, 90), (137, 90), (67, 158), (137, 158), (67, 226), (137, 226), (67, 294), (137, 294)]
        frame = _synthetic_badge_frame(centers, height=480)
        task.next_frame.return_value = frame
        names = iter(["上一只"] + [f"奇波{i}" for i in range(20)])
        task._read_detail_name = mock.Mock(side_effect=lambda _f: next(names))
        stats = {}
        task._scan_clean_screen(0.35, 2, stats)
        detected = detect_badge_centers(frame)
        bottom = bottom_row_centers(detected, 2)
        # 只点最下两行的格子，明显少于全部检测到的格子。
        self.assertLess(task.click_relative.call_count, len(detected))
        self.assertGreaterEqual(task.click_relative.call_count, len(bottom))
        self.assertEqual(stats["detected"], len(detected))

    def test_no_rows_arg_scans_all(self):
        """未传 scan_rows 时全扫（首屏行为）：所有检测到的行都点。"""
        task = self._task()
        centers = [(67, 90), (137, 90), (208, 90)]
        task.next_frame.return_value = _synthetic_badge_frame(centers)
        counter = {"n": 0}

        def name_reader(_frame):
            counter["n"] += 1
            return f"奇波{counter['n']}"

        task._read_detail_name = mock.Mock(side_effect=name_reader)
        task._scan_clean_screen(0.35)
        detected = detect_badge_centers(task.next_frame.return_value)
        self.assertGreaterEqual(task.click_relative.call_count, len(detected))

    def test_stats_report_clicked_names(self):
        """stats 回填 detected/clicked，供主循环判断本屏是否找到奇波。"""
        task = self._task()
        task.next_frame.return_value = _synthetic_badge_frame([(67, 90)])
        task._read_detail_name = mock.Mock(return_value="异色菇噜噜")
        stats = {}
        task._scan_clean_screen(0.35, None, stats)
        self.assertEqual(stats["detected"], 1)
        self.assertEqual(stats["clicked"], 1)

    def test_protected_name_forces_lock(self):
        """名字保护名单命中时强制上锁（即使单独星彩本应解锁、即使原本解锁）。"""
        task = self._task()
        task.next_frame.return_value = _synthetic_badge_frame([(67, 90)])
        task._read_detail_name = mock.Mock(return_value="星彩浮蝶")
        task._is_flash = mock.Mock(return_value=False)  # 单独星彩，本应解锁
        task._set_locked = mock.Mock(return_value=True)
        changed = task._scan_clean_screen(0.35, None, None, protected_names=["浮蝶"])
        self.assertEqual(changed, 1)
        # 命中保护名单 -> 强制上锁(target=True)，而不是解锁(False)或跳过。
        task._set_locked.assert_called_once_with(True, mock.ANY)

    def test_protected_name_lock_noop_when_already_locked(self):
        """命中保护名单但已锁定时，_set_locked 返回 False，不计入 changed。"""
        task = self._task()
        task.next_frame.return_value = _synthetic_badge_frame([(67, 90)])
        task._read_detail_name = mock.Mock(return_value="异色小浮蝶")
        task._set_locked = mock.Mock(return_value=False)  # 已锁定，无需改动
        changed = task._scan_clean_screen(0.35, None, None, protected_names=["小浮蝶"])
        self.assertEqual(changed, 0)
        task._set_locked.assert_called_once_with(True, mock.ANY)

    def test_name_read_failure_skips_unlock_when_protected_list_set(self):
        """审查回归：配置保护名单后名字读不到，不得当成未命中而对单独异色解锁。"""
        task = self._task()
        task.next_frame.return_value = _synthetic_badge_frame([(67, 90)])
        # 详情名字始终读不到（OCR 失败）。
        task._read_detail_name = mock.Mock(return_value="")
        task._is_flash = mock.Mock(return_value=False)
        task._set_locked = mock.Mock(return_value=True)
        changed = task._scan_clean_screen(0.35, None, None, protected_names=["浮蝶"])
        self.assertEqual(changed, 0)
        task._set_locked.assert_not_called()

    def test_name_read_failure_still_locks_flash(self):
        """审查回归(P2)：名字读空不得阻断独立的闪光上锁规则。

        配置保护名单后名字 OCR 连续返回空，但闪光图标明确为闪光、当前未锁。
        闪光必须保留锁定，与名字是否可读无关；只有解锁路径才因名字读失败跳过。
        """
        task = self._task()
        task.next_frame.return_value = _synthetic_badge_frame([(67, 90)])
        task._read_detail_name = mock.Mock(return_value="")
        task._is_flash = mock.Mock(return_value=True)
        task._set_locked = mock.Mock(return_value=True)
        changed = task._scan_clean_screen(0.35, None, None, protected_names=["浮蝶"])
        self.assertEqual(changed, 1)
        # 闪光走 target=True 上锁，独立于名字可读与否。
        task._set_locked.assert_called_once()
        self.assertIs(task._set_locked.call_args.args[0], True)

    def test_unreadable_flash_icon_skips_unlock(self):
        """审查回归：闪光图标识别不确定不得当成「确认不闪光」而解锁。"""
        task = self._task()
        task.next_frame.return_value = _synthetic_badge_frame([(67, 90)])
        task._read_detail_name = mock.Mock(return_value="星彩浮蝶")
        task._is_flash = mock.Mock(return_value=None)
        task._set_locked = mock.Mock(return_value=True)
        changed = task._scan_clean_screen(0.35)
        self.assertEqual(changed, 0)
        task._set_locked.assert_not_called()

    def test_protected_name_reports_unconfirmed_lock(self):
        """审查回归：点击被拒不能声称「已上锁」，必须标记为无法确认。"""
        task = self._task()
        task.next_frame.return_value = _synthetic_badge_frame([(67, 90)])
        task._read_detail_name = mock.Mock(return_value="星彩浮蝶")
        task._is_locked = mock.Mock(return_value=False)
        task._set_locked = mock.Mock(return_value=False)
        task.log_info = mock.Mock()
        task.tr = lambda text: text
        task._scan_clean_screen(0.35, None, None, protected_names=["浮蝶"])
        self.assertTrue(any("无法确认已上锁" in str(c) for c in task.log_info.call_args_list))

    def test_nonprotected_name_still_unlocks(self):
        """不在保护名单的单独异色/星彩仍正常解锁。"""
        task = self._task()
        task.next_frame.return_value = _synthetic_badge_frame([(67, 90)])
        task._filter_type = "星彩"
        task._read_detail_name = mock.Mock(return_value="星彩炎豹")
        task._is_flash = mock.Mock(return_value=False)
        task._set_locked = mock.Mock(return_value=True)
        changed = task._scan_clean_screen(0.35, None, None, protected_names=["浮蝶"])
        self.assertEqual(changed, 1)
        # 审查回归(P1)：解锁必须带写入帧守卫，避免详情延迟刷新后误解锁。
        self.assertEqual(task._set_locked.call_count, 1)
        args = task._set_locked.call_args.args
        self.assertIs(args[0], False)
        self.assertTrue(callable(args[1]))

    def test_filter_type_must_match_even_with_valid_status(self):
        task = self._task()
        task.next_frame.return_value = _synthetic_badge_frame([(67, 90)])
        task._read_detail_name = mock.Mock(return_value="星彩炎豹")
        task._filter_type = "异色"
        task._scan_clean_screen(0.35)
        task._set_locked.assert_not_called()

    def test_disappearing_grid_drops_all_remaining_coordinates(self):
        task = self._task()
        screen = _synthetic_badge_frame([(67, 90), (137, 90)])
        blank = np.full_like(screen, 72)
        task._stable_grid = mock.Mock(return_value=screen)
        task.loop = mock.Mock(side_effect=lambda *a, **kw: iter([screen, blank, blank]))
        task._card_selected = mock.Mock(return_value=False)
        task._scan_clean_screen(0.35)
        task.click_relative.assert_called_once()

    def test_disappearing_filter_discards_card(self):
        task = self._task()
        task.next_frame.return_value = _synthetic_badge_frame([(67, 90)])
        task._filter_active.return_value = False
        task._scan_clean_screen(0.35)
        task.click_relative.assert_not_called()


class TestCleanGuards(unittest.TestCase):
    """实际的框裁剪、数字牌、高亮、闪光和锁态判断，模拟识别出的文字。"""

    def setUp(self):
        self.task = KiboHutLockTask(mock.MagicMock(), mock.MagicMock())
        self.task.executor.method.width = 1920
        self.task.executor.method.height = 1080
        self.task.executor.device_manager.supported_ratio = 16 / 9
        self.task._filter_type = "异色"
        self.click = mock.Mock(return_value=True)
        self.task.click_relative = self.click
        self.task.log_info = mock.Mock()
        self.read_name = mock.Mock(return_value="异色甲")
        self.task._read_detail_name = self.read_name
        self.ocr = mock.Mock(return_value=[Box(84, 970, 180, 36, name="奇波筛选中")])
        self.task.ocr = self.ocr
        self.slot = HutSlot(67, 70, 90, None)
        base = _synthetic_badge_frame([(67, 90)])
        self.locked = cv2.resize(base, (1920, 1080), interpolation=cv2.INTER_NEAREST)
        self.locked[108:182, 102:225] = (235, 235, 200)
        self.locked[90:160, 1480:1540] = 125
        self.locked[100:146, 1500:1524] = (200, 150, 90)
        self.locked[140:190, 1541:1593] = 72
        self.locked[148:170, 1555:1575] = (10, 190, 245)
        self.unlocked = self.locked.copy()
        self.unlocked[148:170, 1555:1575] = 180

    def clean(self, frames, protected=None):
        self.task.loop = mock.Mock(return_value=iter(frames))
        return self.task._clean_card(self.slot, self.locked, protected or [])

    def test_valid_unlock_verifies_same_target(self):
        self.assertTrue(self.clean([self.locked, self.unlocked]))
        self.click.assert_called_once()

    def test_clean_guard_rejects_when_write_frame_is_flash(self):
        flash = self.locked.copy()
        flash[100:146, 1500:1524] = (40, 190, 220)
        self.assertFalse(self.clean([flash]))
        self.click.assert_not_called()

    def test_partial_gold_is_not_a_nonflash_icon(self):
        for n in (11, 40, 50):
            with self.subTest(n=n):
                frame = self.locked.copy()
                frame[90:160, 1480:1540] = 125
                pixels = np.arange(n)
                frame[110 + pixels // 10, 1500 + pixels % 10] = (40, 190, 220)
                self.assertIsNone(self.task._is_flash(frame))
                self.assertFalse(self.clean([frame]))
        self.click.assert_not_called()

    def test_unrelated_colour_cannot_unlock(self):
        frame = self.locked.copy()
        frame[100:146, 1500:1524] = (0, 220, 0)
        self.assertIsNone(self.task._is_flash(frame))
        self.assertFalse(self.clean([frame]))
        self.click.assert_not_called()

    def test_clean_guard_filter_readback_uses_same_frame_as_details(self):
        self.ocr.return_value = []
        self.task.next_frame = mock.Mock(side_effect=AssertionError("不要在守卫里另取一帧"))
        self.assertFalse(self.clean([self.locked]))
        self.assertIs(self.ocr.call_args.kwargs["frame"], self.locked)
        self.click.assert_not_called()

    def test_clean_guard_rejects_when_no_valid_frame(self):
        self.assertFalse(self.clean([None, None]))
        self.click.assert_not_called()

    def test_clean_guard_rejects_protected_name_on_write_frame(self):
        self.read_name.side_effect = ["异色甲", "异色乙"]
        self.assertFalse(self.clean([self.locked], ["乙"]))
        self.click.assert_not_called()

    def test_already_unlocked_is_not_toggled(self):
        self.assertFalse(self.clean([self.unlocked]))
        self.click.assert_not_called()

    def test_blank_after_unlock_is_not_success(self):
        self.assertFalse(self.clean([self.locked, np.full_like(self.locked, 72)]))
        self.click.assert_called_once()

    def test_flash_guard_rejects_lost_highlight(self):
        self.unlocked[100:146, 1500:1524] = (40, 190, 220)
        later = self.unlocked.copy()
        later[108:182, 102:225] = 140
        self.task.loop = mock.Mock(return_value=iter([later]))
        self.assertFalse(self.task._clean_card(self.slot, self.unlocked, []))
        self.click.assert_not_called()


# 避免与下方 _task() 命名冲突
_task_helper = _task


class TestWorkModeConfig(unittest.TestCase):
    def setUp(self):
        # 构造时 tr 就返回原 key，config_description 里才会存中文文案本身。
        with mock.patch.object(KiboHutLockTask, "tr", lambda self, key: key):
            self.task = _task()

    def test_config_labels_have_translations(self):
        from src.core.i18n import I18N_SRC_DIR, load_catalogs

        keys = {*_task().default_config, *WORK_MODES, *FILTER_TYPES}
        for locale, catalog in load_catalogs(I18N_SRC_DIR).items():
            if locale != "zh_CN":
                with self.subTest(locale=locale):
                    self.assertFalse(keys - catalog.keys(), keys - catalog.keys())

    def test_work_mode_is_first_config_key(self):
        keys = list(self.task.default_config.keys())
        self.assertEqual(keys[0], WORK_MODE_KEY)

    def test_work_mode_defaults_to_attr_and_has_three_modes(self):
        self.assertEqual(self.task.default_config[WORK_MODE_KEY], MODE_ATTR)
        self.assertEqual(self.task.config_type[WORK_MODE_KEY]["options"], list(WORK_MODES))
        self.assertEqual(WORK_MODES, (MODE_ATTR, MODE_CLEAN, MODE_EVOLVE))

    def test_work_mode_gates_two_config_groups(self):
        rule = self.task.config_type[WORK_MODE_KEY]["sub_configs"]
        self.assertIn("扫描页数", rule[MODE_ATTR])
        self.assertNotIn("扫描页数", rule[MODE_CLEAN], "筛选清理模式不需要扫描页数")
        self.assertIn(FILTER_TYPE_KEY, rule[MODE_CLEAN])
        self.assertNotIn(FILTER_TYPE_KEY, rule[MODE_ATTR])

    def test_clean_configs_are_isolated_from_attr_configs(self):
        # 筛选清理的解锁开关与风险确认使用独立 key，避免两种模式串台。
        self.assertIn(FILTER_UNLOCK_KEY, self.task.default_config)
        self.assertIn(FILTER_CONFIRM_KEY, self.task.default_config)
        self.assertEqual(
            self.task.config_type[FILTER_UNLOCK_KEY]["sub_configs"],
            {True: [FILTER_CONFIRM_KEY]},
        )
        self.assertNotIn(
            "清理类型", self.task.config_type.get(WORK_MODE_KEY, {}).get("sub_configs", {}).get(MODE_ATTR, [])
        )

    def test_name_protection_is_clean_only(self):
        """名字保护名单是筛选清理模式专用，不在属性模式显示。"""
        rule = self.task.config_type[WORK_MODE_KEY]["sub_configs"]
        self.assertIn(FILTER_NAME_KEY, rule[MODE_CLEAN])
        self.assertNotIn(FILTER_NAME_KEY, rule[MODE_ATTR])
        self.assertEqual(self.task.config_type[FILTER_NAME_KEY]["type"], "line_edit")
        self.assertEqual(self.task.default_config[FILTER_NAME_KEY], "")

    def test_clean_name_key_differs_from_attr_name_key(self):
        """名字保护 key 与属性模式的按名字上锁分开，避免串台。"""
        self.assertNotEqual(FILTER_NAME_KEY, "按名字上锁（逗号分隔）")

    def test_filter_type_dropdown(self):
        self.assertEqual(self.task.default_config[FILTER_TYPE_KEY], "异色")
        self.assertEqual(self.task.config_type[FILTER_TYPE_KEY]["options"], list(FILTER_TYPES))
        self.assertIn(BOTH_TYPES, FILTER_TYPES)

    def test_work_mode_description(self):
        # 工作模式只做中性说明，不再用警示文案；解锁开关仍保留"自动上锁闪光"。
        desc = self.task.config_description[WORK_MODE_KEY]
        self.assertEqual(desc, "可根据需求选择不同工作模式。")
        self.assertNotIn("谨慎", desc)
        self.assertIn("上锁闪光", self.task.config_description[FILTER_UNLOCK_KEY])

    def test_filter_confirm_description(self):
        # 审查回归(P2)：文案须明确解锁对象是「单独异色或星彩」，闪光是上锁对象，
        # 不能再说成"解锁星彩/闪光"（与上一条"自动上锁闪光"自相矛盾）。
        desc = self.task.config_description[FILTER_CONFIRM_KEY]
        self.assertIn("解锁单独异色或星彩奇波", desc)
        self.assertIn("为闪光和保护名单内的奇波上锁", desc)
        self.assertNotIn("解锁星彩/闪光", desc)

    def test_descriptions_are_short(self):
        i18n_path = Path(__file__).resolve().parents[1] / "i18n_src" / "kibo_hut.json"
        entries = json.loads(i18n_path.read_text(encoding="utf-8"))
        short_keys = [
            WORK_MODE_KEY,
            "可根据需求选择不同工作模式。",
            FILTER_TYPE_KEY,
            FILTER_UNLOCK_KEY,
            FILTER_CONFIRM_KEY,
        ]
        for key in short_keys:
            with self.subTest(key=key):
                self.assertIn(key, entries)
                self.assertLessEqual(len(key), 30, f"描述过长会竖排: {key}")

    def test_clean_task_deregistered(self):
        self.assertNotIn(
            ["src.tasks.onetime.kibo_filter_clean_task", "KiboFilterCleanTask"],
            app_config["onetime_tasks"],
        )
        self.assertIn(
            ["src.tasks.onetime.kibo_hut_lock_task", "KiboHutLockTask"],
            app_config["onetime_tasks"],
        )


class TestRunDispatch(unittest.TestCase):
    def test_run_dispatches_to_clean_mode(self):
        task = _task()
        task.config_str = mock.Mock(return_value=MODE_CLEAN)
        task._run_clean = mock.Mock()
        task._run_attr_lock = mock.Mock()
        task.run()
        task._run_clean.assert_called_once()
        task._run_attr_lock.assert_not_called()

    def test_run_dispatches_to_attr_mode(self):
        task = _task()
        task.config_str = mock.Mock(return_value=MODE_ATTR)
        task._run_clean = mock.Mock()
        task._run_attr_lock = mock.Mock()
        task.run()
        task._run_attr_lock.assert_called_once()
        task._run_clean.assert_not_called()


class TestCleanRunGuard(unittest.TestCase):
    def test_run_returns_without_double_confirm(self):
        task = _task()
        task.config_int = mock.Mock(return_value=0)
        task.log_info = mock.Mock()
        task._try_enter_hut = mock.Mock()
        task._run_clean()
        task._try_enter_hut.assert_not_called()

    def test_run_requires_both_clean_switches(self):
        task = _task()
        # 只开解锁、不开风险确认：不应进入小屋。
        task.config_int = mock.Mock(
            side_effect=lambda k, d=0: {
                FILTER_UNLOCK_KEY: 1,
                FILTER_CONFIRM_KEY: 0,
            }.get(k, d)
        )
        task.log_info = mock.Mock()
        task._try_enter_hut = mock.Mock()
        task._run_clean()
        task._try_enter_hut.assert_not_called()


class TestCleanRunTypesAndExit(unittest.TestCase):
    """组合类型展开 + 结束时按 ESC 返回普通界面。"""

    def _ready_task(self, filter_type):
        task = _task()
        task.config_int = mock.Mock(return_value=1)
        task.config_str = mock.Mock(
            side_effect=lambda k, d="": {
                FILTER_TYPE_KEY: filter_type,
            }.get(k, d)
        )
        task.config_float = mock.Mock(return_value=0.35)
        task.log_info = mock.Mock()
        task._try_enter_hut = mock.Mock(return_value=True)
        task._clean_type = mock.Mock(return_value=1)
        task._close_filter = mock.Mock(return_value=True)
        task.send_key = mock.Mock()
        task.sleep = mock.Mock()
        task.info_set = mock.Mock()
        return task

    def test_both_types_expands_to_two(self):
        """选「异色和星彩」时应分别清理异色、星彩，不把组合本身当类型。"""
        task = self._ready_task(BOTH_TYPES)
        task._run_clean()
        self.assertEqual(
            [c.args[0] for c in task._clean_type.call_args_list],
            ["异色", "星彩"],
        )

    def test_single_type_runs_once(self):
        task = self._ready_task("星彩")
        task._run_clean()
        self.assertEqual(
            [c.args[0] for c in task._clean_type.call_args_list],
            ["星彩"],
        )

    def test_exit_each_filter_before_next(self):
        task = self._ready_task(BOTH_TYPES)
        task._run_clean()
        self.assertEqual(task._close_filter.call_count, 2)
        task.send_key.assert_not_called()

    def test_no_next_filter_on_unconfirmed_exit(self):
        task = self._ready_task(BOTH_TYPES)
        task._close_filter.return_value = False
        task._run_clean()
        task._clean_type.assert_called_once()

    def test_no_blind_esc_on_exception(self):
        task = self._ready_task(BOTH_TYPES)
        task._clean_type.side_effect = RuntimeError("boom")
        with self.assertRaises(RuntimeError):
            task._run_clean()
        task._close_filter.assert_not_called()
        task.send_key.assert_not_called()


class TestFilterPanel(unittest.TestCase):
    """在当前帧读面板与按钮像素。界面切换后旧框不可再用于确认。"""

    def setUp(self):
        self.task = _task()
        self.task.executor.method.width = 800
        self.task.executor.method.height = 450
        self.task.executor.device_manager.supported_ratio = 16 / 9
        self.home = np.full((450, 800, 3), 220, np.uint8)
        self.filtered = self.home.copy()
        self.views = {}
        self.task.active_time = mock.Mock(side_effect=iter(range(0, 1000, 2)))
        self.task._is_in_hut = mock.Mock(side_effect=lambda f: f is self.home)
        self.task._filter_active = mock.Mock(side_effect=lambda f: f is self.filtered)
        self.task.is_loading_screen = mock.Mock(return_value=False)
        self.task.ocr = mock.Mock(side_effect=lambda *, frame, **kw: self.views.get(id(frame), []))
        self.click_relative = mock.Mock(return_value=True)
        self.task.click_relative = self.click_relative
        self.scroll = mock.Mock(return_value=True)
        self.task.scroll_relative = self.scroll
        self.send_key = mock.Mock()
        self.task.send_key = self.send_key
        self.click = mock.Mock(return_value=True)
        self.task.click = self.click
        self.task.log_info = mock.Mock()
        self.task.next_frame = mock.Mock(side_effect=AssertionError("必须使用同一帧的按钮"))

    def panel(self, *selected, missing=(), labels=("所有小屋", "异色", "星彩", "闪光", "确认")):
        frame = self.home.copy()
        boxes = []
        for label, (x, y) in zip(labels, [(550, 60), (550, 240), (635, 240), (725, 240), (725, 380)], strict=True):
            if label not in missing:
                boxes.append(Box(x, y, 40, 20, name=label))
                if label in selected:
                    frame[y : y + 20, x : x + 40] = 30
        self.views[id(frame)] = boxes
        return frame

    def apply(self, *frames):
        self.task.loop = mock.Mock(return_value=iter(frames))
        return self.task._apply_filter("异色")

    def clicks(self):
        return [c.args[0].name for c in self.click.call_args_list]

    def test_pixels_selected_vs_unselected(self):
        self.assertTrue(filter_type_selected_from_pixels(np.full((40, 80, 3), 30, np.uint8)))
        self.assertFalse(filter_type_selected_from_pixels(np.full((40, 80, 3), 235, np.uint8)))
        self.assertFalse(filter_type_selected_from_pixels(None))
        self.assertFalse(filter_type_selected_from_pixels(np.zeros((10, 10), np.uint8)))

    def test_input_loss_and_delayed_confirmation(self):
        selected = self.panel("所有小屋", "异色")
        self.assertTrue(
            self.apply(
                self.home,
                self.home,
                self.panel(),
                self.panel(),
                self.panel("所有小屋"),
                selected,
                selected,
                self.filtered,
            )
        )
        self.assertEqual(self.click_relative.call_count, 2)
        self.assertEqual(self.clicks(), ["所有小屋", "所有小屋", "异色", "确认", "确认"])
        self.scroll.assert_not_called()

    def test_never_select_unverified_scope(self):
        self.assertFalse(self.apply(self.home, self.panel(), self.panel(), self.filtered))
        self.assertEqual(self.clicks(), ["所有小屋", "所有小屋"])

    def test_scroll_until_scope_and_types_read_back(self):
        scope = self.panel("所有小屋", missing=("异色", "星彩", "闪光"))
        types = self.panel("异色", missing=("所有小屋",))
        self.assertTrue(self.apply(self.home, types, scope, types, self.filtered))
        self.assertEqual([c.args[2] for c in self.scroll.call_args_list], [3, -3])
        self.assertEqual(self.clicks(), ["确认"])

    def test_clear_other_type_and_verify_exclusive_before_confirm(self):
        both = self.panel("所有小屋", "异色", "星彩")
        self.assertTrue(self.apply(self.home, both, self.panel("所有小屋", "异色"), self.filtered))
        self.assertEqual(self.clicks(), ["星彩", "确认"])

    def test_ocr_miss_of_other_type_does_not_pass(self):
        self.assertFalse(self.apply(self.home, self.panel("所有小屋", "异色", missing=("闪光",)), self.filtered))
        self.assertEqual(self.clicks(), [])

    def test_star_color_name_in_detail_is_not_a_filter_panel(self):
        self.views[id(self.home)] = [Box(533, 58, 84, 18, name="星彩水灵仔")]
        self.views[id(self.filtered)] = [Box(533, 58, 84, 18, name="早彩水灵仔")]
        panel = self.panel("所有小屋", "星彩")
        self.task.loop = mock.Mock(return_value=iter([self.home, panel, self.filtered]))
        self.assertTrue(self.task._apply_filter("星彩"))
        self.assertEqual(self.clicks(), ["确认"])

    def test_duplicate_type_fails_closed(self):
        panel = self.panel("所有小屋", "异色")
        self.views[id(panel)].append(Box(600, 100, 40, 20, name="异色"))
        self.assertFalse(self.apply(self.home, panel, self.filtered))
        self.assertEqual(self.clicks(), [])

    def test_cannot_confirm_with_previous_frame_type(self):
        previous = self.panel("所有小屋", "异色", missing=("确认",))
        changed = self.panel("所有小屋", "星彩")
        self.assertFalse(self.apply(self.home, previous, changed, self.filtered))
        self.assertEqual(self.clicks(), ["星彩"])

    def test_changed_selection_after_submit_stops_retries(self):
        self.assertFalse(
            self.apply(self.home, self.panel("所有小屋", "异色"), self.panel("所有小屋", "星彩"), self.filtered)
        )
        self.assertEqual(self.clicks(), ["确认"])

    def test_unrelated_panel_or_preexisting_filter_cannot_activate(self):
        self.assertFalse(self.apply(self.panel("所有小屋", "异色"), self.filtered))
        self.assertFalse(self.apply(self.filtered))
        self.assertEqual(self.clicks(), [])
        self.click_relative.assert_not_called()

    def test_rejected_click_cannot_activate_filter(self):
        self.click.return_value = False
        self.assertFalse(self.apply(self.home, self.panel("所有小屋", "异色"), self.filtered))

    def test_panel_must_close_and_result_be_active(self):
        panel = self.panel("所有小屋", "异色")
        self.task._filter_active = mock.Mock(side_effect=lambda f: f is panel)
        self.assertFalse(self.apply(self.home, panel, panel, self.home))

    def test_japanese_panel(self):
        panel = self.panel("すべての小屋", "異彩", labels=("すべての小屋", "異彩", "星彩", "輝く", "確認"))
        self.assertTrue(self.apply(self.home, panel, self.filtered))
        self.assertEqual(self.clicks(), ["確認"])

    def test_exit_rechecks_source_until_hut(self):
        self.task.loop = mock.Mock(return_value=iter([None, self.home.copy(), self.filtered, self.filtered, self.home]))
        self.assertTrue(self.task._close_filter())
        self.assertEqual(self.send_key.call_count, 2)

    def test_exit_unknown_never_sends_input(self):
        self.task.loop = mock.Mock(return_value=iter([None, self.home.copy()]))
        self.assertFalse(self.task._close_filter())
        self.send_key.assert_not_called()
        self.click_relative.assert_not_called()

    def test_unconfirmed_filter_scope_skips_type(self):
        self.task._apply_filter = mock.Mock(return_value=False)
        self.task._scan_clean_screen = mock.Mock()
        self.assertEqual(self.task._clean_type("异色", 0), 0)
        self.task._scan_clean_screen.assert_not_called()

    def test_first_screen_full_then_bottom_two(self):
        self.task._apply_filter = mock.Mock(return_value=True)
        self.task._scroll_grid = mock.Mock(side_effect=[True, True, False])

        def scan(settle, rows, stats, protected):
            self.assertEqual(self.task._filter_type, "异色")
            stats.update(clicked=4)
            return 1

        self.task._scan_clean_screen = mock.Mock(side_effect=scan)
        self.assertEqual(self.task._clean_type("异色", 0), 3)
        self.assertIsNone(self.task._filter_type)
        self.assertEqual([c.args[1] for c in self.task._scan_clean_screen.call_args_list], [None, 2, 2])

    def test_scroll_retries_until_measured_movement_settles(self):
        moved = np.zeros_like(self.filtered)
        self.task._filter_active = mock.Mock(return_value=True)
        self.task.loop = mock.Mock(return_value=iter([self.filtered] * 3 + [moved] * 2))
        self.assertTrue(self.task._scroll_grid())
        self.assertEqual(self.scroll.call_count, 2)

    def test_scroll_stops_on_unknown_source(self):
        self.task.loop = mock.Mock(return_value=iter([self.filtered, self.home, self.home]))
        self.assertFalse(self.task._scroll_grid())
        self.scroll.assert_not_called()


class TestOcrMultilingual(unittest.TestCase):
    """审查回归(P2)：画面 OCR 文本按 assets/lang 五语言匹配，不再硬编码简中。"""

    def test_lang_data_has_all_locales(self):
        lang_path = Path(__file__).resolve().parents[1] / "assets" / "lang" / "kibo_hut.json"
        self.assertTrue(lang_path.exists(), "assets/lang/kibo_hut.json 必须存在")
        data = json.loads(lang_path.read_text(encoding="utf-8"))
        for key in ("shiny", "star_color", "flash", "confirm", "evolve_title", "click_continue", "click_end"):
            self.assertIn(key, data)
            for locale in ("zh_CN", "zh_TW", "en_US", "ja_JP", "ko_KR"):
                self.assertIn(locale, data[key], f"{key} 缺少 {locale}")

    def test_ocr_match_uses_all_locales(self):
        from src.data.lang import LangAccessor

        task = _task()
        task.lang = LangAccessor("en_US")
        matches = task._ocr_match("异色")
        self.assertTrue(matches)
        rendered = " ".join(str(m) for m in matches)
        # 简中与英文都应在匹配规则里（跨区服识别）。
        self.assertIn("异色", rendered)
        self.assertIn("Shiny", rendered)

    def test_evolve_title_texts_all_locales(self):
        from src.data.lang import LangAccessor

        task = _task()
        task.lang = LangAccessor("en_US")
        self.assertTrue(task._matches("evolve_title", "奇波成长"))
        self.assertTrue(task._matches("evolve_title", "Kibo Growth"))

    def test_prefix_uses_localized_patterns_and_strings(self):
        task = _task()
        self.assertEqual(task._strip_prefix("早彩小屋", "star_color"), ("早彩", "小屋"))
        self.assertEqual(task._strip_prefix("Star Color Kibo", "star_color"), ("Star Color", "Kibo"))
        self.assertEqual(task._strip_prefix("普通星彩", "star_color"), ("", "普通星彩"))


if __name__ == "__main__":
    unittest.main()
