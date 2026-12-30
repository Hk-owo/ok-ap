import logging
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import cv2
import numpy as np
from onnxocr.onnx_paddleocr import ONNXPaddleOcr

from src.combat.flash_defense import FlashDefenseSettings
from src.config import config
from src.data.page import page_main
from src.image import abyss
from src.tasks.onetime.abyss_task import AbyssTask


def sample(image, name, x, y):
    path = Path(__file__).parent / "fixtures" / "abyss" / f"{name}.webp"
    crop = cv2.imread(str(path))
    assert crop is not None, path
    h, w = crop.shape[:2]
    image[y : y + h, x : x + w] = crop
    return image


def board(side):
    image = np.zeros((1080, 1920, 3), np.uint8)
    sample(image, side + "_top", 0, 230)
    return sample(image, side + "_bottom", 0, 645)


class AbyssImageTests(unittest.TestCase):
    def test_same_levels_at_both_scroll_limits(self):
        for side, first, expected in (("left", 1, [3, 3, 3, 3, 0]), ("right", 3, [3, 3, 0, None, None])):
            for width in (1920, 2560, 3840):
                with self.subTest(side=side, width=width):
                    image = cv2.resize(board(side), (width, width * 9 // 16))
                    cards = []
                    for level in range(1, 8):
                        card = abyss.read_card(image, level)
                        assert card is not None, level
                        cards.append(card)
                    self.assertEqual(
                        [i for i, card in enumerate(cards, 1) if card.visible], list(range(first, first + 5))
                    )
                    self.assertEqual([card.stars for card in cards if card.visible], expected)

    def test_partial_progress_and_occlusions(self):
        image = board("left")
        for n in (1, 2):
            width = n * 32
            image[722:757, 1674 : 1674 + width] = image[722:757, 168 : 168 + width]
            card = abyss.read_card(image, 5)
            assert card is not None
            self.assertEqual(card.stars, n)
        image[722:757, 1674:1706] = 0
        self.assertIsNone(abyss.read_card(image, 5))
        image[250:302] = 0
        self.assertIsNone(abyss.read_card(image, 1))

    def test_objective_stars_are_independent_of_card_stars(self):
        for name, stars in (("ready_zero", 0), ("ready_two", 2), ("result_two", 2), ("result_three", 3)):
            with self.subTest(name=name):
                result = name.startswith("result")
                pos = (1390, 459) if result else (225, 638)
                frame = sample(np.zeros((1080, 1920, 3), np.uint8), name, *pos)
                self.assertEqual(abyss.objective_stars(frame, result=result), stars)
                self.assertIsNone(abyss.objective_stars(frame, result=not result))

    def ocr_task(self):
        executor = Mock(config=config, locale="zh_CN", pause_start=None, text_fix={}, ocr_po_translation=None)
        executor.device_manager.supported_ratio = 16 / 9
        executor.ocr_lib.return_value = ONNXPaddleOcr(
            logger=logging.getLogger(__name__), use_angle_cls=False, use_npu=False, use_openvino=True
        )
        executor.method.width, executor.method.height = 1920, 1080
        return AbyssTask(executor, Mock())

    def test_real_result_ocr_returns_to_list_instead_of_starting_next_stage(self):
        task = self.ocr_task()
        image = sample(np.zeros((1080, 1920, 3), np.uint8), "result_three", 1390, 459)
        sample(image, "result_banner", 1030, 319)
        sample(image, "result_buttons", 850, 878)
        stars, button = task._result(image)
        self.assertEqual(stars, 3)
        self.assertAlmostEqual(button.center()[0], 1264, delta=6)
        image[884:1000, 1110:1400] = 0
        self.assertIsNone(task._result(image))

    def test_real_defeat_discards_progress_without_retry_save_or_resume(self):
        task = self.ocr_task()
        defeat = sample(np.zeros((1080, 1920, 3), np.uint8), "defeat_banner", 602, 210)
        sample(defeat, "defeat_buttons", 550, 740)
        save = sample(np.zeros_like(defeat), "save_exit", 478, 403)
        resume = sample(np.zeros_like(defeat), "resume", 478, 403)
        hidden = defeat.copy()
        hidden[740:856, 550:954] = 0
        self.assertIsNone(task._result(hidden))
        for frame, expected in ((save, "取消"), (resume, "放弃挑战")):
            self.assertEqual(task._discard_button(frame).name, expected)
            for left, right in ((502, 810), (806, 1085), (1086, 1392)):
                hidden = frame.copy()
                hidden[:, left:right] = 0
                self.assertIsNone(task._discard_button(hidden))
        click = task.click = Mock()
        task.is_loading_screen = Mock(return_value=False)
        task._tap = Mock(side_effect=AssertionError("unexpected action"))
        target = np.zeros_like(defeat)
        task._on_board = Mock(side_effect=lambda f: f is target)

        def frames(*sequence):
            for now, frame in enumerate(sequence):
                task.active_time = Mock(return_value=now)
                yield frame
            raise TimeoutError

        task.loop = Mock(return_value=frames(defeat, defeat, None, save, save, save, target))
        self.assertEqual(task._return_to_board(), 0)
        self.assertEqual([c.args[0].name for c in click.call_args_list], ["退出挑战", "取消", "取消"])
        click.reset_mock()
        task.loop = Mock(return_value=frames(resume, resume, resume, None, resume, target))
        task._open_tide()
        self.assertEqual([c.args[0].name for c in click.call_args_list], ["放弃挑战"] * 3)


class AbyssTaskTests(unittest.TestCase):
    def setUp(self):
        self.task = AbyssTask(Mock(config=config, locale="zh_CN", pause_start=None), Mock())
        self.tap = self.task._tap = Mock()
        self.click = self.task.click = Mock()
        self.task.log_info = Mock()
        self.key = self.task.send_key = Mock()
        self.drag = self.task.long_press_drag = Mock()
        self.task.is_loading_screen = Mock(side_effect=lambda f: isinstance(f, str) and f == "loading")
        self.now = 0
        self.task.active_time = lambda: self.now

    def replay(self, *frames):
        def loop(*args, **kwargs):
            for self.now, frame in frames:
                yield frame
            raise TimeoutError

        self.task.loop = loop

    def test_skips_nonconsecutive_full_stars_and_stops_on_first_miss(self):
        task = self.task
        self.assertIn([AbyssTask.__module__, AbyssTask.__name__], config["onetime_tasks"])
        task._open_tide = Mock()
        task._select_level = Mock(side_effect=[3, 2, 3, 3, 0])
        task._fight = Mock(side_effect=[3, 2])
        task.run()
        self.assertEqual(task._fight.call_args_list, [call(2, 2), call(4, 0)])
        self.assertEqual(
            task._select_level.call_args_list,
            [call(1, enter=True), call(2, enter=True), call(2, enter=False), call(3, enter=True), call(4, enter=True)],
        )

    def test_full_clear_and_repeat_run_have_no_extra_fights(self):
        task = self.task
        task._open_tide = Mock()
        task._select_level = Mock(side_effect=[3] * 6 + [1, 3] + [3] * 7)
        task._fight = Mock(return_value=3)
        task.run()
        task.run()
        task._fight.assert_called_once_with(7, 1)
        self.assertEqual(task._select_level.call_count, 15)

    def test_readback_mismatch_never_replays_or_advances(self):
        task = self.task
        task._open_tide = Mock()
        task._select_level = Mock(side_effect=[1, 2])
        task._fight = Mock(return_value=3)
        task.run()
        task._fight.assert_called_once_with(1, 1)

    def test_navigation_skips_permanent_modes_and_rechecks_input(self):
        task = self.task
        task._ui_page_appear_in_frame = Mock(side_effect=lambda page, f: page is page_main and f == "world")
        titles = {"commission": "委托", "gather": "委托", "fixed": "日渡尘影", "modes": "日渡尘影", "board": "日渡尘影"}
        words = {
            ("commission", 1020): "星协集会",
            ("gather", 1430): "日渡尘影",
            ("fixed", 60): "恒溯圜影",
            ("modes", 1390): "汐变圜影",
            ("board", 60): "汐变圜影",
        }
        task._text = Mock(side_effect=lambda f, x, *args: titles.get(f, "") if x == 14 else words.get((f, x), ""))
        self.replay(
            (0, "world"),
            (0.2, "world"),
            (2, "world"),
            (4, "world"),
            (6, None),
            (7, "unknown"),
            (8, "commission"),
            (10, "gather"),
            (12, "loading"),
            (13, "fixed"),
            (15, "modes"),
            (15.2, "board"),
        )
        task._open_tide()
        self.assertEqual(self.key.call_args_list, [call("f4")] * 3 + [call("esc")])
        self.assertEqual(self.tap.call_args_list, [call(1100, 1035), call(1575, 654), call(1572, 517)])

    def test_scroll_requires_stable_visible_target_and_skips_on_arrival(self):
        left, right = board("left"), board("right")
        self.task._on_board = Mock(return_value=True)
        self.replay(
            (0, right),
            (0.3, right),
            (1, right),
            (1.5, right),
            (3, right),
            (3.3, right),
            (4, None),
            (5, left),
            (5.3, left),
        )
        self.assertEqual(self.task._select_level(1, enter=True), 3)
        self.assertEqual(self.drag.call_count, 3)
        self.tap.assert_not_called()

    def test_click_relocates_and_requires_same_level_and_same_stars(self):
        left, right = board("left"), board("right")
        prep = np.zeros_like(left)
        task = self.task
        task._on_board = Mock(side_effect=lambda f: f is left or f is right)
        task._preparation = Mock(side_effect=lambda f: (5, 0) if f is prep else None)
        self.replay(
            (0, left),
            (0.3, left),
            (0.7, left),
            (1.8, None),
            (2, right),
            (2.4, right),
            (3, right),
            (3.7, right),
            (4, "loading"),
            (5, prep),
        )
        self.assertEqual(task._select_level(5, enter=True), 0)
        self.assertEqual(self.tap.call_args_list, [call(1791, 530), call(1038, 530), call(1038, 530)])
        for wrong in ((4, 0), (5, 3)):
            self.tap.reset_mock()
            task._preparation = Mock(side_effect=lambda f: wrong if f is prep else None)
            self.replay((0, left), (0.3, left), (2, prep), (3, prep))
            with self.assertRaises(TimeoutError):
                task._select_level(5, enter=True)
            self.tap.assert_called_once_with(1791, 530)

    def test_unknown_locked_and_read_only_cards_cannot_start(self):
        task = self.task
        task._on_board = Mock(return_value=True)
        right = board("right")
        self.replay((0, right), (0.3, right))
        with self.assertRaises(RuntimeError):
            task._select_level(6, enter=True)
        self.assertEqual(task._select_level(5, enter=False), 0)
        self.replay((0, None), (1, "loading"), (2, np.zeros_like(right)), (3, right), (3.1, None))
        with self.assertRaises(TimeoutError):
            task._select_level(5, enter=True)
        self.tap.assert_not_called()
        self.drag.assert_not_called()

    def test_preparation_requires_tide_title_start_and_squad_on_same_frame(self):
        task = self.task
        frame = sample(np.zeros((1080, 1920, 3), np.uint8), "ready_two", 225, 638)
        labels = {230: "汐变圜影Ⅶ", 1395: "开始挑战", 1076: "预设编队"}
        task._box = Mock(side_effect=lambda *bounds: bounds)
        task.ocr = Mock(side_effect=lambda box, **kwargs: [SimpleNamespace(name=labels[box[0]])])
        self.assertEqual(task._preparation(frame), (7, 2))
        labels[230] = "塑流圜影IV"
        self.assertIsNone(task._preparation(frame))
        labels[230] = "汐变圜影VI"
        labels[1395] = ""
        self.assertIsNone(task._preparation(frame))

    @patch("src.tasks.onetime.abyss_task.Combat")
    def test_inherits_flash_options_without_running_trigger(self, combat):
        task = self.task
        auto = Mock()
        auto._flash_settings.return_value = FlashDefenseSettings(enabled=True, parry_enabled=False, dodge_key="alt")
        task.get_task_by_class = Mock(side_effect=[auto, None])
        task._room = task._buff = Mock(return_value=False)
        task._result = Mock(return_value=(0, "exit"))
        task._return_to_board = Mock(return_value=0)
        task._preparation = Mock(return_value=None)
        self.replay((0, "defeat"))
        task._fight(4, 0)
        self.assertEqual(combat.call_args.kwargs["flash_settings"](), auto._flash_settings.return_value)
        auto.run.assert_not_called()
        task._fight(4, 0)
        self.assertFalse(combat.call_args.kwargs["flash_settings"]().enabled)

    @patch("src.tasks.onetime.abyss_task.Combat")
    @patch("src.tasks.onetime.abyss_task.battle_visible")
    def test_dropped_inputs_between_rooms_and_combat_return_are_not_a_clear(self, visible, combat):
        task = self.task
        task._preparation = Mock(side_effect=lambda f: (5, 0) if f == "prep" else None)
        task._room = Mock(side_effect=lambda f: f in ("walking", "fight", "gap"))
        task._buff = Mock(side_effect=lambda f: f == "buff")
        task._approach = Mock()
        task._result = Mock(side_effect=lambda f: (2, "back") if f == "result" else None)
        task._return_to_board = Mock(return_value=2)
        labels = {("walking", 19): "前往调查", ("clear", 602): "QUESTCLEARED", ("clear", 1123): "继续"}
        task._text = Mock(side_effect=lambda f, x, *args: labels.get((f, x), ""))
        visible.side_effect = lambda f: f == "fight"
        combat.return_value.combat_once.side_effect = [True, False, True]
        self.replay(
            (0, "prep"),
            (0.3, "prep"),
            (3, "prep"),
            (6.1, "prep"),
            (7, "loading"),
            (10, "prep"),
            (11, "buff"),
            (12.3, "buff"),
            (13.6, "buff"),
            (15, None),
            (16, "walking"),
            (17, "walking"),
            (18, "fight"),
            (26, "gap"),
            (27, "fight"),
            (28, "unknown"),
            (29, "clear"),
            (29.2, "clear"),
            (30.3, "clear"),
            (32, "clear"),
            (33, "loading"),
            (34, "buff"),
            (36, "walking"),
            (37, "fight"),
            (50, "gap"),
            (51, "result"),
        )
        self.assertEqual(task._fight(5, 0), 2)
        self.assertEqual(
            self.tap.call_args_list,
            [call(1516, 904)] * 3 + [call(960, 1012)] * 3 + [call(1264, 978)] * 3 + [call(960, 1012)],
        )
        self.assertEqual(task._approach.call_count, 3)
        self.assertEqual(combat.return_value.combat_once.call_count, 3)
        task._return_to_board.assert_called_once_with()

    @patch("src.tasks.onetime.abyss_task.Combat")
    def test_defeat_and_unknown_screens_never_retry_the_stage(self, combat):
        task = self.task
        task._preparation = Mock(return_value=None)
        task._result = Mock(side_effect=lambda f: (0, "exit") if f == "defeat" else None)
        task._return_to_board = Mock(return_value=0)
        task._room = task._buff = Mock(return_value=False)
        task._text = Mock(side_effect=lambda f, *args: f)
        self.replay((0, "loading"), (1, "defeat"))
        self.assertEqual(task._fight(4, 2), 0)
        task._return_to_board.assert_called_once_with()
        self.replay((0, None), (1, "unknown"), (101, "unknown"))
        with self.assertRaises(TimeoutError):
            task._fight(4, 2)
        self.tap.assert_not_called()
        combat.return_value.combat_once.assert_not_called()

    def test_return_waits_for_stable_stars_relocates_and_stops_on_board(self):
        task = self.task
        task._on_board = Mock(side_effect=lambda f: f == "board")
        task._result = Mock(side_effect=lambda f: f if isinstance(f, tuple) else None)
        self.replay(
            (0, (1, "animating")),
            (0.2, (2, "animating")),
            (0.5, (3, "animating")),
            (0.9, (3, "first")),
            (1, (3, "cooldown")),
            (1.7, None),
            (2, "unknown"),
            (3, (3, "stale")),
            (3.4, (3, "second")),
            (5, (3, "third")),
            (6, "loading"),
            (7, "board"),
        )
        self.assertEqual(task._return_to_board(), 3)
        self.assertEqual(self.click.call_args_list, [call("first"), call("second"), call("third")])

    def test_walk_releases_on_missing_source_stall_and_cancellation(self):
        task = self.task
        frame = np.zeros((1080, 1920, 3), np.uint8)
        task.send_key_down = Mock(return_value=True)
        task.send_key_up = Mock()
        task._room = Mock(return_value=True)
        task._text = Mock(return_value="前往调查")
        self.replay((0.2, frame), (0.5, frame))
        task._approach(frame)
        self.replay((0.6, None))
        task._approach(frame)
        task._room.side_effect = InterruptedError
        self.replay((0.8, frame))
        with self.assertRaises(InterruptedError):
            task._approach(frame)
        self.assertEqual(task.send_key_up.call_args_list, [call("w")] * 3)
