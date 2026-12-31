import logging
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
from ok import Box, og
from ok.ui.qt.tasks.config_form import ConfigForm
from ok.util.config import Config
from onnxocr.onnx_paddleocr import ONNXPaddleOcr
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication

from src.config import config
from src.data.page import page_commission, page_main
from src.data.weekly import BOSSES, WeeklyQueue
from src.tasks.onetime.commission_weekly_task import HEADER, QUEUE_KEY, CommissionWeeklyTask, Resources
from tools.sync_game_text import weekly_bosses


def make_task():
    executor = Mock(config=config, locale="zh_CN", pause_start=None, text_fix={}, ocr_po_translation=None)
    executor.device_manager.supported_ratio = 16 / 9
    executor.method.width, executor.method.height = 1920, 1080
    executor.blocked_by_pause.return_value = False
    task = CommissionWeeklyTask(executor, SimpleNamespace(tr=str))
    task.config = task.default_config.copy()
    task.send_key = Mock()
    task.click = Mock()
    task.is_loading_screen = Mock(return_value=False)
    return task


class WeeklyQueueTests(unittest.TestCase):
    def test_unpack_groups_difficulties_in_sort_order_and_checks_cost(self):
        game = Mock()
        rows = {i: {"id": i, "sortId": i, "dungeongroup": i // 100, "stamina": "10#3#40"} for i in (201, 102, 101)}
        game.index.return_value = rows
        game.text.side_effect = lambda table, i: str(i // 100)
        self.assertEqual(list(weekly_bosses(game)), [1, 2])
        rows[102]["stamina"] = "10#3#60"
        with self.assertRaises(ValueError):
            weekly_bosses(game)

    def test_default_and_saved_duplicate_positions(self):
        task = make_task()
        self.assertIn([CommissionWeeklyTask.__module__, "CommissionWeeklyTask"], config["onetime_tasks"])
        queue = WeeklyQueue.load(task.config[QUEUE_KEY])
        self.assertEqual(queue.groups, tuple(BOSSES))
        self.assertEqual(queue.current, BOSSES[1])
        dup = WeeklyQueue((1, 2, 1), 2)
        self.assertEqual(dup.move(2, -1), WeeklyQueue((1, 1, 2), 1))
        self.assertEqual(dup.move(0, 0), WeeklyQueue((2, 1), 1))
        self.assertEqual(dup.move(2, 0), WeeklyQueue((1, 2)))
        self.assertEqual(dup.advance(), WeeklyQueue((1, 2, 1)))
        self.assertEqual(WeeklyQueue.load([{}, {"group": 999}, True]), WeeklyQueue(()))

    def test_qt_editor_persists_changes_and_refreshes_after_run(self):
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        task = make_task()
        with tempfile.TemporaryDirectory() as folder, patch.object(og, "app", task._app):
            task.config = Config("weekly", task.default_config, folder=folder)
            form = ConfigForm(task, task.config, task.default_config, task.config_description, task.config_type)
            editor = form.config_widget_by_key[QUEUE_KEY]

            def click(row, col):
                editor.grid.itemAtPosition(row + 2, col).widget().click()

            editor.add_button.click()
            click(3, 0)
            click(3, 2)
            self.assertEqual(editor.queue, WeeklyQueue((1, 2, 1, 3), 2))
            click(1, 4)
            click(1, 3)
            saved = Config("weekly", task.default_config, folder=folder)
            self.assertEqual(WeeklyQueue.load(saved[QUEUE_KEY]), WeeklyQueue((1, 3, 1), 2))
            form.setEnabled(False)
            task.config[QUEUE_KEY] = editor.queue.advance().dump()
            form.setEnabled(True)
            self.assertTrue(editor.grid.itemAtPosition(2, 0).widget().isChecked())
            form.setEnabled(False)
            task.config[QUEUE_KEY] = WeeklyQueue(editor.queue.groups, pending=2).dump()
            form.setEnabled(True)
            click(0, 4)
            self.assertEqual(editor.queue.pending, 2)
            self.assertEqual(len(editor.queue.groups), 3)
            click(0, 0)
            self.assertEqual(WeeklyQueue.load(task.config[QUEUE_KEY]).pending, 0)
            for _ in range(3):
                click(0, 4)
            self.assertEqual(task.config[QUEUE_KEY], [])
            editor.choice.setCurrentIndex(1)
            editor.add_button.click()
            self.assertEqual(editor.queue, WeeklyQueue((2,)))
            self.assertEqual(task.default_config[QUEUE_KEY], WeeklyQueue().dump())
            form.deleteLater()
            app.sendPostedEvents(form, QEvent.Type.DeferredDelete)


class WeeklyOcrTests(unittest.TestCase):
    def test_real_board_team_single_claim_and_results(self):
        task = make_task()
        task.executor.ocr_lib.return_value = ONNXPaddleOcr(
            logger=logging.getLogger(__name__), use_angle_cls=False, use_npu=False, use_openvino=True
        )
        # Mock 会循环引用执行器，测完即释放原生 OCR 实例。
        self.addCleanup(setattr, task.executor.ocr_lib, "return_value", None)
        for width, height in ((1920, 1080), (2560, 1440)):
            with self.subTest(width=width):
                task.executor.method.width, task.executor.method.height = width, height

                def read(name):
                    path = Path(__file__).parent / "fixtures" / "commission" / f"zh_weekly_{name}.webp"
                    image = cv2.imread(str(path))
                    assert image is not None, path
                    return cv2.resize(image, (width, height))

                board, team, chest, result = map(read, ("board", "team", "chest", "result"))
                self.assertTrue(task._label(board, HEADER, "title"))
                before = Resources(2, 163)
                self.assertEqual(task._resources(board), before)
                self.assertIsNone(task._resources(team))
                self.assertTrue(task._label(board, (1344, 195, 1889, 315), "boss_2"))
                for group in BOSSES:
                    self.assertTrue(task._label(board, (31, 866, 1260, 1030), f"boss_{group}"))
                self.assertTrue(task._label(team, HEADER, "solo"))
                self.assertTrue(task._label(team, (210, 171, 880, 284), "boss_2"))
                self.assertTrue(task._cost_matches(team, (197, 667, 840, 808), BOSSES[2]))
                self.assertTrue(task._label(team, (1370, 886, 1790, 990), "start"))
                claimed, button = task._claim(chest, BOSSES[2], before)
                self.assertEqual(claimed, before)
                self.assertAlmostEqual(button.center()[0] * 1920 / width, 1399, delta=4)
                self.assertIsNone(task._claim(chest, BOSSES[2], Resources(1, 163)))
                self.assertIsNone(task._result_button(result, BOSSES[1]))
                back = task._result_button(result, BOSSES[2])
                self.assertIsNotNone(back)
                self.assertAlmostEqual(back.center()[0] * 1920 / width, 1281, delta=4)
                defeat = read("defeat")
                self.assertTrue(task._failed(defeat))
                self.assertFalse(task._failed(result))
                task.next_frame = Mock(side_effect=[defeat, board])
                task._ui_page_appear_in_frame = lambda page, f: page == page_main and f is board
                task._leave()
                task.click.assert_called_once()
                exit_button = task.click.call_args.args[0]
                self.assertAlmostEqual(exit_button.center()[0] * 1920 / width, 738, delta=8)
                task.click.reset_mock()


class WeeklyFlowTests(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.actions = []
        task = self.task = make_task()
        task.active_time = lambda: self.now
        task.is_loading_screen = lambda f: f == "loading"
        task.click = task.send_key = lambda button: self.actions.append((self.now, button))
        task._game_auto_combat_enabled = lambda f: {"fight": False, "reward": False, "auto": True}.get(f)
        task._result_button = lambda f, boss: "return" if f == "result" else None
        task._resources = lambda f: {
            "board": Resources(2, 90),
            "low": Resources(2, 39),
            "empty": Resources(0, 100),
            "paid": Resources(1, 50),
        }.get(f)
        task._label = lambda f, bounds, key: {
            "commission": {"title": "weekly"} if bounds != HEADER else {},
            "other_boss": {"title": True, "boss_1": "card"} if bounds[0] == 31 else {"title": True, "solo": "solo"},
            "board": {"title": True, "boss_1": True, "solo": "solo"},
            "low": {"title": True},
            "empty": {"title": True},
            "paid": {"title": True},
            "wrong": {"solo": True, "boss_2": True},
            "team": {"solo": True, "boss_1": True, "start": True},
        }.get(f, {}).get(key)
        task._ui_page_appear_in_frame = lambda p, f: (p, f) in ((page_main, "main"), (page_commission, "commission"))
        task._boxes = Mock(return_value=[])
        task._read_power = Mock(return_value=90)
        task._cost_matches = Mock(return_value=True)
        task.find_button = Mock(return_value="start")
        task.ocr = lambda frame, box: [Box(0, 0, 1, 1, name="打开宝箱" if frame == "reward" else "")]
        task._claim = lambda f, boss, before: {
            "chest": (Resources(2, 90), "claim"),
            "changed": (Resources(2, 50), "claim"),
        }.get(f)

    def frames(self, *timed_frames):
        def stream():
            for self.now, frame in timed_frames:
                yield frame
            self.fail("目标已达仍取帧")

        self.task.next_frame = Mock(side_effect=stream())

    def test_entry_retries_only_on_confirmed_source_until_in_dungeon(self):
        self.frames(
            (1, "main"),
            (1.2, "main"),
            (3, "main"),
            (5, "main"),
            (7, None),
            (8, "unknown"),
            (9, "commission"),
            (11, "commission"),
            (13, "board"),
            (14, "board"),
            (16, "board"),
            (17, "board"),
            (19, "wrong"),
            (21, "team"),
            (22, "team"),
            (24, "team"),
            (25, "loading"),
            (27, "unknown"),
            (29, "fight"),
        )
        self.assertEqual(self.task._enter(BOSSES[1]), Resources(2, 90))
        self.assertEqual(
            self.actions,
            [
                (1, "f4"),
                (3, "f4"),
                (5, "f4"),
                (9, "weekly"),
                (11, "weekly"),
                (14, "solo"),
                (17, "solo"),
                (21, "start"),
                (24, "start"),
            ],
        )

    def test_card_selection_requires_the_right_detail_after_retries(self):
        resources = self.task._resources
        self.task._resources = lambda f: resources("board" if f == "other_boss" else f)
        self.frames(
            (1, "other_boss"),
            (2, "other_boss"),
            (4, "other_boss"),
            (5, "other_boss"),
            (7, "unknown"),
            (8, "board"),
            (9, "board"),
            (11, "team"),
            (12, "fight"),
        )
        self.assertEqual(self.task._enter(BOSSES[1]), Resources(2, 90))
        self.assertEqual(self.actions, [(2, "card"), (5, "card"), (9, "solo"), (11, "start")])

    def test_no_start_when_attempts_or_stamina_exhausted(self):
        for screen in ("empty", "low"):
            self.now = 0
            self.frames((1, "board"), (2, "unknown"), (4, screen), (4.5, screen), (6, "main"))
            self.task.run()
            self.assertEqual(self.actions, [])
            self.assertEqual(self.task.config, self.task.default_config)

    def test_retry_claim_and_return_advance_exactly_once(self):
        self.frames(
            (1, "reward"),
            (1.1, "reward"),
            (3, "reward"),
            (5, "auto"),
            (7, "reward"),
            (8, "chest"),
            (9, "chest"),
            (11, "chest"),
            (13, "chest"),
            (14, "loading"),
            (16, "chest"),
            (18, "result"),
            (20, "result"),
            (21, "loading"),
            (22, "paid"),
        )
        self.assertEqual(self.task._settle(WeeklyQueue(), Resources(2, 90)), WeeklyQueue(cursor=1))
        self.assertEqual(
            self.actions,
            [(1, "f1"), (3, "f1"), (8, "claim"), (11, "claim"), (13, "claim"), (18, "return"), (20, "return")],
        )
        self.assertEqual(WeeklyQueue.load(self.task.config[QUEUE_KEY]), WeeklyQueue(cursor=1))

    def test_game_auto_claim_can_skip_the_chest_and_wrap_the_queue(self):
        self.frames((1, "reward"), (2, "loading"), (3, "result"), (6, "paid"))
        self.assertEqual(self.task._settle(WeeklyQueue(cursor=2), Resources(2, 90)), WeeklyQueue())
        self.assertEqual(self.actions, [(1, "f1"), (3, "return")])
        self.assertEqual(WeeklyQueue.load(self.task.config[QUEUE_KEY]), WeeklyQueue())

    def test_reward_is_saved_even_if_return_to_board_times_out(self):
        self.frames((1, "chest"), (3, "result"), (4, "chest"), (7, "board"), (181, "unknown"))
        with self.assertRaises(TimeoutError):
            self.task._settle(WeeklyQueue(), Resources(2, 90))
        self.assertEqual(self.actions, [(1, "claim"), (3, "return")])
        self.assertEqual(WeeklyQueue.load(self.task.config[QUEUE_KEY]), WeeklyQueue(cursor=1))

    def test_auto_claim_interrupted_after_toggle_needs_review(self):
        self.frames((1, "reward"), (5, "auto"), (181, "unknown"))
        with self.assertRaises(TimeoutError):
            self.task._settle(WeeklyQueue(), Resources(2, 90))
        self.assertEqual(WeeklyQueue.load(self.task.config[QUEUE_KEY]), WeeklyQueue(pending=2))
        self.task.run()
        self.assertEqual(self.actions, [(1, "f1")])

    def test_defeat_only_retries_exit_on_the_failure_page(self):
        self.task._failed = lambda f: f == "defeat"
        self.task._boxes = lambda f, bounds: [Box(0, 0, 1, 1, name="退出挑战")] if f == "defeat" else []
        self.task.click = lambda b: self.actions.append((self.now, b.name))
        auto = Mock()
        self.task.get_task_by_class = Mock(return_value=auto)
        self.frames(
            (1, "unknown"),
            (2, "defeat"),
            (3, "defeat"),
            (3.1, "defeat"),
            (5, "defeat"),
            (7, "defeat"),
            (8, "loading"),
            (10, "unknown"),
            (12, "board"),
            (14, "main"),
        )
        with patch("src.tasks.onetime.commission_weekly_task.Combat") as combat:
            self.assertFalse(self.task._fight_commission(failed=self.task._failed))
            combat.assert_called_once_with(self.task, auto_lock_by_default=True, flash_settings=auto._flash_settings)
        self.task._leave()
        self.assertEqual(self.actions, [(3, "退出挑战"), (5, "退出挑战"), (7, "退出挑战"), (12, "esc")])

    def test_ambiguous_payment_never_resubmits_or_replays_on_restart(self):
        for changed in ("unknown", "changed", "loading"):
            with self.subTest(changed=changed):
                self.now = 0
                self.actions.clear()
                self.frames((1, "chest"), (2, changed), (4, "chest"), (181, "unknown"))
                with self.assertRaises(TimeoutError):
                    self.task._settle(WeeklyQueue(), Resources(2, 90))
                self.assertEqual(WeeklyQueue.load(self.task.config[QUEUE_KEY]), WeeklyQueue(pending=2))
                self.task.run()
                self.assertEqual(self.actions, [(1, "claim")])

    def test_failed_boss_stops_run_and_is_first_on_restart(self):
        task = self.task
        task._enter = Mock(return_value=Resources(2, 90))
        task._fight_commission = Mock(side_effect=[True, False, False])
        task._leave = Mock()
        self.frames((1, "chest"), (3, "result"), (6, "paid"))
        task.run()
        self.assertEqual(WeeklyQueue.load(task.config[QUEUE_KEY]), WeeklyQueue(cursor=1))
        task.run()
        self.assertEqual([c.args[0].group for c in task._enter.call_args_list], [1, 2, 2])
        self.assertEqual(task._leave.call_count, 2)
