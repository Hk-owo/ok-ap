import logging
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import cv2
import numpy as np
from ok import Box, og
from ok.ui.qt.tasks.config_form import ConfigForm
from ok.util.config import Config
from onnxocr.onnx_paddleocr import ONNXPaddleOcr
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication

from src.account.context import AccountScope
from src.combat import CharDeadException
from src.config import config
from src.data.crisis_raid import LEVELS, RAIDS, RaidPlan, choices
from src.image.crisis_raid import difficulty_rows
from src.tasks.crisis_navigation import Marker, RaidNavigator, read_marker
from src.tasks.onetime.crisis_raid_score_task import CrisisRaidScoreTask
from src.tasks.onetime.crisis_raid_task import BOARD_KEYS, BOARD_TITLE, PLAN_KEY, CrisisRaidTask, KeyStock
from tools.sync_game_text import crisis_raids

SURPRISE, REGULAR = RAIDS[20601], RAIDS[10601]
FIXTURES = Path(__file__).parent / "fixtures" / "commission"


def make_task(task_type=CrisisRaidTask):
    executor = Mock(config=config, locale="zh_CN", pause_start=None, text_fix={}, ocr_po_translation=None)
    executor.device_manager.supported_ratio = 16 / 9
    executor.method.width, executor.method.height = 1920, 1080
    executor.blocked_by_pause.return_value = False
    task = task_type(executor, SimpleNamespace(tr=str))
    task.config = task.default_config.copy()
    task.send_key = Mock()
    task.click = Mock()
    task.is_loading_screen = Mock(return_value=False)
    return task


class RaidPlanTests(unittest.TestCase):
    def test_catalog_and_validation(self):
        self.assertIn([CrisisRaidTask.__module__, "CrisisRaidTask"], config["onetime_tasks"])
        self.assertEqual(list(LEVELS.values()), [20, 30, 50, 60, 70, 80])
        self.assertEqual([len(choices(i, False)) for i in LEVELS], [2, 2, 5, 5, 10, 10])
        self.assertEqual([len(choices(i, True)) for i in LEVELS], [2] * 6)
        self.assertEqual({r.map_id for r in RAIDS.values() if r.checkpoints > 1}, {620, 630, 637, 6902})
        for d in LEVELS:
            plan = RaidPlan.default(d)
            self.assertEqual(RaidPlan.load(plan.dump()), plan)
        self.assertEqual(RAIDS[10402].name, RAIDS[30501].name)
        for invalid in (
            [],
            [{}],
            RaidPlan(6, 30501, 10601).dump(),
            RaidPlan(6, 10601, 20601).dump(),
            [{"difficulty": 6, "surprise": 20601, "regular": 10601, "other": 1}],
            [{"difficulty": 6, "surprise": 20601, "regular": 10101, "pending": 10101, "before": 3}],
            RaidPlan(True, 20101, 10101).dump(),
        ):
            with self.assertRaises(ValueError):
                RaidPlan.load(invalid)

    def test_legacy_reward_fields_are_ignored_and_never_saved_with_the_selection(self):
        selection = {"difficulty": 6, "surprise": 30601, "regular": 10603}
        for legacy in (
            {"pending": 10603, "before": 8},
            {"pending": 0, "before": 0},
            {"pending": 10101},
            {"before": None},
        ):
            with self.subTest(legacy=legacy):
                saved = [{**selection, **legacy}]
                self.assertEqual(RaidPlan.load(saved).dump(), [selection])
                self.assertEqual(saved, [{**selection, **legacy}])

    def test_extractor_joins_stages_and_chests_by_dungeon_id(self):
        game = Mock()
        rows = {
            "dungeon_crisiscrusade_info": {1: {"difficulty": 1}},
            "dungeon_crisiscrusade": {
                i: {
                    "id": i,
                    "difftype": i,
                    "difficulty": 1,
                    "level": 20,
                    "dungeonId": i + 100,
                    "stamina": f"{410 + i}|1",
                    "sortId": i,
                }
                for i in (1, 2)
            },
            "stamina_chest_drop": {
                i: {"worldFilter": f"4|{100 + i}", "need": f"10#{410 + i}#1", "worldmapcityid": 620} for i in (2, 1)
            },
            "worldmap_620": {1: {"spawnerId": 6021401}, 2: {"spawnerId": 50023}},
        }
        game.index.side_effect = rows.__getitem__
        game.text.side_effect = lambda table, i, *a: "20" if a else f" {i} "
        raids = crisis_raids(game)
        self.assertEqual(list(raids), [2, 1])
        self.assertTrue(raids[2]["surprise"])
        self.assertEqual(raids[1]["name"], "1")
        self.assertEqual(raids[1]["checkpoints"], 1)
        rows["stamina_chest_drop"][1]["need"] = "10#412#1"
        with self.assertRaises(ValueError):
            crisis_raids(game)
        del rows["dungeon_crisiscrusade"][1]
        with self.assertRaises(ValueError):
            crisis_raids(game)

    def test_qt_level_change_replaces_both_lists_and_saves_one_valid_plan(self):
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        task = make_task()
        with tempfile.TemporaryDirectory() as folder, patch.object(og, "app", task._app):
            task.config = Config("raid", task.default_config, folder=folder)
            form = ConfigForm(task, task.config, task.default_config, task.config_description, task.config_type)
            editor = form.config_widget_by_key[PLAN_KEY]
            saved = []
            editor.value_changed.connect(lambda value: saved.append(RaidPlan.load(value)))
            for d in LEVELS:
                editor.difficulty.setCurrentIndex(d - 1)
                for combo, surprise in ((editor.surprise, True), (editor.regular, False)):
                    self.assertEqual(
                        [combo.itemData(i) for i in range(combo.count())], [r.id for r in choices(d, surprise)]
                    )
                self.assertEqual(saved[-1], RaidPlan.default(d))
            self.assertEqual(len(saved), 6)
            editor.surprise.setCurrentIndex(1)
            editor.regular.setCurrentIndex(3)
            plan = RaidPlan(6, 30601, 10604)
            self.assertEqual(RaidPlan.load(Config("raid", task.default_config, folder=folder)[PLAN_KEY]), plan)
            form.setEnabled(False)
            task.config[PLAN_KEY] = [{**plan.dump()[0], "pending": 10604, "before": 9}]
            form.setEnabled(True)
            self.assertTrue(all(c.isEnabled() for c in (editor.difficulty, editor.surprise, editor.regular)))
            self.assertFalse(editor.warning.text())
            self.assertFalse(hasattr(editor, "review"))
            editor.regular.setCurrentIndex(2)
            self.assertEqual(task.config[PLAN_KEY], RaidPlan(6, 30601, 10603).dump())
            form.deleteLater()
            app.sendPostedEvents(form, QEvent.Type.DeferredDelete)


def screenshot(name, width=1920):
    path = FIXTURES / f"raid_{name}.webp"
    image = cv2.imread(str(path))
    assert image is not None, path
    return image if width == 1920 else cv2.resize(image, (width, width * 9 // 16))


def score_board(suffix, width=1920):
    crop = screenshot(f"score_{suffix}")
    frame = np.full((1080, 1920, 3), 255, dtype=np.uint8)
    frame[160 : 160 + crop.shape[0], 190:870] = crop
    return cv2.resize(frame, (width, width * 9 // 16))


class RaidScreenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ocr = ONNXPaddleOcr(
            logger=logging.getLogger(__name__), use_angle_cls=False, use_npu=False, use_openvino=True
        )

    def setUp(self):
        self.task = make_task()
        self.task.executor.ocr_lib.return_value = self.ocr

    def test_phase_reads_heading_and_objective_together(self):
        heading = Box(32, 86, 120, 23, name="挑战目标＋")
        objective = Box(32, 124, 160, 24, name="击败当前敌人 0/1")
        self.task.ocr = Mock(side_effect=[[heading, objective], [objective]])
        self.assertEqual(self.task._phase("battle"), "fight")
        self.assertIsNone(self.task._phase("other"))
        self.assertEqual([c.kwargs["frame"] for c in self.task.ocr.call_args_list], ["battle", "other"])

    def test_difficulty_rows_resolve_first_roman_numeral_on_resized_screens(self):
        for width in (1280, 1600, 1920, 2560):
            with self.subTest(width=width):
                self.assertEqual(list(difficulty_rows(screenshot("levels_2", width))), [2, 3, 4, 5, 6])
                self.assertEqual(list(difficulty_rows(screenshot("levels_4", width))), [1, 2, 3, 4, 5])

    def test_board_with_two_one_or_no_surprises(self):
        task = self.task
        board = screenshot("vi")
        self.assertTrue(task._board_open(board))
        self.assertEqual(task._board_level(board), 6)
        self.assertEqual(task._keys(board, BOARD_KEYS), KeyStock(5, 9))
        self.assertEqual(task._list_target(board, SURPRISE), (206, False, None))
        self.assertEqual(task._list_target(board, RAIDS[30601]), (278, False, None))
        self.assertEqual(task._list_target(board, REGULAR), (782, False, None))
        self.assertEqual(task._list_target(board, RAIDS[10603]), (None, False, False))
        task.click_relative = Mock()
        task._change_level(board, 3)
        self.assertAlmostEqual(task.click_relative.call_args.args[0], 0.05)
        board = screenshot("cleared")
        self.assertEqual(task._list_target(board, SURPRISE), (None, True, None))
        self.assertEqual(task._list_target(board, RAIDS[30601]), (206, False, None))
        self.assertEqual(task._list_target(board, REGULAR), (710, False, None))
        first = screenshot("i")
        self.assertEqual(task._board_level(first), 1)
        self.assertEqual(task._list_target(first, RAIDS[20101]), (None, True, None))
        task.long_press_drag = Mock()
        task._change_level(first, 6)
        task.long_press_drag.assert_called_once()

    def test_board_title_excludes_score_and_surprise_countdown(self):
        task = self.task
        for width in (1280, 1600, 1920, 2560):
            task.executor.method.width, task.executor.method.height = width, width * 9 // 16
            with self.subTest(width=width):
                board = screenshot("cleared", width)
                self.assertTrue(task._has_name(board, BOARD_TITLE, REGULAR))
                self.assertFalse(task._has_name(board, BOARD_TITLE, SURPRISE))
                self.assertTrue(task._has_name(screenshot("vi", width), BOARD_TITLE, SURPRISE))

    def test_score_page_reads_current_order_by_name_and_difficulty(self):
        task = make_task(CrisisRaidScoreTask)
        task.executor.ocr_lib.return_value = self.ocr
        cases = [
            (2, "ii", [10202, 10201]),
            (5, "v", [10502, 10505, 10506, 10501, 10503, 10507, 10508, 10509, 10510, 10504]),
            (6, "vi", [30601, 10605, 10607, 10608, 10610, 10606, 10601, 10602, 10604, 10609, 10603]),
        ]
        for width in (1280, 1600, 1920, 2560):
            task.executor.method.width, task.executor.method.height = width, width * 9 // 16
            for level, label, expected in cases:
                with self.subTest(width=width, level=level):
                    at_top, grades = task._score_page(score_board(label, width), level)
                    self.assertTrue(at_top)
                    self.assertEqual([r.id for r in grades], expected)
        self.assertIsNone(task._score_page(score_board("ii", 2560), 1))

    def test_unreadable_surprise_row_cannot_prove_absence(self):
        task = self.task
        board = screenshot("vi")
        read = task.ocr_batch

        def blocked_first_row(*args, **kwargs):
            return [None, *read(*args, **kwargs)[1:]]

        task.ocr_batch = blocked_first_row
        self.assertEqual(task._list_target(board, SURPRISE), (None, False, None))

    def test_misread_slash_is_repaired_but_missing_or_swapped_key_pools_are_unknown(self):
        task = self.task

        def read(left, right):
            task._boxes = Mock(return_value=[Box(270, 5, 85, 20, name=right), Box(98, 5, 85, 20, name=left)])
            return task._keys(None, BOARD_KEYS)

        self.assertEqual(read("4／5", "8l10"), KeyStock(4, 8))
        self.assertEqual(read("0/5", "0/10"), KeyStock(0, 0))
        self.assertIsNone(read("4/5", "8"))
        self.assertIsNone(read("8/10", "4/5"))

    def test_prepare_and_claim_validate_name_currency_amount_and_both_balances(self):
        task = self.task
        regular = KeyStock(4, 9)
        team = screenshot("team")
        self.assertTrue(task._team_ready(team, REGULAR, regular))
        self.assertFalse(task._team_ready(team, RAIDS[10602], regular))
        self.assertFalse(task._team_ready(team, REGULAR, KeyStock(4, 8)))
        options = screenshot("options")
        button, submit = task._claim(options, SURPRISE, KeyStock(5, 9))
        self.assertFalse(submit)
        self.assertIn("3", button.name)
        self.assertIsNone(task._claim(options, REGULAR, KeyStock(5, 9)))
        claim = screenshot("claim")
        selector, submit = task._claim(claim, REGULAR, regular)
        self.assertFalse(submit)
        self.assertIn("1", selector.name)
        self.assertIsNone(task._claim(claim, SURPRISE, regular))
        self.assertIsNone(task._claim(claim, REGULAR, KeyStock(4, 8)))
        self.assertIsNone(task._claim(claim, replace(REGULAR, cost=5), regular))
        self.assertTrue(task._result(screenshot("mvp"), SURPRISE))
        result = screenshot("result")
        self.assertIsNone(task._result(result, REGULAR))
        with patch.object(task, "_text", wraps=task._text) as read:
            self.assertEqual(task._result(result, SURPRISE).name, "返回")
            read.assert_called_once_with(result, (1320, 172, 1886, 257))

    def test_claim_uses_only_the_selected_raids_keys(self):
        task = self.task
        options = screenshot("options")
        for stock, cost in ((KeyStock(2, 9), 1), (KeyStock(5, 9), 2)):
            with self.subTest(stock=stock, cost=cost), patch.object(task, "_keys", return_value=stock):
                button, submit = task._claim(options, replace(SURPRISE, cost=cost), stock)
                self.assertFalse(submit)
                self.assertIn("2", button.name)
        stock = KeyStock(4, 1)
        with patch.object(task, "_keys", return_value=stock):
            self.assertTrue(task._claim(screenshot("claim"), REGULAR, stock)[1])

    def test_regular_claim_at_three_waits_for_the_displayed_cost(self):
        task = self.task
        stock = KeyStock(4, 9)
        frame = screenshot("claim")
        # 用每日委托同款弹窗的 3 倍选择框和消耗 30 的首位模拟切换过程。
        triple = cv2.imread(str(FIXTURES / "zh_chest_default.png"))
        cost = cv2.imread(str(FIXTURES / "zh_chest_selected.png"))
        assert triple is not None and cost is not None
        frame[390:427, 1150:1350] = triple[390:427, 1150:1350]
        self.assertIsNone(task._claim(frame, REGULAR, stock))
        frame[390:427, 987:1000] = frame[390:427, 982:995].copy()
        frame[390:427, 973:987] = cost[390:427, 973:987]
        self.assertTrue(task._claim(frame, REGULAR, stock)[1])
        self.assertIsNone(task._claim(frame, SURPRISE, stock))

    def test_exit_recognizes_only_raid_and_confirmed_quit_dialog(self):
        task = self.task
        self.assertFalse(task._abort_stage(screenshot("claim")))
        self.assertTrue(task._abort_stage(screenshot("behind")))
        task.send_key.assert_called_once_with("esc")
        self.assertTrue(task._abort_stage(screenshot("quit")))
        self.assertEqual(task.click.call_args.args[0].name, "确认")

    def test_investigation_distance_next_to_tab_prompt(self):
        task = self.task
        source = np.zeros((1080, 1920, 3), dtype=np.uint8)
        source[388:502, 270:452] = screenshot("marker_tab")
        for width in (1280, 1600, 1920, 2560):
            with self.subTest(width=width):
                task.executor.method.width, task.executor.method.height = width, width * 9 // 16
                frame = cv2.resize(source, (width, width * 9 // 16))
                marker = read_marker(task, frame)
                assert marker is not None
                self.assertEqual(marker.distance, 57)
                self.assertAlmostEqual(marker.x, 365, delta=2)

    def test_direction_marker_against_sky_beam_and_chest(self):
        task = self.task
        for width in (1280, 1600, 1920, 2560):
            task.executor.method.width, task.executor.method.height = width, width * 9 // 16
            with self.subTest(width=width):
                for name, x, y, meters in (("behind", 1375, 803, 59), ("beam", 909, 475, 10), ("chest", 958, 657, 1)):
                    frame = screenshot(name, width)
                    chest = name == "chest"
                    self.assertEqual(task._phase(frame), "reward" if chest else "travel")
                    marker = read_marker(task, frame, chest=chest)
                    assert marker is not None, name
                    self.assertEqual(marker.distance, meters)
                    self.assertAlmostEqual(marker.x, x, delta=3)
                    self.assertAlmostEqual(marker.y, y, delta=3)
                fight = screenshot("boss", width)
                self.assertEqual(task._phase(fight), "fight")
                self.assertIsNone(read_marker(task, fight))
                self.assertEqual(task._phase(screenshot("waves", width)), "fight")


def sequence(task, *frames, interval=1.5):
    """只把脚本中声明的帧交给真实状态机。耗尽时模拟 self.loop 的超时。"""
    task.active_time = Mock(return_value=0.0)

    def loop(*args, raise_if_time_out=True, **kwargs):
        for i, frame in enumerate(frames):
            task.active_time.return_value = i * interval
            yield frame
        if raise_if_time_out:
            raise TimeoutError

    task.loop = loop


class RaidInteractionTests(unittest.TestCase):
    def setUp(self):
        self.task = task = make_task()
        self.before = KeyStock(1, 2)
        task._board_open = lambda f: f in ("board", "selected", "absent", "empty")
        task._board_level = lambda f: 6
        task._keys = lambda f, b: self.before if f != "empty" else KeyStock(0, 2)
        task._has_name = lambda f, b, r: f == "selected"
        task._label = lambda f, b, k, **kw: "solo" if f == "selected" and k == "solo" else None
        task._team_ready = lambda f, r, s: "enter" if f == "team" and s == self.before else None
        task._open_menu = Mock(return_value=False)
        task._list_target = lambda f, r: (None, True, None) if f == "absent" else (206, False, None)
        task.click_relative = Mock()
        task._phase = lambda f: "travel" if f in ("travel", "auto", "enabled") else None
        task._failed = lambda f: f == "failure"
        task._game_auto_combat_enabled = lambda f: {"auto": False, "enabled": True}.get(f)
        task._claim = lambda f, r, s: {
            "selector": ("open", False),
            "options": ("choose", False),
            "claim": ("pay", True),
        }.get(f)
        task._result = lambda f, r: "exit" if f == "result" else None
        task.is_loading_screen = lambda f: f == "loading"
        task.sleep = Mock()

    def test_two_frames_and_swallowed_clicks_before_entry(self):
        task = self.task
        sequence(
            task, "board", None, "loading", "board", "unknown", *["board"] * 6, *["selected"] * 6, "unknown", "team"
        )
        self.assertEqual(task._prepare(SURPRISE), self.before)
        self.assertEqual(task.click_relative.call_args_list, [call(0.23, 206 / 1080, down_time=0.07)] * 3)
        self.assertEqual(task.click.call_args_list, [call("solo")] * 3)
        task.click.reset_mock()
        sequence(task, "unknown", *["team"] * 5, "loading", "team", "travel")
        task._start(SURPRISE, self.before)
        self.assertEqual(task.click.call_args_list, [call("enter")] * 3)

    def test_absence_or_exhaustion_requires_confirmed_state(self):
        for reason in ("absent", "empty"):
            sequence(self.task, reason, None, reason, "unknown", reason, reason)
            self.assertIsNone(self.task._prepare(SURPRISE))
        self.task.click.assert_not_called()
        self.task.click_relative.assert_not_called()
        sequence(self.task, "unknown", "unknown", "team")
        with self.assertRaises(TimeoutError):
            self.task._prepare(SURPRISE)

    def test_recheck_level_and_list_after_delayed_scroll_before_selecting(self):
        t = self.task
        t._board_open = lambda f: f in {"wrong", "top", "scrolled", "selected"}
        t._board_level = lambda f: 3 if f == "wrong" else 6
        t._change_level = Mock()
        t.long_press_drag = Mock()
        t._list_target = lambda f, r: (None, False, False) if f == "top" else (892, False, None)
        sequence(
            t,
            "wrong",
            "loading",
            *["wrong"] * 6,
            "unknown",
            *["top"] * 6,
            "unknown",
            "scrolled",
            None,
            "scrolled",
            "scrolled",
            "selected",
            "selected",
            "team",
        )
        self.assertEqual(t._prepare(REGULAR), self.before)
        self.assertEqual(t._change_level.call_args_list, [call("wrong", 6)] * 3)
        self.assertEqual(
            t.long_press_drag.call_args_list, [call((0.32, 0.65), (0.32, 0.34), hold=0.12, duration=0.4)] * 3
        )
        t.click_relative.assert_called_once_with(0.23, 892 / 1080, down_time=0.07)
        t.click.assert_called_once_with("solo")

    def test_retries_auto_multiplier_and_claim_until_return_to_board(self):
        t = self.task
        sequence(
            t,
            "bad",
            "auto",
            "auto",
            "auto",
            "enabled",
            "enabled",
            *["selector"] * 3,
            None,
            *["options"] * 3,
            "unknown",
            "claim",
            "claim",
            "claim",
            "claim",
            "claim",
            "result",
            "claim",
            "result",
            "result",
            "loading",
            "board",
        )
        self.assertTrue(t._settle(SURPRISE, KeyStock(5, 2)))
        self.assertEqual(t.send_key.call_args_list, [call("f1")] * 3)
        self.assertEqual(
            t.click.call_args_list, [call("open")] * 3 + [call("choose")] * 3 + [call("pay")] * 3 + [call("exit")] * 2
        )

    def test_unknown_after_claim_or_changed_cost_never_repeats_submission(self):
        for change in ("loading", "unknown", "options"):
            with self.subTest(change=change):
                task = self.task
                task.click.reset_mock()
                sequence(task, "claim", change, "claim", "claim", "unknown")
                with self.assertRaisesRegex(TimeoutError, "返回讨伐列表超时"):
                    task._settle(SURPRISE, self.before)
                task.click.assert_called_once_with("pay")
        sequence(self.task, "failure")
        self.assertFalse(self.task._settle(SURPRISE, self.before))

    def test_auto_battle_and_hidden_hud_are_paced_until_a_new_frame_shows_failure(self):
        task = self.task
        task._phase = Mock(side_effect=lambda f: "fight" if f in ("auto", "enabled") else None)
        task._failed = Mock(wraps=task._failed)
        sequence(
            task,
            "auto",
            *["auto"] * 4,
            *["enabled"] * 8,
            "unknown",
            None,
            "loading",
            *["enabled"] * 8,
            "failure",
            interval=0.125,
        )
        self.assertFalse(task._settle(SURPRISE, self.before))
        task.send_key.assert_called_once_with("f1")
        task.click.assert_not_called()
        self.assertEqual(
            task._failed.call_args_list,
            [call("auto"), call("auto"), call("enabled"), call("unknown"), call("enabled"), call("failure")],
        )
        self.assertEqual(task._phase.call_count, 5)

    def test_auto_polling_does_not_delay_the_first_frame_after_claim(self):
        task = self.task
        task._result = Mock(wraps=task._result)
        task._claim = Mock(wraps=task._claim)
        sequence(task, *["enabled"] * 8, "claim", "unknown", *["claim"] * 15, "result", "board", interval=0.125)
        self.assertTrue(task._settle(SURPRISE, self.before))
        self.assertEqual([c.args[0] for c in task._claim.call_args_list], ["claim", "unknown"])
        self.assertEqual(task._result.call_count, 6)
        self.assertEqual(task.click.call_args_list, [call("pay"), call("exit")])
        task.send_key.assert_not_called()

    def test_unknown_frames_do_not_repeat_the_phase_ocr(self):
        task = self.task
        task._game_auto_combat_enabled = Mock(return_value=True)
        task._phase = Mock(return_value=None)
        task._failed = Mock(wraps=task._failed)
        sequence(task, *["unknown"] * 32, "board", interval=0.0625)
        self.assertTrue(task._settle(SURPRISE, self.before))
        self.assertEqual(task._failed.call_count, 5)
        self.assertEqual(task._phase.call_count, 4)
        task.send_key.assert_not_called()
        task.click.assert_not_called()

    def test_route_samples_new_frames_while_stage_is_unknown(self):
        task = self.task
        task.get_task_by_class = Mock(return_value=None)
        task._phase = Mock(wraps=task._phase)
        sequence(task, *["unknown"] * 16, "auto", interval=0.0625)
        with patch("src.tasks.onetime.crisis_raid_task.Combat"):
            self.assertTrue(task._route(SURPRISE))
        self.assertEqual(task._phase.call_args_list, [call("unknown")] * 4 + [call("auto")])

    def test_return_to_board_ends_settlement_without_checking_balances_or_starting_auto(self):
        task = self.task
        task._game_auto_combat_enabled = Mock(return_value=False)
        task._keys = Mock()
        sequence(task, "board")
        self.assertTrue(task._settle(SURPRISE, self.before))
        task._keys.assert_not_called()
        task.click.assert_not_called()
        task.send_key.assert_not_called()

    def test_failure_overlay_takes_priority_over_auto_button(self):
        task = self.task
        task._game_auto_combat_enabled = Mock(return_value=False)
        task._phase = Mock(return_value="fight")
        task.get_task_by_class = Mock(return_value=None)
        with patch("src.tasks.onetime.crisis_raid_task.Combat") as combat:
            sequence(task, "failure")
            self.assertFalse(task._route(SURPRISE))
            combat.return_value.combat_once.assert_not_called()
        sequence(task, "failure")
        self.assertFalse(task._settle(SURPRISE, self.before))
        task.send_key.assert_not_called()
        task.click.assert_not_called()

    def test_defeat_retries_only_exit_then_closes_raid_board(self):
        t = self.task
        t._ui_page_appear_in_frame = lambda page, f: f == "home"
        t._on_commission = lambda f: False
        exit_button = Box(620, 780, 210, 58, name="退出副本")
        t._boxes = lambda f, bounds: [exit_button] if f == "failure" else []
        sequence(t, "failure", "failure", "unknown", "failure", "loading", "board", "board", "home")
        t._leave()
        self.assertEqual(t.click.call_args_list, [call(exit_button)] * 3)
        self.assertEqual(t.send_key.call_args_list, [call("esc")] * 2)

    def test_no_blind_navigation_on_missing_marker_and_clean_release_on_cancel(self):
        task = self.task
        task.move_keys = Mock()
        task.active_and_send_mouse_delta = Mock()
        task.active_time = Mock(return_value=0)
        nav = RaidNavigator(task, 620, 3)
        with patch("src.tasks.crisis_navigation.read_marker", return_value=None):
            nav.step("unknown")
            task.active_time.return_value = 46
            with self.assertRaises(TimeoutError):
                nav.step("unknown")
        task.move_keys.assert_not_called()
        task.active_and_send_mouse_delta.assert_not_called()
        task.send_key_down = Mock(side_effect=[True, False])
        task.send_key_up = Mock()
        nav._jump("wd")
        task.send_key_up.assert_called_once_with("w")
        task.send_key.assert_not_called()
        task.send_key_down = Mock(return_value=True)
        task.send_key.side_effect = InterruptedError
        with self.assertRaises(InterruptedError):
            nav._jump("wd")
        self.assertEqual(task.send_key_up.call_args_list[-2:], [call("d"), call("w")])

    def test_stopping_during_jump_still_releases_both_keys_on_original_device(self):
        t = self.task
        cancelled = False

        def reset_scene(check_enabled=True):
            if cancelled and check_enabled:
                raise InterruptedError

        def cancel(*args, **kwargs):
            nonlocal cancelled
            cancelled = True
            raise InterruptedError

        t.executor.reset_scene.side_effect = reset_scene
        t.send_key.side_effect = cancel
        with self.assertRaises(InterruptedError):
            RaidNavigator(t, 620, 3)._jump("wd")
        self.assertEqual(t.executor.interaction.send_key_up.call_args_list, [call("d"), call("w")])

    def test_route_selects_map_and_retries_only_matching_interaction_prompt(self):
        t = self.task
        t._phase = lambda f: f if f in {"fight", "travel", "reward"} else "reward" if f == "prompt" else None
        t._label = lambda f, b, k, **kw: f if (f, k) in {("prompt", "interact"), ("box", "chest")} else None
        t.get_task_by_class = Mock(return_value=None)
        sequence(
            t,
            None,
            "unknown",
            "travel",
            "travel",
            "fight",
            "fight",
            "loading",
            "travel",
            "fight",
            "travel",
            "fight",
            "reward",
            "prompt",
            "prompt",
            "unknown",
            "prompt",
            "box",
        )
        with (
            patch("src.tasks.onetime.crisis_raid_task.Combat") as combat,
            patch("src.tasks.onetime.crisis_raid_task.RaidNavigator") as nav,
        ):
            nav.side_effect = lambda *args, chest=False: Mock(chest=chest)
            self.assertTrue(t._route(REGULAR))
        self.assertEqual(combat.return_value.combat_once.call_count, 4)
        self.assertEqual(
            nav.call_args_list, [call(t, 620, i, chest=False) for i in range(1, 4)] + [call(t, 620, 3, chest=True)]
        )
        t.send_key.assert_not_called()
        sequence(t, "prompt", "prompt", "unknown", "prompt", "claim", "loading", "empty", "empty")
        self.assertTrue(t._settle(SURPRISE, self.before))
        self.assertEqual(t.send_key.call_args_list, [call("f")] * 3)
        t.click.assert_called_once_with("pay")

    def test_wave_counter_before_investigation_and_no_walking_during_later_waves(self):
        for raid in (RAIDS[10608], RAIDS[10610]):
            with self.subTest(map_id=raid.map_id):
                t = self.task
                t.get_task_by_class = Mock(return_value=None)
                t.move_keys = Mock()
                t._phase = lambda f: "reward" if f == "prompt" else "fight"
                t._chest_prompt = lambda f: f == "prompt"
                sequence(t, "entry", "entry", "loading", "first", "second", "prompt")
                with (
                    patch("src.tasks.onetime.crisis_raid_task.Combat") as combat,
                    patch("src.tasks.crisis_navigation.read_marker") as read,
                ):
                    read.side_effect = [Marker(956, 333, 15), Marker(956, 333, 15), None]
                    combat.return_value.combat_once.return_value = True
                    self.assertTrue(t._route(raid))
                self.assertEqual(t.move_keys.call_args_list, [call("w", 1.35)] * 2)
                self.assertEqual([item.args[1] for item in read.call_args_list], ["entry", "entry", "first"])
                self.assertEqual(combat.return_value.combat_once.call_count, 2)
                t.send_key.assert_not_called()

    def test_failed_route_or_native_mode_takes_priority_over_navigation(self):
        t = self.task
        t.get_task_by_class = Mock(return_value=None)
        t._phase = lambda f: "travel" if f == "auto" else None
        with (
            patch("src.tasks.onetime.crisis_raid_task.Combat"),
            patch("src.tasks.onetime.crisis_raid_task.RaidNavigator") as nav,
        ):
            sequence(t, "failure")
            self.assertFalse(t._route(REGULAR))
            sequence(t, "unknown", "auto")
            self.assertTrue(t._route(SURPRISE))
            nav.assert_not_called()
        t.send_key.assert_not_called()

    def test_unexpected_extra_checkpoint_aborts_instead_of_walking(self):
        t = self.task
        t.get_task_by_class = Mock(return_value=None)
        t._leave = Mock()
        t._phase = lambda f: f
        sequence(t, "travel", "fight", "travel")
        with (
            patch("src.tasks.onetime.crisis_raid_task.Combat"),
            patch("src.tasks.onetime.crisis_raid_task.RaidNavigator") as nav,
            self.assertRaisesRegex(RuntimeError, "调查点"),
        ):
            t._route(SURPRISE)
        nav.assert_called_once_with(t, SURPRISE.map_id, 1, chest=False)
        t._leave.assert_called_once_with(abort_stage=t._abort_stage)


class RaidMovementTests(unittest.TestCase):
    def setUp(self):
        self.task = t = make_task()
        t.active_time = Mock(return_value=0.0)
        t.move_keys = Mock()
        t.active_and_send_mouse_delta = Mock()

    def test_target_behind_or_camera_input_lost_does_not_move_forward(self):
        t = self.task
        nav = RaidNavigator(t, 620, 2)
        for _ in range(3):
            nav.drive(Marker(1375, 803, 59))
        t.move_keys.assert_not_called()
        self.assertEqual(t.active_and_send_mouse_delta.call_count, 3)
        nav.drive(Marker(945, 441, 59))
        t.move_keys.assert_called_once_with("w", 1.35)

    def test_tree_fall_uses_entrance_road_and_rejoins_root(self):
        t = self.task
        nav = RaidNavigator(t, 620, 3)
        nav.drive(Marker(1030, 487, 67))
        nav.drive(Marker(1140, 529, 137))
        nav.drive(Marker(640, 530, 118))
        nav.drive(Marker(960, 489, 100))
        nav.drive(Marker(467, 471, 91))
        nav.drive(Marker(821, 474, 79))
        self.assertEqual([c.args[0] for c in t.move_keys.call_args_list], ["wd", "w", "w", "wd", "w", "wd"])
        self.assertFalse(nav.returning)
        self.assertEqual(nav.best, 79)

    def test_spurious_hundreds_digit_is_ignored_but_real_respawn_is_confirmed(self):
        t = self.task
        nav = RaidNavigator(t, 620, 3)
        marks = [Marker(960, 460, d) for d in (15, 115, 15, 137, 138)]
        with patch("src.tasks.crisis_navigation.read_marker", side_effect=marks), patch.object(nav, "drive") as drive:
            for now in range(len(marks)):
                t.active_time.return_value = now
                nav.step("frame")
        self.assertEqual([action.args[0].distance for action in drive.call_args_list], [15, 15, 138])

    def test_same_distance_left_branch_and_center_need_different_inputs(self):
        t = self.task
        nav = RaidNavigator(t, 620, 3)
        with patch("src.tasks.crisis_navigation.read_marker", return_value=Marker(1018, 490, 67)):
            nav.step(screenshot("root_edge"))
            t.active_time.return_value = 1
            nav.step(screenshot("root_center"))
        self.assertEqual(t.move_keys.call_args_list, [call("d", 0.85), call("wd", 1.35)])
        nav.drive(Marker(814, 423, 54))
        t.move_keys.assert_called_with("w", 1.35)

    def test_root_avoids_right_edge_and_ignores_flying_companion(self):
        t = self.task
        nav = RaidNavigator(t, 620, 3)
        nav.drive(Marker(462, 408, 72), screenshot("root_valley"))
        nav.drive(Marker(1011, 506, 67), screenshot("root_ally"))
        nav.drive(Marker(1244, 462, 59), screenshot("root_bend"))
        self.assertEqual(t.move_keys.call_args_list, [call("wa", 0.85), call("wd", 1.35), call("w", 0.85)])

    def test_trunk_shadow_and_grass_below_the_trunk(self):
        t = self.task
        nav = RaidNavigator(t, 620, 3)
        nav.drive(Marker(1019, 420, 68), screenshot("root_shadow"))
        nav.drive(Marker(986, 467, 65), screenshot("root_grass"))
        self.assertEqual(t.move_keys.call_args_list, [call("wd", 1.35), call("d", 0.85)])

    def test_low_side_jump_only_after_stalling_at_first_root(self):
        nav = RaidNavigator(self.task, 620, 2)
        with patch.object(nav, "_jump") as jump:
            for _ in range(3):
                nav.drive(Marker(970, 557, 37))
            nav.drive(Marker(960, 611, 32))
            jump.assert_called_once_with("wa")
        self.task.move_keys.assert_called_with("w", 1.35)

    def test_first_root_jump_blocked_by_overhang_returns_to_path(self):
        nav = RaidNavigator(self.task, 620, 2)
        with patch.object(nav, "_jump") as jump:
            for _ in range(4):
                nav.drive(Marker(947, 548, 37))
            jump.assert_called_once_with("wa")
        self.task.move_keys.assert_called_with("sa", 1.35)
        nav.drive(Marker(935, 530, 42))
        self.task.move_keys.assert_called_with("w", 1.35)

    def test_stuck_at_side_wall_moves_back_to_entrance_then_reorients(self):
        for area, leg, x, meters, retreat_x, entrance in [(630, 3, 1415, 21, 960, 36), (6902, 2, 835, 36, 1245, 42)]:
            with self.subTest(map_id=area):
                t = self.task
                t.move_keys.reset_mock()
                nav = RaidNavigator(t, area, leg)
                for _ in range(3):
                    nav.drive(Marker(x, 450, meters))
                nav.drive(Marker(retreat_x, 450, meters))
                nav.drive(Marker(retreat_x, 450, meters + 2))
                self.assertEqual(t.move_keys.call_args_list[-2:], [call("sa", 1.35)] * 2)
                nav.drive(Marker(960, 440, entrance))
                self.assertFalse(nav.back_to_stairs)

    def test_blocked_retreat_leaves_the_column_and_rechecks_stair_distance(self):
        t = self.task
        nav = RaidNavigator(t, 630, 3)
        with patch.object(nav, "_jump") as jump:
            for _ in range(4):
                nav.drive(Marker(1456, 431, 27))
            jump.assert_called_once_with("wd")
        for x, distance in [(977, 27), (969, 32), (1127, 32), (979, 32), (1205, 37)]:
            nav.drive(Marker(x, 370, distance))
        self.assertEqual([c.args[0] for c in t.move_keys.call_args_list[-4:]], ["sa", "sa", "sd", "w"])
        self.assertFalse(nav.back_to_stairs)
        self.assertIsNone(nav.before_retreat)

    def test_route_centers_on_staircase_before_turning_at_the_lower_steps(self):
        t = self.task
        nav = RaidNavigator(t, 630, 3)
        nav.drive(Marker(1420, 304, 50))
        t.move_keys.assert_not_called()
        t.active_and_send_mouse_delta.assert_called_once()
        for x, distance in [(1210, 50), (1210, 33), (1425, 28), (1410, 23), (966, 18)]:
            nav.drive(Marker(x, 414, distance))
        self.assertEqual(t.move_keys.call_args_list, [call("w", 1.35)] * 5)

    def test_approach_stairs_then_stone_bridge_and_ignore_offsets_for_chest(self):
        t = self.task
        nav = RaidNavigator(t, 637, 2)
        for x, meters in [(960, 46), (960, 46), (655, 52), (1366, 45), (695, 39), (1250, 29)]:
            nav.drive(Marker(x, 440, meters))
        self.assertEqual([c.args[0] for c in t.move_keys.call_args_list], ["s", "s", "wd", "d", "w", "w"])
        nav = RaidNavigator(t, 637, 3)
        nav.drive(Marker(1235, 395, 49))
        nav.drive(Marker(1102, 398, 40))
        nav.drive(Marker(845, 450, 33))
        self.assertEqual(t.move_keys.call_args_list[-3:], [call("w", 1.35)] * 3)
        t.active_and_send_mouse_delta.assert_not_called()
        chest = RaidNavigator(t, 637, 2, chest=True)
        chest.drive(Marker(960, 512, 8))
        self.assertEqual(t.move_keys.call_args, call("w", 1.2))

    def test_slip_below_steps_backs_out_of_corner_and_rejoins_stairs(self):
        t = self.task
        nav = RaidNavigator(t, 637, 2)
        nav.drive(Marker(655, 360, 53))
        for _ in range(3):
            nav.drive(Marker(1250, 316, 26))
        for x, distance in [(1250, 35), (960, 41), (960, 41), (960, 45), (655, 53)]:
            nav.drive(Marker(x, 420, distance))
        self.assertTrue(nav.at_entrance)
        self.assertEqual([c.args[0] for c in t.move_keys.call_args_list[-6:]], ["s", "s", "s", "a", "s", "wd"])

    def test_slip_at_tree_bridge_end_backs_out_only_when_target_is_overhead(self):
        t = self.task
        nav = RaidNavigator(t, 637, 2)
        nav.drive(Marker(655, 360, 54))
        nav.drive(Marker(1268, 502, 22))
        for _ in range(3):
            nav.drive(Marker(1247, 307, 20))
        self.assertFalse(nav.at_entrance)
        t.move_keys.assert_called_with("s", 1.35)
        nav.drive(Marker(1245, 310, 20))
        t.move_keys.assert_called_with("a", 2.7)
        nav.drive(Marker(655, 360, 53))
        self.assertTrue(nav.at_entrance)
        nav.drive(Marker(1268, 502, 22))
        nav.drive(Marker(986, 597, 18))
        t.move_keys.assert_called_with("w", 1.35)

    def test_hall_pillar_only_sidesteps_after_confirmed_obstruction(self):
        t = self.task
        nav = RaidNavigator(t, 637, 4)
        nav.drive(Marker(877, 460, 55))
        t.move_keys.assert_not_called()
        for m in (55, 55, 50):
            nav.drive(Marker(953, 460, m))
        self.assertEqual(t.move_keys.call_args_list, [call("w", 1.35), call("a", 0.9), call("w", 1.35)])


class RaidRunTests(unittest.TestCase):
    def setUp(self):
        self.task = t = make_task()
        self.plan = RaidPlan.default(6)
        t.info_set = Mock()
        t.info_add = Mock()
        t._prepare = Mock()
        t._start = Mock()
        t._route = Mock(return_value=True)
        t._settle = Mock(return_value=True)
        t._leave = Mock()

    def test_invalid_plan_cannot_fall_back_to_a_different_stage(self):
        self.task.config[PLAN_KEY] = RaidPlan(6, 20101, 10601).dump()
        with self.assertRaisesRegex(ValueError, "请重新选择讨伐目标"):
            self.task.run()
        self.task._prepare.assert_not_called()

    def test_two_separate_budgets(self):
        task = self.task
        task._prepare.side_effect = [KeyStock(5, 4), KeyStock(2, 4), None, KeyStock(0, 4), KeyStock(0, 1), None]
        task.run()
        self.assertEqual(task._prepare.call_args_list, [call(SURPRISE)] * 3 + [call(REGULAR)] * 3)
        self.assertEqual(task._start.call_args_list, task._settle.call_args_list)
        self.assertEqual(task.info_add.call_count, 4)
        task._leave.assert_called_once()
        self.assertEqual(RaidPlan.load(task.config[PLAN_KEY]), self.plan)

    def test_disappeared_surprise_does_not_stop_regular(self):
        task = self.task
        task._prepare.side_effect = [KeyStock(4, 1), None, KeyStock(3, 1), None]
        task.run()
        self.assertEqual(task._prepare.call_args_list, [call(SURPRISE)] * 2 + [call(REGULAR)] * 2)
        self.assertEqual(task._route.call_args_list, [call(SURPRISE), call(REGULAR)])

    def test_failed_stage_raises_and_skips_entire_task(self):
        for manual in (True, False):
            with self.subTest(manual=manual):
                task = self.task
                task._prepare.reset_mock()
                task._prepare.return_value = KeyStock(4, 9)
                task._route.return_value = not manual
                task._settle.return_value = False
                with self.assertRaisesRegex(RuntimeError, SURPRISE.name):
                    task.run()
                task._prepare.assert_called_once_with(SURPRISE)
                task.info_add.assert_not_called()
                self.assertEqual(RaidPlan.load(task.config[PLAN_KEY]), self.plan)
        self.assertEqual(task._leave.call_count, 2)

    def test_interruption_does_not_change_settings_or_block_the_next_run(self):
        task = self.task
        task._prepare.side_effect = [KeyStock(4, 9), None, KeyStock(3, 1), None]
        task._settle.side_effect = [TimeoutError, True]
        with tempfile.TemporaryDirectory() as folder:
            task.config = Config("raid", task.default_config, folder=folder)
            with patch.object(task.config, "save_file") as save, self.assertRaises(TimeoutError):
                task.run()
            save.assert_not_called()
            task.info_add.assert_not_called()
            task.config = Config("raid", task.default_config, folder=folder)
            self.assertEqual(task.config[PLAN_KEY], self.plan.dump())
            task.run()
        self.assertEqual(task._start.call_args_list, [call(SURPRISE, KeyStock(4, 9)), call(REGULAR, KeyStock(3, 1))])
        task.info_add.assert_called_once_with(REGULAR.name)

    def test_queue_uses_legacy_target_without_requesting_review_or_writing_the_plan(self):
        task = self.task
        row = {"difficulty": 6, "surprise": 30601, "regular": 10603, "pending": 10603, "before": 8}
        options = {PLAN_KEY: [row.copy()]}
        task.queue_context = ctx = Mock(pending_review="", member=SimpleNamespace(options=options))
        task._prepare.side_effect = [None, KeyStock(4, 7), None]
        task._settle.side_effect = lambda *_: self.assertEqual(ctx.pending_review, "") or True
        with task.use_account(AccountScope(), options=options):
            task.run()
            self.assertEqual(task.config[PLAN_KEY], [row])
        task._start.assert_called_once_with(RAIDS[10603], KeyStock(4, 7))
        ctx.progress.assert_called_once_with()
        self.assertEqual(ctx.pending_review, "")
        self.assertEqual(options[PLAN_KEY], [row])
        self.assertEqual(task.config[PLAN_KEY], self.plan.dump())

    def test_navigation_timeout_exits_before_raising_and_never_enters_second_stage(self):
        task = self.task
        task._prepare.return_value = KeyStock(4, 8)
        task._route.side_effect = TimeoutError("navigation")
        with self.assertRaisesRegex(TimeoutError, "navigation"):
            task.run()
        task._leave.assert_called_once_with(abort_stage=task._abort_stage)
        task._prepare.assert_called_once_with(SURPRISE)
        task._settle.assert_not_called()
        self.assertEqual(RaidPlan.load(task.config[PLAN_KEY]), self.plan)

    def test_failure_still_identifies_the_stage_when_the_exit_screen_times_out(self):
        t = self.task
        t._prepare.return_value = KeyStock(4, 8)
        t._route.return_value = False
        t._leave.side_effect = TimeoutError("exit")
        with self.assertRaisesRegex(RuntimeError, SURPRISE.name) as error:
            t.run()
        self.assertIsInstance(error.exception.__cause__, TimeoutError)
        t._prepare.assert_called_once_with(SURPRISE)
        t._settle.assert_not_called()

    def test_combat_death_propagates_after_cleanup(self):
        t = self.task
        t._prepare.return_value = KeyStock(4, 8)
        t._route.side_effect = CharDeadException("defeat")
        t._leave.side_effect = TimeoutError("exit")
        with self.assertRaises(CharDeadException) as error:
            t.run()
        self.assertIsInstance(error.exception.__cause__, TimeoutError)
        t._leave.assert_called_once_with(abort_stage=t._abort_stage)
        t._prepare.assert_called_once_with(SURPRISE)
        t._settle.assert_not_called()
