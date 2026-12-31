import tempfile
import unittest
from unittest.mock import Mock, call, patch

import cv2
import numpy as np
from ok import og
from ok.ui.qt.tasks.config_form import ConfigForm
from ok.util.config import Config
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication

from src.config import config
from src.data.crisis_raid import RAIDS, RaidGrade, choices
from src.image.crisis_raid import difficulty_rows, stage_grade, stage_rows, stage_stars
from src.tasks.onetime.crisis_raid_score_task import (
    DIFFICULTIES,
    GRADES,
    LEVEL_OPTIONS,
    TARGET,
    AutoTravelLocked,
    CrisisRaidScoreTask,
    ScoreTravel,
)
from src.tasks.onetime.crisis_raid_task import PLAN_KEY, KeyStock
from tests.test_crisis_raid_task import make_task, score_board, screenshot, sequence

FIRST, SECOND = choices(1, False)
KEYS = KeyStock(4, 8)


def star_board(stars):
    frame = np.full((1080, 1920, 3), 255, dtype=np.uint8)
    frame[270:415, 1185:1240] = screenshot(f"stars_{stars}")
    return frame


class ScoreConfigTests(unittest.TestCase):
    def test_defaults_and_qt_save_without_changing_reward_plan(self):
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        task = make_task(CrisisRaidScoreTask)
        self.assertIn([CrisisRaidScoreTask.__module__, "CrisisRaidScoreTask"], config["onetime_tasks"])
        self.assertNotIn(PLAN_KEY, task.default_config)
        self.assertEqual(GRADES, ["C", "B", "A", "S", "SS", "SSS"])
        self.assertEqual(task.default_config[TARGET], "S")
        self.assertEqual(task.default_config[DIFFICULTIES], list(LEVEL_OPTIONS.values()))
        with tempfile.TemporaryDirectory() as folder, patch.object(og, "app", task._app):
            task.config = Config("scores", task.default_config, folder=folder)
            form = ConfigForm(task, task.config, task.default_config, task.config_description, task.config_type)
            goal = form.config_widget_by_key[TARGET].combo_box
            boxes = form.config_widget_by_key[DIFFICULTIES].check_boxes
            self.assertEqual(goal.currentIndex(), GRADES.index("S"))
            self.assertEqual(len(boxes), 6)
            self.assertTrue(all(box.isChecked() for box in boxes))
            goal.setCurrentIndex(GRADES.index("SSS"))
            for index in (1, 2, 4, 5):
                boxes[index].click()
            saved = Config("scores", task.default_config, folder=folder)
            self.assertEqual(saved[TARGET], "SSS")
            self.assertEqual(saved[DIFFICULTIES], [LEVEL_OPTIONS[1], LEVEL_OPTIONS[4]])
            form.deleteLater()
            app.sendPostedEvents(form, QEvent.Type.DeferredDelete)

    def test_badges_including_selected_rows_and_faded_bottom(self):
        for suffix, expected in (
            ("ii", "UNRATED S"),
            ("v", "UNRATED UNRATED UNRATED B SS SS SS SS SS SSS"),
            ("vi", "SS UNRATED UNRATED UNRATED UNRATED B A A A A SS"),
        ):
            for width in (1280, 1600, 1920, 2560):
                with self.subTest(level=suffix, width=width):
                    frame = score_board(suffix, width)
                    self.assertEqual(
                        [stage_grade(frame, row.y) for row in stage_rows(frame)],
                        [RaidGrade[s] for s in expected.split()],
                    )

    def test_unknown_badge_is_not_an_uncleared_stage(self):
        frame = score_board("ii")
        frame[181:229, 210:254] = 230
        self.assertIsNone(stage_grade(frame, 206))

    def test_detail_stars_are_independent_of_the_letter_grade(self):
        # 三星样本取自退本后详情卡尚未完全归位的画面。
        for count in (0, 2, 3):
            board = star_board(count)
            for width in (1280, 1366, 1600, 1920, 2560, 3840):
                with self.subTest(stars=count, width=width):
                    frame = cv2.resize(board, (width, round(width * 9 / 16)))
                    self.assertEqual(stage_stars(frame), count)

    def test_unreadable_or_inconsistent_stars_cannot_confirm_a_clear(self):
        board = star_board(3)
        board[320:415] = star_board(0)[320:415]
        self.assertEqual(stage_stars(board), 1)
        board[370:415] = star_board(3)[370:415]
        self.assertIsNone(stage_stars(board))
        for color in ((255, 255, 255), (0, 165, 255), (150, 150, 150)):
            with self.subTest(color=color):
                board[320:365] = color
                self.assertIsNone(stage_stars(board))

    def test_partially_hidden_first_level_after_return_from_second_level(self):
        original = np.full((1080, 1920, 3), 255, dtype=np.uint8)
        original[145:900, :165] = screenshot("score_levels")
        for w in (1280, 1600, 1920, 2560):
            with self.subTest(w=w):
                frame = cv2.resize(original, (w, w * 9 // 16))
                rows = difficulty_rows(frame, 2)
                self.assertEqual(list(rows), [2, 3, 4, 5])
                self.assertAlmostEqual(rows[3], 481, delta=2)
                self.assertEqual(difficulty_rows(frame, 6), {})


class ScoreBoardTests(unittest.TestCase):
    def setUp(self):
        self.t = t = make_task(CrisisRaidScoreTask)
        t._board_open = lambda f: f != "unknown"
        t._board_level = lambda f: 1 if f == "other" else 6
        t._keys = lambda f, _: KEYS
        t._change_level = Mock()
        t._scroll = Mock()
        t._open_menu = Mock(return_value=False)
        t.is_loading_screen = lambda f: f == "loading"
        self.all_rows = [*choices(6, True), *choices(6, False)]
        self.full = dict.fromkeys(self.all_rows, RaidGrade.S)
        self.top = dict.fromkeys(self.all_rows[:-1], RaidGrade.S)
        self.bottom = dict.fromkeys(self.all_rows[1:], RaidGrade.S)
        t._score_page = lambda f, d: {
            "top": (True, self.top.copy()),
            "bottom": (False, self.bottom.copy()),
            "regular": (True, dict.fromkeys(choices(6, False), RaidGrade.A)),
        }.get(f)

    def test_retries_level_and_scroll_then_merges_overlapping_rows_in_order(self):
        t = self.t
        sequence(
            t,
            "other",
            "other",
            "unknown",
            "other",
            "other",
            None,
            "loading",
            "top",
            "top",
            "top",
            "top",
            "unreadable",
            "bottom",
            "bottom",
        )
        result = t._scores(6)
        self.assertEqual(list(result.items()), list(self.full.items()))
        self.assertEqual(t._change_level.call_args_list, [call("other", 6)] * 2)
        self.assertEqual(t._scroll.call_args_list, [call(0.32, toward_top=False)] * 2)

    def test_mid_list_returns_to_top_and_missing_surprises_are_ignored(self):
        sequence(self.t, "bottom", "bottom", "regular", "regular")
        self.assertEqual(list(self.t._scores(6)), list(choices(6, False)))
        self.t._scroll.assert_called_once_with(0.32, toward_top=True)

    def test_whole_row_scroll_does_not_drop_first_surprise(self):
        self.t._score_page = lambda f, d: (True, (self.top if f == "top" else self.bottom).copy())
        sequence(self.t, "top", "top", "bottom", "bottom")
        self.assertEqual(list(self.t._scores(6)), self.all_rows)
        self.t._scroll.assert_called_once_with(0.32, toward_top=False)

    def test_unreadable_or_unstable_list_is_never_a_missing_grade(self):
        sequence(self.t, None, "unknown", "unreadable", "regular", "loading", "regular")
        with self.assertRaises(TimeoutError) as error:
            self.t._scores(6)
        self.assertIn(LEVEL_OPTIONS[6], str(error.exception))
        self.t._scroll.assert_not_called()
        self.t.click.assert_not_called()

    def test_balance_change_stops_before_another_challenge(self):
        sequence(self.t, "regular", "regular")
        with self.assertRaisesRegex(RuntimeError, "钥石"):
            self.t._scores(6, KeyStock(4, 9))
        self.t.click.assert_not_called()

    def test_can_enter_with_zero_keys_without_changing_reward_mode(self):
        t = self.t
        empty = KeyStock(0, 0)
        t.log_info = Mock()
        t._board_open = lambda f: f == "selected"
        t._keys = lambda f, _: empty
        t._list_target = lambda f, r: (206, False, None)
        t._has_name = lambda *args: True
        t._label = lambda *args: "solo"
        t._team_ready = lambda f, r, s: f == "team"
        sequence(t, "selected", "selected")
        self.assertIsNone(t._prepare(RAIDS[10601]))
        t.click.assert_not_called()
        sequence(t, "selected", "selected", "selected", "selected", "team")
        self.assertEqual(t._prepare(RAIDS[10601], require_keys=False), empty)
        self.assertEqual(t.click.call_args_list, [call("solo")] * 2)


class ClearStarTests(unittest.TestCase):
    def setUp(self):
        self.t = t = make_task(CrisisRaidScoreTask)
        t.is_loading_screen = lambda f: f == "loading"
        t._board_open = lambda f: f != "unknown"
        t._board_level = lambda f: 2 if f == "wrong_level" else 1
        t._list_target = lambda f, r: {
            "scroll": (None, False, True),
            "absent": (None, True, None),
            "unreadable": (None, False, None),
        }.get(f, (206, False, None))
        t._has_name = lambda f, b, r: f != "other"
        t.click_relative = Mock()
        t._scroll = Mock()
        grade = patch("src.tasks.onetime.crisis_raid_score_task.stage_grade")
        stars = patch("src.tasks.onetime.crisis_raid_score_task.stage_stars")
        self.addCleanup(grade.stop)
        self.addCleanup(stars.stop)
        grade.start().side_effect = lambda f, y: RaidGrade.A if f == "stale" else RaidGrade.S
        self.read = stars.start()
        self.read.side_effect = lambda f: {"three": 3, "two": 2}.get(f)

    def test_relocates_reordered_stage_and_confirms_its_own_detail(self):
        t = self.t
        sequence(
            t,
            "scroll",
            "scroll",
            "scroll",
            "scroll",
            "other",
            "other",
            "unknown",
            "other",
            "other",
            "stale",
            "stale",
            "three",
            "loading",
            "two",
            "two",
        )
        self.assertEqual(t._clear_stars(FIRST, RaidGrade.S), 2)
        self.assertEqual(t._scroll.call_args_list, [call(0.32, toward_top=True)] * 2)
        self.assertEqual(t.click_relative.call_args_list, [call(0.23, 206 / 1080, down_time=0.07)] * 2)
        self.assertEqual(self.read.call_args_list, [call("three"), call("two"), call("two")])
        t.click.assert_not_called()

    def test_already_selected_waits_for_matching_frames_without_input(self):
        t = self.t
        sequence(t, "two", "three", "partial", "three", "three")
        self.assertEqual(t._clear_stars(FIRST, RaidGrade.S), 3)
        t.click_relative.assert_not_called()
        t.click.assert_not_called()

    def test_unknown_wrong_or_unstable_detail_cannot_trigger_a_retry(self):
        t = self.t
        sequence(
            t,
            "three",
            None,
            "three",
            "wrong_level",
            "three",
            "unknown",
            "three",
            "unreadable",
            "three",
            "stale",
            "three",
            "partial",
            "partial",
        )
        self.assertIsNone(t._clear_stars(FIRST, RaidGrade.S))
        sequence(t, "absent", "absent", "three", "three")
        self.assertIsNone(t._clear_stars(RAIDS[20101], RaidGrade.S))
        t.click_relative.assert_not_called()
        t._scroll.assert_not_called()
        t.click.assert_not_called()


class ScoreRunTests(unittest.TestCase):
    def setUp(self):
        self.t = t = make_task(CrisisRaidScoreTask)
        t.info_set = Mock()
        t.log_warning = Mock()
        t.log_info = Mock()
        t._leave = Mock()

    def test_selected_levels_are_sorted_and_empty_selection_does_nothing(self):
        t = self.t
        t._run_level = Mock()
        t.config[DIFFICULTIES] = []
        t.run()
        t._run_level.assert_not_called()
        t._leave.assert_not_called()
        t.config[DIFFICULTIES] = [LEVEL_OPTIONS[5], LEVEL_OPTIONS[1], LEVEL_OPTIONS[5]]
        t.run()
        self.assertEqual(t._run_level.call_args_list, [call(1, RaidGrade.S), call(5, RaidGrade.S)])
        t._leave.assert_called_once_with()
        t.config[TARGET] = "unknown"
        with self.assertRaises(ValueError):
            t.run()

    def test_score_miss_warns_and_visits_reordered_rows_once(self):
        t = self.t
        t._clear_stars = Mock(return_value=2)
        expired, qualified = choices(1, True)
        t._scores = Mock(
            return_value={expired: RaidGrade.S, qualified: RaidGrade.SSS, FIRST: RaidGrade.A, SECOND: RaidGrade.UNRATED}
        )
        t._attempt = Mock(
            side_effect=[
                None,
                ({SECOND: RaidGrade.UNRATED, FIRST: RaidGrade.S, qualified: RaidGrade.SSS}, True, False),
                ({SECOND: RaidGrade.SS, FIRST: RaidGrade.S}, True, False),
            ]
        )
        t._run_level(1, RaidGrade.SS)
        self.assertEqual(t._attempt.call_args_list, [call(r, retry=False) for r in (expired, FIRST, SECOND)])
        t.log_warning.assert_called_once()
        self.assertIn(FIRST.name, t.log_warning.call_args.args[0])

    def test_three_stars_retry_once_for_each_target_above_the_current_grade(self):
        for grade in (RaidGrade.C, RaidGrade.B, RaidGrade.A, RaidGrade.S, RaidGrade.SS):
            for target in (g for g in RaidGrade if g > grade):
                with self.subTest(grade=grade, target=target):
                    t = self.t
                    t.log_warning.reset_mock()
                    t._clear_stars = Mock(return_value=3)
                    t._scores = Mock(return_value={FIRST: RaidGrade.UNRATED})
                    t._attempt = Mock(side_effect=[({FIRST: grade}, True, False), ({FIRST: grade}, True, True)])
                    t._run_level(1, target)
                    t._clear_stars.assert_called_once_with(FIRST, grade)
                    self.assertEqual(t._attempt.call_args_list, [call(FIRST, retry=False), call(FIRST, retry=True)])
                    t.log_warning.assert_called_once()

    def test_no_second_entry_without_confirmed_three_stars(self):
        for stars in (0, 1, 2, None):
            with self.subTest(stars=stars):
                t = self.t
                t.log_warning.reset_mock()
                t._clear_stars = Mock(return_value=stars)
                t._scores = Mock(return_value={FIRST: RaidGrade.A, SECOND: RaidGrade.UNRATED})
                t._attempt = Mock(
                    side_effect=[
                        ({FIRST: RaidGrade.SS, SECOND: RaidGrade.UNRATED}, True, False),
                        ({FIRST: RaidGrade.SS, SECOND: RaidGrade.SSS}, True, False),
                    ]
                )
                t._run_level(1, RaidGrade.SSS)
                self.assertEqual(t._attempt.call_args_list, [call(FIRST, retry=False), call(SECOND, retry=False)])
                t._clear_stars.assert_called_once_with(FIRST, RaidGrade.SS)
                t.log_warning.assert_called_once()

    def test_default_skips_s_and_stops_when_reaching_s(self):
        t = self.t
        t._scores = Mock(side_effect=lambda d: {FIRST: RaidGrade.S, SECOND: RaidGrade.A} if d == 1 else {})
        t._attempt = Mock(return_value=({FIRST: RaidGrade.S, SECOND: RaidGrade.S}, True, False))
        t._clear_stars = Mock()
        t.run()
        self.assertEqual(t._scores.call_args_list, [call(d) for d in range(1, 7)])
        t._attempt.assert_called_once_with(SECOND, retry=False)
        t._clear_stars.assert_not_called()
        t.log_warning.assert_not_called()

    def test_ss_target_reads_the_three_objectives_before_a_second_entry(self):
        t = self.t
        t.config[TARGET] = "SS"
        t._board_open = lambda frame: True
        t._board_level = lambda frame: 1
        t._list_target = lambda frame, raid: (278, False, None)
        t._has_name = lambda *args: True
        t.click_relative = Mock()
        for count in (2, 3):
            with self.subTest(stars=count):
                board = score_board("ii")
                board[270:415, 1185:1240] = screenshot(f"stars_{count}")
                self.assertEqual(stage_grade(board, 278), RaidGrade.S)
                sequence(t, None, board, board.copy())
                t._scores = Mock(return_value={FIRST: RaidGrade.A})
                t._attempt = Mock(
                    side_effect=[({FIRST: RaidGrade.S}, True, False), ({FIRST: RaidGrade.SS}, True, True)]
                )
                t.log_warning.reset_mock()
                t._run_level(1, RaidGrade[t.config[TARGET]])
                expected = [call(FIRST, retry=False)]
                if count == 3:
                    expected.append(call(FIRST, retry=True))
                self.assertEqual(t._attempt.call_args_list, expected)
                self.assertEqual(t.log_warning.call_count, int(count < 3))
                t.click_relative.assert_not_called()

    def test_no_star_check_for_previously_unlocked_defeat_success_or_missing_grade(self):
        t = self.t
        t._clear_stars = Mock()
        for best, won, had_auto, target in (
            (RaidGrade.SS, True, True, RaidGrade.SSS),
            (RaidGrade.A, False, False, RaidGrade.SSS),
            (RaidGrade.SSS, True, False, RaidGrade.SSS),
            (RaidGrade.S, True, True, RaidGrade.SS),
            (RaidGrade.UNRATED, True, False, RaidGrade.SS),
            (RaidGrade.SS, True, False, RaidGrade.SS),
        ):
            with self.subTest(best=best, won=won, had_auto=had_auto, target=target):
                t.log_warning.reset_mock()
                t._scores = Mock(return_value={FIRST: RaidGrade.UNRATED, SECOND: RaidGrade.SSS})
                t._attempt = Mock(return_value=({FIRST: best, SECOND: RaidGrade.SSS}, won, had_auto))
                t._run_level(1, target)
                t._attempt.assert_called_once_with(FIRST, retry=False)
                t._clear_stars.assert_not_called()
                self.assertEqual(t.log_warning.call_count, int(best < target))

    def test_unavailable_surprise_after_challenge_does_not_stop_regular(self):
        t = self.t
        surprise = RAIDS[20101]
        t._scores = Mock(return_value={surprise: RaidGrade.A, FIRST: RaidGrade.A})
        t._attempt = Mock(side_effect=[({FIRST: RaidGrade.A}, True, False), ({FIRST: RaidGrade.SSS}, True, True)])
        t._run_level(1, RaidGrade.SSS)
        self.assertEqual(t._attempt.call_args_list, [call(surprise, retry=False), call(FIRST, retry=False)])
        t.log_warning.assert_called_once()

    def test_timeout_exits_and_verifies_keys_before_continuing(self):
        t = self.t
        t._prepare = Mock(return_value=KEYS)
        t._start = Mock()
        t._scores = Mock(return_value={FIRST: RaidGrade.A})
        t._route = Mock(side_effect=TimeoutError("navigation"))
        self.assertEqual(t._attempt(FIRST, retry=False), ({FIRST: RaidGrade.A}, False, False))
        t._prepare.assert_called_once_with(FIRST, require_keys=False)
        t._leave.assert_called_once_with(abort_stage=t._abort_stage, stop_at_board=True)
        t._scores.assert_called_once_with(1, KEYS)
        t.log_warning.assert_called_once()


class ScoreTravelTests(unittest.TestCase):
    def setUp(self):
        self.t = t = make_task(CrisisRaidScoreTask)
        t.log_info = Mock()
        t.get_task_by_class = Mock(return_value=None)
        t._phase = lambda f: f.split("-")[0] if f != "unknown" else None
        t._game_auto_combat_enabled = lambda f: {"on": True, "off": False}.get(f.split("-")[-1])
        t._failed = lambda f: f == "failure"
        t._label = Mock(return_value=None)
        t._chest_prompt = Mock(side_effect=AssertionError("must never open chest"))
        t.is_loading_screen = lambda f: f == "loading"

    def test_b_to_sss_requires_new_auto_entry_before_second_fight(self):
        t = self.t
        t.info_set = Mock()
        t.log_warning = Mock()
        t._prepare = Mock(return_value=KEYS)
        t._clear_stars = Mock(return_value=3)
        t._leave = Mock()
        for unlocked in (True, False):
            with self.subTest(unlocked=unlocked):
                t.send_key.reset_mock()
                t.log_warning.reset_mock()
                t._leave.reset_mock()
                final = RaidGrade.SSS if unlocked else RaidGrade.B
                t._scores = Mock(side_effect=[{FIRST: g} for g in (RaidGrade.UNRATED, RaidGrade.B, final)])
                second = ("travel", "travel-off", "travel-on", "fight-on", "fight-off", "reward-off")
                attempts = iter(
                    [
                        ("travel", "travel", "fight", "reward"),
                        second if unlocked else ("travel", None, "unknown", "loading", "travel"),
                    ]
                )
                t._start = lambda *_: sequence(t, *next(attempts))
                with (
                    patch("src.tasks.onetime.crisis_raid_task.Combat") as combat,
                    patch("src.tasks.onetime.crisis_raid_task.RaidNavigator") as nav,
                ):
                    t._run_level(1, RaidGrade.SSS)
                nav.assert_called_once_with(t, FIRST.map_id, 1, chest=False)
                self.assertEqual(combat.return_value.combat_once.call_count, 2 if unlocked else 1)
                self.assertEqual(t.send_key.call_args_list, [call("f1")] * (2 if unlocked else 0))
                self.assertEqual(t.log_warning.call_count, 0 if unlocked else 1)
                self.assertEqual(t._scores.call_args_list, [call(1), call(1, KEYS), call(1, KEYS)])
                self.assertEqual(t._leave.call_args_list, [call(abort_stage=t._abort_stage, stop_at_board=True)] * 2)

    def test_only_travel_is_automated_and_fight_waits_for_f1_off(self):
        t = self.t
        travel = ScoreTravel(t, FIRST, require_auto=True)
        sequence(
            t,
            "unknown",
            "travel-off",
            "travel-off",
            "travel-on",
            "travel-on",
            "loading",
            "fight-on",
            "fight-on",
            "fight",
            "fight-off",
            "travel-off",
            "travel-on",
            "fight-on",
            "fight-off",
            "reward",
        )
        with (
            patch("src.tasks.onetime.crisis_raid_task.Combat") as combat,
            patch("src.tasks.onetime.crisis_raid_task.RaidNavigator") as navigator,
        ):
            self.assertTrue(t._route(FIRST, score_travel=travel))
        self.assertTrue(travel.unlocked)
        self.assertEqual(t.send_key.call_args_list, [call("f1")] * 6)
        self.assertEqual(combat.return_value.combat_once.call_count, 2)
        navigator.assert_not_called()
        t.click.assert_not_called()

    def test_locked_retry_cannot_start_manual_navigation_or_combat(self):
        t = self.t
        sequence(t, "travel", None, "loading", "unknown", "travel")
        with (
            patch("src.tasks.onetime.crisis_raid_task.Combat") as combat,
            patch("src.tasks.onetime.crisis_raid_task.RaidNavigator") as nav,
            self.assertRaises(AutoTravelLocked),
        ):
            t._route(FIRST, score_travel=ScoreTravel(t, FIRST, require_auto=True))
        combat.return_value.combat_once.assert_not_called()
        nav.assert_not_called()
        t.send_key.assert_not_called()

    def test_short_fight_reaches_reward_while_auto_is_still_on(self):
        t = self.t
        travel = ScoreTravel(t, FIRST)
        sequence(t, "travel-off", "travel-on", "reward-on", "unknown", "reward-on", "reward-off")
        with (
            patch("src.tasks.onetime.crisis_raid_task.Combat") as combat,
            patch("src.tasks.onetime.crisis_raid_task.RaidNavigator") as nav,
        ):
            self.assertTrue(t._route(FIRST, score_travel=travel))
        self.assertEqual(t.send_key.call_args_list, [call("f1")] * 3)
        combat.return_value.combat_once.assert_not_called()
        nav.assert_not_called()
        t.click.assert_not_called()

    def test_extra_checkpoint_is_a_failed_attempt_in_score_mode(self):
        t = self.t
        raid = RAIDS[20101]
        t.log_warning = Mock()
        sequence(t, "travel", "travel", "fight", "travel")
        with (
            patch("src.tasks.onetime.crisis_raid_task.Combat"),
            patch("src.tasks.onetime.crisis_raid_task.RaidNavigator") as nav,
        ):
            self.assertFalse(t._route(raid, score_travel=ScoreTravel(t, raid)))
        nav.assert_called_once_with(t, raid.map_id, 1, chest=False)
        t.log_warning.assert_called_once()
        self.assertIn("调查点", t.log_warning.call_args.args[0])

    def test_delayed_enable_is_not_repeated_and_already_off_is_not_toggled(self):
        t = self.t
        travel = ScoreTravel(t, FIRST)
        t.active_time = Mock(return_value=0.0)
        self.assertTrue(travel.step("f", "travel", False))
        t.active_time.return_value = 0.2
        self.assertTrue(travel.step("f", "travel", False))
        self.assertTrue(travel.step("f", "fight", False))
        self.assertTrue(travel.step("f", "fight", True))
        self.assertFalse(travel.step("f", "fight", False))
        self.assertFalse(travel.step("f", "fight", False))
        self.assertEqual(t.send_key.call_args_list, [call("f1")] * 2)

    def test_unlocked_wave_entry_switches_off_when_marker_disappears(self):
        t = self.t
        travel = ScoreTravel(t, RAIDS[10608])
        t.active_time = Mock(return_value=0)
        with patch("src.tasks.onetime.crisis_raid_score_task.read_marker", side_effect=[object(), object(), None]):
            self.assertTrue(travel.step("entry", "fight", False))
            self.assertTrue(travel.step("entry", "fight", True))
            self.assertTrue(travel.step("wave", "fight", True))
            self.assertFalse(travel.step("wave", "fight", False))
        self.assertEqual(t.send_key.call_args_list, [call("f1")] * 2)

    def test_locked_first_run_uses_script_and_stops_at_reward_objective(self):
        t = self.t
        travel = ScoreTravel(t, FIRST)
        sequence(t, "travel", "travel", "unknown", "fight", "reward")
        with (
            patch("src.tasks.onetime.crisis_raid_task.Combat") as combat,
            patch("src.tasks.onetime.crisis_raid_task.RaidNavigator") as nav,
        ):
            self.assertTrue(t._route(FIRST, score_travel=travel))
        self.assertFalse(travel.unlocked)
        nav.assert_called_once_with(t, 620, 1, chest=False)
        combat.return_value.combat_once.assert_called_once()
        t.send_key.assert_not_called()
        t.click.assert_not_called()
