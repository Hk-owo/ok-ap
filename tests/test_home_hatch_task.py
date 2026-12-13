import unittest
from functools import partial
from unittest.mock import MagicMock, call

from src.data.feature_list import FeatureList
from src.data.page import page_home_building
from src.tasks.onetime.home_building_task import HomeBuildingTask
from src.tasks.onetime.home_hatch_task import HomeHatchTask


class HomeHatchTaskTest(unittest.TestCase):
    def test_uses_the_hatch_detail_template_for_entering(self):
        task = HomeHatchTask(MagicMock(), MagicMock())
        frame = task.executor.frame
        task.box_of_screen = MagicMock()
        task.find_one = MagicMock(return_value=object())
        task._ui_page_appear_in_frame = MagicMock(return_value=False)

        self.assertTrue(task.is_building_open())
        task.find_one.assert_called_once_with(
            FeatureList.tutorial_close, box=task.box_of_screen.return_value, threshold=0.8, frame=frame
        )
        task.box_of_screen.assert_called_once_with(0.63, 0.79, 0.69, 0.89)
        task._ui_page_appear_in_frame.assert_called_once_with(page_home_building, frame)

    def test_claim_is_bounded_and_closes_result_before_next_claim(self):
        task = MagicMock()
        task.MAX_CLAIMS = 4
        task._wait_click_claim = partial(HomeBuildingTask._wait_click_claim, task)
        task.wait_click_feature.side_effect = [True, True, False]
        HomeHatchTask.process_building(task)
        self.assertEqual(task.wait_click_feature.call_count, 3)
        self.assertEqual(task.wait_feature.call_count, 4)
        result_waits = task.wait_feature.call_args_list[::2]
        task.wait_click_feature.side_effect = None
        result_waits[0].kwargs["post_action"]()
        task.wait_click_feature.assert_called_with(
            "home_hatch_collect",
            box=task.box_of_screen.return_value,
            time_out=1,
            raise_if_not_found=False,
            after_sleep=0,
        )
        close_waits = task.wait_feature.call_args_list[1::2]
        self.assertTrue(all(entry.args[0] == "tutorial_close" for entry in close_waits))
        for entry in close_waits:
            entry.kwargs["pre_action"]()
        self.assertEqual(task.click.call_args_list, [call(0.5, 0.93, after_sleep=1)] * 2)

    def test_scan_collects_matches_across_frames_once_per_column(self):
        from ok.feature.Box import Box

        task = MagicMock()
        task.ROW_COUNT = HomeBuildingTask.ROW_COUNT
        task.COLUMN_COUNT = HomeBuildingTask.COLUMN_COUNT
        task.ROW_BOUNDARIES = HomeBuildingTask.ROW_BOUNDARIES
        task.COLUMN_BOUNDARIES = HomeBuildingTask.COLUMN_BOUNDARIES
        task.box_of_screen.return_value = Box(80, 14, 720, 29)
        first = Box(100, 20, 10, 10)
        repeated = Box(105, 20, 10, 10)
        third = Box(470, 20, 10, 10)
        task.loop.return_value = ["frame1", "frame2"]
        task.find_feature.side_effect = [[first], [repeated, third]]
        result = HomeBuildingTask._find_row_buildings(task)
        self.assertEqual(result, {(0, 0): first, (0, 2): third})

    def test_two_rows_in_same_column_are_distinct(self):
        from ok.feature.Box import Box

        task = MagicMock()
        task.ROW_COUNT = HomeBuildingTask.ROW_COUNT
        task.COLUMN_COUNT = HomeBuildingTask.COLUMN_COUNT
        task.ROW_BOUNDARIES = HomeBuildingTask.ROW_BOUNDARIES
        task.COLUMN_BOUNDARIES = HomeBuildingTask.COLUMN_BOUNDARIES
        task.box_of_screen.return_value = Box(80, 140, 720, 580)
        task.loop.return_value = ["frame1", "frame2"]
        upper = Box(100, 200, 20, 20)
        lower = Box(100, 500, 20, 20)
        task.find_feature.side_effect = [[upper, lower], [upper, lower]]
        result = HomeBuildingTask._find_row_buildings(task)
        self.assertEqual(result, {(0, 0): upper, (1, 0): lower})

    def test_bottom_two_rows_allow_empty_last_cell(self):
        from ok.feature.Box import Box

        task = MagicMock()
        task.ROW_COUNT = HomeBuildingTask.ROW_COUNT
        task.COLUMN_COUNT = HomeBuildingTask.COLUMN_COUNT
        task.ROW_BOUNDARIES = HomeBuildingTask.ROW_BOUNDARIES
        task.COLUMN_BOUNDARIES = HomeBuildingTask.COLUMN_BOUNDARIES
        task.box_of_screen.return_value = Box(154, 270, 1382, 572)
        task.loop.return_value = ["frame"]
        upper = [Box(x, 410, 60, 60) for x in (270, 617, 964, 1311)]
        lower = [Box(x, 710, 60, 60) for x in (270, 617, 964)]
        task.find_feature.return_value = upper + lower
        result = HomeBuildingTask._find_row_buildings(task)
        self.assertEqual(set(result), {(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2)})

    def test_stops_mid_batch_at_building_limit(self):
        task = MagicMock()
        task.MAX_SCROLLS = 5
        task.MAX_BUILDINGS = 3
        task.ROW_COUNT = 2
        task._find_row_buildings.side_effect = [
            {(0, 0): "first"},
            {(0, 0): "skip", (1, 0): "third", (1, 2): "second"},
        ]
        task._scroll_to_next_row_at_end.return_value = False

        HomeBuildingTask.run(task)

        self.assertEqual(task._visit_building.call_args_list, [call("first"), call("second"), call("third")])
        task._scroll_to_next_row_at_end.assert_called_once_with()

    def test_does_not_rescan_when_scroll_stops(self):
        task = MagicMock()
        task.MAX_SCROLLS = 5
        task.MAX_BUILDINGS = 3
        task.ROW_COUNT = 2
        task._find_row_buildings.return_value = {}
        task._scroll_to_next_row_at_end.return_value = True

        HomeBuildingTask.run(task)

        task._find_row_buildings.assert_called_once_with()
        task._visit_building.assert_not_called()

    def test_claim_stops_after_four(self):
        task = MagicMock()
        task.MAX_CLAIMS = 4
        task._wait_click_claim = partial(HomeBuildingTask._wait_click_claim, task)
        task.wait_click_feature.return_value = True
        HomeHatchTask.process_building(task)
        self.assertEqual(task.wait_click_feature.call_count, 4)
        self.assertEqual(task.wait_feature.call_count, 8)


if __name__ == "__main__":
    unittest.main()
