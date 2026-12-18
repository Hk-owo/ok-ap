"""Planner instance counts and indexed visits must use the same grid traversal."""

import unittest
from unittest.mock import Mock, call, patch

import numpy as np

from src.home.planning.data.state import MissingFacts
from src.home.planning.execution.buildings import HomeReader
from src.home.planning.execution.production_executor import ProductionExecutor
from src.home.production import QUEUE_CAPACITY


def card(y):
    box = Mock()
    box.center.return_value = (404, y)
    return box


class BuildingScanTest(unittest.TestCase):
    def setUp(self):
        self.task = Mock()
        self.production = ProductionExecutor(self.task, {}, {})
        self.reader = HomeReader(self.task, {}, {}, self.production)

    def test_overlapping_furnaces_and_late_workshop_in_one_pass(self):
        first = np.random.default_rng(42).integers(256, size=(1080, 1920, 3), dtype=np.uint8)
        last = np.roll(first, -307 - 33, axis=0)
        with patch("src.home.buildings.BuildingNavigator") as navigator:
            nav = navigator.return_value
            nav.list_frame.side_effect = [first, last, last.copy()]
            nav.scroll.side_effect = [False, False]
            nav.cards.side_effect = [
                {(2, 0): card(820), (2, 1): card(820)},
                {},
                {(1, 0): card(480), (1, 1): card(480)},
                {(1, 2): card(480)},
            ]
            slots, counts, _ = self.reader.scan_buildings(["furnace", "workshop"])
        self.assertEqual(counts, {"furnace": 2, "workshop": 1})
        self.assertEqual(len(slots["furnace"]), 2 * QUEUE_CAPACITY)
        self.assertEqual(
            self.production.positions,
            {("furnace", 0): (0, 1, 820), ("furnace", 1): (0, 0, 820), ("workshop", 0): (1, 2, 480)},
        )
        nav.ensure_list.assert_called_once()
        nav.open.assert_not_called()

    def test_missing_middle_detection_and_late_first_detection(self):
        with (
            patch("src.home.buildings.BuildingNavigator") as navigator,
            patch("src.image.home_buildings.building_scroll_offset", return_value=307),
        ):
            nav = navigator.return_value
            nav.list_frame.return_value.shape = (1080, 1920, 3)
            nav.scroll.side_effect = [False, False, True]
            nav.cards.side_effect = [
                {(2, 0): card(820)},
                {(1, 1): card(513)},
                {(0, 0): card(206), (0, 1): card(206), (2, 0): card(820)},
            ]
            slots, counts, _ = self.reader.scan_buildings(["mill"])
        self.assertEqual(counts, {"mill": 3})
        self.assertEqual(len(set(slots["mill"])), 3 * QUEUE_CAPACITY)
        self.assertEqual(
            self.production.positions,
            {("mill", 0): (0, 0, 820), ("mill", 1): (1, 1, 513), ("mill", 2): (2, 0, 820)},
        )
        self.assertEqual(nav.scroll.call_args_list, [call(down=True, ticks=9)] * 3)

    def test_particle_timeout_discards_old_and_partial_positions(self):
        self.production.positions["mill", 0] = (2, 1, 206)
        error = TimeoutError("particle picker")
        with (
            patch("src.home.buildings.BuildingNavigator") as navigator,
            patch.object(self.reader, "_read_particles", side_effect=error),
        ):
            nav = navigator.return_value
            nav.list_frame.return_value.shape = (1080, 1920, 3)
            nav.cards.return_value = {(1, 2): card(480)}
            nav.close.side_effect = TimeoutError("list")
            with self.assertRaises(TimeoutError) as caught:
                self.reader.scan_buildings(["elemental_kiln"], particle_recipes={"elemental_kiln": "1"})
        self.assertIs(caught.exception, error)
        nav.close.assert_called_once()
        self.assertFalse(self.production.positions)

    def test_indexed_visit_stops_at_early_boundary(self):
        self.production.positions["mill", 1] = (2, 1, 206)
        with patch("src.home.planning.execution.production_executor.ProductionVisits") as visits:
            nav = visits.return_value.nav
            nav.scroll.side_effect = [False, True]
            with self.assertRaises(MissingFacts), self.production.indexed_panel("mill", 1):
                self.fail("Unexpected visit")
            self.assertEqual(nav.scroll.call_args_list, [call(down=True, ticks=9)] * 2)
            nav.open.assert_not_called()

    def test_real_coordinates_and_new_same_column_instance(self):
        first = np.random.default_rng(7).integers(256, size=(1440, 2560, 3), dtype=np.uint8)
        with patch("src.home.buildings.BuildingNavigator") as navigator:
            nav = navigator.return_value
            nav.list_frame.side_effect = [np.roll(first, -y, axis=0) for y in (0, 278, 438, 491, 491)]
            nav.scroll.return_value = False
            nav.cards.side_effect = [
                {(1, 0): card(843)},
                {(0, 0): card(565), (1, 0): card(974)},
                {(0, 0): card(405), (1, 0): card(814)},
                {(0, 0): card(352), (1, 0): card(761)},
            ]
            _, counts, _ = self.reader.scan_buildings(["mill"])
            self.assertEqual(counts, {"mill": 2})
            self.assertEqual(self.production.positions["mill", 1], (1, 0, 730.5))

    def test_revisit_across_row_boundary_and_reject_wrong_column_or_row(self):
        self.production.positions["mill", 0] = (0, 1, 450)
        with patch("src.home.planning.execution.production_executor.ProductionVisits") as visits:
            nav = visits.return_value.nav
            nav.list_frame.return_value.shape = (1440, 2560, 3)
            target = card(612)
            nav.cards.return_value = {(0, 0): card(600), (1, 1): target, (2, 1): card(1021)}
            with self.production.indexed_panel("mill", 0):
                self.assertIs(nav.open.call_args.args[1], target)
            del nav.cards.return_value[1, 1]
            with self.assertRaises(MissingFacts), self.production.indexed_panel("mill", 0):
                self.fail("Unexpected visit")
            nav.open.assert_called_once()
