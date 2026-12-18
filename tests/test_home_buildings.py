"""Building identity must be available from one frame, even during a work cycle."""

import unittest
from functools import cache
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
from ok import WaitFailedException

from src.data.home_buildings import HomeBuilding
from src.data.home_recipes import RECIPES_BY_BUILDING
from src.data.page import page_home, page_main, page_menu
from src.home.buildings import BuildingNavigator
from src.image.home_buildings import building_grid_clear, find_building_cards, matches_building_detail
from tools.game_cdn import GameResources
from tools.home.buildings import BuildingCatalog
from tools.home.tables import HomeTables
from tools.home.textures import HomeTextures

ROOT = Path(__file__).resolve().parents[1]
GRIDS = {
    "home_buildings_idle": (
        "hatch_station cooking_pot resonance elemental_kiln",
        "mill forge workshop tannery",
        "weavery smeltery cooking_shop alchemy",
    ),
    "home_hatch_list": (
        "cooking_pot furnace wind_copper_mine elemental_altar",
        "alchemy feeding_point hatch_station elemental_kiln",
    ),
    "screenshot_20261127_221128": (
        "workbench starlight_mine orchard resonance",
        "cooking_pot furnace alchemy wind_copper_mine",
    ),
    "screenshot_20261213_010652": (
        "tanning_table mill wind_copper_mine spinning_wheel",
        "forge furnace workshop smeltery",
    ),
}


def read(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)


@cache
def _original_frames():
    # Never download game packs during unit tests. A normal extraction populates this cache.
    resources = GameResources("cn")
    missing = unittest.SkipTest("Source frames require the local CN cache from tools/extract_home.py")
    with patch("tools.game_cdn.requests.get", side_effect=missing):
        catalog = BuildingCatalog(HomeTables(resources.archive, resources.archive.languages[0]))
        source = HomeTextures(resources)
        frames = {}
        for building in HomeBuilding:
            if building.template and building.template not in frames:
                row = catalog.records[building.game_id]
                frames[building.template] = source.sprites(row["icon"], row.get("animation"))
        return frames


def sprites(building):
    return _original_frames()[building.template]


def render(frame, sprite):
    rgba = cv2.resize(sprite, (124, 112))
    alpha = rgba[:, :, 3:] / 255
    patch = frame[356:468, 242:366]
    patch[:] = rgba[:, :, :3] * alpha + (95, 193, 145) * (1 - alpha)
    return patch


class BuildingScrollTest(unittest.TestCase):
    def scroll(self, frames):
        task = Mock()
        task.loop.return_value = frames
        task.is_loading_screen.side_effect = lambda f: f == "loading"
        task.box_of_screen.return_value.crop_frame.side_effect = lambda f: f
        nav = BuildingNavigator(task)
        task.active_time.side_effect = (i * 0.25 for i in range(100))
        self.task = task
        with (
            patch.object(nav, "list_ready", side_effect=lambda f: f != "unknown"),
            patch("src.home.buildings.building_grid_sample", side_effect=lambda f: np.full((10, 10), f, np.uint8)),
        ):
            return nav.scroll(down=True, ticks=9)

    def test_retry_then_wait_for_settled_grid(self):
        self.assertFalse(self.scroll([0, 0, 0, 0, 0, 100, 255, 255]))
        self.assertEqual(self.task.scroll_relative.call_count, 3)
        self.task.scroll_relative.assert_called_with(0.5, 0.5, -9, after_sleep=0)

    def test_animated_first_page_then_downward_scan(self):
        frame = read(ROOT / "ok_templates/home_buildings_idle.png")
        animated = frame.copy()
        animated[240:350, 255:365] = 0
        animated[530:650, 955:1065] = 255
        moved = np.roll(frame, -307, axis=0)
        task = Mock()
        task.is_loading_screen.return_value = False
        task.active_time.side_effect = (i * 0.25 for i in range(100))
        task.loop.side_effect = [[frame, animated] * 4, [animated, moved, moved]]
        task.box_of_screen.return_value.crop_frame.side_effect = lambda f: f[131:939, 169:1535]
        nav = BuildingNavigator(task)
        with patch.object(nav, "list_ready", return_value=True):
            nav.seek(nav.MAX_SCROLLS + 1, 0)
            self.assertFalse(nav.scroll(down=True, ticks=9))
        self.assertEqual([c.args[2] for c in task.scroll_relative.call_args_list], [100, 100, 100, -9])

    def test_boundary_and_missing_grid(self):
        self.assertTrue(self.scroll([0] * 8))
        self.assertEqual(self.task.scroll_relative.call_count, 3)
        with self.assertRaises(WaitFailedException):
            self.scroll([0, 100, None, "loading", "unknown", 100])
        self.task.scroll_relative.assert_called_once()


class BuildingOverlapTest(unittest.TestCase):
    @staticmethod
    def grid(rows, shift=0, progress=0):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        for row, key in enumerate(rows):
            y = 145 + 307 * row + shift
            for col, x in enumerate((241, 588, 935, 1282)):
                frame[y + 6 : y + 118, x : x + 124] = (40 * key, 40 * col, 100)
                frame[y + 20 : y + 83, x + 10 * key : x + 10 * key + 28] = 240
                frame[y + 135 : y + 158, x : x + 124] = progress
        return frame

    def test_continuous_scroll(self):
        from src.image.home_buildings import building_scroll_offset

        prev = self.grid((0, 1, 2))
        for moved in range(3):
            for shift in (-50, -33, -4, 0, 4, 33, 50):
                dy = moved * 307 - shift
                if dy < 0:
                    continue
                curr = self.grid(range(moved, moved + 3), shift, 255)
                for frame in (curr, cv2.resize(curr, (1280, 720))):
                    with self.subTest(dy=dy, size=frame.shape):
                        measured = building_scroll_offset(prev, frame)
                        assert measured is not None
                        self.assertAlmostEqual(measured, dy, delta=1)
        self.assertIsNone(building_scroll_offset(prev, self.grid((3, 4, 5))))
        for bad in (None, Mock(), np.zeros_like(prev), np.zeros((0, 0, 3), np.uint8), np.zeros((2, 2), np.uint8)):
            self.assertIsNone(building_scroll_offset(prev, bad))
            self.assertIsNone(building_scroll_offset(bad, prev))

    def test_fractional_pages_and_bottom(self):
        from src.image.home_buildings import building_scroll_offset

        frame = cv2.resize(read(ROOT / "ok_templates/home_buildings_idle.png"), (2560, 1440))
        total = 0
        for shift in (278, 160, 53, 0):
            current = np.roll(frame, -shift, axis=0)
            dy = building_scroll_offset(frame, current)
            assert dy is not None
            self.assertAlmostEqual(dy, shift * 0.75, delta=1)
            total += dy
            frame = current
        self.assertAlmostEqual(total, 368.25, delta=2)

    def test_building_scroll_offset_real_screenshots(self):
        from src.image.home_buildings import building_scroll_offset

        a = read(ROOT / "ok_templates/home_buildings_idle.png")
        b = read(ROOT / "ok_templates/home_hatch_list.png")
        c = read(ROOT / "ok_templates/screenshot_20261127_221128.png")
        d = read(ROOT / "ok_templates/screenshot_20261213_010652.png")

        self.assertEqual(building_scroll_offset(a, a), 0)
        for x, y in ((a, b), (a, c), (b, c), (c, d)):
            with self.subTest(pair=f"{x.shape}->{y.shape}"):
                self.assertIsNone(building_scroll_offset(x, y))

        for shift in (33, 40, 120, 208, 340, 581):
            expected = shift * 1080 / a.shape[0]
            with self.subTest(shift=shift):
                shifted = np.zeros_like(a)
                shifted[:-shift] = a[shift:]
                measured = building_scroll_offset(a, shifted)
                assert measured is not None
                self.assertAlmostEqual(measured, expected, delta=1)
                # Corrupt one card in row 0 to simulate animated flames/sparks.
                noisy = shifted.copy()
                noisy[118:230, 241:365] = np.random.default_rng(42).integers(256, size=(112, 124, 3), dtype=np.uint8)
                measured = building_scroll_offset(a, noisy)
                assert measured is not None
                self.assertAlmostEqual(measured, expected, delta=1)


class BuildingRecognitionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Some IDs reference exactly the same art. Count each distinct appearance once.
        cls.appearances = {}
        for building in HomeBuilding:
            if building.template:
                cls.appearances.setdefault(building.template, building)
        cls.addClassCleanup(_original_frames.cache_clear)
        cls.worker = read(ROOT / "tests/fixtures/home_orders/assigned_smeltery.png")[26:113, 188:234, :3]
        cls.harvest = read(ROOT / "ok_templates/screenshot_20261127_221128.png")[198:252, 573:639, :3]

    def test_real_grids_include_obstructed_cells_and_no_extra_matches(self):
        for name, rows in GRIDS.items():
            frame = read(ROOT / f"ok_templates/{name}.png")
            expected = [((i, j), key) for i, row in enumerate(rows) for j, key in enumerate(row.split())]
            for height in (720, 1080, 1440, 2160):
                with self.subTest(name=name, height=height):
                    screen = cv2.resize(frame, (height * 16 // 9, height))
                    self.assertTrue(building_grid_clear(screen))
                    found = []
                    for building in self.appearances.values():
                        for cell, box in find_building_cards(screen, building).items():
                            found.append((cell, building.value))
                            self.assertAlmostEqual(box.center()[0] * 1080 / height, 303 + 347 * cell[1], delta=4)
                    self.assertCountEqual(found, expected)

    def test_real_book_screens_match_only_the_expected_production_building(self):
        for path in (ROOT / "ok_templates").glob("home_recipes_*.png"):
            with self.subTest(path=path.name):
                frame = read(path)
                found = [b for b in RECIPES_BY_BUILDING if matches_building_detail(frame, b)]
                self.assertEqual(len(found), 1)
                self.assertTrue(path.name.startswith(f"home_recipes_{found[0].value}_"), found)

    def test_equipment_and_collection_books_distinguish_shared_mine_sprites(self):
        for expected in [HomeBuilding.FORGE, *(b for b in HomeBuilding if b.collection_layout)]:
            sample = read(ROOT / "tests/fixtures/home_buildings" / f"{expected.value}.png")
            frame = np.zeros((1080, 1920, 3), np.uint8)
            x, y = (88, 420) if expected == HomeBuilding.FORGE else (288, 264)
            frame[y : y + sample.shape[0], x : x + sample.shape[1]] = sample
            for height in (720, 1080, 1440, 2160):
                with self.subTest(expected=expected, height=height):
                    screen = cv2.resize(frame, (height * 16 // 9, height))
                    found = [b for b in HomeBuilding if matches_building_detail(screen, b)]
                    self.assertEqual(found, [expected])
            if expected.preview_icon:
                # An ambiguous mineral pile alone is not enough to identify its ore.
                frame[540:650, 290:408] = 0
                self.assertFalse(matches_building_detail(frame, expected))

    def test_all_static_icons_and_every_animation_phase(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        for building in HomeBuilding:
            if not building.template:
                self.assertEqual(find_building_cards(frame, building), {})
                self.assertFalse(matches_building_detail(frame, building))
                continue
            for index, sprite in enumerate(sprites(building)):
                with self.subTest(building=building, phase=index):
                    patch = render(frame, sprite)
                    self.assertTrue(find_building_cards(frame, building))
                    clean = patch.copy()
                    patch[25:, 78:] = self.worker
                    self.assertTrue(find_building_cards(frame, building), "worker")
                    patch[:] = clean
                    patch[:54, :66] = self.harvest
                    self.assertTrue(find_building_cards(frame, building), "harvest")

    def test_small_occluded_sprites_survive_downscaling(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        for building, phase in (
            (HomeBuilding.ARMOR_SHOP, 0),
            (HomeBuilding.FORGE, 7),
            (HomeBuilding.HATCH_STATION, 29),
            (HomeBuilding.WIND_COPPER_MINE, 2),
            (HomeBuilding.ORCHARD, 3),
        ):
            sprite = sprites(building)[phase]
            with self.subTest(building=building):
                patch = render(frame, sprite)
                if building == HomeBuilding.ORCHARD:
                    patch[:54, :66] = self.harvest
                else:
                    patch[25:, 78:] = self.worker
                self.assertTrue(find_building_cards(cv2.resize(frame, (1280, 720)), building))

    def test_shared_effects_and_similar_roofs_do_not_identify_other_buildings(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        for group in (
            (HomeBuilding.STARLIGHT_MINE, HomeBuilding.WIND_COPPER_MINE),
            (HomeBuilding.WORKSHOP, HomeBuilding.ARMOR_SHOP, HomeBuilding.FORGE),
            (HomeBuilding.FURNACE, HomeBuilding.SMELTERY),
        ):
            for source in group:
                for index, sprite in enumerate(sprites(source)):
                    render(frame, sprite)
                    for other in group:
                        if source != other:
                            with self.subTest(source=source, other=other, phase=index):
                                self.assertFalse(find_building_cards(frame, other))

    def test_occluders_alone_and_missing_frames_are_not_buildings(self):
        frame = np.full((1080, 1920, 3), (95, 193, 145), np.uint8)
        frame[381:468, 320:366] = self.worker
        frame[356:410, 242:308] = self.harvest
        for building in self.appearances.values():
            with self.subTest(building=building):
                self.assertFalse(find_building_cards(frame, building))
                self.assertFalse(matches_building_detail(None, building))
                self.assertFalse(find_building_cards(None, building))


class BuildingNavigationTests(unittest.TestCase):
    def setUp(self):
        self.task = Mock()
        self.task.is_loading_screen.side_effect = lambda frame: frame == "loading"
        self.task._ui_page_appear_in_frame.side_effect = lambda page, frame: page is frame
        self.task.active_time.side_effect = iter(range(30))
        self.nav = BuildingNavigator(self.task)
        self.nav._list_marker = Mock(side_effect=lambda frame: frame in ("grid", "fade"))
        self.nav._queue_marker = Mock(return_value=True)
        self.enterContext(patch("src.home.buildings.building_grid_clear", side_effect=lambda frame: frame == "grid"))
        self.enterContext(
            patch("src.home.buildings.matches_building_detail", side_effect=lambda frame, _: frame == "detail")
        )

    def test_outer_pages_override_all_building_markers(self):
        self.nav._list_marker = Mock(return_value=True)
        self.nav._detail_marker = Mock(return_value=True)
        for frame in (None, "loading", page_menu, page_main, page_home):
            self.assertFalse(self.nav.queue_visible(frame))
            self.assertFalse(self.nav.list_visible(frame))
            self.assertFalse(self.nav._detail_visible(frame))
        self.nav._list_marker.assert_not_called()
        self.nav._detail_marker.assert_not_called()

    def test_inventory_exit_and_fading_list_never_receive_escape(self):
        self.assertFalse(self.nav._detail_visible("transition"))
        self.task.loop.return_value = [page_menu, None, "loading", "transition", page_home, "fade", "fade", "grid"]
        self.nav.ensure_list()
        self.task.ui_ensure.assert_called_once_with(page_home, time_out=10)
        self.task.click_box.assert_called_once()
        self.task.send_key.assert_not_called()

    def test_close_recovers_from_main_after_lost_inputs(self):
        self.task.loop.return_value = ["detail"] * 3 + [page_main, page_home, "grid"]
        self.nav.close()
        self.assertEqual(self.task.send_key.call_count, 3)
        self.task.ui_ensure.assert_called_once_with(page_home, time_out=10)
        self.task.click_box.assert_called_once()

    def test_leave_retries_only_on_ready_grid(self):
        self.task.loop.return_value = ["grid", "grid", "fade", "transition", "grid", page_home]
        self.nav.leave_list()
        self.assertEqual(self.task.send_key.call_count, 3)
        self.task.click_box.assert_not_called()

    def test_unknown_frames_time_out_without_input(self):
        self.task.loop.return_value = [None, "loading", "transition", "fade"]
        with self.assertRaises(WaitFailedException):
            self.nav.ensure_list()
        self.task.send_key.assert_not_called()
        self.task.ui_ensure.assert_not_called()
        self.task.click_box.assert_not_called()
