import math
import unittest
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
from ok import Box

from src.core.base_mixin.runtime_mixin import RuntimeMixin
from src.image.kibo_hunt import confirmed_markers, special_kibo_badges, special_kibo_markers
from src.yolo.shiny_detector import shiny_detector
from src.yolo.shiny_views import PAD_COLOR, ShinyLayout, rect_size

FIXTURES = Path(__file__).parent / "fixtures" / "kibo"


def insert(frame, name, x, y, scale=1):
    patch = cv2.imread(str(FIXTURES / (name + ".png")))
    if patch is None:
        raise FileNotFoundError(name)
    if scale != 1:
        patch = cv2.resize(patch, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    h, w = patch.shape[:2]
    frame[y : y + h, x : x + w] = patch


class TestShinyDetector(unittest.TestCase):
    def test_minimap_and_field_each_report_only_the_shiny_beside_an_egg(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        insert(frame, "shiny_minimap_pair", 66, 140)
        # Keep the ordinary field egg from shiny_flash_pair alongside a clearly visible shiny badge.
        insert(frame, "shiny_flash_pair", 600, 400)
        insert(frame, "shiny_gold_ring", 600, 400)
        for size in ((1280, 720), (1920, 1080), (2560, 1440)):
            with self.subTest(size=size):
                image = cv2.cvtColor(cv2.resize(frame, size), cv2.COLOR_BGR2BGRA)
                minimap, field = special_kibo_markers(image)
                self.assertLessEqual(math.dist(minimap, (52, 86)), 3)
                self.assertLessEqual(math.dist(field, (339, 234)), 4)

    def test_badge_over_pink_hair_without_distance_or_hud(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        insert(frame, "shiny_purple_composite", 600, 400)
        hud, ocr = Mock(), Mock()
        (marker,) = confirmed_markers(frame, hud, ocr)
        self.assertLessEqual(math.dist(marker, (345, 250)), 4)
        hud.assert_not_called()
        ocr.assert_not_called()

    def test_hair_and_purple_creature_do_not_trigger(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        insert(frame, "portal_hair", 600, 400)
        insert(frame, "purple_kibo_body", 1100, 640, scale=2)
        for size in ((1280, 720), (1920, 1080), (2560, 1440)):
            with self.subTest(size=size):
                self.assertEqual(list(special_kibo_markers(cv2.resize(frame, size))), [])

    def test_minimap_badge_near_neighboring_hud_button(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        insert(frame, "shiny_near_hud", 0, 0)
        (marker,) = special_kibo_markers(frame)
        self.assertLessEqual(math.dist(marker, (51, 86)), 4)

    def test_minimap_badge_still_visible_beneath_player_arrow(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        insert(frame, "shiny_arrow_overlap", 0, 0)
        (badge,) = special_kibo_badges(frame)
        self.assertTrue(badge.minimap)
        self.assertLessEqual(math.dist(badge.right_ear(), (71, 63)), 6)
        self.assertGreaterEqual(badge.width, 8)
        self.assertGreaterEqual(badge.height, 10)

    def test_field_background_and_team_hud_do_not_trigger(self):
        for name, x, y in (("shiny_false_blue_flower", 260, 550), ("shiny_false_team_hud", 1768, 114)):
            with self.subTest(name=name):
                frame = np.zeros((1080, 1920, 3), np.uint8)
                insert(frame, name, x, y)
                self.assertEqual(list(special_kibo_badges(frame)), [])

    def test_field_badge_remains_visible_with_its_base_obscured(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        insert(frame, "shiny_field_partial_base", 632, 788)
        (badge,) = special_kibo_badges(frame)
        self.assertFalse(badge.minimap)
        self.assertLessEqual(math.dist(badge.right_ear(), (357, 427)), 4)

    def test_minimap_transitions_and_obscured_flashes_do_not_trigger(self):
        for name in ("minimap_question", "minimap_empty_rings", "shiny_arrow_hidden", "shiny_halo"):
            with self.subTest(name=name):
                frame = np.zeros((1080, 1920, 3), np.uint8)
                insert(frame, name, 0, 0)
                self.assertEqual(list(special_kibo_markers(frame)), [])
        with self.subTest(name="shiny_flash_pair_blown_out"):
            frame = np.zeros((1080, 1920, 3), np.uint8)
            insert(frame, "shiny_flash_pair", 600, 400)
            self.assertEqual(list(special_kibo_markers(frame)), [])

    def test_no_frame(self):
        for frame in (None, np.empty((0, 0, 3), np.uint8)):
            self.assertEqual(list(special_kibo_markers(frame)), [])

    def test_task_roi_filters_specialist_boxes_in_original_frame_coordinates(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        insert(frame, "shiny_minimap_pair", 66, 140)
        insert(frame, "shiny_gold_ring", 600, 400)
        task = Mock()
        task.set_yolo_model.return_value = shiny_detector()
        task._is_debug_overlay_enabled.return_value = False
        region = Box(570, 375, 180, 165)
        (hit,) = RuntimeMixin.yolo_detect(task, "shiny", frame=frame, box=region, model_key="shiny")
        self.assertAlmostEqual(hit.x + hit.width * 0.67, 678, delta=8)
        self.assertAlmostEqual(hit.y + hit.height * 0.25, 468, delta=8)
        self.assertEqual(RuntimeMixin.yolo_detect(task, "shiny", frame=frame, conf=1, model_key="shiny"), [])

    def test_native_minimap_crop_and_field_mask_share_exact_bounds(self):
        layout = ShinyLayout(1920, 1080)
        frame = np.full((1080, 1920, 3), 37, dtype=np.uint8)
        crop = layout.minimap_view(frame)
        self.assertTrue(np.shares_memory(frame, crop))
        self.assertEqual(layout.minimap_rect, (17, 0, 273, 256))
        self.assertEqual(crop.shape[:2], (256, 256))
        field = layout.field_view(frame)
        expected = np.full((540, 960, 3), 37, dtype=np.uint8)
        expected[:128, 8:136] = PAD_COLOR
        np.testing.assert_array_equal(field, expected)
        self.assertTrue((frame == 37).all())

    def test_ultrawide_bgra_preserves_aspect_and_source_coordinates(self):
        layout = ShinyLayout(2560, 1080)
        self.assertEqual(layout.minimap_rect, (17, 0, 273, 256))
        frame = np.zeros((1080, 2560, 4), np.uint8)
        self.assertEqual(layout.minimap_view(frame).shape, (256, 256, 3))
        field = layout.field_view(frame)
        self.assertEqual(field.shape, (405, 960, 3))
        self.assertEqual(rect_size(*layout.field_size), (960, 416))
        sx, sy, ox, oy = layout.to_reference(True)
        self.assertEqual((128 * sx + ox, 123 * sy + oy), (145 * 960 / 2560, 61.5))
