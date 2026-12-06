import unittest

import cv2
import numpy as np

from src.image.combat_flash import read_combat_flash


class TestCombatFlash(unittest.TestCase):
    YELLOW = (20, 207, 255)
    RED = (20, 20, 255)

    def cross(self, x, y, color, *, left=True):
        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        cv2.line(frame, (x - 78 if left else x, y), (x + 78, y), color, 2)
        cv2.line(frame, (x, y - 78), (x, y + 78), color, 2)
        return frame

    def test_yellow_cross_with_one_arm_clipped_at_each_screen_edge(self):
        for center in ((24, 270), (935, 270), (480, 24), (480, 515)):
            with self.subTest(center=center):
                frame = self.cross(*center, self.YELLOW)
                self.assertEqual(read_combat_flash(frame), "yellow")
                self.assertEqual(read_combat_flash(cv2.resize(frame, (1920, 1080))), "yellow")

    def test_incomplete_yellow_shapes_without_enough_evidence_are_ignored(self):
        self.assertIsNone(read_combat_flash(self.cross(480, 270, self.YELLOW, left=False)))
        self.assertIsNone(read_combat_flash(self.cross(24, 270, self.YELLOW, left=False)))
        self.assertIsNone(read_combat_flash(self.cross(24, 24, self.YELLOW)))
        ring = np.zeros((540, 960, 3), dtype=np.uint8)
        cv2.circle(ring, (24, 270), 68, self.YELLOW, 2)
        self.assertIsNone(read_combat_flash(ring))

    def test_yellow_cross_with_four_detectable_arms_near_edge(self):
        for x in (50, 51, 60, 63, 64):
            with self.subTest(x=x):
                self.assertEqual(read_combat_flash(self.cross(x, 270, self.YELLOW)), "yellow")

    def test_complete_flashes_still_match_and_partial_red_is_ignored(self):
        for color, expected in ((self.RED, "red"), (self.YELLOW, "yellow")):
            with self.subTest(expected=expected):
                self.assertEqual(read_combat_flash(self.cross(480, 270, color)), expected)
        self.assertIsNone(read_combat_flash(self.cross(24, 270, self.RED)))
