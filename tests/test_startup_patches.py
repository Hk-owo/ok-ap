import json
import re
import runpy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from ok import Box, og
from ok.core.screenshot import Screenshot
from ok.task.task import OCR
from ok.task.TaskExecutor import TaskExecutor

from src.patches import no_frame_task_patch, ocr_text_fix_patch, screenshot_sidecar_patch, startup_patches
from src.patches.screenshot_sidecar import sidecar_path_of


class TestStartupPatches(unittest.TestCase):
    def test_config_installs_only_early_startup_patches(self):
        with (
            patch.object(
                startup_patches, "install_early_startup_patches", wraps=startup_patches.install_early_startup_patches
            ) as early,
            patch("src.patches.language_patch.install_language_patch") as language,
            patch("src.patches.window_capture_patch.install_window_capture_patch") as capture,
            patch.object(startup_patches, "install_startup_patches") as late,
        ):
            runpy.run_path(str(Path(__file__).parents[1] / "src" / "config.py"))

        early.assert_called_once_with()
        language.assert_called_once_with()
        capture.assert_called_once_with()
        late.assert_not_called()

    def test_frameless_task_skips_capture_and_preserves_scene_until_next_task(self):
        with (
            patch.object(no_frame_task_patch, "_PATCH_INSTALLED", False),
            patch.object(TaskExecutor, "next_frame") as capture,
            patch.object(TaskExecutor, "reset_scene") as reset,
        ):
            no_frame_task_patch.install_no_frame_task_patch()
            executor = object.__new__(TaskExecutor)
            executor.current_task = SimpleNamespace(needs_frame=False)
            with patch.object(executor, "check_enabled") as check:
                self.assertIsNotNone(executor.next_frame(time_out=4))
                executor.reset_scene()
                executor.reset_scene(check_enabled=False)
                check.assert_called_once_with()
                capture.assert_not_called()
                reset.assert_not_called()
            executor.current_task = SimpleNamespace()
            self.assertIs(executor.next_frame(time_out=4), capture.return_value)
            executor.reset_scene()
            capture.assert_called_once_with(executor, 4)
            reset.assert_called_once_with(executor, True)

    def test_ocr_expands_translated_patterns_and_respects_executor_override(self):
        with (
            patch.object(ocr_text_fix_patch, "_PATCH_INSTALLED", False),
            patch.object(ocr_text_fix_patch, "_GLOBAL_CHAR_CONFUSION", {}),
            patch.object(OCR, "fix_match_regex", OCR.fix_match_regex),
        ):
            ocr_text_fix_patch.install_ocr_text_fix_patch()
            executor = object.__new__(TaskExecutor)
            executor.scene = None
            task = OCR(executor, None)
            translation = Mock()
            translation.gettext.return_value = r"^千锤\d+$"
            executor.ocr_po_translation = translation
            (pattern,) = task.fix_match_regex(re.compile("commission"))
            self.assertRegex("十锤42", pattern)
            self.assertRegex("千锤42", pattern)
            self.assertNotRegex("十锤", pattern)
            executor.ocr_po_translation = None
            with patch.object(executor, "ocr_char_confusion", {"千": ("仟",)}, create=True):
                self.assertEqual(task.fix_match_regex("千锤"), ["千锤", "仟锤"])

    def test_screenshot_writes_crop_relative_boxes_and_only_one_image(self):
        with (
            TemporaryDirectory() as folder,
            patch.object(og, "config", {}),
            patch.object(screenshot_sidecar_patch, "_PATCH_INSTALLED", False),
            patch.object(Screenshot, "generate_screen_shot", Screenshot.generate_screen_shot),
        ):
            screenshot_sidecar_patch.install_screenshot_sidecar_patch()
            writer = object.__new__(Screenshot)
            frame = np.zeros((20, 30, 3), dtype=np.uint8)
            boxes = {"target": ([Box(13, 24, 5, 6)], 0, (0, 255, 0, 255))}
            path = writer.generate_screen_shot(frame, boxes, folder, "test", True, Box(10, 20, 30, 20))
            assert path is not None
            self.assertEqual(list(Path(folder).glob("*.png")), [Path(path)])
            data = json.loads(sidecar_path_of(path).read_text(encoding="utf-8"))
            self.assertEqual(data["image"], Path(path).name)
            (box,) = data["boxes"]
            self.assertEqual((box["x"], box["y"], box["width"], box["height"]), (3, 4, 5, 6))
            plain = writer.generate_screen_shot(frame, boxes, folder, "plain", False, None)
            assert plain is not None
            self.assertFalse(sidecar_path_of(plain).exists())
