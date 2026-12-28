"""BaseGameTask.handle_confirm 统一确认弹窗处理（含「本次登录不再提示」选择框，禁用 OCR）单元测试。"""

import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
from ok.feature.FeatureSet import FeatureSet

from src.config import config
from src.core.base_game_task import BaseGameTask
from src.data.feature_list import FeatureList

ROOT = Path(__file__).resolve().parents[1]
OK_TEMPLATES = ROOT / "ok_templates"
FIXTURES = ROOT / "tests" / "fixtures"

NON_CONFIRM_EXCEPTIONS = {
    "0.png",
    "screenshot_20260915_215005.png",
    "screenshot_20260916_022346.png",
    "screenshot_20260925_124000.png",
    "screenshot_20261126_123546.png",
    "screenshot_20261126_123650.png",
}


def _read(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    assert image is not None, f"无法读取测试样本: {path}"
    return image


def _paste(path: Path, x: int, y: int, width: int = 1920, height: int = 1080) -> np.ndarray:
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    crop = _read(path)
    h, w = crop.shape[:2]
    canvas[y : y + h, x : x + w] = crop
    return canvas


class TestHandleConfirm(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # ty: ignore[invalid-argument-type]  ok-script 3.0.36 FeatureSet.__init__ 漏标 str | None
        cls.features = FeatureSet(debug=False, coco_json=None, **config["template_matching"])
        cls.update_popup = _read(OK_TEMPLATES / "0.png")
        cls.announce_popup = _read(OK_TEMPLATES / "screenshot_20260915_215005.png")
        cls.mail_popup = _read(OK_TEMPLATES / "screenshot_20260925_124000.png")
        cls.skip_unchecked = _read(OK_TEMPLATES / "screenshot_20261126_123546.png")
        cls.skip_checked = _read(OK_TEMPLATES / "screenshot_20261126_123650.png")
        cls.hatch_cn_unchecked = _paste(FIXTURES / "home_hatch" / "card_prompt.png", 515, 470)
        cls.hatch_cn_checked = cls.hatch_cn_unchecked.copy()
        rem_cn = _read(FIXTURES / "home_hatch" / "remembered.png")
        cls.hatch_cn_checked[537 : 537 + rem_cn.shape[0], 865 : 865 + rem_cn.shape[1]] = rem_cn
        cls.hatch_jp_unchecked = _paste(FIXTURES / "home_hatch" / "card_prompt_jp.png", 515, 470)
        cls.hatch_jp_checked = cls.hatch_jp_unchecked.copy()
        rem_jp = _read(FIXTURES / "home_hatch" / "remembered_jp.png")
        cls.hatch_jp_checked[550 : 550 + rem_jp.shape[0], 817 : 817 + rem_jp.shape[1]] = rem_jp
        cls.particle_popup = _paste(FIXTURES / "home_harvest" / "particle_limit_popup.png", 632, 540, 2560, 1440)
        cls.sale_unchecked = _paste(FIXTURES / "home_orders" / "sale_prompt.webp", 518, 450)
        cls.chiyo_scene_unchecked = _read(FIXTURES / "chiyo" / "scene.webp")
        cls.chiyo_restart = _read(FIXTURES / "chiyo" / "restart.webp")

    def make_task(self, frame: np.ndarray | None) -> tuple[BaseGameTask, Mock, Mock]:
        executor = Mock(feature_set=self.features, frame=frame, pause_start=None, exit_event=None)
        if frame is not None:
            executor.method.height, executor.method.width = frame.shape[:2]
        else:
            executor.method.height, executor.method.width = 1080, 1920
        executor.device_manager.supported_ratio = 16 / 9
        task = BaseGameTask(executor, Mock(tr=str))
        click = Mock(return_value=True)
        ocr = Mock(side_effect=AssertionError("handle_confirm 禁止调用 OCR"))
        task.click = click
        task.ocr = ocr
        return task, click, ocr

    def test_unchecked_checkbox_clicks_checkbox_and_returns_true(self):
        samples = (
            ("skip_cn", self.skip_unchecked),
            ("hatch_cn", self.hatch_cn_unchecked),
            ("hatch_jp", self.hatch_jp_unchecked),
            ("sale_cn", self.sale_unchecked),
            ("chiyo_jp_long_label", self.chiyo_scene_unchecked),
        )
        for label, frame in samples:
            for size in ((1280, 720), (1600, 900), (1920, 1080), (2560, 1440), (3840, 2160)):
                with self.subTest(sample=label, size=size):
                    scaled = cv2.resize(frame, size)
                    task, click, ocr = self.make_task(scaled)
                    self.assertEqual(task.confirm_dialog_action(scaled), "checkbox")
                    self.assertIs(task.handle_confirm(scaled), True)
                    click.assert_called_once()
                    self.assertEqual(click.call_args.args[0].name, FeatureList.dialog_remember_uncheck)
                    ocr.assert_not_called()

    def test_checked_checkbox_and_no_checkbox_click_confirm_and_return_true(self):
        samples = (
            ("update_popup", self.update_popup, FeatureList.confirm_button),
            ("announce_popup", self.announce_popup, FeatureList.confirm_button_2),
            ("mail_popup", self.mail_popup, FeatureList.confirm_button_2),
            ("particle_popup", self.particle_popup, FeatureList.confirm_button_2),
            ("chiyo_restart", self.chiyo_restart, FeatureList.confirm_button_2),
            ("skip_checked", self.skip_checked, FeatureList.confirm_button_2),
            ("hatch_cn_checked", self.hatch_cn_checked, FeatureList.confirm_button_2),
            ("hatch_jp_checked", self.hatch_jp_checked, FeatureList.confirm_button_2),
        )
        for label, frame, expected_feature in samples:
            for size in ((1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)):
                with self.subTest(sample=label, size=size):
                    scaled = cv2.resize(frame, size)
                    task, click, ocr = self.make_task(scaled)
                    self.assertEqual(task.confirm_dialog_action(scaled), "confirm")
                    self.assertIs(task.handle_confirm(scaled), True)
                    click.assert_called_once()
                    self.assertEqual(click.call_args.args[0].name, expected_feature)
                    ocr.assert_not_called()

    def test_ambiguous_checkbox_returns_false_without_clicking(self):
        ambiguous = self.hatch_cn_checked.copy()
        region = (slice(537, 575), slice(865, 910))
        ambiguous[region] = cv2.addWeighted(self.hatch_cn_checked[region], 0.5, self.hatch_cn_unchecked[region], 0.5, 0)
        task, click, _ = self.make_task(ambiguous)
        self.assertEqual(task.confirm_dialog_action(ambiguous), "ambiguous")
        self.assertIs(task.handle_confirm(ambiguous), False)
        click.assert_not_called()

        with patch.object(
            task, "_find_confirm_remember_icon", side_effect=[Mock(confidence=0.72), Mock(confidence=0.69)]
        ):
            self.assertIs(task.handle_confirm(self.hatch_cn_checked), False)
        click.assert_not_called()

    def test_blurred_and_noisy_checked_icons_still_confirm_without_untoggling(self):
        blurred = self.hatch_cn_checked.copy()
        blurred[537:575, 865:910] = cv2.GaussianBlur(blurred[537:575, 865:910], (11, 11), 1.6)

        noisy = self.hatch_cn_checked.copy()
        icon = noisy[546:566, 879:900]
        noise = (np.indices(icon.shape[:2]).sum(axis=0) % 2 * 2 - 1) * 90
        icon[:] = np.clip(icon + noise[:, :, None], 0, 255)

        for label, frame in (("blurred", blurred), ("noisy", noisy)):
            with self.subTest(case=label):
                task, click, _ = self.make_task(frame)
                self.assertIs(task.handle_confirm(frame), True)
                click.assert_called_once()
                self.assertEqual(click.call_args.args[0].name, FeatureList.confirm_button_2)

    def test_none_frame_blank_frame_and_rejected_click_return_false(self):
        blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
        task, click, _ = self.make_task(blank)
        self.assertIsNone(task.confirm_dialog_action(None))
        self.assertIs(task.handle_confirm(None), False)
        self.assertIsNone(task.confirm_dialog_action(blank))
        self.assertIs(task.handle_confirm(blank), False)
        click.assert_not_called()

        rejected, rejected_click, _ = self.make_task(self.skip_unchecked)
        rejected_click.return_value = False
        self.assertIs(rejected.handle_confirm(self.skip_unchecked), False)
        rejected_click.assert_called_once()

    def test_no_false_positives_on_non_confirm_templates_or_chiyo_claimed_rows(self):
        for path in sorted(OK_TEMPLATES.glob("*.png")):
            if path.name in NON_CONFIRM_EXCEPTIONS:
                continue
            frame = _read(path)
            task, click, _ = self.make_task(frame)
            with self.subTest(image=path.name):
                self.assertIs(task.handle_confirm(frame), False)
                click.assert_not_called()
        for name in ("all_challenges.webp", "all_daily.webp", "claimed_rows.webp"):
            frame = _read(FIXTURES / "chiyo" / name)
            task, click, _ = self.make_task(frame)
            with self.subTest(chiyo=name):
                self.assertIs(task.handle_confirm(frame), False)
                click.assert_not_called()


if __name__ == "__main__":
    unittest.main()
