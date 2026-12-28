import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
from ok import Box, WaitFailedException
from ok.feature.FeatureSet import FeatureSet

from src.config import config
from src.core.i18n import ensure_mo_compiled, mo_path_for, read_mo
from src.data.feature_list import FeatureList
from src.data.lang import SUPPORTED_LOCALES
from src.home.hatch import HatchCollector
from src.home.incubate import HatchIncubator, HatchPlacementFailed
from src.home.production import count_idle_slots
from src.image.home_hatch import queue_slot_occupied, scroll_position, special_egg_preview, visible_eggs
from src.tasks.onetime.home_incubate_task import HomeIncubateTask
from tests.test_home_fixtures import screen_executor

ROOT = Path(__file__).resolve().parents[1]


def paste(frame, name, x, y):
    crop = cv2.imread(str(ROOT / "tests/fixtures/home_hatch" / f"{name}.png"))
    assert crop is not None, name
    h, w = crop.shape[:2]
    frame[y : y + h, x : x + w] = crop
    return frame


class HomeIncubateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.features = FeatureSet(debug=False, coco_json="", **config["template_matching"])
        claim = cv2.imread(str(ROOT / "ok_templates/home_hatch_claim.png"))
        assert claim is not None
        cls.claim = cv2.resize(claim, (1920, 1080), interpolation=cv2.INTER_AREA)
        empty = cls.claim.copy()
        empty[168:940, 515:1210] = 220
        empty[540:950, 206:462] = 60
        cls.empty = paste(empty, "empty_slots", 211, 550)
        # 同一座空桩，前四格依次为其他桩孵化中、带标志、其他桩排队中、可用。
        cls.other = paste(empty.copy(), "other_station", 530, 184)
        cls.queued = paste(cls.other.copy(), "other_queue", 530, 184)
        cls.ready = paste(cls.queued.copy(), "available", 910, 184)
        cls.ready[184:325, 775:901] = cls.other[184:325, 775:901]
        paste(cls.ready, "card_cost", 1270, 300)
        paste(cls.ready, "start_button", 1470, 866)
        cls.prompt = paste(np.zeros_like(cls.claim), "card_prompt", 515, 470)
        cls.checked = paste(cls.prompt.copy(), "remembered", 865, 537)
        cls.jp_prompt = paste(np.zeros_like(cls.claim), "card_prompt_jp", 515, 470)
        cls.jp_checked = paste(cls.jp_prompt.copy(), "remembered_jp", 817, 550)
        cls.started = empty.copy()
        cls.started[550:650, 211:304] = cls.claim[550:650, 211:304]

    def setUp(self):
        executor = screen_executor()
        executor.feature_set = self.features
        self.task = task = HomeIncubateTask(executor, Mock(tr=str))
        task.config = dict(task.default_config)
        task.click = self.click = Mock(return_value=True)
        task.sleep = Mock()
        task.scroll_relative = self.scroll = Mock()
        self.inc = HatchIncubator(task)

    def replay_raid_notice(self, time_out):
        for frame in self.task.loop(time_out, raise_if_time_out=False):
            yield frame, frame is not None and self.inc._notice_visible(frame)

    def replay(self, *frames):
        stream = iter(frames)
        self.task.loop = Mock(side_effect=lambda *args, **kwargs: stream)
        self.task.loop_with_raid_notice = self.replay_raid_notice

    def replay_tracked(self, *frames):
        position = [-1]
        clicked = []

        def stream(*args, **kwargs):
            for index, frame in enumerate(frames):
                position[0] = index
                yield frame

        def click(*args, **kwargs):
            clicked.append((position[0], getattr(args[0], "name", args[0])))
            return True

        self.task.loop = Mock(side_effect=stream)
        self.task.loop_with_raid_notice = self.replay_raid_notice
        self.click.side_effect = click
        return clicked

    def test_registered_default_and_translations(self):
        task = self.task
        self.assertIn([HomeIncubateTask.__module__, HomeIncubateTask.__name__], config["onetime_tasks"])
        self.assertTrue(task.visible)
        self.assertIs(task.config["孵化带特殊标志的蛋"], False)
        ensure_mo_compiled()
        for locale in SUPPORTED_LOCALES:
            catalog = read_mo(mo_path_for(locale, ROOT / "i18n"))
            for key in [task.name, task.description, *task.default_config, *task.config_description.values()]:
                self.assertTrue(catalog.get(key), (locale, key))
        with patch("src.tasks.onetime.home_incubate_task.HatchCollector") as collect:
            task.run()
            collect.assert_called_once_with(task)
            collect.return_value.run.assert_called_once_with()
        task.config["自动孵蛋"] = True
        task.config["孵化带特殊标志的蛋"] = True
        with patch("src.tasks.onetime.home_incubate_task.HatchIncubator") as make:
            task.info_set = Mock()
            task.run()
            make.assert_called_once_with(task, include_special=True)
            make.return_value.run.assert_called_once_with()

    def test_read_marks_queue_and_empty_cells_at_game_resolutions(self):
        for size in ((1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)):
            with self.subTest(size=size):
                eggs = visible_eggs(cv2.resize(self.claim, size))
                self.assertEqual(len(eggs), 22)
                self.assertEqual([i for i, e in enumerate(eggs) if e.busy], [0, 1, 2, 3])
                self.assertEqual([i for i, e in enumerate(eggs) if e.special], [4, 19, 20, 21])
                for i in range(4):
                    self.assertTrue(queue_slot_occupied(cv2.resize(self.claim, size), i))
                    self.assertFalse(queue_slot_occupied(cv2.resize(self.ready, size), i))
        self.assertFalse(visible_eggs(self.empty))

    def test_weak_first_nest_does_not_hide_whole_row(self):
        frame = self.claim.copy()
        # 第二排第一格仅三条扫描线达到定位阈值，其他列能定位整排。
        frame[430:448, 618:631] = 220
        frame[441:444, 618:631] = (80, 170, 220)
        self.assertEqual([e.x for e in visible_eggs(frame) if abs(e.y - 392) < 4], [586, 713, 840, 967, 1094])

    def test_start_button_needs_neither_shelf_selection_nor_card_icon(self):
        ready = paste(self.empty.copy(), "start_button", 1470, 866)
        ready[193:455, 1200:1203] = 181
        self.assertFalse(visible_eggs(ready))
        self.replay(ready, ready, ready, ready, self.started, self.started)
        frame, free = self.inc._queue()
        self.assertTrue(self.inc._select_next(frame, free))
        _, free = self.inc._queue(after_start=4)
        self.assertEqual(free, 3)
        self.click.assert_called_once_with(0.82, 0.838, after_sleep=0)

    def test_special_preview_respects_option_even_when_start_is_visible(self):
        special = self.ready.copy()
        special[438:461, 1260:1325] = (250, 220, 190)
        for size in ((1280, 720), (1920, 1080), (2560, 1440)):
            self.assertTrue(special_egg_preview(cv2.resize(special, size)))
            self.assertFalse(special_egg_preview(cv2.resize(self.ready, size)))
        self.assertFalse(self.inc._ready(special))
        self.inc.include_special = True
        self.assertTrue(self.inc._select_next(special, 4))
        self.click.assert_not_called()

    def test_changed_preview_after_start_cannot_resubmit_on_stale_free_count(self):
        changed = self.ready.copy()
        changed[250:365, 1510:1640] = 0
        self.task.active_time = Mock(side_effect=range(0, 100, 2))
        self.replay(self.ready, self.ready, changed, changed, self.started, self.started)
        self.inc._queue(after_start=4)
        self.click.assert_called_once_with(0.82, 0.838, after_sleep=0)

    def test_only_starts_first_free_unmarked_egg_and_verifies_slot(self):
        self.assertEqual(count_idle_slots(self.task, self.other), 4)
        self.assertEqual(count_idle_slots(self.task, self.started), 3)
        self.task.active_time = Mock(side_effect=range(0, 100, 2))
        self.replay(
            *([self.other] * 4),
            *([self.queued] * 4),
            self.queued,
            self.ready,
            self.ready,
            self.ready,
            self.prompt,
            self.prompt,
            self.checked,
            self.checked,
            self.other,
            self.started,
            None,
            self.started,
            self.started,
        )
        self.assertTrue(self.inc._select_next(self.other, 4))
        _, free = self.inc._queue(after_start=4)
        self.assertEqual(free, 3)
        clicks = [c.args for c in self.click.call_args_list]
        self.assertEqual([round(c[0] * 1920) for c in clicks[:8]], [586] * 3 + [840] * 3 + [967, 1574])
        self.assertEqual(
            [c[0].name for c in clicks[8:]],
            [FeatureList.dialog_remember_uncheck] * 2 + [FeatureList.confirm_button_2] * 2,
        )

    def test_repeated_lost_confirmations_use_handle_confirm_and_relocate_button(self):
        ambiguous = self.checked.copy()
        region = (slice(537, 575), slice(865, 910))
        ambiguous[region] = cv2.addWeighted(self.checked[region], 0.5, self.prompt[region], 0.5, 0)
        self.assertEqual(self.task.confirm_dialog_action(ambiguous), "ambiguous")
        self.task.confirm_dialog_action = Mock(side_effect=AssertionError("由 handle_confirm 统一处理"))
        self.task.handle_confirm = Mock(wraps=self.task.handle_confirm)
        vars(self.task)["queue_context"] = ctx = Mock(pending_review="")
        self.task.active_time = Mock(side_effect=range(100))
        shifted = np.roll(self.checked, 12, axis=0)
        self.replay(
            self.ready, self.ready, self.prompt, None, ambiguous, self.checked, shifted, self.started, self.started
        )
        _, free = self.inc._queue(after_start=4)
        self.assertEqual(free, 3)
        self.assertEqual(ctx.pending_review, "")
        buttons = [c.args[0] for c in self.click.call_args_list[1:]]
        self.assertEqual(
            [b.name for b in buttons], [FeatureList.dialog_remember_uncheck] + [FeatureList.confirm_button_2] * 2
        )
        self.assertEqual(buttons[-1].y - buttons[1].y, 12)
        self.assertEqual(self.task.handle_confirm.call_count, 8)

    def test_confirm_dialog_handles_single_and_wrapped_lines_without_ocr_at_game_resolutions(self):
        ocr_spy = self.enterContext(patch.object(self.task, "ocr", side_effect=AssertionError("确认弹窗不得调用 OCR")))
        for size in ((1280, 720), (1600, 900), (1920, 1080), (2560, 1440), (3840, 2160)):
            self.task.executor.method.width, self.task.executor.method.height = size
            for unchecked, checked, center in (
                (self.prompt, self.checked, (889, 555)),
                (self.jp_prompt, self.jp_checked, (839, 568)),
            ):
                with self.subTest(size=size, center=center):
                    self.click.reset_mock()
                    self.assertTrue(self.task.handle_confirm(cv2.resize(unchecked, size)))
                    first = self.click.call_args.args[0]
                    self.assertEqual(first.name, FeatureList.dialog_remember_uncheck)
                    x, y = first.center()
                    self.assertAlmostEqual(x * 1920 / size[0], center[0], delta=3)
                    self.assertAlmostEqual(y * 1080 / size[1], center[1], delta=3)
                    self.click.reset_mock()
                    self.assertTrue(self.task.handle_confirm(cv2.resize(checked, size)))
                    second = self.click.call_args.args[0]
                    self.assertEqual(second.name, FeatureList.confirm_button_2)
        ocr_spy.assert_not_called()

    def test_noisy_checkbox_does_not_change_confirmation_target(self):
        checked = self.checked.copy()
        icon = checked[546:566, 879:900]
        noise = (np.indices(icon.shape[:2]).sum(axis=0) % 2 * 2 - 1) * 90
        icon[:] = np.clip(icon + noise[:, :, None], 0, 255)
        self.replay(self.ready, self.ready, checked, self.started, self.started)
        self.inc._queue(after_start=4)
        self.assertEqual(self.click.call_count, 2)
        self.assertEqual(self.click.call_args.args[0].name, FeatureList.confirm_button_2)

    def test_delayed_success_does_not_resend_confirmation(self):
        self.task.active_time = Mock(return_value=0.0)
        self.replay(self.ready, self.ready, self.checked, None, self.ready, self.ready, self.started, self.started)
        self.inc._queue(after_start=4)
        self.assertEqual(self.click.call_count, 2)
        self.assertEqual(self.click.call_args.args[0].name, FeatureList.confirm_button_2)

    def test_unchanged_egg_preview_can_retry_after_dialog_closes(self):
        self.task.active_time = Mock(side_effect=range(0, 100, 2))
        clicked = self.replay_tracked(
            self.ready, self.ready, self.checked, self.ready, self.ready, self.checked, self.started, self.started
        )
        _, free = self.inc._queue(after_start=4)
        self.assertEqual(free, 3)
        self.assertEqual(
            clicked, [(1, 0.82), (2, FeatureList.confirm_button_2), (4, 0.82), (5, FeatureList.confirm_button_2)]
        )

    def test_confirmation_recovers_after_loading_notice_and_unknown_frames(self):
        loading = self.jp_checked.copy()
        strips = cv2.imread(str(ROOT / "tests/fixtures/loading/ornaments.png"))
        assert strips is not None
        loading[915:985] = strips[:70]
        notice = self.jp_prompt.copy()
        overlay = cv2.imread(str(ROOT / "tests/fixtures/home_hatch/raid_notice.png"))
        assert overlay is not None
        overlay = cv2.resize(overlay, None, fx=1.5, fy=1.5)
        notice[504 : 504 + overlay.shape[0], : overlay.shape[1]] = overlay
        self.assertTrue(self.inc._notice_visible(notice))
        self.task.active_time = Mock(side_effect=range(100))
        clicked = self.replay_tracked(
            self.ready,
            self.ready,
            self.jp_prompt,
            loading,
            notice,
            None,
            np.zeros_like(self.ready),
            self.jp_checked,
            self.started,
            self.started,
        )
        self.inc._queue(after_start=4)
        self.assertEqual(
            clicked, [(1, 0.82), (2, FeatureList.dialog_remember_uncheck), (7, FeatureList.confirm_button_2)]
        )

    def test_rejected_and_swallowed_confirmations_are_throttled_without_retry_cap(self):
        self.click.side_effect = [True, False, False, True, True, True]
        self.replay(self.ready, self.ready, *([self.checked] * 5), self.started, self.started)
        _, free = self.inc._queue(after_start=4)
        self.assertEqual(free, 3)
        self.assertEqual(self.click.call_count, 6)
        for click in self.click.call_args_list[1:]:
            self.assertEqual(click.args[0].name, FeatureList.confirm_button_2)
            self.assertGreater(click.kwargs["after_sleep"], 0)

    def test_generic_handle_confirm_still_skips_ambiguous_checkbox(self):
        with patch.object(
            self.task, "_find_confirm_remember_icon", side_effect=[Mock(confidence=0.72), Mock(confidence=0.69)]
        ):
            self.assertEqual(self.task.confirm_dialog_action(self.checked), "ambiguous")
        with patch.object(
            self.task, "_find_confirm_remember_icon", side_effect=[Mock(confidence=0.72), Mock(confidence=0.69)]
        ):
            self.assertFalse(self.task.handle_confirm(self.checked))
        self.click.assert_not_called()

    def test_fading_idle_icons_and_swallowed_start_recover(self):
        fading = self.ready.copy()
        panel = fading[530:960, 180:506]
        panel[:] = cv2.GaussianBlur(panel, (25, 25), 0)
        self.assertTrue(self.inc._on_station(fading))
        self.assertEqual(count_idle_slots(self.task, fading), 0)
        self.task.active_time = Mock(side_effect=range(0, 100, 2))
        clicked = self.replay_tracked(
            fading,
            self.ready,
            self.ready,
            fading,
            None,
            self.ready,
            self.ready,
            fading,
            self.prompt,
            self.started,
            self.started,
        )
        _, free = self.inc._queue(after_start=4)
        self.assertEqual(free, 3)
        self.assertEqual(clicked, [(2, 0.82), (6, 0.82), (8, FeatureList.dialog_remember_uncheck)])

    def test_weak_idle_icon_cannot_count_as_a_started_egg(self):
        fading = self.ready.copy()
        slot = fading[540:650, 206:330]
        slot[:] = cv2.GaussianBlur(slot, (17, 17), 0)
        self.assertEqual(count_idle_slots(self.task, fading), 3)
        vars(self.task)["queue_context"] = ctx = Mock(pending_review="")
        clicked = self.replay_tracked(self.ready, self.ready, fading, fading, fading)
        with self.assertRaises(WaitFailedException):
            self.inc._queue(after_start=4)
        self.assertTrue(ctx.pending_review)
        self.assertEqual(clicked, [(1, 0.82)])

    def test_last_slot_blur_does_not_skip_confirmation(self):
        ready = self.ready.copy()
        ready[550:845, 211:304] = self.claim[550:845, 211:304]
        self.assertEqual(count_idle_slots(self.task, ready), 1)
        fading = ready.copy()
        panel = fading[530:960, 180:506]
        panel[:] = cv2.GaussianBlur(panel, (25, 25), 0)
        self.assertEqual(count_idle_slots(self.task, fading), 0)
        clicked = self.replay_tracked(ready, ready, fading, fading, self.checked, self.claim, self.claim)
        frame, free = self.inc._queue(after_start=1)
        self.assertIs(frame, self.claim)
        self.assertEqual(free, 0)
        self.assertEqual(clicked, [(1, 0.82), (4, FeatureList.confirm_button_2)])

    def test_prompt_takes_priority_over_visible_queue(self):
        overlap = self.started.copy()
        overlap[470:706, 515:1405] = self.jp_checked[470:706, 515:1405]
        self.assertTrue(self.inc._on_station(overlap))
        self.assertEqual(count_idle_slots(self.task, overlap), 3)
        self.task.active_time = Mock(side_effect=range(100))
        clicked = self.replay_tracked(self.ready, self.ready, overlap, overlap, self.started, self.started)
        frame, free = self.inc._queue(after_start=4)
        self.assertIs(frame, self.started)
        self.assertEqual(free, 3)
        self.assertEqual(clicked, [(1, 0.82), (2, FeatureList.confirm_button_2), (3, FeatureList.confirm_button_2)])

    def test_dialog_without_checkbox_confirms_directly_after_start(self):
        no_box = self.checked.copy()
        no_box[537:575, 865:910] = no_box[537, 865]
        self.replay(self.ready, self.ready, no_box, self.started, self.started)
        _, free = self.inc._queue(after_start=4)
        self.assertEqual(free, 3)
        self.assertEqual(
            [getattr(c.args[0], "name", c.args[0]) for c in self.click.call_args_list],
            [0.82, FeatureList.confirm_button_2],
        )

    def test_placement_timeout_returns_failed_after_confirming_and_leaving(self):
        task = self.task
        task.config["自动孵蛋"] = True
        task.screenshot = Mock()
        task.info_set = Mock()
        task.log_warning = Mock()
        vars(task)["queue_context"] = ctx = Mock(pending_review="待核对")

        def recover(page, *, time_out, on_unknown):
            self.assertFalse(on_unknown(task, np.zeros_like(self.ready)))
            self.assertTrue(on_unknown(task, self.prompt))
            self.assertTrue(on_unknown(task, self.checked))
            self.assertTrue(ctx.pending_review)
            return True

        task.ui_goto = Mock(side_effect=recover)
        with patch.object(HatchIncubator, "run", side_effect=HatchPlacementFailed("待核对")):
            self.assertIs(task.run(), False)
        task.screenshot.assert_called_once()
        self.assertEqual(self.click.call_count, 2)
        self.assertEqual(self.click.call_args_list[0].args[0].name, FeatureList.dialog_remember_uncheck)
        self.assertEqual(self.click.call_args.args[0].name, FeatureList.confirm_button_2)
        self.assertEqual(ctx.pending_review, "")

    def test_special_option_preserves_order_and_never_includes_busy_eggs(self):
        for enabled, expected in ((False, (586, 392)), (True, (1094, 244))):
            with self.subTest(enabled=enabled):
                inc = HatchIncubator(self.task, include_special=enabled)
                inc._preview = Mock(return_value=True)
                self.assertTrue(inc._select_next(self.claim, 1))
                egg = inc._preview.call_args.args[0]
                self.assertEqual((egg.x, egg.y), expected)

    def test_scrolled_row_can_start_partway_down_book(self):
        frame = self.empty.copy()
        frame[193:455, 1200:1203] = 181
        scrolled = paste(self.empty.copy(), "scrolled", 530, 227)
        scrolled[336:600, 1200:1203] = 181
        self.assertEqual(scroll_position(frame), 0)
        self.assertGreater(scroll_position(scrolled) or 0, 100)
        self.inc._preview = Mock(return_value=True)
        self.replay(frame, frame, scrolled)
        self.assertTrue(self.inc._select_next(frame, 4))
        egg = self.inc._preview.call_args.args[0]
        self.assertEqual((egg.x, egg.y), (713, 286))
        self.assertEqual(self.scroll.call_count, 2)

    def test_end_of_list_and_no_eggs_stop_without_click(self):
        self.assertFalse(self.inc._select_next(self.empty, 4))
        frame = self.empty.copy()
        frame[193:455, 1200:1203] = 181
        self.replay(*[frame] * 4)
        self.assertFalse(self.inc._select_next(frame, 4))
        self.assertEqual(self.scroll.call_count, 3)
        self.click.assert_not_called()

    def test_preview_timeout_uses_start_button_on_fresh_frame(self):
        fresh = self.ready.copy()
        # 刷新后可孵化的蛋移到第一格，不能沿用上次扫描时跳过的格数。
        fresh[184:325, 530:1200] = self.empty[184:325, 530:1200]
        paste(fresh, "available", 529, 184)
        self.task.loop = Mock(side_effect=[iter(()), iter((fresh, fresh))])
        self.assertTrue(self.inc._select_next(self.other, 4))
        self.click.assert_not_called()

    def test_preview_timeout_stops_if_free_slots_changed(self):
        self.task.loop = Mock(side_effect=[iter(()), iter((self.started, self.started))])
        with self.assertRaisesRegex(WaitFailedException, "未能确认选中的奇波蛋可以孵化"):
            self.inc._select_next(self.other, 4)
        self.click.assert_not_called()

    def test_preview_timeout_only_retries_once(self):
        self.task.loop = Mock(side_effect=[iter(()), iter((self.other, self.other)), iter(())])
        with self.assertRaisesRegex(WaitFailedException, "未能确认选中的奇波蛋可以孵化"):
            self.inc._select_next(self.other, 4)
        self.assertEqual(self.task.loop.call_count, 3)
        self.click.assert_not_called()

    def test_new_placement_does_not_skip_eggs_by_previous_station_count(self):
        inc = self.inc
        inc.started = 1
        inc._queue = Mock(side_effect=[(self.other, 2), (self.other, 1), (self.claim, 0)])
        inc._preview = Mock(side_effect=[False, True, True])
        with patch.object(HatchCollector, "process_building") as claim:
            inc.process_building()
        claim.assert_called_once()
        self.assertEqual([c.kwargs.get("after_start") for c in inc._queue.call_args_list], [None, 2, 1])
        self.assertEqual([c.args[0].x for c in inc._preview.call_args_list], [586, 840, 586])
        self.assertEqual(inc.started, 3)

    def test_full_station_and_failed_placement_do_not_retry(self):
        with patch.object(HatchCollector, "process_building"):
            self.replay(self.claim, self.claim)
            self.inc.process_building()
            self.click.assert_not_called()
            self.replay(
                self.other, self.other, self.other, self.queued, self.queued, self.ready, self.ready, self.ready
            )
            with self.assertRaisesRegex(WaitFailedException, "未能确认孵化已开始"):
                self.inc.process_building()
        self.assertEqual(self.inc.started, 0)
        self.assertEqual(sum(c.args[0] == 0.82 for c in self.click.call_args_list), 1)

    def test_never_submits_cancel_completed_or_ambiguous_buttons(self):
        for text in ("取消孵化", "完成孵化", "确认", ""):
            with self.subTest(text=text):
                self.task.ocr = Mock(return_value=[Mock(name="button")])
                self.task.ocr.return_value[0].name = text
                self.replay(self.ready, self.ready)
                with self.assertRaises(WaitFailedException):
                    self.inc._queue(after_start=4)
        self.click.assert_not_called()

    def test_existing_dialog_is_handled_before_reading_queue(self):
        clicked = self.replay_tracked(self.prompt, None, self.checked, self.ready, self.ready)
        _, free = self.inc._queue()
        self.assertEqual(free, 4)
        self.assertEqual(clicked, [(0, FeatureList.dialog_remember_uncheck), (2, FeatureList.confirm_button_2)])

    @staticmethod
    def _shift_region(frame, y0, y1, x0, x1, dy):
        shifted = frame.copy()
        shifted[y0:y1, x0:x1] = frame[y0, x0]
        shifted[y0 + dy : y1, x0:x1] = frame[y0 : y1 - dy, x0:x1]
        return shifted

    def test_queue_waits_for_sliding_panel_and_egg_shelf_to_settle_after_four_claims(self):
        # 复现 #413：领完 4 颗后，队列面板与蛋架仍在滑入，空位曾短暂少算为 3、蛋格偏低 5~7 像素。
        settled = self.ready.copy()
        sliding_panel = self._shift_region(settled, 540, 960, 180, 500, 24)
        sliding_panel = self._shift_region(sliding_panel, 168, 940, 515, 1210, 5)
        self.assertTrue(self.inc.nav.on_building(sliding_panel, self.inc.building))
        self.assertEqual(count_idle_slots(self.task, sliding_panel), 3)
        sliding_book_a = self._shift_region(settled, 168, 940, 515, 1210, 7)
        sliding_book_b = self._shift_region(settled, 168, 940, 515, 1210, 3)

        self.inc.claimed = 4
        self.replay(sliding_panel, sliding_panel, sliding_book_a, sliding_book_b, settled, settled)
        frame, free = self.inc._queue(min_free=self.inc.claimed)
        self.assertIs(frame, settled)
        self.assertEqual(free, 4)

    def test_queue_waits_for_blank_post_start_refresh_and_reordering_before_returning(self):
        vars(self.task)["queue_context"] = ctx = Mock(pending_review="")
        blank_refresh = self.started.copy()
        blank_refresh[193:455, 1200:1203] = 181  # 有滚动条但书页尚未绘制蛋格
        reordered = self.started.copy()
        reordered[168:940, 515:1210] = self.ready[168:940, 515:1210]
        reordered[193:455, 1200:1203] = 181
        sliding = self._shift_region(reordered, 168, 940, 515, 1210, 5)

        self.replay(
            self.ready,
            self.ready,
            blank_refresh,
            blank_refresh,
            sliding,
            reordered,
            reordered,
        )
        frame, free = self.inc._queue(after_start=4)
        self.assertIs(frame, reordered)
        self.assertEqual(free, 3)
        self.assertEqual(ctx.pending_review, "")

    def test_select_next_refreshes_when_blank_shelf_has_active_station_eggs(self):
        reordered = self.ready.copy()
        reordered[550:650, 211:304] = self.claim[550:650, 211:304]
        reordered[184:325, 530:1200] = self.empty[184:325, 530:1200]
        paste(reordered, "available", 529, 184)
        self.replay(self.started, reordered, reordered, reordered)
        self.assertTrue(self.inc._select_next(self.started, 3))
        self.click.assert_not_called()

    def test_queue_popup_never_invokes_ocr(self):
        self.task.ocr = Mock(side_effect=[[Box(1520, 888, 120, 32, confidence=1.0, name="开始孵化")]])
        self.task.active_time = Mock(side_effect=range(0, 100, 2))
        self.replay(self.ready, self.ready, self.prompt, self.checked, self.started, self.started)
        _, free = self.inc._queue(after_start=4)
        self.assertEqual(free, 3)
        self.assertEqual(self.task.ocr.call_count, 1)
        self.assertEqual(
            [getattr(c.args[0], "name", c.args[0]) for c in self.click.call_args_list],
            [0.82, FeatureList.dialog_remember_uncheck, FeatureList.confirm_button_2],
        )

    def test_raid_notice_extends_wait_and_respects_grace_cap(self):
        notice = self.ready.copy()
        crop = cv2.imread(str(ROOT / "tests/fixtures/home_hatch/raid_notice.png"))
        assert crop is not None
        scaled = cv2.resize(crop, (round(crop.shape[1] * 1.5), round(crop.shape[0] * 1.5)))
        notice[504 : 504 + scaled.shape[0], : scaled.shape[1]] = scaled
        self.assertTrue(self.inc._notice_visible(notice))

        now = [0.0]

        def next_frame():
            now[0] += 1
            return notice if now[0] <= 25 else self.ready

        self.task.active_time = lambda: now[0]
        self.task.next_frame = next_frame
        frame, free = self.inc._queue()
        self.assertIs(frame, self.ready)
        self.assertEqual(free, 4)
        self.assertGreater(now[0], 25.0)

        # 持续遮挡达到上限后仍会正常超时退出。
        now[0] = 0.0

        self.task.next_frame = lambda: notice

        def sleep(seconds):
            now[0] += seconds

        self.task.sleep = Mock(side_effect=sleep)
        with self.assertRaises(WaitFailedException):
            self.inc._queue()
        self.assertAlmostEqual(now[0], 100, delta=0.21)
