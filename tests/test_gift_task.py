import unittest
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import cv2
import numpy as np

from src.config import config
from src.data.gifts import Gift, Recipient, choose_gift, gift_quantity, recipients
from src.data.page import page_main, page_menu
from src.image import gifts as ui
from src.interaction.cloud_game import CloudInteraction
from src.tasks.onetime.gift_task import GiftTask
from tests.test_home_fixtures import FIXTURES, screen_executor


def blank():
    return np.zeros((1080, 1920, 3), np.uint8)


def sample(frame, key, x, y):
    part = cv2.imread(str(Path(__file__).parent / "fixtures" / "gifts" / f"{key}.webp"))
    assert part is not None, key
    h, w = part.shape[:2]
    frame[y : y + h, x : x + w] = part
    return frame


def details():
    frame = sample(blank(), "stats", 1360, 481)
    sample(frame, "portraits", 15, 378)
    frame[1023:1046, 82:234] = 230
    return sample(frame, "max", 1096, 793)


def gifting(bar=None):
    frame = sample(blank(), "bond", 329, 600)
    frame[32:42, 1850:1870] = 255
    if not bar:
        return sample(frame, "invite", 1390, 562)
    sample(frame, "daily", 1640, 47)
    return sample(frame, bar, 320, 822)


CHIYO = Recipient("MinamotoChiyo")
BOND = ui.Bond(0, 0, 1000)
FIRST = Gift(402, 360, 20, True)
BEFORE = ui.Tray(BOND, 9, (FIRST,), FIRST.x, 1)
AFTER = ui.Tray(ui.Bond(0, 360, 1000), 8, (replace(FIRST, stock=19),))


class GiftTests(unittest.TestCase):
    def setUp(self):
        self.task = GiftTask(Mock(config=config), SimpleNamespace(tr=str))
        self.click = self.task.click = Mock(return_value=False)
        self.send_key = self.task.send_key = Mock(return_value=False)
        self.scroll = self.task.scroll = Mock()
        self.task.is_loading_screen = Mock(return_value=False)
        self.page = self.task._ui_page_appear_in_frame = Mock(return_value=False)

    def replay(self, *timed_frames):
        now = 0.0

        def loop(time_out, *, raise_if_time_out=True):
            nonlocal now
            for stamp, frame in timed_frames:
                now = stamp
                yield frame
            if isinstance(raise_if_time_out, Exception):
                raise raise_if_time_out
            raise TimeoutError

        self.task.loop = Mock(side_effect=loop)
        self.task.active_time = lambda: now

    def test_registration_and_ordered_editor(self):
        from ok.ui.qt.tasks.config_form import ConfigForm
        from PySide6.QtWidgets import QApplication

        from src.gui.account_config_tab import InMemoryConfig

        self.assertIn(["src.tasks.onetime.gift_task", "GiftTask"], config["onetime_tasks"])
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        defaults = self.task.default_config
        values = InMemoryConfig(defaults, defaults)
        form = ConfigForm(self.task, values, defaults, self.task.config_description, self.task.config_type)
        self.addCleanup(app.processEvents)
        self.addCleanup(form.deleteLater)
        editor = form.config_widget_by_key["送礼名单"]
        self.assertEqual(editor.choice.findData("Starborn"), -1)
        for name in ("Metsa", "MinamotoChiyo"):
            editor.choice.setCurrentIndex(editor.choice.findData(name))
            editor.add_button.click()
            self.assertEqual(editor.choice.findData(name), -1)
        self.assertEqual(recipients(values["送礼名单"]), [Recipient("Metsa"), CHIYO])
        self.assertFalse(editor.grid.itemAtPosition(1, 0).widget().pixmap().isNull())
        self.assertFalse(editor.grid.itemAtPosition(1, 4).widget().isEnabled())
        editor.grid.itemAtPosition(1, 2).widget().setValue(3)
        editor.grid.itemAtPosition(1, 3).widget().click()
        editor.grid.itemAtPosition(1, 5).widget().click()
        form.update_config()
        self.assertEqual(recipients(values["送礼名单"]), [CHIYO, Recipient("Metsa", 3, True)])
        editor.grid.itemAtPosition(2, 4).widget().click()
        editor.grid.itemAtPosition(1, 6).widget().click()
        self.assertEqual(values["送礼名单"], [asdict(CHIYO)])
        self.assertEqual(defaults["送礼名单"], [])

    def test_bad_plan_cannot_expand_limit_or_preferences(self):
        plan = [
            {"character": "Metsa", "limit": 2, "ignore_preference": "false"},
            {"character": "Metsa", "limit": 9},
            {"character": "Unknown"},
            None,
            {"character": "Starborn"},
            {"character": "Shalle", "limit": False},
        ]
        self.assertEqual(recipients(plan), [Recipient("Metsa", 2)])

    def test_daily_quota_and_limit_are_per_recipient(self):
        plan = [Recipient("Metsa"), CHIYO, Recipient("Pengpeng", 5), Recipient("Lily"), Recipient("Peipei")]
        self.task.config = {"送礼名单": [asdict(r) for r in plan]}
        navigate = self.task._navigate = Mock(side_effect=[BOND, BOND, BOND, ui.Bond(9, 900, 1000), None, None])
        give = self.task._give_batch = Mock(
            side_effect=[
                None,  # 第一位已用完次数
                (replace(AFTER, daily=0), 1),  # 第二位只剩一次
                (replace(AFTER, bond=ui.Bond(0, 720, 1000)), 2),
                (replace(AFTER, bond=ui.Bond(1, 1440, 3000), daily=5), 3),  # 换礼物后只剩三份额度
                (replace(AFTER, bond=ui.Bond(10, 0, 0)), 1),  # 第四位升满
            ]
        )
        self.task.run()
        self.assertEqual(navigate.call_args_list, [call(r.character) for r in plan] + [call(None)])
        self.assertEqual([c.args[0] for c in give.call_args_list], [plan[0], CHIYO, plan[2], plan[2], plan[3]])
        self.assertEqual([c.args[2] for c in give.call_args_list], [10, 10, 5, 3, 10])
        self.assertEqual(self.task.info["已送礼次数"], "7")

    def test_only_empty_inventory_ends_the_whole_list(self):
        self.task.config = {"送礼名单": [asdict(CHIYO), asdict(Recipient("Metsa"))]}
        navigate = self.task._navigate = Mock(return_value=BOND)
        frame = gifting("left")
        for tray, expected in (
            (replace(BEFORE, daily=0), [call("MinamotoChiyo"), call("Metsa"), call(None)]),
            (ui.Tray(BOND, 10, (Gift(947, 80, 1, False),)), [call("MinamotoChiyo"), call("Metsa"), call(None)]),
            (ui.Tray(BOND, 10, ()), [call("MinamotoChiyo"), call(None)]),
            (ui.Tray(BOND, 10, (Gift(947, 80, 0, True),)), [call("MinamotoChiyo"), call(None)]),
        ):
            with self.subTest(tray=tray):
                navigate.reset_mock()
                self.task._tray = Mock(return_value=tray)
                self.replay((0, frame), (1.2, frame))
                self.task.run()
                self.assertEqual(navigate.call_args_list, expected)
                self.assertNotIn("已送礼次数", self.task.info)
                self.click.assert_not_called()
                self.scroll.assert_not_called()

    def test_empty_plan_does_not_navigate(self):
        self.task.config = {"送礼名单": []}
        navigate = self.task._navigate = Mock()
        self.task.run()
        navigate.assert_not_called()

    def test_cheapest_finisher_among_allowed_in_stock_gifts(self):
        gifts = (
            FIRST,
            Gift(545, 240, 2, True),
            Gift(688, 120, 1, True),
            Gift(832, 80, 2, False),
            Gift(975, 60, 0, True),
        )
        for remaining, expected in ((400, 360), (300, 360), (240, 240), (121, 240), (120, 120), (60, 120)):
            with self.subTest(remaining=remaining):
                choice = choose_gift(gifts, CHIYO, 9, remaining)
                assert choice is not None
                self.assertEqual(choice.points, expected)
        unrestricted = replace(CHIYO, ignore_preference=True)
        self.assertEqual(choose_gift(gifts, unrestricted, 9, 60), gifts[3])
        self.assertEqual(choose_gift(gifts, CHIYO, 8, 60), FIRST)
        self.assertIsNone(choose_gift(gifts[3:], CHIYO, 8, 10))
        self.assertIsNone(choose_gift(gifts, unrestricted, 10, 0))
        self.assertIsNone(ui.parse_bond("9", "10001000"))
        self.assertEqual(ui.parse_bond("9", "900/1000"), ui.Bond(9, 900, 1000))
        self.assertTrue(ui.Bond(9, 900, 1000).gained(120, ui.Bond(10, 0, 0)))

    def test_navigation_matches_padded_detail_level_to_gift_dialog(self):
        character, dialog = details(), gifting()
        self.replay((0, character), (0.5, character), (1.2, dialog))
        readings = [["01", "1410/3000"], ["1", "1410/3000"]]
        with patch("src.tasks.onetime.gift_task.recognize", side_effect=readings):
            self.assertEqual(self.task._navigate("TushanXiaoyu"), ui.Bond(1, 1410, 3000))
        self.click.assert_called_once_with(*ui.DETAIL_FLOWER, down_time=0.05)

    def test_batch_respects_stock_quota_limit_and_cheapest_last_gift(self):
        options = {360, 240, 120}
        self.assertEqual(gift_quantity(FIRST, 10, 9, 1, 1590, options), 9)
        self.assertEqual(gift_quantity(FIRST, 4, 9, 1, 1590, options), 4)
        self.assertEqual(gift_quantity(replace(FIRST, stock=3), 10, 9, 1, 1590, options), 3)
        self.assertEqual(gift_quantity(FIRST, 10, 9, 8, 400, options), 2)
        self.assertEqual(gift_quantity(FIRST, 10, 9, 9, 850, options), 2)
        self.assertEqual(gift_quantity(FIRST, 10, 9, 9, 850, {360, 120}), 3)
        self.assertEqual(gift_quantity(FIRST, 10, 9, 9, 720, options), 2)
        self.assertEqual(gift_quantity(FIRST, 10, 9, 9, 270, options), 1)
        self.assertEqual(gift_quantity(FIRST, 10, 9, 10, 0, options), 0)

    def test_bond_level_accepts_only_one_optional_leading_zero(self):
        for level in range(10):
            with self.subTest(level=level):
                self.assertEqual(ui.parse_bond(f"{level:02d}", "1410/3000"), ui.Bond(level, 1410, 3000))
        for invalid in ("", "O1", "001", "11"):
            with self.subTest(invalid=invalid):
                self.assertIsNone(ui.parse_bond(invalid, "1410/3000"))
        self.assertIsNone(ui.parse_bond("01", ""))

    def test_detail_and_dialog_are_different_pages(self):
        for scale in (1, 4 / 3):
            frame = cv2.resize(details(), None, fx=scale, fy=scale)
            self.assertTrue(ui.details_visible(frame))
            self.assertTrue(ui.flower(frame, ui.DETAIL_FLOWER))
            self.assertFalse(ui.gift_visible(frame))
            xiaoyu = ui.find_portrait(frame, "TushanXiaoyu")
            metsa = ui.find_portrait(frame, "Metsa")
            assert xiaoyu is not None and metsa is not None
            self.assertTrue(xiaoyu[1])
            self.assertFalse(metsa[1])
            self.assertIsNone(ui.find_portrait(frame, "Shalle"))
            dialog = cv2.resize(gifting(), None, fx=scale, fy=scale)
            self.assertTrue(ui.gift_visible(dialog))
            self.assertTrue(ui.invitation(dialog))
            self.assertFalse(ui.details_visible(dialog))

    def test_real_cards_hearts_and_selection_across_scroll(self):
        reader = GiftTask(screen_executor(), SimpleNamespace(tr=str))
        self.assertEqual(reader._bond(details(), ui.DETAIL_FLOWER), ui.Bond(10, 0, 0))
        for key, hearts, selected, ends, first in (
            ("eight", [0, 1], 0, (True, True), Gift(446, 240, 15, True)),
            ("left", [0, 1, 2], 1, (True, False), FIRST),
            ("right", [0], 7, (False, True), Gift(498, 120, 40, True)),
        ):
            for scale in (1, 4 / 3, 2):
                with self.subTest(key=key, scale=scale):
                    frame = cv2.resize(gifting(key), None, fx=scale, fy=scale)
                    tray = reader._tray(frame)
                    assert tray is not None
                    self.assertEqual(tray.bond, BOND)
                    self.assertEqual(tray.daily, 9)
                    self.assertEqual(tray.gifts[0], first)
                    self.assertEqual((tray.left, tray.right), ends)
                    self.assertEqual([i for i, g in enumerate(tray.gifts) if g.liked], hearts)
                    self.assertEqual((tray.selected, tray.quantity), (tray.gifts[selected].x, 1))
                    self.assertFalse(tray.quantity_selected)

    def test_read_quantity_selection_at_the_selected_card(self):
        reader = GiftTask(screen_executor(), SimpleNamespace(tr=str))
        frame = gifting("left")
        # 同款数量框全选 1 时的实机样本，放到第二张礼物卡的数量位置。
        focus = cv2.imread(str(FIXTURES / "sale_focus.webp"))
        assert focus is not None
        frame[831:869, 545 - 36 : 545 + 36] = focus[15:53, 30:102]
        for scale in (1, 4 / 3, 2):
            tray = reader._tray(cv2.resize(frame, None, fx=scale, fy=scale))
            assert tray is not None
            self.assertEqual((tray.selected, tray.quantity, tray.quantity_selected), (545, 1, True))
        strip = frame[831:869, 545 - 36 : 545 + 36]
        strip[10:27, 45:49] = 90  # 还有一位没有选中
        self.assertFalse(ui._quantity_selected(strip))

    def test_missing_ocr_fields_are_not_zero(self):
        frame = gifting("eight")
        texts = ["9", "830/1000", ":9/10", *(["+240", "15"] * 8), "1"]
        tray = ui.read_tray(frame, lambda _: texts)
        assert tray is not None
        self.assertEqual((tray.bond.remaining, tray.daily), (170, 9))
        for index in (0, 1, 2, 3, 4):
            unreadable = texts.copy()
            unreadable[index] = ""
            self.assertIsNone(ui.read_tray(frame, lambda _: unreadable))

    def test_known_sources_only_and_max_level_skip(self):
        main, menu, unknown, character = blank(), blank(), blank(), details()
        self.page.side_effect = lambda p, f: (p is page_main and f is main) or (p is page_menu and f is menu)
        self.task._bond = Mock(return_value=ui.Bond(10, 0, 0))
        self.replay(
            (0, main),
            (0.1, main),
            (0.9, main),
            (1.1, None),
            (1.8, unknown),
            (1.9, menu),
            (2.5, character),
            (3, character),
        )
        self.assertIsNone(self.task._navigate("TushanXiaoyu"))
        self.assertEqual([c.args[0] for c in self.send_key.call_args_list], ["c", "c"])
        self.click.assert_called_once_with(1783, 54, down_time=0.05)

    def test_relocate_portrait_and_retry_flower_only_on_details(self):
        original, moved, selected, dialog = details(), details(), details(), gifting()
        positions = {id(original): (541, False), id(moved): (349, False), id(selected): (349, True)}
        self.task._bond = Mock(return_value=BOND)
        self.replay(
            (0, original),
            (0.3, original),
            (0.4, original),
            (0.8, moved),
            (1.1, moved),
            (1.3, selected),
            (1.8, selected),
            (2.6, selected),
            (3.4, blank()),
            (3.5, dialog),
        )
        with patch.object(ui, "find_portrait", side_effect=lambda frame, _: positions[id(frame)]):
            self.assertEqual(self.task._navigate("Metsa"), BOND)
        self.assertEqual([c.args for c in self.click.call_args_list], [(81, 541), (81, 349), (1164, 862), (1164, 862)])
        self.send_key.assert_not_called()

    def test_cross_page_choice_and_quantity_correction(self):
        left, right, selected, single = (gifting("left") for _ in range(4))
        bond = ui.Bond(9, 800, 1000)
        second = Gift(545, 240, 1, True)
        start = ui.Tray(bond, 9, (FIRST, second))
        end = ui.Tray(bond, 9, (Gift(1500, 120, 4, True),))
        states = {
            id(left): start,
            id(right): end,
            id(selected): replace(start, selected=545, quantity=3),
            id(single): replace(start, selected=545, quantity=1),
        }
        self.task._tray = lambda frame: states[id(frame)]
        finished = replace(AFTER, bond=ui.Bond(10, 0, 0))
        submit = self.task._submit = Mock(return_value=finished)
        self.replay(
            (0, left),
            (0.3, left),
            (0.4, left),
            (0.9, left),
            (1, right),
            (1.6, right),
            (2, left),
            (2.3, left),
            (2.6, selected),
            (3, selected),
            (3.1, None),
            (3.5, single),
            (3.8, single),
        )
        self.assertEqual(self.task._give_batch(CHIYO, bond, 10), (finished, 1))
        self.assertEqual([c.args[2] for c in self.scroll.call_args_list], [6, 6, -6])
        self.assertEqual([c.args for c in self.click.call_args_list], [(545, 965), (415, 850)])
        self.assertEqual(submit.call_args.args[-1], second)

    def test_retry_focus_and_replace_truncated_ten_before_confirming(self):
        frame = gifting("left")
        initial = replace(BEFORE, daily=10)
        focused = replace(initial, quantity_selected=True)
        ready = replace(initial, quantity=10)
        submit = self.task._submit = Mock(return_value=replace(AFTER, daily=0))
        self.task._tray = Mock(side_effect=[initial] * 6 + [focused] * 2 + [initial] * 2 + [focused] * 2 + [ready] * 2)
        # 前两次聚焦被吞。第一次填 10 只写入 1，再次全选才能重填。
        self.replay(*[(i * 0.3, frame) for i in range(14)])
        self.assertEqual(self.task._give_batch(CHIYO, BOND, 10), (submit.return_value, 10))
        self.assertEqual(self.click.call_args_list, [call(402, 850, down_time=0.05)] * 4)
        self.assertEqual(
            self.send_key.call_args_list,
            [call("1", after_sleep=0.04), call("0", after_sleep=0.04), call("enter")] * 2,
        )
        submit.assert_called_once_with(frame, CHIYO, ready, FIRST)

    def test_batch_already_set_or_waiting_for_late_input(self):
        frame = gifting("left")
        ready = replace(BEFORE, quantity=4)
        focused = replace(BEFORE, quantity_selected=True)
        for readings in ([ready, ready], [focused, focused, BEFORE, BEFORE, ready, ready]):
            with self.subTest(readings=readings):
                submit = self.task._submit = Mock()
                self.task._tray = Mock(side_effect=readings)
                self.replay(*[(t, frame) for t in (0, 0.2, 0.3, 0.55, 0.7, 1.0)])
                self.task._give_batch(CHIYO, BOND, 4)
                submit.assert_called_once_with(frame, CHIYO, ready, FIRST)
                self.click.assert_not_called()
                keys = [] if len(readings) == 2 else [call("4", after_sleep=0.04), call("enter")]
                self.assertEqual(self.send_key.call_args_list, keys)

    def test_quantity_requires_same_tray_and_readable_value(self):
        frame = gifting("left")
        focused = replace(BEFORE, quantity_selected=True)
        for changed in (
            None,
            replace(focused, daily=8),
            replace(focused, bond=AFTER.bond),
            replace(focused, quantity=None),
        ):
            with self.subTest(changed=changed):
                self.click.reset_mock()
                self.task._tray = Mock(side_effect=[BEFORE, BEFORE, changed, changed])
                submit = self.task._submit = Mock()
                self.replay((0, frame), (0.3, frame), (0.4, None), (1, frame), (1.4, frame), (2, blank()))
                with self.assertRaises(TimeoutError):
                    self.task._give_batch(CHIYO, BOND, 4)
                self.click.assert_called_once_with(402, 850, down_time=0.05)
                self.send_key.assert_not_called()
                submit.assert_not_called()

    def test_cloud_quantity_rechecks_after_lost_and_overshooting_clicks(self):
        self.task.executor.interaction = Mock(spec=CloudInteraction)
        frame = gifting("left")
        submit = self.task._submit = Mock()
        self.task._tray = Mock(side_effect=[replace(BEFORE, quantity=q) for q in (1, 1, 1, 1, 3, 3, 2, 2)])
        self.replay(*[(i * 0.3, frame) for i in range(8)])
        self.task._give_batch(CHIYO, BOND, 2)
        self.assertEqual([c.args for c in self.click.call_args_list], [(491, 850), (491, 850), (313, 850)])
        self.send_key.assert_not_called()
        submit.assert_called_once_with(frame, CHIYO, replace(BEFORE, quantity=2), FIRST)

    def test_batch_checks_both_deltas_and_does_not_retry_after_partial_result(self):
        frame = gifting("left")
        before = replace(BEFORE, quantity=2)
        after = ui.Tray(ui.Bond(0, 720, 1000), 7, (replace(FIRST, stock=18),))
        self.task._tray = Mock(
            side_effect=[before, before, AFTER, AFTER, before, before, replace(after, bond=AFTER.bond), after, after]
        )
        self.replay(*[(t, frame) for t in (0.1, 2.2, 2.5, 2.9, 5, 5.5, 6, 6.4, 6.7)])
        self.assertEqual(self.task._submit(frame, CHIYO, before, FIRST), after)
        self.assertEqual(self.click.call_args_list, [call(591, 850, down_time=0.05)] * 2)

    def test_run_fills_remaining_nine_once_and_waits_for_level_progress(self):
        frame = gifting("left")
        initial = replace(BEFORE, bond=ui.Bond(1, 1410, 3000), gifts=(replace(FIRST, stock=19),))
        focused = replace(initial, quantity_selected=True)
        ready = replace(initial, quantity=9)
        after = ui.Tray(ui.Bond(2, 4650, 6000), 0, (replace(FIRST, stock=10),))
        updating = replace(after, bond=ui.Bond(2, 0, 6000))
        self.task.config = {"送礼名单": [asdict(CHIYO)]}
        self.task._navigate = Mock(side_effect=[initial.bond, None])
        self.task._tray = Mock(side_effect=[t for t in (initial, focused, ready, updating, after) for _ in range(2)])
        self.replay(*[(i * 0.3, frame) for i in range(6)])
        self.task.run()
        self.assertEqual([c.args for c in self.click.call_args_list], [(402, 850), (591, 850)])
        self.assertEqual([c.args for c in self.send_key.call_args_list], [("9",), ("enter",)])
        self.assertEqual(self.task._tray.call_count, 10)
        self.assertEqual(self.task.info["已送礼次数"], "9")

    def test_level_up_keeps_all_previous_bond_points(self):
        # 源千代实机：送 2 份 +360，跨过 3000 后显示 3570/6000。
        before = ui.Bond(1, 2850, 3000)
        self.assertTrue(before.gained(720, ui.Bond(2, 3570, 6000)))
        self.assertFalse(before.gained(720, ui.Bond(2, 570, 6000)))
        self.assertFalse(before.gained(720, ui.Bond(2, 3210, 6000)))
        self.assertFalse(before.gained(720, ui.Bond(1, 3570, 6000)))

    def test_multiple_level_ups_require_the_exact_cumulative_gain(self):
        frame = gifting("left")
        before = replace(BEFORE, bond=ui.Bond(0, 900, 1000), daily=10, quantity=10)
        after = ui.Tray(ui.Bond(2, 4500, 6000), 0, (replace(FIRST, stock=10),))
        stale = replace(after, bond=before.bond)
        partial = replace(after, bond=ui.Bond(2, 4140, 6000))
        self.task._tray = Mock(side_effect=[stale, stale, partial, partial, after, after])
        self.replay(*[(i * 0.5, frame) for i in range(6)])
        self.assertEqual(self.task._submit(frame, CHIYO, before, FIRST), after)
        self.click.assert_called_once()

    def test_invalid_batch_does_not_submit_or_mark_pending(self):
        frame = gifting("left")
        for invalid in (
            replace(BEFORE, quantity=0),
            replace(BEFORE, quantity=10),
            replace(BEFORE, quantity_selected=True),
            replace(BEFORE, selected=545),
            replace(BEFORE, gifts=()),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.task._submit(frame, CHIYO, invalid, FIRST)
        self.click.assert_not_called()
        self.assertNotIn("送礼结果待核对", self.task.info)

    def test_unverified_batch_keeps_quantity_in_pending_record(self):
        frame = gifting("left")
        ctx = SimpleNamespace(pending_review="", progress=Mock())
        self.task._tray = Mock(return_value=AFTER)
        self.replay((0.2, frame), (0.6, frame), (3, frame))
        with patch.object(self.task, "queue_context", ctx, create=True), self.assertRaises(TimeoutError):
            self.task._submit(frame, CHIYO, replace(BEFORE, quantity=5), FIRST)
        self.click.assert_called_once()
        self.assertIn("+360 × 5", self.task.info["送礼结果待核对"])
        self.assertIn("+360 × 5", ctx.pending_review)
        ctx.progress.assert_not_called()

    def test_retry_only_same_submission_then_wait_for_both_readings(self):
        frame = gifting("left")
        applied = replace(BEFORE, selected=None, quantity=None)
        self.task._tray = Mock(
            side_effect=[BEFORE, BEFORE, BEFORE, applied, BEFORE, BEFORE, replace(AFTER, bond=BOND), AFTER, AFTER]
        )
        self.replay(*[(t, frame) for t in (0.1, 2.2, 4.4, 4.6, 5, 7, 7.3, 7.4, 7.7)])
        self.assertEqual(self.task._submit(frame, CHIYO, BEFORE, FIRST), AFTER)
        self.assertEqual(self.click.call_args_list, [call(591, 850, down_time=0.05)] * 3)
        self.assertNotIn("送礼结果待核对", self.task.info)

    def test_return_to_invitation_reopens_without_resubmitting(self):
        frame, invitation = gifting("left"), gifting()
        self.task.current_user = "gift-user"
        self.task._tray = Mock(side_effect=[BEFORE, BEFORE, AFTER, AFTER])
        self.replay(
            (0.3, invitation),
            (2.1, invitation),
            (2.2, invitation),
            (2.9, invitation),
            (3.1, frame),
            (5.1, frame),
            (5.3, frame),
            (5.6, frame),
        )
        self.assertEqual(self.task._submit(frame, CHIYO, BEFORE, FIRST), AFTER)
        self.assertEqual([c.args for c in self.click.call_args_list], [(591, 850), (1498, 586), (1498, 586)])
        self.assertNotIn("送礼结果待核对(user)", self.task.info)

    def test_dialog_retries_then_checks_exactly_one_liked_gift(self):
        frame, invitation = gifting("left"), gifting()
        self.task._bond = Mock(return_value=BOND)
        submit = self.task._submit = Mock(return_value=AFTER)
        self.task._tray = Mock(side_effect=[None, replace(BEFORE, quantity=None), BEFORE, BEFORE])
        self.replay(
            (0, invitation),
            (0.3, invitation),
            (0.6, invitation),
            (0.8, blank()),
            (1.4, frame),
            (1.6, frame),
            (1.9, frame),
            (2.2, frame),
        )
        self.assertEqual(self.task._give_batch(CHIYO, BOND, 1), (AFTER, 1))
        self.assertEqual([c.args for c in self.click.call_args_list], [(1498, 586), (1498, 586)])
        submit.assert_called_once_with(frame, CHIYO, BEFORE, FIRST)

    def test_uncertain_outcome_never_replays(self):
        frame = gifting("left")
        for changed in (None, replace(BEFORE, quantity=2), replace(BEFORE, daily=8), replace(BEFORE, gifts=())):
            self.click.reset_mock()
            self.task._tray = Mock(side_effect=[changed, BEFORE, BEFORE])
            self.replay((0.1, frame), (0.2, None), (2.5, frame), (3, frame), (4, blank()))
            with self.assertRaises(TimeoutError):
                self.task._submit(frame, CHIYO, BEFORE, FIRST)
            self.click.assert_called_once()
            self.assertIn("+360", self.task.info["送礼结果待核对"])

    def test_queue_handoff_blocked_until_verified(self):
        frame = gifting("left")
        for resolved in (True, False):
            ctx = SimpleNamespace(pending_review="", progress=Mock())
            with self.subTest(resolved=resolved), patch.object(self.task, "queue_context", ctx, create=True):
                self.click.side_effect = lambda *args, **kwargs: self.assertIn("+360", ctx.pending_review)
                self.task._tray = Mock(return_value=AFTER if resolved else None)
                self.replay((0.3, frame), (0.6, frame))
                if resolved:
                    self.assertEqual(self.task._submit(frame, CHIYO, BEFORE, FIRST), AFTER)
                    self.assertEqual(ctx.pending_review, "")
                    ctx.progress.assert_called_once()
                else:
                    with self.assertRaises(TimeoutError):
                        self.task._submit(frame, CHIYO, BEFORE, FIRST)
                    self.assertIn("送礼结果待核对", ctx.pending_review)
                    ctx.progress.assert_not_called()

    def test_unknown_frame_timeout(self):
        self.replay((0, None), (0.5, blank()), (2, blank()))
        with self.assertRaises(TimeoutError):
            self.task._give_batch(CHIYO, BOND, 10)
        self.click.assert_not_called()
        self.send_key.assert_not_called()
        self.scroll.assert_not_called()
