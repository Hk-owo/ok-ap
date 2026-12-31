import json
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from itertools import product
from pathlib import Path
from typing import Any
from unittest.mock import Mock, call, patch

import cv2
import numpy as np
from ok import Box
from ok.feature.FeatureSet import FeatureSet

from src.config import config
from src.core.base_game_task import BaseGameTask
from src.data.feature_list import FeatureList
from src.data.home_orders import BACKPACK_ITEMS, MARKET_EVENTS, MARKET_ICONS, SALE_PRICES
from src.data.lang import get_lang_accessor
from src.data.page import page_claim_popup, page_home, page_home_order, page_main, page_menu
from src.home import market
from src.home.reading import HomeReadError
from src.home.sales import HomeSales, _cart, _Offer, _quantities, _Sale, _weekly
from src.image import home_sales as view
from src.image.home_items import item_texture
from tests.test_home_fixtures import FIXTURES, screen_executor


class MarketDataTests(unittest.TestCase):
    def test_weekly_quantity_plan_prefers_exact_then_least_excess_and_respects_requests(self):
        offers = {1: _Offer(1, "a", 8, 25), 2: _Offer(2, "b", 2, 55), 3: _Offer(3, "c", 5, 7)}
        self.assertEqual(_quantities(offers, set(offers), 80), {1: 1, 2: 1})
        self.assertEqual(_quantities({1: offers[1]}, {1}, 51), {1: 3})
        self.assertEqual(_quantities({1: offers[1]}, {1}, 1), {1: 1})
        requested = {1: 3, 2: 1, 3: 4}
        totals = {
            sum(offer.unit * n for offer, n in zip(offers.values(), counts, strict=True))
            for counts in product(*(range(n + 1) for n in requested.values()))
        }
        for budget in range(1, max(totals) + 2):
            plan = _quantities(offers, requested, budget)
            self.assertTrue(all(0 < n <= requested[item] for item, n in plan.items()))
            self.assertEqual(
                sum(offers[k].unit * n for k, n in plan.items()),
                min((v for v in totals if v >= budget), default=max(totals)),
            )

    def test_events_cover_all_grades_and_multi_tag_goods(self):
        self.assertEqual(len(SALE_PRICES), 404)
        self.assertEqual(len({(BACKPACK_ITEMS[i].icon, BACKPACK_ITEMS[i].grade) for i in SALE_PRICES}), 404)
        self.assertEqual(len(set(MARKET_ICONS.values())), 15)
        self.assertTrue(all(path.is_file() for path in MARKET_ICONS.values()))
        self.assertEqual(
            {key: len(event.increased) for key, event in MARKET_EVENTS.items()},
            {10001: 39, 20001: 127, 20002: 84, 20003: 67, 20004: 102, 20005: 167, 20006: 137},
        )
        for event in MARKET_EVENTS.values():
            self.assertLessEqual(event.tags, MARKET_ICONS.keys())
            self.assertLessEqual(event.increased, SALE_PRICES.keys())
            self.assertNotIn(9004501, event.increased)  # 999
        self.assertLessEqual({300000, 301000, 303000}, MARKET_EVENTS[10001].increased)
        self.assertLessEqual(set(range(9000101, 9000106)), MARKET_EVENTS[20001].increased)
        self.assertNotIn(300000, MARKET_EVENTS[20001].increased)
        self.assertIn(302011, MARKET_EVENTS[20005].increased)  # 手记称「奇波素材」，表中为「动物素材」

    def test_market_changes_at_midnight_china_0100_japan_and_not_at_daily_reset(self):
        reset = datetime(2026, 12, 31, 16, tzinfo=UTC)
        self.assertEqual(market.market_day(reset - timedelta(seconds=1)), "2026-12-31")
        self.assertEqual(market.market_day(reset), "2027-01-01")
        self.assertEqual(market.market_day(reset + timedelta(hours=4)), "2027-01-01")


class _Storage(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cache = root / "market.json"
        self.pending = root / "sale_pending.json"
        self.enterContext(patch.object(market, "HOME_MARKET_FILE", self.cache))
        self.enterContext(patch.object(market, "HOME_SALE_PENDING_FILE", self.pending))
        self.day = self.enterContext(patch.object(market, "market_day", return_value="2026-12-23"))


class MarketStoreTests(_Storage):
    def test_weekly_cache_survives_market_changes_and_expires_on_monday_in_china(self):
        self.day.return_value = "2026-12-31"
        market.remember_weekly_full("cn:a", self.day())
        self.assertTrue(market.weekly_full("cn:a"))
        self.assertFalse(market.weekly_full("cn:b"))
        self.assertFalse(market.weekly_full("jp:a"))
        self.day.return_value = "2027-01-03"
        market.remember_event("jp:a", self.day(), MARKET_EVENTS[20001])
        self.assertTrue(market.weekly_full("cn:a"))
        market.remember_weekly_full("cn:b", self.day())
        self.assertTrue(market.weekly_full("cn:a"))
        self.assertEqual(market.cached_event("jp:a"), MARKET_EVENTS[20001])
        self.day.return_value = "2027-01-04"
        self.assertFalse(market.weekly_full("cn:a"))
        self.assertFalse(market.weekly_full("cn:b"))
        with self.assertRaises(HomeReadError):
            market.remember_weekly_full("cn:a", "2027-01-03")
        self.assertFalse(market.weekly_full("cn:a"))

    def test_accounts_and_invalid_cache_and_refresh_during_read(self):
        self.assertIsNone(market.cached_event("a"))
        for text in ("[", "[]", '{"day":"2026-12-23","events":{"a":9999}}'):
            self.cache.write_text(text)
            self.assertIsNone(market.cached_event("a"))
        for name, event in (("a", 20003), ("b", 20004)):
            market.remember_event(name, self.day(), MARKET_EVENTS[event])
        self.assertEqual(market.cached_event("a"), MARKET_EVENTS[20003])
        self.assertEqual(market.cached_event("b"), MARKET_EVENTS[20004])
        self.day.return_value = "2026-12-24"
        self.assertIsNone(market.cached_event("a"))
        with self.assertRaises(HomeReadError):
            market.remember_event("a", "2026-12-23", MARKET_EVENTS[20005])
        market.remember_event("b", self.day(), MARKET_EVENTS[10001])
        self.assertIsNone(market.cached_event("a"))

    def test_uncertain_sale_blocks_replay_even_after_refresh(self):
        market.begin_sale("a", {300000: 10}, 10, weekly_before=100)
        self.day.return_value = "2026-12-24"
        market.check_pending("b")
        with self.assertRaises(HomeReadError):
            market.check_pending("a")
        with self.assertRaises(HomeReadError):
            market.begin_sale("a", {301000: 5}, 6, weekly_before=100)
        self.assertEqual(json.loads(self.pending.read_bytes())["a"]["items"], {"300000": 10})
        market.finish_sale("a")
        market.check_pending("a")
        self.pending.write_text("{")
        with self.assertRaises(HomeReadError):
            market.check_pending("a")


def _layer(frame, name, x, y):
    crop = cv2.imread(str(FIXTURES / f"sale_{name}.webp"))
    assert crop is not None
    h, w = crop.shape[:2]
    image = frame.copy()
    image[y : y + h, x : x + w] = crop
    return image


class HomeSalesTests(_Storage):
    @classmethod
    def setUpClass(cls):
        # 只保留实际参与识别的局部样本。把各状态下变动的区域还原到同一分辨率。
        cls.features = FeatureSet(debug=False, coco_json="", **config["template_matching"])
        cls.unknown = np.zeros((1080, 1920, 3), np.uint8)
        cls.journal = _layer(cls.unknown, "journal", 711, 361)
        cls.report = _layer(_layer(cls.unknown, "report_legend", 431, 362), "report_button", 738, 846)
        cls.prompt = _layer(cls.unknown, "prompt", 518, 450)
        rem = cv2.imread(str(Path(__file__).parent / "fixtures" / "home_hatch" / "remembered.png"))
        assert rem is not None
        cls.prompt_checked = cls.prompt.copy()
        cls.prompt_checked[537 : 537 + rem.shape[0], 865 : 865 + rem.shape[1]] = rem
        cls.claim = cls.unknown.copy()
        cls.board = cls.unknown.copy()
        base = _layer(cls.unknown, "cards", 648, 191)
        base = _layer(base, "basket", 1376, 163)
        base = _layer(base, "weekly", 1470, 990)
        cls.one = _layer(base, "mode", 1030, 193)
        cls.twelve = _layer(cls.one, "twelve", 1387, 174)
        cls.full = _layer(cls.one, "full", 1368, 176)
        base[314:477, 1384:1500] = 227
        cls.maximum = _layer(base, "zero", 1510, 170)
        cls.empty = _layer(cls.maximum, "mode", 1030, 193)
        cls.max_start = _layer(cls.maximum, "max_stock", 860, 254)
        cls.reordered = _layer(cls.max_start, "max_row", 644, 252)
        cls.max_first = _layer(cls.reordered, "max_first", 1382, 174)
        cls.max_pair = _layer(cls.reordered, "max_pair", 1382, 174)
        selected = _layer(cls.empty, "selected", 648, 255)
        cls.panel = _layer(selected, "panel", 1330, 348)
        cls.focus = _layer(cls.panel, "focus", 1450, 630)
        cls.typed = _layer(cls.panel, "quantity", 1330, 433)
        cls.done = _layer(cls.empty, "credit", 1470, 990)

    def setUp(self):
        super().setUp()
        executor = screen_executor()
        executor.feature_set = self.features
        executor.device_manager.hwnd_window.exe_full_path = "AzurPromiliaJP.exe"
        self.task: Any = BaseGameTask(executor, Mock(tr=str))
        self.task.lang = get_lang_accessor("en_US")
        self.task.current_account_id = ""
        self.task.is_loading_screen = Mock(return_value=False)
        self.task._ui_page_appear_in_frame = Mock(
            side_effect=lambda page, frame: (
                (page is page_claim_popup and frame is self.claim) or (page is page_home_order and frame is self.board)
            )
        )
        self.task.handle_claim_popup = Mock(return_value=True)
        self.task.ui_ensure = Mock()
        self.task.scroll_relative = Mock()
        self.task.send_key = Mock()
        self.task.loop = Mock()
        self.sales = HomeSales(self.task)
        self.single = _Sale({9002901: 1}, 25, (0, 10_000_000), True)
        self.now = 0.0
        self.task.active_time = Mock(side_effect=lambda: self.now)
        self.inputs = []

        def record_click(x, y=None, **kwargs):
            if isinstance(x, Box):
                self.inputs.append(x.name)
            else:
                assert y is not None
                self.inputs.append((round(x * 1920), round(y * 1080)))
            return True

        self.task.click = Mock(side_effect=record_click)

    def replay(self, *frames):
        sequence = iter(frames)

        def loop(time_out, *, raise_if_time_out=True):
            for frame in sequence:
                self.now += 0.7
                yield frame
            if isinstance(raise_if_time_out, BaseException):
                raise raise_if_time_out
            if raise_if_time_out:
                raise TimeoutError

        self.task.loop.side_effect = loop

    def test_leave_sales_retries_only_on_an_empty_verified_shipping_box(self):
        self.sales.opened = True
        self.replay(self.unknown, None, self.full, self.empty, self.empty, self.unknown, self.board)
        self.sales.leave()
        self.assertEqual(self.task.send_key.call_args_list, [call("esc"), call("esc")])
        self.assertFalse(self.inputs)
        self.task.send_key.reset_mock()
        self.replay(self.board)
        self.sales.leave()
        self.task.send_key.assert_not_called()
        self.replay(self.full, self.unknown)
        with self.assertRaisesRegex(HomeReadError, "exit sales"):
            self.sales.leave()
        self.task.send_key.assert_not_called()

    def test_real_cards_grades_cart_and_confirmation(self):
        self.assertTrue(view.sale_cards(self.empty)[0].matches(self.empty, 9002901, verify=True))
        self.assertFalse(view.sale_cards(self.empty)[0].matches(self.empty, 9002902))
        self.assertTrue(_cart(self.task, self.empty, {}, 0))
        self.assertTrue(_cart(self.task, self.one, {9002901: 1}, 25))
        self.assertFalse(_cart(self.task, self.one, {}, 0))
        self.assertFalse(_cart(self.task, self.one, {9002901: 2}, 25))
        self.assertFalse(_cart(self.task, self.one, {9002901: 1}, 26))
        ids = (
            9002901,
            9006301,
            9004201,
            9004204,
            9001401,
            1400101,
            9000301,
            9004202,
            1200025,
            1400201,
            1400601,
            1200007,
            1200019,
            350000,
            353000,
            303004,
        )
        quantities = dict.fromkeys(ids, 1)
        quantities[9002901] = 12
        self.assertTrue(_cart(self.task, self.full, quantities, 4087))
        self.assertIsNone(view.cart_numbers(self.full, (*ids[:3], 9004202, *ids[4:])))
        ingots = view.cart_icons(self.full, 15)[-1:]
        self.assertTrue(view.verify_icons(ingots, [353000]))
        self.assertFalse(view.verify_icons(ingots, [353002]))
        self.assertFalse(view.unchanged_icons(self.full, ingots))
        self.assertEqual(self.task.confirm_dialog_action(self.prompt), "checkbox")
        self.assertEqual(self.task.confirm_dialog_action(self.prompt_checked), "confirm")
        self.assertIsNone(self.task.confirm_dialog_action(self.unknown))
        self.assertEqual(_weekly(self.task, self.empty), (0, 10000000))
        self.assertEqual(_weekly(self.task, self.done), (25, 10000000))

    def test_empty_cart_ignores_title_but_requires_the_entire_total(self):
        empty = _layer(self.maximum, "zero_jp", 1531, 180)
        self.assertTrue(_cart(self.task, empty, {}, 0))
        # 装箱动画期间格子和总价可能分帧刷新。12180 的末位也是 0。
        stale = empty.copy()
        stale[180:234, 1531:1782] = self.max_pair[180:234, 1531:1782]
        self.assertFalse(_cart(self.task, stale, {}, 0))
        self.assertFalse(_cart(self.task, stale, {}, 180))
        empty[180:234, 1531:1782] = 220
        self.assertFalse(_cart(self.task, empty, {}, 0))

    def test_all_market_groups_require_three_exact_tags_in_any_order(self):
        for event in MARKET_EVENTS.values():
            image = self.journal.copy()
            for x, tag in zip((783, 921, 1058), sorted(event.tags, reverse=True), strict=True):
                icon = cv2.resize(item_texture(MARKET_ICONS[tag]), (86, 86), interpolation=cv2.INTER_AREA)
                alpha = icon[:, :, 3:] / 255
                image[376:462, x - 43 : x + 43] = icon[:, :, :3] * alpha + 203 * (1 - alpha)
            self.assertEqual(view.journal_event(image), event)
            image[376:462, 740:826] = image[376:462, 878:964]
            self.assertIsNone(view.journal_event(image))

    def test_after_inventory_scan_navigate_from_menu_or_hud_without_an_active_route(self):
        source = self.unknown.copy()
        for start in (page_menu, page_main):
            with self.subTest(start=start):
                self.task.ui_ensure.reset_mock()
                self.inputs.clear()
                self.task._ui_page_appear_in_frame.side_effect = lambda page, frame, start=start: (
                    (frame is source and page is start) or (frame is self.board and page is page_home_order)
                )
                self.replay(None, self.unknown, source, self.board, self.empty, self.empty)
                self.sales.open()
                self.task.ui_ensure.assert_called_once_with(page_home)
                self.assertEqual(self.inputs, [(91, 950)])

    def test_open_from_home_clicks_fixed_entry_without_ocr_and_retries_swallowed_clicks(self):
        home = self.unknown.copy()
        self.task.ocr = Mock(side_effect=AssertionError("HomeSales.open must not use OCR on page_home"))
        self.task._ui_page_appear_in_frame.side_effect = lambda page, frame: page is page_home and frame is home
        self.replay(home, home, home, None, self.unknown, home, self.empty, self.empty)
        self.assertIsNone(self.sales.open())
        self.assertEqual(self.inputs, [(270, 860)] * 2)
        self.task.ui_ensure.assert_not_called()
        self.task.ocr.assert_not_called()

    def test_shipping_report_retries_until_the_journal_replaces_it(self):
        self.replay(
            self.report,
            self.report,
            None,
            self.unknown,
            self.report,
            self.journal,
            self.journal,
            self.empty,
            self.empty,
        )
        self.assertEqual(self.sales.open(need_market=True), MARKET_EVENTS[20001])
        self.assertEqual(self.inputs, [(964, 882)] * 3 + [(1814, 186)])
        self.assertEqual(self.sales.last_sold, {})

    def test_shipping_report_requires_legend_button_and_label(self):
        no_label = self.report.copy()
        no_label[857:907, 875:1053] = 0
        button_only = _layer(self.unknown, "report_button", 738, 846)
        legend_only = _layer(self.unknown, "report_legend", 431, 362)
        self.replay(button_only, legend_only, no_label, None, self.unknown)
        with self.assertRaises(HomeReadError):
            self.sales.open()
        self.assertFalse(self.inputs)

    def test_confirm_dialog_takes_priority_during_entry_selection_and_exit(self):
        self.replay(self.prompt, self.prompt_checked, self.empty, self.empty)
        self.sales.open()
        self.replay(self.empty, self.prompt_checked, self.empty, self.empty, self.panel, self.one)
        self.assertEqual(self.sales._prepare({9002901: 1}), self.single)
        self.replay(self.prompt_checked, self.empty, self.board)
        self.sales.leave()
        confirm = FeatureList.confirm_button_2.value
        self.assertEqual(
            self.inputs,
            [FeatureList.dialog_remember_uncheck.value, confirm, confirm, (855, 322), (1515, 732), confirm],
        )
        self.task.send_key.assert_called_once_with("esc")

    def test_auto_journal_cached_even_on_open_only_and_close_retried(self):
        self.replay(
            self.board,
            self.unknown,
            None,
            self.board,
            self.journal,
            self.journal,
            self.journal,
            self.journal,
            self.unknown,
            self.empty,
            self.empty,
        )
        self.assertEqual(self.sales.open(), MARKET_EVENTS[20001])
        self.assertEqual(self.inputs, [(91, 950)] * 2 + [(1814, 186)] * 2)
        self.task.loop.reset_mock()
        self.assertTrue(self.sales.is_price_increased(9002901))
        self.assertEqual(
            HomeSales(self.task).price_increases([9002901, 9000301, 303000, 300000]),
            {9002901: True, 9000301: False, 303000: True, 300000: False},
        )
        self.task.loop.assert_not_called()

    def test_missing_popup_lazy_reopen_and_daily_refresh(self):
        self.replay(self.empty, self.empty)
        self.assertIsNone(self.sales.open())
        self.assertEqual(self.inputs, [])
        self.replay(*[self.empty] * 4, self.journal, self.journal, self.empty, self.empty)
        self.assertTrue(self.sales.price_increases([9002901])[9002901])
        self.assertEqual(self.inputs, [(93, 814)] * 2 + [(1814, 186)])
        self.day.return_value = "2026-12-24"
        partial = self.journal.copy()
        partial[:, 993:] = 0
        self.replay(self.empty, self.empty, partial, self.journal, None, self.journal, self.unknown)
        with self.assertRaises(HomeReadError):
            self.sales.market()
        self.assertIsNone(market.cached_event("jp:"))
        self.assertEqual(self.inputs[-1], (93, 814))

    def test_invalid_requests_empty_and_pending_fixed_sale_do_not_open(self):
        self.assertEqual(self.sales.sell({}), 0)
        self.assertEqual(self.sales.sell_max([]), 0)
        self.assertEqual(self.sales.price_increases([]), {})
        with self.assertRaises(ValueError):
            self.sales.price_increases([-1])
        for invalid in (
            {9002901: 0},
            {9002901: -1},
            {-1: 1},
            {9002901: True},
            dict.fromkeys(list(SALE_PRICES)[:17], 1),
        ):
            with self.assertRaises(ValueError):
                self.sales.sell(invalid)
        unsellable = next(item for item in BACKPACK_ITEMS if item not in SALE_PRICES)
        for ids in ([-1], [True], [9002901, unsellable], list(SALE_PRICES)[:17]):
            with self.assertRaises(ValueError):
                self.sales.sell_max(ids)
        market.begin_sale("jp:", {9002901: 1}, 25, weekly_before=0)
        with self.assertRaises(HomeReadError):
            self.sales.sell({9002901: 1})
        self.task.loop.assert_not_called()

    def test_sell_max_relocates_after_reorder_and_submits_actual_quantities(self):
        market.begin_sale("jp:", {9002901: 1}, 25, weekly_before=0)
        pending = self.pending.read_bytes()
        self.task.queue_context = Mock(pending_review="other")
        # 第一格整堆放入后，原第二格的爆谷移动到了第一格。
        self.replay(
            self.journal,
            self.journal,
            self.max_start,
            self.max_start,
            self.max_start,
            self.max_start,
            self.max_first,
            self.max_first,
            self.max_first,
            self.max_pair,
            self.max_pair,
            self.max_pair,
            self.prompt,
            self.prompt,
            self.prompt_checked,
            self.claim,
            self.claim,
            self.maximum,
            self.maximum,
            self.maximum,
        )
        with patch("src.home.sales._weekly", side_effect=[(0, 10000000)] * 4 + [(12180, 10000000)] * 3):
            self.assertEqual(self.sales.sell_max(iter([9002901, 9000301, 9002901])), 12180)
        self.assertEqual(self.sales.last_sold, {9002901: 485, 9000301: 1})
        self.assertEqual(
            self.inputs,
            [
                (1814, 186),
                (855, 322),
                (855, 322),
                (1582, 875),
                FeatureList.dialog_remember_uncheck.value,  # 确认框不受出售按钮冷却影响。
                FeatureList.dialog_remember_uncheck.value,
                FeatureList.confirm_button_2.value,
            ],
        )
        self.task.send_key.assert_not_called()
        self.assertEqual(market.cached_event("jp:"), MARKET_EVENTS[20001])
        self.assertEqual(self.pending.read_bytes(), pending)
        self.assertEqual(self.task.queue_context.pending_review, "other")

    def test_sell_max_retries_verified_cart_after_missed_readings_and_a_dropped_submit(self):
        missing_weekly = self.max_first.copy()
        missing_weekly[1005:1039, 1500:1843] = 0
        missing_total = self.max_first.copy()
        missing_total[180:234, 1531:1782] = 0
        self.replay(
            *[self.max_start] * 4,
            *[self.max_first] * 3,
            missing_weekly,
            self.max_first,
            missing_total,
            self.max_pair,  # 多出其他货品时不能点击。
            self.max_first,
            self.maximum,  # 确认框出现前货箱先清空。
            None,
            self.unknown,
            self.prompt,
            self.prompt_checked,
            self.claim,
            self.max_first,
            self.done,
            self.done,
            self.done,
        )

        def weekly(task, image):
            return (12125, 10_000_000) if np.shares_memory(image, self.done) else _weekly(task, image)

        with patch("src.home.sales._weekly", side_effect=weekly):
            self.assertEqual(self.sales.sell_max([9002901]), 12125)
        self.assertEqual(
            self.inputs,
            [(855, 322)]
            + [(1582, 875)] * 3
            + [FeatureList.dialog_remember_uncheck.value, FeatureList.confirm_button_2.value],
        )
        self.assertEqual(self.sales.last_sold, {9002901: 485})
        self.assertFalse(self.pending.exists())

    def test_sell_max_timeout_leaves_no_pending_sale_or_queue_block(self):
        self.task.queue_context = Mock(pending_review="")
        self.replay(*[self.max_start] * 4, *[self.max_first] * 3, self.maximum, self.unknown, self.maximum)
        with self.assertRaisesRegex(HomeReadError, "Could not verify sale proceeds"):
            self.sales.sell_max([9002901])
        self.assertEqual(self.inputs, [(855, 322), (1582, 875)])
        self.assertEqual(self.sales.last_sold, {})
        self.assertFalse(self.pending.exists())
        self.assertEqual(self.task.queue_context.pending_review, "")

    def test_max_switches_to_custom_and_only_caches_confirmed_weekly_credit(self):
        limit = 10_000_000
        before = limit - 298

        def weekly(task, image):
            return (limit if np.shares_memory(image, self.done) else before, limit)

        self.replay(
            *[self.maximum] * 5,  # 进入、两次切换定量模式
            self.unknown,
            None,
            self.empty,
            self.empty,
            self.panel,
            self.focus,
            self.focus,
            self.typed,
            self.typed,
            self.twelve,
            self.twelve,
            self.twelve,
            self.done,
            self.claim,
            self.twelve,
            self.done,
            self.done,
            self.done,
        )
        with patch("src.home.sales._weekly", side_effect=weekly):
            self.assertEqual(self.sales.sell_max([9002901]), 298)
        self.assertEqual(self.sales.last_sold, {9002901: 12})
        self.assertEqual(self.inputs, [(1197, 220)] * 2 + [(855, 322), (1516, 663)] + [(1515, 732)] * 2 + [(1582, 875)])
        self.assertFalse(self.pending.exists())
        self.assertTrue(market.weekly_full("jp:"))
        self.task.loop.reset_mock()
        self.assertEqual(self.sales.sell_max([9002901]), 0)
        self.assertFalse(self.sales.last_sold)
        self.assertEqual(HomeSales(self.task).sell({9002901: 5}), 0)
        self.task.loop.assert_not_called()

    def test_exact_and_unclipped_credit_at_weekly_limit(self):
        limit = 10_000_000
        for day, left in (("2026-12-23", 25), ("2026-12-28", 24)):
            self.day.return_value = day
            self.replay(self.one, self.one, self.done, self.done, self.done)
            before = (limit - left, limit)
            after = (before[0] + 25, limit)
            with patch("src.home.sales._weekly", side_effect=[before] * 2 + [after] * 3):
                self.assertEqual(self.sales._submit("jp:", day, _Sale({9002901: 1}, 25, before, True)), 25)
            self.assertTrue(market.weekly_full("jp:"))
            market.check_pending("jp:")

    def test_weekly_credit_arriving_before_empty_cart_never_resubmits(self):
        before = (9_999_975, 10_000_000)
        full = (10_000_000, 10_000_000)
        self.replay(self.one, self.one, self.one, self.one, self.unknown, self.done, self.done, self.done)
        with patch("src.home.sales._weekly", side_effect=[before] * 2 + [full] * 5):
            self.sales._submit("jp:", self.day(), _Sale({9002901: 1}, 25, before, True))
        self.assertEqual(self.inputs, [(1582, 875)])
        self.assertTrue(market.weekly_full("jp:"))
        market.check_pending("jp:")

    def test_weekly_readout_rejects_missing_digits_and_accepts_actual_overflow(self):
        with patch("src.home.sales.recognize", side_effect=[["1000000/1000000"], ["10000002/10000000"]]):
            self.assertIsNone(_weekly(self.task, self.empty))
            self.assertEqual(_weekly(self.task, self.done), (10_000_002, 10_000_000))

    def test_already_full_needs_two_matching_readings_before_skipping(self):
        full = (10_000_000, 10_000_000)
        self.replay(*[self.maximum] * 4, self.unknown)
        with patch("src.home.sales._weekly", side_effect=[full, None]), self.assertRaises(HomeReadError):
            self.sales.sell_max([9002901])
        self.assertFalse(market.weekly_full("jp:"))
        self.replay(*[self.maximum] * 4)
        with patch("src.home.sales._weekly", return_value=full):
            self.assertEqual(self.sales.sell_max([9002901]), 0)
        self.assertTrue(market.weekly_full("jp:"))
        self.assertFalse(self.pending.exists())
        self.assertFalse(self.inputs)

    def test_unconfirmed_limit_does_not_cache_or_release_pending_sale(self):
        before = (9_999_980, 10_000_000)
        full = (10_000_000, 10_000_000)
        self.replay(self.one, self.one, self.done, self.unknown, self.one, self.one)
        with (
            patch("src.home.sales._weekly", side_effect=[before, before, full, before, before]),
            self.assertRaises(HomeReadError),
        ):
            self.sales._submit("jp:", self.day(), _Sale({9002901: 1}, 25, before, True))
        self.assertFalse(market.weekly_full("jp:"))
        self.assertEqual(self.inputs, [(1582, 875)] * 2)
        with self.assertRaises(HomeReadError):
            market.check_pending("jp:")

    def test_max_retries_mode_and_card_only_while_original_stack_is_present(self):
        self.replay(
            self.empty,
            self.empty,
            self.empty,
            None,
            self.unknown,
            self.max_start,
            self.max_start,
            self.max_start,
            self.max_start,
            # 原位置库存有变，随后整行重排，右栏尚未刷新。两个状态都不能补点。
            self.maximum,
            self.maximum,
            self.reordered,
            self.reordered,
            self.max_first,
        )
        self.assertEqual(self.sales._prepare({9002901}), _Sale({9002901: 485}, 12125, (0, 10_000_000), False))
        self.assertEqual(self.inputs, [(1067, 220)] * 2 + [(855, 322)] * 2)
        self.task.send_key.assert_not_called()
        self.task.scroll_relative.assert_not_called()

    def test_max_requires_actual_card_price_above_base_before_selecting(self):
        self.replay(self.max_start, self.max_start, self.max_start, self.max_start)
        with patch.dict(SALE_PRICES, {9002901: 25}), self.assertRaisesRegex(HomeReadError, "did not increase"):
            self.sales.sell_max([9002901], require_increase=frozenset({9002901}))
        self.assertEqual(self.inputs, [])
        self.assertFalse(self.pending.exists())

    def test_positive_cache_needs_no_journal_or_navigation(self):
        market.remember_event("jp:", self.day(), MARKET_EVENTS[20006])
        self.assertEqual(self.sales.eligible({9001401: "increased", 9002601: "increased"}), [9001401])
        self.task.loop.assert_not_called()
        self.replay(self.empty, self.empty)
        self.assertEqual(self.sales.open(need_market=True), MARKET_EVENTS[20006])
        self.assertEqual(self.inputs, [])

    def test_max_refuses_partial_stack_extra_items_and_unexpected_quantity_panel(self):
        for case, after in (("partial", self.max_first), ("extra", self.max_pair), ("panel", self.panel)):
            with self.subTest(case=case):
                self.inputs.clear()
                # 此帧库存为 486，放入 485 不得当作整堆。
                self.replay(self.maximum, self.maximum, self.maximum, self.maximum, after, after, self.unknown)
                with self.assertRaises(HomeReadError):
                    self.sales.sell_max([9002901])
                self.assertEqual(self.inputs, [(855, 322)])
                self.assertFalse(self.pending.exists())
        self.task.send_key.assert_not_called()

    def test_retries_swallowed_mode_card_focus_digits_and_add_only_on_source(self):
        self.replay(
            self.maximum,
            self.maximum,
            self.maximum,
            None,
            self.unknown,
            self.empty,
            self.empty,
            self.empty,
            self.empty,
            self.panel,
            self.panel,
            self.focus,
            self.focus,
            self.typed,
            self.typed,
            self.unknown,
            self.twelve,
        )
        self.assertEqual(self.sales._prepare({9002901: 12}), _Sale({9002901: 12}, 300, (0, 10_000_000), True))
        self.assertEqual(self.inputs, [(1197, 220)] * 2 + [(855, 322)] * 2 + [(1516, 663)] * 2 + [(1515, 732)] * 2)
        self.assertEqual(
            self.task.send_key.call_args_list,
            [call("1", after_sleep=0.04), call("2", after_sleep=0.04), call("enter")] * 2,
        )

    def test_insufficient_stock_or_existing_selection_never_submitted(self):
        for source in (self.empty, self.one, self.panel, self.unknown):
            self.replay(source, source, source)
            with self.assertRaises(HomeReadError):
                self.sales._prepare({9002901: 487})
        self.assertEqual(self.inputs, [])
        self.assertFalse(self.pending.exists())

    def test_scroll_retries_swallowed_input_reverses_only_on_visible_bounce(self):
        moving = self.empty.copy()
        moving[401:845, 690:1240] = 195
        self.replay(*[self.empty] * 4, moving, self.empty, self.empty, self.unknown, None)
        with self.assertRaises(HomeReadError):
            self.sales._prepare({300000: 1})
        self.assertEqual(self.task.scroll_relative.call_args_list, [call(0.46, 0.56, -10)] * 2 + [call(0.46, 0.56, 10)])
        self.assertEqual(self.inputs, [])

    def test_market_rollover_before_open_cancels_sale_without_input(self):
        sales = HomeSales(self.task, expected_day=self.day())
        self.day.return_value = "2026-12-24"
        with self.assertRaisesRegex(HomeReadError, "Market refreshed"):
            sales.sell_max([9002901])
        self.task.loop.assert_not_called()
        self.assertFalse(self.pending.exists())

    def test_rollover_after_submit_blocks_confirm_and_preserves_review(self):
        self.replay(self.one, self.one, self.prompt)
        self.task.click.side_effect = lambda *_: setattr(self.day, "return_value", "2026-12-24")
        with self.assertRaises(HomeReadError):
            self.sales._submit("jp:", self.day(), self.single)
        self.task.click.assert_called_once_with(1582 / 1920, 875 / 1080)
        self.assertEqual(json.loads(self.pending.read_bytes())["jp:"]["weekly_before"], 0)

    def test_end_to_end_sale_rechecks_cart_after_credit_and_claim(self):
        self.replay(
            self.empty,
            self.empty,
            self.empty,
            self.empty,
            self.panel,
            self.one,
            self.one,
            self.one,
            self.one,
            self.one,
            self.prompt,
            self.prompt,
            self.prompt_checked,
            self.prompt_checked,
            self.prompt_checked,
            self.done,
            self.claim,
            self.claim,
            self.one,
            self.done,
            self.done,
            self.done,
        )
        self.assertEqual(self.sales.sell({9002901: 1}), 25)
        self.assertEqual(
            self.inputs,
            [(855, 322), (1515, 732)]
            + [(1582, 875)] * 2
            + [FeatureList.dialog_remember_uncheck.value] * 2
            + [FeatureList.confirm_button_2.value] * 2,
        )
        self.assertEqual(self.task.handle_claim_popup.call_count, 2)
        market.check_pending("jp:")

    def test_fixed_sale_retries_original_cart_and_delayed_prompt_with_one_pending_record(self):
        unreadable = self.one.copy()
        unreadable[1005:1039, 1500:1843] = 0
        for case, transition in (("empty", self.empty), ("unreadable weekly", unreadable)):
            with self.subTest(case=case):
                self.inputs.clear()
                self.replay(
                    self.one,
                    self.one,
                    transition,
                    None,
                    self.unknown,
                    self.one,
                    self.one,
                    *[self.prompt] * 3,
                    *[self.prompt_checked] * 5,
                    self.done,
                    self.done,
                    self.done,
                )
                with patch.object(market, "begin_sale", wraps=market.begin_sale) as begin:
                    self.assertEqual(self.sales._submit("jp:", self.day(), self.single), 25)
                begin.assert_called_once_with("jp:", self.single.items, 25, weekly_before=0)
                self.assertEqual(
                    self.inputs,
                    [(1582, 875)] * 2
                    + [FeatureList.dialog_remember_uncheck.value] * 3
                    + [FeatureList.confirm_button_2.value] * 3,
                )
                market.check_pending("jp:")

    def test_confirmation_before_submit_and_after_claim_or_credit_in_both_modes(self):
        # 弹窗动画中仍可能看清底层的出售模式和货箱。
        overlay = _layer(self.one, "prompt", 518, 450)
        self.assertTrue(view.sale_mode(overlay))
        for fixed, (case, transition) in product((True, False), (("claim", self.claim), ("credit", self.done))):
            with self.subTest(fixed=fixed, case=case):
                self.inputs.clear()
                self.replay(
                    overlay,
                    self.prompt_checked,
                    self.one,
                    self.one,
                    self.empty,
                    transition,
                    self.prompt,
                    self.prompt_checked,
                    self.done,
                    self.done,
                    self.done,
                )
                with patch.object(self.task, "handle_confirm", wraps=self.task.handle_confirm) as handle:
                    self.assertEqual(self.sales._submit("jp:", self.day(), self.single, fixed_quantity=fixed), 25)
                self.assertEqual(handle.call_count, 4)
                actions = [FeatureList.dialog_remember_uncheck.value, FeatureList.confirm_button_2.value]
                self.assertEqual(self.inputs, [*actions, (1582, 875), *actions])
                market.check_pending("jp:")

    def test_no_confirm_option_and_late_confirmation_with_a_changed_cart(self):
        self.replay(self.one, self.one, self.claim, self.claim, self.done, self.done, self.done)
        self.sales._submit("jp:", self.day(), self.single)
        market.check_pending("jp:")
        self.inputs.clear()
        self.replay(self.one, self.one, self.twelve, self.unknown, self.twelve, self.prompt, self.prompt_checked)
        with self.assertRaises(HomeReadError):
            self.sales._submit("jp:", self.day(), self.single)
        self.assertEqual(
            self.inputs, [(1582, 875), FeatureList.dialog_remember_uncheck.value, FeatureList.confirm_button_2.value]
        )
        with self.assertRaises(HomeReadError):
            market.check_pending("jp:")

    def test_ambiguous_confirmation_never_clicks_the_cart_underneath(self):
        self.replay(self.one, self.one, self.one)
        with (
            patch.object(self.task, "_resolve_confirm_target", return_value=("ambiguous", None)),
            patch.object(self.task, "handle_confirm", wraps=self.task.handle_confirm) as handle,
            self.assertRaisesRegex(HomeReadError, "before submission"),
        ):
            self.sales._submit("jp:", self.day(), self.single)
        self.assertEqual(handle.call_count, 3)
        self.assertFalse(self.inputs)
        self.assertFalse(self.pending.exists())

    def test_weekly_limit_and_input_exception(self):
        self.replay(self.one, self.one)
        with patch("src.home.sales._weekly", return_value=(99, 100)), self.assertRaises(HomeReadError):
            self.sales._submit("jp:", self.day(), self.single)
        self.assertFalse(self.pending.exists())
        self.replay(self.one, self.one)
        self.task.click.side_effect = InterruptedError
        with self.assertRaises(InterruptedError):
            self.sales._submit("jp:", self.day(), self.single)
        with self.assertRaises(HomeReadError):
            market.check_pending("jp:")
