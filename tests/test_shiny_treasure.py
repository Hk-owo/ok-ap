import unittest
from unittest.mock import Mock, call, patch

import cv2
from ok.feature.Box import Box
from ok.feature.FeatureSet import FeatureSet

from src.config import config
from src.core.base_game_task import BaseGameTask
from src.data.feature_list import FeatureList as F
from src.data.page import page_home, page_home_shiny_treasure, page_main
from src.home.shiny_treasure import ItemRule, ShinyTreasureShop
from tests.test_home_fixtures import screen_executor


class TestShinyTreasure(unittest.TestCase):
    def setUp(self):
        self.task = Mock(config={}, is_loading_screen=Mock(return_value=False))
        self.shop = ShinyTreasureShop(self.task)

    def test_stop_shopping_after_three_failed_purchases(self):
        task, shop = self.task, self.shop
        task.ui_ensure = Mock(return_value=True)
        task._ui_page_appear_in_frame = Mock(side_effect=lambda page, frame: page is page_home and frame == "home")
        shop._wait_page = Mock()
        task.loop = Mock(
            side_effect=[
                iter(["shop", "max", "reward", "shop", "max", "max", "max", "max"]),
                iter(["max", "shop"]),
            ]
        )
        shop._get_page = Mock(
            side_effect=lambda frame: {
                "shop": shop.CHARACTER,
                "max": shop.PURCHASE_MAX,
                "reward": shop.CHARACTER,
            }[frame]
        )
        task.handle_claim_popup = Mock(side_effect=lambda frame: frame == "reward")
        shop._find_item = Mock(return_value="badge")
        task.log_info = Mock()
        task.click_box = Mock()
        task.click = Mock()
        task.send_key = Mock()
        shop.run()
        self.assertEqual(task.ui_ensure.call_args_list, [call(page_home_shiny_treasure), call(page_main)])
        shop._wait_page.assert_called_once_with(shop.CHARACTER)
        self.assertEqual(task.click.call_args_list, [call(0.665, 0.628, name="闪亮奇珍购买", after_sleep=1)] * 4)
        task.sleep.assert_any_call(0.5)
        self.assertEqual(task.click_box.call_count, 2)
        self.assertEqual(task.send_key.call_args_list, [call("esc", after_sleep=1)])

    def test_page_route_enters_and_retries_hovered_shiny_entry_and_ignores_purchase_dialog(self):
        executor = screen_executor()
        # ty: ignore[invalid-argument-type]  ok-script 3.0.36 运行时接收拆分模板配置。
        executor.feature_set = FeatureSet(debug=False, coco_json=None, **config["template_matching"])
        executor.exit_event.is_set.return_value = False
        task = BaseGameTask(executor, Mock())
        home = cv2.imread("ok_templates/screenshot_20261127_220754.png")
        shop_page = cv2.imread("ok_templates/shiny_19-17.png")
        dialog = cv2.imread("ok_templates/shiny_48-26.png")
        assert home is not None and shop_page is not None and dialog is not None

        hovered_home = home.copy()
        patch_img = home[944:1034, 266:356]
        scaled = cv2.resize(patch_img, (round(90 * 1.1), round(90 * 1.1)), interpolation=cv2.INTER_LINEAR)
        sx, sy = (scaled.shape[1] - 90) // 2, (scaled.shape[0] - 90) // 2
        hovered_home[944:1034, 266:356] = scaled[sy : sy + 90, sx : sx + 90]
        self.assertIsNone(task.find_one(F.shiny_entry, frame=hovered_home))
        self.assertFalse(task._ui_page_appear_in_frame(page_home_shiny_treasure, dialog))

        frames = iter([home, home, hovered_home, shop_page, shop_page, shop_page, home])
        now = 0.0

        def next_frame():
            nonlocal now
            now += 0.6
            return next(frames)

        task.next_frame = next_frame
        task.active_time = lambda: now
        task.sleep = Mock()
        task.click = Mock()
        task.send_key = Mock()
        self.assertTrue(task.ui_ensure(page_home_shiny_treasure))
        expected = task.box_of_screen(0.1510, 0.8963, 0.1729, 0.9333)
        self.assertEqual(len(task.click.call_args_list), 2)
        for click_call in task.click.call_args_list:
            box = click_call.args[0]
            self.assertEqual(
                (box.x, box.y, box.width, box.height), (expected.x, expected.y, expected.width, expected.height)
            )

        self.assertTrue(task.ui_ensure(page_home))
        task.send_key.assert_called_once_with("esc")

    def test_shop_targets(self):
        features = FeatureSet(
            debug=False, coco_json="ok_templates/coco_annotations.json", **config["template_matching"]
        )
        task, shop = self.task, self.shop
        task.width = 1920
        task.height = 1080
        task.box_of_screen = Mock(
            side_effect=lambda x, y, r, b: Box(
                round(x * 1920), round(y * 1080), round((r - x) * 1920), round((b - y) * 1080)
            )
        )
        task.find_feature = Mock(side_effect=lambda key, frame, **kw: features.find_feature(frame, key.value, **kw))
        task.find_one = lambda *args, **kw: next(iter(task.find_feature(*args, **kw)), None)
        sold = cv2.imread("ok_templates/shiny_19-17.png")
        cards = cv2.imread("ok_templates/shiny_cards.png")
        assert cards is not None and sold is not None
        self.assertEqual(shop._get_page(sold), shop.CHARACTER)
        self.assertIsNone(shop._find_item(sold, [ItemRule(requires=[])]))
        self.assertEqual(shop._get_page(cards), shop.CARDS)
        required = ItemRule(requires=[F.shiny_rainbow])
        badge = shop._find_item(cards, [required])
        self.assertLess(badge.center()[0], 350)
        # 移除幻彩卡的折扣标记，其他卡的折扣不能触发购买。
        cards[170:230, 270:328] = 0
        self.assertIsNone(shop._find_item(cards, [required]))
        self.assertEqual(shop._get_page(cv2.imread("ok_templates/shiny_48-26.png")), shop.PURCHASE_MAX)

        gifts = cv2.imread("ok_templates/shiny_gifts.png")
        assert gifts is not None
        self.assertEqual(shop._get_page(gifts), shop.GIFT)
        for i, icon in enumerate(ShinyTreasureShop.GIFTS.values()):
            with self.subTest(icon=icon):
                x, y = shop._find_item(gifts, [ItemRule(requires=[icon])], offset=0.11).center()
                self.assertAlmostEqual(x, 298 + 257 * (i % 6), delta=3)
                self.assertAlmostEqual(y, 324 + 360 * (i // 6), delta=3)
        jewelry = ItemRule(requires=[F.shiny_gift_jewelry])
        tea = ItemRule(requires=[F.shiny_gift_tea])
        self.assertIsNone(
            shop._find_item(
                gifts,
                [ItemRule(requires=[F.shiny_gift_jewelry, F.shiny_gift_tea])],
                offset=0.11,
            )
        )
        # 即使上一栏也出现折扣标记，礼物页也只搜索标题以下的商品。
        gifts[110:175, 265:330] = gifts[290:355, 265:330]
        gifts[290:355, 265:330] = 0
        self.assertGreater(shop._find_item(gifts, [ItemRule(requires=[])], offset=0.11).center()[1], 215)
        self.assertIsNone(shop._find_item(gifts, [jewelry], offset=0.11))
        task.find_feature.reset_mock()
        self.assertIsNotNone(shop._find_item(gifts, [jewelry, tea], offset=0.11))
        self.assertEqual(sum(c.args[0] == F.shiny_discount for c in task.find_feature.call_args_list), 1)

    def test_disabled_categories_skip_navigation(self):
        task, shop = self.task, self.shop
        task.config = dict.fromkeys(shop.SWITCHES.values(), False)
        shop.run()
        task.ui_ensure.assert_not_called()
        task.config["购买幻彩星结卡"] = True
        task.loop = Mock(return_value=[])
        shop._wait_page = Mock()
        shop._buy_page = Mock(return_value=True)
        shop.run()
        shop._wait_page.assert_called_once_with(shop.CARDS)
        shop._buy_page.assert_called_once_with(shop.CARDS, [{"requires": [F.shiny_rainbow]}])

    def test_gift_switch_and_selection(self):
        task, shop = self.task, self.shop
        task.loop = Mock(return_value=[])
        standard = [
            (shop.CHARACTER, [ItemRule(requires=[])]),
            (shop.CARDS, [ItemRule(requires=[F.shiny_rainbow])]),
            (shop.KIBO, [ItemRule(requires=[], excludes=[F.shiny_egg])]),
        ]
        gifts = [ItemRule(requires=[F.shiny_gift_jewelry]), ItemRule(requires=[F.shiny_gift_tea])]
        for settings, expected in (
            ({"水晶饰品套装": True}, standard),
            ({"购买礼物": True}, standard),
            ({"购买礼物": True, "水晶饰品套装": True, "特制花草茶": True}, [*standard, (shop.GIFT, gifts)]),
        ):
            with self.subTest(settings=settings):
                task.config = settings
                shop._scroll_page = Mock()
                shop._wait_page = Mock()
                shop._buy_page = Mock(return_value=True)
                shop.run()
                self.assertEqual(shop._wait_page.call_args_list, [call(page) for page, _ in expected])
                purchases = [*expected[:3], expected[2], *expected[3:]]
                self.assertEqual(shop._buy_page.call_args_list, [call(page, rules) for page, rules in purchases])

    def test_missing_category_area(self):
        self.task.find_one.return_value = None
        with (
            patch.object(page_home_shiny_treasure, "relative_box", None),
            self.assertRaisesRegex(ValueError, "分类搜索区域"),
        ):
            self.shop._get_page("shop")

    def test_kibo_egg_switch(self):
        executor = screen_executor()
        executor.feature_set = FeatureSet(
            debug=False, coco_json="ok_templates/coco_annotations.json", **config["template_matching"]
        )
        matcher = ShinyTreasureShop(BaseGameTask(executor, Mock()))
        kibo = cv2.imread("ok_templates/shiny_kibo.png")
        self.task.loop.return_value = []
        self.shop._wait_page = Mock()
        self.shop._scroll_page = Mock()
        for enabled in (False, True):
            self.task.config = {"购买角色养成": False, "购买幻彩星结卡": False, "购买奇波蛋": enabled}
            self.shop._buy_page = Mock(return_value=True)
            self.shop.run()
            self.assertEqual(self.shop._buy_page.call_count, 2)
            for purchase in self.shop._buy_page.call_args_list:
                self.assertEqual(matcher._find_item(kibo, purchase.args[1]) is not None, enabled)

    def test_failed_first_page_stops_before_scroll_and_gifts(self):
        task, shop = self.task, self.shop
        task.config = {"购买角色养成": False, "购买幻彩星结卡": False, "购买礼物": True, "特制花草茶": True}
        task.loop.return_value = []
        shop._wait_page = Mock()
        shop._scroll_page = Mock()
        shop._buy_page = Mock(return_value=False)
        shop.run()
        shop._wait_page.assert_called_once_with(shop.KIBO)
        shop._buy_page.assert_called_once()
        shop._scroll_page.assert_not_called()

    def test_kibo_scroll_retries_only_on_kibo_page(self):
        task, shop = self.task, self.shop
        before = cv2.imread("ok_templates/shiny_kibo.png")
        after = cv2.imread("ok_templates/shiny_19-17.png")
        task.loop.return_value = [None, before, before, before, after]
        shop._get_page = Mock(side_effect=[None, shop.KIBO, shop.KIBO, shop.KIBO])
        shop._wait_page = Mock()
        shop._scroll_page(shop.KIBO)
        shop._wait_page.assert_called_once_with(shop.KIBO)
        self.assertEqual(task.scroll.call_args_list, [call(0.5, 0.5, -24, after_sleep=1, step=4, step_sleep=0.06)] * 2)

    def test_slider_positions(self):
        task, shop = self.task, self.shop
        task.width = 2560
        task.box_of_screen = Mock()
        for x in (1125, 1230, 1338):
            slider = Mock()
            slider.center.return_value = (round(x * 2560 / 1920), 822)
            task.find_one = Mock(return_value=slider)
            self.assertEqual(shop._get_page("dialog"), shop.PURCHASE_MAX if x == 1338 else shop.PURCHASE)
