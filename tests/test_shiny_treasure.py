import unittest
from unittest.mock import Mock, call

import cv2
from ok.feature.Box import Box
from ok.feature.FeatureSet import FeatureSet

from src.config import config
from src.core.base_game_task import BaseGameTask
from src.data.feature_list import FeatureList as F
from src.data.page import page_home, page_home_shiny_treasure, page_main
from src.home.shiny_treasure import ShinyTreasureShop
from tests.test_home_fixtures import screen_executor


class TestShinyTreasure(unittest.TestCase):
    def setUp(self):
        self.task = Mock(is_loading_screen=Mock(return_value=False))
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
                "reward": None,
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
        self.assertEqual(task.click.call_args_list, [call(0.665, 0.628, after_sleep=1)] * 4)
        self.assertEqual(task.send_key.call_args_list, [call("esc", after_sleep=1)])

    def test_page_route_enters_and_retries_hovered_shiny_entry_and_ignores_purchase_dialog(self):
        executor = screen_executor()
        # ty: ignore[invalid-argument-type]  ok-script 3.0.27 运行时接收拆分模板配置。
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
        self.assertIsNone(shop._find_item(sold, [F.shiny_discount]))
        self.assertEqual(shop._get_page(cards), shop.CARDS)
        required = [F.shiny_discount, F.shiny_rainbow]
        badge = shop._find_item(cards, required)
        self.assertLess(badge.center()[0], 350)
        # 移除幻彩卡的折扣标记，其他卡的折扣不能触发购买。
        cards[170:230, 270:328] = 0
        self.assertIsNone(shop._find_item(cards, required))
        self.assertEqual(shop._get_page(cv2.imread("ok_templates/shiny_48-26.png")), shop.PURCHASE_MAX)

    def test_slider_positions(self):
        task, shop = self.task, self.shop
        task.width = 2560
        task.box_of_screen = Mock()
        for x in (1125, 1230, 1338):
            slider = Mock()
            slider.center.return_value = (round(x * 2560 / 1920), 822)
            task.find_one = Mock(return_value=slider)
            self.assertEqual(shop._get_page("dialog"), shop.PURCHASE_MAX if x == 1338 else shop.PURCHASE)
