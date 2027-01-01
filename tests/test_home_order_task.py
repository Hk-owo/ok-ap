import json
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, call, patch

import cv2
import numpy as np
from ok.task.exceptions import TaskDisabledException

from src.config import config
from src.core.base_game_task import BaseGameTask
from src.data.home_buildings import HOME_DIR, HomeBuilding
from src.data.home_orders import (
    BACKPACK_ITEMS,
    FOOD_PRIORITIES,
    ITEM_RECIPES,
    ORDER_CATALOG,
    ORDER_DEMANDS,
    PARTICLE_IDS,
    PARTICLE_TAB,
    output_ids,
)
from src.data.home_tabs import Order
from src.data.lang import get_lang_accessor
from src.home.buildings import BuildingNavigator
from src.home.inventory import COMPASS_NAMES, PARTICLE_DISMISS_POS, HomeInventory
from src.home.orders.board import BoardScan, OrderBoard
from src.home.planner import plan, preview_request
from src.home.production import ProductionPanel
from src.home.reading import HomeReadError, ratio, unmet_order_totals
from src.home.scheduler import select_orders
from src.home.workshop import Workshop
from src.image.home_inventory import (
    PARTICLE_PILL,
    TABS,
    active_tab,
    backpack_tab,
    grid,
    particle_popup_visible,
    particle_slots,
)
from src.image.home_items import reference_frame
from src.image.home_order_board import Card, board_row
from src.image.home_recipes import (
    find_recipe_cards,
    ingredient_grade,
    matches_recipe_detail,
    material_choice_info,
    material_slot_selected,
    product_grade,
)
from src.image.raid_notice import raid_notice_visible
from src.tasks.onetime.home_daily_task import HomeDailyTask
from tests.test_home_fixtures import FIXTURES, fixture_frame, screen_executor


class OrderPlanningTests(unittest.TestCase):
    def test_catalog_covers_every_manufacturable_order_and_all_backpack_tabs(self):
        data = json.loads((HOME_DIR / "orders/orders.json").read_text(encoding="utf-8"))
        full = json.loads((HOME_DIR / "recipes/recipes.json").read_text(encoding="utf-8"))
        self.assertEqual((data["server"], data["version"]), (full["server"], full["version"]))
        self.assertTrue(any(tier == 1 and len(needs) == 2 for tier, needs in data["orders"].values()))
        self.assertEqual({backpack_tab(i) for i in BACKPACK_ITEMS}, set(TABS) | {PARTICLE_TAB})
        self.assertTrue(all(v.icon.is_file() for v in BACKPACK_ITEMS.values()))
        for tier, needs in data["orders"].values():
            for item, count in needs:
                self.assertIn(item, BACKPACK_ITEMS)
                if tier > 1:
                    self.assertIn(item, ORDER_DEMANDS[tier, count])
                    self.assertIn(item, ITEM_RECIPES)
        for item, recipe in ITEM_RECIPES.items():
            self.assertIn(item, BACKPACK_ITEMS)
            self.assertTrue(recipe.buildings)
            self.assertGreater(recipe.seconds, 0)
            self.assertIn(item, {p.item.item_id for p in recipe.products})
            for slot in recipe.ingredients:
                if len(slot.options) > 1 and slot.options[0].item.item_type == 3:
                    self.assertTrue(slot.affects_quality or slot.material_group in (5, 6, 18))
                for opt in slot.options:
                    self.assertIn(opt.item.item_id, BACKPACK_ITEMS)
                    if opt.item.item_type != 3:
                        self.assertEqual(opt.item.item_type, 10)
                        self.assertEqual(opt.count, 1)
        identities = Counter((v.tab, v.grade, v.rarity, v.icon) for v in BACKPACK_ITEMS.values())
        self.assertEqual(
            {i for i, v in BACKPACK_ITEMS.items() if identities[v.tab, v.grade, v.rarity, v.icon] > 1},
            set(COMPASS_NAMES),
        )
        task = Mock()
        self.assertEqual(HomeInventory(task).scan(items=[]), Counter())
        task.ui_ensure.assert_not_called()

    def test_choose_most_whole_orders_in_board_order(self):
        large, small = Order(350000, 7), Order(350000, 3)
        snapshot = {"revision": 0, "requests": [], "batches": [], "stock": {350000: {"last_count": 7, "consumed": 0}}}
        recipe = select_orders(snapshot, [large, small, small], False)
        self.assertEqual(recipe.ingredients, ((350000, 3), (350000, 3)))
        self.assertEqual(snapshot["requests"], [])

    def test_catalog_groups_duplicate_clients_without_merging_tiers_or_quantities(self):
        rows = json.loads((HOME_DIR / "orders/orders.json").read_text(encoding="utf-8"))["orders"]
        by_variant = {}
        for key, (tier, requirements) in rows.items():
            variant = tier, tuple((i, n) for i, n in requirements)
            by_variant[variant] = min(int(key), by_variant.get(variant, int(key)))
        self.assertEqual({(order.tier, order.materials): key for key, order in ORDER_CATALOG.items()}, by_variant)
        self.assertEqual(len(ORDER_CATALOG), len(by_variant))
        self.assertTrue(all(order.coins > 0 and order.name for order in ORDER_CATALOG.values()))
        self.assertEqual(ORDER_CATALOG[1000001].name, ORDER_CATALOG[1101041].name)
        self.assertEqual([ORDER_CATALOG[i].tier for i in (1000001, 1101041)], [1, 3])
        self.assertEqual([ORDER_CATALOG[i].coins for i in (1103065, 1104045)], [15000, 18000])


class OrderBlacklistTests(unittest.TestCase):
    def board(self, frame, *keys, refresh=True):
        task = Mock(executor=screen_executor())
        task.active_time.side_effect = range(0, 200, 2)
        cards = board_row(frame)
        board = OrderBoard(task, blacklist=keys, refresh_blacklist=refresh)
        board._row = Mock(return_value=(frame, cards))
        board._read_count = Mock(return_value=len(cards))
        board._count = Mock(return_value=len(cards))
        board._refresh_count = Mock()
        return board

    def test_dual_material_order_uses_the_requested_amount_not_just_the_name(self):
        image = fixture_frame("mixed_board.jpg", 618, 79)
        for height in (720, 1080, 1440):
            frame = reference_frame(cv2.resize(image, (height * 16 // 9, height)))
            _, card, *_ = board_row(frame)
            self.assertTrue(self.board(frame, 1103065)._blacklisted(frame, card))
            self.assertFalse(self.board(frame, 1104045)._blacklisted(frame, card))
        japanese = fixture_frame("ja_board.jpg", 615, 77)
        card = board_row(japanese)[0]
        self.assertTrue(self.board(japanese, 1101008)._blacklisted(japanese, card))
        self.assertFalse(self.board(japanese, 1102008)._blacklisted(japanese, card))

    def test_scaled_submit_text_is_not_an_extra_advanced_order(self):
        source = fixture_frame("ready_badge.webp", 1600, 300)
        for height in (720, 900, 1080, 1440, 2160):
            with self.subTest(height=height):
                frame = reference_frame(cv2.resize(source, (height * 16 // 9, height)))
                self.assertEqual([(c.x, c.tier, c.ready) for c in board_row(frame)], [(1700, 2, True)])

    def test_disabled_refresh_excludes_ready_and_missing_orders_without_marking_a_partial_scan(self):
        frame = fixture_frame("second_row.jpg", 618, 79)
        board = self.board(frame, 1104062, 1104051, refresh=False)
        self.assertEqual(board.scan(), BoardScan([Order(313002, 73)], 0))
        board.task.loop.assert_not_called()
        board.task.click.assert_not_called()

    def test_blacklist_takes_priority_over_refresh_for_missing_ordinary_orders(self):
        missing = fixture_frame("mixed_board.jpg", 618, 79)
        board = self.board(missing, 1103065, refresh=False)
        board.task.loop.return_value = [missing, missing]
        self.assertEqual(board.scan(ordinary=True, refresh_ordinary=True), BoardScan([], 0))
        board._refresh_count.assert_not_called()
        board.task.click.assert_not_called()

    def test_non_blacklisted_ready_ordinary_card_is_still_delivered(self):
        frame = fixture_frame("ready_cards.jpg", 625, 430)
        for refresh in (False, True):
            with self.subTest(refresh=refresh):
                board = self.board(frame, 1103038, refresh=refresh)
                board._refresh_count.return_value = 0
                board.task.loop.return_value = [frame, frame]
                board._count.side_effect = [2, 2, 2, 2, 1] if refresh else [2, 2, 1]
                self.assertEqual(board.scan(ordinary=True), BoardScan([], 1))
                board.task.click.assert_called_once_with(*board_row(frame)[1].button)

    def test_ordinary_refresh_can_replace_a_ready_order_without_enabling_delivery(self):
        frame = fixture_frame("ready_cards.jpg", 625, 430)
        new = frame.copy()
        new[:, 645:947] = frame[:, 947:1249]
        board = self.board(frame, 1103038)
        board._refresh_count.side_effect = [1, 1, 0, 0]
        board.task.loop.return_value = [frame, frame, new, new]
        self.assertEqual(board.scan(), BoardScan([], 0))
        board.task.click.assert_called_once_with(*board_row(frame)[0].refresh_button)

    def test_refresh_retries_unchanged_ready_card_then_plans_the_replacement(self):
        frame = fixture_frame("second_row.jpg", 618, 79)
        unknown = np.zeros_like(frame)
        new = frame.copy()
        new[:, 1247:1549] = frame[:, 642:944]
        board = self.board(frame, 1104051)
        board.task._ui_page_appear_in_frame.side_effect = lambda page, image: image is not unknown
        # 连续吞两次，随后新卡先于刷新计数出现。旧帧短暂回闪时不能重发。
        board.task.loop.return_value = [None, unknown] + [frame] * 6 + [new, frame, new, new]
        board._refresh_count.side_effect = [3] * 8 + [2, 2]
        self.assertEqual(board.scan(), BoardScan([Order(313002, 73), Order(1200019, 60), Order(313002, 73)], 0))
        self.assertEqual(board.task.click.call_args_list, [call(*board_row(frame)[2].refresh_button)] * 3)

    def test_repeated_blacklisted_card_uses_remaining_refreshes_then_skips_only_blocked_cards(self):
        frame = fixture_frame("mixed_board.jpg", 618, 79)
        board = self.board(frame, 1103061, 1103062)
        board.task.loop.return_value = [frame] * 6
        board._refresh_count.side_effect = [2, 2, 1, 1, 0, 0]
        self.assertEqual(board.scan(), BoardScan([Order(1200025, 28)], 0))
        self.assertEqual(board.task.click.call_args_list, [call(*board_row(frame)[0].refresh_button)] * 2)
        board.task.loop.assert_called_once()


def _backpack_task(menu, frames):
    task = Mock()
    task.active_time.return_value = 0.0
    timeline = iter(frames)

    def capture():
        at, frame = next(timeline)
        task.active_time.return_value = at
        if isinstance(frame, Exception):
            raise frame
        return frame

    task.loop.side_effect = lambda *args, **kwargs: BaseGameTask.loop(task, *args, **kwargs)
    task.loop_with_raid_notice = BaseGameTask.loop_with_raid_notice.__get__(task)
    task.next_frame.side_effect = capture
    task.is_loading_screen.return_value = False
    task._ui_page_appear_in_frame.side_effect = lambda page, frame: frame is menu
    return task


def _with_raid_notice(frame):
    covered = frame.copy()
    notice = cv2.imread(str(FIXTURES / "inventory_raid_notice.png"))
    assert notice is not None
    covered[504:663, :423] = notice
    return covered


class BoardAndInventoryTests(unittest.TestCase):
    def test_ingredient_rows_and_chance_are_independent_of_the_output_stars(self):
        task = HomeDailyTask(screen_executor(), Mock())
        task.lang = get_lang_accessor("zh_CN")
        panel = ProductionPanel(BuildingNavigator(task), HomeBuilding.COOKING_POT)
        for name, grades, product, exact in (
            ("stew5345", "5345", 4, True),
            ("stew2453", "2453", 3, False),
            ("stew3524", "3524", 3, False),
            ("stew4232", "4232", 2, False),
            ("stew5111", "5111", 1, False),
            ("stew1111", "1111", 1, True),
            ("granary5554", "5554", 4, False),
        ):
            frame = fixture_frame(name + ".png", 1250, 350)
            with self.subTest(name=name):
                self.assertEqual(panel.no_upgrade_chance(frame), exact)
            for height in (720, 900, 1080, 1440, 2160):
                with self.subTest(name=name, height=height):
                    scaled = cv2.resize(
                        frame,
                        (height * 16 // 9, height),
                        interpolation=cv2.INTER_AREA if height < 1080 else cv2.INTER_LINEAR,
                    )
                    self.assertEqual([ingredient_grade(scaled, i) for i in range(4)], list(map(int, grades)))
                    self.assertEqual(product_grade(scaled), product)

    def test_backpack_raid_timer_on_dark_sidebar_is_distinct_from_activity_text(self):
        inventory = fixture_frame("inventory.jpg", 167, 160)
        covered = _with_raid_notice(inventory)
        for height in (720, 900, 1080, 1440, 2160):
            with self.subTest(height=height):
                size = (height * 16 // 9, height)
                self.assertTrue(raid_notice_visible(cv2.resize(covered, size, interpolation=cv2.INTER_AREA)))
                self.assertFalse(raid_notice_visible(cv2.resize(inventory, size, interpolation=cv2.INTER_AREA)))
        for name in ("screenshot_20260925_133317.png", "screenshot_20261129_171645.png"):
            with self.subTest(activity=name):
                self.assertFalse(raid_notice_visible(cv2.imread(f"ok_templates/{name}")))

    def test_backpack_waits_out_raid_notice_before_confirming_or_retrying_entry(self):
        menu = np.zeros((1080, 1920, 3), np.uint8)
        inventory = fixture_frame("inventory.jpg", 167, 160)
        covered = _with_raid_notice(inventory)
        # 模拟入口点击已生效和连续被吞。通知消失后只有菜单仍在才允许补点。
        for retries in ([], [(12.2, menu), (13.1, menu)]):
            with self.subTest(retries=len(retries)):
                task = _backpack_task(
                    menu, [(0, menu), (1, covered), (6, covered), (12, covered), *retries, (13.5, inventory)]
                )
                self.assertEqual(HomeInventory(task)._open(), 33)
                self.assertEqual(task.click.call_args_list, [call(0.598, 0.902, after_sleep=0.25)] * (1 + len(retries)))
                task.send_key.assert_not_called()

    def test_raid_notice_breaks_backpack_grid_stability_and_blocks_tab_clicks(self):
        inventory = fixture_frame("inventory.jpg", 167, 160)
        covered = _with_raid_notice(inventory)
        task = _backpack_task(
            None, [(0, inventory), (0.1, covered), (0.4, covered), (4, covered), (8, inventory), (8.2, inventory)]
        )
        image = HomeInventory(task)._tab_frame(33, select=True)
        self.assertEqual(cv2.norm(image, inventory), 0)
        self.assertEqual(task.next_frame.call_count, 6)
        task.click.assert_not_called()

        unknown = np.full_like(inventory, 255)
        task = _backpack_task(None, [(0, covered), (1, covered), (1.2, unknown), (2, TaskDisabledException())])
        with self.assertRaises(TaskDisabledException):
            HomeInventory(task)._equipment_frame(1, select=True)
        task.click.assert_not_called()

    def test_backpack_raid_wait_is_bounded_and_does_not_send_escape(self):
        covered = _with_raid_notice(fixture_frame("inventory.jpg", 167, 160))
        task = _backpack_task(None, [(second, covered) for second in range(96)])
        with self.assertRaisesRegex(HomeReadError, "Could not close backpack"):
            HomeInventory(task)._close_backpack()
        self.assertEqual(task.active_time(), 95)
        task.click.assert_not_called()
        task.send_key.assert_not_called()

    def test_backpack_raid_during_scroll_preserves_the_next_page_and_counts(self):
        first = fixture_frame("inventory.jpg", 167, 160)
        last = fixture_frame("materials_end.jpg", 167, 160)
        covered = _with_raid_notice(last)
        menu = np.zeros_like(first)
        task = _backpack_task(
            menu,
            [
                (0, first),
                (0.1, first),
                (0.3, first),
                (0.4, last),
                *((second, covered) for second in range(1, 51)),
                (51, last),
                (51.2, last),
                (52, covered),
                (52.5, np.full_like(first, 255)),
                (53, last),
                (54, menu),
            ],
        )
        with patch("src.home.inventory.recognize", side_effect=[["12"], ["34"]]):
            self.assertEqual(HomeInventory(task).scan([300000, 351000]), {300000: 12, 351000: 34})
        task.scroll_relative.assert_called_once()
        task.click.assert_not_called()
        task.send_key.assert_called_once_with("esc", after_sleep=0.4)
        self.assertEqual(task.active_time(), 54)

    def test_backpack_retries_missed_click_only_on_a_fresh_menu_frame(self):
        menu = np.zeros((1080, 1920, 3), np.uint8)
        inventory = fixture_frame("inventory.jpg", 167, 160)
        task = _backpack_task(menu, [(0, menu), (0.5, menu), (0.8, None), (1.2, menu), (1.5, inventory)])
        self.assertEqual(HomeInventory(task)._open(), 33)
        self.assertEqual([c.args for c in task.click.call_args_list], [(0.598, 0.902)] * 2)

    def test_backpack_does_not_click_through_an_unknown_page_or_report_zero_stock(self):
        blank = np.zeros((1080, 1920, 3), np.uint8)
        menu = blank.copy()
        task = _backpack_task(menu, [(0, menu), (0.5, None), (1, blank), (4, blank), (7, None)])
        with self.assertRaisesRegex(HomeReadError, "Backpack did not open"):
            HomeInventory(task).scan([300000])
        task.click.assert_called_once()
        task.send_key.assert_not_called()

    def test_backpack_confirms_late_transition_without_clicking_again(self):
        menu = np.zeros((1080, 1920, 3), np.uint8)
        inventory = fixture_frame("inventory.jpg", 167, 160)
        task = _backpack_task(menu, [(4.5, menu), (5.4, menu), (5.6, None), (6.0, inventory)])
        self.assertEqual(HomeInventory(task)._open(), 33)
        task.click.assert_called_once_with(0.598, 0.902, after_sleep=0.25)

    def test_backpack_confirmation_propagates_cancellation(self):
        menu = np.zeros((1080, 1920, 3), np.uint8)
        task = _backpack_task(menu, [(4.5, menu), (5.0, None), (5.5, TaskDisabledException())])
        with self.assertRaises(TaskDisabledException):
            HomeInventory(task)._open()
        task.click.assert_called_once_with(0.598, 0.902, after_sleep=0.25)

    def test_backpack_takes_precedence_over_residual_menu_marker(self):
        inventory = fixture_frame("inventory.jpg", 167, 160)
        task = _backpack_task(inventory, [(0, inventory)])
        self.assertEqual(HomeInventory(task)._open(), 33)
        task.click.assert_not_called()

    def test_bright_highlights_outside_backpack_are_not_a_tab(self):
        task = _backpack_task(None, [(0, np.full((1080, 1920, 3), 255, np.uint8)), (7, None)])
        with self.assertRaisesRegex(HomeReadError, "Backpack did not open"):
            HomeInventory(task)._open()
        task.click.assert_not_called()

    def test_equipment_backpack_also_finishes_opening(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[453:473, 179:199] = 255
        frame[179:199, 427:447] = 255
        task = _backpack_task(None, [(0, frame)])
        self.assertIsNone(HomeInventory(task)._open())
        task.click.assert_not_called()

    def test_backpack_timeout_does_not_click_in_the_confirmation_window(self):
        menu = np.zeros((1080, 1920, 3), np.uint8)
        task = _backpack_task(menu, [(5.0, menu), (6.5, menu), (7.0, None)])
        with self.assertRaisesRegex(HomeReadError, "Backpack did not open"):
            HomeInventory(task)._open()
        self.assertEqual(task.next_frame.call_count, 3)
        task.click.assert_not_called()

    def test_backpack_repeated_animation_frame_is_not_a_settled_grid(self):
        final = fixture_frame("inventory.jpg", 167, 160)
        sliding = final.copy()
        sliding[241:912] = final[235:906]
        task = _backpack_task(None, [(0, sliding), (0.04, sliding), (0.10, final), (0.20, final), (0.30, final)])
        image = HomeInventory(task)._tab_frame(33)
        self.assertEqual(cv2.norm(image, final), 0)
        self.assertEqual(task.next_frame.call_count, 5)
        task.click.assert_not_called()

    def test_backpack_retries_a_dropped_tab_click_from_the_previous_category(self):
        frame = fixture_frame("inventory.jpg", 167, 160)
        task = _backpack_task(None, [(at, frame) for at in (0, 0.3, 0.8, 1, 1.3, 1.5)])
        with patch("src.home.inventory.active_tab", side_effect=[31, 31, None, 31, 33, 33]):
            HomeInventory(task)._tab_frame(33, select=True)
        self.assertEqual([c.args for c in task.click.call_args_list], [(879 / 1920, 190 / 1080)] * 2)

    def test_food_preview_grades_across_gold_and_blue_backgrounds(self):
        for grade in range(1, 6):
            frame = fixture_frame(f"food_grade_{grade}.png", 1492, 348)
            for height in (720, 900, 1080, 1440, 2160):
                with self.subTest(grade=grade, height=height):
                    scaled = cv2.resize(frame, (height * 16 // 9, height), interpolation=cv2.INTER_AREA)
                    self.assertEqual(product_grade(scaled), grade)

    def test_incomplete_star_row_is_not_a_lower_grade(self):
        frame = fixture_frame("food_grade_3.png", 1492, 348)
        for left in (1538, 1558):
            with self.subTest(left=left):
                partial = frame.copy()
                partial[356:394, left : left + 19] = 0
                self.assertEqual(product_grade(partial), 0)
        plain = cv2.imread("ok_templates/home_recipes_cooking_shop_all_recipes_4_retake.png")
        self.assertEqual(product_grade(plain), 0)

    def test_card_colors_without_language_or_title_matching(self):
        frame = fixture_frame("tier_badges.png", 747, 307)
        self.assertEqual([c.tier for c in board_row(frame)], [2, 1, 3, 2])
        ready = board_row(fixture_frame("ready_cards.jpg", 625, 430))
        self.assertEqual([(c.tier, c.ready) for c in ready], [(1, True), (1, True)])

    def test_visual_scanner_handles_scaled_frames_grade_rarity_and_bottom(self):
        for height in (720, 900, 1080, 1440):
            with self.subTest(height=height):

                def read(name, tab):
                    raw = fixture_frame(name + ".jpg", 167, 160)
                    f = reference_frame(cv2.resize(raw, (height * 16 // 9, height), interpolation=cv2.INTER_AREA))
                    self.assertEqual(active_tab(f), tab)
                    cells, more = grid(f, tab)
                    return [c.items[0] for c in cells], more

                ids, more = read("inventory", 33)
                self.assertEqual(more, 19)
                self.assertEqual(len(ids), 45)
                self.assertEqual(ids[:5], [300001, 300000, 317001, 301001, 301000])
                self.assertEqual(ids[19:24], list(range(400101, 400106)))
                ids, more = read("materials_end", 33)
                self.assertFalse(more)
                self.assertEqual(len(ids), 33)
                self.assertEqual(ids[3], 313011)  # The clamped first row has no selection outline.
                self.assertEqual(ids[16:22], [351001, 353002, 353016, 350000, 350006, 351000])
                ids, more = read("ingredients", 203)
                self.assertFalse(more)
                self.assertEqual(len(ids), 21)
                self.assertIn(307005, ids)
                self.assertIn(307014, ids)

    def test_small_icon_offset_does_not_drop_materials(self):
        # A two-pixel gap between the detected row and the artwork used to
        # drop four real stacks while leaving their neighbours readable.
        frame = fixture_frame("materials_end.jpg", 167, 160)
        baseline, _ = grid(frame, 33)
        self.assertEqual(len(baseline), 33)
        with patch("src.image.home_inventory._rows", return_value=sorted({c.y - 2 for c in baseline})):
            shifted, _ = grid(frame, 33)
        self.assertEqual([c.items for c in shifted], [c.items for c in baseline])

    def test_kiln_recipe_card_and_detail_use_backpack_art_without_new_menu_entries(self):
        f = fixture_frame("kiln.jpg", 445, 166)
        mirror = ITEM_RECIPES[303004]
        kiln = HomeBuilding.ELEMENTAL_KILN
        self.assertTrue(find_recipe_cards(f, mirror, kiln))
        self.assertTrue(matches_recipe_detail(f, mirror, kiln))
        self.assertFalse(matches_recipe_detail(f, ITEM_RECIPES[303007], kiln))

    def test_gold_potato_art_is_not_a_selection_border(self):
        picker = fixture_frame("potato_picker.png", 595, 350)
        for h in (720, 900, 1080, 1440, 2160):
            frame = reference_frame(cv2.resize(picker, (h * 16 // 9, h)))
            self.assertEqual(
                [material_slot_selected(frame, x) for x in (657, 805, 953, 1101, 1249)],
                [True, False, False, False, False],
            )

    def test_wood_picker_uses_the_intended_item(self):
        frame = fixture_frame("wood.jpg", 300, 246)
        self.assertIsNotNone(material_choice_info(frame))
        worker = Mock()
        worker._wood_matches.return_value = False
        worker._picker.return_value = frame
        for wood, x in [(300000, 879), (300001, 1027)]:
            Workshop._choose_wood(worker, None, ITEM_RECIPES[350006], wood)
            worker._select.assert_called_with(x, ITEM_RECIPES[350006], BACKPACK_ITEMS[wood].icon)

    def test_two_card_ordinary_toggle_and_submission_count(self):
        task = Mock()
        frame = fixture_frame("ready_cards.jpg", 625, 430)
        task.next_frame.return_value = frame
        board = OrderBoard(task)
        board._row = Mock(return_value=(frame, board_row(frame)))
        board._read_count = Mock(return_value=2)
        task.loop.return_value = [frame, frame]
        task.active_time.return_value = 0
        board._count = Mock(side_effect=[2, 1, 1, 0])
        self.assertEqual(board.scan(), BoardScan([], 0))
        task.click.assert_not_called()
        self.assertEqual(board.scan(ordinary=True), BoardScan([], 2))
        self.assertEqual(task.click.call_count, 2)

    def test_unconfirmed_submission_never_clicks_twice(self):
        task = Mock()
        frame = fixture_frame("ready_cards.jpg", 625, 430)
        task.next_frame.return_value = frame
        board = OrderBoard(task)
        board._row = Mock(return_value=(frame, board_row(frame)))
        board._read_count = Mock(return_value=2)
        task.loop.return_value = [frame, frame]
        task.active_time.return_value = 0
        board._count = Mock(side_effect=[2, None])
        report = Mock()
        with self.assertRaises(HomeReadError):
            board.scan(ordinary=True, on_submit=report)
        task.click.assert_called_once()
        report.assert_not_called()

    def test_refresh_rechecks_same_slot_until_last_refresh_is_ready_then_confirms_delivery(self):
        missing = fixture_frame("mixed_board.jpg", 618, 79)
        ready = fixture_frame("ready_cards.jpg", 625, 160)
        cards = board_row(missing)
        card = cards[1]  # 双材料普通单，两边是高级单。
        task = Mock()
        task.active_time.side_effect = range(0, 100, 2)
        board = OrderBoard(task)
        board._read_count = Mock(return_value=4)
        board._row = Mock(return_value=(missing, cards))
        # 连续吞两次点击。刷新后先看到一帧黄色特效，随后仍为缺料的同款订单。
        frames = [missing] * 6 + [ready, missing, missing, ready, ready]
        task.loop.side_effect = [frames, [ready, ready]]
        board._refresh_count = Mock(side_effect=[2] * 6 + [1, 1, 1, 0, 0])
        board._count = Mock(side_effect=[4] * (len(frames) + 1) + [3])
        report = Mock()
        result = board.scan(ordinary=True, refresh_ordinary=True, on_submit=report)
        self.assertEqual(result, BoardScan([], 1))
        self.assertEqual(task.click.call_args_list, [call(*card.refresh_button)] * 4 + [call(*card.button)])
        report.assert_called_once_with(1)

    def test_refresh_exhaustion_skips_shortages_but_still_submits_ready_cards(self):
        frame = fixture_frame("ja_board.jpg", 615, 77)
        frame[:, 930:1240] = fixture_frame("ready_cards.jpg", 625, 160)[:, 930:1240]
        cards = board_row(frame)
        for left in ([0, 0], [1, 1, 0, 0]):
            with self.subTest(left=left):
                task = Mock()
                task.active_time.side_effect = range(0, 100, 2)
                board = OrderBoard(task)
                board._read_count = Mock(return_value=4)
                board._row = Mock(return_value=(frame, cards))
                task.loop.side_effect = [[frame] * len(left), [frame, frame]]
                board._refresh_count = Mock(side_effect=left)
                board._count = Mock(side_effect=[4] * (len(left) + 1) + [3])
                self.assertEqual(board.scan(ordinary=True, refresh_ordinary=True), BoardScan([], 1))
                clicks = [call(*cards[0].refresh_button)] * left[0] + [call(*cards[1].button)]
                self.assertEqual(task.click.call_args_list, clicks)

    def test_refresh_never_replays_on_changed_materials_before_counter_updates(self):
        missing = fixture_frame("mixed_board.jpg", 618, 79)
        replacement = fixture_frame("ja_board.jpg", 615, 77)
        ready = fixture_frame("ready_cards.jpg", 625, 160)
        task = Mock()
        board = OrderBoard(task)
        task.active_time.side_effect = range(0, 100, 2)
        task.loop.return_value = [missing, missing, replacement, missing, missing, ready, ready]
        board._count = Mock(return_value=4)
        board._refresh_count = Mock(side_effect=[3, 3, 3, 3, 3, 2, 2])
        card = board_row(missing)[1]
        self.assertTrue(board._refresh_card(card, 4, refresh_ordinary=True)[1].ready)
        task.click.assert_called_once_with(*card.refresh_button)

    def test_refresh_skips_unknown_frames_and_never_clicks_when_already_ready(self):
        missing = fixture_frame("ja_board.jpg", 615, 77)
        ready = fixture_frame("ready_cards.jpg", 625, 160)
        card = board_row(missing)[0]
        task = Mock()
        board = OrderBoard(task)
        task.active_time.side_effect = range(0, 100, 2)
        task.loop.return_value = [None, missing, missing, missing, np.zeros_like(missing), ready, ready]
        task._ui_page_appear_in_frame.side_effect = [False, False, True, True, True, True]
        board._count = Mock(return_value=4)
        board._refresh_count = Mock(return_value=None)
        self.assertTrue(board._refresh_card(card, 4, refresh_ordinary=True)[1].ready)
        task.click.assert_not_called()

    def test_refresh_opt_in_and_unconfirmed_timeout(self):
        missing = fixture_frame("ja_board.jpg", 615, 77)
        cards = board_row(missing)
        task = Mock()
        board = OrderBoard(task)
        board._read_count = Mock(return_value=4)
        board._row = Mock(return_value=(missing, cards))
        self.assertEqual(board.scan(ordinary=True), BoardScan([], 0))
        self.assertEqual(board.scan(refresh_ordinary=True), BoardScan([], 0))
        task.loop.assert_not_called()
        task.active_time.side_effect = range(0, 100, 2)
        task.loop.return_value = [missing, missing, None, missing, missing]
        task._ui_page_appear_in_frame.side_effect = [True, True, False, False]
        board._count = Mock(return_value=4)
        board._refresh_count = Mock(return_value=1)
        with self.assertRaises(HomeReadError):
            board.scan(ordinary=True, refresh_ordinary=True)
        task.click.assert_called_once_with(*cards[0].refresh_button)

    def test_one_row_per_scroll_and_no_production_for_ordinary(self):
        task = Mock()
        board = OrderBoard(task)
        first = fixture_frame("mixed_board.jpg", 618, 79)
        second = fixture_frame("second_row.jpg", 618, 79)
        board._row = Mock(side_effect=[(f, board_row(f)) for f in (first, second)])
        board._read_count = Mock(return_value=8)
        task.loop.return_value = [second, second]
        task.active_time.return_value = 0
        board._count = Mock(side_effect=[8, 7])
        task.next_frame.return_value = second
        with patch(
            "src.home.orders.board.recognize", side_effect=[["0/35", "3/21", "4/28"], ["0/73", "3/60", "280/280"]]
        ) as read:
            scan = board.scan()
        self.assertEqual([o.item for o in scan.orders], [1200007, 1200016, 1200025, 313002, 1200019, 351000])
        self.assertEqual(read.call_count, 2)
        self.assertEqual(board._row.call_count, 2)
        self.assertEqual(scan.submitted, 0)
        task.click.assert_not_called()

    def test_delivery_pass_stops_when_the_planned_count_is_reached(self):
        task = Mock()
        board = OrderBoard(task)
        image = fixture_frame("second_row.jpg", 618, 79)
        task.next_frame.return_value = image
        board._row = Mock(return_value=(image, board_row(image)))
        board._read_count = Mock(return_value=8)
        task.loop.return_value = [image, image]
        task.active_time.return_value = 0
        board._count = Mock(side_effect=[8, 7])
        confirmed = []
        with patch("src.home.orders.board.recognize", return_value=["280/280"]):
            scan = board.scan(planned=[Order(351000, 280)], on_delivery=confirmed.append)
        self.assertEqual(scan.submitted, 1)
        self.assertEqual(confirmed, [Order(351000, 280)])
        task.scroll_relative.assert_not_called()

    def test_delivery_does_not_spend_an_unrelated_or_unreadable_ready_card(self):
        image = fixture_frame("second_row.jpg", 618, 79)
        for order, text in (
            (Order(351000, 281), "280/280"),
            (Order(351000, 280), "?"),
            (Order(351000, 280), "0/280"),
            (Order(351000, 280), "01280"),
            (Order(351000, 280), "2801280"),
            (Order(313002, 280), "280/280"),
        ):
            task = Mock()
            task.next_frame.return_value = image
            board = OrderBoard(task)
            board._row = Mock(return_value=(image, board_row(image)))
            board._read_count = Mock(return_value=4)
            task.loop.return_value = [image]
            task.active_time.return_value = 0
            board._count = Mock(return_value=4)
            confirmed = []
            with patch("src.home.orders.board.recognize", return_value=[text]):
                scan = board.scan(planned=[order], on_delivery=confirmed.append)
            self.assertFalse(scan.submitted)
            self.assertFalse(confirmed)
            task.click.assert_not_called()

    def test_delivery_requires_the_count_to_drop_before_acknowledgement(self):
        task = Mock()
        image = fixture_frame("second_row.jpg", 618, 79)
        task.next_frame.return_value = image
        board = OrderBoard(task)
        board._row = Mock(return_value=(image, board_row(image)))
        board._read_count = Mock(return_value=4)
        task.loop.return_value = [image, image]
        task.active_time.return_value = 0
        board._count = Mock(side_effect=[4, None])
        confirmed = []
        with patch("src.home.orders.board.recognize", return_value=["280/280"]), self.assertRaises(HomeReadError):
            board.scan(planned=[Order(351000, 280)], on_delivery=confirmed.append)
        task.click.assert_called_once()
        self.assertFalse(confirmed)

    def test_first_row_scrolls_back_from_lower_row_and_waits_for_settled_cards(self):
        task = Mock()
        first = fixture_frame("mixed_board.jpg", 618, 79)
        lower = fixture_frame("ja_second_row.webp", 618, 430)
        # 第一次滚轮未生效，短暂回到顶部后又看到了下一排。
        task.loop.return_value = [lower, None, lower, first, lower, first, first]
        _, cards = OrderBoard(task)._row(0, 4)
        self.assertEqual(cards, board_row(first))
        self.assertEqual(task.scroll_relative.call_args_list, [call(0.665, 0.5, 15, after_sleep=0.45)] * 3)
        task.click.assert_not_called()

    def test_stuck_lower_row_is_never_submitted_as_the_first_row(self):
        task = Mock()
        board = OrderBoard(task)
        board._read_count = Mock(return_value=8)
        lower = fixture_frame("ja_second_row.webp", 618, 430)
        task.loop.return_value = [lower, lower, None]
        with self.assertRaises(HomeReadError):
            board.scan(ordinary=True)
        self.assertEqual(task.scroll_relative.call_count, 2)
        task.click.assert_not_called()

    def test_row_retries_wheel_before_returning_a_settled_new_row(self):
        task = Mock()
        first = fixture_frame("mixed_board.jpg", 618, 79)
        second = fixture_frame("second_row.jpg", 618, 79)
        task.loop.return_value = [first, None, first, first, second, second]
        _, row = OrderBoard(task)._row(1, 4, board_row(first)[0].y)
        self.assertEqual(row, board_row(second))
        self.assertEqual(task.scroll_relative.call_count, 3)

    def test_scroll_after_submitting_the_entire_first_row(self):
        first = fixture_frame("mixed_board.jpg", 618, 79)
        second = fixture_frame("ja_second_row.webp", 618, 430)
        # 上排交空后，下排徽章还在 y=819，材料和提交按钮在看板下沿之外。
        cleared = np.zeros_like(second)
        cleared[655:924] = second[430:699]
        moving = np.zeros_like(second)
        moving[555:924] = second[430:799]
        self.assertEqual(board_row(cleared), [])
        task = Mock()
        # 连续两次滚轮被吞。滚动开始后，即使还看不到完整卡片，也不再滚动。
        task.loop.return_value = [cleared, None, cleared, cleared, moving, second, second]
        _, cards = OrderBoard(task)._row(1, 4, board_row(first)[0].y)
        self.assertEqual(cards, board_row(second))
        self.assertEqual(task.scroll_relative.call_args_list, [call(0.665, 0.5, -15, after_sleep=0.45)] * 3)
        task.click.assert_not_called()

    def test_no_scroll_on_unknown_frames_or_when_second_row_already_arrived(self):
        second = fixture_frame("ja_second_row.webp", 618, 430)
        off_board = np.zeros_like(second)
        off_board[655:924] = second[430:699]
        task = Mock()
        task._ui_page_appear_in_frame.side_effect = lambda page, frame: frame is not off_board
        task.loop.return_value = [None, off_board, np.zeros_like(second)]
        board = OrderBoard(task)
        with self.assertRaises(HomeReadError):
            board._row(1, 4, 324)
        task.loop.return_value = [second, second]
        _, cards = board._row(1, 4, 324)
        self.assertEqual(cards, board_row(second))
        task.scroll_relative.assert_not_called()
        task.click.assert_not_called()

    def test_same_order_retries_until_the_count_drops_but_never_clicks_a_replacement(self):
        frame = fixture_frame("ready_cards.jpg", 625, 430)
        card = board_row(frame)[0]
        changed = frame.copy()
        x, y = card.x, card.y + 141
        changed[y - 24 : y + 24, x - 24 : x + 24] = 255 - changed[y - 24 : y + 24, x - 24 : x + 24]
        for second, expected in [(frame, 3), (changed, 1)]:
            task = Mock()
            task.loop.return_value = [frame, second, frame, frame]
            task.active_time.side_effect = range(0, 20, 2)
            board = OrderBoard(task)
            board._count = Mock(side_effect=[2, 2, 2, 1])
            self.assertEqual(board._submit(card, 2, None), (True, None))
            self.assertEqual(task.click.call_count, expected)

    def test_order_replacement_between_count_reads_still_ends_retries(self):
        frame = fixture_frame("ready_cards.jpg", 625, 430)
        card = board_row(frame)[0]
        replacement = frame.copy()
        materials = card.materials(replacement)
        materials[:] = 255 - materials
        task = Mock()
        board = OrderBoard(task)

        def frames():
            for now, image in ((0, frame), (0.02, frame), (0.04, replacement), (0.06, frame), (1.6, frame), (2, frame)):
                task.active_time.return_value = now
                yield image

        task.loop.return_value = frames()
        board._count = Mock(side_effect=[2, 2, 2, 1])
        self.assertEqual(board._submit(card, 2, None), (True, None))
        self.assertEqual(board._count.call_count, 4)
        task.click.assert_called_once_with(*card.button)

    def test_a_stuck_wheel_cannot_duplicate_four_orders(self):
        task = Mock()
        image = fixture_frame("mixed_board.jpg", 618, 79)
        task.loop.return_value = [image, image]
        with self.assertRaises(HomeReadError):
            OrderBoard(task)._row(1, 4, board_row(image)[0].y)

    def test_unknown_icon_or_unlisted_quantity_is_not_a_recipe(self):
        frame = fixture_frame("mixed_board.jpg", 618, 79)
        board = OrderBoard(Mock())
        board._read_count = Mock(return_value=4)
        board._row = Mock(return_value=(frame, board_row(frame)))
        with patch("src.home.orders.board.recognize", return_value=["0/36", "3/21", "4/28"]):
            self.assertEqual(board.scan(), BoardScan([Order(1200016, 21), Order(1200025, 28)], 0, skipped=1))
        board.task.logger.warning.assert_called_once()

    def test_tilted_second_row_card_identifies_detailed_souvenir_and_rejects_mismatch(self):
        frame = fixture_frame("ja_second_row.webp", 618, 430)
        cards = board_row(frame)
        self.assertEqual([(c.tier, c.ready) for c in cards], [(3, False), (2, False), (1, True), (1, True)])
        for height in (720, 1080, 1440):
            with self.subTest(height=height):
                scaled = cv2.resize(
                    frame,
                    (height * 16 // 9, height),
                    interpolation=cv2.INTER_AREA if height < 1080 else cv2.INTER_LINEAR,
                )
                self.assertEqual(cards[0].identify(scaled, 23), 1200005)
                self.assertEqual(cards[1].identify(scaled, 280), 351000)
        self.assertIsNone(cards[0].identify(frame, 35))
        self.assertIsNone(cards[0].identify(frame, 28))
        self.assertIsNone(Card(10, 10, 3, False).identify(frame, 23))


class OrderQuantityTests(unittest.TestCase):
    def test_misread_slash_with_stock_keeps_both_souvenir_orders(self):
        frame = fixture_frame("second_row.jpg", 618, 79)
        _, gold, _, _ = board_row(frame)
        board = OrderBoard(Mock())
        board._read_count = Mock(return_value=2)
        board._row = Mock(return_value=(frame, [gold, gold]))
        with patch("src.home.orders.board.recognize", return_value=["7160", "7160"]):
            self.assertEqual(board.scan(), BoardScan([Order(1200019, 60), Order(1200019, 60)], 0))
        board.task.click.assert_not_called()

    def test_misread_slash_with_stock_on_other_products(self):
        frame = fixture_frame("ja_second_row.webp", 618, 430)
        with patch("src.home.orders.board.recognize", return_value=["1123", "1051280"]):
            orders = list(OrderBoard(Mock())._orders(frame, board_row(frame)))
        self.assertEqual(orders, [Order(1200005, 23), Order(351000, 280)])

    def test_unmet_order_candidates_do_not_change_normal_ratios(self):
        for text, expected in (
            ("0/60", ("0", 60)),
            ("１２／６０", ("12", 60)),
            ("167/167", ("167", 167)),
            ("1.5K/2000", ("1.5K", 2000)),
        ):
            with self.subTest(text=text):
                self.assertEqual(ratio(text), expected)
                self.assertEqual(unmet_order_totals(text), ())

    def test_missing_or_misread_slash_only_produces_unmet_totals(self):
        for text, expected in (
            ("060", (60,)),
            ("0800", (800,)),
            ("0100", (100,)),
            ("０ １６０", (60, 160)),
            ("0123", (23, 123)),
            ("015", (5, 15)),
            ("0I60", (60,)),
            ("0l60", (60,)),
            ("0|60", (60,)),
            ("７ １６０", (60, 160)),
            ("1I60", (60,)),
            ("12l60", (60,)),
            ("59|60", (60,)),
            ("715", (15,)),
            ("1115", (15, 115)),
            ("60I60", ()),
            ("61l60", ()),
        ):
            with self.subTest(text=text):
                self.assertIsNone(ratio(text))
                self.assertEqual(unmet_order_totals(text), expected)
        for text in ("", "0", "000", "0060", "160", "760", "0/0", "0/", "/60", "0/abc", "0I060", "0||60"):
            with self.subTest(text=text):
                self.assertEqual(unmet_order_totals(text), ())

    def test_missing_slash_uses_tier_and_real_icons_only_on_unmet_cards(self):
        frame = fixture_frame("second_row.jpg", 618, 79)
        _, gold, purple, _ = board_row(frame)
        board = OrderBoard(Mock())
        for label in ("0160", "7160"):
            with self.subTest(label=label), patch("src.home.orders.board.recognize", return_value=[label, label]):
                self.assertEqual(
                    list(board._orders(frame, [gold, replace(purple, ready=False)])),
                    [Order(1200019, 60), Order(351000, 160)],
                )
        with patch("src.home.orders.board.recognize", return_value=["015"]):
            self.assertEqual(list(board._orders(frame, [gold])), [Order(1200019, 15)])
        for card, label, reason in (
            (purple, "0160", "ready"),
            (purple, "7160", "ready"),
            (purple, "0/160", "ready"),
            (gold, "60/60", "ready"),
            (gold, "60160", "demand"),
            (gold, "160", "quantity"),
            (gold, "1.5K/60", "non-integer"),
            (gold, "0/160", "demand"),
            (gold, "05", "icon"),
        ):
            with self.subTest(label=label), patch("src.home.orders.board.recognize", return_value=[label]):
                self.assertEqual(list(board._orders(frame, [card])), [])
                self.assertIn(reason, board.task.logger.warning.call_args.args[0])
        board.task.click.assert_not_called()

    def test_incomplete_ocr_batch_cannot_shift_quantities_between_cards(self):
        frame = fixture_frame("second_row.jpg", 618, 79)
        with patch("src.home.orders.board.recognize", side_effect=[["0160", "280/280"], [], ["0160"], ["280/280"]]):
            orders = list(OrderBoard(Mock())._orders(frame, board_row(frame)))
        self.assertEqual(orders, [Order(1200019, 60), Order(351000, 280)])

    def test_missing_count_uses_title_ocr_and_missing_delivery_label_never_clicks(self):
        frame = fixture_frame("second_row.jpg", 618, 79)
        task = Mock()
        board = OrderBoard(task)
        counter = Mock()
        counter.name = "4/15"
        counter.center.return_value = (1200, 100)
        task.ocr.return_value = [counter]
        task.loop.return_value = [frame]
        task.active_time.return_value = 0
        with patch("src.home.orders.board.recognize", return_value=[]):
            self.assertEqual(board._submit(board_row(frame)[2], 4, [Order(351000, 280)]), (False, None))
        task.ocr.assert_called_once()
        task.click.assert_not_called()

    def test_maximum_valid_total_only_when_the_quantity_is_ambiguous(self):
        frame = fixture_frame("second_row.jpg", 618, 79)
        card = board_row(frame)[1]
        board = OrderBoard(Mock())
        icon = BACKPACK_ITEMS[1200017].icon
        with patch("src.image.home_order_board.item_score", side_effect=lambda area, path: float(path == icon)):
            for text, expected in (("015", 15), ("315", 15), ("3I5", 5), ("05", 5), ("0/5", 5), ("0/15", 15)):
                with self.subTest(text=text), patch("src.home.orders.board.recognize", return_value=[text]):
                    self.assertEqual(list(board._orders(frame, [card])), [Order(1200017, expected)])
            self.assertEqual(card.match_order(frame, (15, 5)), Order(1200017, 15))
        board.task.logger.warning.assert_not_called()

    def test_uncertain_product_is_skipped_even_when_there_is_a_largest_total(self):
        frame = fixture_frame("second_row.jpg", 618, 79)
        card = board_row(frame)[1]
        board = OrderBoard(Mock())
        # Product 1200017 supports both 5 and 15. Only 1200019 uniquely implies 15.
        for first, second, reason in (
            (0.60, 0.59, "ambiguous icon"),
            (0.59, 0.60, "ambiguous icon"),
            (0.20, 0.47, "weak icon"),
            (float("nan"), 0.80, "invalid icon score"),
        ):
            scores = {BACKPACK_ITEMS[1200017].icon: first, BACKPACK_ITEMS[1200019].icon: second}
            with (
                self.subTest(first=first, second=second),
                patch("src.home.orders.board.recognize", return_value=["015"]),
                patch("src.image.home_order_board.item_score", side_effect=lambda area, path: scores[path]) as score,
            ):
                self.assertEqual(list(board._orders(frame, [card])), [])
                self.assertRegex(
                    board.task.logger.warning.call_args.args[0], f"tier 3 order at {card.x}, {card.y}: '015'.*{reason}"
                )
            self.assertCountEqual([c.args[1] for c in score.call_args_list], scores.keys())


class ScheduleTests(unittest.TestCase):
    def test_dropped_ingredient_click_retries_only_on_the_open_picker(self):
        picker = fixture_frame("ja_material_choice.jpg", 300, 246)
        task = Mock()
        panel = ProductionPanel(BuildingNavigator(task), HomeBuilding.COOKING_SHOP)
        task.active_time.side_effect = [0, 0.6, 1.5]
        task.loop.side_effect = [[picker, picker, picker, picker, picker]]
        panel.on_recipe = Mock(return_value=True)
        with (
            patch("src.home.production.material_choice_info", side_effect=[None, True, True, True, None]),
            patch("src.home.production.material_slot_selected", side_effect=[False, False, True]),
        ):
            Workshop(panel)._select(805, ITEM_RECIPES[9004202])
        self.assertEqual([c.args for c in task.click.call_args_list], [(805 / 1920, 420 / 1080)] * 2 + [(0.729, 0.694)])

    def test_fixed_batch_checks_every_slot_and_product_grade(self):
        frame = fixture_frame("stew1111.png", 1250, 350)
        changed = fixture_frame("stew5111.png", 1250, 350)
        panel = Mock()
        panel.refresh_quality.return_value = frame
        inputs = ((1400501, 2), (1400401, 4), (1400301, 2), (400601, 2))
        verify = Workshop(panel).select_materials(frame, ITEM_RECIPES[9001401], 9001401, inputs)
        self.assertFalse(verify(changed))
        self.assertTrue(verify(frame))

    def test_priority_accepts_promotion_without_rechecking_switch(self):
        frame = fixture_frame("stew5111.png", 1250, 350)
        panel = Mock()
        panel.refresh_quality.return_value = frame
        high = next(k for k, v in FOOD_PRIORITIES.items() if v == "high" and 9001401 in output_ids(k))
        inputs = ((1400505, 2), (1400401, 4), (1400301, 2), (400601, 2))
        verify = Workshop(panel).select_materials(frame, ITEM_RECIPES[9001401], high, inputs)
        panel.refresh_quality.assert_called_once_with(ITEM_RECIPES[9001401], "high")
        panel._quality_control.return_value = "low", 0, 0
        self.assertTrue(verify(frame))
        panel._quality_control.assert_not_called()
        with patch("src.home.workshop.product_grade", return_value=0):
            self.assertFalse(verify(frame))

    def test_stew_priority_plan_corrects_live_prefill_before_quantity_preview(self):
        high = next(k for k, v in FOOD_PRIORITIES.items() if v == "high" and 9001401 in output_ids(k))
        for cabbage, wip, slot, grade in ((2, False, 3, 4), (4, False, 1, 2), (4, True, 1, 2)):
            with self.subTest(cabbage=cabbage, wip=wip):
                stock = {
                    1400503: 4,
                    1400404: 8 if cabbage == 2 else 4,
                    1400402: 8,
                    1400303: 4,
                    400605: cabbage,
                    400604: 4,
                }
                batches = []
                if wip:
                    # The mill finishes more high-grade sauce after the plan is made.
                    del stock[1400404]
                    batches.append({"id": 2, "item": 1400404, "remaining": 4, "eta_at": 150})
                snapshot = {
                    "stock": {k: {"last_count": n, "consumed": 0} for k, n in stock.items()},
                    "revision": 0,
                    "requests": [],
                    "batches": batches,
                }
                result = plan(preview_request(snapshot, high, 2), now=100, executing=True)
                self.assertFalse(result.missing)
                step = next(s for s in result.steps if BACKPACK_ITEMS[s.inputs[slot][0]].grade == grade)
                self._check_stew_preview(step, slot, grade)

    def _check_stew_preview(self, step, slot, grade):
        prefill = (3, 4, 3, 5)
        selected = list(prefill)
        selected[slot] = grade
        panel = Mock()
        panel.refresh_quality.return_value = prefill
        panel._quality_control.return_value = ("low", 0, 0)
        panel.task.loop.return_value = [prefill, selected, selected]
        panel.has_red_ingredient_count.return_value = False
        panel._quantity.return_value = step.runs
        workshop = Workshop(panel)
        with (
            patch("src.home.workshop.ingredient_grade", side_effect=lambda frame, i: frame[i]),
            patch("src.home.workshop.product_grade", return_value=3),
            patch("src.home.workshop.detail_area"),
            patch("src.home.workshop.item_score", return_value=1),
            patch.object(workshop, "_picker") as picker,
            patch.object(workshop, "_select", return_value=selected) as select,
        ):
            verify = workshop.select_materials(prefill, step.recipe, step.item, step.inputs)
            picker.assert_called_once_with(step.recipe, slot)
            icon = BACKPACK_ITEMS[step.inputs[slot][0]].icon
            select.assert_called_once_with(1101 if grade == 4 else 805, step.recipe, icon)
            self.assertFalse(verify(prefill))
            self.assertTrue(verify(selected))
            self.assertEqual(ProductionPanel._quantity_preview(panel, verify, step.runs), (selected, step.runs))

    def test_no_double_count_on_overlapping_backpack_pages(self):
        f = fixture_frame("inventory.jpg", 167, 160)
        other = f.copy()
        other[650:850] = 0
        task = Mock()
        task.active_time.return_value = 0.0
        task.loop.return_value = range(2)
        bag = HomeInventory(task)
        bag._tab_frame = Mock(return_value=other)
        stock = Counter()
        with patch("src.home.inventory.recognize", side_effect=[["121969"], []]):
            bag._read_tab(33, f, {300000, 351000}, stock)
        self.assertEqual(stock, {300000: 121969})
        task.scroll_relative.assert_called_once()

    def test_particle_popup_color_classification_and_invariants(self):
        popup = fixture_frame("particles_popup.png", 1010, 100)
        closed = fixture_frame("inventory.jpg", 167, 160)
        self.assertTrue(particle_popup_visible(popup))
        self.assertFalse(particle_popup_visible(closed))
        self.assertFalse(particle_popup_visible(np.zeros((1080, 1920, 3), np.uint8)))
        self.assertFalse(particle_popup_visible(np.full((1080, 1920, 3), 255, np.uint8)))
        self.assertFalse(particle_popup_visible(None))
        self.assertIsNone(particle_slots(closed))

        expected = list(range(700, 709))
        for height in (720, 900, 1080, 1440, 2160):
            with self.subTest(height=height):
                scaled = cv2.resize(popup, (height * 16 // 9, height), interpolation=cv2.INTER_AREA)
                self.assertTrue(particle_popup_visible(scaled))
                slots = particle_slots(scaled)
                assert slots is not None
                self.assertEqual([slot.item for slot in slots], expected)

        # Horizontally shifted popups (as coin/particle digit widths change in the top-right bar)
        # must still anchor cleanly and classify all nine slots without falling outside the search pad.
        for x0 in (940, 1017, 1080, 1200):
            with self.subTest(popup_x=x0):
                shifted = fixture_frame("particles_popup.png", x0, 100)
                self.assertTrue(particle_popup_visible(shifted))
                shifted_slots = particle_slots(shifted)
                assert shifted_slots is not None
                self.assertEqual([slot.item for slot in shifted_slots], expected)

        # Simulated cloud WebRTC JPEG compression still separates all nine particles cleanly.
        _, encoded = cv2.imencode(".jpg", popup, [cv2.IMWRITE_JPEG_QUALITY, 55])
        compressed = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        assert compressed is not None
        compressed_slots = particle_slots(compressed)
        assert compressed_slots is not None
        self.assertEqual([slot.item for slot in compressed_slots], expected)

        # Swapping two visually close icons (705 thunder vs 708 dark; 700 earth vs 707 light)
        # swaps their classified IDs, confirming classification uses icon color rather than slot index.
        swapped = popup.copy()
        s_base = particle_slots(popup)
        assert s_base is not None
        for a_idx, b_idx in ((5, 8), (0, 7)):
            a, b = s_base[a_idx], s_base[b_idx]
            patch_a = swapped[a.y : a.y + 80, a.x : a.x + 80].copy()
            patch_b = swapped[b.y : b.y + 80, b.x : b.x + 80].copy()
            swapped[a.y : a.y + 80, a.x : a.x + 80] = patch_b
            swapped[b.y : b.y + 80, b.x : b.x + 80] = patch_a
        swapped_slots = particle_slots(swapped)
        assert swapped_slots is not None
        self.assertEqual(
            [slot.item for slot in swapped_slots],
            [707, 701, 702, 703, 704, 708, 706, 700, 705],
        )

        # Duplicate particle icons, mid-fade ambiguous tinting, or occluded occupied slots are rejected.
        dup = popup.copy()
        s0, s7 = s_base[0], s_base[7]
        dup[s7.y : s7.y + 80, s7.x : s7.x + 80] = popup[s0.y : s0.y + 80, s0.x : s0.x + 80]
        self.assertIsNone(particle_slots(dup))

        faded = popup.copy()
        faded[s0.y : s0.y + 80, s0.x : s0.x + 80] = (
            faded[s0.y : s0.y + 80, s0.x : s0.x + 80].astype(np.float32) * 0.45 + 125
        ).astype(np.uint8)
        self.assertIsNone(particle_slots(faded))

        # Occluding only fire (slot 2) with dark or white patches must fail rather than silently zero 702.
        s2 = s_base[2]
        for fill in (0, 245):
            occluded = popup.copy()
            occluded[s2.y : s2.y + 80, s2.x : s2.x + 80] = fill
            self.assertIsNone(particle_slots(occluded))

        # A blank hole in the middle of the grid is also rejected.
        empty_card = popup[574:654, 1332:1567]
        holed = popup.copy()
        holed[s2.y : s2.y + 80, s2.x : s2.x + 235] = empty_card
        self.assertIsNone(particle_slots(holed))

        # Trailing unowned/absent slots cleared to the uniform card backdrop are cleanly skipped.
        partial = popup.copy()
        for idx in (7, 8):
            slot = s_base[idx]
            partial[slot.y : slot.y + 80, slot.x : slot.x + 235] = empty_card
        partial_slots = particle_slots(partial)
        assert partial_slots is not None
        self.assertEqual([slot.item for slot in partial_slots], list(range(700, 707)))

    def test_particle_scan_ignores_non_backpack_screens(self):
        non_bag = [
            cv2.imread("ok_templates/home_buildings_idle.png"),
            cv2.imread("ok_templates/home_hatch_list.png"),
        ]
        self.assertTrue(all(img is not None for img in non_bag))
        task = _backpack_task(None, [(0, non_bag[0]), (1, non_bag[1]), (6, None)])
        with self.assertRaises(HomeReadError):
            HomeInventory(task)._read_particles(set(PARTICLE_IDS), Counter())
        task.click.assert_not_called()
        task.move_relative.assert_not_called()

    def test_raid_notice_interrupts_particle_read_and_dismissal(self):
        bag = fixture_frame("inventory.jpg", 167, 160)
        popup = fixture_frame("particles_popup.png", 1010, 100)
        covered = _with_raid_notice(popup)
        task = _backpack_task(
            None,
            [(0, popup), (1, covered), (5, covered), (9, popup), (9.2, popup), (10, covered), (11, bag)],
        )
        stock = Counter()
        with patch("src.home.inventory.recognize", return_value=["123/23000"]) as read:
            HomeInventory(task)._read_particles({700}, stock)
        read.assert_called_once()
        self.assertEqual(stock, {700: 123})
        task.click.assert_not_called()
        task.move_relative.assert_not_called()

    def test_particle_scan_retries_swallowed_click_settles_and_dismisses(self):
        bag_closed = fixture_frame("inventory.jpg", 167, 160)
        popup = fixture_frame("particles_popup.png", 1010, 100)
        animating = popup.copy()
        animating[150:650, 1040:1580] = (animating[150:650, 1040:1580].astype(np.float32) * 0.85).astype(np.uint8)
        unknown = np.zeros((1080, 1920, 3), np.uint8)
        menu = np.zeros_like(unknown)

        task = _backpack_task(
            menu,
            [
                (0, menu),
                (0, bag_closed),
                (0, bag_closed),  # First click is swallowed.
                (0.1, None),
                (0.3, unknown),
                (0.8, bag_closed),
                (1.0, animating),
                (1.1, popup),
                (1.3, popup),  # OCR fails once.
                (1.4, popup),
                (1.6, popup),
                (1.7, popup),  # Move the cursor until the popup closes.
                (2.2, popup),
                (2.7, popup),
                (3.2, popup),
                (3.4, bag_closed),
                (3.5, bag_closed),
                (4, menu),
            ],
        )
        ocr_bad = ["17113/23000"] * 8 + [""]
        ocr_good = [
            "17113/23000",
            "19294/23000",
            "0/23000",
            "3446/23000",
            "19930/23000",
            "18504/23000",
            "18540/23000",
            "9786/23000",
            "3574/23000",
        ]
        with patch("src.home.inventory.recognize", side_effect=[ocr_bad, ocr_good]):
            stock = HomeInventory(task).scan(items=sorted(PARTICLE_IDS))

        self.assertEqual(
            stock,
            Counter(
                {
                    700: 17113,
                    701: 19294,
                    703: 3446,
                    704: 19930,
                    705: 18504,
                    706: 18540,
                    707: 9786,
                    708: 3574,
                }
            ),
        )
        pill_clicks = [c for c in task.click.call_args_list if c.kwargs.get("keep_cursor")]
        self.assertEqual(
            pill_clicks,
            [call(PARTICLE_PILL[0] / 1920, PARTICLE_PILL[1] / 1080, after_sleep=0.2, keep_cursor=True)] * 2,
        )
        dismiss = call(PARTICLE_DISMISS_POS[0] / 1920, PARTICLE_DISMISS_POS[1] / 1080)
        self.assertEqual(task.move_relative.call_args_list, [dismiss] * 4)
        task.scroll_relative.assert_not_called()

    def test_particle_scan_dismiss_cleans_up_on_timeout_and_resends_cloud_moves(self):
        from types import SimpleNamespace

        from src.interaction.cloud_game import CloudInteraction

        bag_closed = fixture_frame("inventory.jpg", 167, 160)
        popup = fixture_frame("particles_popup.png", 1010, 100)
        unknown = np.zeros((1080, 1920, 3), np.uint8)

        # Unknown/blank frames must neither complete dismissal early nor trigger blind cursor moves.
        blank_then_open = _backpack_task(None, [(0, unknown), (0.1, popup), (0.2, unknown), (0.4, bag_closed)])
        HomeInventory(blank_then_open)._dismiss_particles_popup()
        blank_then_open.move_relative.assert_called_once_with(
            PARTICLE_DISMISS_POS[0] / 1920, PARTICLE_DISMISS_POS[1] / 1080
        )

        only_unknown = _backpack_task(None, [(0, unknown), (1, unknown), (3, None)])
        with self.assertRaises(HomeReadError):
            HomeInventory(only_unknown)._dismiss_particles_popup()
        only_unknown.move_relative.assert_not_called()

        # CloudInteraction.move() always sends mouseMoved on every dismiss retry (never short-circuited by cache).
        session = Mock()
        session.call.return_value = True
        cloud = CloudInteraction(SimpleNamespace(session=session, connected=lambda: True), None)
        cloud_task = _backpack_task(None, [(0, popup), (0.5, popup), (1, popup), (1.5, popup), (2, bag_closed)])
        cloud_task.move_relative.side_effect = lambda rx, ry: cloud.move(int(rx * 1920), int(ry * 1080))
        HomeInventory(cloud_task)._dismiss_particles_popup()
        moved = [c.kwargs for c in session.call.call_args_list if c.kwargs.get("type") == "mouseMoved"]
        self.assertEqual(len(moved), 4)

        # Timeout still moves cursor away in finally so the popup is never left open.
        timeout_task = _backpack_task(None, [(0, popup), (0.25, popup), (6, None)])
        with (
            patch("src.home.inventory.recognize", return_value=[""]),
            self.assertRaises(HomeReadError),
        ):
            HomeInventory(timeout_task)._read_particles({700}, Counter())
        timeout_task.move_relative.assert_called_once_with(
            PARTICLE_DISMISS_POS[0] / 1920, PARTICLE_DISMISS_POS[1] / 1080
        )

    def test_orders_are_part_of_home_daily(self):
        self.assertNotIn(["src.tasks.onetime.home_order_task", "HomeOrderTask"], config["onetime_tasks"])


class JapaneseOrderScreenTests(unittest.TestCase):
    def setUp(self):
        self.task = HomeDailyTask(screen_executor(), Mock())
        self.task.lang = get_lang_accessor("en_US")

    def test_board_counter_and_four_insufficient_orders(self):
        frame = fixture_frame("ja_board.jpg", 615, 77)
        self.assertEqual(OrderBoard(self.task)._count(frame), 4)
        self.assertEqual([(c.tier, c.ready) for c in board_row(frame)], [(1, False)] * 4)

    def test_refresh_counter_and_controls_across_resolutions(self):
        source = Path(__file__).resolve().parents[1] / "ok_templates" / "screenshot_20261202_023352.png"
        original = cv2.imread(str(source))
        assert original is not None
        board = OrderBoard(self.task)
        for size in ((1920, 1080), (1280, 720), (2560, 1440)):
            with self.subTest(size=size):
                frame = reference_frame(cv2.resize(original, size))
                self.assertEqual(board._refresh_count(frame), 6)
                cards = board_row(frame)
                self.assertEqual([c.can_refresh(frame) for c in cards], [True, True, True, False])
                frame[195:250, 850:930] = 0
                self.assertFalse(cards[0].can_refresh(frame))

    def test_material_picker_confirms_only_the_highlighted_slot(self):
        picker = fixture_frame("ja_material_choice.jpg", 300, 246)
        worker = Workshop(ProductionPanel(BuildingNavigator(self.task), HomeBuilding.FURNACE))
        self.task.click = Mock()
        self.task.sleep = Mock()
        worker.panel.on_recipe = Mock(return_value=True)
        recipe = ITEM_RECIPES[350006]
        for size in ((1920, 1080), (1280, 720)):
            with self.subTest(size=size):
                frame = cv2.resize(picker, size)
                self.task.loop = Mock(return_value=[frame])
                self.task.click.reset_mock()
                # The first slot stays highlighted even after clicking the second one.
                with self.assertRaises(HomeReadError):
                    worker._select(1027, recipe)
                self.task.click.assert_called_once_with(1027 / 1920, 420 / 1080, after_sleep=0.35)
                self.task.loop = Mock(return_value=[frame, np.zeros_like(frame)])
                worker._select(879, recipe)
                self.task.click.assert_called_with(0.729, 0.694, after_sleep=0.4)

    def test_two_material_ordinary_order_is_not_sent_to_text_recognition(self):
        frame = fixture_frame("mixed_board.jpg", 618, 79)
        board = OrderBoard(self.task)
        self.assertEqual(board._count(frame), 9)
        self.assertEqual(
            list(board._orders(frame, board_row(frame))),
            [Order(1200007, 35), Order(1200016, 21), Order(1200025, 28)],
        )

    def test_tilted_japanese_second_row_reads_quantity_and_identifies_orders(self):
        frame = fixture_frame("ja_second_row.webp", 618, 430)
        board = OrderBoard(self.task)
        self.assertEqual(
            list(board._orders(frame, board_row(frame))),
            [Order(1200005, 23), Order(351000, 280)],
        )

    def test_real_inventory_quantity_ocr_and_default_switches(self):
        for key in ("提交普通订单", "使用元素石炉转换", "家园订单"):
            self.assertIs(self.task.default_config[key], False)
        bag = HomeInventory(self.task)
        frame = fixture_frame("inventory.jpg", 167, 160)
        self.task.loop = Mock(return_value=[None])
        stock = Counter()
        bag._read_tab(33, frame, {300000, 300001, 303004}, stock)
        self.assertEqual(stock, {300000: 121969, 300001: 20489, 303004: 10392})

    def test_real_particle_popup_ocr(self):
        bag = HomeInventory(self.task)
        frame = fixture_frame("particles_popup.png", 1010, 100)
        slots = particle_slots(frame)
        assert slots is not None
        counts = bag._parse_particle_counts(frame, slots, set(PARTICLE_IDS))
        self.assertEqual(
            counts,
            {
                700: 17113,
                701: 19294,
                702: 9001,
                703: 3446,
                704: 19930,
                705: 18504,
                706: 18540,
                707: 9786,
                708: 3574,
            },
        )
