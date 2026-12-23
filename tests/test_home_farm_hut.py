import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import Mock, call, patch

import cv2
import numpy as np

from src.data.feature_list import FeatureList as F
from src.data.home_orders import BACKPACK_ITEMS
from src.data.home_seeds import SEED_KINDS, SEED_PRODUCTS, SLOT_COUNT, SeedKind, SeedStack
from src.home.farm_hut import FarmHut, _read_slots
from src.home.reading import HomeReadError
from src.home.seed_plan import AllGrades, LeastProduct, MostAbundant, SeedStock, requested_products
from src.image import home_farm_hut as hut
from src.image.home_inventory import grid
from src.image.home_items import reference_frame

ROOT = Path(__file__).resolve().parents[1]
WHEAT, CORN, PIE = SeedKind.WHEAT, SeedKind.CORN, SeedKind.PIE


def slots(*items):
    return (*items, *((None,) * (SLOT_COUNT - len(items))))


class SeedSelectionTest(unittest.TestCase):
    def test_daily_uses_all_fixed_grades_then_repeats_in_crop_order(self):
        fixed = (SeedKind.TOMATO, PIE)
        fillers = (WHEAT, CORN, SeedKind.FLAX, SeedKind.POTATO)
        products = dict.fromkeys(requested_products([LeastProduct(fillers)]), 0)
        products.update({SEED_PRODUCTS[WHEAT.at(5)]: 10, SEED_PRODUCTS[SeedKind.FLAX.value]: 3})
        stored = slots(SeedStack(WHEAT.at(3), 80), SeedStack(PIE.at(1), 3))
        seeds = (
            *(SeedStack(SeedKind.TOMATO.at(i), 1) for i in range(1, 6)),
            SeedStack(PIE.at(2), 1),
            SeedStack(SeedKind.FLAX.value, 1),
            SeedStack(WHEAT.at(1), 100),
            SeedStack(WHEAT.at(3), 25),
            SeedStack(CORN.at(1), 1),
            SeedStack(CORN.at(4), 9),
            SeedStack(CORN.at(5), 6),
        )
        stock = SeedStock(stored, seeds, products)
        targets = stock.daily_targets(fixed, fillers)
        self.assertEqual(len(targets), 12)
        self.assertEqual(targets[-5:], (CORN.at(4), SeedKind.FLAX.value, WHEAT.at(3), CORN.at(5), WHEAT.at(1)))
        farm = FarmHut(Mock())
        farm.read = Mock(return_value=stock)
        farm.ensure = Mock()
        farm.adjust_daily(fixed, fillers)
        farm.read.assert_called_once_with(products=set(products))
        farm.ensure.assert_called_once_with(targets, exact=True, stock=stock)

    def test_daily_never_clears_storage_when_no_candidates_and_rejects_conflicts(self):
        stock = SeedStock(slots(SeedStack(CORN.value, 5)), ())
        for fixed, fillers in (((WHEAT, PIE, CORN), ()), ((WHEAT,), (WHEAT,))):
            with self.assertRaises(ValueError):
                stock.daily_targets(fixed, fillers)
        farm = FarmHut(Mock())
        farm.read = Mock(return_value=stock)
        farm.ensure = Mock()
        farm.adjust_daily((WHEAT,), (PIE,))
        farm.ensure.assert_not_called()

    def test_catalog_covers_backpack_including_ungraded_seeds(self):
        self.assertEqual(set(SEED_KINDS), {i for i, item in BACKPACK_ITEMS.items() if item.name.endswith("种子")})
        for key, kind in SEED_KINDS.items():
            self.assertEqual(kind.at(BACKPACK_ITEMS[key].grade), key)
        self.assertEqual(SeedKind.FLAX.at(0), 310901)
        with self.assertRaises(ValueError):
            SeedKind.COTTON.at(1)

    def test_all_owned_grades_and_specific_id_merge_without_duplicate_slots(self):
        stock = SeedStock(
            slots(SeedStack(310005, 4), None, SeedStack(310006, 9)),
            (SeedStack(310005, 3), SeedStack(310001, 30), SeedStack(310901, 1)),
        )
        plan = stock.plan([AllGrades(WHEAT), WHEAT.at(1), AllGrades(SeedKind.FLAX)])
        self.assertEqual(plan.required, {310005, 310001, 310901})
        self.assertEqual(plan.deposit, (310005, 310001, 310901))
        self.assertFalse(plan.withdraw)
        self.assertEqual(stock.plan([AllGrades(WHEAT)], exact=True).withdraw, (310006,))

    def test_most_uses_totals_then_prefers_existing_and_higher_grades(self):
        stock = SeedStock(
            slots(SeedStack(310002, 7)), (SeedStack(310002, 6), SeedStack(310004, 12), SeedStack(310005, 13))
        )
        self.assertEqual(stock.plan([MostAbundant(WHEAT)]).deposit, (310002,))
        stock = SeedStock(slots(), (SeedStack(310003, 13), SeedStack(310005, 13)))
        self.assertEqual(stock.plan([MostAbundant(WHEAT)]).deposit, (310005,))

    def test_unordered_exact_match_and_minimum_displacement(self):
        items = tuple(SeedStack(310001 + i, 1) for i in range(12))
        stock = SeedStock(items, (SeedStack(310002, 2), SeedStack(310016, 3)))
        self.assertEqual(stock.plan([310016, 310012, 310002]).withdraw, (310011,))
        self.assertFalse(stock.plan([310002]).withdraw)
        plan = SeedStock(items, ()).plan([s.item_id for s in reversed(items)], exact=True)
        self.assertEqual((plan.deposit, plan.withdraw), ((), ()))

    def test_no_edits_on_missing_or_over_capacity(self):
        stock = SeedStock(slots(), tuple(SeedStack(310001 + i, 2) for i in range(15)))
        task = Mock()
        farm = FarmHut(task)
        farm.read = Mock(return_value=stock)
        for targets in (
            [310016],
            [AllGrades(PIE)],
            [MostAbundant(PIE)],
            [AllGrades(k) for k in (WHEAT, CORN, SeedKind.CARROT)],
        ):
            with self.subTest(targets=targets), self.assertRaises(ValueError):
                farm.ensure(targets)
        task.click.assert_not_called()

    def test_crop_index_matches_same_grade_including_flax_and_cotton(self):
        self.assertEqual(len(SEED_PRODUCTS), 52)
        for seed, product in SEED_PRODUCTS.items():
            self.assertEqual(BACKPACK_ITEMS[seed].grade, BACKPACK_ITEMS[product].grade)
            self.assertEqual(BACKPACK_ITEMS[seed].name, BACKPACK_ITEMS[product].name + "种子")
            self.assertEqual(BACKPACK_ITEMS[product].tab, 33)

    def test_least_product_uses_owned_candidates_all_crop_grades_and_most_seeds(self):
        targets = [LeastProduct([PIE, WHEAT, CORN]), MostAbundant(WHEAT)]
        products = dict.fromkeys(requested_products(targets), 0)
        products.update({400101: 2, 400105: 20, 400301: 10, 400302: 6})
        stock = SeedStock(
            slots(SeedStack(CORN.at(2), 9)),
            (SeedStack(WHEAT.at(1), 20), SeedStack(CORN.at(2), 8), SeedStack(CORN.at(1), 15)),
            products,
        )
        self.assertEqual(stock.least_product([PIE, WHEAT, CORN]), CORN.at(2))
        self.assertEqual(stock.least_product([CORN.at(2), WHEAT.at(1)]), WHEAT.at(1))
        self.assertEqual(stock.plan(targets).required, {CORN.at(2), WHEAT.at(1)})
        self.assertEqual(stock.products[401001], 0)

    def test_least_product_allows_zero_stock_keeps_input_order_and_rejects_missing_data(self):
        a, b = WHEAT.at(1), CORN.at(3)
        stock = SeedStock(slots(SeedStack(a, 1)), (SeedStack(b, 1),), {400101: 0, 400303: 0})
        self.assertEqual(stock.least_product([b, a]), b)
        self.assertEqual(stock.least_product([a, b]), a)
        for choices in ([], [WHEAT], [PIE], [SeedKind.ORIGIN_TREE], [123]):
            with self.subTest(choices=choices), self.assertRaises(ValueError):
                stock.least_product(choices)

    def test_full_storage_only_places_missing_kinds_then_refills_in_one_click(self):
        full = tuple(SeedStack(310001 + i, 1) for i in range(12))
        bag = (SeedStack(310001, 6), SeedStack(310021, 2), SeedStack(310016, 5))
        plan = SeedStock(full, bag).plan([310016, 310001])
        self.assertEqual(plan.withdraw, (310012,))
        self.assertEqual(plan.deposit, (310016,))
        self.assertEqual(plan.refill, (310001, 310016))
        # 所有余量都能安全放入时，连新种子也无需单点。
        plan = SeedStock(slots(*full[:-1]), bag[::2]).plan([310016])
        self.assertFalse(plan.deposit)
        self.assertEqual(plan.refill, (310001, 310016))


def fixture(name, x, y):
    image = np.zeros((1080, 1920, 3), np.uint8)
    area = cv2.imread(str(ROOT / "tests/fixtures/home_farm_hut" / f"{name}.webp"))
    assert area is not None
    h, w = area.shape[:2]
    image[y : y + h, x : x + w] = area
    return image


class SeedImageTest(unittest.TestCase):
    def test_bright_materials_background_does_not_hide_last_row_or_prompt_extra_wheels(self):
        image = fixture("bright_inventory_end", 245, 642)
        for size in ((1920, 1080), (1280, 720), (2560, 1440)):
            with self.subTest(size=size):
                cells, ticks = grid(reference_frame(cv2.resize(image, size)), 33)
                self.assertEqual([cell.items[0] for cell in cells[-2:]], [353006, 360005])
                self.assertEqual(ticks, 0)

    def test_entry_batches_slots_once_without_reading_bar(self):
        task = Mock()
        frame = fixture("slots", 481, 380)
        task.next_frame.return_value = frame
        task.is_loading_screen.return_value = False
        task.find_one.return_value = True
        task.loop.return_value = [None, frame, frame, frame]
        task.active_time.side_effect = [0, 0.1, 0.2]
        with (
            patch.object(hut, "bag_cards") as bar,
            patch.object(hut, "slot_items", wraps=hut.slot_items) as slots_read,
            patch("src.home.farm_hut.recognize", return_value=["1"] * 11) as ocr,
        ):
            result = FarmHut(task).read_slots()
        self.assertEqual(len(result), SLOT_COUNT)
        self.assertIsNone(result[-1])
        slots_read.assert_called_once()
        ocr.assert_called_once()
        bar.assert_not_called()

    def test_full_template_and_numeric_reads(self):
        image = cv2.imread(str(ROOT / "ok_templates/home_seed_storage.png"))
        expected = (310026, 310001, 311909, 310016, 310006, 310007, 310011, 310012, 310017, 310021, 310023, 310024)
        self.assertEqual(hut.slot_items(image), expected)
        cards = hut.bag_cards(image)
        assert cards is not None
        self.assertEqual([c.item_id for c in cards], [310031, 310032, 310036, 310037, 310038, 310039, 310046, 310047])
        self.assertEqual(hut.SeedCard(310031, cards[1].x).relocate(image), cards[0])
        self.assertFalse(hut.bag_end(image, cards))
        counts = ["130", "558", "487", "438", "450", "91", "37", "22", "7", "312", "2", "15"]
        with patch("src.home.farm_hut.recognize", return_value=counts) as ocr:
            result = _read_slots(Mock(), image)
        assert result is not None
        self.assertEqual(len(ocr.call_args.args[1]), 12)
        self.assertEqual([s.count for s in result if s], list(map(int, counts)))
        counts[6] = ""
        with patch("src.home.farm_hut.recognize", return_value=counts):
            self.assertIsNone(_read_slots(Mock(), image))

    def test_slots_empty_and_all_star_counts_at_different_resolutions(self):
        image = fixture("slots", 481, 380)
        expected = (310004, 310005, 310009, 310008, 310007, 310006, 310014, 310013, 310012, 310001, 310002, None)
        for size in ((1920, 1080), (1280, 720), (2560, 1440), (3840, 2160)):
            with self.subTest(size=size):
                self.assertEqual(hut.slot_items(reference_frame(cv2.resize(image, size))), expected)
        for region in (np.s_[480:503, 680:765], np.s_[405:480, 510:610], np.s_[550:690, 1280:1420]):
            unknown = image.copy()
            unknown[region] = 255
            self.assertIsNone(hut.slot_items(unknown))

    def test_real_last_card_and_trailing_blank(self):
        for name in ("bag_end", "bag_full_end"):
            image = fixture(name, 1160, 884)
            for size in ((1920, 1080), (1280, 720), (2560, 1440)):
                with self.subTest(name=name, size=size):
                    frame = reference_frame(cv2.resize(image, size))
                    cards = hut.bag_cards(frame)
                    assert cards is not None
                    self.assertEqual(cards[-1].item_id, 311911)
                    self.assertEqual(cards[-2].item_id, 311909)
                    self.assertTrue(hut.bag_end(frame, cards))

    def test_selected_card_requires_matching_deposit_panel(self):
        image = fixture("deposit", 151, 732)
        cards = hut.bag_cards(image)
        assert cards is not None
        card = cards[0]
        self.assertEqual(card.item_id, WHEAT.at(3))
        self.assertTrue(card.deposit_panel(image))
        image[809:874, 180:530] = 255
        self.assertFalse(card.deposit_panel(image))


@dataclass
class Screen:
    stored: tuple[SeedStack, ...] = ()
    cards: tuple[hut.SeedCard, ...] = ()
    selected: hut.SeedCard | None = None
    amount: int = 0
    end: bool = False
    enabled: bool = True

    def __getitem__(self, region):
        # 停稳检测用的缩略图只在视口变化时改变。
        return np.full((35, 64, 3), self.cards[0].item_id % 255 if self.cards else 0, np.uint8)


class FarmHutOperationTest(unittest.TestCase):
    def setUp(self):
        self.task = Mock()
        self.hut = FarmHut(self.task)
        self.wheat = SeedStack(WHEAT.at(3), 12)
        self.corn = SeedStack(CORN.at(2), 10)
        self.pie = SeedStack(PIE.at(1), 5)
        self.card = hut.SeedCard(self.wheat.item_id, 356)
        self.other = hut.SeedCard(self.corn.item_id, 512)
        self.now = 0.0
        self.task.active_time.side_effect = lambda: self.now
        self.task.is_loading_screen.side_effect = lambda f: f == "loading"
        self.task.find_one.side_effect = lambda feature, frame: (
            isinstance(frame, Screen) and feature == F.home_seed_storage
        )
        self.enterContext(patch("src.home.farm_hut.reference_frame", side_effect=lambda frame: frame))
        self.enterContext(
            patch.object(hut, "slot_seed", side_effect=lambda f, i: f.stored[i].item_id if i < len(f.stored) else None)
        )
        self.enterContext(patch.object(hut, "slot_number", side_effect=lambda f, i: str(f.stored[i].count)))
        self.enterContext(patch.object(hut, "empty_slot", side_effect=lambda f, i: i >= len(f.stored)))
        self.enterContext(patch.object(hut, "add_enabled", side_effect=lambda f: f.enabled))
        self.bar = self.enterContext(patch.object(hut, "bag_cards", side_effect=lambda f: f.cards))
        self.enterContext(patch.object(hut, "card_centers", side_effect=lambda f: tuple(c.x for c in f.cards)))
        self.enterContext(patch.object(hut, "bag_end", side_effect=lambda f, cards: f.end))
        self.enterContext(patch.object(hut.SeedCard, "matches", lambda c, f: c in f.cards))
        self.enterContext(patch.object(hut.SeedCard, "selected", lambda c, f: c == f.selected))
        self.enterContext(patch.object(hut.SeedCard, "deposit_panel", lambda c, f: c == f.selected and f.amount > 0))
        self.enterContext(patch.object(hut.SeedCard, "deposit_number", lambda c, f: str(f.amount)))
        self.ocr = self.enterContext(patch("src.home.farm_hut.recognize", side_effect=lambda task, strips: strips))
        self.inventory = self.enterContext(patch("src.home.farm_hut.HomeInventory")).return_value

    def sequence(self, *views):
        # 各个操作循环共享新帧流，超时必须报错，不能折返重扫。
        frames = iter(views)

        def loop(timeout, *, raise_if_time_out):
            for view in frames:
                self.now += 0.4
                yield view
            raise raise_if_time_out

        self.task.loop.side_effect = loop

    def test_mixed_targets_issue_one_scan_and_one_slot_read_without_touching_bar(self):
        self.inventory.scan.return_value = {400103: 2, 400302: 1}
        self.hut.read_slots = Mock(return_value=slots(self.wheat, self.corn))
        result = self.hut.ensure(iter([AllGrades(WHEAT), MostAbundant(CORN), LeastProduct([310003, 310007])]))
        self.inventory.scan.assert_called_once_with(set(SEED_KINDS) | {400103, 400302})
        self.hut.read_slots.assert_called_once_with()
        self.assertEqual(result.stored, {310003, 310007})
        self.bar.assert_not_called()
        self.task.click.assert_not_called()

    def test_read_once_records_zero_product_and_reuses_preview_for_execution(self):
        self.inventory.scan.return_value = {400103: 1, 311909: 5}
        self.hut.read_slots = Mock(return_value=slots(self.wheat))
        stock = self.hut.read()
        self.assertEqual(stock.products[401001], 0)
        self.assertEqual(stock.bag, (self.pie,))
        self.assertEqual(self.hut.ensure([MostAbundant(WHEAT)], stock=stock), stock)
        self.inventory.scan.assert_called_once()
        self.hut.read_slots.assert_called_once_with()

    def test_standalone_least_product_scans_only_requested_products_with_seeds(self):
        self.inventory.scan.return_value = {400103: 1}
        self.hut.read_slots = Mock(return_value=slots(self.wheat, self.corn))
        stock = self.hut.ensure_least_product([310003, 310007])
        self.assertEqual(stock.least_product([310003, 310007]), 310007)
        self.inventory.scan.assert_called_once_with(set(SEED_KINDS) | {400103, 400302})
        self.bar.assert_not_called()

    def test_failed_scan_exits_before_entering_hut(self):
        self.inventory.scan.side_effect = HomeReadError("Backpack did not settle")
        self.hut.read_slots = Mock()
        with self.assertRaises(HomeReadError):
            self.hut.ensure_most(PIE)
        self.inventory.scan.assert_called_once()
        self.hut.read_slots.assert_not_called()
        self.task.click.assert_not_called()

    def test_withdrawals_all_precede_deposits_and_early_exit_at_last_target(self):
        self.inventory.scan.return_value = {310003: 12, 310007: 10, 400103: 2, 400302: 5}
        original = (self.pie, SeedStack(310011, 3))
        self.hut.read_slots = Mock(return_value=slots(*original))
        left = Screen(cards=(self.card, self.other))
        right = Screen((self.wheat,), (self.other,))
        moved = hut.SeedCard(310007, 356)
        self.sequence(
            Screen(original),
            Screen((self.pie,)),
            Screen((self.pie,)),
            Screen(),
            left,
            left,
            left,
            Screen(cards=left.cards, selected=self.card, amount=12),
            right,
            Screen((self.wheat,), (moved,)),
            Screen((self.wheat,), (moved,), moved, 10),
            Screen((self.wheat, self.corn)),
        )
        result = self.hut.ensure([LeastProduct([310003, 310007]), MostAbundant(CORN)], exact=True)
        self.assertEqual(result.slots, slots(self.wheat, self.corn))
        self.assertCountEqual(result.bag, original)
        self.assertEqual(
            [round(c.args[1] * 1080) for c in self.task.click.call_args_list], [413, 413, 953, 838, 953, 838]
        )
        self.hut.read_slots.assert_called_once()
        self.inventory.scan.assert_called_once()
        self.bar.assert_called_once()
        self.task.scroll_relative.assert_not_called()

    def test_slide_once_retries_swallowed_wheel_no_reverse_no_ocr(self):
        left = Screen(cards=(self.card,))
        right = Screen(cards=(self.other,), end=True)
        self.sequence(left, left, left, left, None, "other", "loading", left, left, right, right)
        self.assertEqual(list(self.hut._find_cards((310007,))), [self.other])
        self.assertEqual(self.task.scroll_relative.call_count, 3)
        self.assertTrue(all(c.args[2] < 0 for c in self.task.scroll_relative.call_args_list))
        self.task.click.assert_not_called()
        self.ocr.assert_not_called()

    def test_no_rescan_or_input_on_missing_seed_at_right_boundary(self):
        end = Screen(cards=(self.other,), end=True)
        self.sequence(end, end)
        self.inventory.scan.return_value = {310003: 12}
        self.hut.read_slots = Mock(return_value=slots())
        with self.assertRaises(HomeReadError):
            self.hut.ensure_all(WHEAT)
        self.inventory.scan.assert_called_once()
        self.hut.read_slots.assert_called_once()
        self.task.click.assert_not_called()
        self.task.scroll_relative.assert_not_called()

    def test_no_input_on_unknown_or_disappearing_source(self):
        self.sequence(None, "loading", "other", None)
        with self.assertRaises(HomeReadError):
            self.hut._deposit(self.card, 0, 12, 12)
        self.task.click.assert_not_called()
        self.task.scroll_relative.assert_not_called()
        self.task.click_box.assert_not_called()

    def test_withdraw_delays_and_retries_only_same_seed(self):
        initial = Screen((self.wheat, self.corn))
        self.sequence(initial, initial, "other", initial, Screen((self.pie,)), initial, Screen((self.corn,)), initial)
        self.hut._withdraw(0, 310003, 310007)
        self.assertEqual(self.task.click.call_args_list, [call(521 / 1920, 413 / 1080)] * 3)
        self.bar.assert_not_called()

    def test_deposit_rechecks_panel_max_and_result_after_dropped_inputs(self):
        unselected = Screen(cards=(self.card,))
        panel = Screen(cards=(self.card,), selected=self.card, amount=1)
        ready = Screen(cards=(self.card,), selected=self.card, amount=12)
        self.sequence(
            unselected,
            unselected,
            unselected,
            None,
            panel,
            panel,
            "loading",
            ready,
            ready,
            ready,
            unselected,
            Screen((self.wheat,)),
            ready,
        )
        self.hut._deposit(self.card, 0, 12, 12)
        self.assertEqual(
            self.task.click.call_args_list,
            [call(356 / 1920, 953 / 1080)] * 3
            + [call(506 / 1920, 780 / 1080)] * 2
            + [call(356 / 1920, 838 / 1080)] * 2,
        )
        self.bar.assert_not_called()

    def test_wrong_selection_and_excess_quantity_cannot_be_submitted(self):
        wrong = hut.SeedCard(310007, 356)
        for card, amount in ((wrong, 12), (self.card, 13)):
            with self.subTest(card=card, amount=amount):
                self.task.click.reset_mock()
                self.sequence(Screen(cards=(self.card,)), Screen(cards=(card,), selected=card, amount=amount))
                with self.assertRaises(HomeReadError):
                    self.hut._deposit(self.card, 0, 12, 12)
                self.task.click.assert_called_once_with(356 / 1920, 953 / 1080)

    def test_already_done_merge_never_clicks_again(self):
        self.sequence(Screen((SeedStack(310003, 24),)))
        self.hut._deposit(self.card, 0, 12, 24)
        self.sequence(Screen((self.corn,)))
        self.hut._withdraw(0, 310003, 310007)
        self.task.click.assert_not_called()
        self.bar.assert_not_called()

    def test_full_hut_new_seeds_use_one_each_then_one_click_for_all_surplus(self):
        initial = tuple(SeedStack(i, 2) for i in range(310011, 310021))
        left = Screen(initial, (self.card, self.other))
        one = (*initial, SeedStack(310003, 1))
        both = (*one, SeedStack(310007, 1))
        done = (*initial, self.wheat, self.corn)
        self.sequence(
            left,
            left,
            left,
            Screen(initial, left.cards, self.card, 1),
            Screen(one),
            Screen(one, left.cards),
            Screen(one, left.cards, self.other, 1),
            Screen(both),
            Screen(both),
            Screen(done),
        )
        stock = SeedStock(slots(*initial), (self.wheat, self.corn, self.pie))
        result = self.hut.ensure([310007, 310003], stock=stock)
        self.assertEqual(result.slots, done)
        self.assertEqual(result.bag, (self.pie,))
        self.assertEqual([round(c.args[1] * 1080) for c in self.task.click.call_args_list], [953, 838, 953, 838, 968])
        self.bar.assert_called_once()
        self.inventory.scan.assert_not_called()
        self.task.scroll_relative.assert_not_called()

    def test_full_quick_add_retries_only_while_no_quantity_changed(self):
        rest = tuple(SeedStack(i, 2) for i in range(310011, 310021))
        initial = (self.wheat, self.corn, *rest)
        stock = SeedStock(initial, (self.wheat, self.corn, self.pie))
        partial = (SeedStack(310003, 24), self.corn, *rest)
        done = (partial[0], SeedStack(310007, 20), *rest)
        self.sequence(
            Screen(initial, enabled=False),
            Screen(initial),
            None,
            Screen(initial),
            Screen(initial),
            Screen(initial),
            Screen(partial),
            Screen(partial),
            Screen(done),
        )
        self.assertEqual(self.hut.ensure([310003, 310007], stock=stock).slots, done)
        self.assertEqual(self.task.click.call_args_list, [call(0.884, 0.896)] * 3)
        self.bar.assert_not_called()
        self.task.scroll_relative.assert_not_called()

    def test_exactly_twelve_available_stacks_are_safe_for_quick_add_in_any_order(self):
        rest = tuple(SeedStack(i, 1) for i in range(310011, 310021))
        stock = SeedStock(slots(*rest), (self.wheat, self.corn))
        done = (*rest, self.corn, self.wheat)
        self.sequence(Screen(rest), Screen(done))
        self.assertEqual(self.hut.ensure([310003, 310007], stock=stock), SeedStock(done, ()))
        self.task.click.assert_called_once_with(0.884, 0.896)
        self.bar.assert_not_called()
        self.task.scroll_relative.assert_not_called()
