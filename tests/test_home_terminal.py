import json
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import ANY, Mock, patch

import cv2
from ok import TaskDisabledException, og
from ok.core.start_controller import StartController
from ok.ui.qt.kit.buttons import Button
from ok.ui.qt.kit.dialogs import Dialog
from ok.ui.qt.kit.inputs import NumberBox
from ok.ui.qt.kit.labels import Label
from ok.ui.qt.kit.table import Table
from ok.ui.qt.tasks.tasks_page import task_status, visible_tasks
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QRect, Qt
from PySide6.QtGui import QFocusEvent, QKeyEvent, QPixmap
from PySide6.QtWidgets import QApplication, QCheckBox, QLineEdit, QListView, QMenu

from src.config import config
from src.core.i18n import ensure_mo_compiled, load_catalogs, mo_path_for, read_mo
from src.data.home_buildings import HomeBuilding
from src.data.home_forging import (
    EQUIPMENT_OPTION_GROUPS,
    EQUIPMENT_OPTION_LABELS,
    EQUIPMENT_RARITIES,
    EQUIPMENT_SLOTS,
    EQUIPMENT_TARGETS,
    EQUIPMENT_TARGETS_BY_ID,
    FORGING_OPTION_GROUPS,
    FORGING_OPTION_LABELS,
    FORGING_RECIPES,
    UNSET_EQUIPMENT_GROUPS,
)
from src.data.home_orders import (
    BACKPACK_ITEMS,
    FOOD_PRIORITIES,
    ITEM_BAG_CATEGORIES,
    ITEM_RARITIES,
    ITEM_RECIPES,
    TERMINAL_BUILDINGS,
    TERMINAL_RECIPES,
    output_ids,
)
from src.gui.home_item_grid import (
    KEY,
    SearchableChoiceBox,
    backpack_item_name,
    format_graded_name,
    icon_path,
    icon_store,
    item_icon,
    matches_item,
)
from src.gui.home_terminal_tab import HomeTerminalTab
from src.home.buildings import BuildingNavigator
from src.home.crafter import BuildingSession, EnqueueResult, EnqueueStatus, OrdinaryCrafter
from src.home.forge import ForgeTargetingOccupiedError
from src.home.home_terminal import HomeTerminal
from src.home.orders.board import BoardScan
from src.home.planner import (
    PARTICLES,
    REGULAR_TABS,
    Batch,
    ExecutionPlan,
    Order,
    PlannedJob,
    item_verify_tabs,
    plan_items,
    select_wave_jobs,
)
from src.home.planning import (
    available_state_stock,
    max_state_craftable,
    plan_state_execution,
    preview_state,
    still_needed_verified,
)
from src.home.production import QUEUE_CAPACITY, BatchUnconfirmed
from src.home.reading import HomeReadError
from src.home.scheduler import TerminalScheduler
from src.home.session import HomeGameSession
from src.home.terminal import (
    MAX_EQUIP_QUANTITY,
    STATUS_CRAFTING,
    STATUS_INSUFFICIENT_MATERIALS,
    STATUS_RECIPE_LOCKED,
    STATUS_RECIPE_NOT_FOUND,
    Rule,
    RunningBatch,
    TerminalState,
    TerminalStore,
    UncertainBatch,
    terminal_store,
)
from src.image.home_recipes import product_grade
from src.interaction.mouse import InputFocusError
from src.patches.cascade_dropdown_patch import GroupedDropDownEditor
from src.super_queue.model import Member, Plan
from src.super_queue.scheduler import Scheduler, State
from src.tasks.onetime.daily_task import DailyTask
from src.tasks.onetime.home_inventory_task import HomeInventoryTask, HomeProductionTask
from src.tasks.onetime.home_order_task import HomeOrderTask
from src.tasks.queue_members import MemberSession, ReviewRequired

WOOD, BOARD, CARVING = 300000, 350000, 1200001
STONE, BRICK = 301000, 351000
MEATBALLS = 9004201
HIGH, LOW = (
    next(k for k, v in FOOD_PRIORITIES.items() if v == mode and MEATBALLS in output_ids(k)) for mode in ("high", "low")
)
SWORD, CLOUD_RING, GOLD_BLADE = 50016, 50045, 50144


def _item_job(item: int, qty: int, *, verify_output: bool = True, inputs=()) -> PlannedJob:
    recipe = TERMINAL_RECIPES[item]
    return PlannedJob(
        kind="item",
        target=item,
        recipe_id=recipe.recipe_id,
        recipe_key="",
        buildings=recipe.buildings,
        quantity=qty,
        inputs=tuple(inputs),
        slot_mode="batch",
        verify_output=verify_output,
        request_ids=(),
        verify_tabs=item_verify_tabs(item) if verify_output else frozenset(),
        seconds_per_unit=recipe.seconds,
        batch_limit=recipe.batch_limit,
    )


def _running_item(
    item: int,
    qty: int,
    *,
    building: str = "",
    slot: int = 0,
    visible: int = 1,
    now: float = 0.0,
    verify_output: bool = True,
    request_ids: list[str] | None = None,
) -> RunningBatch:
    recipe = TERMINAL_RECIPES[item]
    b = building or recipe.buildings[0].value
    return RunningBatch(
        kind="item",
        target=item,
        recipe_id=recipe.recipe_id,
        building=b,
        slot=slot,
        quantity=qty,
        started_at=now,
        eta_at=now + recipe.seconds * qty,
        visible_buildings=visible,
        request_ids=list(request_ids or ()),
        verify_output=verify_output,
        verify_tabs=sorted(item_verify_tabs(item)),
    )


def _uncertain_item(item: int, qty: int, *, building: str = "", verify_output: bool = True) -> UncertainBatch:
    recipe = TERMINAL_RECIPES[item]
    b = building or recipe.buildings[0].value
    return UncertainBatch(
        kind="item",
        target=item,
        recipe_id=recipe.recipe_id,
        building=b,
        quantity=qty,
        request_ids=[],
        verify_output=verify_output,
    )


class TerminalPlanningTests(unittest.TestCase):
    def test_only_graded_recipes_offer_two_priorities_without_creating_stacks(self):
        recipes = {r.recipe_id for r in ITEM_RECIPES.values() if len(r.products) > 1}
        self.assertEqual(len(FOOD_PRIORITIES), 2 * len(recipes))
        self.assertEqual(set(FOOD_PRIORITIES).intersection(BACKPACK_ITEMS), set())
        for mode in ("high", "low"):
            self.assertEqual({TERMINAL_RECIPES[k].recipe_id for k, v in FOOD_PRIORITIES.items() if v == mode}, recipes)
        for key in FOOD_PRIORITIES:
            self.assertTrue(all(ITEM_RECIPES[k] is TERMINAL_RECIPES[key] for k in output_ids(key)))

    def test_exact_weighted_average_prefers_matching_stacks_then_splits(self):
        same = {1400504: 2, 1400404: 4, 1400304: 2, 400604: 2}
        mixed = {1400505: 2, 1400403: 4, 1400304: 2, 400605: 2}
        stock = Counter(same) + Counter(mixed)
        self.assertEqual(plan_items([Order(9001404, 1)], stock).used, same)
        plan = plan_items([Order(9001404, 2)], stock)
        self.assertEqual(plan.jobs, [Batch(9001404, 1, tuple(row.items())) for row in (same, mixed)])
        self.assertEqual(plan.used, stock)
        self.assertFalse(plan.missing)
        # The panel shows three stars for 3.6, with a chance to promote.
        self.assertTrue(plan_items([Order(9001403, 1)], {1400502: 2, 1400404: 4, 1400305: 2, 400603: 2}).missing)

    def test_ungraded_sides_are_required_but_excluded_from_the_average(self):
        stock = {1400603: 4, 1400104: 6, 1400205: 4, 308000: 1}
        self.assertEqual(plan_items([Order(9002604, 1)], stock).used, stock)
        stock.pop(308000)
        self.assertEqual(plan_items([Order(9002604, 1)], stock).missing, {308000: 1})

    def test_two_complementary_mixtures_can_replace_a_stranded_same_grade_batch(self):
        stock = {400201: 1, 400202: 1, 400501: 1, 400502: 1, 400702: 1, 400703: 2}
        plan = plan_items([Order(9004202, 2)], stock)
        self.assertFalse(plan.missing)
        self.assertEqual(plan.used, Counter(stock) - Counter({400702: 1}))
        self.assertEqual(plan.production, {9004202: 2})

    def test_tight_four_slot_inventory_uses_all_twenty_exact_servings(self):
        # Each row is the count of full servings available per grade.
        stock = {}
        for base, cost, counts in (
            (1400500, 2, (3, 5, 5, 2, 5)),
            (1400400, 4, (1, 4, 10, 5, 0)),
            (1400300, 2, (3, 5, 9, 3, 0)),
            (400600, 2, (3, 3, 2, 6, 6)),
        ):
            stock.update({base + i: cost * n for i, n in enumerate(counts, 1) if n})
        plan = plan_items([Order(9001403, 20)], stock)
        self.assertFalse(plan.missing)
        self.assertEqual(plan.used, stock)
        self.assertEqual(plan.production, {9001403: 20})
        for batch in plan.jobs:
            self.assertEqual(sum(BACKPACK_ITEMS[k].grade * cost for k, cost in batch.inputs), 3 * 10)

    def test_game_priority_uses_ready_flour_before_requesting_more_from_the_mill(self):
        bread = next(k for k, v in FOOD_PRIORITIES.items() if v == "high" and 9000101 in output_ids(k))
        plan = plan_items([Order(bread, 2)], {1400105: 6, 1400102: 6, 400105: 18})
        self.assertEqual(plan.used, {1400105: 6, 1400102: 6})
        self.assertEqual(plan.production, {bread: 2})
        self.assertEqual(plan_items([Order(bread, 1)], {400103: 18}).production, {1400103: 6, bread: 1})

    def test_mixed_recipe_can_mill_and_must_reserve_raw_ingredients_once(self):
        stock = {400701: 6, 400204: 4}
        self.assertEqual(plan_items([Order(9001703, 1)], stock).production, {1400301: 2, 9001703: 1})
        self.assertFalse(plan_items([Order(9001703, 1)], stock).missing)
        stock = {400701: 6, 306000: 2, 360005: 1}
        self.assertEqual(plan_items([Order(9005801, 1)], stock).missing, {400701: 2})
        stock[400701] = 8
        self.assertFalse(plan_items([Order(9005801, 1)], stock).missing)

    def test_priority_consumes_ready_stacks_in_game_order(self):
        low = {400201: 1, 400501: 1, 400701: 1}
        high = {400205: 1, 400503: 1, 400704: 1}
        stock = low | high
        for key, first, second in [(HIGH, high, low), (LOW, low, high)]:
            plan = plan_items([Order(key, 2)], stock)
            self.assertEqual(plan.jobs, [Batch(key, 1, tuple(s.items())) for s in (first, second)])
            self.assertFalse(plan.missing)
            self.assertEqual(plan.used, stock)
        self.assertEqual(plan_items([Order(LOW, 1), Order(MEATBALLS, 1)], stock).jobs[-1].inputs, tuple(high.items()))
        state = TerminalState()
        state.snapshot(stock)
        for key in (LOW, CARVING, MEATBALLS):
            state.request(key, 1)
        self.assertEqual(plan_state_execution(state, check_freshness=False).item_production, {MEATBALLS: 1, LOW: 1})

    def test_grade_specific_requests_take_their_stack_once_then_priorities_share_the_net_gain(self):
        state = TerminalState()
        state.snapshot({MEATBALLS: 7})
        state.request(MEATBALLS, 1)
        state.request(HIGH, 3)
        state.request(LOW, 1)
        state.running.append(_running_item(HIGH, 3))
        state.snapshot({MEATBALLS: 8, 9004204: 2})
        self.assertEqual([(r.target, r.done) for r in state.pending], [(HIGH, 2), (LOW, 0)])
        self.assertEqual(state.delta, {MEATBALLS: 1, 9004204: 2})
        state.snapshot({MEATBALLS: 9, 9004204: 3})
        self.assertFalse(state.unsettled)

    def test_priority_credits_both_requests_even_when_only_one_serving_was_started(self):
        state = TerminalState()
        state.rules[HIGH] = Rule(5, 2)
        state.snapshot({MEATBALLS: 2, 9004205: 3})
        state.replenish(set())
        self.assertFalse(state.pending)
        state.snapshot({MEATBALLS: 1, 9004205: 3})
        state.replenish(set())
        self.assertEqual(state.pending[0].target, HIGH)
        state.request(HIGH, 1)
        state.running.append(_running_item(HIGH, 1))
        self.assertFalse(state.snapshot({MEATBALLS: 2, 9004205: 5}))
        self.assertFalse(state.unsettled)
        self.assertEqual(state.delta, {MEATBALLS: 1, 9004205: 2})

    def test_priority_uses_signed_total_across_all_grades_even_without_a_matching_start(self):
        state = TerminalState()
        state.snapshot({MEATBALLS: 3})
        state.request(HIGH, 2)
        state.snapshot({MEATBALLS: 1, 9004204: 3})
        self.assertEqual(state.pending[0].done, 1)
        state.snapshot({MEATBALLS: 1, 9004204: 4})
        self.assertFalse(state.pending)

    def test_one_stack_cannot_be_spent_on_both_fixed_and_flexible_requests(self):
        state = TerminalState()
        state.snapshot({MEATBALLS: 1})
        state.request(MEATBALLS, 1)
        state.request(HIGH, 2)
        state.running.extend([_running_item(MEATBALLS, 90), _running_item(HIGH, 80)])
        self.assertEqual([b.target for b in state.snapshot({MEATBALLS: 3})], [HIGH])
        self.assertEqual((state.stock, state.delta), ({MEATBALLS: 3}, {MEATBALLS: 2}))
        self.assertEqual([(r.target, r.done) for r in state.pending], [(HIGH, 1)])
        self.assertEqual([b.target for b in state.snapshot({MEATBALLS: 3})], [HIGH])
        self.assertFalse(state.snapshot({MEATBALLS: 4}))
        self.assertFalse(state.unsettled)

    def test_exact_request_after_a_grade_loss_owns_only_subsequent_gains(self):
        for start in (False, True):
            with self.subTest(start=start):
                state = TerminalState()
                state.snapshot({MEATBALLS: 3})
                state.request(HIGH, 3)
                state.snapshot({MEATBALLS: 1, 9004204: 3})
                state.request(MEATBALLS, 1)
                if start:
                    state.reserve_start(_item_job(MEATBALLS, 1), TERMINAL_RECIPES[MEATBALLS].buildings[0], 1)
                state.snapshot({MEATBALLS: 1, 9004204: 3})
                self.assertEqual([r.done for r in state.pending], [1, 0])
                for _ in range(2):
                    state.snapshot({MEATBALLS: 2, 9004204: 3})
                    self.assertEqual([(r.target, r.done) for r in state.pending], [(HIGH, 1)])
                state.snapshot({MEATBALLS: 2, 9004204: 5})
                self.assertFalse(state.unsettled)

    def test_all_backpack_outputs_are_selectable_including_variants(self):
        self.assertEqual(len(ITEM_RECIPES), 324)
        for key, recipe in ITEM_RECIPES.items():
            with self.subTest(key=key):
                self.assertIn(key, BACKPACK_ITEMS)
                product = next(p for p in recipe.products if p.item.item_id == key)
                self.assertEqual(product.count, 1)
                plan = plan_items([Order(key, 3)], {})
                self.assertEqual(plan.production[key], 3)
                self.assertTrue(plan.missing)

    def test_exact_grade_does_not_spend_other_stacks(self):
        plan = plan_items([Order(9000102, 1)], {1400101: 100, 1400102: 4, 400102: 6})
        self.assertEqual(plan.used, {1400102: 4, 400102: 6})
        self.assertEqual(plan.production, {9000102: 1, 1400102: 2})
        self.assertFalse(plan.missing)
        frame = cv2.imread("ok_templates/home_recipes_cooking_shop_all_recipes_2_retake.png")
        assert frame is not None
        self.assertEqual(product_grade(frame), 1)
        self.assertEqual(product_grade(cv2.resize(frame, (1280, 720))), 1)

    def test_preview_is_extra_and_reserves_shared_materials(self):
        state = TerminalState()
        state.snapshot({CARVING: 50, BOARD: 3, WOOD: 6})
        self.assertEqual(preview_state(state, CARVING, 1).production, {CARVING: 1, BOARD: 2})
        self.assertEqual(preview_state(state, CARVING, 1).used, {WOOD: 6, BOARD: 3})
        self.assertFalse(state.requests)
        state.request(CARVING, 1)
        self.assertEqual(preview_state(state, BOARD, 1).missing, {WOOD: 3})
        self.assertEqual(state.stock, {CARVING: 50, BOARD: 3, WOOD: 6})

    def test_request_credit_and_shortfall_are_independent_of_started_quantity(self):
        for expected in (1, 4, 380, 99999):
            with self.subTest(expected=expected):
                state = TerminalState()
                state.snapshot({BOARD: 17, WOOD: 9})
                state.request(BOARD, 3)
                state.queue_order("next", BOARD, 4)
                state.running.append(_running_item(BOARD, expected))
                self.assertEqual([b.target for b in state.snapshot({BOARD: 22})], [BOARD])
                self.assertEqual(state.stock, {BOARD: 22})
                self.assertEqual(state.delta, {BOARD: 5, WOOD: -9})
                self.assertEqual([(r.owner, r.done) for r in state.pending], [("next", 2)])
                self.assertFalse(state.snapshot({BOARD: 24}))
                self.assertEqual(state.delta, {BOARD: 7, WOOD: -9})
                self.assertFalse(state.unsettled)
                self.assertIsNone(state.wave_stock)
                self.assertFalse(state.request_base)

    def test_receiving_the_final_product_releases_all_its_unfinished_intermediates(self):
        state = TerminalState()
        state.snapshot({WOOD: 15, CARVING: 8})
        state.request(CARVING, 1)
        state.running.append(_running_item(BOARD, 500))
        self.assertFalse(state.snapshot({WOOD: 15, CARVING: 9}))
        self.assertFalse(state.unsettled)
        self.assertEqual(state.delta, {CARVING: 1})

    def test_first_scan_never_credits_a_request_without_a_pre_start_snapshot(self):
        state = TerminalState()
        state.request(BOARD, 3)
        state.reserve_start(_item_job(BOARD, 3), HomeBuilding.WORKBENCH, 3)
        state.snapshot({BOARD: 8})
        self.assertEqual(state.pending[0].done, 0)
        self.assertEqual(state.uncertain_count("item", BOARD), 3)
        self.assertFalse(state.delta)

    def test_unknown_start_blocks_replay_only_while_the_real_shortfall_remains(self):
        state = TerminalState()
        state.snapshot({BOARD: 10, WOOD: 42})
        state.request(BOARD, 3)
        state.request(BOARD, 4)
        state.uncertain.append(_uncertain_item(BOARD, 500))
        state.snapshot({BOARD: 14})
        self.assertEqual(state.delta, {BOARD: 4, WOOD: -42})
        self.assertTrue(state.uncertain)
        self.assertEqual([(r.quantity, r.done) for r in state.requests], [(4, 1)])
        state.snapshot({BOARD: 11})
        self.assertEqual(state.pending[0].done, 0)
        state.snapshot({BOARD: 14})
        self.assertEqual(state.pending[0].done, 1)
        state.snapshot({BOARD: 17})
        self.assertFalse(state.unsettled)

    def test_reduced_stock_does_not_create_progress_when_recovered(self):
        state = TerminalState()
        state.snapshot({BOARD: 10})
        state.request(BOARD, 3)
        for count, done in ((7, 0), (10, 0), (12, 2), (11, 1), (12, 2)):
            state.snapshot({BOARD: count})
            self.assertEqual(state.pending[0].done, done)
        state.snapshot({BOARD: 13})
        self.assertFalse(state.pending)

    def test_start_uses_latest_pre_click_stock_including_losses_before_production(self):
        state = TerminalState()
        state.snapshot({BOARD: 10})
        state.request(BOARD, 3)
        state.snapshot({BOARD: 8})
        state.reserve_start(_item_job(BOARD, 7), HomeBuilding.WORKBENCH, 7)
        self.assertEqual(state.wave_stock, {BOARD: 8})
        state.snapshot({BOARD: 11})
        self.assertEqual(state.delta, {BOARD: 3})
        self.assertFalse(state.unsettled)

    def test_start_does_not_turn_a_grade_exchange_into_a_new_serving(self):
        state = TerminalState()
        state.snapshot({MEATBALLS: 2})
        state.request(HIGH, 2)
        state.snapshot({9004204: 2})
        state.reserve_start(_item_job(HIGH, 1), TERMINAL_RECIPES[HIGH].buildings[0], 1)
        state.snapshot({9004204: 2})
        self.assertEqual(state.pending[0].done, 0)
        state.snapshot({MEATBALLS: 2, 9004204: 2})
        self.assertFalse(state.unsettled)

    def test_flexible_start_after_loss_does_not_debit_an_exact_partial_receipt_twice(self):
        state = TerminalState()
        state.snapshot({MEATBALLS: 2, 9004204: 2})
        state.request(MEATBALLS, 3)
        state.request(HIGH, 2)
        state.snapshot({MEATBALLS: 3})
        state.reserve_start(_item_job(HIGH, 1), TERMINAL_RECIPES[HIGH].buildings[0], 1)
        state.snapshot({MEATBALLS: 3})
        self.assertEqual([r.done for r in state.pending], [1, 0])
        state.snapshot({MEATBALLS: 3, 9004204: 1})
        self.assertEqual([r.done for r in state.pending], [1, 1])

    def test_rules_use_strict_threshold_and_fixed_quantity_once_per_operation(self):
        state = TerminalState()
        state.rules = {BOARD: Rule(5, 2), BRICK: Rule(1, 3, False)}
        issued = set()
        state.replenish(issued)
        self.assertFalse(state.requests)
        state.snapshot({BOARD: 5})
        state.replenish(issued)
        self.assertFalse(state.requests)
        state.snapshot({BOARD: 1})
        state.replenish(issued)
        state.replenish(set())
        self.assertEqual([(r.target, r.quantity, r.source) for r in state.pending], [(BOARD, 2, "rule")])
        state.snapshot({BOARD: 3})
        state.replenish(issued)
        self.assertFalse(state.pending)
        state.replenish(set())
        self.assertEqual(len(state.pending), 1)

    def test_existing_requests_cover_order_deficit_and_keep_delivery_stock(self):
        state = TerminalState()
        state.snapshot({BOARD: 1, WOOD: 30})
        state.request(BOARD, 2)
        state.order({BOARD: 4}, kiln=False)
        self.assertEqual([(r.source, r.quantity) for r in state.pending], [("manual", 2), ("board", 1)])
        state.request(CARVING, 1)
        self.assertEqual(plan_state_execution(state, check_freshness=False).item_production, {BOARD: 8, CARVING: 1})
        state.snapshot({BOARD: 9, WOOD: 6})
        self.assertEqual(plan_state_execution(state, check_freshness=False).used, {BOARD: 5})
        self.assertEqual(state.stock[BOARD], 9)

    def test_board_recompute_preserves_only_current_deficit_and_other_owners(self):
        state = TerminalState()
        state.snapshot({BRICK: 3})
        state.request(BRICK, 2)
        state.request(BRICK, 1, "rule")
        state.queue_order("member", BRICK, 2)
        state.order({BRICK: 12}, kiln=True)
        self.assertEqual(state.pending[-1].remaining, 4)
        state.snapshot({BRICK: 4})
        state.order({BRICK: 9}, kiln=False)
        self.assertEqual(
            [(r.source, r.remaining) for r in state.pending], [("manual", 1), ("rule", 1), ("queue", 2), ("board", 1)]
        )
        self.assertFalse(state.pending[-1].kiln)
        state.order({}, kiln=False)
        self.assertEqual([r.source for r in state.pending], ["manual", "rule", "queue"])
        self.assertEqual(state.pending[-1].owner, "member")

    def test_replacing_partial_board_does_not_recycle_its_gain_into_manual_work(self):
        state = TerminalState()
        card = Order(BOARD, 70)
        state.snapshot({BOARD: 65})
        state.order({BOARD: 70}, kiln=False, followup=[card])
        state.request(BOARD, 1)
        state.snapshot({BOARD: 67})
        self.assertEqual(state.pending[0].done, 2)
        for _ in range(2):
            state.order({BOARD: 70}, kiln=False, followup=[card])
            state.snapshot({BOARD: 67})
            self.assertEqual(
                [(r.source, r.done, r.remaining) for r in state.pending], [("manual", 0, 1), ("board", 0, 2)]
            )
        state.snapshot({BOARD: 68})
        self.assertEqual([(r.source, r.remaining) for r in state.pending], [("board", 2)])
        state.snapshot({BOARD: 70})
        self.assertTrue(state.ready_to_deliver)
        self.assertFalse(state.pending)

    def test_removing_a_credited_board_keeps_only_the_flexible_requests_own_credit(self):
        state = TerminalState()
        state.snapshot({})
        state.order({MEATBALLS: 4}, kiln=False)
        state.request(HIGH, 3)
        stock = {MEATBALLS: 2, 9004204: 1}
        state.snapshot(stock)
        self.assertEqual([r.done for r in state.pending], [2, 1])
        state.order({}, kiln=False)
        state.snapshot(stock)
        self.assertEqual([(r.target, r.done) for r in state.pending], [(HIGH, 1)])

    def test_absolute_board_deficit_credits_other_owners_without_reordering_them(self):
        state = TerminalState()
        state.snapshot({BOARD: 68})
        state.queue_order("first", BOARD, 1)
        state.order({BOARD: 70}, kiln=True, followup=[Order(BOARD, 70)])
        state.snapshot({BOARD: 67})
        self.assertEqual([(r.owner, r.remaining) for r in state.pending], [("first", 1), ("", 2)])
        self.assertTrue(state.pending[-1].kiln)
        state.snapshot({BOARD: 68})
        self.assertEqual([r.remaining for r in state.pending], [1, 1])
        state.snapshot({BOARD: 69})
        self.assertEqual([(r.source, r.remaining) for r in state.pending], [("board", 1)])
        state.snapshot({BOARD: 70})
        self.assertTrue(state.ready_to_deliver)

    def test_board_initially_covered_by_manual_work_can_develop_a_shortfall_before_delivery(self):
        state = TerminalState()
        state.snapshot({BOARD: 68})
        state.request(BOARD, 2)
        state.order({BOARD: 70}, kiln=True)
        self.assertEqual([r.source for r in state.pending], ["manual"])
        state.snapshot({BOARD: 67})
        self.assertEqual([(r.source, r.remaining) for r in state.pending], [("manual", 2), ("board", 1)])
        self.assertTrue(state.pending[-1].kiln)
        self.assertFalse(state.deliver_after)
        state.snapshot({BOARD: 70})
        self.assertFalse(state.pending)
        state.snapshot({})
        self.assertFalse(state.pending)
        state.request(BOARD, 1)
        state.snapshot({})
        self.assertEqual([(r.source, r.remaining) for r in state.pending], [("manual", 1)])

    def test_cancel_clears_requests_and_reservations_preserving_rules(self):
        state = TerminalState()
        state.snapshot({})
        state.request(BOARD, 1)
        state.snapshot({BOARD: 1})
        state.rules[BRICK] = Rule(3, 5)
        state.order({BRICK: 3}, kiln=False)
        state.uncertain.append(_uncertain_item(BRICK, 1))
        state.running.append(_running_item(BRICK, 2))
        state.cancel_pending()
        self.assertFalse(state.requests or state.uncertain or state.running or state.delivery)
        self.assertEqual(state.rules[BRICK].quantity, 5)
        self.assertTrue(state.stale)

    def test_chinese_only_phonetic_mixed_and_substring_search(self):
        for query in ("软木", "ruanmuban", "RMB", "ru木b", "rmuban", "mu b", "软m板"):
            self.assertTrue(matches_item("软木板", query, chinese=True), query)
        self.assertTrue(matches_item("軟木板", "rmb", chinese=True))
        self.assertTrue(matches_item("重建", "chongj", chinese=True))
        self.assertFalse(matches_item("软木板", "rmb", chinese=False))
        self.assertTrue(matches_item("Golden Wheat", "WHE", chinese=False))
        self.assertFalse(matches_item("软木板", "rmz", chinese=True))

    def test_equipment_requests_preserve_progress_decouple_snapshots_and_guard_rebind(self):
        state = TerminalState()
        state.equip_stock[CLOUD_RING] = 15
        state.request_equipment(CLOUD_RING, 2)
        self.assertEqual(len(state.equip_requests), 1)
        req = state.equip_requests[0]
        self.assertEqual(
            (req.kind, req.target, req.quantity, req.done, req.baseline, req.awaiting_baseline),
            ("equip", CLOUD_RING, 2, 0, None, True),
        )
        self.assertEqual(req.remaining, 2)

        # Regular backpack snapshot never clears or overwrites equip_stock / equip_requests
        state.snapshot({BOARD: 3})
        self.assertEqual(state.equip_stock[CLOUD_RING], 15)
        self.assertEqual(len(state.equip_requests), 1)

        # Additional requests for the same equipment append without mutating earlier requests.
        req.baseline = 15
        req.awaiting_baseline = False
        req.done = 1
        req.status = "原材料不足"
        second = state.request_equipment(CLOUD_RING, 4)
        self.assertEqual((req.quantity, req.done, req.baseline, req.status), (2, 1, 15, "原材料不足"))
        self.assertEqual((second.quantity, second.done, second.baseline, second.awaiting_baseline), (4, 0, None, True))
        self.assertEqual(len(state.equip_requests), 2)
        self.assertTrue(state.cancel_request(req.id))
        self.assertEqual([r.id for r in state.equip_requests], [second.id])

        # Pending equipment requests block account rebind
        with self.assertRaisesRegex(ValueError, "Unsettled home requests"):
            state.rebind("account_b")

        # Cancel clears equip_requests while keeping observed equip_stock; rebind clears equip_stock
        state.cancel_pending()
        self.assertEqual(state.equip_requests, [])
        self.assertEqual(state.equip_stock, {CLOUD_RING: 15})
        state.rebind("account_b")
        self.assertEqual(state.equip_stock, {})
        self.assertEqual(state.account, "account_b")

    def test_particle_stock_counts_in_schedule_and_preview_without_starving_other_inputs(self):
        # 353005 (空铁锭) via kiln needs 39 elemental particles per unit (1+3+9+26=39).
        state = TerminalState()
        state.snapshot({303000: 162, 350006: 2, 700: 50, 705: 28})
        self.assertFalse(preview_state(state, 353005, 2, kiln=True).missing)
        self.assertEqual(preview_state(state, 353005, 3, kiln=True).missing[PARTICLES], 39)

        # A kiln request missing particles must not reserve shared raw ore in plan_execution() or preview().
        blocked = TerminalState()
        blocked.snapshot({303001: 30})
        blocked.request(303004, 10)
        plan = plan_state_execution(blocked, check_freshness=False)
        self.assertEqual(plan.missing[PARTICLES], 10)
        self.assertFalse(plan.used)
        self.assertEqual(available_state_stock(blocked)[303001], 30)

    def test_unverified_item_and_equip_planning_and_max_skip_intermediate_expansion(self):
        # Item: WOOD=30 can make 10 BOARD -> 2 CARVING recursively, but with ready BOARD=5 only 1 directly.
        state = TerminalState()
        state.snapshot({WOOD: 30, BOARD: 5})
        self.assertEqual(max_state_craftable(state, CARVING, verify_output=True), 3)
        self.assertEqual(max_state_craftable(state, CARVING, verify_output=False), 1)
        direct_plan = preview_state(state, CARVING, 2, verify_output=False)
        self.assertEqual(direct_plan.production, {CARVING: 2})
        self.assertEqual(direct_plan.used, {BOARD: 5})
        self.assertEqual(direct_plan.missing, {BOARD: 5})

        # Equipment: raw materials only (0 ready 云棉布/镜铁锭) -> verified MAX=2, unverified MAX=0.
        state = TerminalState()
        state.snapshot({305902: 30, 303004: 30, 350006: 10, 702: 450, 353007: 32, 353012: 16})
        self.assertEqual(max_state_craftable(state, CLOUD_RING, kind="equip", verify_output=True), 2)
        self.assertEqual(max_state_craftable(state, CLOUD_RING, kind="equip", verify_output=False), 0)
        direct_equip = preview_state(state, CLOUD_RING, 1, kind="equip", verify_output=False)
        self.assertEqual(direct_equip.production, {})
        self.assertTrue(direct_equip.missing)

        # Ready intermediates in stock -> unverified equipment MAX=2 without expanding intermediates.
        state.snapshot({313011: 10, 353002: 10, 702: 450, 353007: 32, 353012: 16})
        self.assertEqual(max_state_craftable(state, CLOUD_RING, kind="equip", verify_output=False), 2)
        self.assertFalse(preview_state(state, CLOUD_RING, 2, kind="equip", verify_output=False).missing)

    def test_board_and_rule_requests_require_verify_output(self):
        state = TerminalState()
        for source in ("board", "rule"):
            with self.assertRaises(ValueError):
                state.request(BOARD, 1, source, verify_output=False)

    def test_partial_tab_scan_preserves_other_tabs_and_blocks_rules_until_full_regular_fresh(self):
        state = TerminalState()
        state.rules[BOARD] = Rule(10, 2)
        state.apply_full_scan({WOOD: 6, MEATBALLS: 5})
        self.assertTrue(state.has_full_regular_stock)

        # Partial scan of tab 33 (WOOD/BOARD) marks tab 33 updated and leaves tab 34 (MEATBALLS) intact.
        state.mark_stale()
        state.apply_tab_scan({("bag", 33)}, bag_counts={BOARD: 2})
        self.assertEqual(state.stock[BOARD], 2)
        self.assertEqual(state.stock[MEATBALLS], 5)
        self.assertTrue(state.is_tab_fresh(("bag", 33)))
        self.assertFalse(state.is_tab_fresh(("bag", 34)))
        self.assertFalse(state.has_full_regular_stock)
        # Rules must NOT fire until full regular stock is fresh.
        state.replenish(set())
        self.assertFalse(state.pending)

        # Completing remaining regular tabs enables rules.
        state.apply_full_scan({BOARD: 2, MEATBALLS: 5})
        self.assertTrue(state.has_full_regular_stock)
        state.replenish(set())
        self.assertEqual([(r.target, r.source) for r in state.pending], [(BOARD, "rule")])

    def test_forge_splits_multi_choice_slots_and_protects_delivery_reservation(self):
        # 50137 uses gale_guard_4: slot 3 accepts 镜铁锭(353002) x20 OR 空铁锭(353005) x10.
        # Reserve 20 of 40 镜铁锭 for delivery -> 30 空铁锭 (3 crafts) + 20 free 镜铁锭 (1 craft) = 2 separate jobs.
        gale_equip = 50137
        state = TerminalState()
        state.apply_full_scan({313011: 20, 703: 1600, 353007: 96, 353002: 40, 353005: 30})
        state.delivery = Counter({353002: 20})
        req = state.request_equipment(gale_equip, 4, verify_output=True)
        req.baseline = 0
        req.awaiting_baseline = False
        state.equip_stock[gale_equip] = 0
        state.equip_updated[gale_equip] = state.updated

        plan = plan_state_execution(state)
        forge_jobs = [j for j in plan.jobs if j.kind == "equip"]
        self.assertEqual(len(forge_jobs), 2)
        self.assertEqual(
            [(j.quantity, dict(j.inputs).get(353005), dict(j.inputs).get(353002)) for j in forge_jobs],
            [
                (3, 10, None),
                (1, None, 20),
            ],
        )
        self.assertEqual(plan.used[353002], 20)
        self.assertEqual(plan.used[353005], 30)

    def test_unverified_cross_tab_delivery_overlap_and_in_memory_debit(self):
        # 1. Direct forge with delivery overlap on tab 33 ONLY scans tab 33 (not tab 10 particles!) and stays affordable.
        gale_equip = 50137
        state = TerminalState()
        state.delivery = Counter({353002: 20})
        state.request_equipment(gale_equip, 2, verify_output=False)
        plan1 = plan_state_execution(state)
        self.assertEqual(plan1.needed_fresh_tabs, {("bag", 33)})
        self.assertEqual(plan1.needed_equip_ids, set())

        # Scan tab 33 only (stock has 0 particles in tab 10 because tab 10 was never scanned).
        state.apply_tab_scan({("bag", 33)}, bag_counts={313011: 10, 353002: 40, 353007: 48})
        plan2 = plan_state_execution(state)
        self.assertEqual(plan2.needed_fresh_tabs, set())
        self.assertEqual(len(plan2.jobs), 1)
        job = plan2.jobs[0]
        self.assertEqual((job.quantity, job.inputs, job.delivery_capped), (1, ((353002, 20),), True))
        self.assertEqual(job.available(state.stock - state.delivery), 1)

        # 2. Direct kiln item 303007 (镜铁矿 tab 33 + PARTICLES tab 10) with delivery on 镜铁矿(303004): scans only tab 33.
        kiln_state = TerminalState()
        kiln_state.delivery = Counter({303004: 6})
        kiln_state.request(303007, 4, verify_output=False)
        kplan1 = plan_state_execution(kiln_state)
        self.assertEqual(kplan1.needed_fresh_tabs, {("bag", 33)})
        kiln_state.apply_tab_scan({("bag", 33)}, bag_counts={303004: 12})
        kplan2 = plan_state_execution(kiln_state)
        self.assertEqual(kplan2.needed_fresh_tabs, set())
        self.assertEqual(len(kplan2.jobs), 1)
        self.assertEqual(
            (kplan2.jobs[0].quantity, kplan2.jobs[0].inputs, kplan2.jobs[0].delivery_capped), (2, ((303004, 3),), True)
        )

        # 3. Unconstrained direct item debits known in-memory stock for GUI MAX without requesting any scan.
        mem_state = TerminalState()
        mem_state.apply_full_scan({WOOD: 9})
        mem_state.request(BOARD, 2, verify_output=False)
        self.assertEqual(max_state_craftable(mem_state, BOARD, verify_output=True), 1)
        mem_state.mark_stale()
        self.assertEqual(plan_state_execution(mem_state).needed_fresh_tabs, set())

        # 4. Shared dual-herb overlap (2020002, two 5-cost slots) uses cumulative cost so stock never goes negative.
        herb_state = TerminalState()
        herb_state.delivery = Counter({307001: 10})
        herb_state.apply_tab_scan({("bag", 203)}, bag_counts={307001: 30})
        herb_state.request(2020002, 4, verify_output=False)
        hplan = plan_state_execution(herb_state)
        self.assertEqual(len(hplan.jobs), 1)
        self.assertEqual(hplan.jobs[0].quantity, 2)
        self.assertEqual(hplan.used[307001], 20)

        # 5. Exact-grade 3★ flour (1400103) with delivery overlap only picks 3★ (400103), never 5★ (400105).
        flour_state = TerminalState()
        flour_state.delivery = Counter({400103: 1})
        flour_state.apply_tab_scan({("bag", 33)}, bag_counts={400103: 4, 400105: 50})
        flour_state.request(1400103, 5, verify_output=False)
        fplan = plan_state_execution(flour_state)
        self.assertEqual(len(fplan.jobs), 1)
        self.assertEqual(fplan.jobs[0].quantity, 1)
        self.assertEqual(fplan.jobs[0].inputs, ((400103, 3),))

    def test_direct_confirm_start_invalidates_output_tabs_and_tracks_queued_separately(self):
        # 1. Direct item confirm_start marks BOTH input & output tabs stale and updates queued (never done).
        state = TerminalState()
        state.apply_full_scan({WOOD: 6, BOARD: 2})
        req_direct = state.request(BOARD, 2, verify_output=False)
        job = plan_state_execution(state).jobs[0]
        unc = state.reserve_start(job, HomeBuilding.WORKBENCH, 2)
        state.confirm_start(unc.id, job=job, building=HomeBuilding.WORKBENCH, slot=0, count=2)
        self.assertEqual((req_direct.queued, req_direct.done, req_direct.remaining), (2, 0, 0))
        self.assertFalse(state.is_tab_fresh(("bag", 33)))
        # Subsequent verified request for BOARD must wait for a fresh baseline scan instead of locking stale 2.
        req_ver = state.request(BOARD, 1, verify_output=True)
        self.assertTrue(req_ver.awaiting_baseline)
        self.assertIsNone(req_ver.baseline)

        # 2. Direct forge confirm_start invalidates input tabs AND slot equipment freshness (including siblings).
        sibling_ring = next(eid for eid, t in EQUIPMENT_TARGETS_BY_ID.items() if t.slot == 5 and eid != CLOUD_RING)
        eq_state = TerminalState()
        eq_state.apply_full_scan({313011: 5, 353002: 5, 702: 200, 353007: 16, 353012: 8})
        eq_state.apply_tab_scan({("equip", 5)}, equip_counts={CLOUD_RING: 4, sibling_ring: 2})
        self.assertTrue(eq_state.is_equip_fresh(CLOUD_RING))
        self.assertTrue(eq_state.is_equip_fresh(sibling_ring))
        req_eq_dir = eq_state.request_equipment(CLOUD_RING, 1, verify_output=False)
        forge_job = plan_state_execution(eq_state).jobs[0]
        unc_eq = eq_state.reserve_start(forge_job, HomeBuilding.FORGE, 1)
        eq_state.confirm_start(unc_eq.id, job=forge_job, building=HomeBuilding.FORGE, slot=0, count=1)
        self.assertEqual((req_eq_dir.queued, req_eq_dir.done, req_eq_dir.remaining), (1, 0, 0))
        self.assertFalse(eq_state.is_equip_fresh(CLOUD_RING))
        self.assertFalse(eq_state.is_equip_fresh(sibling_ring))
        req_eq_ver = eq_state.request_equipment(CLOUD_RING, 1, verify_output=True)
        self.assertTrue(req_eq_ver.awaiting_baseline)
        self.assertIsNone(req_eq_ver.baseline)

        # 3. Verified queued facts: FIFO split across merged item requests, intermediates excluded, forge uncapped.
        merged_state = TerminalState()
        merged_state.apply_full_scan({WOOD: 30})
        r1 = merged_state.request(BOARD, 3, verify_output=True)
        r2 = merged_state.request(BOARD, 2, verify_output=True)
        mplan = plan_state_execution(merged_state)
        self.assertEqual(len(mplan.jobs), 1)
        u_m = merged_state.reserve_start(mplan.jobs[0], HomeBuilding.WORKBENCH, 5)
        merged_state.confirm_start(u_m.id, job=mplan.jobs[0], building=HomeBuilding.WORKBENCH, slot=0, count=5)
        self.assertEqual((r1.queued, r1.done, r2.queued, r2.done), (3, 0, 2, 0))

        # Intermediate BOARD batch for CARVING must NOT increment CARVING.queued.
        inter_state = TerminalState()
        inter_state.apply_full_scan({WOOD: 15, BOARD: 0})
        r_carv = inter_state.request(CARVING, 1, verify_output=True)
        iplan = plan_state_execution(inter_state)
        board_job = next(j for j in iplan.jobs if j.target == BOARD)
        u_b = inter_state.reserve_start(board_job, HomeBuilding.WORKBENCH, board_job.quantity)
        inter_state.confirm_start(
            u_b.id, job=board_job, building=HomeBuilding.WORKBENCH, slot=0, count=board_job.quantity
        )
        self.assertEqual((r_carv.queued, r_carv.done), (0, 0))

        # Probabilistic forge queuing 4 + 4 runs for quantity=2 records factual queued=8 without clamping.
        prob_state = TerminalState()
        prob_state.apply_full_scan({313011: 40, 353002: 40, 702: 1600, 353007: 128, 353012: 64})
        prob_state.apply_tab_scan({("equip", 5)}, equip_counts={CLOUD_RING: 0})
        r_prob = prob_state.request_equipment(CLOUD_RING, 2, verify_output=True)
        for _ in range(2):
            fjob = plan_state_execution(prob_state).jobs[0]
            u_f = prob_state.reserve_start(fjob, HomeBuilding.FORGE, 4)
            prob_state.confirm_start(u_f.id, job=fjob, building=HomeBuilding.FORGE, slot=0, count=4)
            prob_state.running.clear()
        self.assertEqual((r_prob.queued, r_prob.done, r_prob.remaining), (8, 0, 2))

    def test_partial_equip_scan_does_not_refresh_unscanned_sibling_in_same_slot(self):
        sibling_ring = next(eid for eid, t in EQUIPMENT_TARGETS_BY_ID.items() if t.slot == 5 and eid != CLOUD_RING)
        state = TerminalState()
        state.apply_full_scan({313011: 5, 353002: 5, 702: 200, 353007: 16, 353012: 8})
        state.apply_tab_scan({("equip", 5)}, equip_counts={CLOUD_RING: 10})
        self.assertTrue(state.is_equip_fresh(CLOUD_RING))
        state.mark_stale()
        self.assertFalse(state.is_equip_fresh(CLOUD_RING))
        self.assertEqual(state.equip_stock[CLOUD_RING], 10)

        # Scanning only sibling_ring in slot 5 refreshes sibling_ring, NOT CLOUD_RING.
        state.apply_tab_scan({("equip", 5)}, equip_counts={sibling_ring: 3})
        self.assertTrue(state.is_equip_fresh(sibling_ring))
        self.assertFalse(state.is_equip_fresh(CLOUD_RING))
        self.assertEqual(state.equip_stock[CLOUD_RING], 10)

        # New verified request for CLOUD_RING must await baseline and request scanning CLOUD_RING.
        req = state.request_equipment(CLOUD_RING, 1, verify_output=True)
        self.assertTrue(req.awaiting_baseline)
        self.assertIsNone(req.baseline)
        plan = plan_state_execution(state)
        self.assertIn(("equip", 5), plan.needed_fresh_tabs)
        self.assertIn(CLOUD_RING, plan.needed_equip_ids)
        self.assertEqual(plan.jobs, [])

    def test_available_stock_reserves_full_equipment_including_intermediates_after_ready_batch(self):
        # CLOUD_RING x2 pending: 5 云棉布 (ready for 1) + 15 云棉 (crafts 5 云棉布 for 2nd) + shared inputs for 2.
        state = TerminalState()
        state.apply_full_scan({313011: 5, 305902: 15, 353002: 10, 702: 400, 353007: 32, 353012: 16})
        state.request_equipment(CLOUD_RING, 2, verify_output=True)
        self.assertEqual(max_state_craftable(state, CLOUD_RING, kind="equip", verify_output=True), 0)
        self.assertTrue(preview_state(state, CLOUD_RING, 1, kind="equip", verify_output=True).missing)


class StoreTests(unittest.TestCase):
    def test_store_persists_elemental_particle_stock_and_delta(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 6, 700: 100, 705: 250})
        loaded = self.store.read()
        self.assertEqual(loaded.stock[700], 100)
        self.assertEqual(loaded.stock[705], 250)
        with self.store.edit() as state:
            state.snapshot({WOOD: 6, 700: 140, 705: 200})
        self.assertEqual(self.store.read().delta, Counter({700: 40, 705: -50}))

    def test_priority_is_a_request_only_never_inventory_or_a_board_item(self):
        with self.store.edit() as state:
            state.snapshot({MEATBALLS: 4})
            state.rules[LOW] = Rule(8, 1)
            state.issued = [LOW]
            state.request(LOW, 1)
            state.uncertain.append(_uncertain_item(LOW, 1))
        self.assertEqual(self.store.read(), state)
        with self.assertRaises(ValueError):
            state.snapshot({HIGH: 1})
        with self.assertRaises(ValueError):
            state.request(HIGH, 1, "board")
        data = json.loads(self.store.path.read_text(encoding="utf-8"))
        for key in ("stock", "delta", "delivery"):
            self.store.path.write_text(json.dumps(data | {key: {HIGH: 1}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                self.store.read()

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = TerminalStore(Path(folder.name) / "home/terminal.json")

    def test_v1_and_v2_ledgers_reset_cleanly_to_stale_empty_state(self):
        for legacy_version in (1, 2):
            with self.subTest(version=legacy_version):
                self.store.path.parent.mkdir(parents=True, exist_ok=True)
                self.store.path.write_text(
                    json.dumps({"version": legacy_version, "updated": 123, "stale": False, "stock": {str(BOARD): 9}}),
                    encoding="utf8",
                )
                loaded = self.store.read()
                self.assertTrue(loaded.stale)
                self.assertEqual(loaded.stock, {})
                self.assertEqual(loaded.requests, [])
                self.assertEqual(loaded.tab_updated, {})

    def test_partial_restart_preserves_stock_and_original_baseline_without_recycling_gains(self):
        with self.store.edit() as state:
            state.snapshot({BOARD: 7})
            state.request(BOARD, 2)
            state.request(BOARD, 3)
            state.running.append(_running_item(BOARD, 20))
            state.snapshot({BOARD: 10, BRICK: 5})
        with TerminalStore(self.store.path).edit() as state:
            self.assertEqual(state.stock, {BOARD: 10, BRICK: 5})
            self.assertEqual(state.wave_stock, {BOARD: 7})
            self.assertTrue(state.has_full_regular_stock)
            state.request(BRICK, 1)
            state.snapshot({BOARD: 9, BRICK: 5})
            self.assertEqual([r.done for r in state.pending], [0, 0])
        with self.store.edit() as state:
            state.snapshot({BOARD: 10, BRICK: 5})
            self.assertEqual([r.done for r in state.pending], [1, 0])
            state.snapshot({BOARD: 12, BRICK: 6})
            self.assertFalse(state.unsettled)

    def test_later_exact_grades_cannot_take_a_previous_flexible_receipt_even_after_restart(self):
        with self.store.edit() as state:
            state.snapshot({})
            state.request(HIGH, 3)
            state.running.append(_running_item(HIGH, 3))
            state.snapshot({MEATBALLS: 1})
            state.request(MEATBALLS, 1)
            state.queue_order("next", MEATBALLS, 1)
        for count, done in ((1, [1, 0, 0]), (0, [0, 0, 0]), (1, [1, 0, 0]), (2, [1, 0]), (2, [1, 0]), (3, [1])):
            with self.subTest(count=count), TerminalStore(self.store.path).edit() as state:
                state.snapshot({MEATBALLS: count})
                self.assertEqual([r.done for r in state.pending], done)
        with self.store.edit() as state:
            state.snapshot({MEATBALLS: 3, 9004204: 2})
            self.assertFalse(state.unsettled)

    def test_armed_board_can_recover_a_lost_product_without_rearming_a_partial_delivery(self):
        cards = [Order(BOARD, 35), Order(BOARD, 35)]
        with self.store.edit() as state:
            state.snapshot({BOARD: 70})
            state.order({BOARD: 70}, kiln=True, followup=cards)
        with self.store.edit() as state:
            state.snapshot({BOARD: 69})
            self.assertEqual([(r.source, r.remaining, r.kiln) for r in state.pending], [("board", 1, True)])
            self.assertEqual(state.delivery_orders, cards)
            state.snapshot({BOARD: 70})
            self.assertTrue(state.ready_to_deliver)
            state.confirm_delivery(cards[0])
        with self.store.edit() as state:
            state.snapshot({BOARD: 34})
            self.assertFalse(state.pending or state.deliver_after)
            self.assertEqual(state.delivery_orders, cards[1:])

    def test_delivery_orders_cannot_exceed_reserved_delivery_counts(self):
        with self.store.edit() as state:
            state.order({BRICK: 70}, kiln=False, followup=[Order(BRICK, 70)])
        data = json.loads(self.store.path.read_text(encoding="utf8"))
        data["delivery_orders"] = [{"item": BRICK, "quantity": 71}]
        self.store.path.write_text(json.dumps(data), encoding="utf8")
        with self.assertRaises(ValueError):
            self.store.read()

    def test_atomic_roundtrip_and_failed_edit(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 26})
            state.snapshot({WOOD: 20})
            state.rules[BOARD] = Rule(15, 10)
            state.request(BOARD, 3)
            state.uncertain.append(_uncertain_item(BOARD, 3))
        self.assertEqual(TerminalStore(self.store.path).read(), state)
        with self.assertRaises(ValueError), self.store.edit() as update:
            update.snapshot({WOOD: -1})
        self.assertEqual(self.store.read(), state)
        self.store.path.write_text("broken", encoding="utf8")
        with self.assertRaises(ValueError), self.store.edit():
            self.fail("Corrupt state must not be overwritten")
        self.assertEqual(self.store.path.read_text(encoding="utf8"), "broken")

    def test_running_batches_identify_buildings_until_each_product_is_received_or_cancelled(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 12, STONE: 6})
            state.request(BOARD, 2)
            state.request(BRICK, 1)
            state.running = [
                _running_item(BOARD, 1, building="workbench", slot=0, now=state.updated),
                _running_item(BOARD, 1, building="workbench", slot=1, now=state.updated),
                _running_item(BRICK, 1, building="furnace", slot=0, now=state.updated),
            ]
        with self.store.edit() as state:
            state.snapshot({WOOD: 6, STONE: 3, BOARD: 1, BRICK: 1})
        partial = self.store.read()
        self.assertEqual(partial.running_buildings_required(), {HomeBuilding.WORKBENCH: 1})
        with self.store.edit() as state:
            state.cancel_pending()
        self.assertFalse(self.store.read().running_buildings_required())

    def test_reject_invalid_persisted_inputs_before_triggering_production(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 21})
            state.rules[BOARD] = Rule(5, 4)
        valid = json.loads(self.store.path.read_text(encoding="utf8"))
        for invalid in (
            {"version": 99},
            {"delta": {BOARD: "5"}},
            {"request_base": {BOARD: -1}},
            {
                "requests": [
                    {"id": "r1", "kind": "item", "target": BOARD, "quantity": 1, "source": "manual", "baseline": -1}
                ]
            },
            {
                "requests": [
                    {"id": "r1", "kind": "item", "target": HIGH, "quantity": 1, "source": "manual", "baseline": 2}
                ]
            },
            {
                "requests": [
                    {
                        "id": "r1",
                        "kind": "item",
                        "target": BOARD,
                        "quantity": 1,
                        "source": "board",
                        "verify_output": False,
                    }
                ]
            },
            {"delivery_kiln": "false"},
            {"wave_stock": {BOARD: -1}},
            {"wave_stock": "bad snapshot"},
            {"running": "bad"},
            {
                "running": [
                    {
                        "kind": "item",
                        "target": BOARD,
                        "recipe_id": 1,
                        "building": "workbench",
                        "slot": 0,
                        "quantity": 0,
                    }
                ]
            },
            {"rules": {BOARD: {"threshold": 5, "quantity": 4, "enabled": "false"}}},
            {"updated": -1},
            {"equip_stock": {str(BOARD): 1}},
            {"equip_stock": {str(CLOUD_RING): -1}},
            {"requests": [{"id": "r1", "kind": "equip", "target": CLOUD_RING, "quantity": 0, "source": "manual"}]},
            {
                "requests": [
                    {
                        "id": "r1",
                        "kind": "equip",
                        "target": CLOUD_RING,
                        "quantity": MAX_EQUIP_QUANTITY + 1,
                        "source": "manual",
                    }
                ]
            },
            {
                "requests": [
                    {"id": "r1", "kind": "equip", "target": CLOUD_RING, "quantity": 2, "done": 3, "source": "manual"}
                ]
            },
            {
                "requests": [
                    {
                        "id": "r1",
                        "kind": "equip",
                        "target": CLOUD_RING,
                        "quantity": 2,
                        "baseline": -1,
                        "source": "manual",
                    }
                ]
            },
        ):
            with self.subTest(invalid=invalid):
                self.store.path.write_text(json.dumps(valid | invalid), encoding="utf8")
                with self.assertRaises(ValueError):
                    self.store.read()

    def test_equipment_roundtrip_persists_progress_and_verify_output(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 10})
            state.equip_stock[SWORD] = 3
            req = state.request_equipment(CLOUD_RING, 2)
            req.baseline = 15
            req.awaiting_baseline = False
            req.done = 1
            req.recipe = "blazing_flame_guard_3"
            state.request_equipment(GOLD_BLADE, 4, verify_output=False)
        loaded = self.store.read()
        self.assertEqual(loaded.equip_stock, {SWORD: 3})
        self.assertEqual(len(loaded.equip_requests), 2)
        self.assertEqual(
            (loaded.equip_requests[0].baseline, loaded.equip_requests[0].done, loaded.equip_requests[0].remaining),
            (15, 1, 1),
        )
        self.assertFalse(loaded.equip_requests[1].verify_output)

    def test_stale_and_uncertain_orders_lock_baseline_without_crediting_historical_gains(self):
        # 1. Stale exact request locks baseline on first refresh (including across store persistence).
        with self.store.edit() as state:
            state.snapshot({BOARD: 10})
            state.mark_stale()
            state.request(BOARD, 3)
        loaded = self.store.read()
        self.assertTrue(loaded.pending[0].awaiting_baseline)
        with self.store.edit() as state:
            state.snapshot({BOARD: 15})
        after_first = self.store.read()
        self.assertEqual([(r.done, r.baseline, r.awaiting_baseline) for r in after_first.pending], [(0, 15, False)])
        with self.store.edit() as state:
            state.snapshot({BOARD: 18})
        self.assertFalse(self.store.read().pending)

        # 2. Historical gains still credit older fresh requests while locking the newer stale request.
        state = TerminalState()
        state.snapshot({BOARD: 10})
        state.request(BOARD, 2)
        state.mark_stale()
        state.request(BOARD, 3)
        state.snapshot({BOARD: 15})
        self.assertEqual([(r.quantity, r.done, r.baseline) for r in state.pending], [(3, 0, 15)])
        state.snapshot({BOARD: 18})
        self.assertFalse(state.pending)

        # 3. Stale FOOD_PRIORITIES request ignores historical gains alone and alongside open exact requests.
        state = TerminalState()
        state.snapshot({MEATBALLS: 10})
        state.request(MEATBALLS, 10)
        state.mark_stale()
        state.request(HIGH, 4)
        state.snapshot({MEATBALLS: 15})
        self.assertEqual([(r.target, r.done) for r in state.pending], [(MEATBALLS, 5), (HIGH, 0)])
        state.snapshot({MEATBALLS: 20})
        self.assertEqual([(r.target, r.done) for r in state.pending], [(HIGH, 0)])
        state.snapshot({MEATBALLS: 24})
        self.assertFalse(state.pending)

        # 4. Brand-new request placed while uncertain is not credited by historical gains either.
        state = TerminalState()
        state.snapshot({BOARD: 10})
        state.uncertain.append(_uncertain_item(BOARD, 2))
        state.request(BOARD, 2)
        state.snapshot({BOARD: 12})
        self.assertEqual([(r.done, r.baseline) for r in state.pending], [(0, 12)])

        # 5. Locking an exact awaiting_baseline request isolates historical gains in request_base
        # so a subsequent FOOD_PRIORITIES request cannot complete on zero-delta scans.
        state = TerminalState()
        state.snapshot({MEATBALLS: 10})
        state.mark_stale()
        state.request(MEATBALLS, 3)
        state.snapshot({MEATBALLS: 15})
        self.assertEqual([(r.target, r.done, r.baseline) for r in state.pending], [(MEATBALLS, 0, 15)])
        self.assertEqual(state.request_base[MEATBALLS], 15)
        state.request(HIGH, 1)
        state.snapshot({MEATBALLS: 15})
        self.assertEqual([(r.target, r.done) for r in state.pending], [(MEATBALLS, 0), (HIGH, 0)])

        # 6. Locking an awaiting exact request still preserves partial credit on an older open priority request.
        state = TerminalState()
        state.snapshot({MEATBALLS: 10})
        state.request(HIGH, 5)
        state.mark_stale()
        state.request(MEATBALLS, 3)
        state.snapshot({MEATBALLS: 12})
        self.assertEqual([(r.target, r.done) for r in state.pending], [(HIGH, 2), (MEATBALLS, 0)])
        self.assertEqual(state.request_base[MEATBALLS], 10)

    def test_particle_stock_counts_in_max_craftable_and_preview(self):
        state = TerminalState()
        # 303007 (空铁矿) via kiln uses 303004 (镜铁矿) x3 + PARTICLES x1.
        state.snapshot({303004: 12, 702: 1, 703: 2})
        self.assertEqual(max_state_craftable(state, 303007, kiln=True), 3)
        self.assertEqual(preview_state(state, 303007, 3, kiln=True).missing, {})
        self.assertEqual(preview_state(state, 303007, 4, kiln=True).missing, {PARTICLES: 1})

    def test_max_forgeable_uses_highest_drop_rate_recipe_recursive_inputs_and_particles(self):
        state = TerminalState()
        # CLOUD_RING (50045) top recipe: 云棉布(313011)x5, 镜铁锭(353002)x5, 火元素微粒(702)x200, 黄玉(353007)x16, 蓝晶(353012)x8.
        # Provide raw 云棉(305902) for 云棉布 and raw 镜铁矿(303004)+木炭(350006) for 镜铁锭.
        state.snapshot({305902: 30, 303004: 30, 350006: 10, 702: 450, 353007: 32, 353012: 16})
        self.assertEqual(max_state_craftable(state, CLOUD_RING, kind="equip"), 2)
        plan = preview_state(state, CLOUD_RING, 2, kind="equip")
        self.assertFalse(plan.missing)
        self.assertEqual(plan.production, {313011: 10, 353002: 10})
        self.assertEqual(plan.used[702], 400)

    def test_forging_max_is_monotonic_when_adding_alternative_ingots(self):
        # 50137 (云啸风吟): 2-option craftable slot 镜铁锭(353002)x20 OR 空铁锭(353005)x10, both need 木炭(350006).
        base = {313011: 20, 703: 2000, 353007: 100, 353012: 100, 303018: 100, 303004: 60, 303007: 60, 350006: 20}
        state_zero = TerminalState()
        state_zero.snapshot(base)
        self.assertEqual(max_state_craftable(state_zero, 50137, kind="equip"), 2)
        self.assertFalse(preview_state(state_zero, 50137, 2, kind="equip").missing)

        for extra_mirror in (2, 10, 19, 20):
            with self.subTest(extra_mirror=extra_mirror):
                state_plus = TerminalState()
                state_plus.snapshot(base | {353002: extra_mirror})
                max_qty = max_state_craftable(state_plus, 50137, kind="equip")
                self.assertGreaterEqual(max_qty, 2)
                self.assertFalse(preview_state(state_plus, 50137, max_qty, kind="equip").missing)

    def test_kiln_and_multiple_equipment_requests_share_stock_and_particle_pool(self):
        # Total fire particles = 400. A pending kiln request for 353005 (空铁锭) x70 consumes 210 particles
        # (303007 x3 per ingot, 1 particle each), leaving 190 particles (< 200 needed for 1 CLOUD_RING).
        stock = {
            303004: 630,
            350006: 100,
            313011: 20,
            353002: 20,
            702: 400,
            353007: 64,
            353012: 32,
        }
        state = TerminalState()
        state.snapshot(stock)
        self.assertEqual(max_state_craftable(state, CLOUD_RING, kind="equip"), 2)
        state.request(353005, 70, kiln=True)
        self.assertEqual(max_state_craftable(state, CLOUD_RING, kind="equip"), 0)
        self.assertEqual(preview_state(state, CLOUD_RING, 1, kind="equip").missing[702], 10)

        # Conversely, pending equipment reserves particles and shared materials from kiln & other equipment.
        state = TerminalState()
        state.snapshot(stock)
        req = state.request_equipment(CLOUD_RING, 1)
        # 200 particles left -> kiln 353005 max drops from 70 (by 630 ore) to 66 (200 // 3).
        self.assertEqual(max_state_craftable(state, 353005, kiln=True), 66)
        # Additive equipment order sees remaining pool (1), and returns to 2 once cancelled.
        self.assertEqual(max_state_craftable(state, CLOUD_RING, kind="equip"), 1)
        self.assertTrue(state.cancel_request(req.id))
        self.assertEqual(max_state_craftable(state, CLOUD_RING, kind="equip"), 2)

    def test_unified_equip_fifo_crediting_and_single_cancel_no_double_count(self):
        state = TerminalState()
        equip_tab = ("equip", EQUIPMENT_TARGETS_BY_ID[CLOUD_RING].slot)
        state.apply_tab_scan(tabs={equip_tab}, bag_counts={}, equip_counts={CLOUD_RING: 10})
        # Fresh equip tab locks baseline immediately for both additive requests.
        r1 = state.request(CLOUD_RING, 2)
        r2 = state.request(CLOUD_RING, 3)
        self.assertEqual((r1.baseline, r1.awaiting_baseline), (10, False))
        self.assertEqual((r2.baseline, r2.awaiting_baseline), (10, False))

        # +1 piece credits ONLY r1 (FIFO), never double-counting r2.
        state.apply_tab_scan(tabs={equip_tab}, bag_counts={}, equip_counts={CLOUD_RING: 11})
        self.assertEqual((r1.done, r2.done), (1, 0))

        # Cancelling r1 preserves its credited 1 piece in request_base so r2 cannot re-claim it.
        self.assertTrue(state.cancel_request(r1.id))
        self.assertEqual(state.request_base[CLOUD_RING], 11)
        state.apply_tab_scan(tabs={equip_tab}, bag_counts={}, equip_counts={CLOUD_RING: 11})
        self.assertEqual(r2.done, 0)

        # Offline equip drop lowered at reserve_start keeps net credit accurate when forging resumes.
        state.equip_stock[CLOUD_RING] = 9
        cand = EQUIPMENT_TARGETS_BY_ID[CLOUD_RING].candidates[0]
        job = PlannedJob(
            kind="equip",
            target=CLOUD_RING,
            recipe_id=cand.recipe.recipe_id,
            recipe_key=cand.recipe_key,
            buildings=(HomeBuilding.FORGE,),
            quantity=1,
            inputs=(),
            slot_mode="unit",
            verify_output=True,
            request_ids=(r2.id,),
            verify_tabs=frozenset({equip_tab}),
        )
        state.reserve_start(job, HomeBuilding.FORGE, 1)
        self.assertEqual(r2.baseline, 9)
        self.assertEqual(state.request_base[CLOUD_RING], 9)
        state.clear_uncertain()
        state.apply_tab_scan(tabs={equip_tab}, bag_counts={}, equip_counts={CLOUD_RING: 12})
        self.assertEqual(state.equip_requests, [])

    def test_cancel_request_board_shared_batches_uncertain_and_food_priority(self):
        # 1. Board request cancel removes only matching delivery orders and clears deliver_after when empty.
        state = TerminalState()
        state.snapshot({BOARD: 1, BRICK: 1})
        state.order({BOARD: 4, BRICK: 3}, kiln=True, followup=[Order(BOARD, 4), Order(BRICK, 3)])
        board_req = next(r for r in state.requests if r.target == BOARD)
        brick_req = next(r for r in state.requests if r.target == BRICK)
        self.assertTrue(state.cancel_request(board_req.id))
        self.assertEqual(state.delivery_orders, [Order(BRICK, 3)])
        self.assertEqual(dict(state.delivery), {BRICK: 3})
        self.assertTrue(state.deliver_after)
        self.assertTrue(state.cancel_request(brick_req.id))
        self.assertEqual(state.delivery_orders, [])
        self.assertEqual(dict(state.delivery), {})
        self.assertFalse(state.deliver_after)
        self.assertFalse(state.delivery_kiln)

        # 2. Shared RunningBatch survives until its last owning request is cancelled; exclusive UncertainBatch marks stale.
        state = TerminalState()
        state.apply_full_scan({305902: 30, 353002: 10, 702: 400, 353007: 32})
        r1 = state.request(CLOUD_RING, 1)
        r2 = state.request(50050, 1)
        shared_batch = RunningBatch(
            kind="item",
            target=313011,
            recipe_id=TERMINAL_RECIPES[313011].recipe_id,
            building=TERMINAL_RECIPES[313011].buildings[0].value,
            slot=0,
            quantity=10,
            started_at=10.0,
            eta_at=100.0,
            request_ids=[r1.id, r2.id],
            verify_tabs=[("bag", 33)],
        )
        exclusive_unc = UncertainBatch(
            kind="equip",
            target=CLOUD_RING,
            recipe_id=EQUIPMENT_TARGETS_BY_ID[CLOUD_RING].candidates[0].recipe.recipe_id,
            building=HomeBuilding.FORGE.value,
            quantity=1,
            request_ids=[r1.id],
        )
        state.running.append(shared_batch)
        state.uncertain.append(exclusive_unc)
        state.next_check = 100.0
        r1.status = "批次待核对"
        r2.status = "制作中"
        state.equip_stock[CLOUD_RING] = 0
        state.equip_updated[CLOUD_RING] = state.updated
        self.assertTrue(state.cancel_request(r1.id, still_needed=still_needed_verified))
        self.assertEqual(state.uncertain, [])
        self.assertFalse(state.is_tab_fresh(("bag", 33)))
        self.assertFalse(state.is_equip_fresh(CLOUD_RING))
        self.assertEqual(len(state.running), 1)
        self.assertEqual(state.running[0].request_ids, [r2.id])
        self.assertEqual(state.next_check, 100.0)
        self.assertTrue(state.cancel_request(r2.id, still_needed=still_needed_verified))
        self.assertEqual(state.running, [])
        self.assertEqual(state.next_check, 0.0)

        # 3. Cancelling a partially-done FOOD_PRIORITIES request preserves credited delta across output IDs.
        food_high, food_low = -800202, -800203
        outs = output_ids(food_high)
        state = TerminalState()
        state.snapshot({outs[0]: 1})
        f1 = state.request(food_high, 3)
        f2 = state.request(food_low, 2)
        state.snapshot({outs[0]: 3})
        self.assertEqual((f1.done, f2.done), (2, 0))
        # Opposite-priority sibling stays at done=0 on unchanged rescan.
        self.assertTrue(state.cancel_request(f1.id))
        state.snapshot({outs[0]: 3})
        self.assertEqual(f2.done, 0)

        # 4. Cancelling exact food while priority sibling is open advances request_base without double-crediting
        #    and without stealing earlier priority credit.
        s_ex = TerminalState()
        s_ex.snapshot({outs[0]: 10})
        r_ex = s_ex.request(outs[0], 3)
        r_prio = s_ex.request(food_high, 5)
        s_ex.snapshot({outs[0]: 12})
        self.assertEqual((r_ex.done, r_prio.done), (2, 0))
        self.assertTrue(s_ex.cancel_request(r_ex.id))
        s_ex.snapshot({outs[0]: 12})
        self.assertEqual(r_prio.done, 0)

        s_rev = TerminalState()
        s_rev.snapshot({outs[0]: 10})
        rp = s_rev.request(food_high, 5)
        s_rev.snapshot({outs[0]: 12})
        self.assertEqual(rp.done, 2)
        re_later = s_rev.request(outs[0], 3)
        s_rev.snapshot({outs[0]: 14})
        self.assertEqual((re_later.done, rp.done), (2, 2))
        self.assertTrue(s_rev.cancel_request(re_later.id))
        s_rev.snapshot({outs[0]: 14})
        self.assertEqual(rp.done, 2)

        # 5. Cancelling priority request while exact sibling holds done>0 debits only non-exact output IDs.
        s_mix = TerminalState()
        s_mix.snapshot({})
        re = s_mix.request(outs[0], 3)
        rh = s_mix.request(food_high, 3)
        rl = s_mix.request(food_high, 3)
        s_mix.snapshot({outs[0]: 1, outs[-1]: 1})
        self.assertEqual((re.done, rh.done, rl.done), (1, 1, 0))
        self.assertTrue(s_mix.cancel_request(rh.id))
        self.assertEqual(s_mix.request_base[outs[0]], 0)
        self.assertEqual(s_mix.request_base[outs[-1]], 1)
        s_mix.snapshot({outs[0]: 1, outs[-1]: 1})
        self.assertEqual((re.done, rl.done), (1, 0))
        self.assertTrue(s_mix.cancel_request(re.id))
        s_mix.snapshot({outs[0]: 1, outs[-1]: 1})
        self.assertEqual(rl.done, 0)

        # 6. Cancelling a non-board verified item request covering a board order immediately recreates the board request.
        s_cov = TerminalState()
        s_cov.snapshot({BOARD: 0})
        manual = s_cov.request(BOARD, 5)
        s_cov.order({BOARD: 5}, kiln=False, followup=[Order(BOARD, 5)])
        self.assertEqual([r.source for r in s_cov.requests], ["manual"])
        self.assertTrue(s_cov.cancel_request(manual.id))
        self.assertEqual([(r.source, r.target, r.quantity) for r in s_cov.requests], [("board", BOARD, 5)])

    def test_unified_fifo_planning_and_shared_intermediate_merging(self):
        # 1. FIFO priority between manual equipment and manual items for shared particle pool (400 particles).
        stock = {
            303004: 630,
            350006: 100,
            313011: 20,
            353002: 20,
            702: 400,
            353007: 64,
        }
        # Equipment first: CLOUD_RING x2 takes all 400 particles, blocking kiln 353005.
        s_eq_first = TerminalState()
        s_eq_first.snapshot(stock)
        eq_first = s_eq_first.request(CLOUD_RING, 2)
        kiln_second = s_eq_first.request(353005, 70, kiln=True)
        plan1 = plan_state_execution(s_eq_first, include_equipment=True, check_freshness=False)
        self.assertNotIn(eq_first.id, plan1.blocked_request_ids)
        self.assertIn(kiln_second.id, plan1.blocked_request_ids)

        # Item first: kiln 353005 x70 takes 210 particles first, leaving 190 (< 200) so CLOUD_RING is blocked.
        s_item_first = TerminalState()
        s_item_first.snapshot(stock)
        kiln_first = s_item_first.request(353005, 70, kiln=True)
        eq_second = s_item_first.request(CLOUD_RING, 1)
        plan2 = plan_state_execution(s_item_first, include_equipment=True, check_freshness=False)
        self.assertNotIn(kiln_first.id, plan2.blocked_request_ids)
        self.assertIn(eq_second.id, plan2.blocked_request_ids)

        # Board item request still beats an earlier manual equipment request.
        s_board = TerminalState()
        s_board.snapshot(stock)
        manual_eq = s_board.request(CLOUD_RING, 2)
        s_board.order({353005: 70}, kiln=True)
        board_req = next(r for r in s_board.requests if r.source == "board")
        plan3 = plan_state_execution(s_board, include_equipment=True, check_freshness=False)
        self.assertNotIn(board_req.id, plan3.blocked_request_ids)
        self.assertIn(manual_eq.id, plan3.blocked_request_ids)

        # 2. Shared verified intermediates merge into a single PlannedJob across equipment and item requests.
        s_merge = TerminalState()
        s_merge.snapshot({305902: 39, 353002: 10, 702: 400, 353007: 32})
        r_eq1 = s_merge.request(CLOUD_RING, 1)
        r_item = s_merge.request(313011, 3)
        r_eq2 = s_merge.request(50050, 1)
        merged = plan_state_execution(s_merge, include_equipment=True, check_freshness=False)
        cloth_jobs = [j for j in merged.jobs if j.kind == "item" and j.target == 313011]
        self.assertEqual(len(cloth_jobs), 1)
        self.assertEqual(cloth_jobs[0].quantity, 13)
        self.assertEqual(cloth_jobs[0].request_ids, (r_eq1.id, r_item.id, r_eq2.id))

    def test_equipment_intermediate_running_batch_persists_for_fallback_and_spent_ore(self):
        # 1. Fallback candidate torrent_guard_2 (月麻布 313013) kept during partial scan while below 5.
        purple = 50026
        state = TerminalState()
        state.apply_full_scan({313001: 10, 701: 100, 353007: 16})
        req = state.request_equipment(purple, 1, verify_output=True)
        req.locked_recipes = ["torrent_guard_3", "stone_shield_4", "torrent_guard_4"]
        req.recipe = "torrent_guard_2"
        req.baseline = 0
        req.awaiting_baseline = False
        batch = RunningBatch(
            kind="item",
            target=313013,
            recipe_id=TERMINAL_RECIPES[313013].recipe_id,
            building=TERMINAL_RECIPES[313013].buildings[0].value,
            slot=0,
            quantity=5,
            started_at=1.0,
            eta_at=60.0,
            request_ids=[req.id],
            verify_output=True,
            verify_tabs=[("bag", 33)],
        )
        state.running.append(batch)
        state.apply_tab_scan(
            {("bag", 33)},
            bag_counts={313001: 10, 353007: 16, 313013: 2},
            still_needed=still_needed_verified,
        )
        self.assertEqual(len(state.running), 1)
        self.assertEqual(state.running[0].target, 313013)

        # 2. Multi-choice spent-ore case: gale_guard_4 crafting 镜铁锭(353002) while raw 镜铁矿=0 and 空铁矿 plenty.
        gale_equip = 50137
        state2 = TerminalState()
        state2.apply_full_scan({313011: 10, 703: 400, 353007: 24, 303007: 60, 350006: 20})
        req2 = state2.request_equipment(gale_equip, 1, verify_output=True)
        req2.recipe = "gale_guard_4"
        req2.baseline = 0
        req2.awaiting_baseline = False
        state2.running.append(
            RunningBatch(
                kind="item",
                target=353002,
                recipe_id=TERMINAL_RECIPES[353002].recipe_id,
                building=HomeBuilding.FURNACE.value,
                slot=0,
                quantity=20,
                started_at=1.0,
                eta_at=120.0,
                request_ids=[req2.id],
                verify_output=True,
                verify_tabs=[("bag", 33)],
            )
        )
        state2.apply_tab_scan(
            {("bag", 33)},
            bag_counts={313011: 10, 353007: 24, 303007: 60, 350006: 20, 353002: 10},
            still_needed=still_needed_verified,
        )
        self.assertEqual(len(state2.running), 1)
        self.assertEqual(state2.running[0].target, 353002)

    def test_store_validation_rejects_missing_top_level_key_and_corrupt_batch_fields(self):
        with self.store.edit() as state:
            state.apply_full_scan({WOOD: 5})
        raw = json.loads(self.store.path.read_text(encoding="utf-8"))

        for key in ("requests", "stock"):
            missing_key = dict(raw)
            missing_key.pop(key)
            self.store.path.write_text(json.dumps(missing_key), encoding="utf-8")
            with self.assertRaises(ValueError):
                self.store.read()

        valid_running = {
            "id": "b1",
            "kind": "item",
            "target": BOARD,
            "recipe_id": TERMINAL_RECIPES[BOARD].recipe_id,
            "building": HomeBuilding.WORKBENCH.value,
            "slot": 0,
            "quantity": 1,
            "started_at": 1.0,
            "eta_at": 10.0,
            "request_ids": ["r1"],
        }
        valid_uncertain = {
            "id": "u1",
            "kind": "item",
            "target": BOARD,
            "recipe_id": TERMINAL_RECIPES[BOARD].recipe_id,
            "building": HomeBuilding.WORKBENCH.value,
            "quantity": 1,
            "request_ids": ["r1"],
        }
        for bad_patch in (
            {"tab_updated": None},
            {"rules": []},
            {"running": [{**valid_running, "recipe_id": "bad"}]},
            {"running": [{**valid_running, "request_ids": "r1"}]},
            {"uncertain": [{**valid_uncertain, "recipe_id": True}]},
            {"uncertain": [{**valid_uncertain, "request_ids": [123]}]},
            {"uncertain": [{**valid_uncertain, "building": "not_a_building"}]},
        ):
            with self.subTest(bad_patch=bad_patch):
                self.store.path.write_text(json.dumps(raw | bad_patch), encoding="utf-8")
                with self.assertRaises(ValueError):
                    self.store.read()


class RunnerTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = TerminalStore(Path(temp.name) / "state.json")
        self.task = Mock(config={}, tr=str)
        self.task.loop.side_effect = lambda *a, **k: range(100)
        self.task.active_time.return_value = 1.0
        self.runner = TerminalScheduler(self.task, self.store)
        self.terminal = HomeTerminal(self.store)
        self.enterContext(patch.object(self.terminal, "_scheduler", return_value=self.runner))
        self.claim = self.enterContext(patch("src.home.verifier.claim_home"))
        inv_cls = self.enterContext(patch("src.home.verifier.HomeInventory"))
        self.scan = inv_cls.return_value.scan
        self.scan.return_value = Counter()
        self.equip_scan_counts: dict[int, int] = {}

        def fake_scan_tabs(tabs, equip_targets=()):
            bag = self.scan()
            bag_counter = Counter(bag) if bag is not None else Counter()
            equip_out = {t.item.item_id: self.equip_scan_counts.get(t.item.item_id, 0) for t in equip_targets}
            return bag_counter, equip_out

        self.scan_tabs = inv_cls.return_value.scan_tabs
        self.scan_tabs.side_effect = fake_scan_tabs
        self.worker = Mock(spec=OrdinaryCrafter)
        self.worker.idle.return_value = True
        self.worker.enqueue.side_effect = self._enqueue
        ensure_list = Mock()
        cards = Mock(return_value={(1, 0): Mock()})
        nav = BuildingNavigator(self.task)
        self.enterContext(patch.object(nav, "MAX_SCROLLS", 1))
        self.enterContext(patch.object(nav, "ensure_list", ensure_list))
        self.enterContext(patch.object(nav, "scroll", Mock(return_value=False)))
        self.enterContext(patch.object(nav, "list_frame", Mock()))
        self.enterContext(patch.object(nav, "cards", cards))
        self.enterContext(patch.object(nav, "close", Mock()))
        self.enterContext(patch.object(nav, "leave_list", Mock()))
        self.nav = SimpleNamespace(ensure_list=ensure_list, cards=cards)
        self.runner.buildings = BuildingSession(nav)
        self.runner.buildings.open = Mock(return_value=self.worker)
        self.started = []

    def _enqueue(self, job, *, before_start=None):
        qty = min(3, job.quantity) if job.kind == "item" else job.quantity
        if before_start is not None:
            before_start(qty)
        self.started.append((job.target, qty))
        return EnqueueResult(EnqueueStatus.ENQUEUED, quantity=qty, slot=0, eta_seconds=job.seconds_per_unit * qty)

    def test_large_scarf_request_fills_workshop_slots_and_resumes_after_collection(self):
        fleece, scarf = 302012, 1200030
        with self.store.edit() as state:
            state.snapshot({fleece: 5000})
            state.request(scarf, 1000)

        def enqueue(job, *, before_start=None):
            slot = len(self.store.read().running)
            if slot == QUEUE_CAPACITY:
                return EnqueueResult(EnqueueStatus.QUEUE_FULL)
            assert before_start is not None
            before_start(job.quantity)
            self.started.append((job.target, job.quantity))
            return EnqueueResult(
                EnqueueStatus.ENQUEUED,
                quantity=job.quantity,
                slot=slot,
                eta_seconds=job.seconds_per_unit * job.quantity,
            )

        self.nav.cards.side_effect = lambda building, _: {(1, 0): Mock()} if building == HomeBuilding.WORKSHOP else {}
        self.worker.enqueue.side_effect = enqueue
        self.runner.advance(threshold=0)
        state = self.store.read()
        self.assertEqual([b.quantity for b in state.running], [100] * 4)
        self.assertEqual(state.running_count("item", scarf), 400)
        self.assertFalse(state.uncertain)
        self.assertEqual(state.pending[0].remaining, 1000)

        self.scan.side_effect = [{fleece: 3000, scarf: 400}, {fleece: 1000, scarf: 800}, {scarf: 1000}]
        self.assertTrue(self.runner.run())
        self.assertEqual(self.started, [(scarf, 100)] * 10)
        self.assertEqual(self.scan.call_count, 3)
        self.assertFalse(self.store.read().unsettled)

    def test_dispatch_requeues_the_remainder_using_the_actual_batch_size(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 21})
            state.request(BOARD, 7)
        # The recipe permits five per slot, but the game only accepts three.
        with patch.dict(TERMINAL_RECIPES, {BOARD: replace(ITEM_RECIPES[BOARD], batch_limit=5)}):
            self.runner.advance(threshold=0)
        self.assertEqual([c.args[0].quantity for c in self.worker.enqueue.call_args_list], [5, 4, 1])
        self.assertEqual(self.started, [(BOARD, 3), (BOARD, 3), (BOARD, 1)])
        self.assertEqual(self.store.read().running_count("item", BOARD), 7)

    def test_missing_recipe_limit_still_respects_available_materials(self):
        job = _item_job(BOARD, 5, inputs=((WOOD, 3),))
        available = Counter({WOOD: 7})
        self.runner.buildings.locations[HomeBuilding.WORKSHOP] = [(0, Mock())]
        with patch.dict(TERMINAL_RECIPES, {BOARD: replace(ITEM_RECIPES[BOARD], batch_limit=None)}):
            job = replace(job, batch_limit=None)
            self.runner._dispatch(ExecutionPlan(jobs=[job]), available, Counter({HomeBuilding.WORKSHOP: 1}))
        self.assertEqual(self.started, [(BOARD, 2)])
        self.assertEqual(available, {WOOD: 1})

    def test_dependent_waves_merge_parallel_outputs_and_capped_batches(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 15, STONE: 6})
            state.request(CARVING, 1)
            state.request(BRICK, 2)
        self.scan.side_effect = [Counter({BOARD: 5, BRICK: 2}), Counter({CARVING: 1, BRICK: 2})]
        self.runner.run()
        self.assertCountEqual(self.started[:3], [(BOARD, 3), (BOARD, 2), (BRICK, 2)])
        self.assertEqual(self.started[3:], [(CARVING, 1)])
        self.assertEqual(self.claim.call_count, 2)
        self.assertEqual(self.scan.call_count, 2)
        # Wave 1 scans materials tab 33 plus parent CARVING's decoration tab 31 (never all 5 tabs).
        self.assertEqual(set(self.scan_tabs.call_args_list[0].args[0]), {("bag", 31), ("bag", 33)})
        self.assertEqual(set(self.scan_tabs.call_args_list[1].args[0]), {("bag", 31), ("bag", 33)})
        result = self.store.read()
        self.assertFalse(result.pending)
        self.assertFalse(result.running)
        self.assertEqual(result.delta, {BOARD: -5, CARVING: 1})

    def test_replan_native_selection_after_fixed_batch_and_each_grade_change(self):
        with self.store.edit() as state:
            state.snapshot({400201: 2, 400501: 2, 400701: 2, 400205: 2, 400503: 2, 400704: 2})
            state.request(HIGH, 3)
            state.request(MEATBALLS, 1)
        self.scan.side_effect = [
            {400201: 1, 400501: 1, 400701: 1, 400205: 2, 400503: 2, 400704: 2, MEATBALLS: 1},
            {400201: 1, 400501: 1, 400701: 1, MEATBALLS: 1, 9004204: 2},
            {MEATBALLS: 2, 9004204: 2},
        ]
        self.runner.run()
        self.assertEqual(self.started, [(MEATBALLS, 1), (HIGH, 2), (HIGH, 1)])
        self.assertEqual(self.scan.call_count, 3)
        self.assertFalse(self.store.read().pending)

    def test_inventory_can_stop_after_one_scan_and_applying_rules(self):
        with self.store.edit() as state:
            state.snapshot({BOARD: 51})
            state.rules[BOARD] = Rule(50, 1)
        events = []
        self.claim.side_effect = lambda task: events.append("claim")

        def scan():
            events.append("scan")
            return Counter({WOOD: 3}) if len(events) == 2 else Counter({BOARD: 1})

        self.scan.side_effect = scan
        task = HomeInventoryTask(Mock(), Mock(tr=str))
        task.config = {"自动开始制作": False}
        with (
            patch("src.tasks.onetime.home_inventory_task.home_terminal", self.terminal),
            patch.object(self.terminal, "refresh", wraps=self.terminal.refresh) as refresh,
        ):
            task.run()
        refresh.assert_called_once_with(task, issued=ANY)
        self.assertEqual(events, ["claim", "scan"])
        self.assertFalse(self.started)
        self.assertEqual(self.store.read().pending[0].target, BOARD)
        self.assertEqual(self.store.read().rules[BOARD], Rule(50, 1))

    def test_inventory_defaults_to_crafting_with_one_restock_per_run(self):
        with self.store.edit() as state:
            state.rules[BOARD] = Rule(50, 1)
        self.scan.side_effect = [{WOOD: 6}, {WOOD: 3, BOARD: 1}]
        task = HomeInventoryTask(Mock(), Mock(tr=str))
        self.assertIs(task.default_config["自动开始制作"], True)
        with patch("src.tasks.onetime.home_inventory_task.home_terminal", self.terminal):
            task.run()
        self.assertEqual(self.started, [(BOARD, 1)])
        self.assertEqual(self.scan.call_count, 2)
        self.assertFalse(self.store.read().pending)
        self.assertEqual(task.completed_runs, 1)

    def test_external_receipt_finishing_other_work_allows_restock_on_the_next_run(self):
        with self.store.edit() as state:
            state.rules[BOARD] = Rule(100, 2)
            state.request(BRICK, 1)
        stock = {BOARD: 2, BRICK: 1, WOOD: 6}
        self.scan.side_effect = [{WOOD: 6}, {BOARD: 2}, stock, stock]
        self.runner.run(refresh=True)
        self.assertEqual(self.started, [(BOARD, 2)])
        self.assertEqual(self.store.read().issued, [BOARD])
        finished = TerminalScheduler(self.task, self.store).refresh()
        self.assertFalse(finished.pending or finished.issued)
        next_run = TerminalScheduler(self.task, self.store).refresh()
        self.assertEqual([(r.target, r.quantity, r.source) for r in next_run.pending], [(BOARD, 2, "rule")])

    def test_legacy_issued_rule_without_any_work_does_not_suppress_a_new_run(self):
        with self.store.edit() as state:
            state.snapshot({BOARD: 2})
            state.rules[BOARD] = Rule(100, 2)
            state.issued = [BOARD]
        self.scan.return_value = {BOARD: 2}
        state = self.runner.refresh()
        self.assertEqual([(r.target, r.source) for r in state.pending], [(BOARD, "rule")])

    def test_restock_survives_rebuilt_runners_until_the_last_external_receipt(self):
        with self.store.edit() as state:
            state.rules[BOARD] = Rule(100, 2)
            state.request(BRICK, 1)
        self.scan.side_effect = [{}, {BOARD: 2}, {BOARD: 2}, {BOARD: 2, BRICK: 1}, {BOARD: 2, BRICK: 1}]
        self.runner.refresh()
        for _ in range(2):
            state = TerminalScheduler(self.task, self.store).refresh()
            self.assertEqual([r.target for r in state.pending], [BRICK])
        self.assertFalse(self.runner.refresh().pending)
        self.assertEqual([r.target for r in self.runner.refresh().pending], [BOARD])

    def test_inventory_scans_without_waiting_for_slots_and_does_not_start_another_request(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 3, STONE: 3})
            state.request(BOARD, 1)
        self.runner.advance(threshold=0)
        with self.store.edit() as state:
            state.request(BRICK, 1)
        self.nav.ensure_list.reset_mock()
        self.scan.return_value = {BOARD: 1, STONE: 3}
        task = HomeInventoryTask(Mock(), Mock(tr=str))
        task.config = {"自动开始制作": False}
        with patch("src.tasks.onetime.home_inventory_task.home_terminal", self.terminal):
            task.run()
        self.nav.ensure_list.assert_not_called()
        self.claim.assert_called_once()
        self.scan.assert_called_once()
        self.assertEqual(self.started, [(BOARD, 1)])
        result = self.store.read()
        self.assertFalse(result.running or result.stale)
        self.assertEqual([r.target for r in result.pending], [BRICK])

    def test_refresh_on_restart_writes_partial_inventory_without_moving_the_baseline(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 9, BOARD: 4})
            state.request(BOARD, 3)
        self.runner.advance(threshold=0)
        before = self.store.read()
        self.scan.side_effect = [{BOARD: 4}, {BOARD: 5}, {BOARD: 7}]
        for count in (4, 5):
            current = self.runner.refresh()
            self.assertEqual(current.wave_stock, before.stock)
            self.assertEqual(current.stock, {BOARD: count})
            self.assertEqual(current.pending[0].done, count - 4)
            self.assertFalse(current.stale)
        self.runner.run(refresh=True)
        self.assertEqual(self.started, [(BOARD, 3)])
        self.assertEqual(self.scan.call_count, 3)
        result = self.store.read()
        self.assertEqual(result.delta[BOARD], 3)
        self.assertFalse(result.unsettled)

    def test_confirmed_counts_without_slots_are_rechecked_without_restarting(self):
        with self.store.edit() as state:
            state.snapshot({BOARD: 4})
            state.request(BOARD, 2)
            state.running.append(_running_item(BOARD, 2))
        self.scan.side_effect = [{BOARD: 5}, {BOARD: 6}]
        self.runner.run()
        self.assertEqual(self.scan.call_count, 2)
        self.nav.ensure_list.assert_not_called()
        self.worker.enqueue.assert_not_called()
        self.assertFalse(self.store.read().unsettled)

    def test_previous_gain_cannot_pay_for_a_new_wave(self):
        with self.store.edit() as state:
            state.snapshot({BOARD: 1, WOOD: 18})
            state.snapshot({BOARD: 6, WOOD: 9})
            state.order({BOARD: 9}, kiln=False, followup=[Order(BOARD, 9)])
            state.running.append(_running_item(BOARD, 3))
        before = self.store.read()
        self.worker.idle.return_value = False
        self.scan.side_effect = [before.stock, {BOARD: 10}]
        self.assertEqual(self.runner.advance(should_yield=lambda: False).remaining, 3)
        self.worker.idle.assert_called_once()
        self.assertEqual(self.store.read().wave_stock, before.stock)
        self.assertEqual(self.store.read().pending[0].done, 0)
        self.assertTrue(self.runner.advance().progressed)
        result = self.store.read()
        self.assertEqual(result.delta[BOARD], 4)
        self.assertTrue(result.ready_to_deliver)
        self.worker.enqueue.assert_not_called()

    def test_cancelled_revisit_keeps_the_wave_without_restarting(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 9})
            state.request(BOARD, 3)
        self.runner.advance(threshold=0)
        before = self.store.read()
        self.claim.side_effect = TaskDisabledException()
        with self.assertRaises(TaskDisabledException):
            self.runner.refresh()
        after = self.store.read()
        self.assertTrue(after.stale)
        self.assertEqual(after.running, before.running)
        self.scan.assert_not_called()
        self.assertEqual(self.started, [(BOARD, 3)])

    def test_queue_task_reports_only_improvements_in_actual_backpack_progress(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 9})
            state.request(BOARD, 3)
        self.runner.advance(threshold=0)
        session = self.task.queue_context = Mock()
        self.scan.side_effect = [{}, {BOARD: 1}, {BOARD: 1}, {BOARD: 2}, {BOARD: 3}]
        self.runner.run()
        self.assertEqual(session.progress.call_count, 3)
        self.assertFalse(self.store.read().unsettled)

    def test_changed_ledger_during_collection_does_not_credit_a_new_batch(self):
        with self.store.edit() as state:
            state.snapshot({BOARD: 1})
            state.running.append(_running_item(BOARD, 1))

        def replace_wave():
            with self.store.edit() as state:
                state.running = [_running_item(BOARD, 2)]
            return {BOARD: 3}

        self.scan.side_effect = replace_wave
        with self.assertRaisesRegex(HomeReadError, "运行记录已变化"):
            self.runner.refresh()
        after = self.store.read()
        self.assertEqual(after.running_count("item", BOARD), 2)
        self.assertEqual(after.stock, {BOARD: 1})

    def test_mixed_wave_finishes_confirmed_work_and_keeps_unknown_start(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 3})
            state.request(BOARD, 1)
        self.runner.advance(threshold=0)
        with self.store.edit() as state:
            state.request(BRICK, 2)
            state.uncertain.append(_uncertain_item(BRICK, 2))
        self.scan.return_value = {BOARD: 1}
        with self.assertRaisesRegex(HomeReadError, "开工结果不明"):
            self.runner.run()
        result = self.store.read()
        self.assertFalse(result.running)
        self.assertEqual(result.uncertain_count("item", BRICK), 2)
        self.assertEqual([r.target for r in result.pending], [BRICK])
        self.assertEqual(self.started, [(BOARD, 1)])

    def test_unconfirmed_forge_does_not_discard_or_restart_confirmed_items(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 3})
            state.request(BOARD, 1)
            state.running.append(_running_item(BOARD, 1))
            req = state.request_equipment(CLOUD_RING, 1)
            req.status = "批次待核对"
            state.uncertain.append(
                UncertainBatch(
                    kind="equip",
                    target=CLOUD_RING,
                    recipe_id=EQUIPMENT_TARGETS_BY_ID[CLOUD_RING].candidates[0].recipe.recipe_id,
                    building=HomeBuilding.FORGE.value,
                    quantity=1,
                    request_ids=[req.id],
                )
            )
        self.scan.return_value = {BOARD: 1}
        with self.assertRaisesRegex(HomeReadError, "开工结果不明"):
            self.runner.run()
        result = self.store.read()
        self.assertFalse(result.running or result.item_requests)
        self.assertEqual(result.uncertain_count("equip", CLOUD_RING), 1)
        self.assertFalse(self.started)

    def test_unconfirmed_click_survives_restart_and_never_fakes_credit(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 9})
            state.request(BOARD, 3)

        def fail(job, *, before_start=None):
            assert before_start is not None
            before_start(job.quantity)
            return EnqueueResult(EnqueueStatus.BATCH_UNCONFIRMED)

        self.worker.enqueue.side_effect = fail
        with self.assertRaises(BatchUnconfirmed):
            self.runner.run()
        state = self.store.read()
        self.assertEqual(state.stock, {WOOD: 9})
        self.assertEqual(state.uncertain_count("item", BOARD), 3)
        self.scan.return_value = Counter({WOOD: 9})
        with self.assertRaises(HomeReadError):
            self.runner.run(refresh=True)
        self.worker.enqueue.assert_called_once()
        self.scan.return_value = Counter({BOARD: 3})
        self.runner.run(refresh=True)
        self.assertFalse(self.store.read().pending)
        self.worker.enqueue.assert_called_once()

    def test_busy_queue_without_gain_leaves_the_wave_resumable_without_a_new_start(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 9})
            state.request(BOARD, 3)
            state.request_equipment(CLOUD_RING, 1)
        self.worker.idle.return_value = False
        self.scan.return_value = Counter({WOOD: 9})
        self.assertFalse(self.runner.run())
        self.assertEqual(self.store.read().running_count("item", BOARD), 3)
        self.assertEqual(self.store.read().item_requests[0].done, 0)
        self.scan.return_value = {BOARD: 4}
        self.assertTrue(self.runner.run(include_equipment=False))
        self.assertFalse(self.store.read().item_requests or self.store.read().running)
        self.worker.enqueue.assert_called_once()

    def test_daily_summary_marks_unfinished_automatic_inventory_and_orders_as_failed(self):
        executor, app = Mock(), Mock(tr=str)
        daily = DailyTask(executor, app)
        order = HomeOrderTask(executor, app)
        inventory = HomeInventoryTask(executor, app)
        executor.onetime_tasks = [daily, order, inventory]
        keys = ["一键家园订单", "更新背包库存"]
        daily.config = {**dict.fromkeys(keys, True), "生成汇总文件": False}
        daily.ensure_main = Mock()
        daily.log_info = Mock()
        daily.screenshot = Mock()
        order.config = dict(order.default_config)
        inventory.config = dict(inventory.default_config)
        with self.store.edit() as state:
            state.snapshot({BOARD: 68})
            state.order({BOARD: 70}, kiln=False, followup=[Order(BOARD, 70)])
            state.running.append(_running_item(BOARD, 2))
        self.scan.return_value = {BOARD: 68}
        with (
            patch("src.tasks.onetime.home_order_task.home_terminal", self.terminal),
            patch("src.tasks.onetime.home_inventory_task.home_terminal", self.terminal),
            patch("src.tasks.onetime.home_order_task.OrderBoard") as board,
        ):
            daily.run()
            assert daily.daily_runner is not None
            summary = daily.daily_runner.final_summary["per_round"][0]
            self.assertEqual(summary["failed"], keys)
            self.assertFalse(summary["success"])
            self.assertEqual(self.store.read().running_count("item", BOARD), 2)
            self.assertEqual(inventory.completed_runs, 0)
            self.assertFalse(inventory.crafting)
            board.return_value.scan.assert_not_called()
            self.worker.enqueue.assert_not_called()

    def test_automatic_order_reports_failure_if_reserved_cards_are_still_short_of_materials(self):
        with self.store.edit() as state:
            state.snapshot({BOARD: 68})
            state.order({BOARD: 70}, kiln=False, followup=[Order(BOARD, 70)])
        self.scan.return_value = {BOARD: 68}
        with (
            patch("src.tasks.onetime.home_order_task.home_terminal", self.terminal),
            patch("src.tasks.onetime.home_order_task.OrderBoard") as board,
        ):
            self.assertIs(HomeOrderTask.run(self.task), False)
            board.return_value.scan.assert_not_called()
        self.assertEqual(self.store.read().deliver_after, 1)

    def test_inventory_reports_blocked_crafting_only_when_automatic_production_is_requested(self):
        with self.store.edit() as state:
            state.request(BOARD, 2)
        self.scan.return_value = {}
        task = HomeInventoryTask(Mock(), Mock(tr=str))
        with patch("src.tasks.onetime.home_inventory_task.home_terminal", self.terminal):
            task.config = {"自动开始制作": True}
            self.assertIs(task.run(), False)
            self.assertEqual(task.completed_runs, 0)
            task.config = {"自动开始制作": False}
            self.assertIs(task.run(), True)
            self.assertEqual(task.completed_runs, 1)
        self.assertEqual(self.store.read().pending[0].remaining, 2)
        self.worker.enqueue.assert_not_called()

    def test_failed_scan_preserves_last_good_counts(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 18})
        self.scan.side_effect = HomeReadError()
        with self.assertRaises(HomeReadError):
            self.runner.run(refresh=True)
        self.assertEqual(self.store.read().stock, {WOOD: 18})
        self.assertTrue(self.store.read().stale)

    def test_order_issues_only_required_amount_and_shares_baseline(self):
        self.task.config = {"自动开始制作并提交": False}
        board = Mock()
        board.scan.side_effect = [BoardScan([Order(BRICK, 70)], 0), BoardScan([], 1)]
        self.scan.side_effect = [Counter({BRICK: 69, STONE: 3}), Counter({BRICK: 70})]
        with (
            patch("src.tasks.onetime.home_order_task.claim_home") as initial,
            patch("src.tasks.onetime.home_order_task.OrderBoard", return_value=board),
            patch("src.tasks.onetime.home_order_task.home_terminal", self.terminal),
        ):
            HomeOrderTask.run(self.task)
        initial.assert_called_once_with(self.task)
        self.claim.assert_not_called()
        self.assertEqual(self.scan.call_count, 1)
        self.assertFalse(self.started)
        self.assertEqual(self.store.read().pending[0].quantity, 1)
        board.scan.assert_called_once_with(ordinary=False, on_submit=ANY)
        self.assertFalse(self.store.read().stale)
        self.assertEqual(self.store.read().delivery, {BRICK: 70})
        self.assertEqual(self.store.read().deliver_after, 0)

    def test_auto_order_crafts_deficit_and_counts_only_confirmed_deliveries(self):
        card = Order(BRICK, 70)
        with self.store.edit() as state:
            state.request_equipment(CLOUD_RING, 1)
        self.scan.side_effect = [{BRICK: 69, STONE: 3}, {BRICK: 70}]

        def scan(*, ordinary=False, on_submit=None, planned=None, on_delivery=None):
            if planned is None:
                assert on_submit is not None
                on_submit(2)
                return BoardScan([card, Order(BRICK, 900)], 2)
            self.assertEqual(planned, [card])
            self.assertEqual(self.store.read().deliver_after, 0)
            self.assertEqual(self.store.read().stock, {BRICK: 70})
            assert on_delivery is not None
            on_delivery(card)
            return BoardScan([], 1)

        with (
            patch("src.tasks.onetime.home_order_task.claim_home") as initial,
            patch("src.tasks.onetime.home_order_task.OrderBoard") as board,
            patch("src.tasks.onetime.home_order_task.home_terminal", self.terminal),
        ):
            board.return_value.scan.side_effect = scan
            HomeOrderTask.run(self.task)
        self.assertEqual(self.started, [(BRICK, 1)])
        initial.assert_called_once_with(self.task)
        self.claim.assert_called_once_with(self.task)
        self.assertEqual(self.scan.call_count, 2)
        self.assertEqual(board.return_value.scan.call_count, 2)
        self.task.info_set.assert_called_with("已提交订单", 3)
        state = self.store.read()
        self.assertFalse(state.delivery or state.item_requests or state.delivery_orders)
        self.assertTrue(state.stale)
        self.assertEqual([(r.target, r.quantity) for r in state.equip_requests], [(CLOUD_RING, 1)])

    def test_auto_order_leaves_unconfirmed_reservations_disarmed(self):
        card = Order(BRICK, 70)
        self.scan.return_value = {BRICK: 70}
        with (
            patch("src.tasks.onetime.home_order_task.claim_home"),
            patch("src.tasks.onetime.home_order_task.OrderBoard") as board,
            patch("src.tasks.onetime.home_order_task.home_terminal", self.terminal),
        ):
            board.return_value.scan.side_effect = [BoardScan([card], 0), BoardScan([], 0)]
            with self.assertRaises(ReviewRequired):
                HomeOrderTask.run(self.task)
        self.assertFalse(self.started)
        state = self.store.read()
        self.assertTrue(state.stale)
        self.assertEqual(state.deliver_after, 0)
        self.assertEqual(state.delivery_orders, [card])
        self.assertEqual(state.delivery, {BRICK: 70})

    def test_order_delivers_a_received_end_product_while_the_intermediate_is_still_scheduled(self):
        card = Order(CARVING, 3)
        with self.store.edit() as state:
            state.snapshot({CARVING: 2, WOOD: 15})
            state.order({CARVING: 3}, kiln=False, followup=[card])
        self.runner.advance(threshold=0)
        self.assertEqual(self.store.read().running_count("item", BOARD), 5)
        self.nav.ensure_list.reset_mock()
        self.scan.return_value = {CARVING: 3}

        def deliver(*, planned, on_delivery):
            self.assertEqual(planned, [card])
            ledger = self.store.read()
            self.assertFalse(ledger.running or ledger.pending or ledger.next_check)
            self.assertEqual(ledger.delta, {CARVING: 1, WOOD: -15})
            on_delivery(card)
            return BoardScan([], 1)

        with (
            patch("src.tasks.onetime.home_order_task.home_terminal", self.terminal),
            patch("src.tasks.onetime.home_order_task.OrderBoard") as board,
        ):
            board.return_value.scan.side_effect = deliver
            HomeOrderTask.run(self.task)
        self.scan.assert_called_once()
        self.nav.ensure_list.assert_not_called()
        board.return_value.scan.assert_called_once()
        self.assertEqual(self.started, [(BOARD, 3), (BOARD, 2)])
        self.assertFalse(self.store.read().unsettled)

    def test_order_resumes_multiple_buildings_and_delivers_only_reserved_cards(self):
        cards = [Order(CARVING, 1), Order(BRICK, 1), Order(BRICK, 1)]
        with self.store.edit() as state:
            state.snapshot({WOOD: 15, STONE: 6})
            state.order({CARVING: 1, BRICK: 2}, kiln=False, followup=cards)
            state.request_equipment(CLOUD_RING, 1)
            state.running = [
                _running_item(BOARD, 3, building="workbench", slot=0, now=state.updated),
                _running_item(BOARD, 2, building="workbench", slot=1, now=state.updated),
                _running_item(BRICK, 2, building="furnace", slot=0, now=state.updated),
            ]
            state.next_check = state.updated + 7200
        self.scan.side_effect = [{BOARD: 5, BRICK: 2}, {CARVING: 1, BRICK: 2}]

        def deliver(*, planned, on_delivery):
            self.assertEqual(planned, cards)
            self.assertEqual(self.store.read().deliver_after, 0)
            self.assertEqual(self.scan.call_count, 2)
            for card in planned:
                on_delivery(card)
            return BoardScan([], len(planned))

        with (
            patch("src.tasks.onetime.home_order_task.home_terminal", self.terminal),
            patch("src.tasks.onetime.home_order_task.claim_home") as premature,
            patch("src.tasks.onetime.home_order_task.OrderBoard") as board,
        ):
            board.return_value.scan.side_effect = deliver
            HomeOrderTask.run(self.task)
        premature.assert_not_called()
        board.return_value.scan.assert_called_once()
        self.assertEqual(self.started, [(CARVING, 1)])
        self.task.info_set.assert_called_with("已提交订单", 3)
        state = self.store.read()
        self.assertFalse(state.item_requests or state.running or state.delivery)
        self.assertEqual([(r.target, r.quantity) for r in state.equip_requests], [(CLOUD_RING, 1)])

    def test_order_restart_collects_before_using_a_previously_valid_snapshot(self):
        card = Order(BOARD, 70)
        with self.store.edit() as state:
            state.snapshot({WOOD: 6, BOARD: 68})
            state.order({BOARD: 70}, kiln=False, followup=[card])
        self.scan.return_value = {WOOD: 6, BOARD: 70}

        def deliver(*, planned, on_delivery):
            self.assertEqual(planned, [card])
            self.assertEqual(self.store.read().stock[BOARD], 70)
            on_delivery(card)
            return BoardScan([], 1)

        with (
            patch("src.tasks.onetime.home_order_task.home_terminal", self.terminal),
            patch("src.tasks.onetime.home_order_task.OrderBoard") as board,
        ):
            board.return_value.scan.side_effect = deliver
            HomeOrderTask.run(self.task)
        self.claim.assert_called_once_with(self.task)
        self.scan.assert_called_once()
        self.nav.ensure_list.assert_not_called()
        self.worker.enqueue.assert_not_called()
        board.return_value.scan.assert_called_once()
        self.assertFalse(self.store.read().unsettled)

    def test_replacement_after_inventory_loss_makes_the_full_absolute_order_deficit(self):
        card = Order(BOARD, 70)
        with self.store.edit() as state:
            state.snapshot({WOOD: 30, BOARD: 68})
            state.order({BOARD: 70}, kiln=False, followup=[card])
        self.scan.side_effect = [{BOARD: 67, WOOD: 24}, {BOARD: 69, WOOD: 15}, {BOARD: 70, WOOD: 15}]
        self.worker.idle.side_effect = [True, False]
        self.assertTrue(self.runner.advance().progressed)
        self.assertEqual(self.store.read().pending[0].remaining, 3)
        visit = self.runner.advance(should_yield=lambda: False)
        self.assertEqual(visit.remaining, 1)
        self.assertFalse(self.store.read().ready_to_deliver)
        self.assertTrue(self.runner.advance().progressed)
        self.assertEqual(self.started, [(BOARD, 2), (BOARD, 3)])
        self.assertTrue(self.store.read().ready_to_deliver)
        self.assertEqual(self.store.read().delivery_orders, [card])

    def test_failed_order_restart_scan_preserves_cards_without_spending_materials(self):
        card = Order(BOARD, 70)
        with self.store.edit() as state:
            state.snapshot({WOOD: 6, BOARD: 68})
            state.order({BOARD: 70}, kiln=False, followup=[card])
        self.scan.side_effect = HomeReadError("incomplete inventory")
        with (
            patch("src.tasks.onetime.home_order_task.home_terminal", self.terminal),
            patch("src.tasks.onetime.home_order_task.OrderBoard") as board,
            self.assertRaisesRegex(HomeReadError, "incomplete inventory"),
        ):
            HomeOrderTask.run(self.task)
        self.worker.enqueue.assert_not_called()
        board.return_value.scan.assert_not_called()
        state = self.store.read()
        self.assertTrue(state.stale)
        self.assertFalse(state.running or state.uncertain)
        self.assertEqual(state.delivery_orders, [card])
        self.assertEqual(state.deliver_after, 1)
        self.assertEqual(state.pending[0].remaining, 2)

    def test_surplus_wave_followed_by_restart_keeps_all_cards_and_only_starts_missing_products(self):
        ingot, brick, fine, rough, ornament = 353005, 351001, 313002, 313001, 1200019
        painting, stove, sculpture = 1200007, 1200016, 1200008
        cards = [
            Order(painting, 35),
            Order(stove, 21),
            Order(fine, 73),
            Order(ornament, 60),
            Order(ornament, 60),
            Order(sculpture, 38),
            Order(rough, 280),
            Order(sculpture, 38),
        ]
        targets = Counter()
        for card in cards:
            targets[card.item] += card.quantity
        with self.store.edit() as state:
            state.snapshot({brick: 17, rough: 15, ornament: 3, stove: 3})
            state.order(targets, kiln=False, followup=cards)
            state.running = [
                _running_item(ingot, 380),
                _running_item(brick, 73),
                _running_item(fine, 178),
                _running_item(rough, 265),
                _running_item(ornament, 117),
            ]
            state.mark_stale()
        stock = {ingot: 432, brick: 100, fine: 195, rough: 312, ornament: 131, stove: 3}
        self.scan.side_effect = [stock, stock | {painting: 1}, targets]
        self.assertTrue(self.runner.advance().progressed)
        after = self.store.read()
        self.assertFalse(after.running)
        self.assertEqual(after.stock, stock)
        self.assertEqual(after.delivery_orders, cards)
        self.assertEqual(after.deliver_after, 8)
        self.assertEqual(plan_state_execution(after).item_production, {painting: 35, stove: 18, sculpture: 76})

        def start(job, *, before_start=None):
            assert before_start is not None
            before_start(job.quantity)
            self.started.append((job.target, job.quantity))
            return EnqueueResult(
                EnqueueStatus.ENQUEUED,
                quantity=job.quantity,
                slot=0,
                eta_seconds=job.seconds_per_unit * job.quantity,
            )

        def deliver(*, planned, on_delivery):
            self.assertEqual(planned, cards)
            for card in planned:
                on_delivery(card)
            return BoardScan([], len(planned))

        self.worker.enqueue.side_effect = start
        with (
            patch("src.tasks.onetime.home_order_task.home_terminal", self.terminal),
            patch("src.tasks.onetime.home_order_task.claim_home") as collect,
            patch("src.tasks.onetime.home_order_task.OrderBoard") as board,
        ):
            board.return_value.scan.side_effect = deliver
            HomeOrderTask.run(self.task)
        collect.assert_not_called()
        board.return_value.scan.assert_called_once()
        self.assertCountEqual(self.started, [(painting, 34), (stove, 18), (sculpture, 76)])
        self.task.info_set.assert_called_with("已提交订单", 8)
        self.assertFalse(self.store.read().unsettled)

    def test_shortfall_keeps_reservations_and_never_enters_the_board_or_crafting(self):
        card = Order(BOARD, 2)
        with self.store.edit() as state:
            state.snapshot({WOOD: 6})
            state.order({BOARD: 2}, kiln=False, followup=[card])
            state.running.append(_running_item(BOARD, 2))
        before = self.store.read()
        self.scan.return_value = {BOARD: 1}
        with (
            patch("src.tasks.onetime.home_order_task.home_terminal", self.terminal),
            patch("src.tasks.onetime.home_order_task.OrderBoard") as board,
        ):
            for auto in (False, True):
                self.task.config = {"自动开始制作并提交": auto}
                HomeOrderTask.run(self.task)
                partial = self.store.read()
                self.assertEqual(partial.delivery, before.delivery)
                self.assertEqual(partial.wave_stock, before.stock)
                self.assertEqual(partial.stock, {BOARD: 1})
                self.assertEqual(partial.pending[0].remaining, 1)
                self.assertFalse(partial.ready_to_deliver)
            board.return_value.scan.assert_not_called()
        inventory = HomeInventoryTask(Mock(), Mock(tr=str))
        inventory.config = {"自动开始制作": False}
        with (
            patch("src.tasks.onetime.home_inventory_task.home_terminal", self.terminal),
            patch.object(self.runner, "run") as run,
        ):
            inventory.run()
            run.assert_not_called()
        self.assertEqual(inventory.completed_runs, 1)
        self.worker.enqueue.assert_not_called()

    def test_order_with_auto_off_finishes_only_existing_wave_before_reading_board(self):
        self.task.config = {"自动开始制作并提交": False}
        with self.store.edit() as state:
            state.snapshot({WOOD: 3})
            state.request(BOARD, 1)
        self.runner.advance(threshold=0)
        self.scan.return_value = {BOARD: 1, STONE: 3}

        def scan(**kwargs):
            self.assertFalse(self.store.read().unsettled)
            return BoardScan([Order(BRICK, 1)], 0)

        with (
            patch("src.tasks.onetime.home_order_task.home_terminal", self.terminal),
            patch("src.tasks.onetime.home_order_task.claim_home") as premature,
            patch("src.tasks.onetime.home_order_task.OrderBoard") as board,
        ):
            board.return_value.scan.side_effect = scan
            HomeOrderTask.run(self.task)
        premature.assert_not_called()
        self.assertEqual(self.started, [(BOARD, 1)])
        self.assertEqual(self.store.read().delivery, {BRICK: 1})

    def test_unknown_start_cannot_be_replaced_by_a_fresh_order_scan(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 3})
            state.request(BOARD, 1)
            state.uncertain.append(_uncertain_item(BOARD, 1))
        before = self.store.read()
        with (
            patch("src.tasks.onetime.home_order_task.home_terminal", self.terminal),
            patch("src.tasks.onetime.home_order_task.claim_home") as claim,
            patch("src.tasks.onetime.home_order_task.OrderBoard") as board,
            self.assertRaisesRegex(ReviewRequired, "开工结果不明"),
        ):
            HomeOrderTask.run(self.task)
        claim.assert_not_called()
        board.assert_not_called()
        self.assertEqual(self.store.read(), before)

    def test_empty_board_replaces_previous_production_request_before_start(self):
        self.scan.return_value = Counter({BRICK: 69, STONE: 3})
        self.runner.fulfil_orders([Order(BRICK, 70)], kiln=False, followup=True)
        self.assertEqual(self.store.read().pending[0].remaining, 1)
        self.runner.fulfil_orders([], kiln=False, followup=True)
        self.runner.run()
        self.assertFalse(self.store.read().unsettled)
        self.assertFalse(self.started)

    def test_followup_reserves_full_accepted_cards_including_existing_stock(self):
        self.scan.return_value = Counter({BRICK: 69, STONE: 3})
        accepted = Order(BRICK, 70)
        self.runner.fulfil_orders([accepted, Order(BRICK, 900)], kiln=False, followup=True)
        state = self.store.read()
        self.assertEqual(state.delivery_orders, [accepted])
        self.assertEqual(state.deliver_after, 1)
        self.assertEqual(state.delivery, {BRICK: 70})
        self.assertEqual(state.pending[0].quantity, 1)

    def test_reopen_confirmed_wave_does_not_reissue(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 3})
            state.request(BOARD, 1)
        visit = self.runner.advance(threshold=0)
        self.assertGreater(visit.check_at, 0)
        self.assertEqual(len(self.store.read().running), 1)
        self.scan.side_effect = [{}, {BOARD: 1}]
        again = self.runner.advance(should_yield=lambda: False)
        self.assertGreater(again.check_at, 0)
        self.assertEqual(again.remaining, 1)
        self.assertTrue(self.runner.advance(should_yield=lambda: False).progressed)
        self.assertFalse(self.store.read().unsettled)
        self.assertEqual(self.started, [(BOARD, 1)])

    def test_surplus_after_defer_pays_the_next_request_too(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 3})
            state.request(BOARD, 1)
        self.runner.advance(threshold=0)
        with self.store.edit() as state:
            state.request(BOARD, 2)
        self.scan.return_value = Counter({BOARD: 3})
        self.assertTrue(self.runner.advance(should_yield=lambda: False).progressed)
        state = self.store.read()
        self.assertFalse(state.unsettled or state.stale or state.next_check)
        self.assertEqual(state.stock, {BOARD: 3})
        self.assertEqual(self.started, [(BOARD, 1)])

    def test_revisit_ignores_future_eta_and_all_slot_quantities_when_stock_is_sufficient(self):
        with self.store.edit() as state:
            state.snapshot({BOARD: 10})
            state.request(BOARD, 2)
            state.running = [_running_item(BOARD, 900, building="workbench", slot=0, now=state.updated)]
            state.next_check = state.updated + 7200
        self.scan.return_value = {BOARD: 12}
        self.assertTrue(self.runner.advance(threshold=0, should_yield=lambda: True).progressed)
        self.nav.ensure_list.assert_not_called()
        self.task.sleep.assert_not_called()
        self.worker.enqueue.assert_not_called()
        self.claim.assert_called_once()
        self.scan.assert_called_once()
        self.assertFalse(self.store.read().unsettled)

    def test_parallel_outputs_are_credited_individually_before_the_next_visit(self):
        ingot, brick = 353005, 351001
        with self.store.edit() as state:
            state.snapshot({brick: 17})
            state.request(ingot, 380)
            state.request(brick, 73)
            state.running = [
                _running_item(ingot, 500, building="smeltery", slot=0, now=state.updated),
                _running_item(brick, 1, building="smeltery", slot=1, now=state.updated),
            ]
        self.scan.side_effect = [{ingot: 320, brick: 17}, {ingot: 380, brick: 35}, {ingot: 380, brick: 90}]
        self.assertEqual(self.runner.advance(should_yield=lambda: False).remaining, 133)
        self.assertEqual([req.done for req in self.store.read().pending], [320, 0])
        self.assertEqual(self.runner.advance(should_yield=lambda: False).remaining, 55)
        state = self.store.read()
        self.assertEqual([b.target for b in state.running], [brick])
        self.assertEqual([(r.target, r.done) for r in state.pending], [(brick, 18)])
        self.assertTrue(self.runner.advance().progressed)
        self.worker.enqueue.assert_not_called()
        self.nav.ensure_list.assert_not_called()
        self.assertEqual(self.scan.call_count, 3)
        self.assertEqual(self.store.read().delta, {ingot: 380, brick: 73})
        self.assertFalse(self.store.read().unsettled)

    def test_interrupted_collection_restarts_at_the_backpack_before_submitting_reserved_orders(self):
        card = Order(BRICK, 2)
        with self.store.edit() as state:
            state.snapshot({STONE: 6})
            state.order({BRICK: 2}, kiln=False, followup=[card])
        self.runner.advance(threshold=0)
        self.scan.side_effect = [InputFocusError(), {BRICK: 1}, {BRICK: 2}]
        with self.assertRaises(InputFocusError):
            self.runner.refresh()
        interrupted = self.store.read()
        self.assertTrue(interrupted.stale and interrupted.running)
        self.assertEqual(interrupted.running_count("item", BRICK), 2)
        self.nav.ensure_list.reset_mock()

        def deliver(*, planned, on_delivery):
            self.assertEqual(self.scan.call_count, 3)
            self.assertEqual(planned, [card])
            on_delivery(card)
            return BoardScan([], 1)

        with (
            patch("src.tasks.onetime.home_order_task.home_terminal", self.terminal),
            patch("src.tasks.onetime.home_order_task.OrderBoard") as board,
        ):
            board.return_value.scan.side_effect = deliver
            HomeOrderTask.run(self.task)
        self.nav.ensure_list.assert_not_called()
        board.return_value.scan.assert_called_once()
        self.assertEqual(self.started, [(BRICK, 2)])
        self.assertFalse(self.store.read().unsettled)

    def test_alternative_building_cannot_clear_a_missing_workbench_after_a_partial_refresh(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 12})
            state.request(BOARD, 2)
        visible = HomeBuilding.WORKBENCH
        self.nav.cards.side_effect = lambda b, frame: {(0, 0): Mock()} if b == visible else {}
        self.runner.advance(threshold=0)
        self.assertEqual(self.store.read().running[0].building, "workbench")
        self.scan.return_value = {WOOD: 6, BOARD: 1}
        self.assertEqual(len(self.runner.refresh().running), 1)

        visible = HomeBuilding.WORKSHOP
        for _ in range(2):
            visit = self.runner.advance(should_yield=lambda: False)
            self.assertEqual(visit.remaining, 1)
            self.assertEqual(self.store.read().running_count("item", BOARD), 2)
        self.assertEqual(self.started, [(BOARD, 2)])

        visible = HomeBuilding.WORKBENCH
        self.scan.side_effect = [{WOOD: 6, BOARD: 1}, {WOOD: 3, BOARD: 2}]
        self.assertTrue(self.runner.run())
        self.assertEqual(self.started, [(BOARD, 2), (BOARD, 1)])
        self.assertFalse(self.store.read().unsettled)

    def test_fewer_matching_buildings_block_replacement_but_not_receipt(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 12})
            state.request(BOARD, 2)
        self.nav.cards.return_value = {(0, 0): Mock(), (1, 0): Mock()}
        self.runner.advance(threshold=0)
        self.nav.cards.return_value = {(1, 0): Mock()}
        self.scan.side_effect = [{WOOD: 6}, {WOOD: 6, BOARD: 2}]
        self.assertEqual(self.runner.advance(should_yield=lambda: False).remaining, 2)
        self.assertTrue(self.runner.advance().progressed)
        self.assertEqual(self.started, [(BOARD, 2)])
        self.assertFalse(self.store.read().unsettled)
        self.assertFalse(self.store.read().running_buildings_required())

    def test_all_building_types_used_for_the_same_product_must_be_accounted_for(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 24})
            state.request(BOARD, 4)
        self.runner.advance(threshold=0)
        self.assertEqual({b.building for b in self.store.read().running}, {"workbench", "workshop"})
        self.scan.return_value = {WOOD: 12}
        for visible in (HomeBuilding.WORKBENCH, HomeBuilding.WORKSHOP):
            self.nav.cards.side_effect = lambda b, frame: {(0, 0): Mock()} if b == visible else {}
            self.assertEqual(self.runner.advance(should_yield=lambda: False).remaining, 4)
        self.assertEqual(self.started, [(BOARD, 3), (BOARD, 1)])

    def test_busy_or_ambiguous_workbenches_block_replacement_but_not_receipt(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 12})
            state.request(BOARD, 2)
        self.runner.advance(threshold=0)
        self.nav.cards.return_value = {(0, 0): Mock(), (1, 1): Mock()}
        self.worker.idle.side_effect = [True, False]
        self.scan.side_effect = [{BOARD: 1, WOOD: 6}, {BOARD: 2, WOOD: 6}]
        visit = self.runner.advance(should_yield=lambda: False)
        self.assertEqual(visit.remaining, 1)
        self.assertEqual(self.store.read().pending[0].done, 1)
        self.assertTrue(self.runner.advance().progressed)
        self.assertEqual(self.worker.idle.call_count, 2)
        self.assertEqual(self.started, [(BOARD, 2)])
        self.assertFalse(self.store.read().unsettled)

    def test_idle_queues_allow_replacement_with_zero_and_negative_gains(self):
        with self.store.edit() as state:
            state.snapshot({BOARD: 2, BRICK: 1, WOOD: 12, STONE: 6})
            state.request(BOARD, 2)
            state.request(BRICK, 1)
        self.runner.advance(threshold=0)
        self.scan.side_effect = [{BOARD: 2, WOOD: 6, STONE: 3}, {BOARD: 4, BRICK: 2}]
        self.assertTrue(self.runner.run())
        self.assertCountEqual(self.started[2:], [(BOARD, 2), (BRICK, 1)])
        self.assertFalse(self.store.read().unsettled)

    def test_idle_workbench_only_replans_the_current_shortfall(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 12, BOARD: 2})
            state.request(BOARD, 3)
            state.running.append(_running_item(BOARD, 100))
        self.worker.idle.return_value = True
        self.scan.side_effect = [{BOARD: 4, WOOD: 6}, {BOARD: 5, WOOD: 3}]
        self.assertTrue(self.runner.run())
        self.assertEqual(self.started, [(BOARD, 1)])
        self.assertFalse(self.store.read().unsettled)

    def test_queue_order_waits_only_for_an_actual_outstanding_request(self):
        with self.store.edit() as state:
            state.snapshot({})
            self.assertTrue(state.queue_order("x", BOARD, 1))
            self.assertFalse(state.queue_order("x", BOARD, 1))
            state.snapshot({BOARD: 1})
        with self.store.edit() as state:
            self.assertFalse(state.pending)
            self.assertTrue(state.queue_order("x", BOARD, 1))

    def test_empty_board_never_opens_inventory(self):
        with (
            patch("src.tasks.onetime.home_order_task.claim_home"),
            patch("src.tasks.onetime.home_order_task.OrderBoard") as board,
            patch("src.tasks.onetime.home_order_task.home_terminal", self.terminal),
        ):
            board.return_value.scan.return_value = BoardScan([], 0)
            HomeOrderTask.run(self.task)
        self.scan.assert_not_called()
        self.assertFalse(self.store.path.exists())

    def test_kiln_rechecks_actual_currency_before_consuming_anything(self):
        self.scan.return_value = Counter({303004: 9, 350006: 1})
        self.worker.particle_stock.return_value = 2
        self.assertEqual(self.runner.fulfil_orders([Order(353005, 1)], kiln=True), 0)
        self.worker.particle_stock.assert_called_once_with(ITEM_RECIPES[303007], 3)
        self.worker.enqueue.assert_not_called()
        self.claim.assert_not_called()

    def test_no_available_slots_do_not_trigger_another_scan(self):
        with self.store.edit() as state:
            state.snapshot({STONE: 3})
            state.request(BRICK, 1)
        self.worker.enqueue.side_effect = None
        self.worker.enqueue.return_value = EnqueueResult(EnqueueStatus.QUEUE_FULL)
        with self.assertRaises(HomeReadError):
            self.runner.run()
        self.scan.assert_not_called()
        self.assertEqual(self.store.read().pending[0].remaining, 1)

    def test_pure_equipment_verified_run_scans_only_required_tabs_and_completes(self):
        # CLOUD_RING (50045, equip slot 5): ingredients in tab 10 (702) and tab 33 (313011, 353002, 353007, 353012).
        ready = {313011: 10, 353002: 10, 702: 400, 353007: 32, 353012: 16}
        with self.store.edit() as state:
            state.request_equipment(CLOUD_RING, 2, verify_output=True)

        scans = [
            (ready, {CLOUD_RING: 15}),
            ({313011: 0, 353002: 0, 702: 0, 353007: 0, 353012: 0}, {CLOUD_RING: 17}),
        ]
        seen_tabs: list[set[tuple[str, int]]] = []

        def fake_tabs(tabs, equip_targets=()):
            seen_tabs.append(set(tabs))
            bag, eq = scans.pop(0)
            return Counter(bag), {t.item.item_id: eq.get(t.item.item_id, 0) for t in equip_targets}

        self.scan_tabs.side_effect = fake_tabs
        self.assertTrue(self.runner.run())
        self.assertEqual(len(seen_tabs), 2)
        # Never scanned all 5 regular tabs (only particles 10, materials 33, and equip slot 5).
        for tabs in seen_tabs:
            self.assertFalse(tabs >= REGULAR_TABS)
            self.assertEqual(tabs, {("bag", 10), ("bag", 33), ("equip", 5)})
        self.assertEqual(self.started, [(CLOUD_RING, 2)])
        after = self.store.read()
        self.assertEqual(after.equip_stock[CLOUD_RING], 17)
        self.assertEqual(after.equip_requests, [])

    def test_mixed_wave_dispatches_ordinary_item_and_forge_simultaneously_while_ordering_intermediates(self):
        # Wave 1: BOARD (Workbench) + CLOUD_RING intermediate 云棉布(313011) & 镜铁锭(353002) + ready SWORD?
        # Here BOARD uses WOOD and CLOUD_RING uses ready 云棉布/镜铁锭/particles/gems -> both run in wave 1!
        with self.store.edit() as state:
            state.snapshot({WOOD: 3, 313011: 5, 353002: 5, 702: 200, 353007: 16, 353012: 8})
            state.request(BOARD, 1, verify_output=True)
            req = state.request_equipment(CLOUD_RING, 1, verify_output=True)
            req.baseline = 5
            req.awaiting_baseline = False
            state.equip_stock[CLOUD_RING] = 5
            state.equip_updated[CLOUD_RING] = state.updated

        self.equip_scan_counts[CLOUD_RING] = 6
        self.scan.return_value = {BOARD: 1}
        self.assertTrue(self.runner.run())
        # Both BOARD and CLOUD_RING dispatched in the very same wave (only 1 verification scan afterward!).
        self.assertCountEqual(self.started, [(BOARD, 1), (CLOUD_RING, 1)])
        self.assertEqual(self.scan_tabs.call_count, 1)
        self.assertFalse(self.store.read().pending)

        # Now test intermediate dependency: raw 云棉/镜铁矿 -> wave 1 crafts intermediates, wave 2 forges CLOUD_RING.
        self.started.clear()
        self.scan_tabs.reset_mock()
        with self.store.edit() as state:
            state.snapshot({305902: 15, 303004: 15, 350006: 5, 702: 200, 353007: 16, 353012: 8})
            req = state.request_equipment(CLOUD_RING, 1, verify_output=True)
            req.baseline = 6
            req.awaiting_baseline = False
            state.equip_stock[CLOUD_RING] = 6
            state.equip_updated[CLOUD_RING] = state.updated

        wave_scans = [
            ({313011: 5, 353002: 5, 702: 200, 353007: 16, 353012: 8}, {CLOUD_RING: 6}),
            ({}, {CLOUD_RING: 7}),
        ]

        def fake_wave_tabs(tabs, equip_targets=()):
            bag, eq = wave_scans.pop(0)
            return Counter(bag), {t.item.item_id: eq.get(t.item.item_id, 0) for t in equip_targets}

        self.scan_tabs.side_effect = fake_wave_tabs
        self.assertTrue(self.runner.run())
        self.assertEqual(self.started[-1], (CLOUD_RING, 1))
        self.assertEqual(
            Counter({k: sum(q for i, q in self.started[:-1] if i == k) for k in (313011, 353002)}),
            Counter({313011: 5, 353002: 5}),
        )
        self.assertFalse(self.store.read().equip_requests)

    def test_unverified_item_fast_path_skips_backpack_and_respects_delivery_overlap(self):
        # 1. No delivery overlap -> zero backpack scans even on an empty/stale ledger; done on ENQUEUED.
        with self.store.edit() as state:
            state.request(BOARD, 3, verify_output=False)
        self.assertTrue(self.runner.run())
        self.claim.assert_not_called()
        self.scan.assert_not_called()
        self.scan_tabs.assert_not_called()
        self.assertEqual(self.started, [(BOARD, 3)])
        self.assertFalse(self.store.read().pending)
        self.assertFalse(self.store.read().running)

        # 2. Delivery overlaps WOOD (BOARD's ingredient): scans tab 33 and caps quantity to surplus above delivery.
        self.started.clear()
        with self.store.edit() as state:
            state.delivery = Counter({WOOD: 10})
            state.request(BOARD, 3, verify_output=False)
        # Stock has 16 WOOD -> 6 surplus -> at most 2 BOARD (not 3); after spending 6 WOOD, 10 remain (all reserved).
        self.scan.side_effect = [{WOOD: 16}, {WOOD: 10}]
        self.assertTrue(self.runner.run())
        self.assertEqual(self.scan_tabs.call_count, 2)
        for c in self.scan_tabs.call_args_list:
            self.assertEqual(set(c.args[0]), {("bag", 33)})
        self.assertEqual(self.started, [(BOARD, 2)])
        # 1 remaining blocked by delivery reservation.
        self.assertEqual(
            [(r.target, r.queued, r.done, r.remaining) for r in self.store.read().pending], [(BOARD, 2, 0, 1)]
        )

    def test_probabilistic_forge_wave_consuming_materials_feeds_watchdog_and_clears_when_exhausted(self):
        # Materials for 1 forge wave; RNG misses (equip count stays 5, materials drop to 0) and Forge goes idle.
        with self.store.edit() as state:
            state.snapshot({313011: 5, 353002: 5, 702: 200, 353007: 16, 353012: 8})
            req = state.request_equipment(CLOUD_RING, 1, verify_output=True)
            req.baseline = 5
            req.awaiting_baseline = False
            state.equip_stock[CLOUD_RING] = 5
            state.equip_updated[CLOUD_RING] = state.updated

        session = self.task.queue_context = Mock()
        self.equip_scan_counts[CLOUD_RING] = 5
        self.scan.return_value = {}  # All materials consumed, 0 target drops
        self.worker.idle.return_value = True
        self.assertTrue(self.runner.run())
        # Watchdog received real progress from material consumption on the completed wave.
        session.progress.assert_called_once()
        after = self.store.read()
        self.assertFalse(after.running)
        self.assertEqual(len(after.equip_requests), 1)
        self.assertEqual(after.equip_requests[0].status, "原材料不足")

    def test_locked_forge_candidate_downgrades_and_auto_crafts_fallback_intermediates(self):
        target_ring = EQUIPMENT_TARGETS_BY_ID[CLOUD_RING]
        cand0 = target_ring.candidates[0]
        # Candidate 0 is ready in stock, candidate 1 lacks 精鞣皮革(313002) but has raw 完整的兽皮(302002).
        with self.store.edit() as state:
            state.snapshot({313011: 5, 353002: 5, 302002: 15, 702: 400, 353007: 24, 353012: 12, 303018: 12})
            req = state.request_equipment(CLOUD_RING, 1, verify_output=True)
            req.baseline = 0
            req.awaiting_baseline = False
            state.equip_stock[CLOUD_RING] = 0
            state.equip_updated[CLOUD_RING] = state.updated

        def enqueue_locked_cand0(job, *, before_start=None):
            if job.kind == "equip" and job.recipe_key == cand0.recipe_key:
                return EnqueueResult(EnqueueStatus.RECIPE_LOCKED, detail="locked")
            return self._enqueue(job, before_start=before_start)

        self.worker.enqueue.side_effect = enqueue_locked_cand0
        scans = [
            ({313011: 5, 353002: 5, 313002: 5, 702: 400, 353007: 24, 353012: 12, 303018: 12}, {CLOUD_RING: 0}),
            ({}, {CLOUD_RING: 1}),
        ]

        def fake_tabs(tabs, equip_targets=()):
            bag, eq = scans.pop(0)
            return Counter(bag), {t.item.item_id: eq.get(t.item.item_id, 0) for t in equip_targets}

        self.scan_tabs.side_effect = fake_tabs
        self.assertTrue(self.runner.run())
        self.assertEqual(self.started[-1], (CLOUD_RING, 1))
        self.assertEqual(sum(q for k, q in self.started[:-1] if k == 313002), 5)
        self.assertEqual(self.store.read().equip_requests, [])

    def test_forge_multi_batch_dispatch_fills_remaining_slots_in_one_wave(self):
        gale_equip = 50137
        with self.store.edit() as state:
            state.apply_full_scan({313011: 20, 703: 1600, 353007: 96, 353002: 40, 353005: 30})
            state.delivery = Counter({353002: 20})
            req = state.request_equipment(gale_equip, 4, verify_output=True)
            req.baseline = 0
            req.awaiting_baseline = False
            state.equip_stock[gale_equip] = 0
            state.equip_updated[gale_equip] = state.updated

        occupied = 0
        seen_inputs: list[tuple[int, dict[int, int]]] = []

        def forge_enqueue(job, *, before_start=None):
            nonlocal occupied
            free = QUEUE_CAPACITY - occupied
            if free <= 0:
                return EnqueueResult(EnqueueStatus.QUEUE_FULL)
            qty = min(job.quantity, free)
            assert before_start is not None
            before_start(qty)
            slot = occupied
            occupied += qty
            seen_inputs.append((qty, dict(job.inputs)))
            return EnqueueResult(
                EnqueueStatus.ENQUEUED, quantity=qty, slot=slot, eta_seconds=job.seconds_per_unit * qty
            )

        self.worker.enqueue.side_effect = forge_enqueue
        self.runner.advance(threshold=0)
        self.assertEqual(len(seen_inputs), 2)
        self.assertEqual(seen_inputs[0][0], 3)
        self.assertIn(353005, seen_inputs[0][1])
        self.assertEqual(seen_inputs[1][0], 1)
        self.assertIn(353002, seen_inputs[1][1])
        self.assertEqual(occupied, 4)

    def test_unverified_multi_wave_forge_cooldown_preserved_and_pruned_without_orphans(self):
        with self.store.edit() as state:
            state.request_equipment(CLOUD_RING, 6, verify_output=False)

        now_box = [1000.0]
        with (
            patch("src.home.terminal.time.time", side_effect=lambda: now_box[0]),
            patch("src.home.scheduler.time.time", side_effect=lambda: now_box[0]),
        ):
            visit1 = self.runner.advance(threshold=0)
            after1 = self.store.read()
            self.assertEqual(
                [(r.target, r.queued, r.done, r.remaining) for r in after1.equip_requests],
                [(CLOUD_RING, 4, 0, 2)],
            )
            self.assertEqual(len(after1.running), 1)
            self.assertFalse(after1.running[0].verify_output)
            self.assertGreater(after1.next_check, now_box[0])
            self.assertEqual(visit1.check_at, after1.next_check)

            # Partial scan of an unrelated tab preserves unverified next_check instead of zeroing it.
            with self.store.edit() as st:
                st.apply_tab_scan({("bag", 31)}, bag_counts={}, now=now_box[0] + 10.0)
            self.assertEqual(self.store.read().next_check, after1.running[0].eta_at)

            # Advance past cooldown: claim_home runs without scanning backpack, then wave 2 finishes with zero orphans.
            now_box[0] = after1.running[0].eta_at + 1.0
            self.assertTrue(self.runner.run())
        self.claim.assert_called_once()
        self.scan_tabs.assert_not_called()
        final = self.store.read()
        self.assertEqual(final.equip_requests, [])
        self.assertEqual(final.running, [])
        self.assertEqual(final.next_check, 0.0)

    def test_recipe_not_found_does_not_persist_locked_recipes_and_skips_within_visit(self):
        # 50130 has only one candidate (searing_guard_4). A transient RECIPE_NOT_FOUND must NOT lock it across visits,
        # and duplicate same-recipe requests in one wave must not re-attempt the skipped recipe in the same dispatch.
        with self.store.edit() as state:
            state.request_equipment(50130, 1, verify_output=False)
            state.request_equipment(50130, 1, verify_output=False)

        self.worker.enqueue.side_effect = None
        self.worker.enqueue.return_value = EnqueueResult(EnqueueStatus.RECIPE_NOT_FOUND, detail="transient miss")
        with self.assertRaises(HomeReadError):
            self.runner.advance(threshold=0)
        self.assertEqual(self.worker.enqueue.call_count, 1)
        after = self.store.read()
        self.assertEqual(len(after.equip_requests), 2)
        self.assertTrue(
            all(r.locked_recipes == [] and r.status == STATUS_RECIPE_NOT_FOUND for r in after.equip_requests)
        )
        replan = plan_state_execution(after)
        self.assertEqual(replan.locked_request_ids, set())
        self.assertEqual(len(replan.jobs), 2)

        # Collapse back to one 50130 request for the mixed replan and next-visit recovery check.
        with self.store.edit() as state:
            state.requests = state.requests[:1]

        # Within a single visit where another job triggers a replan, 50130 is skipped rather than re-searched.
        with self.store.edit() as state:
            state.apply_full_scan({WOOD: 3})
            state.request(BOARD, 1, verify_output=True)
        forge_attempts = 0
        board_short_once = False

        def mixed_enqueue(job, *, before_start=None):
            nonlocal forge_attempts, board_short_once
            if job.target == 50130:
                forge_attempts += 1
                return EnqueueResult(EnqueueStatus.RECIPE_NOT_FOUND, detail="transient miss")
            if job.target == BOARD and not board_short_once:
                board_short_once = True
                return EnqueueResult(EnqueueStatus.INSUFFICIENT_MATERIALS, detail="stale wood")
            return self._enqueue(job, before_start=before_start)

        self.worker.enqueue.side_effect = mixed_enqueue
        self.scan.return_value = {WOOD: 3}
        visit = self.runner.advance(threshold=0)
        self.assertTrue(visit.progressed or visit.check_at)
        self.assertEqual(forge_attempts, 1)
        self.assertEqual(self.store.read().equip_requests[0].locked_recipes, [])

        # Next visit succeeds once recognition recovers.
        self.worker.enqueue.side_effect = self._enqueue
        with self.store.edit() as state:
            state.running.clear()
            state.requests = [r for r in state.requests if r.target == 50130]
        self.assertTrue(self.runner.run())
        self.assertEqual(self.store.read().equip_requests, [])

    def test_unverified_multi_building_cooldown_preserves_unexpired_batches_and_refills_due_building(self):
        # 1200020 (Workshop, limit 100, 40s/unit -> 4000s/slot) + 1400101 (Mill, limit 500, 3s/unit -> 1500s/slot).
        with self.store.edit() as state:
            state.request(1200020, 401, verify_output=False)
            state.request(1400101, 2001, verify_output=False)

        now_box = [1000.0]
        slots_used: Counter[HomeBuilding] = Counter()
        opened_buildings: list[HomeBuilding] = []

        def enqueue_limited(job, *, before_start=None):
            b = job.buildings[0]
            opened_buildings.append(b)
            if slots_used[b] >= QUEUE_CAPACITY:
                return EnqueueResult(EnqueueStatus.QUEUE_FULL)
            now_box[0] += 2.0
            qty = min(job.quantity, job.batch_limit or job.quantity)
            assert before_start is not None
            before_start(qty)
            slot = slots_used[b]
            slots_used[b] += 1
            self.started.append((job.target, qty))
            return EnqueueResult(
                EnqueueStatus.ENQUEUED,
                quantity=qty,
                slot=slot,
                eta_seconds=job.seconds_per_unit * qty,
            )

        self.worker.enqueue.side_effect = enqueue_limited
        with (
            patch("src.home.terminal.time.time", side_effect=lambda: now_box[0]),
            patch("src.home.scheduler.time.time", side_effect=lambda: now_box[0]),
        ):
            # Wave 1 fills 4 Workshop slots + 4 Mill slots; 1 remaining each.
            visit1 = self.runner.advance(threshold=0)
            after1 = self.store.read()
            self.assertEqual(len(after1.running), 8)
            mill_etas = [b.eta_at for b in after1.running if b.building == HomeBuilding.MILL.value]
            ws_etas = [b.eta_at for b in after1.running if b.building == HomeBuilding.WORKSHOP.value]
            self.assertEqual(visit1.check_at, min(mill_etas))

            # Advance until all Mill slots are due, while Workshop slots are still ~2500s away.
            now_box[0] = max(mill_etas) + 1.0
            slots_used[HomeBuilding.MILL] = 0
            visit2 = self.runner.advance(threshold=0)
            self.assertTrue(visit2.progressed)
            after2 = self.store.read()
            # Workshop's 4 unexpired cooldown batches remain intact; only Mill's expired batches were pruned.
            self.assertEqual(len(after2.running), 4)
            self.assertTrue(all(b.building == HomeBuilding.WORKSHOP.value for b in after2.running))
            self.assertEqual(after2.next_check, min(ws_etas))

            # Immediate next advance dispatches ONLY Mill's final 1 unit without revisiting cooling Workshop.
            opened_buildings.clear()
            visit3 = self.runner.advance(threshold=0)
            self.assertEqual(opened_buildings, [HomeBuilding.MILL])
            self.assertEqual(visit3.check_at, min(ws_etas))
            after3 = self.store.read()
            self.assertEqual([(r.target, r.queued, r.remaining) for r in after3.pending], [(1200020, 400, 1)])

            # Advance past Workshop expiry: clears Workshop batches and finishes 1200020's final 1 unit.
            now_box[0] = max(ws_etas) + 1.0
            slots_used[HomeBuilding.WORKSHOP] = 0
            self.assertTrue(self.runner.run())
        final = self.store.read()
        self.assertEqual(final.pending, [])
        self.assertEqual(final.running, [])
        self.assertEqual(final.next_check, 0.0)

    def test_mixed_wave_idle_forge_not_stalled_by_unreplannable_item(self):
        # Subcase 1: BOARD (WOOD=0) + CLOUD_RING, both Workbench and Forge idle -> clears both and replans forge.
        with self.store.edit() as state:
            state.apply_full_scan({WOOD: 3, 313011: 10, 353002: 10, 702: 400, 353007: 32, 353012: 16})
            state.request(BOARD, 1, verify_output=True)
            req = state.request_equipment(CLOUD_RING, 1, verify_output=True)
            req.baseline = 0
            req.awaiting_baseline = False
            state.equip_stock[CLOUD_RING] = 0
            state.equip_updated[CLOUD_RING] = state.updated

        self.runner.advance(threshold=0)
        self.assertEqual(len(self.store.read().running), 2)
        # BOARD still 0 with WOOD=0 (unreplannable), CLOUD_RING 0 drops with materials left for wave 2.
        self.scan.return_value = {313011: 5, 353002: 5, 702: 200, 353007: 16, 353012: 8}
        self.equip_scan_counts[CLOUD_RING] = 0
        self.worker.idle.return_value = True
        visit = self.runner.advance(should_yield=lambda: False)
        self.assertTrue(visit.progressed)
        self.assertEqual(self.store.read().running, [])

        # Subcase 2: Workbench still busy (idle=False) while Forge is idle (idle=True) -> waits for full wave.
        with self.store.edit() as state:
            state.apply_full_scan({WOOD: 3, 313011: 10, 353002: 10, 702: 400, 353007: 32, 353012: 16})
            state.equip_stock[CLOUD_RING] = 0
            state.equip_updated[CLOUD_RING] = state.updated
        self.runner.advance(threshold=0)
        self.assertEqual({b.kind for b in self.store.read().running}, {"item", "equip"})

        def open_by_building(building, *, location=None):
            w = Mock(spec=OrdinaryCrafter)
            w.idle.return_value = building == HomeBuilding.FORGE
            return w

        self.runner.buildings.open = Mock(side_effect=open_by_building)
        visit2 = self.runner.advance(should_yield=lambda: False)
        self.assertFalse(visit2.progressed)
        self.assertEqual({b.kind for b in self.store.read().running}, {"item", "equip"})

    def test_active_forge_running_batch_does_not_block_home_order_task(self):
        self.task.config = {"自动开始制作并提交": False}
        with self.store.edit() as state:
            state.apply_full_scan({313011: 5, 353002: 5, 702: 200, 353007: 16, 353012: 8})
            req = state.request_equipment(CLOUD_RING, 1, verify_output=True)
            req.baseline = 0
            req.awaiting_baseline = False
            state.equip_stock[CLOUD_RING] = 0
            state.equip_updated[CLOUD_RING] = state.updated
        self.runner.advance(threshold=0)
        self.assertEqual([b.kind for b in self.store.read().running], ["equip"])

        self.scan.return_value = Counter({STONE: 3})
        with (
            patch("src.tasks.onetime.home_order_task.home_terminal", self.terminal),
            patch("src.tasks.onetime.home_order_task.claim_home"),
            patch("src.tasks.onetime.home_order_task.OrderBoard") as board,
        ):
            board.return_value.scan.return_value = BoardScan([Order(BRICK, 1)], 0)
            self.assertTrue(HomeOrderTask.run(self.task))
        after = self.store.read()
        self.assertEqual(after.delivery, {BRICK: 1})
        self.assertEqual([b.kind for b in after.running], ["equip"])

        # Default auto=True also crafts and delivers the board order while preserving the active forge batch.
        self.task.config = {"自动开始制作并提交": True}
        self.scan.side_effect = [Counter({STONE: 3}), Counter({BRICK: 1})]
        submitted_cards: list[Order] = []

        def fake_board_scan(*, ordinary=False, on_submit=None, planned=None, on_delivery=None):
            if planned is None:
                return BoardScan([Order(BRICK, 1)], 0)
            for card in planned:
                submitted_cards.append(card)
                if on_delivery is not None:
                    on_delivery(card)
            return BoardScan([], len(planned))

        with (
            patch("src.tasks.onetime.home_order_task.home_terminal", self.terminal),
            patch("src.tasks.onetime.home_order_task.claim_home"),
            patch("src.tasks.onetime.home_order_task.OrderBoard") as board,
        ):
            board.return_value.scan.side_effect = fake_board_scan
            self.assertTrue(HomeOrderTask.run(self.task))
        self.assertEqual(submitted_cards, [Order(BRICK, 1)])
        final = self.store.read()
        self.assertEqual(final.delivery, Counter())
        self.assertEqual([b.kind for b in final.running], ["equip"])

    def test_order_restart_with_active_item_batch_rechecks_non_running_delivery_tab(self):
        # Delivery reserves tab-31 item (1000001) + tab-33 item (BRICK). BRICK is running; 1000001 was spent offline.
        card_31 = 1000001
        self.task.config = {"自动开始制作并提交": True}
        with self.store.edit() as state:
            state.apply_full_scan({card_31: 1, STONE: 3})
            state.order({card_31: 1, BRICK: 1}, kiln=False, followup=[Order(card_31, 1), Order(BRICK, 1)])
            req = next(r for r in state.item_requests if r.target == BRICK)
            state.running.append(_running_item(BRICK, 1, request_ids=[req.id]))

        # Scan includes tab 33 (running BRICK) and stale tab 31 (delivery card_31): BRICK arrives, card_31 is 0!
        seen_tabs: list[set[tuple[str, int]]] = []

        def fake_tabs(tabs, equip_targets=()):
            seen_tabs.append(set(tabs))
            return Counter({BRICK: 1}), {}

        self.scan_tabs.side_effect = fake_tabs
        with (
            patch("src.tasks.onetime.home_order_task.home_terminal", self.terminal),
            patch("src.tasks.onetime.home_order_task.OrderBoard") as board,
        ):
            self.assertFalse(HomeOrderTask.run(self.task))
        board.return_value.scan.assert_not_called()
        self.assertTrue(any(("bag", 31) in t for t in seen_tabs))
        # card_31=0 detected on tab 31 -> NOT falsely ready_to_deliver; re-issued board request for card_31!
        after = self.store.read()
        self.assertFalse(after.ready_to_deliver)
        self.assertEqual([(r.target, r.source) for r in after.item_requests], [(card_31, "board")])

    def test_fulfil_orders_kiln_partial_particles_rejected_and_fallback_passes_total_particles(self):
        # 353005 (空铁锭) x1 via kiln needs 39 particles total (303007 x3 + 303004 x9 + 303001 x27 = 39).
        self.scan.return_value = Counter({303000: 162, 350006: 2, 700: 10})
        self.assertEqual(self.runner.fulfil_orders([Order(353005, 1)], kiln=True), 0)
        self.worker.particle_stock.assert_not_called()

        # When tab 10 has 0 particles, fallback passes total plan.used[PARTICLES] (39), not single-job quantity.
        self.scan.return_value = Counter({303000: 162, 350006: 2})
        self.worker.particle_stock.return_value = 38
        self.assertEqual(self.runner.fulfil_orders([Order(353005, 1)], kiln=True), 0)
        self.assertEqual(self.worker.particle_stock.call_args.args[1], 39)

    def test_verified_insufficient_materials_refreshes_input_tabs_and_replans_once(self):
        with self.store.edit() as state:
            state.apply_full_scan({WOOD: 6})
            state.request(BOARD, 1, verify_output=True)

        self.worker.enqueue.side_effect = [
            EnqueueResult(EnqueueStatus.INSUFFICIENT_MATERIALS, detail="red"),
            EnqueueResult(EnqueueStatus.INSUFFICIENT_MATERIALS, detail="still red"),
        ]
        self.scan.return_value = Counter({WOOD: 6})
        visit = self.runner.advance()
        self.assertTrue(visit.blocked)
        self.assertEqual(self.scan_tabs.call_count, 1)
        self.assertEqual(self.worker.enqueue.call_count, 2)
        self.assertEqual(self.store.read().item_requests[0].status, "原材料不足")

    def test_targeting_occupied_raises_forge_error_and_sibling_slot_equip_co_scanned(self):
        # 1. TARGETING_SLOT_OCCUPIED maps to ForgeTargetingOccupiedError (subclass of HomeReadError).
        with self.store.edit() as state:
            state.request_equipment(CLOUD_RING, 1, verify_output=False)
        self.worker.enqueue.side_effect = None
        self.worker.enqueue.return_value = EnqueueResult(EnqueueStatus.TARGETING_SLOT_OCCUPIED)
        with self.assertRaises(ForgeTargetingOccupiedError):
            self.runner.advance()

        # 2. Scanning slot 5 for CLOUD_RING automatically co-scans sibling pending slot-5 equipment (50020).
        sibling = 50020
        with self.store.edit() as state:
            state.cancel_pending()
            state.apply_full_scan({313011: 5, 353002: 5, 702: 200, 353007: 16, 353012: 8})
            state.request_equipment(CLOUD_RING, 1, verify_output=True)
            state.request_equipment(sibling, 1, verify_output=True)
        seen_equip_ids: list[set[int]] = []

        def record_scan(tabs, equip_targets=()):
            seen_equip_ids.append({t.item.item_id for t in equip_targets})
            return Counter({313011: 5, 353002: 5, 702: 200, 353007: 16, 353012: 8}), {
                t.item.item_id: 2 for t in equip_targets
            }

        self.scan_tabs.side_effect = record_scan
        self.runner._verify_tabs(self.store.read(), {("equip", 5)}, equip_ids={CLOUD_RING})
        self.assertEqual(seen_equip_ids, [{CLOUD_RING, sibling}])
        self.assertEqual(self.store.read().equip_stock[sibling], 2)

        # 3. Direct job sharing raw inputs with a verified item or verified forge job in the same wave is deferred.
        v_job = _item_job(BOARD, 1, verify_output=True, inputs=((WOOD, 3),))
        d_job = _item_job(BOARD, 1, verify_output=False, inputs=())
        self.assertEqual(select_wave_jobs([v_job, d_job]), [v_job])

        forge_recipe = FORGING_RECIPES["blazing_flame_guard_3"]
        v_forge = PlannedJob(
            kind="equip",
            target=CLOUD_RING,
            recipe_id=forge_recipe.recipe_id,
            recipe_key="blazing_flame_guard_3",
            buildings=(HomeBuilding.FORGE,),
            quantity=1,
            inputs=((313011, 5), (353002, 5), (702, 200), (353007, 16)),
            slot_mode="unit",
            verify_output=True,
            request_ids=("f1",),
            seconds_per_unit=forge_recipe.seconds,
            batch_limit=4,
        )
        d_kiln = _item_job(303007, 1, verify_output=False, inputs=())
        self.assertEqual(select_wave_jobs([v_forge, d_kiln]), [v_forge])


class TerminalGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(["terminal-test", "-platform", "offscreen"])

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = TerminalStore(Path(temp.name) / "state.json")
        with self.store.edit() as state:
            state.snapshot({WOOD: 60})
        self.tab = HomeTerminalTab(self.store)
        self.tab.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        self.tab.resize(860, 630)
        self.tab.show()
        self.addCleanup(self.close_tab)
        self.app.processEvents()

    def close_tab(self):
        self.tab.close()
        self.tab.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def inventory_task(self):
        # Keep the real task-page launch and cancellation paths, without starting the game.
        with patch("ok.core.start_controller.Handler"):
            controller = StartController({}, Event())
        app = SimpleNamespace(tr=str, start_controller=controller)
        executor = Mock(current_task=None, current_job=None, exclusive_owner=None, pause_start=None, paused=False)
        executor.trigger_tasks = []
        executor.waiting_for_task.return_value = None
        task = HomeInventoryTask(executor, app)
        executor.onetime_tasks = [task, HomeProductionTask(executor, app)]
        executor.get_task_by_class.side_effect = {type(t): t for t in executor.onetime_tasks}.__getitem__
        self.executor = executor
        self.tab.executor = executor
        self.enterContext(patch.object(og, "app", app))
        self.enterContext(patch.object(og, "executor", executor))
        self.enterContext(patch.object(terminal_store, "path", self.store.path))
        return task, controller

    def queue_pending_task(self, controller):
        # A running trigger lets the controller enqueue without accessing a real device.
        self.executor.current_task = object()
        controller.handler.post.call_args.args[0]()

    def test_update_button_queues_registered_task_once_and_stops_pending_launch(self):
        task, controller = self.inventory_task()
        self.assertIn([HomeInventoryTask.__module__, HomeInventoryTask.__name__], config["onetime_tasks"])
        self.assertIn(task, visible_tasks(self.tab.executor)[0])
        self.assertEqual(task.name, self.tab.refresh.text())
        self.executor.device_manager.capture_method = None
        self.tab.refresh.click()
        self.tab._launch(True)
        self.tab._tick()
        self.assertTrue(controller.is_task_pending(task))
        self.assertEqual(self.tab.message.text(), task_status(task, self.tab.executor)[0])
        self.assertTrue(self.tab.stop.isVisible())
        self.assertFalse(self.tab.refresh.isVisible())
        controller.handler.post.assert_called_once()
        self.executor.submit.assert_not_called()
        self.tab.stop.click()
        self.assertFalse(controller.is_task_pending(task))
        self.assertIsNone(task.requested_terminal)
        self.tab._tick()
        self.assertTrue(self.tab.refresh.isVisible())
        self.assertFalse(self.tab.stop.isVisible())

    def test_terminal_refresh_overrides_the_switch_for_one_launch_only(self):
        task, controller = self.inventory_task()
        original = task.config = {"自动开始制作": True}
        self.tab.refresh.click()
        self.queue_pending_task(controller)
        seen = []

        def refresh(*_args, **_kwargs):
            seen.append(task.config["自动开始制作"])
            return TerminalState()

        with patch("src.home.scheduler.TerminalScheduler") as make_runner:
            runner = make_runner.return_value
            runner.refresh.side_effect = refresh
            task.run()
            make_runner.assert_called_once_with(task, self.store, session=None, issued=ANY)
            runner.run.assert_not_called()
            self.assertIs(task.config, original)
            task.run()
            runner.run.assert_called_once_with(refresh=False, include_equipment=True)
        self.assertEqual(seen, [False, True])
        self.assertEqual(original, {"自动开始制作": True})
        task.disable()

    def test_daily_does_not_consume_a_pending_terminal_refresh(self):
        task, controller = self.inventory_task()
        daily = DailyTask(self.executor, SimpleNamespace(tr=str))
        self.tab.refresh.click()
        self.assertTrue(controller.is_task_pending(task))
        with patch("src.home.scheduler.TerminalScheduler") as make_runner:
            make_runner.return_value.refresh.return_value = TerminalState()
            daily.home_inventory.run()
            make_runner.return_value.run.assert_called_once_with(refresh=False, include_equipment=True)
            self.assertEqual(task.completed_runs, 0)
            self.assertIs(task.requested_terminal, self.tab.terminal)
            self.queue_pending_task(controller)
            task.run()
            self.assertEqual(task.completed_runs, 1)
            self.assertEqual(make_runner.return_value.refresh.call_count, 2)
            self.assertEqual(make_runner.return_value.run.call_count, 1)
        task.disable()

    def test_task_page_update_is_visible_and_stoppable_in_terminal(self):
        task, controller = self.inventory_task()
        controller.start(task)
        self.queue_pending_task(controller)
        self.assertTrue(task.enabled)
        self.tab._tick()
        self.assertTrue(self.tab.stop.isVisible())
        self.assertEqual(self.tab.message.text(), task_status(task, self.tab.executor)[0])
        task.running = True
        self.tab._tick()
        self.assertEqual(self.tab.message.text(), "正在收集并扫描背包…")
        self.tab.stop.click()
        self.assertFalse(task.enabled)
        task.running = False
        self.tab._tick()
        self.assertTrue(self.tab.refresh.isVisible())

    def test_automatic_inventory_crafting_protects_request_cancel_until_stopped(self):
        task, controller = self.inventory_task()
        with self.store.edit() as state:
            req = state.request_equipment(CLOUD_RING, 1)
        controller.start(task)
        self.queue_pending_task(controller)
        task.running = True

        def forge(*_args, **_kwargs):
            self.tab._tick()
            self.assertEqual(self.tab.message.text(), "正在盘点并锻造目标装备…")
            with patch.object(Dialog, "exec") as show:
                self.tab._cancel_request(req.id)
                self.tab._cancel()
            show.assert_not_called()
            self.assertEqual(self.tab.message.text(), "请先停止正在运行的任务。")
            raise HomeReadError("stopped")

        with (
            patch("src.home.verifier.claim_home"),
            patch("src.home.verifier.HomeInventory.scan", return_value={}),
            patch.object(TerminalScheduler, "run", side_effect=forge),
            self.assertRaisesRegex(HomeReadError, "stopped"),
        ):
            task.run()
        self.assertFalse(task.crafting)
        self.assertEqual(task.completed_runs, 0)
        task.running = False
        task.disable()
        self.executor.current_task = None
        self.tab._tick()
        self.assertFalse(self.tab._task_active())
        with patch.object(Dialog, "exec", return_value=True):
            self.tab._cancel_request(req.id)
        self.assertEqual(self.store.read().equip_requests, [])

    def test_continue_uses_existing_stock_without_forcing_a_scan(self):
        _, controller = self.inventory_task()
        production = self.executor.onetime_tasks[1]
        with (
            patch.object(production, "ensure_main") as ensure,
            patch("src.home.verifier.claim_home") as collect,
        ):
            self.tab._launch(False)
            self.assertTrue(controller.is_task_pending(production))
            production.run()
            ensure.assert_called_once()
            collect.assert_not_called()
            with self.assertRaises(ValueError):
                production.run()
        self.tab.stop.click()
        self.assertFalse(controller.is_task_pending(production))
        self.executor.submit.assert_not_called()

    def test_registered_editor_grid_and_pinyin(self):
        self.assertIn(["src.gui.home_terminal_tab", "HomeTerminalTab"], config["custom_tabs"])
        self.assertIn("HomeProductionTask", [task[1] for task in config["onetime_tasks"]])
        self.assertEqual(self.tab.tabs.keys(), ["inventory", "equipment", "details", "rules"])
        self.assertEqual(
            [self.tab.tabs.item(k).text() for k in ("inventory", "equipment", "details", "rules")],
            ["道具", "装备", "制作详情", "请求管理"],
        )
        self.assertEqual(self.tab.refresh.variant, "secondary")
        self.assertEqual(self.tab.continue_button.variant, "primary")
        self.assertIs(self.tab.refresh.parentWidget(), self.tab.tabs)
        self.assertIs(self.tab.continue_button.parentWidget(), self.tab.tabs)
        self.assertIs(self.tab.stop.parentWidget(), self.tab.tabs)
        self.assertLess(self.tab.refresh.geometry().right(), self.tab.continue_button.geometry().left())
        self.assertLess(self.tab.tabs.geometry().bottom(), self.tab.search.mapTo(self.tab.view, QPoint(0, 0)).y())
        self.assertEqual(self.tab.names[MEATBALLS], "普通星临者素肉丸")
        self.assertEqual(self.tab._item_name(MEATBALLS), "普通星临者素肉丸  1★")
        self.assertEqual(self.tab.names[BOARD], "软木板")
        # Non-CJK locales without full prefixed entries fall back cleanly to the translated base name.
        en_widget = SimpleNamespace(tr=lambda s: {"派派粉": "Pie Flour"}.get(s, s))
        self.assertEqual(backpack_item_name(en_widget, 1400601), "Pie Flour")
        self.assertEqual(format_graded_name(backpack_item_name(en_widget, 1400601), 1), "Pie Flour  1★")
        jp_widget = SimpleNamespace(
            tr=lambda s: {"普通派派粉": "普通のペペパウダー", "派派粉": "ペペパウダー"}.get(s, s)
        )
        self.assertEqual(backpack_item_name(jp_widget, 1400601), "普通のペペパウダー")
        grid = self.tab.grid
        self.assertEqual(grid.filter_items("★", True), 0)
        grid.filter_items("", True)
        self.assertEqual(grid.count(), len(BACKPACK_ITEMS) + len(FOOD_PRIORITIES))
        self.assertGreaterEqual(grid.visualRect(grid.model().index(0, 0)).height(), 100)
        self.tab.search.setText("ruanmub")
        found = set(grid.visible_keys())
        self.assertIn(BOARD, found)
        self.assertNotIn(WOOD, found)

    def test_priority_entries_are_searchable_craftable_and_have_no_fake_stock(self):
        grid = self.tab.grid
        self.assertIn("优先高品质食材", self.tab.names[HIGH])
        self.assertIn("优先低品质食材", self.tab.names[LOW])
        self.assertEqual(grid.filter_items("星临者素肉丸", True, 1), 7)
        index = grid.index_for_key(HIGH)
        self.assertTrue(index.isValid())
        self.assertNotIn("★", index.data())
        self.assertEqual(grid.filter_items("星临者素肉丸", True, 2), 0)
        with patch.object(self.tab, "_choose_quantity") as choose:
            self.tab._choose(HIGH)
        choose.assert_called_once_with(HIGH, 1, False)
        with self.store.edit() as state:
            state.snapshot({MEATBALLS: 1, 9004204: 2})
            state.request(HIGH, 1)
            state.rules[HIGH] = Rule(4, 1)
        self.tab.tabs.set_current("details")
        self.tab._tick()
        self.assertEqual(self.tab.details.item(0, 1).text(), "3")
        self.tab.tabs.set_current("rules")
        self.assertEqual(self.tab.rules.item(0, 1).text(), "3")

    def test_terminal_preserves_tab_and_text_cursors(self):
        for key in ("inventory", "equipment", "details", "rules"):
            self.assertEqual(self.tab.tabs.item(key).cursor().shape(), Qt.CursorShape.PointingHandCursor)
        for widget in (
            self.tab.grid,
            self.tab.grid.viewport(),
            self.tab.equip_grid,
            self.tab.equip_grid.viewport(),
            self.tab.item_category,
            self.tab.item_building,
            self.tab.item_rarity,
            self.tab.equip_group,
            self.tab.equip_slot,
            self.tab.equip_rarity,
            self.tab.refresh,
        ):
            self.assertEqual(widget.cursor().shape(), Qt.CursorShape.ArrowCursor)
        self.assertEqual(self.tab.search.cursor().shape(), Qt.CursorShape.IBeamCursor)

    def test_only_unfinished_requests_remain_in_details(self):
        self.tab.tabs.set_current("details")
        with self.store.edit() as state:
            state.request(BOARD, 2)
            state.request(BOARD, 3)
            state.snapshot({BOARD: 3})
        self.tab._tick()
        self.assertEqual(self.tab.history.rowCount(), 1)
        self.assertEqual([self.tab.history.item(0, c).text() for c in range(2, 5)], ["3", "0", "1"])
        with self.store.edit() as state:
            state.snapshot({BOARD: 5})
        self.tab._tick()
        self.assertEqual(self.tab.history.rowCount(), 0)
        self.assertEqual(self.tab.details.rowCount(), 0)
        self.assertFalse(self.tab.continue_button.isEnabled())

    def test_confirmed_batch_can_continue_without_a_slot_or_an_inventory_prompt(self):
        self.tab.tabs.set_current("details")
        with self.store.edit() as state:
            state.running.append(_running_item(BOARD, 2))
        self.tab._tick()
        self.assertTrue(self.tab.continue_button.isEnabled())
        self.assertEqual(self.tab.continue_button.text(), "继续生产")
        self.assertIn("净增量", self.tab.caption.text())
        with self.store.edit() as state:
            state.running.clear()
            state.request(BOARD, 2)
            state.uncertain.append(_uncertain_item(BOARD, 2))
        self.tab._tick()
        self.assertTrue(self.tab.continue_button.isEnabled())
        self.assertIn("开工结果不明", self.tab.caption.text())

    def test_partial_delivery_shows_the_remaining_reservation_even_without_crafting_requests(self):
        card = Order(BOARD, 3)
        with self.store.edit() as state:
            state.snapshot({BOARD: 6})
            state.order({BOARD: 6}, kiln=False, followup=[card, card])
            state.confirm_delivery(card)
        self.tab.tabs.set_current("details")
        self.tab._tick()
        self.assertEqual(self.tab.history.rowCount(), 0)
        self.assertEqual(self.tab.details.rowCount(), 1)
        self.assertEqual(self.tab.details.item(0, 4).text(), "订单预留 3")
        self.assertIn("未全部确认交付", self.tab.caption.text())

    def test_single_page_confirmation_and_cancel(self):
        self.assertTrue(self.tab.grid.index_for_key(BOARD).isValid())
        opened = []

        def choose(dialog: Dialog) -> bool:
            opened.append(dialog.title_label.text())
            self.assertFalse(self.store.read().requests)
            self.assertEqual(dialog.ok_button.text(), "确认")
            self.assertEqual(dialog.cancel_button.text(), "取消")
            box = dialog.findChild(NumberBox)
            assert box is not None
            box_layout = box.layout()
            assert box_layout is not None
            box_layout.activate()
            self.assertEqual(box.minus_button.text(), "MIN")
            self.assertEqual(box.plus_button.text(), "MAX")
            self.assertGreaterEqual(box.minus_button.width(), box.minus_button.sizeHint().width())
            self.assertGreaterEqual(box.plus_button.width(), box.plus_button.sizeHint().width())
            self.assertEqual(box.minus_button.width(), box.plus_button.width())
            self.assertTrue(box.plus_button.isEnabled())
            table = dialog.findChild(Table)
            assert table is not None
            self.assertGreaterEqual(table.rowCount(), 2)
            first_cell = table.item(0, 0)
            assert first_cell is not None
            self.assertFalse(first_cell.icon().isNull())
            next(button for button in dialog.findChildren(Button) if button.text() == "+10").click()
            self.assertEqual(box.value(), 11)
            wood_row = next(
                r for r in range(table.rowCount()) if (cell := table.item(r, 0)) is not None and cell.data(KEY) == WOOD
            )
            used_cell = table.item(wood_row, 1)
            assert used_cell is not None
            self.assertEqual(used_cell.text(), "33")
            return True

        with (
            patch.object(Dialog, "exec", autospec=True, return_value=False),
            patch.object(self.tab, "_launch") as launch,
        ):
            self.tab._choose(BOARD)
            self.assertFalse(self.store.read().requests)
            launch.assert_not_called()
        with (
            patch.object(Dialog, "exec", autospec=True, side_effect=choose),
            patch.object(self.tab, "_ready", return_value=True),
            patch.object(self.tab, "_launch") as launch,
        ):
            self.tab._choose(BOARD)
            self.assertEqual(opened, ["道具制作"])
            self.assertEqual(self.store.read().pending[0].quantity, 11)
            launch.assert_not_called()
            # Stay on the current tab without jumping to details.
            self.assertEqual(self.tab.tabs.current_key(), "inventory")
            self.tab.tabs.set_current("details")
            self.assertEqual(self.tab.history.rowCount(), 1)

    def test_missing_inputs_and_stale_stock_allow_direct_confirmation(self):
        def accept_missing(dialog: Dialog) -> bool:
            self.assertTrue(dialog.ok_button.isEnabled())
            box = dialog.findChild(NumberBox)
            assert box is not None
            self.assertFalse(box.plus_button.isEnabled())
            table = dialog.findChild(Table)
            assert table is not None
            stone_row = next(
                r for r in range(table.rowCount()) if (cell := table.item(r, 0)) is not None and cell.data(KEY) == STONE
            )
            missing_cell = table.item(stone_row, 3)
            assert missing_cell is not None
            self.assertEqual(missing_cell.text(), "3")
            return True

        with (
            patch.object(Dialog, "exec", autospec=True, side_effect=accept_missing),
            patch.object(self.tab, "_launch") as launch,
        ):
            self.tab._choose(BRICK)
            launch.assert_not_called()
        self.assertEqual([(r.target, r.quantity) for r in self.store.read().pending], [(BRICK, 1)])

        # Stale inventory also submits directly without launching a scan, and marks awaiting_baseline.
        with self.store.edit() as state:
            state.mark_stale()
        self.tab._tick()
        with (
            patch.object(Dialog, "exec", autospec=True, return_value=True),
            patch.object(self.tab, "_launch") as launch,
        ):
            self.tab._choose_quantity(BOARD, 6, True)
            launch.assert_not_called()
        pending = self.store.read().pending
        self.assertEqual(
            [(r.target, r.quantity, r.kiln, r.awaiting_baseline) for r in pending[-1:]], [(BOARD, 6, True, True)]
        )

    def test_open_dialog_refreshes_max_and_table_when_stock_changes(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 6})
        self.tab._tick(force=True)

        def inspect_live(dialog: Dialog) -> bool:
            box = dialog.findChild(NumberBox)
            table = dialog.findChild(Table)
            assert box is not None and table is not None
            box.plus_button.click()
            self.assertEqual(box.value(), 2)

            # 1. Background tick while dialog is open updates MAX and recipe table live.
            with self.store.edit() as state:
                state.snapshot({WOOD: 15})
            self.tab._tick()
            self.assertTrue(box.plus_button.isEnabled())
            box.plus_button.click()
            self.assertEqual(box.value(), 5)
            wood_row = next(
                r for r in range(table.rowCount()) if (cell := table.item(r, 0)) is not None and cell.data(KEY) == WOOD
            )
            used_cell = table.item(wood_row, 1)
            assert used_cell is not None
            self.assertEqual(used_cell.text(), "15")

            # 2. Clicking MAX even before the next timer tick pulls latest store stock.
            with self.store.edit() as state:
                state.snapshot({WOOD: 21})
            box.minus_button.click()
            self.assertEqual(box.value(), 1)
            box.plus_button.click()
            self.assertEqual(box.value(), 7)
            return False

        with patch.object(Dialog, "exec", autospec=True, side_effect=inspect_live):
            self.tab._choose(BOARD)
        # Background inventory grid and dirty flags reflect the stock synced by MAX even after Cancel.
        wood_tip = self.tab.grid.index_for_key(WOOD).data(Qt.ItemDataRole.ToolTipRole)
        self.assertIsInstance(wood_tip, str)
        self.assertIn("21", wood_tip)
        self.assertTrue(self.tab._dirty["details"])
        self.tab._tick()
        self.assertIn("21", self.tab.grid.index_for_key(WOOD).data(Qt.ItemDataRole.ToolTipRole))

    def test_add_edit_disable_and_delete_rule(self):
        def create(dialog):
            dialog.findChild(QLineEdit).setText("ruanmub")
            fields = dialog.findChildren(NumberBox)
            fields[0].setValue(4)
            fields[1].setValue(32)
            return True

        with patch.object(Dialog, "exec", autospec=True, side_effect=create):
            self.tab._rule_dialog()
        self.assertEqual(self.store.read().rules, {BOARD: Rule(4, 32)})

        def disable(dialog):
            next(c for c in dialog.findChildren(QCheckBox) if c.text() == "启用").setChecked(False)
            return True

        with patch.object(Dialog, "exec", autospec=True, side_effect=disable):
            self.tab._rule_dialog(BOARD)
        self.assertFalse(self.store.read().rules[BOARD].enabled)

        def delete(dialog):
            dialog.choice = "delete"
            return False

        with patch.object(Dialog, "exec", autospec=True, side_effect=delete):
            self.tab._rule_dialog(BOARD)
        self.assertEqual(self.store.read().rules, {})

    def test_inventory_category_and_building_filters(self):
        self.assertFalse(hasattr(self.tab, "mode"))
        self.assertEqual(
            [self.tab.item_category.itemText(i) for i in range(self.tab.item_category.count())],
            ["全部分类", "收藏品", "养成材料", "素材", "药剂", "料理"],
        )
        self.assertEqual(self.tab.item_building.count(), 1 + len(TERMINAL_BUILDINGS))
        self.assertEqual(
            [self.tab.item_rarity.itemText(i) for i in range(self.tab.item_rarity.count())],
            ["全部稀有度", "白色", "绿色", "蓝色", "紫色", "金色"],
        )
        self.assertLess(self.tab.item_category.geometry().right(), self.tab.item_building.geometry().left())
        self.assertLess(self.tab.item_building.geometry().right(), self.tab.item_rarity.geometry().left())
        material_idx = self.tab.item_category.findText("素材")
        self.tab.item_category.setCurrentIndex(material_idx)
        materials = set(self.tab.grid.visible_keys())
        self.assertIn(WOOD, materials)
        self.assertIn(BOARD, materials)
        self.assertNotIn(MEATBALLS, materials)
        self.assertNotIn(HIGH, materials)

        dish_idx = self.tab.item_category.findText("料理")
        self.tab.item_category.setCurrentIndex(dish_idx)
        dishes = set(self.tab.grid.visible_keys())
        self.assertIn(MEATBALLS, dishes)
        self.assertIn(HIGH, dishes)
        self.assertNotIn(WOOD, dishes)
        self.assertNotIn(BOARD, dishes)

        self.tab.item_category.setCurrentIndex(0)
        bench_idx = self.tab.item_building.findText("工作台")
        self.tab.item_building.setCurrentIndex(bench_idx)
        bench_items = set(self.tab.grid.visible_keys())
        self.assertIn(BOARD, bench_items)
        self.assertNotIn(WOOD, bench_items)
        self.assertNotIn(MEATBALLS, bench_items)

        self.tab.item_building.setCurrentIndex(0)
        white_idx = self.tab.item_rarity.findData(0)
        self.tab.item_rarity.setCurrentIndex(white_idx)
        white_items = set(self.tab.grid.visible_keys())
        self.assertIn(WOOD, white_items)
        self.assertTrue(all(BACKPACK_ITEMS[output_ids(k)[0]].rarity == 0 for k in white_items))
        gold_idx = self.tab.item_rarity.findData(4)
        self.tab.item_rarity.setCurrentIndex(gold_idx)
        gold_items = set(self.tab.grid.visible_keys())
        self.assertNotIn(WOOD, gold_items)
        self.assertTrue(gold_items and all(BACKPACK_ITEMS[output_ids(k)[0]].rarity == 4 for k in gold_items))

    def test_equipment_tab_filters_and_pinyin(self):
        self.tab.tabs.set_current("equipment")
        self.app.processEvents()
        self.assertTrue(self.tab.refresh.isVisible())
        self.assertFalse(self.tab.item_category.isVisible())
        self.assertFalse(self.tab.item_building.isVisible())
        self.assertFalse(self.tab.item_rarity.isVisible())
        self.assertTrue(self.tab.search.isVisible())
        self.assertTrue(self.tab.equip_group.isVisible())
        self.assertTrue(self.tab.equip_slot.isVisible())
        self.assertTrue(self.tab.equip_rarity.isVisible())
        self.assertLess(self.tab.equip_group.geometry().right(), self.tab.equip_slot.geometry().left())
        self.assertLess(self.tab.equip_slot.geometry().right(), self.tab.equip_rarity.geometry().left())
        self.assertIn("装备", self.tab.search.placeholderText())

        egrid = self.tab.equip_grid
        self.assertEqual(egrid.count(), 132)
        self.assertFalse(item_icon(CLOUD_RING).isNull())

        # Independent filters (no slot -> set reset): select "陷阵勇志", switch slot to "手饰" (5) then "武器" (1)
        all_group_count = self.tab.equip_group.count()
        valor_idx = next(
            i for i in range(self.tab.equip_group.count()) if self.tab.equip_group.itemData(i) == "陷阵勇志"
        )
        self.tab.equip_group.setCurrentIndex(valor_idx)
        hand_idx = next(i for i in range(self.tab.equip_slot.count()) if self.tab.equip_slot.itemData(i) == 5)
        self.tab.equip_slot.setCurrentIndex(hand_idx)
        self.assertEqual(self.tab.equip_group.currentData(), "陷阵勇志")
        visible_hand = set(egrid.visible_keys())
        self.assertIn(CLOUD_RING, visible_hand)
        self.assertTrue(
            all(
                EQUIPMENT_TARGETS_BY_ID[k].slot == 5 and EQUIPMENT_TARGETS_BY_ID[k].group_name == "陷阵勇志"
                for k in visible_hand
            )
        )

        weapon_idx = next(i for i in range(self.tab.equip_slot.count()) if self.tab.equip_slot.itemData(i) == 1)
        self.tab.equip_slot.setCurrentIndex(weapon_idx)
        self.assertEqual(self.tab.equip_group.currentData(), "陷阵勇志")
        self.assertEqual(self.tab.equip_group.count(), all_group_count)
        self.assertEqual(egrid.count(), 0)
        self.tab.equip_group.setCurrentIndex(0)

        # Rarity filter on weapons: Gold (4) vs Blue (2)
        gold_idx = self.tab.equip_rarity.findData(4)
        self.tab.equip_rarity.setCurrentIndex(gold_idx)
        gold_weapons = set(egrid.visible_keys())
        self.assertIn(GOLD_BLADE, gold_weapons)
        self.assertNotIn(SWORD, gold_weapons)
        self.assertTrue(all(EQUIPMENT_TARGETS_BY_ID[k].rarity == 4 for k in gold_weapons))
        blue_idx = self.tab.equip_rarity.findData(2)
        self.tab.equip_rarity.setCurrentIndex(blue_idx)
        blue_weapons = set(egrid.visible_keys())
        self.assertIn(SWORD, blue_weapons)
        self.assertNotIn(GOLD_BLADE, blue_weapons)
        self.tab.equip_rarity.setCurrentIndex(0)

        # Reset slot to All and test pinyin initials for both item name ("yxy" -> 云霞涌) and set name ("wtzxg" -> 无套装效果)
        self.tab.equip_slot.setCurrentIndex(0)
        self.tab.search.setText("yxy")
        found_item = set(egrid.visible_keys())
        self.assertIn(CLOUD_RING, found_item)
        self.tab.search.setText("wtzxg")
        found_group = set(egrid.visible_keys())
        self.assertIn(GOLD_BLADE, found_group)
        self.assertTrue(all(EQUIPMENT_TARGETS_BY_ID[k].group_name == "无套装效果" for k in found_group))

    def test_account_change_cancels_open_dialog_and_preserves_new_owners_requests(self):
        def change_owner():
            with self.store.edit() as ledger:
                ledger.rebind("other")
                ledger.snapshot({WOOD: 60})
                ledger.request(BOARD, 2)
            self.tab._tick(force=True)
            return True

        with patch.object(Dialog, "exec", side_effect=change_owner):
            self.tab._choose_quantity(BOARD, 1, False)
        self.assertEqual([req.quantity for req in self.store.read().pending], [2])
        self.assertEqual(self.store.read().account, "other")

    def test_single_request_cancel_respects_active_production_and_rechecks_after_dialog(self):
        self.inventory_task()
        with self.store.edit() as state:
            req = state.request_equipment(CLOUD_RING, 2)
        self.tab.tabs.set_current("details")
        self.tab._tick(force=True)
        self.tab._track_update(self.executor.onetime_tasks[1])
        self.tab._page("details")
        cancel_cell = self.tab.history.cellWidget(0, 5)
        self.assertIsNotNone(cancel_cell)
        assert cancel_cell is not None
        cancel_btn = cancel_cell.findChild(Button)
        assert cancel_btn is not None
        self.assertFalse(cancel_btn.isEnabled())
        self.assertTrue(self.tab.cancel_button.isVisible())
        self.assertFalse(self.tab.cancel_button.isEnabled())
        with patch.object(Dialog, "exec") as show:
            self.tab._cancel_request(req.id)
        show.assert_not_called()
        self.assertEqual(self.tab.message.text(), "请先停止正在运行的任务。")
        self.tab._updating = None
        self.tab._page("details")
        self.assertTrue(cancel_btn.isEnabled())
        self.assertTrue(self.tab.cancel_button.isEnabled())

        def start_while_open():
            self.tab._track_update(self.executor.onetime_tasks[1])
            return True

        with patch.object(Dialog, "exec", side_effect=start_while_open):
            self.tab._cancel_request(req.id)
        self.assertEqual([r.id for r in self.store.read().equip_requests], [req.id])
        self.assertEqual(self.tab.message.text(), "请先停止正在运行的任务。")
        self.tab._updating = None
        self.tab._tick(force=True)

    def test_unknown_forge_click_requires_explicit_review_before_relaunch(self):
        _, controller = self.inventory_task()
        production = self.executor.onetime_tasks[1]
        with self.store.edit() as state:
            req = state.request_equipment(CLOUD_RING, 3)
            req.status = "批次待核对"
            req.baseline = 6
            req.awaiting_baseline = False
            req.done = 1
            state.equip_stock[CLOUD_RING] = 7
            state.uncertain.append(
                UncertainBatch(
                    kind="equip",
                    target=CLOUD_RING,
                    recipe_id=EQUIPMENT_TARGETS_BY_ID[CLOUD_RING].candidates[0].recipe.recipe_id,
                    building=HomeBuilding.FORGE.value,
                    quantity=2,
                    request_ids=[req.id],
                )
            )
        self.tab.tabs.set_current("details")
        self.tab._tick(force=True)
        detail_status = {
            self.tab.details.item(r, 0).data(KEY): self.tab.details.item(r, 4).text()
            for r in range(self.tab.details.rowCount())
        }
        self.assertEqual(detail_status[CLOUD_RING], "批次待核对")
        with patch.object(Dialog, "exec", return_value=False) as show:
            self.tab._launch(False)
            show.assert_called_once()
        self.assertFalse(controller.is_task_pending(production))
        self.assertEqual(self.store.read().uncertain_count("equip", CLOUD_RING), 2)
        with patch.object(Dialog, "exec", return_value=True):
            self.tab._launch(False)
        self.assertTrue(controller.is_task_pending(production))
        saved_state = self.store.read()
        self.assertFalse(saved_state.uncertain)
        saved = saved_state.equip_requests[0]
        self.assertEqual((saved.status, saved.baseline, saved.done), ("", 6, 1))
        self.tab._stop()

    def test_equipment_order_details_unified_display_and_single_cancel(self):
        self.tab.tabs.set_current("equipment")
        self.assertTrue(self.tab.equip_grid.index_for_key(CLOUD_RING).isValid())

        def place_order(dialog: Dialog) -> bool:
            self.assertEqual(dialog.ok_button.text(), "确认")
            self.assertEqual(dialog.cancel_button.text(), "取消")
            self.assertFalse(any(btn.text() == "删除" for btn in dialog.findChildren(Button)))
            self.assertFalse(any("织造图谱" in lbl.text() for lbl in dialog.findChildren(Label)))
            box = dialog.findChild(NumberBox)
            assert box is not None
            self.assertEqual(box.value(), 1)
            self.assertEqual(box.minus_button.text(), "MIN")
            self.assertEqual(box.plus_button.text(), "MAX")
            next(btn for btn in dialog.findChildren(Button) if btn.text() == "+5").click()
            self.assertEqual(box.value(), 6)
            recipe_table = dialog.findChild(Table)
            assert recipe_table is not None
            self.assertGreater(recipe_table.rowCount(), 0)
            first_cell = recipe_table.item(0, 0)
            assert first_cell is not None
            self.assertFalse(first_cell.icon().isNull())
            return True

        with patch.object(Dialog, "exec", autospec=True, side_effect=place_order):
            self.tab.equip_grid.item_activated.emit(CLOUD_RING)

        # Stay on equipment tab after confirm.
        self.assertEqual(self.tab.tabs.current_key(), "equipment")
        self.tab.tabs.set_current("details")
        self.assertEqual(self.tab.tabs.item("details").count_label.text(), "1")
        self.assertTrue(self.tab.continue_button.isEnabled())
        self.assertTrue(self.tab.cancel_button.isVisible())
        self.assertNotIn("双击", self.tab.caption.text())
        # Unified details table shows both equipment missing raw materials and the equipment target row.
        detail_rows = {
            self.tab.details.item(r, 0).data(KEY): [self.tab.details.item(r, c).text() for c in range(1, 5)]
            for r in range(self.tab.details.rowCount())
        }
        self.assertIn(CLOUD_RING, detail_rows)
        self.assertGreater(len(detail_rows), 1)
        self.assertEqual(detail_rows[CLOUD_RING][0], "—")
        self.assertEqual(detail_rows[CLOUD_RING][2], "6")
        self.assertEqual(self.tab.history.rowCount(), 1)
        self.assertEqual(self.tab.history.item(0, 1).text(), "手动")
        self.assertEqual([self.tab.history.item(0, c).text() for c in range(2, 5)], ["6", "0", "0"])

        # Simulate mid-run progress persisted to store
        with self.store.edit() as state:
            req = state.equip_requests[0]
            req.baseline = 15
            req.awaiting_baseline = False
            req.done = 2
            cand0 = EQUIPMENT_TARGETS_BY_ID[CLOUD_RING].candidates[0]
            req.recipe = cand0.recipe_key
            req.status = "制作中"
            state.running.append(
                RunningBatch(
                    kind="equip",
                    target=CLOUD_RING,
                    recipe_id=cand0.recipe.recipe_id,
                    building=HomeBuilding.FORGE.value,
                    slot=0,
                    quantity=3,
                    started_at=state.updated,
                    eta_at=state.updated + 180,
                    request_ids=[req.id],
                )
            )
            state.equip_stock[CLOUD_RING] = 17
        self.tab._tick()
        detail_rows = {
            self.tab.details.item(r, 0).data(KEY): [self.tab.details.item(r, c).text() for c in range(1, 5)]
            for r in range(self.tab.details.rowCount())
        }
        self.assertEqual(detail_rows[CLOUD_RING][0], "17")
        self.assertEqual(detail_rows[CLOUD_RING][1], "3")
        self.assertEqual(detail_rows[CLOUD_RING][2], "1")
        # Equipment status stays clean without recipe suffix.
        self.assertEqual(detail_rows[CLOUD_RING][3], "制作中")
        self.assertEqual([self.tab.history.item(0, c).text() for c in range(2, 5)], ["6", "0", "2"])

        # Double-clicking details or history does NOT open an edit dialog.
        with patch.object(Dialog, "exec") as show:
            self.tab.details.cellDoubleClicked.emit(0, 0)
            self.tab.history.cellDoubleClicked.emit(0, 0)
        show.assert_not_called()

        # Ordering the same equipment again appends a second request; details & card tooltip aggregate both.
        with patch.object(Dialog, "exec", return_value=True):
            self.tab.equip_grid.item_activated.emit(CLOUD_RING)
        self.assertEqual(len(self.store.read().equip_requests), 2)
        self.tab.tabs.set_current("equipment")
        idx = self.tab.equip_grid.index_for_key(CLOUD_RING)
        self.assertIn("2 / 7", idx.data(Qt.ItemDataRole.ToolTipRole))
        active_card = self.tab.equip_grid.row_data(CLOUD_RING)
        self.assertIsNotNone(active_card)
        self.assertEqual(active_card[2], "")
        self.assertEqual(active_card[4], "17")
        self.tab.tabs.set_current("details")
        self.assertEqual(self.tab.history.rowCount(), 2)
        detail_rows = {
            self.tab.details.item(r, 0).data(KEY): [self.tab.details.item(r, c).text() for c in range(1, 5)]
            for r in range(self.tab.details.rowCount())
        }
        self.assertEqual(detail_rows[CLOUD_RING][2], "2")

        # Inline per-row "取消" button cancels ONLY that single row (newest row is index 0: 0 / 1).
        prompts: list[str] = []

        def confirm_single(dialog: Dialog) -> bool:
            prompts.append(" ".join(lbl.text() for lbl in dialog.findChildren(Label)))
            return True

        row0_cell = self.tab.history.cellWidget(0, 5)
        self.assertIsNotNone(row0_cell)
        assert row0_cell is not None
        row0_cancel = row0_cell.findChild(Button)
        self.assertIsInstance(row0_cancel, Button)
        assert isinstance(row0_cancel, Button)
        self.app.processEvents()
        self.assertEqual(row0_cell.layout().alignment(), Qt.AlignmentFlag.AlignCenter)
        self.assertIs(self.tab.cancel_button.parentWidget(), self.tab.toolbar)
        self.assertEqual(self.tab.cancel_button.text(), "全部取消")
        self.assertEqual(self.tab.cancel_button._icon_source, "x")
        self.assertTrue(self.tab.cancel_button.isVisible())
        self.assertTrue(self.tab.cancel_button.isEnabled())
        with patch.object(Dialog, "exec", autospec=True, side_effect=confirm_single):
            row0_cancel.click()
        self.assertEqual(len(prompts), 1)
        self.assertIn("游戏内已开工的批次会继续生产", prompts[0])
        self.assertEqual(len(self.store.read().equip_requests), 1)
        self.assertEqual(self.store.read().equip_requests[0].quantity, 6)
        self.assertEqual(self.tab.history.rowCount(), 1)

        # Clearing pending requests via cancel_button removes remaining requests while keeping counted stock "17".
        with patch.object(Dialog, "exec", return_value=True):
            self.tab.cancel_button.click()
        self.assertEqual(self.store.read().equip_requests, [])
        self.assertEqual(self.tab.details.rowCount(), 0)
        self.assertFalse(self.tab.continue_button.isEnabled())
        self.assertTrue(self.tab.cancel_button.isVisible())
        self.assertFalse(self.tab.cancel_button.isEnabled())
        self.tab.tabs.set_current("equipment")
        updated_data = self.tab.equip_grid.row_data(CLOUD_RING)
        self.assertIsNotNone(updated_data)
        self.assertEqual(updated_data[0], 17)
        self.assertEqual(updated_data[2], "")
        self.assertEqual(updated_data[4], "17")

    def test_gui_board_row_inline_cancel_warns_and_clears_reservation(self):
        with self.store.edit() as state:
            state.snapshot({BOARD: 1})
            state.order({BOARD: 3}, kiln=False, followup=[Order(BOARD, 3)])
            state.request(CARVING, 1)
        self.tab.tabs.set_current("details")
        self.tab._tick(force=True)
        self.assertEqual(self.tab.history.rowCount(), 2)
        # Reversed display: row 0 = manual CARVING, row 1 = board BOARD.
        self.assertEqual(self.tab.history.item(0, 1).text(), "手动")
        self.assertEqual(self.tab.history.item(1, 1).text(), "家园订单")
        board_cell = self.tab.history.cellWidget(1, 5)
        assert board_cell is not None
        board_cancel = board_cell.findChild(Button)
        assert isinstance(board_cancel, Button)
        prompts: list[str] = []

        def confirm_board(dialog: Dialog) -> bool:
            prompts.append(" ".join(lbl.text() for lbl in dialog.findChildren(Label)))
            return True

        with patch.object(Dialog, "exec", autospec=True, side_effect=confirm_board):
            board_cancel.click()
        self.assertIn("家园订单预留", prompts[0])
        after = self.store.read()
        self.assertEqual([r.target for r in after.requests], [CARVING])
        self.assertEqual(after.delivery_orders, [])
        self.assertEqual(dict(after.delivery), {})

    def test_additive_equipment_max_accounts_for_existing_pending_request(self):
        # Existing request has 2 remaining (3/5 done); stock can forge 3 total -> additive MAX is 1.
        with self.store.edit() as state:
            state.snapshot({313011: 15, 353002: 15, 702: 600, 353007: 48, 353012: 24})
            req = state.request_equipment(CLOUD_RING, 5)
            req.baseline = 15
            req.awaiting_baseline = False
            req.done = 3
            state.equip_stock[CLOUD_RING] = 18
        self.tab._tick(force=True)

        def click_max(dialog: Dialog) -> bool:
            box = dialog.findChild(NumberBox)
            table = dialog.findChild(Table)
            assert box is not None and table is not None
            self.assertEqual(box.value(), 1)
            self.assertTrue(box.plus_button.isEnabled() or box.value() == 1)
            box.setValue(2)
            box.plus_button.click()
            self.assertEqual(box.value(), 1)
            for r in range(table.rowCount()):
                missing_cell = table.item(r, 3)
                assert missing_cell is not None
                self.assertEqual(missing_cell.text(), "—")
            return True

        with patch.object(Dialog, "exec", autospec=True, side_effect=click_max):
            self.tab._equip_dialog(CLOUD_RING)
        reqs = self.store.read().equip_requests
        self.assertEqual(len(reqs), 2)
        self.assertEqual((reqs[0].done, reqs[0].quantity, reqs[0].baseline), (3, 5, 15))
        self.assertEqual((reqs[1].done, reqs[1].quantity), (0, 1))

        # Now all 3 craftable units are already reserved (2 + 1) -> MAX is disabled (0 remaining).
        def verify_max_disabled(dialog: Dialog) -> bool:
            box = dialog.findChild(NumberBox)
            assert box is not None
            self.assertFalse(box.plus_button.isEnabled())
            return False

        with patch.object(Dialog, "exec", autospec=True, side_effect=verify_max_disabled):
            self.tab._equip_dialog(CLOUD_RING)

    def test_gui_details_no_false_shortfall_per_id_status_and_owned_cancel_lock(self):
        # 1. Two additive equipment requests (1 each) with stock for 2 crafts must not show red 缺少 rows.
        self.inventory_task()
        with self.store.edit() as state:
            state.snapshot({313011: 10, 353002: 10, 702: 400, 353007: 32})
            r1 = state.request_equipment(CLOUD_RING, 1)
            r1.queued = 4
            r2 = state.request_equipment(CLOUD_RING, 1)
            r2.status = "原材料不足"
            cand0 = EQUIPMENT_TARGETS_BY_ID[CLOUD_RING].candidates[0]
            state.running.append(
                RunningBatch(
                    kind="equip",
                    target=CLOUD_RING,
                    recipe_id=cand0.recipe.recipe_id,
                    building=HomeBuilding.FORGE.value,
                    slot=0,
                    quantity=1,
                    started_at=state.updated,
                    eta_at=state.updated + 180,
                    request_ids=[r1.id],
                )
            )
        self.tab.tabs.set_current("details")
        self.tab._tick(force=True)
        for row in range(self.tab.details.rowCount()):
            status_cell = self.tab.details.item(row, 4)
            assert status_cell is not None
            self.assertNotIn("缺少", status_cell.text())

        # 2. History table shows factual columns: 物品 | 来源 | 请求 | 已入队 | 已入包 | (取消).
        self.assertEqual(self.tab.history.columnCount(), 6)
        self.assertEqual(
            [self.tab.history.horizontalHeaderItem(c).text() for c in range(6)],
            ["物品", "来源", "请求", "已入队", "已入包", ""],
        )
        self.assertEqual(self.tab.history.rowCount(), 2)
        # Reversed order: row 0 = r2, row 1 = r1.
        self.assertEqual([self.tab.history.item(0, c).text() for c in range(2, 5)], ["1", "0", "0"])
        self.assertEqual([self.tab.history.item(1, c).text() for c in range(2, 5)], ["1", "4", "0"])

        # 3. When an owning queue task runs (owns_game=True) OR executor.current_job is active,
        # 全部取消 & inline cancel buttons stay visible but disable, then re-enable once cleared.
        owner = Mock(owns_game=True, enabled=True, running=True)
        self.executor.onetime_tasks.append(owner)
        self.tab._tick()
        self.assertTrue(self.tab.cancel_button.isVisible())
        self.assertFalse(self.tab.cancel_button.isEnabled())
        for row in range(self.tab.history.rowCount()):
            cell = self.tab.history.cellWidget(row, 5)
            assert cell is not None
            btn = cell.findChild(Button)
            assert btn is not None
            self.assertFalse(btn.isEnabled())
        owner.enabled = False
        owner.running = False
        self.tab._tick()
        self.assertTrue(self.tab.cancel_button.isVisible())
        self.assertTrue(self.tab.cancel_button.isEnabled())
        for row in range(self.tab.history.rowCount()):
            cell = self.tab.history.cellWidget(row, 5)
            assert cell is not None
            btn = cell.findChild(Button)
            assert btn is not None
            self.assertTrue(btn.isEnabled())

        self.executor.current_job = object()
        self.tab._tick()
        self.assertTrue(self.tab.cancel_button.isVisible())
        self.assertFalse(self.tab.cancel_button.isEnabled())
        for row in range(self.tab.history.rowCount()):
            cell = self.tab.history.cellWidget(row, 5)
            assert cell is not None
            btn = cell.findChild(Button)
            assert btn is not None
            self.assertFalse(btn.isEnabled())
        self.executor.current_job = None
        self.tab._tick()
        self.assertTrue(self.tab.cancel_button.isEnabled())
        for row in range(self.tab.history.rowCount()):
            cell = self.tab.history.cellWidget(row, 5)
            assert cell is not None
            btn = cell.findChild(Button)
            assert btn is not None
            self.assertTrue(btn.isEnabled())

        # 4. Rule dialog shows all 3 checkboxes in the same order as Super Queue: 核对产物 (checked+disabled) -> kiln -> enabled.
        def check_rule_checkbox_order(dialog: Dialog) -> bool:
            dialog.body.activate()
            checks = dialog.findChildren(QCheckBox)
            self.assertEqual([c.text() for c in checks], ["核对产物", "使用元素石炉转换", "启用"])
            self.assertTrue(checks[0].isChecked())
            self.assertFalse(checks[0].isEnabled())
            self.assertLess(checks[0].y(), checks[1].y())
            self.assertLess(checks[1].y(), checks[2].y())
            return False

        with patch.object(Dialog, "exec", autospec=True, side_effect=check_rule_checkbox_order):
            self.tab._rule_dialog()

    def test_order_dialogs_verify_output_checkbox_toggles_max_label_kiln_and_submission(self):
        # 1. Item dialog: WOOD=30 + BOARD=5 -> verified MAX=3 (expands BOARD), unverified MAX=1 (ready BOARD only).
        with self.store.edit() as state:
            state.snapshot({WOOD: 30, BOARD: 5})
        self.tab._tick(force=True)

        def toggle_item_dialog(dialog: Dialog) -> bool:
            box = dialog.findChild(NumberBox)
            table = dialog.findChild(Table)
            verify_box = next(c for c in dialog.findChildren(QCheckBox) if c.text() == "核对产物")
            kiln_box = next(c for c in dialog.findChildren(QCheckBox) if c.text() == "使用元素石炉转换")
            assert box is not None and table is not None
            self.assertTrue(verify_box.isChecked())
            self.assertFalse(kiln_box.isHidden())
            self.assertEqual(box.spin_box.accessibleName(), "制作数量")
            box.plus_button.click()
            self.assertEqual(box.value(), 3)

            # Uncheck "核对产物": label switches to "制作次数", kiln hides, MAX drops to ready-only (1).
            verify_box.setChecked(False)
            self.assertTrue(kiln_box.isHidden())
            self.assertEqual(box.spin_box.accessibleName(), "制作次数")
            box.plus_button.click()
            self.assertEqual(box.value(), 1)
            row_keys = {cell.data(KEY) for r in range(table.rowCount()) if (cell := table.item(r, 0)) is not None}
            self.assertNotIn(WOOD, row_keys)
            self.assertIn(BOARD, row_keys)
            return True

        with patch.object(Dialog, "exec", autospec=True, side_effect=toggle_item_dialog):
            self.tab._choose(CARVING)
        req = self.store.read().item_requests[0]
        self.assertEqual((req.target, req.quantity, req.verify_output, req.kiln), (CARVING, 1, False, False))
        self.tab.tabs.set_current("details")
        self.assertEqual([self.tab.history.item(0, c).text() for c in range(2, 5)], ["1", "0", "—"])

        # 2. Equipment dialog: raw materials only (0 ready intermediates) -> verified MAX=2, unverified MAX=0 (disabled).
        with self.store.edit() as state:
            state.cancel_pending()
            state.snapshot({305902: 30, 303004: 30, 350006: 10, 702: 450, 353007: 32, 353012: 16})
        self.tab._tick(force=True)

        def toggle_equip_dialog(dialog: Dialog) -> bool:
            box = dialog.findChild(NumberBox)
            verify_box = next(c for c in dialog.findChildren(QCheckBox) if c.text() == "核对产物")
            assert box is not None
            self.assertTrue(verify_box.isChecked())
            self.assertEqual(box.spin_box.accessibleName(), "制作数量")
            self.assertTrue(box.plus_button.isEnabled())
            box.plus_button.click()
            self.assertEqual(box.value(), 2)

            verify_box.setChecked(False)
            self.assertEqual(box.spin_box.accessibleName(), "制作次数")
            self.assertFalse(box.plus_button.isEnabled())
            box.setValue(3)
            return True

        with patch.object(Dialog, "exec", autospec=True, side_effect=toggle_equip_dialog):
            self.tab._equip_dialog(CLOUD_RING)
        eq = self.store.read().equip_requests[0]
        self.assertEqual((eq.kind, eq.target, eq.quantity, eq.verify_output), ("equip", CLOUD_RING, 3, False))

    def test_gui_review_uncertain_wording_and_unverified_queued_details(self):
        # 1. _review_uncertain shows distinct prompts for item, forge-only, and unverified uncertain batches.
        prompts: list[str] = []

        def capture_dialog(dialog: Dialog) -> bool:
            prompts.append(" ".join(lbl.text() for lbl in dialog.findChildren(Label)))
            return False

        cases = (
            (
                UncertainBatch("item", BOARD, TERMINAL_RECIPES[BOARD].recipe_id, HomeBuilding.WORKBENCH.value, 2),
                "生产槽",
                "锻造队列",
            ),
            (
                UncertainBatch(
                    "equip",
                    CLOUD_RING,
                    FORGING_RECIPES["blazing_flame_guard_3"].recipe_id,
                    HomeBuilding.FORGE.value,
                    1,
                ),
                "锻造队列",
                "未勾选「核对产物」",
            ),
            (
                UncertainBatch(
                    "item",
                    BOARD,
                    TERMINAL_RECIPES[BOARD].recipe_id,
                    HomeBuilding.WORKBENCH.value,
                    2,
                    verify_output=False,
                ),
                "未勾选「核对产物」",
                "锻造队列",
            ),
        )
        for entry, must_contain, must_exclude in cases:
            prompts.clear()
            with self.store.edit() as state:
                state.uncertain = [entry]
            self.tab._tick(force=True)
            with patch.object(Dialog, "exec", autospec=True, side_effect=capture_dialog):
                self.assertFalse(self.tab._review_uncertain())
            self.assertIn(must_contain, prompts[0])
            self.assertNotIn(must_exclude, prompts[0])

        # 2. Unverified cooldown running batches do not subtract from queued remaining, and direct short status surfaces.
        with self.store.edit() as state:
            state.uncertain.clear()
            req_item = state.request(BOARD, 120, verify_output=False)
            req_item.queued = 100
            state.running.append(
                RunningBatch(
                    kind="item",
                    target=BOARD,
                    recipe_id=TERMINAL_RECIPES[BOARD].recipe_id,
                    building=HomeBuilding.WORKBENCH.value,
                    slot=0,
                    quantity=100,
                    started_at=1.0,
                    eta_at=9999.0,
                    request_ids=[req_item.id],
                    verify_output=False,
                )
            )
            req_eq = state.request_equipment(CLOUD_RING, 6, verify_output=False)
            req_eq.queued = 4
            state.running.append(
                RunningBatch(
                    kind="equip",
                    target=CLOUD_RING,
                    recipe_id=FORGING_RECIPES["blazing_flame_guard_3"].recipe_id,
                    building=HomeBuilding.FORGE.value,
                    slot=0,
                    quantity=4,
                    started_at=1.0,
                    eta_at=9999.0,
                    request_ids=[req_eq.id],
                    verify_output=False,
                )
            )
            req_short = state.request(BRICK, 2, verify_output=False)
            req_short.status = "原材料不足"
        self.tab.tabs.set_current("details")
        self.tab._tick(force=True)
        rows = {
            self.tab.details.item(r, 0).data(KEY): [self.tab.details.item(r, c).text() for c in range(1, 5)]
            for r in range(self.tab.details.rowCount())
        }
        self.assertEqual(rows[BOARD][1:3], ["100", "20"])
        self.assertEqual(rows[CLOUD_RING][1:3], ["4", "2"])
        self.assertEqual(rows[BRICK][3], "原材料不足")

    def test_lazy_startup_and_per_tab_dirty_sync(self):
        fresh = HomeTerminalTab(self.store)
        fresh.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        try:
            self.assertFalse(fresh.grid.has_data)
            self.assertFalse(fresh.equip_grid.has_data)
            self.assertEqual(fresh.details.rowCount(), 0)
            self.assertEqual(fresh.rules.rowCount(), 0)
            fresh.resize(860, 630)
            fresh.show()
            self.app.processEvents()
            self.assertEqual(fresh.grid.count(), len(BACKPACK_ITEMS) + len(FOOD_PRIORITIES))
            self.assertFalse(fresh.equip_grid.has_data)
            fresh.tabs.set_current("equipment")
            self.assertEqual(fresh.equip_grid.count(), 132)
            with patch.object(fresh.grid, "populate") as repopulate:
                fresh.tabs.set_current("inventory")
                repopulate.assert_not_called()
        finally:
            fresh.close()
            fresh.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def test_virtual_model_updates_in_place_preserving_scroll_and_selection(self):
        grid = self.tab.grid
        sb = grid.verticalScrollBar()
        sb.setValue(480)
        self.app.processEvents()
        self.assertEqual(sb.value(), 480)
        visible_idx = grid.indexAt(QPoint(24, 24))
        self.assertTrue(visible_idx.isValid())
        selected_key = visible_idx.data(KEY)
        grid.setCurrentIndex(visible_idx)
        self.app.processEvents()
        scroll_before = sb.value()
        self.assertGreater(scroll_before, 0)
        resets = []
        changes = []
        grid.model().modelReset.connect(lambda: resets.append(1))
        grid.model().dataChanged.connect(lambda *_: changes.append(1))
        with self.store.edit() as state:
            state.snapshot({WOOD: 75})
        self.tab._tick()
        self.assertEqual(resets, [])
        self.assertEqual(len(changes), 1)
        self.assertEqual(sb.value(), scroll_before)
        self.assertEqual(grid.currentIndex().data(KEY), selected_key)
        self.assertEqual(grid.row_data(WOOD)[0], 75)

    def test_async_icon_store_deduplicates_paths_and_survives_widget_teardown(self):
        self.assertEqual(icon_path(MEATBALLS), icon_path(HIGH))
        self.assertEqual(icon_path(MEATBALLS), icon_path(LOW))
        self.assertIs(item_icon(MEATBALLS), item_icon(HIGH))
        store = icon_store()
        store.clear_cache()
        pm = QPixmap(self.tab.grid.viewport().size())
        self.tab.grid.viewport().render(pm)
        # First cold paint queues async decode without blocking to load all 229 files.
        self.assertLess(len(store._pixmaps), 10)
        import time

        deadline = time.monotonic() + 5.0
        while store.has_pending() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self.app.processEvents()
        self.assertIsNotNone(store.pixmap(icon_path(WOOD), 54))

        # Destroying a tab while icons are decoding must not raise or crash.
        store.clear_cache()
        ephemeral = HomeTerminalTab(self.store)
        ephemeral.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        ephemeral.resize(860, 630)
        ephemeral.show()
        self.app.processEvents()
        ephemeral.grid.viewport().render(QPixmap(ephemeral.grid.viewport().size()))
        ephemeral.close()
        ephemeral.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        deadline = time.monotonic() + 5.0
        while store.has_pending() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self.app.processEvents()

    def test_rule_dialog_model_combo_filters_and_avoids_full_icon_decode_on_popup(self):
        import time

        store = icon_store()
        store.clear_cache()

        def inspect_dialog(dialog: Dialog) -> bool:
            combo = dialog.findChild(SearchableChoiceBox)
            assert combo is not None
            self.assertTrue(combo.isEditable())
            edit = combo.lineEdit()
            assert edit is not None
            self.assertEqual(combo.count(), len(TERMINAL_RECIPES))
            combo_view = combo.view()
            self.assertIsInstance(combo_view, QListView)
            assert isinstance(combo_view, QListView)
            self.assertTrue(combo_view.uniformItemSizes())
            self.assertTrue(combo.popup_view().uniformItemSizes())
            combo.showPopup()
            self.app.processEvents()
            combo.hidePopup()
            # Only current selection + visible popup rows are queued, never all 424 icons.
            queued_total = len(store._pixmaps) + len(store._in_flight) + len(store._pending)
            self.assertLess(queued_total, 60)
            edit.setText("ruanmub")
            deadline = time.monotonic() + 5.0
            while store.has_pending() and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(0.01)
            self.app.processEvents()
            self.assertEqual(edit.text(), "ruanmub")
            self.assertEqual(combo.currentData(), BOARD)
            self.assertTrue(dialog.ok_button.isEnabled())
            combo._commit_popup_row(0)
            self.assertEqual(combo.currentData(), BOARD)
            self.assertEqual(combo.count(), len(TERMINAL_RECIPES))
            edit.setText("普通派派粉")
            self.assertEqual(combo.currentData(), 1400601)
            self.assertEqual(combo.currentData(Qt.ItemDataRole.DisplayRole), "普通派派粉  1★")
            self.assertEqual(combo.choice_model.item_at(combo.choice_model.find_key(1400601)).label, "普通派派粉")
            self.assertEqual(combo.choice_model.item_at(combo.choice_model.find_key(1400601)).grade, 1)
            edit.setText("★")
            self.assertEqual(combo.count(), 0)
            edit.setText("zzzz_nonexistent_item")
            self.assertEqual(combo.count(), 0)
            self.assertIsNone(combo.currentData())
            self.assertTrue(combo.isEnabled())
            self.assertFalse(dialog.ok_button.isEnabled())
            edit.setText("")
            self.assertIsNone(combo.currentData())
            self.assertFalse(dialog.ok_button.isEnabled())
            return False

        with patch.object(Dialog, "exec", autospec=True, side_effect=inspect_dialog):
            self.tab._rule_dialog()

    def test_searchable_choice_box_keyboard_focus_highlight_and_geometry(self):
        from PySide6.QtWidgets import QScrollArea, QVBoxLayout, QWidget

        from src.gui.home_item_grid import ChoiceItem

        scroll = QScrollArea()
        scroll.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
        container = QWidget()
        layout = QVBoxLayout(container)
        combo = SearchableChoiceBox(searchable=True, chinese=True, placeholder="搜索", empty_text="无匹配")
        rows = [
            ChoiceItem(
                key=f"k{i}",
                label=f"普通星临者素肉丸{i}" if i == 0 else f"优质星临者素肉丸{i}",
                norm_label=f"普通星临者素肉丸{i}" if i == 0 else f"优质星临者素肉丸{i}",
            )
            for i in range(12)
        ]
        combo.set_choices(rows, with_icons=False)
        combo.select_key("k1")
        layout.addWidget(combo)
        spacer = QWidget()
        spacer.setFixedHeight(800)
        layout.addWidget(spacer)
        scroll.setWidget(container)
        scroll.resize(400, 200)
        scroll.show()
        self.app.processEvents()
        self.addCleanup(scroll.close)

        edit = combo.lineEdit()
        assert edit is not None
        # 1. Preserve original committed highlight when still matching a non-empty query.
        edit.setText("星临者素肉丸")
        self.assertEqual(combo.currentData(), "k1")
        self.assertTrue(combo.is_popup_visible())

        # 2. Combo-level KeyPress (Down/Up/Enter/Esc) and FocusOut work via Qt's focus proxy.
        QCoreApplication.sendEvent(
            combo, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Down, Qt.KeyboardModifier.NoModifier)
        )
        self.assertEqual(combo.currentData(), "k2")
        QCoreApplication.sendEvent(
            combo, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Up, Qt.KeyboardModifier.NoModifier)
        )
        self.assertEqual(combo.currentData(), "k1")
        QCoreApplication.sendEvent(
            combo, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
        )
        self.assertFalse(combo.is_popup_visible())
        self.assertEqual(combo.currentData(), "k1")
        self.assertEqual(edit.text(), "优质星临者素肉丸1")

        # Typing + Enter on combo commits highlighted item.
        edit.setText("素肉丸3")
        self.assertTrue(combo.is_popup_visible())
        self.assertEqual(combo.currentData(), "k3")
        QCoreApplication.sendEvent(
            combo, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier)
        )
        self.assertFalse(combo.is_popup_visible())
        self.assertEqual(combo.currentData(), "k3")
        self.assertEqual(edit.text(), "优质星临者素肉丸3")

        # Typing + FocusOut on combo closes popup and commits highlighted match.
        edit.setText("素肉丸4")
        self.assertTrue(combo.is_popup_visible())
        QCoreApplication.sendEvent(combo, QFocusEvent(QEvent.Type.FocusOut, Qt.FocusReason.TabFocusReason))
        self.assertFalse(combo.is_popup_visible())
        self.assertEqual(combo.currentData(), "k4")
        self.assertEqual(edit.text(), "优质星临者素肉丸4")

        # 3. Scrolling an enclosing QScrollArea hides the open popup.
        combo.showPopup()
        self.assertTrue(combo.is_popup_visible())
        scroll.verticalScrollBar().setValue(40)
        self.assertFalse(combo.is_popup_visible())

        # 4. Constrained screen geometry shrinks popup to the larger side without overlapping anchor.
        fake_screen = SimpleNamespace(availableGeometry=lambda: QRect(0, 0, 800, 600))
        with (
            patch.object(combo, "screen", return_value=fake_screen),
            patch.object(combo, "mapToGlobal", return_value=QPoint(100, 300)),
            patch.object(combo, "height", return_value=32),
            patch.object(combo, "width", return_value=240),
        ):
            self.assertTrue(combo._search_popup.sync_content(combo))
            pop_geo = combo._search_popup.geometry()
            anchor_geo = QRect(100, 300, 240, 32)
            self.assertFalse(pop_geo.intersects(anchor_geo))
            self.assertTrue(QRect(0, 0, 800, 600).contains(pop_geo))


class ForgeCascadeAndLocaleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(["terminal-test", "-platform", "offscreen"])

    def test_cascading_dropdown_supports_two_three_and_four_levels(self):
        three_cfg: dict[str, object] = {"equip": "equip_50016"}
        three_editor = GroupedDropDownEditor(
            {"equip": "desc"},
            three_cfg,
            "equip",
            EQUIPMENT_OPTION_GROUPS,
            EQUIPMENT_OPTION_LABELS,
        )
        self.addCleanup(three_editor.deleteLater)
        self.assertEqual(three_editor.button.text(), "历战勇士之剑")
        root_menu = three_editor.button.menu()
        assert isinstance(root_menu, QMenu)
        slot_menus = {action.text(): action.menu() for action in root_menu.actions()}
        self.assertEqual(list(slot_menus), ["武器", "上装", "下装", "头饰", "手饰"])
        leaf_actions = []
        for slot_name, slot_menu in slot_menus.items():
            assert isinstance(slot_menu, QMenu)
            group_menus = {action.text(): action.menu() for action in slot_menu.actions()}
            self.assertEqual(list(group_menus), list(EQUIPMENT_OPTION_GROUPS[slot_name]))
            for group_menu in group_menus.values():
                assert isinstance(group_menu, QMenu)
                leaf_actions.extend(group_menu.actions())
        self.assertEqual(len(leaf_actions), 132)
        self.assertEqual([action.data() for action in leaf_actions], list(EQUIPMENT_TARGETS))

        handwear_menu = slot_menus["手饰"]
        assert isinstance(handwear_menu, QMenu)
        valor_menu = next(a.menu() for a in handwear_menu.actions() if a.text() == "陷阵勇志")
        assert isinstance(valor_menu, QMenu)
        cloud_action = next(a for a in valor_menu.actions() if a.text() == "云霞涌")
        cloud_action.trigger()
        self.assertEqual(three_cfg["equip"], "equip_50045")
        self.assertEqual(three_editor.button.text(), "云霞涌")

        two_cfg: dict[str, object] = {"recipe": "azure_thunder_guard_1"}
        two_editor = GroupedDropDownEditor(
            {"recipe": "desc"},
            two_cfg,
            "recipe",
            FORGING_OPTION_GROUPS,
            FORGING_OPTION_LABELS,
        )
        self.addCleanup(two_editor.deleteLater)
        two_menu = two_editor.button.menu()
        assert isinstance(two_menu, QMenu)
        gale_sub = next(a.menu() for a in two_menu.actions() if a.text() == "长风之护")
        assert isinstance(gale_sub, QMenu)
        gale_sub.actions()[0].trigger()
        self.assertEqual(two_cfg["recipe"], "gale_guard_4")
        self.assertEqual(two_editor.button.text(), "长风之护 IV")

        four_cfg: dict[str, object] = {"k": "v1"}
        four_editor = GroupedDropDownEditor(
            None,
            four_cfg,
            "k",
            {"L1": {"L2": {"L3": ["v1", "v2"]}}},
            {"v1": "选项一", "v2": "选项二"},
        )
        self.addCleanup(four_editor.deleteLater)
        four_menu = four_editor.button.menu()
        assert isinstance(four_menu, QMenu)
        l1 = four_menu.actions()[0].menu()
        assert isinstance(l1, QMenu)
        l2 = l1.actions()[0].menu()
        assert isinstance(l2, QMenu)
        l3 = l2.actions()[0].menu()
        assert isinstance(l3, QMenu)
        l3.actions()[1].trigger()
        self.assertEqual(four_cfg["k"], "v2")
        self.assertEqual(four_editor.button.text(), "选项二")

    def test_scheduler_notifies_super_queue_session_progress(self):
        member = Member("task", "dummy", stall_timeout=900)
        queue = Scheduler(State(Plan((member,), production=False)))
        run = queue.acquire(member.id, 10.0)
        clock = 0.0
        host = Mock(active_time=lambda: clock)
        session = MemberSession(host, queue, run)
        clock = 500.0
        session.check()
        self.assertEqual(run.idle, 500.0)
        task = HomeInventoryTask(Mock(), SimpleNamespace(tr=str))
        task.__dict__["queue_context"] = session
        TerminalScheduler(task)._notify_queue_progress()
        self.assertEqual(run.idle, 0.0)
        self.assertEqual(run.active, 500.0)

    def test_all_six_locales_translate_terminal_equipment_ui_slots_groups_statuses_and_132_items(self):
        second_level_groups = {group for sub in EQUIPMENT_OPTION_GROUPS.values() for group in sub}
        required_msgids = (
            {
                "道具",
                "装备",
                "全部分类",
                "全部建筑",
                "全部部位",
                "全部套装",
                "全部稀有度",
                "搜索装备、套装、全拼或首字母",
                "搜索装备或套装",
                "共 {count} 件装备",
                "没有匹配的装备",
                "制作时按目标部位自动盘点",
                "上次盘点",
                "上次盘点 {count}",
                "首选配方",
                "道具制作",
                "装备制作",
                "编辑装备请求",
                "核对产物",
                "不核对产物",
                "制作数量",
                "制作次数",
                "锻造定向槽非空，请清空后再试。",
                "请先在游戏中核对生产槽，再点击「制作」确认。",
                "上次开工未能确认入队。请核对游戏中的生产槽，确认后将收取并重新核对背包。",
                "上次开工未能确认入队。未勾选「核对产物」的请求确认后会直接继续下单，若游戏内已入队请先取消待办。",
                "优先使用同星食材，必要时精确混星。仅在预览星级符合要求时开工。",
                "已入包 {done} / {quantity}",
                "在开工盘点的起始件数基础上新增制作，新入包满设定件数即停，不消耗织造图谱。",
                "配方",
                "掉率",
                "微粒消耗",
                "装备锻造",
                "正在盘点并锻造目标装备…",
                "正在锻造目标装备…",
                "已停止。未完成的装备请求已保留。",
                "{status}，已保留装备请求。",
                "部分装备未能完成，已保留请求。",
                "部分请求原料不足或未解锁，已保留请求。",
                "背包相对开工前的净增量达到请求数量时，制作即完成。",
                "装备在开工盘点的起始件数基础上按新增入包件数核销。",
                "全部取消",
                "取消请求",
                "请求",
                "已入队",
                "已入包",
                "取消「{name}」？游戏内已开工的批次会继续生产。",
                "取消「{name}」？对应的家园订单预留也会一并清除，游戏内已开工的批次会继续生产。",
                "还没有制作请求。请在道具或装备页选择目标。",
                "锻造铺",
                "已完成",
                "制作中",
                "原材料不足",
                "该套装或难度尚未解锁",
                "未找到配方",
                "未找到建筑",
                "队列被占用",
                "批次待核对",
                "无法读取锻造铺界面",
            }
            | set(EQUIPMENT_SLOTS.values())
            | set(EQUIPMENT_RARITIES.values())
            | set(ITEM_RARITIES.values())
            | set(UNSET_EQUIPMENT_GROUPS.values())
            | {name for name, _ in ITEM_BAG_CATEGORIES}
            | {building.display_name for building in TERMINAL_BUILDINGS}
            | second_level_groups
            | set(FORGING_OPTION_LABELS.values())
            | set(EQUIPMENT_OPTION_LABELS.values())
        )
        ensure_mo_compiled()
        all_catalogs = load_catalogs()
        for locale, catalog in all_catalogs.items():
            with self.subTest(locale=locale):
                compiled = read_mo(mo_path_for(locale))
                missing = sorted(msgid for msgid in required_msgids if not catalog.get(msgid))
                self.assertEqual(missing, [], f"Missing or empty translations in {locale}: {missing[:5]}")
                self.assertEqual(catalog, compiled)

        ja_catalog = all_catalogs["ja_JP"]
        self.assertEqual(
            {slot: ja_catalog[slot] for slot in ("武器", "上装", "下装", "头饰", "手饰")},
            {
                "武器": "武器",
                "上装": "トップス",
                "下装": "ボトムス",
                "头饰": "ヘッドアクセサリー",
                "手饰": "腕飾り",
            },
        )
        self.assertEqual(
            {
                name: ja_catalog[name]
                for name in (
                    "长空协奏",
                    "星月齐音",
                    "藏锋破势",
                    "昂扬巡礼",
                    "行旅磨锋",
                    "陷阵勇志",
                    "摧锋",
                    "隙间锐影",
                    "愈伤的慈悲",
                    "复奏之章",
                )
            },
            {
                "长空协奏": "大空の調べ",
                "星月齐音": "星月の和音",
                "藏锋破势": "秘刃の破勢",
                "昂扬巡礼": "反復の楽章",
                "行旅磨锋": "旅路の錬磨",
                "陷阵勇志": "破陣の勇志",
                "摧锋": "鋒砕き",
                "隙间锐影": "隙をつく影",
                "愈伤的慈悲": "慈悲の光",
                "复奏之章": "反復の奏で",
            },
        )


class HomeTerminalFacadeAndCacheTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = TerminalStore(self.root / "terminal.json")
        self.terminal = HomeTerminal(self.store)

    def test_store_snapshot_cache_clones_rolls_back_and_detects_external_writes(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 10})
        v1, snap1 = self.store.read_snapshot()
        self.assertEqual(snap1.stock[WOOD], 10)
        with patch.object(self.store, "_parse_bytes", wraps=self.store._parse_bytes) as parse:
            v2, snap2 = self.store.read_snapshot()
            self.assertEqual(v1, v2)
            parse.assert_not_called()
            # Mutating a returned snapshot must never poison subsequent reads.
            snap2.stock[WOOD] = 999
            self.assertEqual(self.store.read().stock[WOOD], 10)

            # A failed edit transaction must roll back cleanly without bumping version or poisoning cache.
            with self.assertRaises(RuntimeError), self.store.edit() as broken:
                broken.stock[WOOD] = 777
                raise RuntimeError("abort")
            v3, snap3 = self.store.read_snapshot()
            self.assertEqual(v3, v1)
            self.assertEqual(snap3.stock[WOOD], 10)

            # Same-length external overwrite on disk must still invalidate the byte-exact cache.
            raw = self.store.path.read_text(encoding="utf-8")
            self.assertIn(f'"{WOOD}":10', raw)
            self.store.path.write_text(raw.replace(f'"{WOOD}":10', f'"{WOOD}":11', 1), encoding="utf-8")
            v4, snap4 = self.store.read_snapshot()
            self.assertGreater(v4, v3)
            self.assertEqual(snap4.stock[WOOD], 11)
            parse.assert_called_once()

        # Rebinding store.path invalidates the cached snapshot cleanly.
        self.store.path = self.root / "other.json"
        v5, snap5 = self.store.read_snapshot()
        self.assertGreater(v5, v4)
        self.assertEqual(snap5.stock, Counter())

    def test_home_terminal_lazy_plan_cache_isolates_copies_and_invalidates_on_write(self):
        from src.home import planning as home_planning

        with self.store.edit() as state:
            state.snapshot({WOOD: 12})
            state.request(BOARD, 1)

        with patch("src.home.home_terminal.plan_state_execution", wraps=plan_state_execution) as plan_fn:
            p1 = self.terminal.plan_execution(check_freshness=False)
            p1.jobs.clear()
            p2 = self.terminal.plan_execution(check_freshness=False)
            self.assertEqual(plan_fn.call_count, 1)
            self.assertEqual(p2.item_production, {BOARD: 1})

            self.terminal.add_request(BOARD, 2)
            p3 = self.terminal.plan_execution(check_freshness=False)
            self.assertEqual(plan_fn.call_count, 2)
            self.assertEqual(p3.item_production, {BOARD: 3})

        with patch(
            "src.home.home_terminal.available_state_stock",
            wraps=home_planning.available_state_stock,
        ) as avail_fn:
            self.assertEqual(self.terminal.max_craftable(BOARD), 1)
            self.assertFalse(self.terminal.preview(BOARD, 1).missing)
            self.assertTrue(self.terminal.preview(BOARD, 2).missing)
            self.assertEqual(avail_fn.call_count, 1)

    def test_home_terminal_cancel_preserves_shared_intermediate_and_session_is_ephemeral(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 12, 313011: 5, 353002: 5, 702: 200, 353007: 16})
            r1 = state.request(BOARD, 2)
            r2 = state.request(CARVING, 1)
            state.running.append(
                RunningBatch(
                    kind="item",
                    target=BOARD,
                    recipe_id=TERMINAL_RECIPES[BOARD].recipe_id,
                    building=HomeBuilding.WORKBENCH.value,
                    slot=0,
                    quantity=5,
                    started_at=1.0,
                    eta_at=100.0,
                    request_ids=[r1.id, r2.id],
                    verify_output=True,
                    verify_tabs=[("bag", 33)],
                )
            )
        self.assertTrue(self.terminal.cancel_request(r1.id))
        after = self.terminal.read()
        self.assertEqual(len(after.running), 1)
        self.assertEqual(after.running[0].request_ids, [r2.id])

        # HomeGameSession is injected per call and never retained on the long-lived HomeTerminal instance.
        task = Mock(config={}, tr=str)
        fake_buildings = Mock(spec=BuildingSession)
        fake_verifier = Mock()
        fake_verifier.scan_full_regular.return_value = SimpleNamespace(
            tabs=REGULAR_TABS,
            bag_counts=Counter({WOOD: 18}),
            equip_counts={},
            full_regular=True,
        )
        session = HomeGameSession(task, buildings=fake_buildings, verifier=fake_verifier)
        refreshed = self.terminal.refresh(task, session=session)
        self.assertEqual(refreshed.stock[WOOD], 18)
        fake_verifier.scan_full_regular.assert_called_once_with(claim=True)
        self.assertFalse(hasattr(self.terminal, "task"))
        self.assertFalse(hasattr(self.terminal, "session"))

    def test_stale_snapshot_cannot_regress_newer_plan_cache_version(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 12})
            state.request(BOARD, 1)
        v1, snap1 = self.store.read_snapshot()

        with self.store.edit() as state:
            state.request(BOARD, 2)
        v2, snap2 = self.store.read_snapshot()
        self.assertGreater(v2, v1)

        with patch("src.home.home_terminal.plan_state_execution", wraps=plan_state_execution) as plan_fn:
            p2 = self.terminal.plan_execution(snapshot=(v2, snap2), check_freshness=False)
            self.assertEqual(p2.item_production, {BOARD: 3})
            self.assertEqual(plan_fn.call_count, 1)

            # A late v1 query must return v1's plan without evicting v2's cache entry.
            p1 = self.terminal.plan_execution(snapshot=(v1, snap1), check_freshness=False)
            self.assertEqual(p1.item_production, {BOARD: 1})
            self.assertEqual(plan_fn.call_count, 2)

            p2_again = self.terminal.plan_execution(snapshot=(v2, snap2), check_freshness=False)
            self.assertEqual(p2_again.item_production, {BOARD: 3})
            self.assertEqual(plan_fn.call_count, 2)

    def test_missing_still_needed_raises_for_active_intermediate_batch(self):
        state = TerminalState()
        state.snapshot({WOOD: 12})
        req = state.request(CARVING, 1)
        state.running.append(
            RunningBatch(
                kind="item",
                target=BOARD,
                recipe_id=TERMINAL_RECIPES[BOARD].recipe_id,
                building=HomeBuilding.WORKBENCH.value,
                slot=0,
                quantity=5,
                started_at=1.0,
                eta_at=100.0,
                request_ids=[req.id],
                verify_output=True,
                verify_tabs=[("bag", 33)],
            )
        )
        with self.assertRaisesRegex(ValueError, "still_needed"):
            state.apply_tab_scan({("bag", 33)}, bag_counts={WOOD: 6, BOARD: 2})
        state.apply_tab_scan({("bag", 33)}, bag_counts={WOOD: 6, BOARD: 2}, still_needed=still_needed_verified)
        self.assertEqual(len(state.running), 1)

    def test_home_order_task_does_not_double_replenish_rule_across_refresh_and_fulfil_orders(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 60})
            state.rules[BOARD] = Rule(threshold=10, quantity=5)
            req = state.request(BOARD, 5, "rule")
            state.issued = [BOARD]
            state.running.append(_running_item(BOARD, 5))
            state.running[-1].request_ids = [req.id]

        # Wave 1 finishes with 7 boards (< threshold 10): refresh clears has_item_work and current.issued.
        # In the same HomeOrderTask run, fulfil_orders must NOT re-issue rule BOARD a second time.
        task = Mock(
            config={"自动开始制作并提交": False, "提交普通订单": False, "使用元素石炉转换": False},
            default_config={},
            current_account_id="",
            tr=str,
        )
        fake_verifier = Mock()
        fake_verifier.scan_full_regular.return_value = SimpleNamespace(
            tabs=REGULAR_TABS,
            bag_counts=Counter({WOOD: 60, BOARD: 7}),
            equip_counts={},
            full_regular=True,
        )
        fake_buildings = Mock(spec=BuildingSession)
        session = HomeGameSession(task, buildings=fake_buildings, verifier=fake_verifier)
        with (
            patch("src.tasks.onetime.home_order_task.home_terminal", self.terminal),
            patch("src.tasks.onetime.home_order_task.OrderBoard") as board,
            patch("src.home.scheduler.HomeGameSession", return_value=session),
        ):
            board.return_value.scan.return_value = BoardScan([Order(BOARD, 1)], 0)
            self.assertTrue(HomeOrderTask.run(task))
        after = self.store.read()
        self.assertEqual(after.item_requests, [])

    def test_production_task_disable_clears_requested_terminal_and_gui_dialog_isolates_account_snapshot(self):
        prod = HomeProductionTask(Mock(), SimpleNamespace(tr=str))
        prod.requested_terminal = self.terminal
        prod.disable()
        self.assertIsNone(prod.requested_terminal)

        with self.store.edit() as state:
            state.account = "acct_a"
            state.snapshot({WOOD: 12})
        app = QApplication.instance() or QApplication([])
        self.assertIsNotNone(app)
        tab = HomeTerminalTab(terminal=self.terminal)
        tab._tick(force=True)
        self.assertEqual(tab.state.account, "acct_a")
        self.assertIsNotNone(tab._state_version)

        # Simulate disk switching to acct_b while acct_a's snapshot is displayed in tab/dialog.
        with self.store.edit() as state:
            state.rebind("acct_b")
            state.snapshot({WOOD: 300})
        tab._sync_dialog_state("acct_a")
        self.assertEqual(tab.state.account, "acct_a")
        with patch.object(self.store, "read_snapshot", side_effect=AssertionError("unexpected disk read")):
            self.assertEqual(
                tab.terminal.max_craftable(
                    BOARD,
                    snapshot=tab._current_snapshot(),
                    kind="item",
                    verify_output=True,
                ),
                4,
            )
            tab._update_details()
        tab.deleteLater()

    def test_snapshot_accepts_plain_state_and_ledger_mutation_helpers(self):
        plain = TerminalState()
        plain.snapshot({WOOD: 9})
        plain.request(BOARD, 2)
        with patch.object(self.store, "read_snapshot", side_effect=AssertionError("unexpected disk read")):
            self.assertEqual(
                self.terminal.plan_execution(snapshot=plain, check_freshness=False).item_production, {BOARD: 2}
            )
            self.assertEqual(self.terminal.max_craftable(BOARD, snapshot=plain), 1)
            self.assertFalse(self.terminal.preview(BOARD, 1, snapshot=plain).missing)

        req_item = plain.requests[0]
        req_equip = plain.request_equipment(CLOUD_RING, 1)
        plain.mark_recipe_locked(req_equip.id, "blazing_flame_guard_3")
        self.assertEqual(req_equip.locked_recipes, ["blazing_flame_guard_3"])
        self.assertEqual(req_equip.status, STATUS_RECIPE_LOCKED)
        plain.mark_requests_status({req_item.id}, STATUS_INSUFFICIENT_MATERIALS)
        self.assertEqual(req_item.status, STATUS_INSUFFICIENT_MATERIALS)

        item_batch = _running_item(BOARD, 2, verify_output=False, request_ids=[req_item.id])
        item_batch.eta_at = 50.0
        forge_batch = RunningBatch(
            kind="equip",
            target=CLOUD_RING,
            recipe_id=FORGING_RECIPES["blazing_flame_guard_3"].recipe_id,
            building=HomeBuilding.FORGE.value,
            slot=0,
            quantity=1,
            started_at=1.0,
            eta_at=120.0,
            visible_buildings=1,
            request_ids=[req_equip.id],
            verify_output=True,
        )
        req_item.status = STATUS_CRAFTING
        req_equip.status = STATUS_CRAFTING
        plain.running = [item_batch, forge_batch]
        plain.wave_stock = Counter({WOOD: 9})
        self.assertEqual(plain.running_buildings_required(include_equipment=False), {HomeBuilding.WORKBENCH: 1})
        self.assertEqual(
            plain.running_buildings_required(include_equipment=True),
            {HomeBuilding.WORKBENCH: 1, HomeBuilding.FORGE: 1},
        )
        plain.clear_expired_unverified(now=60.0)
        self.assertEqual(plain.running, [forge_batch])
        self.assertEqual(req_item.status, "")
        self.assertEqual(req_equip.status, STATUS_CRAFTING)
        self.assertEqual(plain.next_check, 120.0)
        plain.clear_running_wave(now=60.0)
        self.assertEqual(plain.running, [])
        self.assertEqual(req_equip.status, "")
        self.assertIsNone(plain.wave_stock)
        self.assertEqual(plain.next_check, 0.0)

    def test_unverified_partial_delivery_overlap_reserves_non_overlapping_stock_for_items_and_equipment(self):
        # Equipment: CLOUD_RING uses 313011x5, 353002x5, 702x200, 353007x16 (with 353012 as alt option).
        # Delivery overlaps only 353002; extra MAX must also reserve non-overlapping 313011, 702, 353007.
        with self.store.edit() as state:
            state.snapshot({313011: 5, 353002: 15, 702: 200, 353007: 16, 353012: 8})
            state.delivery = Counter({353002: 5})
            state.request_equipment(CLOUD_RING, 1, verify_output=False)
        self.assertEqual(self.terminal.max_craftable(CLOUD_RING, kind="equip", verify_output=False), 0)
        self.assertTrue(self.terminal.preview(CLOUD_RING, 1, kind="equip", verify_output=False).missing)

        # Dispatch must still require freshness ONLY on the delivery-overlapping tab (353002's tab).
        overlap_only = TerminalState(
            stock=Counter({353002: 15}),
            tab_updated={("bag", 33): 100.0},
            delivery=Counter({353002: 5}),
        )
        overlap_only.request_equipment(CLOUD_RING, 1, verify_output=False)
        eq_plan = self.terminal.plan_execution(snapshot=overlap_only, check_freshness=True)
        self.assertEqual(eq_plan.needed_fresh_tabs, set())
        self.assertEqual(len(eq_plan.jobs), 1)
        self.assertEqual(eq_plan.jobs[0].inputs, ((353002, 5),))

        # Ordinary multi-slot item: 1800006 uses 350000x10 and 353016x10; delivery overlaps only 350000.
        item_state = TerminalState()
        item_state.snapshot({350000: 30, 353016: 10})
        item_state.delivery = Counter({350000: 10})
        item_state.request(1800006, 1, verify_output=False)
        self.assertEqual(self.terminal.max_craftable(1800006, snapshot=item_state, verify_output=False), 0)
        self.assertEqual(
            self.terminal.preview(1800006, 1, snapshot=item_state, verify_output=False).missing,
            Counter({353016: 10}),
        )
        item_overlap_only = TerminalState(
            stock=Counter({350000: 20}),
            tab_updated={("bag", 33): 100.0},
            delivery=Counter({350000: 10}),
        )
        item_overlap_only.request(1800006, 1, verify_output=False)
        item_plan = self.terminal.plan_execution(snapshot=item_overlap_only, check_freshness=True)
        self.assertEqual(item_plan.needed_fresh_tabs, set())
        self.assertEqual(len(item_plan.jobs), 1)
        self.assertEqual(item_plan.jobs[0].inputs, ((350000, 10),))
