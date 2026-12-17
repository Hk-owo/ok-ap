from contextlib import nullcontext
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, call, patch

import numpy as np
from ok import TaskDisabledException, WaitFailedException

from src.data.home_recipes import RECIPES_BY_ID
from src.data.page import page_home
from src.home.planning.data.recipes import Recipe, RecipeIndex
from src.home.planning.data.state import HomeState, MissingFacts
from src.home.planning.default_planner.planner import DefaultPlanner
from src.home.planning.execution.buildings import BuildingActions, catalog
from src.home.planning.execution.host_bridge import ensure_building_list
from src.home.planning.execution.production_executor import ProductionExecutor
from src.home.planning.runtime.demand import Ledger
from src.home.planning.runtime.engine import Engine
from src.home.planning.runtime.models import Action, ActionResult, Demand, Share
from src.home.planning.runtime.registry import HOME_COLLECT, PRODUCTION_COLLECT, ActionRegistry
from src.home.production import BatchUnconfirmed, InsufficientMaterials, RecipeNotFoundError
from src.home.reading import HomeReadError

NOW = datetime(2026, 12, 15, 10)
DAILY = {"period": "daily", "time": "04:00"}


class BuildingListEntryTests(TestCase):
    def test_menu_returns_home_before_opening_list(self):
        nav = Mock()
        frame = nav.task.next_frame.return_value
        nav.list_visible.return_value = nav.queue_visible.return_value = False
        nav.task.ui_ensure.return_value = True
        ensure_building_list(nav)
        self.assertEqual(
            nav.mock_calls,
            [
                call.task.next_frame(),
                call.list_visible(frame),
                call.queue_visible(frame),
                call.task.ui_ensure(page_home),
                call.ensure_list(),
            ],
        )

    def test_list_and_queue_skip_home_navigation(self):
        for in_list in (True, False):
            with self.subTest(in_list=in_list):
                nav = Mock()
                nav.list_visible.return_value = in_list
                nav.queue_visible.return_value = not in_list
                ensure_building_list(nav)
                nav.task.ui_ensure.assert_not_called()
                nav.ensure_list.assert_called_once_with()

    def test_failed_home_navigation_does_not_open_list(self):
        nav = Mock()
        nav.list_visible.return_value = nav.queue_visible.return_value = False
        nav.task.ui_ensure.return_value = False
        with self.assertRaisesRegex(WaitFailedException, "Could not reach home"):
            ensure_building_list(nav)
        nav.ensure_list.assert_not_called()


class ProductionExecutorTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.index = catalog()
        self.capacity = {("workbench", "800001:0"): 20}
        self.panel = Mock()
        self.panel.wait_queue.return_value = (object(), 2)
        self.panel.start_batch.return_value.quantity = 3
        self.executor = ProductionExecutor(
            Mock(),
            self.index,
            self.capacity,
            panel=lambda _: nullcontext(self.panel),
        )

    def _produce_action(self, quantity=3, building="workbench", recipe="800001:0", item="1200001"):
        return Action(
            building,
            "produce",
            {"item": item, "recipe": recipe, "quantity": quantity},
            (Share("d", quantity),),
        )

    def test_real_slot_and_display_time_are_used(self):
        executor = self.executor
        executor.monitor = True
        self.panel._quantity.return_value = 1
        self.panel._text.return_value = "4秒"
        executor.read_unit_rate(self.panel, object(), "workbench#0", 10)
        self.assertEqual(executor.display_rates["workbench#0"], 0.4)
        self.panel._text.return_value = "4:10"
        executor.read_unit_rate(self.panel, object(), "mill#0", 10)
        self.assertNotIn("mill#0", executor.display_rates)
        action = self._produce_action()
        self.panel.start_batch.return_value.slot = 2
        executor.produce(action)
        with (
            patch.object(executor, "indexed_panel", return_value=nullcontext(self.panel)) as visit,
            patch("src.home.workshop.Workshop.remaining", return_value=1) as read,
        ):
            self.assertEqual(executor.read_remaining(action.id), 1)
            visit.assert_called_once_with("workbench", 0, retain=True)
            self.assertEqual(read.call_args.args[0].slot, 2)
            self.assertEqual(read.call_args.args[0].batch.quantity, 3)

    def test_measurement_retimes_only_the_observed_machine(self):
        index = RecipeIndex([Recipe("f", "flour", {"wheat": 1}, ("mill",), seconds=10)])
        facts = {
            "stock": {"wheat": 99},
            "slots": {"mill": ["mill#0:0", "mill#0:1", "mill#1:0"]},
            "buildings": {"mill": 2},
            "capacity": {("mill", "f"): 10},
        }
        clock = Mock(return_value=NOW)
        monitor = Mock()
        monitor.read_remaining.side_effect = [2, 0]
        ledger = Ledger("acct", {}, NOW, self.root)
        engine = Engine(
            HomeState("acct", lambda _: facts), index, ledger, DefaultPlanner(), Mock(), clock=clock, monitor=monitor
        )
        engine.run_state.rates["mill#0"] = 0.8
        engine.replan(initial=True)
        for instance in [0, 0, 1]:
            a = Action("mill", "produce", {"recipe": "f", "quantity": 10, "instance": instance})
            engine.schedule_completion(a, ActionResult(a.id, "SUCCESS", 10))
        self.assertEqual(engine.machine_due["mill#0"], NOW + timedelta(seconds=160))
        engine.wait = True
        clock.return_value = NOW + timedelta(seconds=40)
        self.assertTrue(engine.advance_clock())
        self.assertEqual(engine.run_state.rates["mill#0"], 0.5)
        self.assertEqual(engine.machine_due["mill#0"], NOW + timedelta(seconds=100))
        self.assertEqual(engine.machine_due["mill#1"], NOW + timedelta(seconds=100))
        self.assertEqual(engine.completions[0][0], NOW + timedelta(seconds=50))
        self.assertFalse(engine.ready_to_collect)
        clock.return_value = NOW + timedelta(seconds=50)
        self.assertTrue(engine.advance_clock())
        self.assertEqual(len(engine.ready_to_collect), 1)
        self.assertNotIn("flour", engine.state.snapshot().stock)

    def test_shortage_does_not_block_other_targets(self):
        recipes = RecipeIndex(
            [
                Recipe("f", "flour", {"wheat": 2}, ("mill",), seconds=5),
                Recipe("m", "meal", {"rice": 1}, ("oven",), seconds=10),
            ]
        )
        facts = {
            "stock": {"wheat": 1, "rice": 1},
            "slots": {"mill": ["m"], "oven": ["o"]},
            "capacity": {("mill", "f"): 10, ("oven", "m"): 10},
        }
        ledger = Ledger("a", {"p": (Demand("a", "flour", 1), Demand("b", "meal", 1))}, NOW, self.root)
        engine = Engine(HomeState("a", lambda _: facts), recipes, ledger, DefaultPlanner(), Mock(), clock=lambda: NOW)
        engine.replan(initial=True)
        self.assertEqual(engine.run_state.shortages, (("wheat", 1, "flour"),))
        self.assertEqual([a.params["item"] for a in engine.queue], ["meal"])

    def test_no_receipt_does_not_credit_terminal(self):
        self.executor.expect_collection = True
        self.executor.claim = lambda task: False
        self.assertEqual(self.executor.collect_production(Action(*PRODUCTION_COLLECT)).status, "UNKNOWN")

    def test_terminal_chain_scans_once_and_fits_daily_during_calibrated_wait(self):
        from src.home.planning.runtime.registry import RANCH_COLLECT

        index = RecipeIndex(
            [
                Recipe("f", "flour", {"wheat": 1}, ("mill",), seconds=10),
                Recipe("b", "bread", {"flour": 10}, ("oven",), seconds=10),
            ]
        )
        facts = {
            "stock": {"wheat": 10, "flour": 0, "bread": 0},
            "slots": {"mill": ["mill#0:0"], "oven": ["oven#0:0"]},
            "capacity": {("mill", "f"): 10, ("oven", "b"): 1},
        }
        calls = []
        scopes = []

        def read(scope):
            scopes.append(scope)
            return facts if scope is None else {"stock": {}}

        def dispatch(a):
            calls.append((a.module, a.behavior))
            return ActionResult(a.id, "SUCCESS", a.params.get("quantity", 1))

        clock = [0]
        task = Mock()
        task.loop.side_effect = lambda **kwargs: iter([None] * 15)
        task.active_time.side_effect = lambda: clock[0]
        task.sleep.side_effect = lambda seconds: clock.__setitem__(0, clock[0] + seconds)
        monitor = Mock()
        monitor.read_remaining.side_effect = [5, 0, 0]
        planner = DefaultPlanner()
        ledger = Ledger("acct", {"terminal": (Demand("goal", "bread", 1),)}, NOW, self.root)
        engine = Engine(
            HomeState("acct", read),
            index,
            ledger,
            planner,
            dispatch,
            clock=lambda: NOW + timedelta(seconds=clock[0]),
            monitor=monitor,
            daily=(Action(*RANCH_COLLECT),),
            verify_terminal=True,
        )
        engine.run_state.rates["mill#0"] = 0.4
        engine.run(task)
        self.assertEqual(calls, [("mill", "produce"), RANCH_COLLECT, PRODUCTION_COLLECT, ("oven", "produce")])
        self.assertEqual([s for s in scopes if s not in ("wait", "dispatch")], [None])
        self.assertEqual(clock[0], 40)
        self.assertEqual(engine.state.snapshot().stock["bread"], 0)
        self.assertEqual(ledger.records["goal"]["remaining"], 0)
        self.assertFalse(engine.completions or engine.probes)
        self.assertEqual(monitor.on_collected.call_count, 1)

    def test_register_per_building_and_production_collect(self):
        registry = self.executor.register(ActionRegistry())
        self.assertIsNotNone(registry.resolve(self._produce_action()))
        self.assertIsNotNone(registry.resolve(Action(*PRODUCTION_COLLECT)))
        with self.assertRaisesRegex(ValueError, "home.collect"):
            registry.resolve(Action(*HOME_COLLECT))
        with self.assertRaisesRegex(ValueError, "mill.produce"):
            registry.resolve(Action("mill", "produce"))

    def test_produce_success_and_partial(self):
        action = self._produce_action(quantity=3)
        result = self.executor.produce(action)
        self.assertEqual(result, ActionResult(action.id, "SUCCESS", 3, observed_free_slots=("workbench", 0, 1)))
        self.panel.start_batch.assert_called_once()
        self.assertEqual(self.panel.start_batch.call_args.kwargs["expected_free"], 2)
        self.assertNotIn("quantity_mode", self.panel.start_batch.call_args.kwargs)

        self.panel.start_batch.return_value.quantity = 2
        self.assertEqual(
            self.executor.produce(action),
            ActionResult(action.id, "PARTIAL", 2, observed_free_slots=("workbench", 0, 1)),
        )

    def test_produce_multi_option_recipe(self):
        multi_id = next(
            rid
            for rid, r in self.index.recipes.items()
            if any(len(slot.options) > 1 for slot in RECIPES_BY_ID[int(rid.split(":")[0])].ingredients)
        )
        recipe = self.index.recipes[multi_id]
        building = recipe.buildings[0]
        executor = ProductionExecutor(
            Mock(),
            self.index,
            {(building, multi_id): 10},
            panel=lambda _: nullcontext(self.panel),
        )
        action = Action(
            building,
            "produce",
            {"item": recipe.item, "recipe": multi_id, "quantity": recipe.output},
            (Share("d", recipe.output),),
        )
        with patch("src.home.workshop.Workshop") as workshop_cls:
            workshop_cls.return_value.enqueue.return_value.batch.quantity = 1
            result = executor.produce(action)
            self.assertEqual(result.status, "SUCCESS")
            self.assertEqual(result.confirmed, recipe.output)
            self.assertEqual(result.observed_free_slots, (building, 0, 1))
            workshop_cls.return_value.enqueue.assert_called_once()
            workshop_cls.return_value.enqueue.return_value = None
            self.assertEqual(executor.produce(action).status, "FAILED")

    def test_produce_error_mapping(self):
        action = self._produce_action()
        self.panel.wait_queue.return_value = (object(), 0)
        self.assertEqual(self.executor.produce(action).status, "FAILED")

        self.panel.wait_queue.return_value = (object(), 2)
        for error in (
            InsufficientMaterials("low"),
            RecipeNotFoundError("missing"),
            HomeReadError("unreadable"),
            WaitFailedException("timeout"),
            MissingFacts("cannot open"),
        ):
            self.panel.open_recipe.side_effect = error
            result = self.executor.produce(action)
            self.assertEqual(result.status, "FAILED", error)
            self.assertEqual(result.confirmed, 0)

        self.panel.open_recipe.side_effect = None
        self.panel.start_batch.side_effect = BatchUnconfirmed("uncertain")
        result = self.executor.produce(action)
        self.assertEqual(result.status, "UNKNOWN")
        self.assertEqual(result.confirmed, 0)

        self.panel.start_batch.side_effect = TaskDisabledException()
        with self.assertRaises(TaskDisabledException):
            self.executor.produce(action)

    def test_collect_production_error_mapping(self):
        claim = Mock()
        executor = ProductionExecutor(Mock(), self.index, self.capacity, claim=claim)
        action = Action(*PRODUCTION_COLLECT)
        self.assertEqual(executor.collect_production(action), ActionResult(action.id, "SUCCESS", 1))
        claim.assert_called_once()

        claim.side_effect = WaitFailedException("dialog stuck")
        self.assertEqual(executor.collect_production(action).status, "UNKNOWN")

        claim.side_effect = TaskDisabledException()
        with self.assertRaises(TaskDisabledException):
            executor.collect_production(action)

    def test_claim_production_buildings_skips_ranch(self):
        from src.data.feature_list import FeatureList
        from src.home.planning.execution.host_bridge import claim_production_buildings

        task = Mock()
        task.next_frame.return_value = object()
        task.loop.return_value = [object()]
        task.active_time.return_value = 2.0
        target = object()
        task.ui_goto.return_value = True
        task.find_one.side_effect = lambda feat, frame=None: (
            object()
            if feat == FeatureList.home_kibo_manage
            else target
            if feat == FeatureList.home_building_claim
            else None
        )
        with patch("src.home.harvest._find_levelup_popup", return_value=None):
            claim_production_buildings(task)
        task.click.assert_called_once_with(target)

    def test_building_grouped_queue_and_registry_rejection(self):
        index = RecipeIndex(
            [
                Recipe("f", "flour", {"wheat": 1}, ("mill",)),
                Recipe("p", "plank", {"wood": 1}, ("workbench",)),
            ]
        )
        facts = {
            "stock": {"wheat": 100, "wood": 100, "flour": 5},
            "slots": {"mill": ["m1", "m2"], "workbench": ["w1", "w2"]},
            "capacity": {("mill", "f"): 10, ("workbench", "p"): 10},
        }
        demands = (
            Demand("w", "plank", 20),
            Demand("m", "flour", 20),
            Demand("o", "flour", 5, "order"),
        )
        ledger = Ledger("a", {"p": demands}, NOW, self.root)
        state = HomeState("a", lambda _: facts)
        registry = ActionRegistry()
        registry.register("mill", "produce", lambda a: ActionResult(a.id, "SUCCESS", a.params["quantity"]))
        registry.register("workbench", "produce", lambda a: ActionResult(a.id, "SUCCESS", a.params["quantity"]))
        registry.register("orders", "submit", lambda a: ActionResult(a.id, "SUCCESS", a.params["quantity"]))
        engine = Engine(state, index, ledger, DefaultPlanner(), registry, clock=lambda: NOW)
        engine.replan(initial=True)
        keys = [(a.module, a.behavior) for a in engine.queue]
        self.assertEqual(
            keys,
            [
                ("mill", "produce"),
                ("mill", "produce"),
                ("workbench", "produce"),
                ("workbench", "produce"),
                ("orders", "submit"),
            ],
        )
        for a in engine.queue:
            self.assertNotIn("slot", a.params)
            self.assertFalse(a.blocked)

        # Unregistered building is rejected on replace.
        missing_registry = ActionRegistry()
        engine_missing = Engine(state, index, ledger, DefaultPlanner(), missing_registry, clock=lambda: NOW)
        with self.assertRaisesRegex(ValueError, "unregistered home action"):
            engine_missing.replace(engine.queue)

    def test_building_actions_registry_delegates(self):
        board = Mock()
        hatch = Mock()
        claim = Mock()
        binding = BuildingActions(
            Mock(),
            self.index,
            self.capacity,
            board=board,
            hatch=hatch,
            claim=claim,
            panel=lambda _: nullcontext(self.panel),
        )
        registry = binding.registry()
        self.assertIsNotNone(registry.resolve(self._produce_action()))
        self.assertIsNotNone(registry.resolve(Action(*PRODUCTION_COLLECT)))
        self.assertIsNotNone(registry.resolve(Action(*HOME_COLLECT)))
        self.assertIsNotNone(registry.resolve(Action("orders", "submit")))
        self.assertIsNotNone(registry.resolve(Action("hatch", "collect")))

    def test_scan_buildings_skips_overlapping_furnaces(self):
        binding = BuildingActions(Mock(), self.index, self.capacity)
        first = np.zeros((1080, 1920, 3), np.uint8)
        for row in range(3):
            y = 145 + 307 * row
            first[y : y + 112] = 60 * (row + 1)
        last = np.roll(first, -307 - 33, axis=0)
        last[759:871] = 240
        nav = Mock(MAX_SCROLLS=4)
        nav.scroll.side_effect = [False, False, True]
        nav.list_frame.side_effect = [first, last, last.copy()]
        nav.cards.side_effect = [
            {(2, 0): object(), (2, 1): object()},
            {(1, 0): object(), (1, 1): object()},
            {},
        ]
        with (
            patch("src.home.buildings.BuildingNavigator", return_value=nav),
            patch("src.home.planning.execution.buildings.ensure_building_list"),
        ):
            slots, counts, _ = binding.reader.scan_buildings(["furnace"])
        self.assertEqual(counts["furnace"], 2)
        self.assertEqual(len(slots["furnace"]), 8)
        self.assertEqual(binding.production.positions, {("furnace", 0): (0, (2, 1)), ("furnace", 1): (0, (2, 0))})
        self.assertEqual(nav.cards.call_count, 2)

    def test_observations_scans_multiple_buildings_in_one_downward_pass(self):
        inventory = Mock()
        inventory.scan.return_value = {}
        index = RecipeIndex(
            [
                Recipe("r1", "a", {"x": 1}, ("workbench",)),
                Recipe("r2", "b", {"x": 1}, ("workshop",)),
            ]
        )
        capacity = {("workbench", "r1"): 10, ("workshop", "r2"): 10}
        binding = BuildingActions(Mock(), index, capacity, inventory=inventory)

        nav = Mock()
        nav.MAX_SCROLLS = 5
        nav.list_frame.return_value = object()
        nav.cards.side_effect = [
            {(0, 0): object(), (0, 2): object()},  # 2 workbench instances on page 1
            {},  # workshop not on page 1
            {},  # workbench not on page 2
            {(0, 1): object()},  # 1 workshop instance on page 2
        ]
        nav.scroll.side_effect = [False, True]

        with (
            patch("src.home.buildings.BuildingNavigator", return_value=nav),
            patch("src.home.planning.execution.buildings.ensure_building_list") as ensure_mock,
        ):
            facts = binding.observations()

        self.assertEqual(facts["buildings"], {"workbench": 2, "workshop": 1})
        self.assertEqual(
            facts["slots"]["workbench"],
            (
                "workbench#0:0",
                "workbench#0:1",
                "workbench#0:2",
                "workbench#0:3",
                "workbench#1:0",
                "workbench#1:1",
                "workbench#1:2",
                "workbench#1:3",
            ),
        )
        self.assertEqual(
            facts["slots"]["workshop"],
            ("workshop#0:0", "workshop#0:1", "workshop#0:2", "workshop#0:3"),
        )
        nav.open.assert_not_called()
        ensure_mock.assert_called_once_with(nav)
        # Only scrolled downward, never upward.
        self.assertTrue(all(call.kwargs == {"down": True} for call in nav.scroll.call_args_list))

    def test_schedule_completion_sequential_same_instance_and_parallel_across_instances(self):
        from datetime import timedelta

        index = RecipeIndex([Recipe("f", "flour", {"wheat": 1}, ("mill",), seconds=10)])
        facts = {
            "stock": {"wheat": 100},
            "slots": {"mill": ["mill#0:0", "mill#0:1", "mill#1:0"]},
            "buildings": {"mill": 2},
            "capacity": {("mill", "f"): 50},
        }
        ledger = Ledger("a", {"p": (Demand("d", "flour", 30),)}, NOW, self.root)
        state = HomeState("a", lambda _: facts)
        engine = Engine(state, index, ledger, DefaultPlanner(), Mock(), clock=lambda: NOW)
        engine.replan(initial=True)

        a0 = Action("mill", "produce", {"item": "flour", "recipe": "f", "quantity": 10, "instance": 0})
        a1 = Action("mill", "produce", {"item": "flour", "recipe": "f", "quantity": 10, "instance": 0})
        a2 = Action("mill", "produce", {"item": "flour", "recipe": "f", "quantity": 10, "instance": 1})
        engine.schedule_completion(a0, ActionResult(a0.id, "SUCCESS", 10))
        engine.schedule_completion(a1, ActionResult(a1.id, "SUCCESS", 10))
        engine.schedule_completion(a2, ActionResult(a2.id, "SUCCESS", 10))
        self.assertEqual(engine.machine_due["mill#0"], NOW + timedelta(seconds=200))
        self.assertEqual(engine.machine_due["mill#1"], NOW + timedelta(seconds=100))

    def test_last_wave_coalesces_order_collection_and_preserves_slots(self):
        from datetime import timedelta

        index = RecipeIndex([Recipe("f", "flour", {"wheat": 1}, ("mill",), seconds=10)])
        facts = {"stock": {"wheat": 2, "flour": 0}, "slots": {"mill": ["m1", "m2"]}, "capacity": {("mill", "f"): 1}}
        scopes = []

        def reader(scope):
            scopes.append(scope)
            return {"stock": {"wheat": 0, "flour": 2}} if scope == "inventory" else facts

        ledger = Ledger("a", {"p": (Demand("d", "flour", 2, "order"),)}, NOW, self.root)
        planner = DefaultPlanner()
        clock = Mock(return_value=NOW)
        engine = Engine(
            HomeState("a", reader),
            index,
            ledger,
            planner,
            lambda a: ActionResult(a.id, "SUCCESS", 1),
            clock=clock,
            verify_terminal=True,
        )
        engine.replan(initial=True)
        engine.dispatch()
        engine.dispatch()
        clock.return_value = NOW + timedelta(seconds=10)
        self.assertTrue(engine.advance_clock())
        self.assertFalse(engine.queue)
        self.assertEqual(len(engine.ready_to_collect), 1)
        clock.return_value = NOW + timedelta(seconds=20)
        self.assertTrue(engine.advance_clock())
        self.assertEqual(len(engine.queue), 1)
        engine.dispatch()
        self.assertEqual(scopes, [None])
        self.assertEqual(set(engine.state.snapshot().slots["mill"]), {"m1", "m2"})
        self.assertEqual(engine.state.snapshot().stock["flour"], 2)

    def test_partial_capped_batch_replans_from_cache_without_rescan(self):
        index = RecipeIndex([Recipe("f", "flour", {"wheat": 1}, ("mill",))])
        facts = {
            "stock": {"wheat": 50},
            "slots": {"mill": ["m1", "m2"]},
            "capacity": {("mill", "f"): 20},
        }
        reader = Mock(side_effect=lambda _: facts)
        ledger = Ledger("a", {"p": (Demand("d", "flour", 15),)}, NOW, self.root)
        state = HomeState("a", reader)
        execute = Mock()
        engine = Engine(state, index, ledger, DefaultPlanner(), execute, clock=lambda: NOW)
        engine.replan(initial=True)
        self.assertEqual(reader.call_count, 1)
        first = engine.queue[0]
        self.assertEqual(first.params["quantity"], 15)

        # Game caps the first slot at 10 (PARTIAL 10) -> remaining 5 goes into next free slot using cache.
        execute.return_value = ActionResult(first.id, "PARTIAL", 10)
        engine.dispatch()
        self.assertEqual(reader.call_count, 1)
        self.assertTrue(engine.state.snapshot().cached)
        self.assertEqual(engine.state.snapshot().stock["wheat"], 40)
        self.assertEqual(len(engine.state.snapshot().slots["mill"]), 1)
        self.assertEqual(len(engine.queue), 1)
        self.assertEqual(engine.queue[0].params["quantity"], 5)

    def test_workshop_remaining_accepts_reduced_total_and_claimed_empty_slot(self):
        from src.home.planner import Batch as LegacyBatch
        from src.home.production import QUEUE_CAPACITY
        from src.home.workshop import Running, Workshop

        def make_panel():
            task = Mock()
            task.loop.return_value = [object(), object()]
            task.find_one.return_value = None
            panel = Mock()
            panel.task = task
            panel.building = "mill"
            panel.on_building.return_value = True
            panel.slot_progress.return_value = None
            panel.slot_quantity.return_value = None
            panel.count_idle_slots.return_value = 0
            return panel, task

        running = Running(LegacyBatch(1200001, 4, ()), 0, 0.0)

        # 1. 制作中且分母因提前收货变小 -> 返回 value[1] - int(value[0])
        panel, _ = make_panel()
        panel.slot_progress.return_value = ("1", 2)
        self.assertEqual(Workshop(panel).remaining(running), 1)

        # 2. 已完成亮小篮子且待收数量因提前收货变小 -> 返回 0
        panel, task = make_panel()
        task.find_one.return_value = object()
        panel.slot_quantity.return_value = 2
        self.assertEqual(Workshop(panel).remaining(running), 0)

        # 3. 已被提前收空（连续两帧 count_idle_slots 返回 QUEUE_CAPACITY）-> 返回 0
        panel, _ = make_panel()
        panel.count_idle_slots.return_value = QUEUE_CAPACITY
        self.assertEqual(Workshop(panel).remaining(running), 0)

        # 4. OCR 读到大于下单总数的值 -> 拒绝并抛出 HomeReadError
        panel, _ = make_panel()
        panel.slot_progress.return_value = ("1", 6)
        with self.assertRaises(HomeReadError):
            Workshop(panel).remaining(running)
