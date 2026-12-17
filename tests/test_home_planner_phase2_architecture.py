import os
import tempfile
import unittest
from contextlib import nullcontext
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import Mock, patch

from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication

from src.data.home_orders import ITEM_RECIPES
from src.gui.home_planner_tab import (
    AddPlanDialog,
    SlotLimitDialog,
)
from src.gui.home_terminal_tab import HomeTerminalTab
from src.home.hatch import HatchClaimFailed
from src.home.planner import PARTICLES
from src.home.planning.data.recipes import Recipe, RecipeIndex
from src.home.planning.data.state import HomeState
from src.home.planning.default_planner.planner import DefaultPlanner
from src.home.planning.execution.buildings import BuildingActions, HomeReader, catalog
from src.home.planning.execution.daily_executor import DailyExecutor
from src.home.planning.execution.hatch_executor import HatchExecutor
from src.home.planning.execution.order_executor import OrderExecutor
from src.home.planning.execution.production_executor import ProductionExecutor
from src.home.planning.execution.ranch_executor import RanchExecutor
from src.home.planning.execution.terminal import TerminalSession, terminal_demands
from src.home.planning.runtime.demand import Ledger
from src.home.planning.runtime.engine import Engine
from src.home.planning.runtime.models import Action, ActionResult, Demand, Share
from src.home.planning.runtime.plan_store import PLAN_DAILY, PLAN_ONCE, PLAN_WEEKLY, PlanStore
from src.home.planning.runtime.registry import (
    FARM_ADD_SEEDS,
    HATCH_COLLECT,
    HATCH_INCUBATE,
    PRODUCTION_COLLECT,
    RANCH_COLLECT,
    ActionRegistry,
)
from src.home.planning.runtime.requests import MANUAL_ACTIONS, ActionRequests
from src.home.terminal import Rule, TerminalStore
from src.tasks.onetime import home_planner_task as task_module

NOW = datetime(2026, 12, 16, 10, 0)


class Phase2ArchitectureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        cls.app = QApplication.instance() or QApplication([])

    def test_planner_only_credits_manual_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = TerminalStore(Path(tmp) / "terminal.json")
            with store.edit() as state:
                state.queue_order("member", "op", 1200001, 7)
                state.request(1200001, 3, kiln=True)
            index = catalog()
            demands = terminal_demands(store.read(), index)
            self.assertEqual([(d.quantity, d.allow_kiln) for d in demands], [(3, True)])
            session = TerminalSession(Mock(), store, store.read(), index)
            session.inventory = Mock()
            session.inventory.scan.side_effect = [{1200001: 4}, {1200001: 5}, {1200001: 7}]
            session.scan()
            session.reserve(1200001, 3)
            self.assertEqual(store.read().uncertain[1200001], 3)
            session.started(1200001, 3)
            self.assertEqual(len(store.read().pending), 2)
            session.scan()
            self.assertEqual([r.remaining for r in store.read().pending], [7, 2])
            session.scan()
            result = store.read()
            self.assertEqual([(r.owner, r.remaining) for r in result.pending], [("member", 7)])
            self.assertEqual(result.receipts, {"member": "op"})
            self.assertFalse(result.running or result.uncertain)
            self.assertEqual(session.received[1200001], 3)

    def test_cached_collection_only_settles_final_target_shares(self):
        from src.home.planning.runtime.models import Share

        with tempfile.TemporaryDirectory() as tmp:
            store = TerminalStore(Path(tmp) / "terminal.json")
            with store.edit() as state:
                state.request(1200001, 3)
            index = catalog()
            session = TerminalSession(Mock(), store, store.read(), index)
            demand = next(iter(session.targets))
            action = Action(
                "workbench",
                "produce",
                shares=(Share(demand, 1, ("recipe", "1200001")), Share("saved", 1), Share(demand, 2)),
            )
            session.reserve(1200001, 4)
            session.started(1200001, 4, action=action)
            self.assertEqual(store.read().pending[0].remaining, 1)
            self.assertEqual(store.read().running[1200001], 1)
            session.collected([action.id], {"1200001": 4})
            self.assertEqual(store.read().pending[0].remaining, 1)
            self.assertEqual(store.read().stock[1200001], 4)
            self.assertFalse(store.read().running)

    def test_final_enqueue_clears_terminal_request(self):
        from src.home.planning.runtime.models import Share

        with tempfile.TemporaryDirectory() as tmp:
            store = TerminalStore(Path(tmp) / "terminal.json")
            with store.edit() as state:
                state.queue_order("member", "op", 1200001, 7)
                state.request(1200001, 3)
            session = TerminalSession(Mock(), store, store.read(), catalog())
            action = Action("workbench", "produce", shares=(Share(next(iter(session.targets)), 3),))
            session.reserve(1200001, 3)
            session.started(1200001, 3, action=action)
            latest = store.read()
            self.assertEqual([(r.owner, r.remaining) for r in latest.requests], [("member", 7)])
            self.assertTrue(latest.stale)
            self.assertFalse(latest.running or latest.uncertain)
            self.assertFalse(latest.stock[1200001])

    def test_terminal_only_preserves_once_and_uses_daily(self):
        with tempfile.TemporaryDirectory() as tmp:
            plans = PlanStore(Path(tmp) / "plans", Path(tmp) / "progress")
            plans.add_demand(task_module.PLAN_ONCE, "1200001", 5, scope="short_term")
            store = TerminalStore(Path(tmp) / "terminal.json")
            with store.edit() as state:
                state.request(1200001, 3)
            task = Mock(config={"自动交付订单": True, "自动添加种子": True, "额外售价上限": 10000})
            with (
                patch.object(task_module, "PlanStore", return_value=plans),
                patch.object(task_module, "terminal_store", store),
                patch.object(BuildingActions, "read_orders", return_value=[]) as orders,
                patch.object(HomeReader, "scan_inventory", return_value={}),
                patch.object(
                    HomeReader,
                    "scan_facilities",
                    return_value={"slots": {}, "capacity": {}, "buildings": {}, "unavailable": frozenset()},
                ),
                patch.object(task_module, "claim_production_buildings", return_value=True),
                patch.object(task_module, "run_extra") as extra,
                patch.object(Engine, "run", autospec=True) as run,
            ):
                task_module.HomePlannerTask._run_plans(task, terminal_only=True)
                engine = run.call_args.args[0]
                self.assertTrue(engine.run_state.daily)
                self.assertFalse(engine.run_state.verify_terminal)
                self.assertEqual([d.quantity for d in engine.ledger.demands.values()], [3])
                orders.assert_not_called()
                extra.assert_not_called()
                self.assertEqual(len(plans.load_entries(task_module.PLAN_ONCE)), 1)
                task_module.HomePlannerTask._run_plans(task)
                engine = run.call_args.args[0]
                self.assertTrue(engine.run_state.daily)
                self.assertEqual(sorted(d.quantity for d in engine.ledger.demands.values()), [3, 5])
                self.assertFalse(plans.load_entries(task_module.PLAN_ONCE))
                orders.assert_called_once()

    def test_batch_uses_terminal_grid(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = PlanStore(Path(tmp) / "plans", Path(tmp) / "progress")
            tab = HomeTerminalTab(
                TerminalStore(Path(tmp) / "terminal.json"), task_getter=lambda: Mock(config={}), plan_store=store
            )
            try:
                page = tab.planner
                tab.tabs.set_current("home_planner")
                self.assertTrue(page.selection.isHidden())
                self.assertEqual(page.views.keys(), ["plans", "steps"])
                self.assertEqual(page.stack.currentIndex(), 0)
                self.assertTrue(page.extra_card.toolTip())
                self.assertEqual(page.extra_card.toolTip(), page.extra_toggle.toolTip())
                for target in ("cancel", "equipment"):
                    page.add_button.click()
                    self.assertFalse(page.selection.isHidden())
                    if target == "cancel":
                        page.selection.cancel.click()
                    else:
                        tab.tabs.set_current(target)
                    self.assertTrue(page.selection.isHidden())
                    self.assertFalse(page.selection.active)
                    self.assertIs(tab.pages.currentWidget(), page)
                page.kind_filter.setCurrentIndex(3)
                page.add_button.click()
                self.assertIs(tab.pages.currentWidget(), tab.grid)
                self.assertTrue(page.selection.active)
                for i in (0, 1):
                    item = tab.grid.item(i)
                    tab.search.setText(item.text().split()[0])
                    tab.grid.itemClicked.emit(item)
                self.assertEqual(len(page.selection.selected), 2)

                def accept(dialog):
                    self.assertEqual(dialog.kind.currentIndex(), 2)
                    dialog.quantity.setValue(7)
                    dialog.apply_quantity()
                    dialog.table.cellWidget(0, 1).setValue(5)
                    return True

                with patch.object(AddPlanDialog, "exec", accept):
                    page.selection.review()
                self.assertEqual([e.quantity for e in store.load_entries(PLAN_WEEKLY)], [5, 7])
                self.assertFalse(page.selection.active)
                self.assertTrue(page.selection.isHidden())
                self.assertEqual(page.table.rowCount(), 2)
                self.assertGreaterEqual(page.table.columnWidth(1), 230)
                self.assertEqual(page.table.item(0, 1).toolTip(), page.table.item(0, 1).text())

            finally:
                tab.close()
                tab.deleteLater()
                self.app.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def test_slot_limit_evidence_and_manual_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = PlanStore(Path(tmp) / "plans", Path(tmp) / "progress")
            limits = store.slot_limits("a")
            limits.observe("mill", "1200001", 30, 8)
            self.assertEqual(limits.limit("mill", "1200001", 30), 8)
            limits = store.slot_limits("a")
            self.assertEqual(limits.limit("mill", "1200001", 30), 30)
            limits.observe("mill", "1200001", 30, 8)
            limits = store.slot_limits("a")
            self.assertEqual(limits.limit("mill", "1200001", 30), 8)
            self.assertEqual(store.slot_limits("b").limit("mill", "1200001", 30), 30)
            self.assertEqual(limits.limit("mill", "1200002", 30), 30)
            tab = HomeTerminalTab(TerminalStore(Path(tmp) / "terminal.json"), plan_store=store)
            try:
                dialog = SlotLimitDialog(tab, limits)
                dialog.filter_items(ITEM_RECIPES[1200001].name)
                dialog.amount.setValue(12)
                dialog.save()
                self.assertEqual(store.slot_limits("a").limit("mill", "1200001", 30), 12)
                dialog.amount.setValue(0)
                dialog.save()
                self.assertEqual(store.slot_limits("a").limit("mill", "1200001", 30), 30)
                dialog.close()
            finally:
                tab.close()
                tab.deleteLater()
                self.app.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def test_grouped_visits_release_before_collect(self):
        executor = ProductionExecutor(Mock(), catalog(), {})
        executor.positions["mill", 1] = 1, (0, 2)
        nav = Mock()
        nav.cards.return_value = {(0, 2): "mill target"}
        nav.MAX_SCROLLS = 5
        with (
            patch("src.home.buildings.BuildingNavigator", return_value=nav),
            patch("src.home.planning.execution.production_executor.ensure_building_list"),
        ):
            for _ in range(2):
                executor.before_action(Action("mill", "produce", {"instance": 1}))
                with executor.indexed_panel("mill", 1, retain=True):
                    pass
            nav.open.assert_called_once()
            nav.close.assert_not_called()
            executor.task.loop.return_value = ["list", "home"]
            nav.list_visible.side_effect = lambda frame: frame == "list"
            executor.before_action(Action(*PRODUCTION_COLLECT))
            nav.close.assert_called_once()
            executor.task.send_key.assert_called_once_with("esc", after_sleep=0)
            self.assertIsNone(executor.list_nav)

    def test_exit_list_before_external_navigation(self):
        for action in (Action(*FARM_ADD_SEEDS), Action(*RANCH_COLLECT), Action("orders", "submit")):
            with self.subTest(action=action):
                task = Mock()
                executor = ProductionExecutor(task, catalog(), {})
                nav = executor.list_nav = Mock()
                nav.list_visible.side_effect = lambda f: f.startswith("list")
                nav.list_ready.side_effect = lambda f: f == "list"
                task.loop.return_value = [None, "list_fading", "list", "list", "transition", "home"]
                task._ui_page_appear_in_frame.side_effect = lambda page, f: f == "home"
                executor.before_action(action)
                executor.before_action(action)
                task.send_key.assert_called_once_with("esc", after_sleep=0)
                self.assertIsNone(executor.list_nav)

    def test_keep_list_for_hatch_and_rewind(self):
        executor = ProductionExecutor(Mock(), catalog(), {})
        nav = executor.list_nav = Mock(MAX_SCROLLS=5)
        executor.before_action(Action(*HATCH_INCUBATE))
        nav.seek.assert_called_once_with(6, 0)
        executor.task.send_key.assert_not_called()

    def test_unrecognized_screen_cannot_trigger_shop(self):
        from ok import WaitFailedException

        executor = ProductionExecutor(Mock(), catalog(), {})
        nav = executor.list_nav = Mock()
        nav.list_visible.return_value = False
        executor.task._ui_page_appear_in_frame.return_value = False
        executor.task.loop.return_value = [None, "unknown"]
        with self.assertRaises(WaitFailedException):
            executor.before_action(Action(*FARM_ADD_SEEDS))
        executor.task.send_key.assert_not_called()

    def test_domain_executors_register_and_execute(self):
        task = Mock()
        collector = Mock()
        incubator = Mock()
        ranch_claim = Mock()
        board = Mock()
        order = Mock(item=1200001, quantity=2)

        reg = ActionRegistry()
        HatchExecutor(task, collector=collector, incubator=incubator).register(reg)
        RanchExecutor(task, claim=ranch_claim).register(reg)
        order_exec = OrderExecutor(task, board=board)
        order_exec.cards["o1"] = (2, order)
        order_exec.register(reg)
        DailyExecutor(task, add_seeds=lambda t, _p: task_module.HomePlannerTask._add_seeds(t)).register(reg)

        a_hatch = Action(*HATCH_COLLECT)
        self.assertEqual(reg(a_hatch), ActionResult(a_hatch.id, "SUCCESS", 1))
        collector.run.assert_called_once()

        a_inc = Action(*HATCH_INCUBATE, params={"include_special": True})
        self.assertEqual(reg(a_inc), ActionResult(a_inc.id, "SUCCESS", 1))
        incubator.run.assert_called_once()
        self.assertTrue(incubator.include_special)

        collector.run.side_effect = HatchClaimFailed("basket lost")
        self.assertEqual(reg(Action(*HATCH_COLLECT)).status, "UNKNOWN")

        a_ranch = Action(*RANCH_COLLECT)
        self.assertEqual(reg(a_ranch), ActionResult(a_ranch.id, "SUCCESS", 1))
        ranch_claim.assert_called_once_with(task)

        with patch("src.home.planning.execution.order_executor.submit_planned_order", return_value=True):
            a_order = Action("orders", "submit", {"item": "1200001", "quantity": 2}, (Share("o1", 2),))
            self.assertEqual(reg(a_order), ActionResult(a_order.id, "SUCCESS", 2))

        self.assertEqual(reg(Action(*FARM_ADD_SEEDS)).status, "SUCCESS")
        task.click.assert_called_once_with(0.884, 0.896, after_sleep=1)

    def test_building_actions_registry_wires_all_phase2_domains(self):
        actions = BuildingActions(Mock(), catalog(), {("workbench", "800001:0"): 10})
        reg = actions.registry(include_daily=True)
        for key in (
            ("workbench", "produce"),
            ("production", "collect"),
            ("home", "collect"),
            RANCH_COLLECT,
            HATCH_COLLECT,
            HATCH_INCUBATE,
            ("orders", "submit"),
            FARM_ADD_SEEDS,
        ):
            self.assertIsNotNone(reg.resolve(Action(*key)))

    def test_plan_store_crud_and_post_run_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = PlanStore(plans_root=root / "plans", progress_root=root / "progress")
            e_once = store.add_demand(PLAN_ONCE, "1200001", 5, scope="short_term")
            e_daily = store.add_demand(
                PLAN_DAILY, "1200001", 10, scope="long_term", reset={"period": "daily", "time": "04:00"}
            )
            e_weekly = store.add_demand(
                PLAN_WEEKLY,
                "1200001",
                20,
                scope="long_term",
                reset={"period": "weekly", "weekday": 1, "time": "04:00"},
            )
            self.assertEqual(len(store.all_entries()), 3)
            self.assertEqual(store.read_progress("acct")["demands"], {})

            ledger = Ledger(
                "acct",
                {
                    PLAN_ONCE: (Demand(e_once.demand_id, e_once.item, e_once.quantity, "short_term"),),
                    PLAN_DAILY: (
                        Demand(e_daily.demand_id, e_daily.item, e_daily.quantity, "long_term", reset=e_daily.reset),
                    ),
                    PLAN_WEEKLY: (
                        Demand(e_weekly.demand_id, e_weekly.item, e_weekly.quantity, "long_term", reset=e_weekly.reset),
                    ),
                },
                NOW,
                store.progress_root,
            )
            ledger.records[e_once.demand_id]["completed"] = 3
            ledger.records[e_once.demand_id]["remaining"] = 2
            store.save_run_progress("acct", ledger, now=NOW)
            progress = store.read_progress("acct")["demands"]
            self.assertNotIn(e_once.demand_id, progress)
            self.assertEqual(progress[e_daily.demand_id]["remaining"], 10)
            self.assertEqual(progress[e_weekly.demand_id]["remaining"], 20)

            self.assertTrue(store.remove_demand(PLAN_ONCE, e_once.demand_id))
            self.assertEqual(len(store.load_entries(PLAN_ONCE)), 0)

    def test_launch_consumes_once_even_when_interrupted(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = PlanStore(Path(tmp) / "plans", Path(tmp) / "progress")
            entry = store.add_demand(PLAN_ONCE, "1200001", 5, scope="short_term")
            store.update_settings(entry, 3, 2, 1.5)
            task = Mock(config={})

            def interrupt(engine, owner):
                self.assertEqual(engine.ledger.demands[entry.demand_id].quantity, 3)
                self.assertEqual(engine.ledger.demands[entry.demand_id].weight, 1.5)
                self.assertTrue(engine.execute.resolve(Action("workbench", "produce")))
                self.assertEqual(store.load_entries(PLAN_ONCE), [])
                store.add_demand(PLAN_ONCE, "1200001", 7, scope="short_term")
                raise RuntimeError("interrupted")

            with (
                patch.object(task_module, "PlanStore", return_value=store),
                patch.object(task_module, "terminal_store", TerminalStore(Path(tmp) / "terminal.json")),
                patch.object(task_module, "claim_production_buildings", return_value=True),
                patch.object(HomeReader, "scan_inventory", return_value={}),
                patch.object(
                    HomeReader,
                    "scan_facilities",
                    return_value={"slots": {}, "capacity": {}, "buildings": {}, "unavailable": frozenset()},
                ),
                patch.object(task_module.Engine, "run", autospec=True, side_effect=interrupt),
                self.assertRaisesRegex(RuntimeError, "interrupted"),
            ):
                task_module.HomePlannerTask._run_plans(task)
            self.assertEqual([e.quantity for e in store.take_once()], [7])
            self.assertEqual(store.take_once(), [])

    def test_startup_daily_actions_exclude_seed_shop(self):
        config = dict.fromkeys(["收牧场", "自动孵化", "自动孵蛋", "自动添加种子"], True)
        actions = list(DefaultPlanner.daily_actions(config))
        self.assertEqual([(a.module, a.behavior) for a in actions], [RANCH_COLLECT, HATCH_INCUBATE, FARM_ADD_SEEDS])
        self.assertFalse(list(DefaultPlanner.daily_actions({})))

    def test_quality_herbs_and_particle_stock(self):
        index = catalog()
        self.assertEqual(set(index.products), set(map(str, ITEM_RECIPES)))
        low, high = (index.products[k][0] for k in ("1400101", "1400105"))
        self.assertNotEqual(low.inputs, high.inputs)
        herb = index.products["2020002"][0]
        self.assertEqual(len(herb.selections), 3)
        self.assertEqual(herb.inputs["307000"], 10)
        kiln = index.products["303001"][0]
        self.assertEqual(kiln.inputs[str(PARTICLES)], 1)
        panel = Mock()
        panel.wait_queue.return_value = (object(), 2)
        inv = Mock()
        inv.scan.return_value = {}
        binding = BuildingActions(
            Mock(), index, {(kiln.buildings[0], kiln.id): 20}, inventory=inv, panel=lambda _: nullcontext(panel)
        )
        with patch("src.home.workshop.Workshop.particle_stock", return_value=37) as read:
            self.assertEqual(binding.observations()["stock"][str(PARTICLES)], 37)
            read.assert_called_once_with(ITEM_RECIPES[303001], float("inf"))

    def test_order_only_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = PlanStore(Path(tmp) / "plans", Path(tmp) / "progress")
            task = Mock(config={"自动交付订单": True})
            task.active_time.return_value = 0
            card = Mock(tier=2)
            order = Mock(item=1200001, quantity=2)
            with (
                patch.object(task_module, "PlanStore", return_value=store),
                patch.object(task_module, "terminal_store", TerminalStore(Path(tmp) / "terminal.json")),
                patch.object(task_module, "claim_production_buildings", return_value=True),
                patch(
                    "src.home.planning.execution.order_executor.planning_order_cards",
                    return_value=[(1, card, order)],
                ) as read,
                patch("src.home.planning.execution.order_executor.submit_planned_order", return_value=True) as submit,
                patch.object(HomeReader, "scan_inventory", return_value={1200001: 2}),
                patch.object(
                    HomeReader,
                    "scan_facilities",
                    return_value={"slots": {}, "capacity": {}, "buildings": {}, "unavailable": frozenset()},
                ),
            ):
                task_module.HomePlannerTask._run_plans(task)
            read.assert_called_once()
            submit.assert_called_once_with(read.call_args.args[0], 2, order)

    def test_interleaved_visits_do_not_delay_downstream(self):
        index = RecipeIndex(
            [
                Recipe("f", "flour", {"wheat": 1}, ("mill",), seconds=40),
                Recipe("b", "bread", {"flour": 1}, ("oven",), seconds=120),
            ]
        )
        facts = {
            "stock": {"wheat": 1, "flour": 0, "bread": 0},
            "slots": {"mill": ["m"], "oven": ["o"]},
            "capacity": {("mill", "f"): 1, ("oven", "b"): 1},
        }
        state = HomeState("acct", lambda scope: {"stock": {}} if scope else facts)
        planner = DefaultPlanner()
        calls = []
        seconds = [0]

        def execute(action):
            key = action.module, action.behavior
            calls.append((seconds[0], key))
            if key == HATCH_COLLECT:
                seconds[0] += 25
            return ActionResult(action.id, "SUCCESS", 1)

        task = Mock()
        task.active_time.side_effect = lambda: seconds[0]
        task.loop.return_value = [None]
        task.sleep.side_effect = lambda delay: seconds.__setitem__(0, seconds[0] + delay)
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Ledger("acct", {"p": (Demand("goal", "bread", 1),)}, NOW, Path(tmp))
            engine = Engine(
                state,
                index,
                ledger,
                planner,
                execute,
                clock=lambda: NOW + timedelta(seconds=seconds[0]),
                timer=task.active_time,
                daily=(Action(*FARM_ADD_SEEDS), Action(*HATCH_COLLECT)),
            )
            engine.run(task)
        self.assertEqual(
            calls,
            [
                (0, ("mill", "produce")),
                (0, HATCH_COLLECT),
                (25, FARM_ADD_SEEDS),
                (40.0, PRODUCTION_COLLECT),
                (40.0, ("oven", "produce")),
            ],
        )
        self.assertEqual(engine.run_state.timings["hatch.collect"], 28.25)
        self.assertEqual(ledger.records["goal"]["remaining"], 0)

    def test_idle_visit_inserts_when_waiting_and_returns_to_production_when_ready(self):
        from src.home.planning.runtime.registry import RANCH_COLLECT

        index = RecipeIndex(
            [
                Recipe("f", "flour", {"wheat": 1}, ("mill",), seconds=10),
                Recipe("b", "bread", {"flour": 1}, ("oven",), seconds=10),
            ]
        )
        facts = {
            "stock": {"wheat": 1, "flour": 0, "bread": 0},
            "slots": {"mill": ["m"], "oven": ["o"]},
            "capacity": {("mill", "f"): 1, ("oven", "b"): 1},
        }
        state = HomeState("acct", lambda scope: {"stock": {}} if scope else facts)
        planner = DefaultPlanner()
        calls = []
        seconds = [0]

        def execute(action):
            key = action.module, action.behavior
            calls.append((seconds[0], key))
            if key == RANCH_COLLECT:
                # Takes 15s (> 10s mill wait): completes without interruption,
                # then mill is ready so production resumes before HATCH_COLLECT.
                seconds[0] += 15
            return ActionResult(action.id, "SUCCESS", 1)

        task = Mock()
        task.active_time.side_effect = lambda: seconds[0]
        task.loop.return_value = [None]
        task.sleep.side_effect = lambda delay: seconds.__setitem__(0, seconds[0] + delay)
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Ledger("acct", {"p": (Demand("goal", "bread", 1),)}, NOW, Path(tmp))
            engine = Engine(
                state,
                index,
                ledger,
                planner,
                execute,
                clock=lambda: NOW + timedelta(seconds=seconds[0]),
                timer=task.active_time,
                daily=(Action(*RANCH_COLLECT), Action(*HATCH_COLLECT)),
            )
            engine.run(task)
        self.assertEqual(
            calls,
            [
                (0, ("mill", "produce")),
                (0, RANCH_COLLECT),
                (15, PRODUCTION_COLLECT),
                (15, ("oven", "produce")),
                (15, HATCH_COLLECT),
            ],
        )
        self.assertEqual(ledger.records["goal"]["remaining"], 0)

    def test_manual_visit_satisfies_automatic_visit(self):
        planner = DefaultPlanner()
        requests = ActionRequests(MANUAL_ACTIONS)
        registry = ActionRegistry()
        seen = []

        def handler(action):
            seen.append(action.module)
            return ActionResult(action.id, "SUCCESS", 1)

        registry.register(*HATCH_COLLECT, handler)
        registry.register(*FARM_ADD_SEEDS, handler)
        ticket = requests.submit(*HATCH_COLLECT)
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Ledger("a", {}, NOW, Path(tmp))
            state = HomeState("a", lambda scope: {"stock": {}, "slots": {}, "capacity": {}})
            Engine(
                state,
                RecipeIndex([]),
                ledger,
                planner,
                registry,
                requests=requests,
                daily=(Action(*HATCH_COLLECT), Action(*FARM_ADD_SEEDS)),
            ).run(Mock())
        self.assertEqual(ticket.result().status, "SUCCESS")
        self.assertEqual(seen, ["hatch", "farm"])

    def test_daily_only_run_skips_scans_and_saves_account_timings(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = PlanStore(Path(tmp) / "plans", Path(tmp) / "progress")
            task = Mock(config={"自动添加种子": True})
            task.active_time.side_effect = [5, 15]
            with (
                patch.object(task_module, "PlanStore", return_value=store),
                patch.object(task_module, "terminal_store", TerminalStore(Path(tmp) / "terminal.json")),
                patch.object(HomeReader, "scan_inventory") as scan,
            ):
                task_module.HomePlannerTask._run_plans(task)
            scan.assert_not_called()
            task.click.assert_called_once()
            self.assertIsNone(task.action_requests)
            self.assertEqual(store.read_progress("default")["visit_seconds"]["farm.add_seeds"], 15.2)
            self.assertNotIn("visit_seconds", store.read_progress("other"))

    def test_manual_controls_queue_without_clicking_game(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = PlanStore(Path(tmp) / "plans", Path(tmp) / "progress")
            task = Mock(config={}, action_requests=ActionRequests(MANUAL_ACTIONS))
            tab = HomeTerminalTab(
                TerminalStore(Path(tmp) / "terminal.json"), task_getter=lambda: task, plan_store=store
            )
            try:
                page = tab.planner
                page.show_steps()
                self.assertIs(page.stack.currentWidget(), page.steps)
                self.assertTrue(page.steps.isAncestorOf(page.manual_bar))
                self.assertFalse(page.manual_bar.isHidden())
                self.assertFalse(page.start_button.isEnabled())
                page.manual_kind.setCurrentIndex(1)
                page.manual_button.click()
                page.manual_button.click()
                action, ticket = task.action_requests.take()
                self.assertEqual((action.module, action.behavior), RANCH_COLLECT)
                self.assertFalse(task.action_requests.pending())
                task.click.assert_not_called()
                ticket.set_result(ActionResult(action.id, "SUCCESS", 1))
                page._sync_requests()
                self.assertFalse(page._tickets)
            finally:
                tab.close()
                tab.deleteLater()
                self.app.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def test_terminal_kiln_option_and_deferred_steps(self):
        from src.home.planning.runtime.progress import RunProgress

        index = RecipeIndex(
            [
                Recipe("convert", "dust", {"raw": 1}, ("elemental_kiln",), seconds=20),
                Recipe("craft", "target", {"dust": 1}, ("workbench",)),
            ]
        )
        facts = {
            "stock": {"dust": 0, "raw": 2},
            "slots": {"elemental_kiln": ["k"], "workbench": ["w"]},
            "capacity": {("elemental_kiln", "convert"): 2, ("workbench", "craft"): 2},
        }
        with tempfile.TemporaryDirectory() as tmp:
            for kiln in (False, True):
                ledger = Ledger("a", {"terminal": (Demand("req", "target", 2, allow_kiln=kiln),)}, NOW, Path(tmp))
                progress = RunProgress()
                engine = Engine(
                    HomeState("a", lambda scope: facts), index, ledger, DefaultPlanner(), Mock(), progress=progress
                )
                engine.replan(initial=True)
                self.assertEqual(bool(engine.queue), kiln)
                if kiln:
                    self.assertEqual(progress.view.planned[0].targets, ("target",))
                    self.assertEqual(progress.view.planned[0].action.params["item"], "dust")
                    self.assertEqual(progress.view.deferred, (("target", 2, "target"),))

    def test_long_term_does_not_wait_or_block_extra_and_collects_on_next_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            plans = PlanStore(Path(tmp) / "plans", Path(tmp) / "progress")
            plans.add_demand(PLAN_DAILY, "1200001", 20, scope="long_term", reset={"period": "daily", "time": "04:00"})
            store = TerminalStore(Path(tmp) / "terminal.json")
            task = Mock(config={"额外售价上限": 10000}, active_time=Mock(return_value=0.0))
            facts = {
                "stock": {"350000": 200, "1200001": 0},
                "slots": {"workbench": ["workbench#0:0"]},
                "capacity": {("workbench", "800001:0"): 5},
                "buildings": {"workbench": 1},
                "unavailable": ("workshop",),
            }

            def fake_observations(_self, scope=None):
                if scope in ("dispatch", "wait"):
                    return {"stock": {}}
                return facts

            def fake_produce(self_exec, action):
                self.assertTrue(action.best_effort)
                return ActionResult(action.id, "SUCCESS", action.params["quantity"])

            with (
                patch.object(task_module, "PlanStore", return_value=plans),
                patch.object(task_module, "terminal_store", store),
                patch.object(HomeReader, "scan_inventory", return_value={350000: 200, 1200001: 0}),
                patch.object(
                    HomeReader,
                    "scan_facilities",
                    return_value={
                        "slots": {"workbench": ("workbench#0:0",)},
                        "capacity": {("workbench", "800001:0"): 5},
                        "buildings": {"workbench": 1},
                        "unavailable": frozenset({"workshop"}),
                    },
                ),
                patch.object(ProductionExecutor, "before_action", return_value=None),
                patch.object(ProductionExecutor, "leave_buildings", return_value=None),
                patch.object(ProductionExecutor, "produce", fake_produce),
                patch.object(Engine, "wait_once", side_effect=AssertionError("long-term must not wait")),
                patch.object(task_module, "claim_production_buildings", return_value=True) as claim,
                patch.object(task_module, "run_extra", return_value=1234) as extra,
            ):
                task_module.HomePlannerTask._run_plans(task)
                claim.assert_called_once_with(task)
                extra.assert_called_once()
                latest = store.read()
                self.assertFalse(latest.running)
                self.assertFalse(latest.uncertain)
                self.assertFalse(latest.slots)

                # Next run claims again before scanning and clears persisted collect_on_start.
                task_module.HomePlannerTask._run_plans(task)
                self.assertEqual(claim.call_count, 2)
                self.assertEqual(extra.call_count, 2)

    def test_extra_only_claims_scans_and_skips_engine(self):
        with tempfile.TemporaryDirectory() as tmp:
            plans = PlanStore(Path(tmp) / "plans", Path(tmp) / "progress")
            store = TerminalStore(Path(tmp) / "terminal.json")
            task = Mock(config={"额外售价上限": 100000}, tr=lambda text: text)
            events = []

            def scan():
                events.append("scan")
                return {350000: 15}

            def extra(actions, ledger, latest, budget, limits, limit, report, *, stock_snapshot, before_start):
                events.append("extra")
                self.assertEqual(budget, 100000)
                self.assertEqual(stock_snapshot["350000"], 15)
                self.assertEqual(store.read().stock[350000], 15)
                self.assertIs(before_start.__self__, actions.reader.inventory)
                before_start()
                report(600)
                return 600

            with (
                patch.object(task_module, "PlanStore", return_value=plans),
                patch.object(task_module, "terminal_store", store),
                patch.object(task_module, "claim_production_buildings", side_effect=lambda _: events.append("claim")),
                patch("src.home.planning.execution.terminal.HomeInventory.scan", side_effect=scan),
                patch.object(task_module, "run_extra", side_effect=extra),
                patch.object(Engine, "run", side_effect=AssertionError("unexpected engine")),
            ):
                task_module.HomePlannerTask._run_plans(task)
            self.assertEqual(events, ["claim", "scan", "extra"])
            self.assertTrue(store.read().stale)
            self.assertEqual(task.progress.view.phase, "finished")
            self.assertIn("600/100000", task.progress.view.reason)

    def test_preview_and_run_share_reservations_rules_and_measured_capacity(self):
        with tempfile.TemporaryDirectory() as tmp:
            plans = PlanStore(Path(tmp) / "plans", Path(tmp) / "progress")
            terminal = TerminalStore(Path(tmp) / "terminal.json")
            counts = {350000: 200, 351000: 100, 313001: 120}
            with terminal.edit() as state:
                state.snapshot(counts)
                state.request(1200002, 4)
                state.queue_order("member", "op", 1200001, 3)
                state.rules[1200003] = Rule(10, 5)
                state.delivery[350000] = 20
            once = plans.add_demand(PLAN_ONCE, "1200002", 2, scope="short_term")
            plans.add_demand(
                PLAN_WEEKLY, "1200005", 3, scope="long_term", reset={"period": "weekly", "weekday": 1, "time": "04:00"}
            )
            daily = plans.add_demand(
                PLAN_DAILY, "1200003", 8, scope="long_term", reset={"period": "daily", "time": "04:00"}
            )
            account = "default"
            ledger = Ledger(account, {}, NOW, plans.progress_root)
            plans.save_run_progress(account, ledger, buildings={"workbench": 2}, rates={"workbench#1": 0.8})
            plans.save_run_progress(account, ledger)
            self.assertNotIn("rates", plans.read_progress("other"))
            task = Mock(config={"计划列表": "daily,once", "单槽上限": 9}, enabled=False, paused=False)
            tab = HomeTerminalTab(terminal, task_getter=lambda: task, plan_store=plans)
            try:
                before = {f: f.read_bytes() for f in Path(tmp).rglob("*.json")}
                with patch.object(DefaultPlanner, "plan", autospec=True, side_effect=DefaultPlanner.plan) as plan:
                    tab.planner._simulate(task.config)
                preview = plan.call_args.args[1]
                ctx = preview.context
                self.assertEqual(
                    {d.id for d in ctx.demands}, {once.demand_id, daily.demand_id, "term_0_1200002", "rule_1200003"}
                )
                self.assertEqual(ctx.snapshot.stock["350000"], 165)
                self.assertIn("1200001", ctx.disabled)
                self.assertEqual(len(ctx.snapshot.slots["workbench"]), 8)
                self.assertEqual(ctx.snapshot.capacity["workbench", "800002:0"], 9)
                self.assertEqual(preview.rates["workbench#1"], 0.8)
                self.assertEqual(before, {f: f.read_bytes() for f in Path(tmp).rglob("*.json")})

                def live(engine, owner):
                    self.assertEqual(engine.context().demands, ctx.demands)
                    self.assertEqual(engine.context().disabled, ctx.disabled)
                    self.assertEqual(engine.context().snapshot.stock["350000"], 165)
                    self.assertEqual(engine.run_state.rates["workbench#1"], 0.8)
                    engine.run_state.rates["workbench#1"] = 0.65

                with (
                    patch.object(task_module, "PlanStore", return_value=plans),
                    patch.object(task_module, "terminal_store", terminal),
                    patch.object(task_module, "claim_production_buildings", return_value=True),
                    patch.object(HomeReader, "scan_inventory", return_value=counts),
                    patch.object(
                        HomeReader,
                        "scan_facilities",
                        return_value={
                            "slots": {},
                            "capacity": {},
                            "buildings": {"workbench": 3},
                            "particles": 100,
                        },
                    ),
                    patch.object(Engine, "run", autospec=True, side_effect=live),
                ):
                    task_module.HomePlannerTask._run_plans(task)
                saved = plans.read_progress(account)
                self.assertEqual(saved["buildings"]["workbench"], 3)
                self.assertEqual(saved["rates"]["workbench#1"], 0.65)
            finally:
                tab.close()
                tab.deleteLater()
                self.app.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def test_plan_toggle_and_read_only_schedule_preview(self):
        from src.home.planning.runtime.progress import RunProgress

        with tempfile.TemporaryDirectory() as tmp:
            plans = PlanStore(Path(tmp) / "plans", Path(tmp) / "progress")
            plans.add_demand(PLAN_DAILY, "1200001", 6, scope="long_term", reset={"period": "daily", "time": "04:00"})
            terminal = TerminalStore(Path(tmp) / "terminal.json")
            with terminal.edit() as state:
                state.snapshot({350000: 200})
                state.request(1200001, 10)
            task = Mock(config={"单槽上限": 3}, enabled=False, paused=False, progress=RunProgress())
            tab = HomeTerminalTab(terminal, task_getter=lambda: task, plan_store=plans)
            try:
                page = tab.planner
                tab.tabs.set_current("home_planner")
                toggle = page.table.cellWidget(0, 8)
                self.assertTrue(toggle.isChecked())
                self.assertEqual(page.table.item(1, 8).text(), "—")
                toggle.click()
                self.assertFalse(plans.all_entries()[0].enabled)
                with patch("src.gui.home_planner_tab.start_task") as start:
                    page.preview_button.click()
                    self.assertIs(tab.pages.currentWidget(), page)
                    self.assertIs(page.stack.currentWidget(), page.steps)
                    self.assertFalse(page.extra_card.isHidden())
                    self.assertTrue(page.manual_bar.isHidden())
                    # Disabling the saved plan must leave the manual request in the preview.
                    self.assertEqual(sum(s.action.params["quantity"] for s, _, _ in page.steps.preview.timeline), 10)
                    self.assertFalse(page.steps.preview.shortages)
                    tab.state.requests.clear()
                    page.views.set_current("plans")
                    self.assertEqual(page.stack.currentIndex(), 0)
                    page.table.cellWidget(0, 8).click()
                    self.assertTrue(plans.all_entries()[0].enabled)
                    page.preview_button.click()
                    page.steps.render(task)
                    self.assertEqual([s.action.params["quantity"] for s, _, _ in page.steps.preview.timeline], [3, 3])
                    self.assertEqual(page.steps.table.rowCount(), 2)
                    plans.slot_limits(page._account()).set_manual("1200001", 2)
                    tab.tabs.set_current("home_planner")
                    page.preview_button.click()
                    self.assertEqual(
                        [s.action.params["quantity"] for s, _, _ in page.steps.preview.timeline], [2, 2, 2]
                    )
                    tab.state.stock.clear()
                    tab.tabs.set_current("home_planner")
                    page.preview_button.click()
                    self.assertTrue(page.steps.preview.shortages)
                    self.assertGreater(page.steps.table.rowCount(), 0)
                    start.assert_not_called()
                self.assertEqual(terminal.read().stock[350000], 200)
                task.enabled = True
                page.steps.render(task)
                self.assertIsNone(page.steps.preview)
                self.assertEqual(page.steps.table.rowCount(), 0)
            finally:
                tab.close()
                tab.deleteLater()
                self.app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
