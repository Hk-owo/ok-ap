from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from src.home.planning.data.recipes import Recipe, RecipeIndex
from src.home.planning.data.state import HomeState
from src.home.planning.default_planner.planner import DefaultPlanner
from src.home.planning.execution.buildings import BuildingActions, catalog
from src.home.planning.runtime.demand import Ledger
from src.home.planning.runtime.engine import Engine
from src.home.planning.runtime.models import ActionResult, Demand
from src.home.planning.runtime.progress import RunProgress


class TimelineTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.now = datetime(2026, 12, 16, 12)
        self.facts = {
            "stock": {"raw": 6, "flour": 0, "bread": 0, "wood": 4, "board": 0},
            "slots": {"mill": ["mill#0:0"], "oven": ["oven#0:0"], "saw": ["saw#0:0"]},
            "capacity": {("mill", "f"): 2, ("oven", "b"): 6, ("saw", "s"): 4},
        }
        self.recipes = RecipeIndex(
            [
                Recipe("f", "flour", {"raw": 1}, ("mill",), seconds=5),
                Recipe("b", "bread", {"flour": 2}, ("oven",), seconds=20),
                Recipe("s", "board", {"wood": 1}, ("saw",), seconds=8),
            ]
        )

    def engine(self, *demands):
        ledger = Ledger("a", {"p": demands}, self.now, self.root)
        engine = Engine(
            HomeState("a", lambda _: self.facts),
            self.recipes,
            ledger,
            DefaultPlanner(),
            lambda a: ActionResult(a.id, "SUCCESS", a.params["quantity"]),
            progress=RunProgress(),
            clock=lambda: self.now,
        )
        engine.replan(initial=True)
        return engine

    def test_future_slot_reuse_no_virtual_credits(self):
        engine = self.engine(Demand("a", "bread", 3))
        rows = engine.progress.view.timeline
        self.assertEqual(
            [(s.action.module, (start - self.now).seconds, (end - self.now).seconds) for s, start, end in rows],
            [("mill", 0, 10), ("mill", 10, 20), ("oven", 10, 30), ("mill", 20, 30), ("oven", 30, 70)],
        )
        self.assertEqual(len(engine.queue), 1)
        self.assertEqual(engine.state.snapshot().stock["flour"], 0)
        self.assertFalse(engine.ledger.records["a"]["derived"])
        self.assertFalse(engine.progress.view.incomplete)

    def test_partial_repairs_only_related_chain(self):
        engine = self.engine(Demand("a", "bread", 3), Demand("b", "board", 4))
        other = engine.queue[1]
        engine.execute = lambda a: ActionResult(a.id, "PARTIAL", 1)
        engine.dispatch()
        self.assertIs(next(a for a in engine.queue if a.module == "saw"), other)
        self.assertEqual(engine.state.snapshot().stock["raw"], 5)
        self.assertEqual(
            sum(r.action.params["quantity"] for r in engine.planner.timeline.rows if r.action.module == "mill"), 5
        )

    def test_late_start_preserves_independent_dates(self):
        engine = self.engine(Demand("a", "bread", 3), Demand("b", "board", 4))
        before = {r.action.module: r.end for r in engine.planner.timeline.rows}
        self.now += timedelta(seconds=7)
        engine.dispatch()
        after = {r.action.module: r.end for r in engine.planner.timeline.rows}
        self.assertEqual(after["saw"], before["saw"])
        self.assertEqual(after["oven"], before["oven"] + timedelta(seconds=7))

    def test_critical_branch_first_reduces_final_finish(self):
        self.recipes = RecipeIndex(
            [
                Recipe("a", "board", {"wood": 1}, ("mill",), seconds=10),
                Recipe("f", "flour", {"raw": 1}, ("mill",), seconds=5),
                Recipe("b", "bread", {"flour": 1}, ("oven",), seconds=30),
            ]
        )
        self.facts["capacity"]["mill", "a"] = 1
        self.facts["slots"]["mill"].append("mill#0:1")
        engine = self.engine(Demand("a", "board", 1), Demand("b", "bread", 1))
        self.assertEqual(engine.queue[0].params["recipe"], "f")
        self.assertEqual(max(r.end for r in engine.planner.timeline.rows), self.now + timedelta(seconds=35))

    def test_two_scanned_instances_reach_two_actual_panel_calls(self):
        recipe = catalog().recipes["800001:0"]
        index = RecipeIndex([recipe])
        limits = {("workbench", recipe.id): 60}
        inventory = Mock()
        inventory.scan.return_value = {int(k): n * 60 for k, n in recipe.inputs.items()}
        binding = BuildingActions(Mock(), index, limits, inventory=inventory)
        binding.production.group_visits = True
        nav = Mock(MAX_SCROLLS=1)
        nav.cards.return_value = {(0, 0): "left", (0, 1): "right"}
        nav.scroll.return_value = True
        panel = Mock()
        panel.wait_queue.return_value = (object(), 4)
        panel.start_batch.side_effect = lambda r, n, **kw: Mock(quantity=n)
        ledger = Ledger("a", {"p": (Demand("d", recipe.item, 60),)}, self.now, self.root)
        engine = Engine(
            HomeState("a", binding.observations),
            index,
            ledger,
            DefaultPlanner(),
            binding.production.produce,
            clock=lambda: self.now,
        )
        with (
            patch("src.home.buildings.BuildingNavigator", return_value=nav),
            patch("src.home.production.ProductionPanel", return_value=panel),
            patch("src.home.planning.execution.buildings.ensure_building_list"),
            patch("src.home.planning.execution.production_executor.ensure_building_list"),
        ):
            engine.replan(initial=True)
            self.assertEqual([(a.params["instance"], a.params["quantity"]) for a in engine.queue], [(0, 30), (1, 30)])
            nav.open.reset_mock()
            engine.dispatch()
            engine.dispatch()
            self.assertEqual([c.args[1] for c in nav.open.call_args_list], ["right", "left"])
            self.assertEqual([c.args[1] for c in panel.start_batch.call_args_list], [30, 30])
            self.assertEqual(ledger.records["d"]["remaining"], 0)
