"""Keep the planner, inventory and game controls independent of Qt task entries."""

import ast
import json
import unittest
from dataclasses import replace
from datetime import datetime
from importlib.util import resolve_name
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from src.home.planning.data.recipes import Recipe, RecipeIndex
from src.home.planning.data.state import HomeState
from src.home.planning.default_planner.planner import DefaultPlanner, Expansion
from src.home.planning.runtime.demand import Ledger
from src.home.planning.runtime.engine import Engine
from src.home.planning.runtime.models import Action, ActionResult, Demand, Share
from src.home.planning.runtime.plan_store import PlanStore, SlotLimits
from src.home.planning.runtime.progress import RunProgress
from src.home.planning.runtime.validator import validate_queue

SRC = Path(__file__).resolve().parents[1] / "src"
HOME = SRC / "home"


def imports(path):
    package = ".".join(path.parent.relative_to(SRC.parent).parts)
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from (name.name for name in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            yield from (f"{module}.{name.name}" for name in node.names)


class HomeDependencyTests(unittest.TestCase):
    def test_home_controls_never_depend_on_task_entries_or_calling_policies(self):
        for path in HOME.rglob("*.py"):
            forbidden = ["src.tasks", "src.gui"]
            if path.parent == HOME:
                forbidden.append("src.home.orders")
            if path.name in ("buildings.py", "production.py", "inventory.py", "workshop.py", "harvest.py", "forge.py"):
                forbidden.extend(("src.home.scheduler", "src.home.terminal"))
            for name in imports(path):
                with self.subTest(path=path.name, dependency=name):
                    self.assertFalse(any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden))

    def test_planning_needs_only_recipe_data_and_the_standard_library(self):
        import sys

        for name in imports(HOME / "planner.py"):
            self.assertTrue(name.startswith("src.data.home_") or name.split(".")[0] in sys.stdlib_module_names, name)

    def test_item_browser_does_not_load_game_automation(self):
        for name in imports(SRC / "gui" / "home_item_grid.py"):
            self.assertFalse(name.startswith(("src.home.", "src.tasks.")), name)

    def test_planning_layer_boundaries_and_super_queue_isolation(self):
        planning = HOME / "planning"
        for sub in ("default_planner", "runtime"):
            for path in (planning / sub).rglob("*.py"):
                for name in imports(path):
                    with self.subTest(path=str(path.relative_to(SRC)), dependency=name):
                        self.assertFalse(
                            name == "src.home.planning.execution" or name.startswith("src.home.planning.execution."),
                            f"{sub} must not depend on execution: {name}",
                        )
        for path in planning.rglob("*.py"):
            for name in imports(path):
                with self.subTest(path=str(path.relative_to(SRC)), dependency=name):
                    self.assertFalse(name == "src.super_queue" or name.startswith("src.super_queue."))
        for path in [HOME / "scheduler.py", *(SRC / "super_queue").rglob("*.py")]:
            for name in imports(path):
                with self.subTest(path=str(path.relative_to(SRC)), dependency=name):
                    self.assertFalse(
                        name == "src.home.planning" or name.startswith("src.home.planning."),
                        f"super_queue/scheduler must not depend on home.planning: {name}",
                    )


class PlannerRuntimeTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.now = datetime(2026, 1, 2, 12)
        self.demand = Demand("d", "bar", 2, "long_term", reset={"period": "daily", "time": "04:00"})
        self.action = Action(
            "forge", "produce", {"recipe": "r", "item": "bar", "quantity": 1, "instance": 0}, (Share("d", 1),)
        )

    def ledger(self):
        return Ledger("account", {"plan": [self.demand]}, self.now, self.root)

    def engine(self, ledger, execute):
        state = HomeState("account", Mock(side_effect=AssertionError("unexpected scan")))
        state.seed(
            {
                "stock": {"ore": 2, "bar": 0},
                "slots": {"forge": ("forge#0:0", "forge#1:0")},
                "capacity": {("forge", "r"): 1},
                "buildings": {"forge": 2},
            }
        )
        recipes = RecipeIndex([Recipe("r", "bar", {"ore": 1}, ("forge",))])
        return Engine(state, recipes, ledger, DefaultPlanner(), execute, clock=lambda: self.now)

    def test_unconfirmed_dispatch_leaves_disk_unchanged_and_can_restart(self):
        for outcome in ("UNKNOWN", "FAILED", RuntimeError(), KeyboardInterrupt()):
            with self.subTest(outcome=outcome):
                ledger = self.ledger()
                path = ledger.files["plan"][0]
                before = path.read_bytes()
                execute = Mock()
                engine = self.engine(ledger, execute)
                engine.queue = (self.action,)
                if isinstance(outcome, BaseException):
                    execute.side_effect = outcome
                    with self.assertRaises(type(outcome)):
                        engine.dispatch()
                else:
                    execute.return_value = ActionResult(self.action.id, outcome)
                    engine.dispatch()
                self.assertFalse(ledger.inflight)
                self.assertEqual(path.read_bytes(), before)
                self.assertEqual(ledger.records["d"]["remaining"], 2)
                restarted = self.ledger()
                restarted.begin(self.action)
                self.assertNotIn("paused", restarted.records["d"])
                self.assertEqual(path.read_bytes(), before)

    def test_legacy_journal_is_ignored_and_only_confirmed_progress_survives(self):
        path = self.ledger().files["plan"][0]
        doc = json.loads(path.read_bytes())
        doc.update(pending=[{"id": "old"}], settled={"old": 2})
        doc["demands"]["d"]["paused"] = True
        path.write_text(json.dumps(doc), encoding="utf8")
        ledger = self.ledger()
        action = Action("forge", "produce", {"quantity": 2}, (Share("d", 2),))
        ledger.begin(action)
        receipt = ActionResult(action.id, "PARTIAL", 1)
        self.assertTrue(ledger.settle(receipt))
        self.assertFalse(ledger.settle(receipt))
        saved = json.loads(path.read_bytes())
        self.assertFalse({"pending", "settled"} & saved.keys())
        self.assertNotIn("paused", saved["demands"]["d"])
        self.assertEqual(saved["last_settled_action_id"], action.id)
        restarted = self.ledger()
        self.assertEqual(restarted.records["d"]["remaining"], 1)
        self.assertEqual(restarted.pending_collection(), {"plan"})
        restarted.acknowledge_collection()
        self.assertFalse(self.ledger().pending_collection())

    def test_only_instance_capacity_can_be_allocated(self):
        ctx = self.engine(self.ledger(), Mock()).context()

        def another(**params):
            return Action("forge", "produce", {**self.action.params, **params}, self.action.shares)

        with self.assertRaisesRegex(ValueError, "explicit slot"):
            validate_queue(ctx, (another(slot="forge#0:0"),), set())
        with self.assertRaisesRegex(ValueError, "instance capacity"):
            validate_queue(ctx, (self.action, another()), set())
        validate_queue(ctx, (self.action, another(instance=1)), set())

    def test_final_batches_settle_on_enqueue_without_collection(self):
        for plan in ("once", "terminal"):
            with self.subTest(plan=plan):
                ledger = Ledger("account", {plan: [Demand("d", "bar", 2)]}, self.now, self.root)
                actions = []

                def execute(action):
                    actions.append(action.behavior)
                    return ActionResult(action.id, "SUCCESS", 1)

                engine = self.engine(ledger, execute)
                engine.run(None)
                self.assertEqual(actions, ["produce", "produce"])
                self.assertEqual(ledger.records["d"]["remaining"], 0)
                self.assertFalse(engine.completions or engine.ready_to_collect or engine.probes)
                self.assertEqual(engine.state.snapshot().stock["bar"], 0)

    def test_zero_second_batch_releases_slot_and_replans(self):
        ledger = Ledger("account", {"plan": [Demand("d", "bar", 2)]}, self.now, self.root)
        actions = []

        def execute(action):
            actions.append(action.behavior)
            self.assertLessEqual(len(actions), 3)
            return ActionResult(action.id, "SUCCESS", 1)

        engine = self.engine(ledger, execute)
        engine.state.update_building_slots("forge", 1, 0)
        engine.run(None)
        self.assertEqual(actions, ["produce", "collect", "produce"])
        self.assertEqual(ledger.records["d"]["remaining"], 0)
        self.assertFalse(engine.ready_to_collect or engine.slot_reuse or engine.completions)

    def test_unconfirmed_daily_visit_is_not_spent(self):
        from src.home.planning.runtime.registry import RANCH_COLLECT

        engine = self.engine(self.ledger(), Mock())
        action = Action(*RANCH_COLLECT, {})
        engine.run_state.daily[RANCH_COLLECT] = action
        engine._on_action_result(engine.context(), action, ActionResult(action.id, "UNKNOWN"))
        self.assertIn(RANCH_COLLECT, engine.run_state.daily)

    def test_cleanup_after_exception(self):
        engine = self.engine(self.ledger(), Mock())
        engine.monitor = Mock()
        engine.requests = Mock()
        engine.monitor.leave.side_effect = TimeoutError()
        engine.stopped = Mock(side_effect=ValueError("original"))
        engine.queue = (self.action,)
        with self.assertLogs(level="ERROR"), self.assertRaisesRegex(ValueError, "original"):
            engine.run(None)
        engine.requests.close.assert_called_once()
        self.assertTrue(engine.done)
        self.assertFalse(engine.queue or engine.wait)

    def test_plan_identity_and_limits(self):
        (self.root / "a.json").write_text(json.dumps({"plan_id": "b", "demands": []}))
        with self.assertRaisesRegex(ValueError, "plan_id"):
            PlanStore(self.root).load_entries("a")
        limits = SlotLimits(self.root / "limits.json")
        for manual in (0, 9):
            limits.set_manual("bar", manual)
            limits.observe("forge", "bar", 6, 3)
            limits.observe("forge", "bar", 6, 6)
            self.assertEqual(limits.limit("forge", "bar", 10), manual or 10)

    def test_finished_and_manual_collection(self):
        engine = self.engine(self.ledger(), Mock())
        engine.queue = (self.action,)
        progress = RunProgress()
        progress.publish(engine, "running")
        self.assertTrue(progress.view.planned)
        progress.publish(engine, "finished")
        self.assertFalse(progress.view.planned)
        engine.ready_to_collect.append(("bar", 1, "forge", None))
        engine.run_state.pending_collection = True
        action = engine._collect_action()
        engine.schedule_completion(action, ActionResult(action.id, "SUCCESS"))
        self.assertFalse(engine.run_state.pending_collection)

    def test_order_rejects_partial_intermediate_batch(self):
        ctx = self.engine(self.ledger(), Mock()).context()
        recipes = RecipeIndex(
            [Recipe("r", "bar", {"ore": 1}, ("forge",)), Recipe("mine", "ore", {"raw": 1}, ("forge",), 64)]
        )
        snap = replace(ctx.snapshot, capacity={("forge", "mine"): 64, ("forge", "r"): 128})
        trial = replace(ctx, snapshot=snap, recipes=recipes, progress={"d": dict(ctx.progress["d"], remaining=65)})
        order = replace(self.demand, scope="order")
        self.assertIsNone(Expansion(trial, order).feasible({"bar": 0, "ore": 0, "raw": 1}))

    def test_large_intermediate_batch(self):
        ctx = self.engine(self.ledger(), Mock()).context()
        recipes = RecipeIndex(
            [Recipe("r", "bar", {"ore": 1}, ("forge",)), Recipe("mine", "ore", {"raw": 1}, ("forge",), 64)]
        )
        snap = replace(ctx.snapshot, capacity={("forge", "mine"): 64, ("forge", "r"): 128})
        for stock in (0, 3):
            trial = replace(ctx, snapshot=snap, recipes=recipes, progress={"d": dict(ctx.progress["d"], remaining=111)})
            result = Expansion(trial, self.demand).feasible({"ore": stock, "raw": 1})
            self.assertEqual(sum(s.quantity for r, s, _ in result[1] if r.id == "r"), 64 + stock)

    def test_merchandise_spills_over_to_workbench(self):
        ctx = self.engine(self.ledger(), Mock()).context()
        recipes = RecipeIndex([Recipe("r_cork", "cork", {"wood": 1}, ("workshop", "workbench"), 1)])
        from collections import Counter

        from src.home.planning.runtime.models import MerchandiseDemand

        extra = MerchandiseDemand(
            "extra", "cork", 20, scope="extra", recipe_id="r_cork", unit_price=10, grade=1, budget=200
        )
        snap = replace(
            ctx.snapshot,
            stock={"wood": 50},
            slots={"workshop": ("workshop#0:0",), "workbench": ("workbench#0:0",)},
            capacity={("workshop", "r_cork"): 10, ("workbench", "r_cork"): 10},
        )
        trial = replace(
            ctx,
            snapshot=snap,
            recipes=recipes,
            demands=(extra,),
            progress={"extra": {"remaining": 20, "completed": 0}},
        )
        actions = DefaultPlanner._merchandise(trial, set(), (), Counter({"wood": 50}), Counter())
        self.assertEqual([a.module for a in actions], ["workshop", "workbench"])
        self.assertEqual([a.params["quantity"] for a in actions], [10, 10])

    def test_merchandise_skips_workbench_for_workshop_only_recipe(self):
        ctx = self.engine(self.ledger(), Mock()).context()
        recipes = RecipeIndex([Recipe("r_glass", "glass", {"sand": 1}, ("workshop",), 1)])
        from collections import Counter

        from src.home.planning.runtime.models import MerchandiseDemand

        extra = MerchandiseDemand(
            "extra", "glass", 10, scope="extra", recipe_id="r_glass", unit_price=10, grade=1, budget=200
        )
        snap = replace(
            ctx.snapshot,
            stock={"sand": 50},
            slots={"workbench": ("workbench#0:0",)},
            capacity={("workbench", "r_glass"): 10},
        )
        trial = replace(
            ctx,
            snapshot=snap,
            recipes=recipes,
            demands=(extra,),
            progress={"extra": {"remaining": 10, "completed": 0}},
        )
        actions = DefaultPlanner._merchandise(trial, set(), (), Counter({"sand": 50}), Counter())
        self.assertEqual(actions, ())
