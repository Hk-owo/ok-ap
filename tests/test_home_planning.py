import json
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from src.home.data.recipes import Recipe, RecipeIndex
from src.home.data.state import HomeState, MissingFacts
from src.home.default_planner.planner import DefaultPlanner
from src.home.execution.buildings import BuildingActions, catalog
from src.home.planning.demand import Ledger, cycle, load_plan
from src.home.planning.engine import Engine, run_home
from src.home.planning.loader import planner_package
from src.home.planning.models import Action, ActionResult, Demand, Event, QueueChange, Share

NOW = datetime(2026, 12, 15, 10)
DAILY = {"period": "daily", "time": "04:00"}


def long(key="mill", n=100):
    return Demand(key, "flour", n, "long_term", reset=DAILY)


class HomeTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.facts: dict[str, dict] = {
            "stock": {"wheat": 85, "flour": 5, "cream": 10, "bread": 0},
            "slots": {"mill": ["m1", "m2", "m3"], "kitchen": ["k1"]},
            "capacity": {("mill", "f"): 20, ("kitchen", "b"): 30},
        }
        self.index = RecipeIndex(
            [
                Recipe("f", "flour", {"wheat": 1}, ("mill",)),
                Recipe("b", "bread", {"flour": 2, "cream": 1}, ("kitchen",)),
            ]
        )
        self.reader = Mock(side_effect=lambda scope: self.facts)

    def engine(self, *demands, planner=None, account="a", now=NOW):
        ledger = Ledger(account, {"p": demands}, now, self.root)
        state = HomeState(account, self.reader)
        e = Engine(state, self.index, ledger, planner or DefaultPlanner(), Mock(), clock=lambda: now)
        e.replan(True)
        return e

    def test_snapshot(self):
        e = self.engine()
        old = e.state.snapshot()
        self.facts["stock"]["wheat"] = 4
        self.assertEqual(e.state.refresh_partial("x").version, 2)
        self.assertEqual(old.stock["wheat"], 85)
        with self.assertRaises(TypeError):
            old.stock["wheat"] = 1
        self.assertEqual(self.index.downstream["flour"], self.index.products["bread"])
        self.assertEqual(self.index.producers["b"], ("kitchen",))
        self.assertEqual(self.index.buildings["mill"], self.index.products["flour"])

    def test_unknown_refresh_once(self):
        del self.facts["stock"]["wheat"]
        with self.assertRaises(MissingFacts):
            self.engine(long())
        self.assertEqual(self.reader.call_count, 2)

    def test_capacity(self):
        e = self.engine(long())
        self.assertEqual(sum(a.params["quantity"] for a in e.queue), 60)
        self.assertEqual(e.ledger.records["mill"]["remaining"], 100)

    def test_chain_and_partial(self):
        d = Demand("bread", "bread", 10, "long_term", reset=DAILY)
        self.facts["stock"]["cream"] = 0
        self.assertFalse(self.engine(d).queue)
        self.facts["stock"]["cream"] = 10
        e = self.engine(d)
        a = e.queue[0]
        self.assertFalse(a.blocked)
        self.assertTrue(e.queue[-1].blocked)
        self.assertEqual(a.params["quantity"], 15)
        e.execute.return_value = ActionResult(a.id, "PARTIAL", 10)
        e.dispatch()
        a = e.queue[0]
        self.assertFalse(a.blocked)
        self.assertTrue(e.queue[-1].blocked)
        self.assertEqual(a.params["quantity"], 5)
        e.execute.return_value = ActionResult(a.id, "SUCCESS", 5)
        e.dispatch()
        self.assertTrue(e.queue and all(a.blocked for a in e.queue))
        self.assertTrue(self.engine(d).queue[0].blocked)
        self.facts["stock"]["flour"] = 20
        e.replan()
        self.assertEqual(e.queue[0].params["item"], "bread")
        self.assertEqual(e.ledger.records["bread"]["remaining"], 10)

    def test_cycle_branch(self):
        self.facts["capacity"]["mill", "loop"] = 20
        self.facts["stock"]["flour"] = 0
        self.index = RecipeIndex([Recipe("loop", "flour", {"bread": 1}, ("mill",)), *self.index.recipes.values()])
        e = self.engine(Demand("x", "bread", 2))
        self.assertEqual(e.queue[0].params["recipe"], "f")

    def test_merged_and_duplicate(self):
        e = self.engine(long("l", 10), Demand("s", "flour", 10))
        (a,) = e.queue
        result = ActionResult(a.id, "PARTIAL", 12)
        e.execute.return_value = result
        e.dispatch()
        self.assertFalse(e.ledger.settle(result))
        self.assertEqual(e.ledger.records["l"]["completed"], 2)
        self.assertEqual(e.ledger.records["s"]["completed"], 10)
        self.assertEqual(self.engine(long("l", 10)).ledger.records["l"]["remaining"], 8)

    def test_crash_and_account(self):
        e = self.engine(long())
        e.ledger.begin(e.queue[0])
        self.assertFalse(self.engine(long()).queue)
        self.assertTrue(self.engine(long(), account="b").queue)
        self.assertTrue(self.engine(long(), now=datetime(2027, 1, 3)).queue)

    def test_corrupt_file(self):
        e = self.engine(long())
        path = e.ledger.files["p"][0]
        path.write_text("bad", encoding="utf8")
        with self.assertRaises(ValueError):
            self.engine(long())
        self.assertEqual(path.read_text(), "bad")

    def test_disk_error(self):
        e = self.engine(long())
        with patch("src.home.planning.demand.os.replace", side_effect=OSError), self.assertRaises(OSError):
            e.dispatch()
        e.execute.assert_not_called()
        with self.assertRaises(ValueError):
            e.dispatch()

    def test_unknown_and_independent(self):
        e = self.engine(long("l", 1), Demand("s", "bread", 1))
        e.queue = tuple(sorted(e.queue, key=lambda a: a.module != "mill"))
        e.execute.return_value = ActionResult("wrong", "SUCCESS", 500)
        e.dispatch()
        self.assertTrue(e.ledger.records["l"]["paused"])
        self.assertEqual(e.queue[0].module, "kitchen")

    def test_failed(self):
        e = self.engine(long())
        e.execute.return_value = ActionResult(e.queue[0].id, "FAILED")
        e.dispatch()
        self.assertTrue(e.done)
        self.assertEqual(e.ledger.records["mill"]["completed"], 0)

    def test_clock(self):
        self.assertEqual(
            cycle({"period": "monthly", "time": "04:00", "day": 31}, datetime(2026, 3, 1)), "2026-02-28T04:00:00"
        )
        self.assertEqual(cycle({"period": "weekly", "time": "04:00", "weekday": 1}, NOW), "2026-12-14T04:00:00")
        self.assertEqual(
            cycle({"period": "interval_days", "days": 3, "start_date": "2026-12-01", "time": "04:00"}, NOW),
            "2026-12-13T04:00:00",
        )
        e = self.engine(long())
        a = e.queue[0]
        e.execute.return_value = ActionResult(a.id, "SUCCESS", 20)
        e.clock = lambda: datetime(2026, 12, 16, 4)
        e.dispatch()
        self.assertEqual(e.ledger.records["mill"]["completed"], 0)
        with self.assertRaises(ValueError):
            e.ledger.reset(NOW)

    def test_json(self):
        path = self.root / "p.json"
        row = {"type": "produce", "id": "a", "item": "flour", "quantity": 2, "scope": "short_term"}
        path.write_text(json.dumps({"plan_id": "p", "demands": [row]}))
        self.assertEqual(load_plan(path)[1][0].quantity, 2)
        with self.assertRaises(ValueError):
            load_plan(path, {"bread"})
        path.write_text(json.dumps({"plan_id": "p", "demands": [row, row]}))
        with self.assertRaises(ValueError):
            load_plan(path)

    def test_package(self):
        with planner_package() as p:
            self.assertIsInstance(p, DefaultPlanner)
        path = self.root / "custom"
        path.mkdir()
        with self.assertRaises(ValueError), planner_package("custom", self.root):
            self.fail()
        (path / "meta.py").write_text("META={'api_version':2}")
        with self.assertRaises(ValueError), planner_package("custom", self.root):
            self.fail()

    def test_changes(self):
        e = self.engine()
        a = Action("hatch", "collect")
        b = Action("field", "collect")
        e.apply(QueueChange("APPEND", (a,)))
        e.apply(QueueChange("PREPEND", (b, a)))
        e.apply(QueueChange("KEEP"))
        self.assertEqual(e.queue, (b, a))
        with self.assertRaises(ValueError):
            e.apply(QueueChange("REPLACE", (a, a)))
        self.assertEqual(e.queue, (b, a))
        e.apply(QueueChange("REMOVE", ids=(a.id,)))
        self.assertEqual(e.queue, (b,))
        e.apply(QueueChange("REPLACE", (a,)))
        self.assertEqual(e.queue, (a,))
        e.apply(QueueChange("REPLAN"))
        self.assertFalse(e.queue)
        e.apply(QueueChange("WAIT", timeout=5))
        task = Mock()
        task.loop.return_value = []
        e.wait_once(task)
        task.loop.assert_called_once_with(time_out=5, yield_frame=False, raise_if_time_out=False)
        self.assertTrue(e.done)

    def test_events_and_hatch(self):
        e = self.engine()
        event = Event("egg", "READY", "hatch")
        self.assertEqual(e.edges.next([event]), event)
        self.assertIsNone(e.edges.next(None))
        self.assertIsNone(e.edges.next([event]))
        e.edges.next([])
        self.assertEqual(e.edges.next([event]), event)
        hatch = Mock()
        run = BuildingActions(Mock(), self.index, {}, hatch=hatch)
        self.assertEqual(run(Action("hatch", "collect")).status, "SUCCESS")
        hatch.run.assert_called_once()

    def test_order_once(self):
        d = Demand("o", "flour", 2, "order")
        orders = Mock(return_value=[("card", d), ("card", d)])
        action = Mock(side_effect=lambda a: ActionResult(a.id, "SUCCESS", 2))
        run_home(Mock(), "a", self.reader, self.index, action, read_orders=orders, progress_root=self.root)
        orders.assert_called_once()
        action.assert_called_once()
        self.assertEqual(action.call_args.args[0].behavior, "submit")

    def test_invalid_change(self):
        e = self.engine(long())
        old = e.queue
        a = Action(
            "mill", "produce", {"slot": "m1", "quantity": 21, "item": "flour", "recipe": "f"}, (Share("mill", 21),)
        )
        with self.assertRaises(ValueError):
            e.apply(QueueChange("REPLACE", (a,)))
        self.assertEqual(e.queue, old)

    def test_pending_cross_plan_partial_recovery(self):
        plans = {"one": (long("a", 5),), "two": (long("b", 5),)}
        ledger = Ledger("a", plans, NOW, self.root)
        action = Action("mill", "produce", {"quantity": 10, "item": "flour"}, (Share("a", 5), Share("b", 5)))
        ledger.begin(action)
        restored = Ledger("a", plans, NOW, self.root)
        restored.recover(lambda _: None)
        self.assertTrue(restored.records["b"]["paused"])
        verify = Mock(return_value=7)
        restored.recover(verify)
        restored.recover(verify)
        verify.assert_called_once()
        saved = Ledger("a", plans, NOW, self.root)
        self.assertEqual([r["completed"] for r in saved.records.values()], [5, 2])
        self.assertFalse(saved.records["a"]["paused"])

    def test_order_competition(self):
        self.facts["stock"]["flour"] = 10
        self.facts["stock"]["wheat"] = 0
        e = self.engine(
            *(Demand(k, "flour", n, "order", weight=w) for k, n, w in (("a", 6, 10), ("b", 5, 9), ("c", 5, 9)))
        )
        self.assertEqual({a.shares[0].demand for a in e.queue}, {"b", "c"})

    def test_derived_order(self):
        e = self.engine(Demand("o", "flour", 9, "order"))
        a = e.queue[0]
        self.assertFalse(a.blocked)
        self.assertTrue(e.queue[-1].blocked)
        self.assertEqual(a.params["quantity"], 4)
        e.execute.return_value = ActionResult(a.id, "SUCCESS", 4)
        e.dispatch()
        self.assertTrue(e.queue and all(a.blocked for a in e.queue))
        self.assertEqual(e.ledger.records["o"]["remaining"], 9)
        self.facts["stock"]["flour"] = 9
        e.replan()
        self.assertEqual(e.queue[0].behavior, "submit")

    def test_action_binding(self):
        board = Mock()
        order = Mock(item=1200001, quantity=3)
        board.planning_cards.return_value = [(1, Mock(tier=2), order)]
        panel = Mock()
        panel.wait_queue.return_value = (object(), 2)
        panel.start_batch.return_value.quantity = 2
        binding = BuildingActions(
            Mock(), catalog(), {("workbench", "800001:0"): 20}, board=board, panel=lambda _: nullcontext(panel)
        )
        _, d = next(binding.read_orders())
        self.assertEqual(d.item, "1200001")
        board.planning_cards.assert_called_once()
        board.submit_planned.assert_not_called()
        a = Action("workbench", "produce", {"quantity": 3, "recipe": "800001:0", "item": d.item}, (Share(d.id, 3),))
        self.assertEqual(binding(a), ActionResult(a.id, "PARTIAL", 2))
        panel.start_batch.assert_called_once()
        self.assertEqual(panel.start_batch.call_args.kwargs["expected_free"], 2)
        result = binding(Action("orders", "submit", {"quantity": 3, "item": d.item}, (Share(d.id, 3),)))
        self.assertEqual(result.confirmed, 3)
        board.submit_planned.assert_called_once_with(2, order)

    def test_wait_stop(self):
        self.facts["slots"]["mill"] = []
        e = self.engine(Demand("s", "flour", 3))
        e.notify("QUEUE_EMPTY")
        self.assertTrue(e.wait)
        task = Mock()
        task.loop.return_value = [None]
        e.stopped = lambda: True
        e.wait_once(task)
        task.sleep.assert_not_called()
        e = self.engine(long())
        e.notify("QUEUE_EMPTY")
        self.assertIsNone(e.wait)

    def test_action_exception(self):
        e = self.engine(long())
        e.execute.side_effect = RuntimeError("lost acknowledgement")
        with self.assertRaises(RuntimeError):
            e.dispatch()
        self.assertTrue(e.ledger.records["mill"]["paused"])
        self.assertFalse(self.engine(long()).queue)

    def test_account_change(self):
        e = self.engine(long())
        self.reader.side_effect = lambda scope: {**self.facts, "account": "switched"}
        with self.assertRaises(RuntimeError):
            e.observe("dispatch")
        e.execute.assert_not_called()

    def test_real_package_entry(self):
        path = self.root / "custom"
        path.mkdir()
        (path / "meta.py").write_text(
            "from .planner import Planner\nMETA = dict(name='test',author='test',version='1',api_version=1,planner=Planner)"
        )
        (path / "planner.py").write_text(
            "from src.home.default_planner.planner import DefaultPlanner\nclass Planner(DefaultPlanner): pass"
        )
        with planner_package("custom", self.root) as planner:
            self.assertEqual(type(planner).__name__, "Planner")

    def test_full_run(self):
        e = self.engine(Demand("s", "bread", 4), long("l", 2))
        self.facts["stock"]["wheat"] = 3

        results = []

        def confirm(action):
            results.append(action.params["item"])
            if len(results) > 2:
                self.fail("duplicate action")
            if action.module == "mill":
                self.facts["stock"].update(wheat=0, flour=8)
            return ActionResult(action.id, "SUCCESS", action.params["quantity"])

        e.execute.side_effect = confirm
        e.run(Mock())
        self.assertEqual(results, ["flour", "bread"])
        self.assertEqual(e.ledger.records["s"]["remaining"], 0)
        self.assertEqual(e.ledger.records["l"]["remaining"], 2)

    def test_after_confirmation_write_failure(self):
        e = self.engine(long())
        a = e.queue[0]
        e.ledger.begin(a)
        with patch("src.home.planning.demand.os.replace", side_effect=OSError), self.assertRaises(OSError):
            e.ledger.settle(ActionResult(a.id, "SUCCESS", a.params["quantity"]))
        recovered = self.engine(long())
        self.assertFalse(recovered.queue)
        self.assertTrue(recovered.ledger.records["mill"]["paused"])

    def test_deferred_dispatch_guard(self):
        self.facts["slots"]["mill"] = []
        e = self.engine(Demand("s", "flour", 5))
        self.assertTrue(e.queue[0].blocked)
        with self.assertRaises(ValueError):
            e.dispatch()
        e.execute.assert_not_called()
        e.notify("QUEUE_BLOCKED")
        self.assertEqual(e.wait.timeout, 60)
        self.facts["slots"]["mill"] = ["m1"]
        e.observe("wait")
        self.assertIsNone(e.wait)
        self.assertFalse(e.queue[0].blocked)

    def test_deferred_reorder(self):
        self.facts["slots"]["mill"] = []
        e = self.engine(Demand("s", "flour", 5), Demand("independent", "bread", 1))
        e.replace(reversed(e.queue))
        self.assertTrue(e.queue[0].blocked)
        e.notify("QUEUE_BLOCKED")
        self.assertEqual(e.queue[0].module, "kitchen")
        self.assertTrue(e.queue[1].blocked)

    def test_sibling_alternative(self):
        self.index = RecipeIndex(
            [
                Recipe("a", "flour", {"wheat": 1}, ("mill",)),
                Recipe("b", "flour", {"rice": 1}, ("mill",)),
                Recipe("c", "cream", {"wheat": 1}, ("mill",)),
                Recipe("d", "bread", {"flour": 1, "cream": 1}, ("kitchen",)),
            ]
        )
        self.facts["stock"].update(wheat=1, rice=1, flour=0, cream=0)
        self.facts["capacity"] = {(r.buildings[0], r.id): 10 for r in self.index.recipes.values()}
        e = self.engine(Demand("s", "bread", 1))
        self.assertEqual({a.params["recipe"] for a in e.queue if not a.blocked}, {"b", "c"})
        self.assertEqual(e.queue[-1].params["recipe"], "d")

    def test_alternative_preserves_lower_tier(self):
        self.index = RecipeIndex(
            [
                Recipe("a", "flour", {"wheat": 1}, ("mill",)),
                Recipe("b", "flour", {"rice": 1}, ("mill",)),
                Recipe("c", "cream", {"wheat": 1}, ("mill",)),
            ]
        )
        self.facts["stock"].update(wheat=1, rice=1)
        self.facts["capacity"] = {("mill", r): 10 for r in "abc"}
        e = self.engine(Demand("s", "flour", 1), Demand("l", "cream", 1, "long_term", 999, reset=DAILY))
        self.assertEqual({a.params["recipe"] for a in e.queue}, {"b", "c"})
        self.assertEqual(sum(a.params["quantity"] for a in e.queue), 2)

    def test_confirmed_route_reader(self):
        inventory = Mock()
        inventory.scan.return_value = {350000: 15}
        panel = Mock()
        panel.wait_queue.return_value = (object(), 3)
        index = catalog()
        binding = BuildingActions(
            Mock(), index, {("workbench", "800001:0"): 20}, inventory=inventory, panel=lambda _: nullcontext(panel)
        )
        facts = binding.observations()
        inventory.scan.assert_called_once_with()
        self.assertEqual(facts["stock"]["350000"], 15)
        self.assertEqual(facts["stock"]["1200001"], 0)
        self.assertEqual(len(facts["slots"]["workbench"]), 3)
        self.assertIn("workshop", facts["unavailable"])
        self.assertEqual(index.recipes["800001:0"].inputs, {"350000": 5})
        panel.start_batch.assert_not_called()

    def test_same_run_and_restart(self):
        e = self.engine(long())
        shared = e.context().snapshot
        self.assertIs(e.context().snapshot, shared)
        e.replan()
        self.assertEqual(e.context().snapshot.run_id, shared.run_id)
        fresh = self.engine(long())
        self.assertNotEqual(fresh.context().snapshot.run_id, shared.run_id)
        self.assertEqual([c.args for c in self.reader.call_args_list], [(None,), ("planning",), (None,)])

    def test_settlement_visible_before_callback(self):
        planner = DefaultPlanner()
        e = self.engine(long("l", 3), planner=planner)
        action = e.queue[0]
        path = e.ledger.files["p"][0]

        def callback(ctx, a, result):
            saved = json.loads(path.read_text(encoding="utf8"))
            self.assertEqual(saved["demands"]["l"]["completed"], 2)
            self.assertEqual(ctx.progress["l"]["completed"], 2)
            self.assertFalse(saved["pending"])
            self.assertEqual(a.id, result.id)
            return QueueChange("STOP")

        planner.on_action_result = Mock(side_effect=callback)
        e.execute.return_value = ActionResult(action.id, "PARTIAL", 2)
        e.dispatch()
        self.assertFalse(e.ledger.settle(e.execute.return_value))
        planner.on_action_result.assert_called_once()

    def test_invalid_package_before_scan(self):
        read_orders = Mock()
        execute = Mock()
        with self.assertRaises(ValueError):
            run_home(
                Mock(),
                "a",
                self.reader,
                self.index,
                execute,
                package="missing-" + self.root.name,
                read_orders=read_orders,
                progress_root=self.root,
            )
        read_orders.assert_not_called()
        self.reader.assert_not_called()
        execute.assert_not_called()

    def test_event_insert_only_on_edge(self):
        planner = DefaultPlanner()
        e = self.engine(planner=planner)
        event = Event("egg", "READY", "hatch")
        planner.detect_events = Mock(return_value=[event])
        planner.on_event = Mock(side_effect=lambda ctx, ev: QueueChange("PREPEND", (Action("hatch", "collect"),)))
        e.observe("wait")
        e.observe("wait")
        planner.on_event.assert_called_once()
        self.assertEqual(len(e.queue), 1)
        planner.detect_events.return_value = None
        e.observe("wait")
        planner.detect_events.return_value = [event]
        e.observe("wait")
        planner.on_event.assert_called_once()
        planner.detect_events.return_value = []
        e.observe("wait")
        planner.detect_events.return_value = [event]
        e.observe("wait")
        self.assertEqual(planner.on_event.call_count, 2)
        self.assertEqual(len(e.queue), 1)

    def test_action_registry_contract(self):
        from src.home.planning.registry import BUY_SEEDS, FARM_COLLECT, HATCH_INCUBATE, ActionRegistry

        e = self.engine()
        registry = ActionRegistry()
        e.execute = registry
        collect = Action(*FARM_COLLECT)
        handler = Mock(return_value=ActionResult(collect.id, "SUCCESS", 1))
        registry.register(*FARM_COLLECT, handler)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            registry.register(*FARM_COLLECT, handler)
        e.replace((collect,))
        with self.assertRaisesRegex(ValueError, "shop.buy_seeds"):
            e.apply(QueueChange("APPEND", (Action(*BUY_SEEDS),)))
        self.assertEqual(e.queue, (collect,))
        handler.assert_not_called()
        e.dispatch()
        handler.assert_called_once_with(collect)
        with self.assertRaisesRegex(ValueError, "hatch.incubate"):
            registry.resolve(Action(*HATCH_INCUBATE))

    def test_registry_routes_by_module_and_behavior(self):
        from src.home.planning.registry import HATCH_COLLECT, HATCH_INCUBATE, RANCH_COLLECT, ActionRegistry

        registry = ActionRegistry()
        handlers = {}
        for key in (HATCH_COLLECT, HATCH_INCUBATE, RANCH_COLLECT):
            handlers[key] = Mock()
            registry.register(*key, handlers[key])
        for key, handler in handlers.items():
            self.assertIs(registry.resolve(Action(*key)), handler)
        with self.assertRaises(ValueError):
            registry(Action(*HATCH_COLLECT, params={"requires_stock": {}}))
        for handler in handlers.values():
            handler.assert_not_called()
