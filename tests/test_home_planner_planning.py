import json
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from src.home.planning.data.recipes import Recipe, RecipeIndex
from src.home.planning.data.state import HomeState, MissingFacts
from src.home.planning.default_planner.planner import DefaultPlanner
from src.home.planning.execution.buildings import BuildingActions, catalog
from src.home.planning.runtime.demand import Ledger, cycle, load_plan
from src.home.planning.runtime.engine import Engine
from src.home.planning.runtime.models import Action, ActionResult, Demand, Event, QueueChange, Share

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
        self.facts["stock"]["flour"] = 0
        e = self.engine(d)
        a = e.queue[0]
        self.assertEqual(len(e.queue), 1)
        self.assertFalse(a.blocked)
        self.assertNotIn("slot", a.params)
        self.assertEqual(a.params["quantity"], 20)
        e.execute.return_value = ActionResult(a.id, "PARTIAL", 10)
        e.dispatch()
        a = e.queue[0]
        self.assertEqual(len(e.queue), 1)
        self.assertFalse(a.blocked)
        self.assertEqual(a.params["quantity"], 10)
        e.execute.return_value = ActionResult(a.id, "SUCCESS", 10)
        e.dispatch()
        self.assertFalse(e.queue)
        self.assertFalse(e.run_state.waiting)
        self.assertFalse(self.engine(d).queue)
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

    def test_separate_optional_batch_and_duplicate_receipt(self):
        e = self.engine(long("l", 10), Demand("s", "flour", 10))
        required, a = e.queue
        self.assertFalse(required.best_effort)
        self.assertTrue(a.best_effort)
        e.execute.return_value = ActionResult(required.id, "SUCCESS", 10)
        e.dispatch()
        result = ActionResult(a.id, "PARTIAL", 2)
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
        with patch("src.home.planning.runtime.demand.os.replace", side_effect=OSError), self.assertRaises(OSError):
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

    def test_failed_optional_skips_rest_without_stopping_run(self):
        e = self.engine(long())
        e.execute.return_value = ActionResult(e.queue[0].id, "FAILED")
        e.dispatch()
        self.assertFalse(e.done)
        self.assertFalse(e.queue)
        self.assertEqual(e.ledger.records["mill"]["completed"], 0)
        e.replan(refresh=False)
        self.assertFalse(e.queue)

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

    def test_hatch_executor_collection(self):
        hatch = Mock()
        run = BuildingActions(Mock(), self.index, {}, hatch=hatch)
        self.assertEqual(run.collect_hatch(Action("hatch", "collect")).status, "SUCCESS")
        hatch.run.assert_called_once()

    def test_invalid_change(self):
        e = self.engine(long())
        old = e.queue
        a = Action(
            "mill", "produce", {"slot": "m1", "quantity": 21, "item": "flour", "recipe": "f"}, (Share("mill", 21),)
        )
        with self.assertRaises(ValueError):
            e.apply(QueueChange("REPLACE", (a,)))
        self.assertEqual(e.queue, old)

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
        self.assertEqual(len(e.queue), 1)
        self.assertFalse(a.blocked)
        self.assertNotIn("slot", a.params)
        self.assertTrue(e.run_state.waiting)
        self.assertEqual(a.params["quantity"], 4)
        e.execute.return_value = ActionResult(a.id, "SUCCESS", 4)
        e.dispatch()
        self.assertFalse(e.queue)
        self.assertTrue(e.run_state.waiting)
        self.assertEqual(e.ledger.records["o"]["remaining"], 9)
        self.facts["stock"]["flour"] = 9
        e.replan()
        self.assertEqual(e.queue[0].behavior, "submit")

    def test_action_binding(self):
        board = Mock()
        order = Mock(item=1200001, quantity=3)
        panel = Mock()
        panel.wait_queue.return_value = (object(), 2)
        panel.start_batch.return_value.quantity = 2
        binding = BuildingActions(
            Mock(), catalog(), {("workbench", "800001:0"): 20}, board=board, panel=lambda _: nullcontext(panel)
        )
        with (
            patch(
                "src.home.planning.execution.order_executor.planning_order_cards",
                return_value=[(1, Mock(tier=2), order)],
            ) as cards_mock,
            patch(
                "src.home.planning.execution.order_executor.submit_planned_order",
                return_value=True,
            ) as submit_mock,
        ):
            _, d = next(binding.read_orders())
            self.assertEqual(d.item, "1200001")
            cards_mock.assert_called_once()
            submit_mock.assert_not_called()
            a = Action("workbench", "produce", {"quantity": 3, "recipe": "800001:0", "item": d.item}, (Share(d.id, 3),))
            self.assertEqual(
                binding.produce(a),
                ActionResult(a.id, "PARTIAL", 2, observed_free_slots=("workbench", 0, 1)),
            )
            panel.start_batch.assert_called_once()
            self.assertEqual(panel.start_batch.call_args.kwargs["expected_free"], 2)
            result = binding.submit_order(
                Action("orders", "submit", {"quantity": 3, "item": d.item}, (Share(d.id, 3),))
            )
            self.assertEqual(result.confirmed, 3)
            submit_mock.assert_called_once_with(board, 2, order)

    def test_wait_stop(self):
        self.facts["slots"]["mill"] = []
        e = self.engine(Demand("s", "flour", 3))
        e.notify("QUEUE_EMPTY")  # Recheck the cached plan once.
        # First QUEUE_EMPTY on full slots tries a one-time production.collect to clear finished slots.
        e.notify("QUEUE_EMPTY")
        self.assertEqual([(a.module, a.behavior) for a in e.queue], [("production", "collect")])
        e.execute.return_value = ActionResult(e.queue[0].id, "SUCCESS", 1)
        e.dispatch()
        e.notify("QUEUE_EMPTY")  # Recheck the cached plan once.
        # Still no free slots after clearing: now enters long-interval silent wait.
        e.notify("QUEUE_EMPTY")
        self.assertTrue(e.wait)
        self.assertEqual(e.wait.check_interval, 30.0)
        self.assertEqual(e.wait.timeout, 60.0)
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

    def test_full_run(self):
        self.facts["stock"]["flour"] = 5
        self.facts["stock"]["wheat"] = 3
        e = self.engine(Demand("s", "bread", 4), long("l", 2))

        results = []

        def confirm(action):
            results.append(action.params["item"])
            if len(results) > 3:
                self.fail("duplicate action")
            if action.module == "mill":
                self.facts["stock"].update(wheat=0, flour=8)
            return ActionResult(action.id, "SUCCESS", action.params["quantity"])

        t = [0.0]
        task = Mock()
        task.active_time.side_effect = lambda: t[0]
        task.sleep.side_effect = lambda d: t.__setitem__(0, t[0] + d)
        task.loop.return_value = [None]
        e.execute.side_effect = confirm
        e.run(task)
        self.assertEqual(sorted(results), ["bread", "bread", "flour"])
        self.assertEqual(e.ledger.records["s"]["remaining"], 0)
        self.assertEqual(e.ledger.records["l"]["remaining"], 2)

    def test_after_confirmation_write_failure(self):
        e = self.engine(long())
        a = e.queue[0]
        e.ledger.begin(a)
        with patch("src.home.planning.runtime.demand.os.replace", side_effect=OSError), self.assertRaises(OSError):
            e.ledger.settle(ActionResult(a.id, "SUCCESS", a.params["quantity"]))
        recovered = self.engine(long())
        self.assertFalse(recovered.queue)
        self.assertTrue(recovered.ledger.records["mill"]["paused"])

    def test_deferred_dispatch_guard(self):
        self.facts["slots"]["mill"] = []
        e = self.engine(Demand("s", "flour", 5))
        self.assertFalse(e.queue)
        self.assertTrue(e.run_state.waiting)
        blocked = Action(
            "mill",
            "produce",
            {
                "item": "flour",
                "recipe": "f",
                "quantity": 5,
                "requires_stock": {"wheat": 5},
                "requires_slot": True,
            },
            (Share("s", 5),),
        )
        with self.assertRaises(ValueError):
            e.replace((blocked,))
        e.execute.assert_not_called()
        e.notify("QUEUE_EMPTY")  # Recheck the cached plan once.
        # First tries one-time production.collect to free finished slots.
        e.notify("QUEUE_EMPTY")
        self.assertEqual([(a.module, a.behavior) for a in e.queue], [("production", "collect")])
        e.execute.return_value = ActionResult(e.queue[0].id, "SUCCESS", 1)
        e.dispatch()
        e.notify("QUEUE_EMPTY")  # Recheck the cached plan once.
        # Still full after collect -> enters silent wait.
        e.notify("QUEUE_EMPTY")
        self.assertEqual(e.wait.check_interval, 30.0)
        self.assertEqual(e.wait.timeout, 60.0)
        self.facts["slots"]["mill"] = ["m1"]
        e.observe("wait")
        self.assertIsNone(e.wait)
        self.assertEqual(len(e.queue), 1)
        self.assertFalse(e.queue[0].blocked)
        self.assertNotIn("slot", e.queue[0].params)

    def test_deferred_reorder(self):
        self.facts["slots"]["mill"] = []
        e = self.engine(Demand("s", "flour", 5), Demand("independent", "bread", 1))
        self.assertTrue(e.run_state.waiting)
        self.assertEqual([(a.module, a.behavior) for a in e.queue], [("kitchen", "produce")])
        self.assertFalse(any(a.blocked for a in e.queue))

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
        self.assertEqual({a.params["recipe"] for a in e.queue}, {"b", "c"})
        self.assertTrue(e.run_state.waiting)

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
        self.assertEqual(binding.observations("dispatch"), {"stock": {}})
        self.assertEqual(binding.observations("wait"), {"stock": {}})
        inventory.scan.assert_called_once_with()
        self.assertEqual(facts["stock"]["350000"], 15)
        self.assertEqual(facts["stock"]["1200001"], 0)
        self.assertEqual(len(facts["slots"]["workbench"]), 3)
        self.assertIn("workshop", facts["unavailable"])
        self.assertEqual(index.recipes["800001:0"].inputs, {"350000": 5})
        from src.data.home_recipes import RECIPES_BY_ID

        self.assertEqual(index.recipes["800001:0"].seconds, RECIPES_BY_ID[800001].seconds)
        self.assertGreater(index.recipes["800001:0"].seconds, 0)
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

        e._on_action_result = Mock(side_effect=callback)
        e.execute.return_value = ActionResult(action.id, "PARTIAL", 2)
        e.dispatch()
        self.assertFalse(e.ledger.settle(e.execute.return_value))
        e._on_action_result.assert_called_once()

    def test_action_registry_contract(self):
        from src.home.planning.runtime.registry import FARM_ADD_SEEDS, FARM_COLLECT, HATCH_INCUBATE, ActionRegistry

        e = self.engine()
        registry = ActionRegistry()
        e.execute = registry
        collect = Action(*FARM_COLLECT)
        handler = Mock(return_value=ActionResult(collect.id, "SUCCESS", 1))
        registry.register(*FARM_COLLECT, handler)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            registry.register(*FARM_COLLECT, handler)
        e.replace((collect,))
        with self.assertRaisesRegex(ValueError, "farm.add_seeds"):
            e.apply(QueueChange("APPEND", (Action(*FARM_ADD_SEEDS),)))
        self.assertEqual(e.queue, (collect,))
        handler.assert_not_called()
        e.dispatch()
        handler.assert_called_once_with(collect)
        with self.assertRaisesRegex(ValueError, "hatch.incubate"):
            registry.resolve(Action(*HATCH_INCUBATE))

    def test_registry_routes_by_module_and_behavior(self):
        from src.home.planning.runtime.registry import HATCH_COLLECT, HATCH_INCUBATE, RANCH_COLLECT, ActionRegistry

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

    def test_concurrent_request_fifo_and_close(self):
        from concurrent.futures import ThreadPoolExecutor

        from src.home.planning.runtime.registry import FARM_COLLECT, HATCH_COLLECT
        from src.home.planning.runtime.requests import ActionRequests

        requests = ActionRequests([FARM_COLLECT, HATCH_COLLECT])
        with ThreadPoolExecutor(8) as pool:
            tickets = list(pool.map(lambda _: requests.submit(*FARM_COLLECT), range(32)))
        self.assertEqual(len(set(tickets)), 1)
        second = requests.submit(*HATCH_COLLECT)
        action, first = requests.take()
        self.assertEqual((action.module, action.behavior), FARM_COLLECT)
        self.assertIs(requests.submit(*FARM_COLLECT), first)
        self.assertFalse(first.cancel())
        requests.close()
        self.assertTrue(second.cancelled())
        self.assertIsNone(requests.take())
        with self.assertRaises(RuntimeError):
            requests.submit(*FARM_COLLECT)

    def test_request_during_execution_survives_replan(self):
        from src.home.planning.runtime.registry import FARM_COLLECT, HATCH_COLLECT, ActionRegistry
        from src.home.planning.runtime.requests import ActionRequests

        requests = ActionRequests([FARM_COLLECT, HATCH_COLLECT])
        registry = ActionRegistry()
        order = []

        def handle(a):
            order.append(a.module)
            if a.module == "farm":
                requests.submit(*HATCH_COLLECT)
            return ActionResult(a.id, "SUCCESS", 1)

        for key in (FARM_COLLECT, HATCH_COLLECT):
            registry.register(*key, handle)
        e = self.engine()
        e.execute = registry
        e.requests = requests
        ticket = requests.submit(*FARM_COLLECT)
        e.run(Mock())
        self.assertEqual(order, ["farm", "hatch"])
        self.assertEqual(ticket.result(timeout=0).status, "SUCCESS")

    def test_wait_interrupted_without_refresh(self):
        from src.home.planning.runtime.registry import FARM_COLLECT
        from src.home.planning.runtime.requests import ActionRequests

        e = self.engine()
        requests = ActionRequests([FARM_COLLECT])
        e.requests = requests
        e.apply(QueueChange("WAIT", check_interval=10))
        task = Mock()
        task.active_time.return_value = 0
        task.loop.return_value = [None]
        task.sleep.side_effect = lambda _: requests.submit(*FARM_COLLECT)
        e.wait_once(task)
        task.sleep.assert_called_once_with(0.15)
        self.reader.assert_called_once()
        self.assertTrue(requests.pending())
        requests.close()

    def test_sequential_plan_executes_without_replanning(self):
        executed = []

        def handle(action):
            executed.append(action.params["quantity"])
            return ActionResult(action.id, "SUCCESS", action.params["quantity"])

        reader = Mock(side_effect=lambda scope: {"stock": {}} if scope == "dispatch" else self.facts)
        ledger = Ledger("a", {"p": (long("mill", 60),)}, NOW, self.root)
        state = HomeState("a", reader)
        e = Engine(state, self.index, ledger, DefaultPlanner(), handle, clock=lambda: NOW)
        e.run(Mock())
        self.assertEqual(executed, [20, 20, 20])
        scopes = [c.args[0] for c in reader.call_args_list]
        self.assertEqual(scopes[0], None)
        self.assertNotIn("planning", scopes)

    def test_clock_advance_triggers_home_collect_after_item_completes(self):
        from datetime import timedelta

        now = [NOW]
        events = []
        index = RecipeIndex(
            [
                Recipe("f", "flour", {"wheat": 1}, ("mill",), seconds=10),
                Recipe("b", "bread", {"flour": 2}, ("oven",), seconds=20),
            ]
        )
        executed = []

        def handle(action):
            executed.append((action.module, action.behavior))
            return ActionResult(action.id, "SUCCESS", action.params.get("quantity", 1))

        self.facts["slots"]["mill"] = ["mill#0:0", "mill#0:1", "mill#0:2"]
        self.facts["stock"]["flour"] = 0
        ledger = Ledger("a", {"p": (Demand("flour", "flour", 2, "order"),)}, now[0], self.root)
        state = HomeState("a", self.reader)
        e = Engine(state, index, ledger, DefaultPlanner(), handle, clock=lambda: now[0])
        orig_on_event = e._on_event

        def record_event(ctx, ev):
            events.append(ev)
            return orig_on_event(ctx, ev)

        e._on_event = record_event
        e.replan(initial=True)
        e.dispatch()
        self.assertEqual(executed, [("mill", "produce")])
        self.assertEqual(len(e.completions), 1)
        self.assertFalse(e.advance_clock())

        now[0] = NOW + timedelta(seconds=10)
        self.assertFalse(e.advance_clock())
        # Batch of 2 units x 10s = 20s total duration.
        now[0] = NOW + timedelta(seconds=20)
        self.assertTrue(e.advance_clock())
        self.assertEqual(events[-1].kind, "CLOCK_ADVANCED")
        self.assertEqual(events[-1].target, "flour")
        self.assertEqual([(a.module, a.behavior) for a in e.queue], [("production", "collect")])
        e.dispatch()
        self.assertEqual(executed, [("mill", "produce"), ("production", "collect")])

    def test_clock_advance_defers_home_collect_until_queue_empty(self):
        from datetime import timedelta

        now = [NOW]
        index = RecipeIndex([Recipe("f", "flour", {"wheat": 1}, ("mill",), seconds=10)])
        executed = []

        def handle(action):
            executed.append((action.module, action.behavior))
            return ActionResult(action.id, "SUCCESS", action.params.get("quantity", 1))

        self.facts["slots"]["mill"] = ["mill#0:0", "mill#0:1", "mill#0:2"]
        self.facts["stock"]["flour"] = 0
        ledger = Ledger("a", {"p": (Demand("flour", "flour", 40, "order"),)}, now[0], self.root)
        state = HomeState("a", self.reader)
        e = Engine(state, index, ledger, DefaultPlanner(), handle, clock=lambda: now[0])
        e.replan(initial=True)
        self.assertEqual(len(e.queue), 2)
        e.dispatch()
        self.assertEqual(len(e.queue), 1)

        # First batch is 20 units x 10s = 200s.
        now[0] = NOW + timedelta(seconds=200)
        self.assertTrue(e.advance_clock())
        # Still executing the ready batch: do not interrupt mid-queue.
        self.assertEqual([(a.module, a.behavior) for a in e.queue], [("mill", "produce")])
        self.assertTrue(e.run_state.pending_collection)

        e.dispatch()
        self.assertFalse(e.queue)
        # Anti-wasted-collect: batch 2 is still in flight and collecting batch 1 unlocks no new work,
        # so collection stays deferred until batch 2 also completes.
        e.notify("QUEUE_EMPTY")
        self.assertFalse(e.queue)
        self.assertTrue(e.run_state.pending_collection)
        now[0] = NOW + timedelta(seconds=400)
        self.assertTrue(e.advance_clock())
        self.assertEqual([(a.module, a.behavior) for a in e.queue], [("production", "collect")])
        self.assertFalse(e.run_state.pending_collection)
        e.dispatch()
        self.assertEqual(executed, [("mill", "produce"), ("mill", "produce"), ("production", "collect")])

    def test_cached_collect_chains_downstream_and_rescans_on_failure(self):
        from datetime import timedelta

        now = [NOW]
        index = RecipeIndex(
            [
                Recipe("f", "flour", {"wheat": 1}, ("mill",), seconds=10),
                Recipe("b", "bread", {"flour": 2}, ("oven",), seconds=20),
            ]
        )
        self.facts = {
            "stock": {"wheat": 20, "flour": 0, "bread": 0},
            "slots": {"mill": ["m1"], "oven": ["o1"]},
            "capacity": {("mill", "f"): 20, ("oven", "b"): 20},
        }
        calls = []

        def handle(action):
            calls.append((action.module, action.behavior, action.params.get("item")))
            return ActionResult(action.id, "SUCCESS", action.params.get("quantity", 1))

        ledger = Ledger("a", {"p": (Demand("bread", "bread", 5),)}, now[0], self.root)
        state = HomeState("a", self.reader)
        e = Engine(state, index, ledger, DefaultPlanner(), handle, clock=lambda: now[0])
        e.replan(initial=True)
        self.assertEqual(self.reader.call_count, 1)
        # Queue produces 10 flour (10 x 10s = 100s).
        self.assertEqual(e.queue[0].params["quantity"], 10)
        e.dispatch()
        self.assertEqual(e.state.snapshot().stock["wheat"], 10)
        self.assertEqual(e.state.snapshot().slots["mill"], ())
        self.assertTrue(e.state.snapshot().cached)

        # Dynamic wait timeout covers the full 100s batch silently instead of clipping at 60s.
        e.notify("QUEUE_EMPTY")
        assert e.wait is not None
        self.assertGreaterEqual(e.wait.timeout, 100.0)
        self.assertEqual(e.wait.check_interval, e.wait.timeout)

        now[0] = NOW + timedelta(seconds=100)
        self.assertTrue(e.advance_clock())
        self.assertEqual([(a.module, a.behavior) for a in e.queue], [("production", "collect")])
        e.dispatch()
        # No backpack rescan after collect: cached update credited 10 flour and released mill slot.
        self.assertEqual(self.reader.call_count, 1)
        self.assertEqual(e.state.snapshot().stock["flour"], 10)
        self.assertEqual(e.state.snapshot().slots["mill"], ("m1",))
        self.assertEqual([(a.module, a.behavior) for a in e.queue], [("oven", "produce")])
        self.assertEqual(e.queue[0].params["quantity"], 5)

        # A cached shortage verifies the bag without resetting facility slots.
        self.facts["stock"]["flour"] = 10
        e.execute = Mock(side_effect=lambda a: ActionResult(a.id, "FAILED", reason="insufficient"))
        e.dispatch()
        self.assertEqual(self.reader.call_count, 2)
        self.assertEqual(self.reader.call_args.args[0], "inventory")
        self.assertFalse(e.state.snapshot().cached)
        self.assertFalse(e.done)

        # Failing again on fresh (non-cached) state stops cleanly.
        e.dispatch()
        self.assertTrue(e.done)

    def test_building_actions_executes_home_collect(self):
        claim = Mock()
        task = Mock()
        binding = BuildingActions(task, catalog(), {}, claim=claim)
        action = Action("home", "collect")
        result = binding.collect_home(action)
        claim.assert_called_once_with(task)
        self.assertEqual(result, ActionResult(action.id, "SUCCESS", 1))

    def test_long_term_never_waits_and_marks_collect_on_start(self):
        now = [NOW]
        index = RecipeIndex([Recipe("f", "flour", {"wheat": 2}, ("mill",), seconds=30)])
        self.facts = {
            "stock": {"wheat": 10, "flour": 0},
            "slots": {"mill": ["m1"]},
            "capacity": {("mill", "f"): 5},
        }
        ledger = Ledger("a", {"p": (long("l", 10),)}, now[0], self.root)
        calls = []

        def reader(scope=None):
            if scope in ("dispatch", "wait"):
                return {"stock": {}}
            return self.facts

        def handle(action):
            calls.append((action.module, action.behavior, action.best_effort, action.params.get("quantity")))
            return ActionResult(action.id, "SUCCESS", action.params["quantity"])

        e = Engine(HomeState("a", reader), index, ledger, DefaultPlanner(), handle, clock=lambda: now[0])
        task = Mock(active_time=Mock(return_value=0.0))
        with patch.object(e, "wait_once", side_effect=AssertionError("long-term must not wait")):
            e.run(task)
        self.assertEqual(calls, [("mill", "produce", True, 5)])
        self.assertFalse(e.completions)
        self.assertFalse(e.ready_to_collect)
        self.assertEqual(ledger.records["l"]["remaining"], 5)
        self.assertEqual(ledger.pending_collection(), {"p"})

        # No free slots for remaining long-term quantity: exits immediately without waiting or clearing slots.
        self.facts["slots"]["mill"] = []
        calls.clear()
        e2 = Engine(HomeState("a", reader), index, ledger, DefaultPlanner(), handle, clock=lambda: now[0])
        with patch.object(e2, "wait_once", side_effect=AssertionError("long-term must not wait")):
            e2.run(task)
        self.assertEqual(calls, [])
        self.assertFalse(e2.completions)

    def test_long_term_does_not_delay_required_or_block_required_later_building(self):
        from datetime import timedelta

        now = [NOW]
        index = RecipeIndex(
            [
                Recipe("f", "flour", {"wheat": 1}, ("mill",), seconds=10),
                Recipe("b", "bread", {"flour": 1}, ("kitchen",), seconds=10),
                Recipe("c", "cake", {"wheat": 1}, ("kitchen",), seconds=50),
            ]
        )
        self.facts = {
            "stock": {"wheat": 10, "flour": 0, "bread": 0, "cake": 0},
            "slots": {"mill": ["m1", "m2"], "kitchen": ["k1"]},
            "capacity": {("mill", "f"): 10, ("kitchen", "b"): 10, ("kitchen", "c"): 10},
        }
        ledger = Ledger(
            "a",
            {
                "req": (Demand("req_bread", "bread", 2),),
                "daily": (Demand("lt_cake", "cake", 2, "long_term", reset=DAILY), long("lt_flour", 2)),
            },
            now[0],
            self.root,
        )
        planner = DefaultPlanner()
        calls = []

        def handle(action):
            calls.append((action.module, action.behavior, action.params.get("item"), action.best_effort))
            return ActionResult(action.id, "SUCCESS", action.params.get("quantity", 1))

        e = Engine(
            HomeState("a", self.reader), index, ledger, planner, handle, clock=lambda: now[0], verify_terminal=True
        )
        e.replan(initial=True)
        # kitchen is reserved for required downstream bread, so long-term cake cannot occupy it;
        # mill has a spare slot so long-term flour runs after required flour.
        self.assertEqual(
            [(a.module, a.params["item"], a.best_effort) for a in e.queue],
            [("mill", "flour", False), ("mill", "flour", True)],
        )
        e.dispatch()
        e.dispatch()
        # Only the required batch enters completions.
        self.assertEqual(len(e.completions), 1)
        self.assertEqual(e.completions[0][2], "flour")
        now[0] = NOW + timedelta(seconds=20)
        self.assertTrue(e.advance_clock())
        # Collect flour, then produce required bread.
        e.dispatch()
        self.assertEqual([(a.module, a.params["item"], a.best_effort) for a in e.queue], [("kitchen", "bread", False)])
        e.dispatch()
        # The finished goal still occupies the only kitchen slot. Never wait for cake.
        self.assertFalse(e.completions)
        e.notify("QUEUE_EMPTY")
        self.assertFalse(e.wait)
        self.assertEqual(e.ledger.records["lt_cake"]["remaining"], 2)
        self.assertFalse(e.completions)
        self.assertFalse(e.queue)
        self.assertFalse(e.run_state.waiting)

    def test_long_term_failure_skips_without_stopping_or_rescanning(self):
        self.facts["slots"]["mill"] = ["m1", "m2"]
        self.facts["capacity"]["mill", "f"] = 5
        e = self.engine(long("l", 10))
        self.assertEqual(len(e.queue), 2)
        self.assertTrue(all(a.best_effort for a in e.queue))
        scans = self.reader.call_count
        e.execute.return_value = ActionResult(e.queue[0].id, "FAILED", reason="queue occupied")
        e.dispatch()
        self.assertFalse(e.done)
        self.assertEqual(e.queue, ())
        self.assertEqual(self.reader.call_count, scans)
        self.assertIn("l", e.run_state.skipped)

    def test_large_batch_water_filling_pipelining_and_observed_free_slots(self):
        from datetime import timedelta
        from types import MappingProxyType

        from src.home.planning.data.state import HomeSnapshot
        from src.home.planning.default_planner.planner import PlanInput
        from src.home.planning.runtime.models import Context

        r_plank = Recipe("r_plank", "plank", {"wood": 2}, ("sawmill",), 1, 10)
        idx = RecipeIndex([r_plank])
        # Scenario 1: cap=300, demand=500, 2 slots -> [300, 200]
        snap1 = HomeSnapshot(
            "a",
            "1",
            1,
            MappingProxyType({"wood": 10000, "plank": 0}),
            MappingProxyType({"sawmill": ("sawmill#0:0", "sawmill#0:1")}),
            MappingProxyType({("sawmill", "r_plank"): 300}),
            frozenset(),
            buildings=MappingProxyType({"sawmill": 1}),
        )
        d1 = Demand("d1", "plank", 500)
        p1 = {
            "d1": {
                "cycle_id": None,
                "item": "plank",
                "target": 500,
                "completed": 0,
                "remaining": 500,
                "derived": [],
                "paused": False,
            }
        }
        out1 = DefaultPlanner().plan(PlanInput(Context(snap1, idx, (d1,), p1, now=NOW)))
        self.assertEqual([a.params["quantity"] for a in out1.actions], [300, 200])

        # Scenario 2: 2 buildings x 4 slots, cap=200, demand=510 -> [200, 55, 200, 55]
        snap2 = HomeSnapshot(
            "a",
            "1",
            1,
            MappingProxyType({"wood": 10000, "plank": 0}),
            MappingProxyType({"sawmill": tuple(f"sawmill#{i}:{j}" for i in range(2) for j in range(4))}),
            MappingProxyType({("sawmill", "r_plank"): 200}),
            frozenset(),
            buildings=MappingProxyType({"sawmill": 2}),
        )
        d2 = Demand("d2", "plank", 510)
        p2 = {
            "d2": {
                "cycle_id": None,
                "item": "plank",
                "target": 510,
                "completed": 0,
                "remaining": 510,
                "derived": [],
                "paused": False,
            }
        }
        out2 = DefaultPlanner().plan(PlanInput(Context(snap2, idx, (d2,), p2, now=NOW)))
        self.assertEqual(
            [(a.params.get("instance"), a.params["quantity"]) for a in out2.actions],
            [(0, 200), (0, 55), (1, 200), (1, 55)],
        )

        # Scenario 3: #0 has 1200s load, #1 is idle -> #0=190, #1=310
        snap3 = HomeSnapshot(
            "a",
            "1",
            1,
            MappingProxyType({"wood": 10000, "plank": 0}),
            MappingProxyType({"sawmill": ("sawmill#0:1", "sawmill#0:2", "sawmill#0:3", "sawmill#1:0", "sawmill#1:1")}),
            MappingProxyType({("sawmill", "r_plank"): 99999}),
            frozenset(),
            buildings=MappingProxyType({"sawmill": 2}),
        )
        comp = ((NOW + timedelta(seconds=1200), "old1", "plank", 120, "sawmill", "sawmill#0:0"),)
        out3 = DefaultPlanner().plan(PlanInput(Context(snap3, idx, (d1,), p1, now=NOW, completions=comp)))
        self.assertEqual([(a.params.get("instance"), a.params["quantity"]) for a in out3.actions], [(0, 190), (1, 310)])

        # Observed free slots feedback: queue occupied on #0 updates slots in-place without rescanning
        state = HomeState("a", lambda _: {})
        state.seed(
            {
                "stock": {"wood": 1000},
                "slots": {"sawmill": ("sawmill#0:0", "sawmill#1:0")},
                "capacity": {("sawmill", "r_plank"): 99999},
                "buildings": {"sawmill": 2},
                "unavailable": frozenset(),
            }
        )
        ledger = Ledger("a", {"p": (Demand("d", "plank", 10),)}, NOW, self.root)
        eng = Engine(state, idx, ledger, DefaultPlanner(), Mock(), clock=lambda: NOW)
        eng.replan(refresh=False)
        first = eng.queue[0]
        eng.execute.return_value = ActionResult(
            first.id, "FAILED", reason="queue occupied", observed_free_slots=("sawmill", 0, 0)
        )
        eng.dispatch()
        self.assertFalse(eng.done)
        self.assertEqual(eng.state.snapshot().slots["sawmill"], ("sawmill#1:0",))
        self.assertEqual(eng.queue[0].params.get("instance"), 1)

    def test_pipeline_starter_and_parallel_downstream(self):
        self.index = RecipeIndex(
            [
                Recipe("f", "flour", {"wheat": 1}, ("mill",), seconds=1),
                Recipe("b", "bread", {"flour": 6}, ("kitchen",), seconds=2),
            ]
        )
        self.facts["slots"]["mill"] = ["mill#0:0", "mill#0:1", "mill#0:2"]
        self.facts.update(
            stock={"wheat": 1200, "flour": 60, "bread": 0}, capacity={("mill", "f"): 1200, ("kitchen", "b"): 210}
        )
        engine = self.engine(Demand("bread", "bread", 210))
        batches = [(a.params["item"], a.params["quantity"]) for a in engine.queue]
        self.assertIn(("bread", 10), batches)
        upstream = [n for item, n in batches if item == "flour"]
        self.assertEqual(sum(upstream), 1200)
        self.assertGreaterEqual(upstream[0], 20)
        self.assertEqual(upstream[0] % 6, 0)
        self.assertLess(upstream[0], upstream[1])
        self.assertNotIn(1, upstream)

        # A full 60-second slot needs 20 seconds of work, rounded up to a multiple of six.
        self.facts["stock"]["flour"] = 0
        self.facts["capacity"]["mill", "f"] = 60
        cold = self.engine(Demand("cold", "bread", 10))
        self.assertEqual([(a.params["item"], a.params["quantity"]) for a in cold.queue], [("flour", 24), ("flour", 36)])

    def test_shared_raw_stock_by_weight(self):
        self.index = RecipeIndex(
            [
                Recipe("f", "flour", {"wheat": 1}, ("mill",), seconds=2),
                Recipe("b", "bread", {"wheat": 1}, ("kitchen",), seconds=3),
            ]
        )
        self.facts["slots"]["mill"] = ["mill#0:0", "mill#0:1", "mill#0:2"]
        self.facts.update(
            stock={"wheat": 1200, "flour": 0, "bread": 0}, capacity={("mill", "f"): 2000, ("kitchen", "b"): 2000}
        )
        for weight, expected in [(1, (600, 600)), (3, (300, 900))]:
            with self.subTest(weight=weight):
                engine = self.engine(Demand("f", "flour", 2000), Demand("b", "bread", 2000, weight=weight))
                self.assertEqual(
                    {a.module: a.params["quantity"] for a in engine.queue},
                    dict(zip(("mill", "kitchen"), expected, strict=True)),
                )

    def test_collect_window_and_unproductive_trip(self):
        from datetime import timedelta

        for seconds, ready, wait in [(10, 2, True), (11, 2, False), (30, 1, True)]:
            with self.subTest(seconds=seconds, ready=ready):
                self.facts["stock"].update(flour=0, wheat=0)
                e = self.engine(Demand("b", "bread", 1))
                e.run_state.waiting = True
                e.completions = [
                    (NOW, "first", "flour", ready, "mill", "m1"),
                    (NOW + timedelta(seconds=seconds), "next", "flour", 1, "mill", "m2"),
                ]
                self.assertTrue(e.advance_clock())
                self.assertEqual(e.run_state.pending_collection, wait)
                if wait:
                    e.handle(Event("empty", "QUEUE_EMPTY"))
                    self.assertFalse(e.queue)
                    self.assertIsNotNone(e.wait)
                    e.clock = lambda: NOW + timedelta(seconds=seconds)
                    self.assertTrue(e.advance_clock())
                    self.assertEqual(len(e.ready_to_collect), 2)
                self.assertEqual(e.queue[0].behavior, "collect")

    def audit_setup(self, recipes, demands, stock, cap=300, sizes=None, account="a"):
        self.index = RecipeIndex(recipes)
        sizes = sizes or {b: [4] for b in self.index.buildings}
        self.facts = {
            "stock": {**dict.fromkeys(self.index.products, 0), **stock},
            "buildings": {b: len(ns) for b, ns in sizes.items()},
            "slots": {b: tuple(f"{b}#{i}:{j}" for i, n in enumerate(ns) for j in range(n)) for b, ns in sizes.items()},
            "capacity": {(b, r.id): cap for r in recipes for b in r.buildings},
        }
        e = self.engine(*demands, account=account)
        e.execute = lambda a: ActionResult(a.id, "SUCCESS", a.params.get("quantity", 1))
        return e

    def test_audit_collect_probe(self):
        from datetime import timedelta

        for optional in (True, False):
            d = Demand("d", "D", 1, "long_term", reset=DAILY) if optional else Demand("d", "D", 1)
            e = self.audit_setup([Recipe("r", "D", {"C": 1}, ("oven",), seconds=10)], [d], {"C": 0})
            e.completions = [(NOW, "a", "C", 1, "mill", "m1"), (NOW + timedelta(seconds=5), "b", "C", 1, "mill", "m2")]
            parts = e.planner.timeline.parts
            e.advance_clock()
            e.notify("QUEUE_EMPTY")
            self.assertIsNotNone(e.wait)
            self.assertFalse(e.queue)
            self.assertEqual(e._should_collect_now(e.context()), not optional)
            self.assertIs(e.planner.timeline.parts, parts)
            e.clock = lambda: NOW + timedelta(seconds=5)
            e.advance_clock()
            self.assertEqual([a.behavior for a in e.queue], ["collect"])
            self.assertEqual(len(e.ready_to_collect), 2)

    def test_audit_cache_skip(self):
        e = self.engine(long())
        e.run_state.skipped.add("mill")
        e.replan(refresh=False)
        self.assertFalse(e.queue)

    def test_audit_output_units(self):
        for n in (5, 10):
            e = self.audit_setup(
                [Recipe("r", "A", {"x": 1}, ("m",), output=3, seconds=1)], [Demand("s", "A", n)], {"x": 50}
            )
            self.assertEqual(sum(a.params["quantity"] for a in e.queue), n // 3 * 3)
            e.dispatch()
            self.assertEqual(e.ledger.records["s"]["remaining"], n % 3)
            e.replan(refresh=False)
            self.assertFalse(e.queue)
            self.assertTrue(e.run_state.timeline_incomplete)

    def test_audit_shrinking_coverage(self):
        e = self.audit_setup(
            [Recipe("r", "A", {"x": 1}, ("m",), seconds=1), Recipe("d", "D", {"A": 1}, ("z",), seconds=1)],
            [Demand("s", "D", 100)],
            {"x": 100},
        )
        e.dispatch()
        e.state.apply_cached_update(stock_delta={"x": -47})
        e.replan(refresh=False)
        self.assertEqual(sum(a.params["quantity"] for a in e.queue), 20)
        e.dispatch()
        self.assertEqual(e.ledger.records["s"]["derived"][0]["completed"], 53)

    def test_audit_slot_repair(self):
        from src.home.planning.runtime.validator import validate_queue

        for sizes in ([4], [2, 4]):
            e = self.audit_setup(
                [Recipe("r", "A", {"x": 1}, ("m",), seconds=1)],
                [Demand("s", "A", 800)],
                {"x": 1000},
                sizes={"m": sizes},
            )
            old = e.queue
            e.execute = lambda a: ActionResult(a.id, "SUCCESS", a.params["quantity"], observed_free_slots=("m", 0, 0))
            e.dispatch()
            with self.assertRaises(ValueError):
                validate_queue(e.context(), old[1:], ())
            self.assertTrue(all(a.params.get("instance") == 1 for a in e.queue))
            validate_queue(e.context(), e.queue, e.ledger.seen)

    def test_audit_partial_units(self):
        e = self.audit_setup(
            [Recipe("r", "A", {"x": 1}, ("m",), output=3, seconds=1)], [Demand("s", "A", 9)], {"x": 50}
        )
        e.execute = lambda a: ActionResult(a.id, "PARTIAL", 5)
        e.dispatch()
        self.assertEqual(e.ledger.records["s"]["remaining"], 9)
        self.assertTrue(e.ledger.records["s"]["paused"])

    def test_audit_inventory_loss(self):
        from datetime import timedelta

        e = self.audit_setup(
            [Recipe("r", "A", {"x": 1}, ("m",), seconds=1), Recipe("d", "D", {"A": 1}, ("z",), seconds=1)],
            [Demand("s", "D", 10)],
            {"x": 100},
        )
        e.dispatch()
        e.clock = lambda: NOW + timedelta(seconds=10)
        e.advance_clock()
        e.dispatch()
        self.facts["stock"].update(A=10, x=90)
        e.replan(full=True)
        self.assertEqual(e.ledger.records["s"]["derived"][0]["completed"], 10)
        self.facts["stock"].update(A=7, x=90)
        e.replan(full=True)
        self.assertEqual({a.module: a.params["quantity"] for a in e.queue}, {"m": 3, "z": 7})

    def test_audit_competing_bulk(self):
        for n in (499, 500, 501, 599):
            for buildings in (1, 2):
                for second in ("A", "B"):
                    ds = [Demand("s", "A", n), Demand("l", second, 200, "long_term", reset=DAILY)]
                    rs = [Recipe(i, i, {"x": 1}, ("m",), seconds=10) for i in "AB"]
                    e = self.audit_setup(
                        rs, ds, {"x": 1000}, sizes={"m": [4] * buildings}, account=f"{n}{buildings}{second}"
                    )
                    out = e.planner.plan(e._plan_input())
                    self.assertLess(out.solution.nodes, 5000)
                    self.assertEqual(sum(a.params["quantity"] for a in e.queue if not a.best_effort), n)
                    self.assertEqual(sum(a.params["quantity"] for a in e.queue if a.best_effort), 200)
                    self.assertNotIn(1, [a.params["quantity"] for a in e.queue])

    def test_audit_no_singleton(self):
        e = self.audit_setup([Recipe("a", "A", {"x": 1}, ("m",), seconds=1)], [Demand("s", "A", 301)], {"x": 400})
        self.assertNotIn(1, [a.params["quantity"] for a in e.queue])

    def test_audit_deep_pipeline(self):
        from datetime import timedelta

        rs = [Recipe(i, i, {j: 1}, (i,), seconds=2) for i, j in zip("BCD", "ABC", strict=True)]
        e = self.audit_setup(rs, [Demand("d", "D", 500)], {"A": 1000, "B": 80, "C": 50})
        self.assertEqual(
            [(a.module, a.params["quantity"]) for a in e.queue], [("B", 100), ("B", 270), ("C", 80), ("D", 50)]
        )
        e.run_state.verify_terminal = True
        for _ in range(80):
            if e.advance_clock():
                continue
            if e.wait:
                self.assertTrue(e.completions)
                now = e.completions[0][0]
                e.clock = lambda: now
            elif e.queue:
                e.dispatch()
            elif e.empty:
                break
            else:
                e.empty = True
                e.notify("QUEUE_EMPTY")
        self.assertEqual(e.ledger.records["d"]["completed"], 500)
        self.assertLess(e.state.snapshot().stock["D"], 500)
        self.assertFalse(e.completions)
        self.assertEqual(e.ledger.records["d"]["remaining"], 0)
        self.assertLess(e.clock() - NOW, timedelta(seconds=2240))

    def test_audit_optional_serial(self):
        e = self.audit_setup(
            [Recipe("r", "A", {"x": 1}, ("m",), seconds=1)],
            [Demand("a", "A", 500, "long_term", reset=DAILY)],
            {"x": 500},
        )
        first, second = e.planner.timeline.rows
        self.assertEqual(second.start, first.end)

    def test_audit_incomplete_cache(self):
        e = self.engine(Demand("a", "bread", 1000))
        self.assertTrue(e.run_state.timeline_incomplete)
        with patch.object(e.planner, "_round", wraps=e.planner._round) as rnd:
            e.replan(refresh=False)
            rnd.assert_not_called()

    def test_audit_solver_load_once(self):
        from src.home.planning.default_planner.production import Batch, Goal, solve

        goals = [Goal(key, 1) for key in "ab"]
        options = [Batch(key, key, 1, {key: 1}, {key: 1}, duration=10, machine="m") for key in "ab"]
        result = solve(goals, options, {"a": 1, "b": 1}, initial_loads={"m": 100})
        self.assertEqual(result.makespan, 120)

    def test_audit_bulk_balance(self):
        e = self.audit_setup(
            [Recipe("r", "A", {"x": 1}, ("m",), seconds=10)],
            [Demand("s", "A", 500), Demand("l", "A", 200, "long_term", reset=DAILY)],
            {"x": 700},
            sizes={"m": [4, 4]},
        )
        self.assertEqual(e.planner.plan(e._plan_input()).solution.makespan, 3500)

    def test_audit_bulk_saturation(self):
        recipes = [
            Recipe(f"{a}{i}", f"{a}{i}", {f"{b}{i}" if b != "A" else b: 1}, ("m",), seconds=2)
            for i in range(20)
            for a, b in zip("BCD", "ABC", strict=True)
        ]
        e = self.audit_setup(
            recipes, [Demand(f"d{i}", f"D{i}", 2000) for i in range(20)], {"A": 40000}, sizes={"m": [4] * 4}
        )
        self.assertEqual(sum(a.params["quantity"] for a in e.queue), 4800)
        self.assertLess(e.planner.plan(e._plan_input()).solution.nodes, 5000)

    def test_audit_raw_fairness(self):
        rs = [Recipe(k, k, {"x" if k != "C" else "y": 1}, ("m" if k == "A" else "n",), seconds=1) for k in "ABC"]
        e = self.audit_setup(
            rs, [Demand("a", "A", 100), Demand("b", "B", 100), Demand("c", "C", 1)], {"x": 100, "y": 1}
        )
        self.assertEqual({a.params["item"]: a.params["quantity"] for a in e.queue}, {"A": 50, "B": 50, "C": 1})

    def test_audit_nested_multiple(self):
        rs = [Recipe("r", "A", {"x": 1}, ("m",), output=3, seconds=1), Recipe("d", "D", {"A": 1}, ("z",), seconds=1)]
        for n in (4, 7, 8):
            e = self.audit_setup(rs, [Demand("s", "D", n)], {"x": 10})
            self.assertEqual(sum(a.params["quantity"] for a in e.queue), n // 3 * 3)

    def test_furnace_failed_optional_replans_other_demand(self):
        e = self.audit_setup(
            [Recipe(k, k, {"x": 1}, ("furnace",), seconds=1) for k in "AB"],
            [Demand("optional", "A", 10, "long_term", reset=DAILY), Demand("other", "B", 10)],
            {"x": 100},
            sizes={"furnace": [4, 4]},
        )
        e.replace(
            [
                Action(
                    "furnace",
                    "produce",
                    {"instance": 0, "recipe": k, "item": k, "quantity": 10},
                    (Share(key, 10),),
                    best_effort=k == "A",
                )
                for k, key in (("A", "optional"), ("B", "other"))
            ]
        )
        e.execute = lambda a: ActionResult(
            a.id, "FAILED", reason="queue occupied", observed_free_slots=("furnace", 0, 0)
        )
        e.dispatch()
        self.assertIn("optional", e.run_state.skipped)
        self.assertEqual([(a.params["instance"], a.params["item"]) for a in e.queue], [(1, "B")])
        self.reader.assert_called_once_with(None)

    def test_furnace_success_keeps_group(self):
        e = self.audit_setup(
            [Recipe("r", "A", {"x": 1}, ("furnace",), seconds=1)], [Demand("s", "A", 20)], {"x": 100}, cap=10
        )
        _, second = e.queue
        e.execute = lambda a: ActionResult(a.id, "SUCCESS", 10, observed_free_slots=("furnace", 0, 2))
        with patch.object(e, "replan", wraps=e.replan) as replan:
            e.dispatch()
            replan.assert_not_called()
        self.assertEqual(e.queue, (second,))
        self.assertEqual(len(e.state.snapshot().slots["furnace"]), 2)
        e.dispatch()
        self.assertEqual(e.ledger.records["s"]["remaining"], 0)

    def test_furnace_refresh_preserves_busy_slots(self):
        e = self.audit_setup(
            [Recipe("r", "A", {"x": 1}, ("furnace",), seconds=1)], [Demand("s", "A", 60)], {"x": 100}, cap=10
        )
        e.dispatch()
        active = e.completions[0][-1]
        e.ready_to_collect.append(("A", 10, "furnace", "furnace#0:3"))
        for reason in ("facilities", "verify_stock", "planning"):
            with self.subTest(reason=reason):
                e.apply(QueueChange("REPLAN", reason=reason))
                slots = e.state.snapshot().slots["furnace"]
                self.assertNotIn(active, slots)
                self.assertNotIn("furnace#0:3", slots)
                self.assertEqual(len(e.queue), 2)

    def test_furnace_identical_inventory_verification_stops_retry(self):
        e = self.audit_setup(
            [Recipe("r", "A", {"x": 1}, ("furnace",), seconds=1)], [Demand("s", "A", 60)], {"x": 100}, cap=10
        )
        e.dispatch()
        e.state.update_building_slots("furnace", 0, 1)
        e.replan(refresh=False)
        self.reader.side_effect = lambda scope: {"stock": dict(e.state.snapshot().stock)}
        e.execute = lambda a: ActionResult(a.id, "FAILED", reason="insufficient")
        e.dispatch()
        self.reader.assert_called_with("inventory")
        self.assertEqual(len(e.queue), 1)
        self.assertFalse(e.state.snapshot().cached)
        e.dispatch()
        self.assertTrue(e.done)
        self.assertEqual(self.reader.call_count, 2)

    def test_final_enqueue_single_and_multiple_slots(self):
        for n in (1, 2):
            e = self.audit_setup(
                [Recipe("f", "A", {"x": 1}, ("m",), seconds=3000)], [Demand("s", "A", n)], {"x": n}, cap=1
            )
            e.monitor = Mock()
            with patch.object(e, "wait_once", side_effect=AssertionError("unexpected wait")):
                e.run(Mock())
            self.assertEqual(e.ledger.records["s"]["remaining"], 0)
            self.assertFalse(e.completions or e.probes)
            self.assertEqual(e.state.snapshot().stock["x"], 0)
            self.assertEqual(len(e.state.snapshot().slots["m"]), 4 - n)

    def test_final_enqueue_reuse_and_order(self):
        from datetime import timedelta

        for scope in ("short_term", "order"):
            e = self.audit_setup(
                [Recipe("f", "A", {"x": 1}, ("m",), seconds=10)],
                [Demand("s", "A", 2, scope)],
                {"x": 2},
                cap=1,
                sizes={"m": [1]},
            )
            e.dispatch()
            e.notify("QUEUE_EMPTY")
            self.assertIsNotNone(e.wait)
            e.clock = lambda: NOW + timedelta(seconds=10)
            self.assertTrue(e.advance_clock())
            self.assertEqual(e.queue[0].behavior, "collect")
            e.dispatch()
            e.dispatch()
            if scope == "order":
                e.clock = lambda: NOW + timedelta(seconds=20)
                self.assertTrue(e.advance_clock())
                e.dispatch()
                self.assertEqual(e.queue[0].behavior, "submit")
                e.dispatch()
            self.assertFalse(e.completions or e.probes)
            self.assertEqual(e.ledger.records["s"]["remaining"], 0)

    def test_final_enqueue_long_tail_once(self):
        for slots in (1, 2):
            e = self.audit_setup(
                [Recipe(k, k, {"x": 1}, ("m",), seconds=1000) for k in "AB"],
                [Demand("s", "A", 1), Demand("l", "B", 1, "long_term", reset=DAILY)],
                {"x": 2},
                sizes={"m": [slots]},
                account=str(slots),
            )
            e.replace([a for a in e.queue if not a.best_effort])
            e.run_state.waiting = True
            e.dispatch()
            e.notify("QUEUE_EMPTY")
            self.assertEqual(len(e.queue), slots - 1)
            if slots == 2:
                self.assertTrue(e.queue[0].best_effort)
                e.dispatch()
            with patch.object(e, "replan", wraps=e.replan) as replan:
                e.notify("QUEUE_EMPTY")
                replan.assert_not_called()
            self.assertFalse(e.wait or e.completions)
