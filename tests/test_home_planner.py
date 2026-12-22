import unittest
from time import perf_counter
from unittest.mock import patch

from ok.feature.Box import Box

from src.data.home_buildings import HomeBuilding
from src.data.home_tabs import Order
from src.home import optimization as opt
from src.home.building_session import BuildingObservation
from src.home.planner import plan
from src.home.scheduler import max_craftable, preview_request, select_orders


def state(stock, *requests):
    snapshot = {
        "stock": {k: {"last_count": v, "consumed": 0} for k, v in stock.items()},
        "revision": 0,
        "requests": [],
        "batches": [],
    }
    for item, count in requests:
        snapshot = preview_request(snapshot, item, count)
        snapshot["revision"] += 1
    return snapshot


class PlanningTests(unittest.TestCase):
    def test_timed_inventory_and_slack(self):
        snapshot = state({300000: 8}, (1200001, 1))
        snapshot["batches"].append({"item": 350000, "id": 2, "remaining": 2, "eta_at": 150})
        with patch.object(opt, "solve", wraps=opt.solve) as solve:
            result = plan(snapshot, now=100)
        solve.assert_called_once()
        problem = solve.call_args.args[0]
        self.assertTrue(any(t.optional and t.reward[0] < 0 for t in problem.tasks))
        self.assertFalse(result.degraded)
        self.assertEqual(result.missing, {300000: 1})
        material, product = result.steps
        self.assertEqual(material.runs, 3)
        self.assertGreaterEqual(product.start, max(50, material.end))
        self.assertEqual(product.first_request, 1)
        snapshot["stock"][350000] = {"last_count": 3, "consumed": 0}
        self.assertEqual(plan(snapshot, now=100).next_ready_at, 150)

    def test_instances_and_limits(self):
        snapshot = state({300000: 2400}, (350000, 800))
        b = HomeBuilding.WORKBENCH
        observations = {(b, i): BuildingObservation(b, i, 0, Box(0, 0, 1, 1), 1) for i in range(2)}
        parallel = plan(snapshot, observations=observations)
        self.assertEqual({s.number for s in parallel.steps}, {0, 1})
        self.assertEqual([s.runs for s in parallel.steps], [400, 400])
        serial = plan(snapshot, observations={(b, 0): observations[b, 0]})
        self.assertEqual([s.runs for s in serial.steps], [500, 300])
        self.assertEqual(max(s.end for s in serial.steps), 2 * max(s.end for s in parallel.steps))

    def test_prefix_then_local_fallback(self):
        snapshot = state({300000: 12}, (350000, 2), (350001, 1))
        original = opt.solve
        for status in ("unknown", "infeasible"):
            failed = opt.Solution(status, (), (), 0)

            def fail_full(problem, **kwargs):
                return failed if len(problem.tasks) > 1 else original(problem, **kwargs)

            with patch.object(opt, "solve", side_effect=fail_full):
                result = plan(snapshot)
            self.assertEqual(result.degradation, 1)
            self.assertEqual([s.first_request for s in result.steps], [1])
            with patch.object(opt, "solve", return_value=failed):
                self.assertEqual(plan(snapshot).degradation, 2)
        for limit in (opt.TimeLimit(0), opt.TimeLimit(cancel=lambda: True)):
            result = plan(snapshot, limit=limit)
            self.assertEqual(result.degradation, 2)
            self.assertEqual([s.runs for s in result.steps], [1])
        self.assertFalse(plan(snapshot, observations={}).steps)

    def test_order_balance_tie_and_existing_reservations(self):
        snapshot = state({300000: 9}, (350000, 1))
        with patch.object(opt, "solve", wraps=opt.solve) as solve:
            selected = select_orders(snapshot, [Order(350000, 2), Order(350000, 1), Order(350000, 2)], False)
        solve.assert_called_once()
        self.assertTrue(all(t.optional for t in solve.call_args.args[0].tasks))
        self.assertEqual(selected.ingredients, ((350000, 2), (350000, 1)))
        self.assertIsNone(select_orders(state({300000: 3}, (1200001, 1)), [Order(350000, 1)], False))

    def test_order_kiln_permission_and_alternative_inputs(self):
        ore = state({303000: 81, 350006: 1, 700: 18, 708: 21})
        cards = [Order(353005, 1)]
        self.assertIsNone(select_orders(ore, cards, False))
        self.assertEqual(select_orders(ore, cards, True).ingredients, ((353005, 1),))
        mixed = select_orders(state({300000: 1}), [Order(350000, 1), Order(350006, 1)], False)
        self.assertEqual(mixed.ingredients, ((350006, 1),))

    def test_capacity_latency(self):
        start = perf_counter()
        self.assertEqual(max_craftable(state({300000: 30000}), 350000), 10000)
        self.assertLess(perf_counter() - start, 1)
