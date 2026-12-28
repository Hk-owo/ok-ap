import unittest
from collections import Counter
from unittest.mock import patch

from ok.feature.Box import Box

from src.data.home_buildings import HomeBuilding
from src.data.home_orders import FOOD_PRIORITIES, TERMINAL_RECIPES, output_ids
from src.data.home_tabs import Order
from src.home import optimization as opt
from src.home import planner
from src.home.building_session import BuildingObservation
from src.home.optimization.balance import BalanceResult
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
    def setUp(self):
        # Keep forge fill and stock reservations independent of host load. Explicit zero limits still expire.
        self.enterContext(patch("src.home.optimization.limits.perf_counter_ns", return_value=0))

    def test_stew_priority_when_either_grade_covers_the_whole_batch(self):
        stock = {1400503: 4, 1400404: 8, 1400402: 8, 1400303: 4, 400605: 4, 400604: 4}
        for priority, sauce, cabbage in (("high", 1400404, 400605), ("low", 1400402, 400604)):
            with self.subTest(priority=priority):
                item = next(k for k, v in FOOD_PRIORITIES.items() if v == priority and 9001401 in output_ids(k))
                (step,) = plan(state(stock, (item, 2)), executing=True).steps
                self.assertEqual(step.runs, 2)
                self.assertEqual(step.inputs, ((1400503, 2), (sauce, 4), (1400303, 2), (cabbage, 2)))

    def test_timed_inventory_and_slack(self):
        snapshot = state({300000: 8}, (1200001, 1))
        snapshot["batches"].append({"item": 350000, "id": 2, "remaining": 2, "eta_at": 150})
        with patch.object(opt, "solve", wraps=opt.solve) as solve:
            result = plan(snapshot, now=100)
        solve.assert_called_once()
        problem = solve.call_args.args[0]
        self.assertTrue(any(t.optional and t.reward == (0, -1) for t in problem.tasks))
        self.assertFalse(result.degraded)
        self.assertEqual(result.missing, {300000: 1})
        material, product = result.steps
        self.assertEqual(material.runs, 3)
        self.assertGreaterEqual(product.start, max(50, material.end))
        self.assertEqual(product.first_request, 1)
        snapshot["stock"][350000] = {"last_count": 3, "consumed": 0}
        self.assertEqual(plan(snapshot, now=100).next_ready_at, 100)
        snapshot["stock"][300000]["last_count"] = 0
        self.assertEqual(plan(snapshot, now=100).next_ready_at, 150)

    def test_distant_brick_batches_do_not_hide_faster_supply(self):
        data = state({351000: 0, 350000: 3227, 301000: 52344}, (1200022, 11))
        data["revision"] = 56
        data["batches"] = [{"id": 54 + i, "item": 351000, "remaining": 335, "eta_at": 355 + 5 * i} for i in range(3)]
        for slots in (1, 0):
            with self.subTest(slots=slots):
                observations = {
                    (b, 0): BuildingObservation(b, 0, 0, Box(0, 0, 1, 1), 1 if b == HomeBuilding.WORKBENCH else slots)
                    for b in (HomeBuilding.FURNACE, HomeBuilding.SMELTERY, HomeBuilding.WORKBENCH)
                }
                with patch.object(opt, "solve", wraps=opt.solve) as solve:
                    result = plan(data, now=100, executing=True, observations=observations)
                self.assertFalse(result.degraded)
                self.assertFalse(result.missing)
                problem = solve.call_args.args[0]
                reservoir = next(r for r in problem.reservoirs if r.arrivals)
                self.assertEqual(reservoir.arrivals, {255: 335, 260: 335, 265: 335})
                bricks = [s for s in result.steps if s.item == 351000]
                (box,) = [s for s in result.steps if s.item == 1200022]
                if slots:
                    self.assertEqual(sum(s.runs for s in bricks), 55)
                    self.assertTrue(
                        all(problem.tasks[i].optional and not problem.tasks[i].reward for i in reservoir.ends)
                    )
                    self.assertEqual(box.start, max(s.end for s in bricks))
                    self.assertLess(box.start, 165)
                else:
                    self.assertFalse(bricks)
                    self.assertEqual(box.start, 255)
                    self.assertEqual(result.next_ready_at, 355)

    def test_partial_arrival_and_redundant_producer(self):
        data = state({350000: 3227, 301000: 52344}, (1200022, 11))
        data["batches"] = [
            {"id": 2, "item": 351000, "remaining": 20, "eta_at": 100.1},
            {"id": 3, "item": 351000, "remaining": 335, "eta_at": 355},
        ]
        result = plan(data, now=100, executing=True)
        self.assertEqual([(s.item, s.runs, s.start) for s in result.steps], [(351000, 35, 0), (1200022, 11, 105)])
        data["batches"][0]["remaining"] = 55
        result = plan(data, now=100, executing=True)
        self.assertEqual([(s.item, s.start) for s in result.steps], [(1200022, 1)])
        data["batches"][0]["eta_at"] = 100
        self.assertEqual(plan(data, now=100, executing=True).next_ready_at, 100)

    def test_workshop_can_start_with_bricks_on_hand_before_the_last_batch_arrives(self):
        data = state({351001: 75, 353005: 133}, (1200021, 21))
        data["batches"] = [{"id": 2, "item": 351001, "remaining": 30, "eta_at": 1822}]
        b = HomeBuilding.WORKSHOP
        observations = {(b, 0): BuildingObservation(b, 0, 0, Box(0, 0, 1, 1), 1)}
        result = plan(data, now=100, executing=True, observations=observations)
        self.assertFalse(result.degraded)
        self.assertEqual([(s.item, s.runs, s.start) for s in result.steps], [(1200021, 15, 0), (1200021, 6, 1722)])
        data["stock"][351001]["last_count"] = 105
        result = plan(data, now=100, executing=True, observations=observations)
        self.assertEqual([(s.item, s.runs, s.start) for s in result.steps], [(1200021, 21, 0)])

    def test_licensed_production_cannot_fund_restricted_share(self):
        data = preview_request(state({302001: 30, 302011: 6}, (313002, 1)), 313002, 1, kiln=True)
        result = plan(data, executing=True)
        self.assertEqual(result.missing, {302002: 3})
        self.assertEqual([(s.item, s.runs, s.first_request) for s in result.steps], [(302002, 3, 2), (313002, 1, 2)])
        preview = plan(data)
        self.assertFalse(preview.degraded)
        self.assertEqual(preview.missing, result.missing)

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
            self.assertEqual([(s.item, s.runs) for s in result.steps], [(350000, 2)])
        self.assertFalse(plan(snapshot, observations={}).steps)

    def test_prefix_preserves_own_shortage_when_full_balance_expires(self):
        snapshot = state({300000: 3}, (350000, 2), (350001, 1))
        real_balance = planner._balance
        calls = 0

        def expire_full_balance(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise planner._BudgetExpired
            return real_balance(*args, **kwargs)

        with patch.object(planner, "_balance", side_effect=expire_full_balance):
            result = plan(snapshot)
        self.assertEqual(result.degradation, 1)
        self.assertEqual(result.missing, Counter({300000: 3}))

    def test_prefix_shortage_survives_failed_or_empty_prefix_schedule(self):
        snapshot = state({300000: 3}, (350000, 2), (350001, 1))
        real_balance = planner._balance
        empty = planner.Plan((), Counter({300000: 3}), "optimal", None)
        for scheduled, expected_status in ((None, "unknown"), (empty, "optimal")):
            with self.subTest(scheduled=scheduled):
                calls = 0

                def expire_full_balance(*args, **kwargs):
                    nonlocal calls
                    calls += 1
                    if calls == 1:
                        raise planner._BudgetExpired
                    return real_balance(*args, **kwargs)

                with (
                    patch.object(planner, "_balance", side_effect=expire_full_balance),
                    patch.object(planner, "_schedule", return_value=(scheduled, expected_status)),
                ):
                    result = plan(snapshot, executing=True)
                self.assertEqual(result.degradation, 2)
                self.assertEqual(result.missing, Counter({300000: 3}))
                self.assertEqual(result.status, "unknown")

    def test_empty_prefix_schedule_does_not_overwrite_full_failure_status(self):
        snapshot = state({300000: 3}, (350000, 2), (350001, 1))
        empty = planner.Plan((), Counter({300000: 3}), "optimal", None)
        with patch.object(planner, "_schedule", side_effect=[(None, "infeasible"), (empty, "optimal")]):
            result = plan(snapshot, executing=True)
        self.assertEqual(result.degradation, 2)
        self.assertEqual(result.status, "infeasible")
        self.assertEqual(result.missing, Counter({300000: 3, 300001: 3}))

    def test_execution_timeout_retains_funded_batch_and_accounts_for_running_output(self):
        building = HomeBuilding.SMELTERY
        obs = {(building, 0): BuildingObservation(building, 0, 0, Box(0, 0, 1, 1), 2)}
        for ore, requested, started, expected in ((900, 230, 17, 213), (302, 230, 17, 100), (2100, 690, 0, 500)):
            with self.subTest(ore=ore, requested=requested, started=started):
                data = state({303007: ore, 350006: 800}, (353005, requested))
                if started:
                    data["batches"] = [{"id": 2, "item": 353005, "remaining": started, "eta_at": 120}]
                with patch.object(planner, "_finalize", side_effect=planner._BudgetExpired):
                    result = plan(data, observations=obs, executing=True, now=100)
                self.assertTrue(result.degraded)
                step = result.steps[0]
                self.assertEqual((step.item, step.runs, step.number, step.start), (353005, expected, 0, 0))
                self.assertEqual(step.end, expected * TERMINAL_RECIPES[353005].seconds)

    def test_direct_execution_fallback_respects_existing_batches_and_real_stock(self):
        data = state({300000: 24}, (350000, 16))
        data["batches"] = [{"id": 2, "item": 350000, "remaining": 10, "eta_at": 120}]
        result = plan(data, executing=True, now=100, limit=opt.TimeLimit(0))
        self.assertEqual([s.runs for s in result.steps], [6])
        data["batches"][0]["remaining"] = 16
        self.assertFalse(plan(data, executing=True, limit=opt.TimeLimit(0)).steps)

    def test_timeout_respects_free_slots_and_excluded_instances(self):
        data = state({300000: 5400}, (350000, 1800))
        building = HomeBuilding.WORKBENCH
        observations = {
            (building, i): BuildingObservation(building, i, 0, Box(0, 0, 1, 1), free)
            for i, free in enumerate((0, 4, 2, 1))
        }
        excluded = {(TERMINAL_RECIPES[350000].recipe_id, building, 1)}
        with patch.object(planner, "_schedule", side_effect=planner._BudgetExpired):
            result = plan(data, observations=observations, excluded=excluded, executing=True)
        self.assertEqual(
            [(s.number, s.runs, s.start) for s in result.steps], [(2, 500, 0), (3, 500, 0), (2, 500, 1500)]
        )

    def test_order_graph_timeout_preserves_cause(self):
        with (
            patch.object(planner, "_graph", side_effect=planner._BudgetExpired),
            self.assertRaisesRegex(TimeoutError, "Order selection timed out") as error,
        ):
            select_orders(state({}), [Order(350000, 1)], False)
        self.assertIsInstance(error.exception.__cause__, planner._BudgetExpired)

    def test_order_solver_timeout_requires_feasible_selection(self):
        def stop_solver(groups, stock, limit, **kwargs):
            limit.stopped = True
            return result

        for result in (
            None,
            BalanceResult({}, Counter(), (), "optimal"),
            BalanceResult({}, Counter({300000: 1}), (0,), "optimal"),
        ):
            with (
                self.subTest(result=result),
                patch.object(opt, "solve_balance", side_effect=stop_solver),
                self.assertRaisesRegex(TimeoutError, "Order selection timed out"),
            ):
                select_orders(state({}), [Order(350000, 1)], False)

        result = BalanceResult({}, Counter(), (0,), "feasible")
        with patch.object(opt, "solve_balance", side_effect=stop_solver):
            selected = select_orders(state({350000: 1}), [Order(350000, 1)], False)
            self.assertEqual(selected.ingredients, ((350000, 1),))

        result = BalanceResult({}, Counter({300000: 1}), (0,), "feasible", baseline_verified=True)
        with patch.object(opt, "solve_balance", side_effect=stop_solver):
            selected = select_orders(state({350000: 1}), [Order(350000, 1)], False)
            self.assertEqual(selected.ingredients, ((350000, 1),))

    def test_order_unproven_empty_result_raises_instead_of_clearing(self):
        cards = [Order(350000, 1)] * 13
        for result in (None, BalanceResult({}, Counter(), (), "feasible")):
            with (
                self.subTest(result=result),
                patch.object(opt, "solve_balance", return_value=result),
                self.assertRaisesRegex(TimeoutError, "Order selection timed out"),
            ):
                select_orders(state({350000: 13}), cards, False)

    def test_order_selection_without_available_stock(self):
        with patch.object(opt, "TimeLimit", return_value=opt.TimeLimit()):
            self.assertIsNone(select_orders(state({}), [Order(350000, 1)], False))

    def test_order_balance_tie_and_existing_reservations(self):
        snapshot = state({300000: 9}, (350000, 1))
        with patch.object(opt, "solve_balance", wraps=opt.solve_balance) as solve:
            selected = select_orders(snapshot, [Order(350000, 2), Order(350000, 1), Order(350000, 2)], False)
        solve.assert_called_once()
        self.assertTrue(solve.call_args.kwargs["balance_only"])
        self.assertEqual(selected.ingredients, ((350000, 2), (350000, 1)))
        self.assertIsNone(select_orders(state({300000: 3}, (1200001, 1)), [Order(350000, 1)], False))

    def test_order_kiln_permission_and_alternative_inputs(self):
        ore = state({303000: 81, 350006: 1, 700: 18, 708: 21})
        cards = [Order(353005, 1)]
        self.assertIsNone(select_orders(ore, cards, False))
        self.assertEqual(select_orders(ore, cards, True).ingredients, ((353005, 1),))
        mixed = select_orders(state({300000: 1}), [Order(350000, 1), Order(350006, 1)], False)
        self.assertEqual(mixed.ingredients, ((350006, 1),))

    def test_order_variants_after_rejecting_middle_card(self):
        cards = [Order(350000, 1), Order(350001, 2), Order(350006, 4)]
        selected = select_orders(state({300000: 4, 300001: 4}), cards, False)
        self.assertEqual(selected.ingredients, ((350000, 1), (350006, 4)))

    def test_execution_uses_only_real_supply(self):
        data = state({302026: 5}, (350000, 1), (1200029, 1))
        result = plan(data, executing=True)
        self.assertEqual(result.missing, {300000: 3})
        self.assertEqual([(s.item, s.start) for s in result.steps], [(1200029, 0)])
        data = state({350000: 3}, (1200001, 1))
        data["batches"].append({"item": 350000, "id": 2, "remaining": 2, "eta_at": 150})
        self.assertEqual(plan(data, now=100, executing=True).next_ready_at, 150)

    def test_cancel_during_forge_enumeration(self):
        data = state({}, (50133, 4))
        with patch.object(planner, "_variants", wraps=planner._variants) as expand:
            limit = opt.TimeLimit(cancel=lambda: expand.call_count >= 2)
            result = plan(data, limit=limit)
            self.assertTrue(limit.stopped)
            self.assertTrue(result.degraded)
            self.assertFalse(result.steps)
            self.assertLessEqual(expand.call_count, 3)
        with patch.object(planner, "_forge_parts") as parts:
            self.assertFalse(plan(data, limit=opt.TimeLimit(0)).steps)
            self.assertFalse(list(planner.ready_forging(data, set(), limit=opt.TimeLimit(0))))
            parts.assert_not_called()

    def test_trim_bricks_to_actual_box_demand(self):
        data = state({350000: 5, 301000: 52344}, (1200022, 11))
        data["batches"] = [{"id": 2, "item": 351000, "remaining": 335, "eta_at": 355}]
        obs = {
            (b, 0): BuildingObservation(b, 0, 0, Box(0, 0, 1, 1), 1)
            for b in (HomeBuilding.FURNACE, HomeBuilding.SMELTERY, HomeBuilding.WORKBENCH)
        }
        result = plan(data, now=100, executing=True, observations=obs)
        bricks = [s for s in result.steps if s.item == 351000]
        (box,) = [s for s in result.steps if s.item == 1200022]
        self.assertEqual(sum(s.runs for s in bricks), 5)
        self.assertEqual(box.runs, 1)
        self.assertEqual(box.start, max(s.end for s in bricks))
        self.assertLessEqual(box.start, 15)
        self.assertLess(box.start, 255)

    def test_capacity_cut_reserves_only_unsettled_inputs(self):
        for settled in (True, False):
            with self.subTest(settled=settled):
                reserved = opt.BalanceGroup("B", 0, (), restricted=True)
                choice = opt.BalanceGroup("C", 2, (Counter(X=1), Counter(B=1)))
                groups = [
                    opt.BalanceGroup("A", 1, (Counter(B=1, Z=1),), restricted=True),
                    *([reserved, choice] if settled else [choice, reserved]),
                    opt.BalanceGroup("B", 0, ()),
                    opt.BalanceGroup("X", 0, ()),
                    opt.BalanceGroup("Z", 0, (), restricted=True),
                ]
                # Z forces the non-exact pass. One B and one X remain for C.
                result = opt.solve_balance(groups, Counter(B=2, X=1), opt.TimeLimit())
                assert result is not None
                self.assertEqual(result.missing, {"Z": 1})

    def test_balance_minimizes_runs_and_reports_truncation(self):
        groups = [
            opt.BalanceGroup("A", 1, (Counter(B=1), Counter(C=1))),
            opt.BalanceGroup("B", 0, (Counter(E=1),)),
            opt.BalanceGroup("C", 0, (Counter(D=1),)),
            opt.BalanceGroup("E", 0, (Counter(D=1),)),
            opt.BalanceGroup("D", 0, ()),
        ]
        result = opt.solve_balance(groups, Counter(D=1), opt.TimeLimit())
        assert result is not None
        self.assertEqual(result.counts, {(0, 1): 1, (2, 0): 1})
        self.assertEqual(result.status, "optimal")
        with patch("src.home.optimization.balance.BalanceResult", wraps=type(result)) as create:
            limit = opt.TimeLimit(cancel=lambda: create.called)
            partial = opt.solve_balance(groups, Counter(D=1), limit)
            assert partial is not None
            self.assertEqual(partial.status, "feasible")
            self.assertFalse(partial.missing)
            self.assertIn(sum(partial.counts.values()), (2, 3))

    def test_cancel_food_generation_does_not_cache_partial_choices(self):
        with patch.object(planner, "_food_cache", {}):
            checks = iter([False, False, True])
            with self.assertRaises(planner._BudgetExpired):
                planner._food_choices(9001403, opt.TimeLimit(cancel=lambda: next(checks)))
            self.assertNotIn(9001403, planner._food_cache)
            self.assertGreater(len(planner._food_choices(9001403)), 2)

    def test_cancel_during_producer_cleanup(self):
        data = state({350000: 5, 301000: 52344}, (1200022, 11))
        with patch.object(opt, "delays", wraps=opt.delays) as delays:
            limit = opt.TimeLimit(cancel=lambda: delays.called)
            result = plan(data, executing=True, limit=limit)
            self.assertTrue(limit.stopped)
            self.assertTrue(result.degraded)
            self.assertEqual(delays.call_count, 1)

    def test_craftable_quantity_cap_and_material_shortfall(self):
        self.assertEqual(max_craftable(state({300000: 30000}), 350000, limit=opt.TimeLimit()), 10000)
        self.assertEqual(max_craftable(state({300000: 300000}), 350000, limit=opt.TimeLimit()), 99999)
        data = state({300000: 20000, 300001: 50000}, (350006, 99999))
        self.assertEqual(plan(data, lightweight=True, limit=opt.TimeLimit()).missing.total(), 29999)

    def test_dual_track_shared_producer_trims_to_executable_targets(self):
        # Restricted request lacks kiln license for 302002; only the 4 licensed
        # requests are executable and must produce exactly 12 matching 302002
        # (4 * 3) without orphan production or degraded fallback.
        data = state({302001: 300, 302011: 100}, (313002, 2))
        data = preview_request(data, 313002, 4, kiln=True)
        result = plan(data, executing=True)
        self.assertFalse(result.degraded)
        self.assertEqual(result.status, "optimal")
        self.assertEqual(result.missing, {302002: 6})
        totals = Counter()
        for step in result.steps:
            totals[step.item] += step.runs
        self.assertEqual(totals, Counter({313002: 4, 302002: 12}))

        # Synthetic 1-to-1 dual-track shared producer check: 4 executable targets
        # produce exactly 4 matching intermediates with zero orphans.
        groups = [
            opt.BalanceGroup("R", 2, (Counter(M=1),), restricted=True),
            opt.BalanceGroup("U", 4, (Counter(M=1),), restricted=False),
            opt.BalanceGroup("M", 0, (), restricted=True),
            opt.BalanceGroup("M", 0, (Counter(raw=1),), restricted=False),
            opt.BalanceGroup("raw", 0, (), restricted=False),
        ]
        mix = opt.solve_executable_mix(groups, Counter(raw=100), opt.TimeLimit())
        assert mix is not None
        self.assertEqual(mix.status, "optimal")
        self.assertEqual(mix.counts, {(1, 0): 4, (3, 0): 4})

    def test_small_multivariant_shortage_splits_integer_runs(self):
        # Request 2 units of a multi-variant recipe when real stock only funds 1.
        # Must schedule 1 unit instead of returning false optimal with 0 steps.
        for item, stock in (
            (303004, {303000: 9, 700: 4}),
            (350006, {300000: 1}),
            (9001403, {1400503: 2, 1400403: 4, 1400303: 2, 400603: 2}),
        ):
            with self.subTest(item=item):
                data = state(stock)
                data = preview_request(data, item, 2, kiln=True)
                result = plan(data, executing=True)
                self.assertFalse(result.degraded)
                self.assertTrue(result.missing)
                self.assertEqual(sum(s.runs for s in result.steps if s.item == item), 1)

    def test_large_mixed_variant_shortage_preserves_optimal_floor(self):
        # Adding 1 unit of each alternative particle 700..707 must never starve
        # the primary particle 708 path under shortage execution.
        base_stock = {303000: 3000, 350006: 500, 708: 1500, **dict.fromkeys(range(700, 708), 1)}
        for item, requested, expected in (
            (303004, 500, 333),
            (303007, 200, 111),
            (353005, 100, 37),
        ):
            with self.subTest(item=item):
                data = state(base_stock)
                data = preview_request(data, item, requested, kiln=True)
                result = plan(data, executing=True)
                self.assertFalse(result.degraded)
                self.assertEqual(sum(s.runs for s in result.steps if s.item == item), expected)
                inventory = Counter(base_stock)
                for step in sorted(result.steps, key=lambda s: s.start):
                    for k, n in step.inputs:
                        inventory[k] -= n * step.runs
                        self.assertGreaterEqual(inventory[k], 0, (item, k, step))
                    inventory[step.item] += step.runs

    def test_plan_incomplete_marks_unproven_shortfall_feasible(self):
        self.assertFalse(planner.Plan((), Counter(), "feasible", None).incomplete)
        self.assertTrue(planner.Plan((), Counter({300000: 1}), "feasible", None).incomplete)
        self.assertFalse(planner.Plan((), Counter({300000: 1}), "optimal", None).incomplete)
        self.assertTrue(planner.Plan((), Counter(), "unknown", None).incomplete)
        self.assertTrue(planner.Plan((), Counter(), "optimal", None, degradation=1).incomplete)

    def test_isolated_snapshot_and_component_decomposition_skip_unrelated_requests(self):
        stew = next(k for k, v in FOOD_PRIORITIES.items() if v == "high" and 9001401 in output_ids(k))
        data = state(
            {
                300000: 90,
                313011: 100,
                701: 2000,
                353007: 96,
                353012: 48,
                303018: 24,
                353002: 40,
                353005: 30,
                1400503: 40,
                1400403: 80,
                1400303: 40,
                400603: 40,
            },
            (stew, 15),
        )
        self.assertEqual(planner.isolated_snapshot(data, 350000)["requests"], [])
        self.assertEqual(planner.isolated_snapshot(data, 50133)["requests"], [])
        self.assertEqual(len(planner.isolated_snapshot(data, stew)["requests"]), 1)

        with patch.object(planner, "_food_choices", side_effect=AssertionError("Unrelated food must not expand")):
            self.assertEqual(max_craftable(data, 350000), 30)
            self.assertEqual(max_craftable(data, 50133), 5)
            sub_wood = planner.isolated_snapshot(data, 350000)
            self.assertEqual(plan(preview_request(sub_wood, 350000, 7), lightweight=True).recipe_runs(), {302001: 7})
            sub_equip = planner.isolated_snapshot(data, 50133)
            # Post-processing expands the chosen single combo (353002: 40 // 20 = 2) from surplus,
            # while ready_forging picks the best ready combo (353005: 30 // 10 = 3) and capacity mixes 2 + 3 = 5.
            self.assertEqual(plan(preview_request(sub_equip, 50133, 1), lightweight=True).recipe_runs(), {16: 2})
            self.assertEqual(next(planner.ready_forging(preview_request(sub_equip, 50133, 1), set())).runs, 3)

        # Disjoint components solve independently inside solve_balance while preserving exact totals.
        combined = preview_request(preview_request(data, 350000, 7), 50133, 1)
        result = plan(combined, lightweight=True)
        self.assertFalse(result.incomplete)
        self.assertFalse(result.missing)
        self.assertEqual(result.recipe_runs()[302001], 7)
        self.assertEqual(result.recipe_runs()[16], 2)

    def test_forge_fill_never_starves_coexisting_ordinary_request(self):
        # 50045 (recipe 7) and 1200019 share 353002 ingots (5 each).
        order_rid = TERMINAL_RECIPES[1200019].recipe_id
        base_stock = {313011: 25, 353002: 10, 702: 1000, 353012: 40}
        tight = state(base_stock, (50045, 1), (1200019, 1))
        tight_plan = plan(tight, lightweight=True)
        self.assertFalse(tight_plan.missing)
        self.assertEqual(tight_plan.recipe_runs()[7], 1)
        self.assertEqual(tight_plan.recipe_runs()[order_rid], 1)
        # Runtime ready_forging also respects the global allocation and protects later 1200019.
        self.assertEqual(next(planner.ready_forging(tight, set())).runs, 1)

        # Partial surplus (20 ingots -> 5 reserved for 1200019, 15 left for 50045) fills as much as possible (3 slots).
        partial = state({**base_stock, 353002: 20}, (50045, 1), (1200019, 1))
        partial_plan = plan(partial, lightweight=True)
        self.assertFalse(partial_plan.missing)
        self.assertEqual(partial_plan.recipe_runs()[7], 3)
        self.assertEqual(partial_plan.recipe_runs()[order_rid], 1)
        self.assertEqual(next(planner.ready_forging(partial, set())).runs, 3)

        # Full surplus (25 ingots) fills all 4 slots while keeping 5 ingots for 1200019.
        plenty = state({**base_stock, 353002: 25}, (50045, 1), (1200019, 1))
        plenty_plan = plan(plenty, lightweight=True)
        self.assertFalse(plenty_plan.missing)
        self.assertEqual(plenty_plan.recipe_runs()[7], 4)
        self.assertEqual(plenty_plan.recipe_runs()[order_rid], 1)
        self.assertEqual(next(planner.ready_forging(plenty, set())).runs, 4)

        # Under strict shortage (5 ingots total), earlier 50045 still gets its own requested 1 run.
        scarce = state({**base_stock, 353002: 5}, (50045, 1), (1200019, 1))
        self.assertEqual(next(planner.ready_forging(scarce, set())).runs, 1)

        # If the optional global fill plan times out, outer limit stays alive and ready_forging falls back to base_runs.
        outer_limit = opt.TimeLimit(150)
        with patch.object(planner, "_sub_limit", return_value=opt.TimeLimit(0)):
            fallback_ready = next(planner.ready_forging(plenty, set(), limit=outer_limit))
        self.assertFalse(outer_limit.stopped)
        self.assertEqual((fallback_ready.key, fallback_ready.runs), (7, 1))

        # Ordinary max_craftable lets existing 50045 keep its 1 guaranteed run and yield opportunistic fill slots.
        only_equip = state({**base_stock, 353002: 20}, (50045, 1))
        self.assertEqual(max_craftable(only_equip, 1200019), 3)

    def test_forge_fill_preserves_candidate_priority_over_fill_count(self):
        # 50045 candidates are [7, 8, 19, 6]. Give 2 runs for recipe 7 and 4 runs for recipe 8.
        stock = {
            313011: 10,
            353002: 10,
            702: 400,
            353012: 16,
            313001: 20,
            353001: 20,
            700: 800,
            353007: 32,
        }
        data = state(stock, (50045, 1))
        result = plan(data, lightweight=True)
        self.assertFalse(result.missing)
        self.assertEqual([(s.key, s.runs) for s in result.steps], [(7, 2)])
        ready = next(planner.ready_forging(data, set()))
        self.assertEqual((ready.key, ready.runs), (7, 2))

    def test_forge_fill_probes_intermediates_up_to_four_slots_without_starving(self):
        # 50045 qty=1 with 0 ready 313011 and raw 305902 for 4 runs expands 20x 313011 for 4 slots in execution.
        stock = {353012: 32, 313011: 0, 353002: 20, 702: 800, 305902: 60}
        result = plan(state(stock, (50045, 1)), executing=True)
        self.assertFalse(result.missing)
        self.assertEqual([(s.key, s.runs) for s in result.steps], [(309001, 20)])
        self.assertEqual(plan(state(stock, (50045, 1)), lightweight=True).recipe_runs(), {7: 4, 309001: 20})

        # Partial raw materials (305902 for 3 runs) fills as much as possible (3 slots -> 15x 313011).
        partial = state({**stock, 305902: 45}, (50045, 1))
        self.assertEqual(plan(partial, lightweight=True).recipe_runs(), {7: 3, 309001: 15})
        self.assertEqual([(s.key, s.runs) for s in plan(partial, executing=True).steps], [(309001, 15)])

        # Coexisting later 1200019 (needs 5x 353002) restricts 50045's intermediate upgrade to 3 slots (15 ingots left).
        shared = state(stock, (50045, 1), (1200019, 1))
        shared_plan = plan(shared, lightweight=True)
        self.assertFalse(shared_plan.missing)
        self.assertEqual(shared_plan.recipe_runs()[7], 3)
        self.assertEqual(shared_plan.recipe_runs()[309001], 15)
        self.assertEqual(shared_plan.recipe_runs()[TERMINAL_RECIPES[1200019].recipe_id], 1)

        # If the upgrade probe times out, the optimal baseline plan is preserved intact without becoming incomplete.
        with patch.object(planner, "_sub_limit", return_value=opt.TimeLimit(0)):
            fallback = plan(state(stock, (50045, 1)), lightweight=True)
            self.assertFalse(fallback.incomplete)
            self.assertEqual(fallback.status, "optimal")
            self.assertEqual(fallback.recipe_runs(), {7: 1, 309001: 5})

        # Unready earlier equipment's opportunistic 4-slot fill must not hide a later immediately ready equipment order.
        mixed = state(
            {313011: 0, 305902: 60, 353002: 100, 702: 800, 353012: 40, 313002: 5, 706: 400},
            (50045, 1),
            (50140, 1),
        )
        self.assertEqual([(s.item, s.key, s.runs) for s in planner.ready_forging(mixed, set())], [(50140, 18, 1)])
        locked_plan = plan(mixed, unavailable={8}, lightweight=True)
        self.assertFalse(locked_plan.missing)
        self.assertEqual(locked_plan.recipe_runs(), {7: 3, 18: 1, 309001: 15})
        self.assertEqual([(s.item, s.key, s.runs) for s in planner.ready_forging(mixed, {8})], [(50140, 18, 1)])
        # Even with extra non-shared inputs, 50140's opportunistic fill still respects 50045's global reservation.
        extra = state(
            {313011: 0, 305902: 60, 353002: 100, 702: 800, 353012: 40, 313002: 20, 706: 1600},
            (50045, 1),
            (50140, 1),
        )
        self.assertEqual([(s.item, s.key, s.runs) for s in planner.ready_forging(extra, {8})], [(50140, 18, 1)])

    def test_preview_materials_excludes_target_product_and_splits_covered_craft_missing(self):
        # CARVING (1200001) x2 needs 10 BOARD (350000); stock has 4 BOARD + 10 WOOD (300000) -> crafts 6 BOARD (needs 18 WOOD -> 10 covered + 8 missing).
        base_snapshot = state({300000: 10, 350000: 4})
        baseline = plan(base_snapshot, lightweight=True)
        trial = planner.preview_request(base_snapshot, 1200001, 2)
        result = plan(trial, lightweight=True)
        self.assertEqual(
            planner.preview_materials(result, baseline),
            (
                planner.MaterialNeed(300000, covered=10, craft=0, missing=8),
                planner.MaterialNeed(350000, covered=4, craft=6, missing=0),
            ),
        )
        # In-flight batches also count under covered (existing stock + in-flight supply), never as missing or new craft.
        in_flight_snapshot = {
            **state({300000: 0, 350000: 0}),
            "batches": [{"id": 1, "item": 350000, "recipe_id": 302001, "remaining": 5, "eta_at": 100}],
        }
        base_if = plan(in_flight_snapshot, lightweight=True)
        res_if = plan(planner.preview_request(in_flight_snapshot, 1200001, 1), lightweight=True)
        self.assertEqual(
            planner.preview_materials(res_if, base_if),
            (planner.MaterialNeed(350000, covered=5, craft=0, missing=0),),
        )

    def test_craftable_bound_respects_kiln_flag_for_equipment_probe(self):
        # 50140 (recipe 18) can reach 353002 via kiln chain 303000 + 700 -> 303001 -> 303004 -> 353002 only when kiln=True.
        data = state({302002: 15, 706: 400, 353012: 12, 300000: 20, 303000: 540, 700: 240})
        self.assertEqual(planner.craftable_bound(data, 50140, kiln=False), planner.CraftableBound(0, True, 1))
        self.assertEqual(planner.craftable_bound(data, 50140, kiln=True), planner.CraftableBound(1, True, 2))


class GlobalSchedulingTests(unittest.TestCase):
    def test_exact_cutoff_and_unlimited_nodes(self):
        options = planner.PlanningOptions(node_limit=None, budget_ms=None)
        with patch.object(opt, "solve", wraps=opt.solve) as exact:
            result = plan(state({300000: 18000}, (350000, 6000)), options=options)
        self.assertEqual(len(result.steps), 12)
        self.assertIsNone(exact.call_args.kwargs["node_limit"])

    def test_full_mix_survives_refinement_timeout(self):
        for requests in ([(1200022, 2000)], [(1200022, 1)] * 2000):
            data = state({300000: 30000, 301000: 30000}, *requests)
            budget = opt.TimeLimit(500)

            original = opt.improve

            def expire(problem, initial, **kwargs):
                budget.stopped = True
                return original(problem, initial, **kwargs)

            with (
                patch.object(opt, "solve", side_effect=AssertionError("unexpected branching")),
                patch.object(opt, "delays", side_effect=AssertionError("unexpected trimming")),
                patch.object(opt, "improve", side_effect=expire) as improve,
            ):
                result = plan(data, executing=True, limit=budget)
            improve.assert_called_once()
            self.assertFalse(result.degraded)
            self.assertEqual(len(result.steps), 60)
            self.assertEqual(sum(s.runs for s in result.steps if s.item == 1200022), 2000)
            self.assertEqual(result.makespan, max(s.end for s in result.steps))

    def test_partial_schedule_only_skips_optional_tasks(self):
        modes = (opt.Mode("a", 1),)
        inventory = opt.Reservoir(0, starts={1: -1})
        for optional, status in ((False, "unknown"), (True, "feasible")):
            with self.subTest(optional=optional):
                tasks = (opt.Task(modes), opt.Task(modes, optional=optional))
                result = opt.list_schedule(opt.Problem(tasks, reservoirs=(inventory,)), partial=True)
                self.assertEqual(result.status, status)
                if optional:
                    self.assertEqual(result.makespan, 1)
                    self.assertIsNone(result.intervals[1])

    def test_arrivals_and_machine_order(self):
        block = opt.Task((opt.Mode("a", 3), opt.Mode("b", 3)), optional=True)
        tasks = (block,) * 6 + (opt.Task((opt.Mode("c", 2),)), opt.Task((opt.Mode("d", 5),)))
        inventory = opt.Reservoir(0, starts={6: -6}, ends=dict.fromkeys(range(6), 1), arrivals={12: 2})
        problem = opt.Problem(tasks, reservoirs=(inventory,))
        result = opt.list_schedule(problem, active=range(2, 8))
        self.assertEqual([j.start if j else None for j in result.intervals], [0, 0, 3, 3, None, None, 12, 0])
        self.assertEqual(result.makespan, 14)
        self.assertIsNone(opt.delays(problem, {i: j for i, j in enumerate(result.intervals) if j}))
        for machine in ("a", "b"):
            self.assertEqual([j.start for j in result.intervals if j and j.machine == machine], [0, 3])
        self.assertIsNone(opt.list_schedule(problem, active=[6, 7]).makespan)

    def test_dispatch_repair_improves_inventory_chain(self):
        problem = opt.Problem(
            (opt.Task((opt.Mode("a", 10),)), opt.Task((opt.Mode("a", 1),)), opt.Task((opt.Mode("b", 10),))),
            reservoirs=(opt.Reservoir(0, starts={2: -1}, ends={1: 1}),),
        )
        initial = opt.list_schedule(problem)
        self.assertEqual(initial.makespan, 21)
        improved = opt.improve(problem, initial, dispatch=True)
        self.assertEqual(improved.makespan, 11)
        self.assertIsNone(opt.delays(problem, {i: j for i, j in enumerate(improved.intervals) if j}))

    def test_large_mix_credits_wip_only_after_arrival(self):
        data = state({350000: 10000, 301000: 28500}, (1200022, 2000))
        data["batches"] = [{"id": 2, "item": 351000, "remaining": 500, "eta_at": 60000}]
        result = plan(data, now=0, executing=True, limit=opt.TimeLimit())
        self.assertFalse(result.degraded)
        self.assertFalse(result.missing)
        bricks = [s for s in result.steps if s.item == 351000]
        boxes = [s for s in result.steps if s.item == 1200022]
        self.assertEqual(sum(s.runs for s in bricks), 9500)
        self.assertEqual(sum(s.runs for s in boxes), 2000)
        self.assertGreaterEqual(boxes[-1].start, 60000)
        self.assertLess(boxes[0].start, 60000)

    def test_large_shared_partial_shortage_does_not_deadlock(self):
        data = state({300000: 20000}, (350000, 7000), (350006, 7000))
        result = plan(data, now=0, executing=True, limit=opt.TimeLimit())
        self.assertFalse(result.degraded)
        self.assertEqual(result.missing, {300000: 8000})
        self.assertTrue(result.steps)
        used = sum(n * s.runs for s in result.steps for k, n in s.inputs if k == 300000)
        self.assertLessEqual(used, 20000)

    def test_partial_execution_trims_orphan_and_excess_upstream_producers(self):
        from src.home.terminal import request_row

        # 1. Zero schedulable downstream: never waste 30,000 softwood on 10,000 unused planks.
        no_downstream = {
            "revision": 1,
            "requests": [request_row(1, 1200022, 2000, kiln=True)],
            "stock": {300000: {"last_count": 30000, "consumed": 0}},
            "batches": [],
        }
        result = plan(no_downstream, now=0, executing=True)
        self.assertFalse(result.degraded)
        self.assertEqual(result.missing, {301000: 30000})
        self.assertEqual(result.steps, ())

        # 2. Partial downstream (10 boxes funded by 150 dust stone): trim planks from 10,000 down to 50.
        partial_downstream = {
            "revision": 1,
            "requests": [request_row(1, 1200022, 2000, kiln=True)],
            "stock": {
                300000: {"last_count": 30000, "consumed": 0},
                301000: {"last_count": 150, "consumed": 0},
            },
            "batches": [],
        }
        result = plan(partial_downstream, now=0, executing=True)
        self.assertFalse(result.degraded)
        self.assertEqual(sum(s.runs for s in result.steps if s.item == 1200022), 10)
        self.assertEqual(sum(s.runs for s in result.steps if s.item == 350000), 50)
        self.assertEqual(sum(s.runs for s in result.steps if s.item == 351000), 50)

        # 3. Independent plank request alongside unscheduled downstream: keep only the 10 requested planks.
        independent = {
            "revision": 2,
            "requests": [request_row(1, 350000, 10), request_row(2, 1200022, 2000, kiln=True)],
            "stock": {300000: {"last_count": 30000, "consumed": 0}},
            "batches": [],
        }
        result = plan(independent, now=0, executing=True)
        self.assertFalse(result.degraded)
        self.assertEqual(sum(s.runs for s in result.steps if s.item == 350000), 10)
        self.assertEqual(sum(s.runs for s in result.steps if s.item == 1200022), 0)

    def test_disjunctive_propagation_preserves_explicit_predecessors(self):
        tasks = []
        for k in reversed(range(4)):
            preds = (len(tasks) + 3,) if k else ()
            tasks.append(opt.Task((opt.Mode(str(k), 1),), predecessors=preds, deadline=100 * k + 11))
            tasks.append(opt.Task((opt.Mode(str(k), 100),), release=100 * k))
        tasks.append(opt.Task((opt.Mode("z", 1),), predecessors=(1,)))
        for name, res in (
            ("schedule", opt.schedule(tasks)),
            ("solve", opt.solve(opt.Problem(tuple(tasks)))),
        ):
            with self.subTest(entry=name):
                self.assertEqual(res.status, "optimal")
                self.assertEqual(res.makespan, 405)
                assert res.intervals[1] is not None and res.intervals[-1] is not None
                self.assertEqual(res.intervals[1].end, 404)
                self.assertEqual(res.intervals[-1].start, 404)
                for i, task in enumerate(tasks):
                    cur = res.intervals[i]
                    assert cur is not None
                    for p in task.predecessors:
                        pred = res.intervals[p]
                        assert pred is not None
                        self.assertLessEqual(pred.end, cur.start)

    def test_list_schedule_returns_completed_plan_despite_stale_heap_entries(self):
        from itertools import count

        problem = opt.Problem(tuple(opt.Task((opt.Mode("a", n), opt.Mode("b", n))) for n in (1, 2)))
        for stop, expected_status, expected_count in ((5, "unknown", 0), (6, "feasible", 2), (7, "feasible", 2)):
            with self.subTest(stop=stop):
                calls = count(1)
                limit = opt.TimeLimit(cancel=lambda calls=calls, stop=stop: next(calls) >= stop)
                result = opt.list_schedule(problem, priorities=[(1,), (2,)], limit=limit)
                self.assertEqual(result.status, expected_status)
                self.assertEqual(sum(j is not None for j in result.intervals), expected_count)

    def test_time_limit_state_and_nested_local_timeout(self):
        parent = opt.TimeLimit(500)
        self.assertIs(parent.current_state(), opt.LimitState.RUNNING)
        child = parent.nested(0)
        self.assertTrue(child.reached())
        self.assertIs(child.current_state(), opt.LimitState.TIME)
        self.assertTrue(child.local_timeout)
        self.assertEqual(child.remaining_ms(), 0.0)
        self.assertFalse(parent.reached())

        cancelled = False
        calls = 0

        def one_shot_cancel():
            nonlocal calls
            calls += 1
            return cancelled and calls == 1

        outer = opt.TimeLimit(500, cancel=one_shot_cancel)
        inner = outer.nested(500)
        cancelled = True
        self.assertTrue(inner.reached())
        self.assertIs(inner.current_state(), opt.LimitState.EXTERNAL)
        self.assertFalse(inner.local_timeout)
        self.assertEqual(calls, 1)

    def test_shortage_execution_preserves_stocked_multi_variant_kiln_chains(self):
        from src.home.terminal import request_row

        cases = [
            ("303007_700", 303007, 2000, {303000: 3000, 700: 2000}, "optimal", 111),
            ("303004_708", 303004, 2000, {303000: 3000, 708: 1500}, "optimal", 333),
            ("353005_700", 353005, 2000, {303000: 3000, 700: 2000, 300000: 500}, "optimal", 37),
            ("303004_500_mixed", 303004, 500, {303000: 3000, **dict.fromkeys(range(700, 708), 1), 708: 1500}, None, 8),
            ("303007_all_particles", 303007, 2000, {303000: 3000, **dict.fromkeys(range(700, 709), 2000)}, None, 111),
        ]
        for name, item, qty, stock, expected_status, min_made in cases:
            with self.subTest(case=name):
                data = {
                    "revision": 1,
                    "requests": [request_row(1, item, qty, kiln=True)],
                    "stock": {k: {"last_count": v, "consumed": 0} for k, v in stock.items()},
                    "batches": [],
                }
                res = plan(data, now=0, executing=True)
                self.assertFalse(res.degraded)
                if expected_status is not None:
                    self.assertEqual(res.status, expected_status)
                self.assertGreaterEqual(sum(s.runs for s in res.steps if s.item == item), min_made)

    def test_disjunctive_overload_checker_catches_subset_behind_loose_deadline(self):
        from src.home.optimization.solver import _bounds

        tasks = (
            opt.Task((opt.Mode("m", 1),), deadline=100),
            opt.Task((opt.Mode("m", 6),), deadline=10),
            opt.Task((opt.Mode("m", 6),), deadline=10),
        )
        modes = tuple(t.modes[0] for t in tasks)
        self.assertIsNone(_bounds(tasks, modes, (), 100))
        res = opt.schedule(tasks)
        self.assertEqual(res.status, "infeasible")
        self.assertEqual(res.nodes, 1)

    def test_tabu_follows_reservoir_critical_path_across_machines(self):
        from random import Random

        from src.home.optimization.local_search import tabu

        problem = opt.Problem(
            (opt.Task((opt.Mode("a", 10),)), opt.Task((opt.Mode("a", 1),)), opt.Task((opt.Mode("b", 10),))),
            reservoirs=(opt.Reservoir(0, starts={2: -1}, ends={1: 1}),),
        )
        initial = opt.list_schedule(problem)
        self.assertEqual(initial.makespan, 21)
        improved = tabu(problem, initial, set(), Random(0), opt.TimeLimit(), rounds=1, budget=20, dispatch=True)
        self.assertEqual(improved.makespan, 11)
        self.assertIsNone(opt.delays(problem, {i: j for i, j in enumerate(improved.intervals) if j}))

    def test_compact_clusters_and_merges_interleaved_identical_batches(self):
        r_a = TERMINAL_RECIPES[350000]
        r_b = TERMINAL_RECIPES[350001]
        machine = f"{HomeBuilding.WORKSHOP}:0"
        machines = {machine: (HomeBuilding.WORKSHOP, 0)}
        jobs = {
            0: planner.Step(350000, r_a, 4, ((300000, 3),), 1),
            1: planner.Step(350001, r_b, 5, ((300001, 3),), 2),
            2: planner.Step(350000, r_a, 6, ((300000, 3),), 1),
        }
        intervals = (
            opt.Interval(machine, 0, 12),
            opt.Interval(machine, 12, 72),
            opt.Interval(machine, 72, 90),
        )
        problem = opt.Problem(
            tuple(opt.Task((opt.Mode(machine, j.end - j.start),)) for j in intervals),
            reservoirs=(
                opt.Reservoir(30, starts={0: -12, 2: -18}),
                opt.Reservoir(15, starts={1: -15}),
                opt.Reservoir(0, ends={0: 4, 2: 6}),
                opt.Reservoir(0, ends={1: 5}),
            ),
        )
        result = opt.Solution("optimal", intervals, (), 0)
        plan_res, status = planner._finalize(
            problem, result, jobs, machines, BalanceResult({}, Counter(), (), "optimal"), 0, None, fixed_mix=True
        )
        self.assertEqual(status, "optimal")
        self.assertEqual(
            [(s.item, s.runs, s.start, s.end) for s in plan_res.steps], [(350000, 10, 0, 30), (350001, 5, 30, 90)]
        )

    def test_compact_respects_batch_limit_after_clustering(self):
        r_a = TERMINAL_RECIPES[350000]
        r_b = TERMINAL_RECIPES[350001]
        machine = f"{HomeBuilding.WORKSHOP}:0"
        machines = {machine: (HomeBuilding.WORKSHOP, 0)}
        jobs = {
            0: planner.Step(350000, r_a, 250, ((300000, 3),), 1),
            1: planner.Step(350001, r_b, 10, ((300001, 3),), 2),
            2: planner.Step(350000, r_a, 250, ((300000, 3),), 1),
            3: planner.Step(350000, r_a, 200, ((300000, 3),), 1),
        }
        intervals = (
            opt.Interval(machine, 0, 750),
            opt.Interval(machine, 750, 870),
            opt.Interval(machine, 870, 1620),
            opt.Interval(machine, 1620, 2220),
        )
        problem = opt.Problem(
            tuple(opt.Task((opt.Mode(machine, j.end - j.start),)) for j in intervals),
            reservoirs=(
                opt.Reservoir(2100, starts={0: -750, 2: -750, 3: -600}),
                opt.Reservoir(30, starts={1: -30}),
            ),
        )
        result = opt.Solution("optimal", intervals, (), 0)
        plan_res, _ = planner._finalize(
            problem, result, jobs, machines, BalanceResult({}, Counter(), (), "optimal"), 0, None, fixed_mix=True
        )
        self.assertEqual(
            [(s.item, s.runs, s.start, s.end) for s in plan_res.steps],
            [(350000, 500, 0, 1500), (350000, 200, 1500, 2100), (350001, 10, 2100, 2220)],
        )

    def test_compact_preserves_downstream_dependency_and_arrival_cuts_and_variants(self):
        r_a = TERMINAL_RECIPES[350000]
        r_b = TERMINAL_RECIPES[350001]
        m0 = f"{HomeBuilding.WORKSHOP}:0"
        m1 = f"{HomeBuilding.WORKBENCH}:0"
        machines = {m0: (HomeBuilding.WORKSHOP, 0), m1: (HomeBuilding.WORKBENCH, 0)}

        # 1) Downstream consumer on m1 needs B(5) at t=72; reordering A(6) ahead of B(5) must be blocked.
        jobs = {
            0: planner.Step(350000, r_a, 4, ((300000, 3),), 1),
            1: planner.Step(350001, r_b, 5, ((300001, 3),), 2),
            2: planner.Step(350000, r_a, 6, ((300000, 3),), 1),
            3: planner.Step(350000, r_a, 1, ((300000, 3),), 3),
        }
        intervals = (
            opt.Interval(m0, 0, 12),
            opt.Interval(m0, 12, 72),
            opt.Interval(m0, 72, 90),
            opt.Interval(m1, 72, 75),
        )
        problem = opt.Problem(
            tuple(opt.Task((opt.Mode(j.machine, j.end - j.start),)) for j in intervals),
            reservoirs=(
                opt.Reservoir(33, starts={0: -12, 2: -18, 3: -3}),
                opt.Reservoir(15, starts={1: -15}),
                opt.Reservoir(0, starts={3: -5}, ends={1: 5}),
            ),
        )
        plan_res, _ = planner._finalize(
            problem,
            opt.Solution("optimal", intervals, (), 0),
            jobs,
            machines,
            BalanceResult({}, Counter(), (), "optimal"),
            0,
            None,
            fixed_mix=True,
        )
        m0_steps = [(s.item, s.runs, s.start, s.end) for s in plan_res.steps if s.building == HomeBuilding.WORKSHOP]
        self.assertEqual(m0_steps, [(350000, 4, 0, 12), (350001, 5, 12, 72), (350000, 6, 72, 90)])

        # 2) Arrival cut at t=6 must not merge A(2) + A(8).
        jobs_arr = {
            0: planner.Step(350000, r_a, 2, ((300000, 3),), 1),
            1: planner.Step(350000, r_a, 8, ((300000, 3),), 1),
        }
        iv_arr = (opt.Interval(m0, 0, 6), opt.Interval(m0, 6, 30))
        prob_arr = opt.Problem(
            tuple(opt.Task((opt.Mode(m0, j.end - j.start),)) for j in iv_arr),
            reservoirs=(opt.Reservoir(6, starts={0: -6, 1: -24}, arrivals={6: 24}),),
        )
        plan_arr, _ = planner._finalize(
            prob_arr,
            opt.Solution("optimal", iv_arr, (), 0),
            jobs_arr,
            machines,
            BalanceResult({}, Counter(), (), "optimal"),
            0,
            None,
            fixed_mix=True,
        )
        self.assertEqual([(s.runs, s.start, s.end) for s in plan_arr.steps], [(2, 0, 6), (8, 6, 30)])

        # 3) Different input tuples must never merge even for the same item and recipe.
        jobs_var = {
            0: planner.Step(350000, r_a, 2, ((300000, 3),), 1),
            1: planner.Step(350000, r_a, 3, ((300001, 3),), 1),
        }
        iv_var = (opt.Interval(m0, 0, 6), opt.Interval(m0, 6, 15))
        prob_var = opt.Problem(
            tuple(opt.Task((opt.Mode(m0, j.end - j.start),)) for j in iv_var),
            reservoirs=(opt.Reservoir(6, starts={0: -6}), opt.Reservoir(9, starts={1: -9})),
        )
        plan_var, _ = planner._finalize(
            prob_var,
            opt.Solution("optimal", iv_var, (), 0),
            jobs_var,
            machines,
            BalanceResult({}, Counter(), (), "optimal"),
            0,
            None,
            fixed_mix=True,
        )
        self.assertEqual([(s.runs, s.inputs) for s in plan_var.steps], [(2, ((300000, 3),)), (3, ((300001, 3),))])

    def test_finalize_preserves_latched_external_cancel_and_allows_time_limit(self):
        r_a = TERMINAL_RECIPES[350000]
        m0 = f"{HomeBuilding.WORKSHOP}:0"
        machines = {m0: (HomeBuilding.WORKSHOP, 0)}
        jobs = {0: planner.Step(350000, r_a, 2, ((300000, 3),), 1)}
        iv = (opt.Interval(m0, 0, 6),)
        prob = opt.Problem(
            (opt.Task((opt.Mode(m0, 6),), reward=(2,)),),
            reservoirs=(opt.Reservoir(6, starts={0: -6}),),
        )
        # 1) One-shot cancel callback latches EXTERNAL inside _compact_intervals, then returns False.
        armed = [False]
        true_hits = [0]

        def one_shot_cancel():
            if armed[0] and true_hits[0] == 0:
                true_hits[0] += 1
                return True
            return False

        latched = opt.TimeLimit(1500, cancel=one_shot_cancel)
        orig_compact = planner._compact_intervals

        def latch_in_compact(p, ivs, js, ms, lim):
            armed[0] = True
            self.assertTrue(lim.reached())
            self.assertIs(lim.current_state(), opt.LimitState.EXTERNAL)
            return orig_compact(p, ivs, js, ms, lim)

        with (
            patch.object(planner, "_compact_intervals", side_effect=latch_in_compact),
            self.assertRaises(planner._BudgetExpired),
        ):
            planner._finalize(
                prob,
                opt.Solution("optimal", iv, (), 0),
                dict(jobs),
                machines,
                BalanceResult({}, Counter(), (), "optimal"),
                0,
                latched,
                fixed_mix=False,
            )
        self.assertEqual(true_hits[0], 1)
        self.assertIs(latched.current_state(), opt.LimitState.EXTERNAL)

        # 2) Fresh external cancel triggered at finalize time still raises _BudgetExpired.
        flag = [False]
        fresh = opt.TimeLimit(1500, cancel=lambda: flag[0])
        with (
            patch.object(
                planner,
                "_compact_intervals",
                side_effect=lambda p, ivs, js, ms, lim: (flag.__setitem__(0, True), js)[1],
            ),
            self.assertRaises(planner._BudgetExpired),
        ):
            planner._finalize(
                prob,
                opt.Solution("optimal", iv, (), 0),
                dict(jobs),
                machines,
                BalanceResult({}, Counter(), (), "optimal"),
                0,
                fresh,
                fixed_mix=False,
            )

        # 3) Pure TIME exhaustion inside _compact_intervals still returns the valid plan.
        timed = opt.TimeLimit(1500)

        def timeout_in_compact(p, ivs, js, ms, lim):
            lim.mark_timeout()
            return js

        with patch.object(planner, "_compact_intervals", side_effect=timeout_in_compact):
            res, status = planner._finalize(
                prob,
                opt.Solution("optimal", iv, (), 0),
                dict(jobs),
                machines,
                BalanceResult({}, Counter(), (), "optimal"),
                0,
                timed,
                fixed_mix=False,
            )
        self.assertEqual(status, "optimal")
        self.assertEqual([(s.runs, s.start, s.end) for s in res.steps], [(2, 0, 6)])

    def test_finalize_preserves_plan_when_time_expires_in_trim_or_close_gaps(self):
        r_a = TERMINAL_RECIPES[350000]
        r_b = TERMINAL_RECIPES[350001]
        m0 = f"{HomeBuilding.WORKSHOP}:0"
        m1 = f"{HomeBuilding.WORKBENCH}:0"
        machines = {m0: (HomeBuilding.WORKSHOP, 0), m1: (HomeBuilding.WORKBENCH, 0)}
        # Producer 0 makes 4 A on m0 (only 2 needed by rewarded consumer 1 on m1).
        jobs = {
            0: planner.Step(350000, r_a, 4, ((300000, 3),), 1),
            1: planner.Step(350001, r_b, 2, ((300001, 3),), 2),
        }
        iv = (opt.Interval(m0, 0, 12), opt.Interval(m1, 12, 36))
        prob = opt.Problem(
            (opt.Task((opt.Mode(m0, 12),)), opt.Task((opt.Mode(m1, 24),), reward=(2,))),
            reservoirs=(
                opt.Reservoir(12, starts={0: -12}),
                opt.Reservoir(6, starts={1: -6}),
                opt.Reservoir(0, starts={1: -2}, ends={0: 4}),
            ),
        )
        # 1) Already TIME-expired before entering _trim_producers.
        expired = opt.TimeLimit(0)
        expired.mark_timeout()
        res_pre, st_pre = planner._finalize(
            prob,
            opt.Solution("optimal", iv, (), 0),
            dict(jobs),
            machines,
            BalanceResult({}, Counter(), (), "optimal"),
            0,
            expired,
            fixed_mix=False,
        )
        self.assertEqual(st_pre, "optimal")
        self.assertEqual([(s.item, s.runs) for s in res_pre.steps], [(350000, 4), (350001, 2)])

        # 2) TIME expires inside _trim_producers binary search (after first _resize).
        lim_trim = opt.TimeLimit(1500)
        orig_resize = planner._resize

        def timeout_on_resize(*args, **kwargs):
            lim_trim.mark_timeout()
            return orig_resize(*args, **kwargs)

        with patch.object(planner, "_resize", side_effect=timeout_on_resize):
            res_trim, st_trim = planner._finalize(
                prob,
                opt.Solution("optimal", iv, (), 0),
                dict(jobs),
                machines,
                BalanceResult({}, Counter(), (), "optimal"),
                0,
                lim_trim,
                fixed_mix=False,
            )
        self.assertEqual(st_trim, "optimal")
        self.assertTrue(any(s.item == 350001 and s.runs == 2 for s in res_trim.steps))
        self.assertTrue(any(s.item == 350000 and 2 <= s.runs <= 4 for s in res_trim.steps))

        # 3) TIME expires inside _close_gaps after trimming completes.
        lim_gap = opt.TimeLimit(1500)
        orig_close = planner._close_gaps

        def timeout_in_close(p, ivs, lim):
            lim.mark_timeout()
            return orig_close(p, ivs, lim)

        with patch.object(planner, "_close_gaps", side_effect=timeout_in_close):
            res_gap, st_gap = planner._finalize(
                prob,
                opt.Solution("optimal", iv, (), 0),
                dict(jobs),
                machines,
                BalanceResult({}, Counter(), (), "optimal"),
                0,
                lim_gap,
                fixed_mix=False,
            )
        self.assertEqual(st_gap, "optimal")
        self.assertEqual([(s.item, s.runs) for s in res_gap.steps], [(350000, 2), (350001, 2)])

        # 4) One-shot EXTERNAL cancel inside _close_gaps still raises _BudgetExpired.
        armed = [False]
        hits = [0]

        def one_shot():
            if armed[0] and hits[0] == 0:
                hits[0] += 1
                return True
            return False

        lim_ext = opt.TimeLimit(1500, cancel=one_shot)

        def arm_in_close(p, ivs, lim):
            armed[0] = True
            return orig_close(p, ivs, lim)

        with (
            patch.object(planner, "_close_gaps", side_effect=arm_in_close),
            self.assertRaises(planner._BudgetExpired),
        ):
            planner._finalize(
                prob,
                opt.Solution("optimal", iv, (), 0),
                dict(jobs),
                machines,
                BalanceResult({}, Counter(), (), "optimal"),
                0,
                lim_ext,
                fixed_mix=False,
            )
        self.assertEqual(hits[0], 1)
        self.assertIs(lim_ext.current_state(), opt.LimitState.EXTERNAL)
