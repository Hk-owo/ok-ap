"""Exact MILP balance, board selection, capacity probe and executable mix tests."""

import unittest
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from src.data.home_tabs import Order
from src.home import optimization as opt
from src.home import planner
from src.home.optimization import BalanceGroup as Group
from src.home.optimization import balance
from src.home.terminal import request_row


class MilpBalanceTests(unittest.TestCase):
    def test_prices_intermediates_and_preserves_floors(self):
        groups = [
            Group("product", 100, (Counter(a=1), Counter(b=1))),
            Group("a", 10, (Counter(raw=3),)),
            Group("b", 0, (Counter(raw=1),)),
            Group("raw", 0, ()),
        ]
        stock = Counter(raw=120)
        result = opt.solve_balance(groups, stock, opt.TimeLimit())
        assert result is not None
        self.assertEqual(result.status, "optimal")
        self.assertFalse(result.missing)
        self.assertEqual(result.counts, {(0, 0): 10, (0, 1): 90, (1, 0): 10, (2, 0): 90})
        self.assertEqual(sum(result.counts.values()), 200)

    def test_board_maximizes_count_in_board_order(self):
        result = opt.solve_balance(
            [Group("a", 0, (), True)], Counter(a=3), opt.TimeLimit(500), cards=[("a", 2), ("a", 3), ("a", 1)]
        )
        assert result is not None
        self.assertEqual(result.status, "optimal")
        self.assertEqual(result.selected, (0, 2))

    def test_large_shared_stock_reserves_fixed_consumers(self):
        groups = [Group(i, 1, (Counter(a=1), Counter(b=1))) for i in range(1000)]
        groups.extend(Group(i, 1, (Counter(a=1),)) for i in range(1000, 2000))
        groups.extend([Group("a", 0, ()), Group("b", 0, ())])
        result = opt.solve_balance(groups, Counter(a=900, b=1000), opt.TimeLimit())
        assert result is not None
        self.assertEqual(result.status, "optimal")
        self.assertEqual(result.missing, {"a": 100})
        self.assertEqual(result.counts, {(p, int(p < 1000)): 1 for p in range(2000)})

    def test_graded_and_priority_stew(self):
        stock = {1400503: 400, 1400403: 800, 1400303: 400, 400603: 400}
        snapshot = {
            "revision": 0,
            "stock": {k: {"last_count": v, "consumed": 0} for k, v in stock.items()},
            "requests": [],
            "batches": [],
        }
        for item, n in ((9001403, 61), (-18202002, 625)):
            with self.subTest(item=item):
                self.assertEqual(len(planner._food_choices(item)), n)
                result = planner.plan(planner.preview_request(snapshot, item, 2000), lightweight=True)
                self.assertEqual(result.status, "optimal")
                self.assertEqual(sum(s.runs for s in result.steps if s.item == item), 2000)
                used = Counter()
                for step in result.steps:
                    self.assertIs(type(step.runs), int)
                    self.assertGreater(step.runs, 0)
                    for k, v in step.inputs:
                        used[k] += v * step.runs
                    used[step.item] -= step.runs
                self.assertEqual(used - Counter(stock), result.missing)
                self.assertEqual(result.missing.total(), 46800)

    def test_restricted_demand_cannot_spend_kiln_output(self):
        groups = [
            Group("A", 3, (Counter(ingot=1),), True),
            Group("B", 2, (Counter(ingot=1),)),
            Group("ingot", 0, (), True),
            Group("ingot", 3, (Counter(ore=1),)),
            Group("ore", 0, ()),
        ]
        result = opt.solve_balance(groups, Counter(ingot=1, ore=3), opt.TimeLimit())
        assert result is not None
        self.assertEqual(result.status, "optimal")
        self.assertEqual(result.missing, {"ingot": 2})
        self.assertEqual(result.counts, {(0, 0): 3, (1, 0): 2, (3, 0): 3})

    def test_restricted_leaf_with_target_and_dual_peer(self):
        # Restricted leaf with direct target > 0 and non-empty initial stock must remain feasible.
        groups = [
            Group("ingot", 3, (), True),
            Group("B", 2, (Counter(ingot=1),)),
            Group("ingot", 0, (Counter(ore=1),)),
            Group("ore", 0, ()),
        ]
        result = opt.solve_balance(groups, Counter(ingot=10, ore=2), opt.TimeLimit())
        assert result is not None
        self.assertEqual(result.status, "optimal")
        self.assertEqual(result.missing, {"ingot": 3})
        self.assertEqual(result.counts, {(1, 0): 2, (2, 0): 2})

    def test_overlapping_drop_pools_are_locked(self):
        groups = [
            Group("A", 2, (Counter(a=1),), exclusive=(frozenset("xy"),)),
            Group("B", 2, (Counter(b=1), Counter(c=1)), exclusive=(frozenset("yz"), frozenset("w"))),
            *(Group(k, 0, ()) for k in "abc"),
        ]
        result = opt.solve_balance(groups, Counter(a=2, b=2, c=1), opt.TimeLimit())
        assert result is not None
        self.assertEqual(result.status, "optimal")
        self.assertEqual(result.counts, {(0, 0): 2, (1, 1): 2})
        self.assertEqual(result.missing, {"c": 1})

    def test_board_skips_impossible_cards_and_reserves_existing_orders(self):
        groups = [
            Group("existing", 1, (Counter(wood=3),), True),
            Group("board", 0, (Counter(wood=3),), True),
            Group("wood", 0, (), True),
            Group("absent", 0, (), True),
        ]
        cards = [("absent", 1)] * 50 + [("board", n) for n in range(1, 6)] * 10
        result = opt.solve_balance(groups, Counter(wood=93), opt.TimeLimit(), cards=cards)
        assert result is not None
        self.assertEqual(result.status, "optimal")
        self.assertEqual(len(result.selected), 20)
        self.assertEqual(sum(cards[i][1] for i in result.selected), 30)
        self.assertFalse(result.missing)
        self.assertEqual(result.counts, {(0, 0): 1, (1, 0): 30})

    def test_cancelled_before_solve_returns_none(self):
        limit = opt.TimeLimit(cancel=lambda: True)
        self.assertIsNone(opt.solve_balance([Group("a", 1, ())], Counter(), limit))
        self.assertIsNone(opt.solve_balance([], Counter(), limit, cards=[("a", 1)]))
        self.assertIsNone(opt.solve_executable_mix([Group("a", 1, ())], Counter(), limit))
        self.assertEqual(
            opt.solve_max_craftable([Group("a", 0, ())], Counter(), limit, target_group=0, base_target=0, max_qty=10),
            (0, False, None),
        )

    def test_board_uses_upstream_production_for_kiln_chain(self):
        snapshot = {
            "revision": 0,
            "stock": {303000: {"last_count": 11700, "consumed": 0}, 700: {"last_count": 5200, "consumed": 0}},
            "requests": [],
            "batches": [],
        }
        cards = [Order(303004, 100)] * 13
        selected = planner.select_orders(snapshot, cards, True)
        self.assertIsNotNone(selected)
        self.assertEqual(selected.ingredients, tuple((c.item, c.quantity) for c in cards))

    def test_board_preserves_existing_independent_shortage(self):
        snapshot = {
            "revision": 0,
            "stock": {353005: {"last_count": 13, "consumed": 0}},
            "requests": [],
            "batches": [],
        }
        snapshot = planner.preview_request(snapshot, 350000, 1)
        selected = planner.select_orders(snapshot, [Order(353005, 1)] * 13, False)
        self.assertEqual(selected.ingredients, ((353005, 1),) * 13)

    def test_board_proven_empty_vs_impossible_kiln_card(self):
        empty = {"revision": 0, "stock": {}, "requests": [], "batches": []}
        self.assertIsNone(planner.select_orders(empty, [Order(350000, 1)] * 13, False))

        snap2 = {
            "revision": 1,
            "requests": [request_row(1, 1200022, 1, kiln=True)],
            "stock": {
                700: {"last_count": 15, "consumed": 0},
                701: {"last_count": 60, "consumed": 0},
                350000: {"last_count": 3, "consumed": 0},
            },
            "batches": [],
        }
        self.assertIsNone(planner.select_orders(snap2, [Order(303004, 10)] + [Order(350000, 1)] * 12, True))

    def test_exact_only_solves_large_multivariant_fit(self):
        groups = [Group(f"p{i}", 1, (Counter(a=1), Counter(b=1))) for i in range(16)]
        groups.extend([Group("a", 0, ()), Group("b", 0, ())])
        result = opt.solve_balance(groups, Counter(a=8, b=8), opt.TimeLimit(500), exact_only=True, first_feasible=True)
        self.assertIsNotNone(result)
        self.assertFalse(result.missing)

    def test_craftable_bound_distinguishes_unproven_and_respects_cancellation(self):
        empty = {"revision": 0, "requests": [], "batches": [], "stock": {}}
        self.assertEqual(planner.craftable_bound(empty, 350000), planner.CraftableBound(0, True, 1))

        snap = {"revision": 0, "requests": [], "batches": [], "stock": {300000: {"last_count": 30, "consumed": 0}}}
        self.assertEqual(planner.craftable_bound(snap, 350000), planner.CraftableBound(10, True, 11))

        # Already-cancelled limit starts no MILP solve at all.
        cancelled = opt.TimeLimit(cancel=lambda: True)
        with patch.object(balance, "milp", side_effect=AssertionError("unexpected milp solve")):
            self.assertEqual(planner.craftable_bound(snap, 350000, limit=cancelled), planner.CraftableBound(0, False))

        # Timeout with no incumbent reports unproven 0 rather than proven infeasible.
        def expire_probe(groups, stock, limit, **kwargs):
            limit.stopped = True
            return 0, False, None

        with patch.object(opt, "solve_max_craftable", side_effect=expire_probe):
            self.assertEqual(planner.craftable_bound(snap, 350000), planner.CraftableBound(0, False, None))

        # Partial bound with dual upper preserves both proven lower and proven upper.
        with patch.object(opt, "solve_max_craftable", return_value=(6, False, 9)):
            self.assertEqual(planner.craftable_bound(snap, 350000), planner.CraftableBound(6, False, 9))

    def test_solve_components_retries_non_exact_local_timeout(self):
        groups = [
            Group("a", 1, (Counter(ra=1),)),
            Group("ra", 0, ()),
            Group("b", 1, (Counter(rb=1),)),
            Group("rb", 0, ()),
        ]
        real_solve = balance._solve_component
        timed_once = []

        def expire_first_slice(sub, stock, limit, **kw):
            if not timed_once:
                timed_once.append(True)
                limit.stopped = True
                return None
            return real_solve(sub, stock, limit, **kw)

        with patch.object(balance, "_solve_component", side_effect=expire_first_slice):
            result = opt.solve_balance(groups, Counter(ra=1, rb=1), opt.TimeLimit(500), exact_only=False)
        self.assertIsNotNone(result)
        self.assertFalse(result.missing)
        self.assertEqual(len(timed_once), 1)

    def test_executable_mix_timeout_contracts_orphan_upstream_runs(self):
        # P0 regression: even if Step 1 returns a feasible incumbent with 10,000
        # speculative upstream bricks and times out before Step 2 finishes (or
        # Step 2 returns no solution / budget expires), top-down contraction must
        # shrink upstream production to the exact 5 bricks needed for 1 target.
        groups = [
            Group(1200022, 2000, (Counter({351000: 5, 350000: 5}),)),
            Group(351000, 0, (Counter({301000: 3}),)),
            Group(350000, 0, ()),
            Group(301000, 0, ()),
        ]
        stock = Counter({301000: 30000, 350000: 5})
        # Variable order: x[0,0]=1, y[0]=1, x[1,0]=10000 (9995 orphans!)
        bloated = SimpleNamespace(status=1, x=[1, 1, 10000], mip_dual_bound=None)
        with patch.object(balance, "milp", return_value=bloated):
            mix = opt.solve_executable_mix(groups, stock, opt.TimeLimit())
        assert mix is not None
        self.assertEqual(mix.status, "feasible")
        self.assertEqual(mix.counts, {(0, 0): 1, (1, 0): 5})

        # Step 1 succeeds with bloated incumbent, Step 2 times out with x=None.
        calls = 0

        def step2_empty(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                return SimpleNamespace(status=0, x=[1, 1, 10000], mip_dual_bound=-1.0)
            return SimpleNamespace(status=1, x=None, mip_dual_bound=None)

        with patch.object(balance, "milp", side_effect=step2_empty):
            mix2 = opt.solve_executable_mix(groups, stock, opt.TimeLimit())
        assert mix2 is not None
        self.assertEqual(mix2.status, "feasible")
        self.assertEqual(mix2.counts, {(0, 0): 1, (1, 0): 5})

        # End-to-end across both exact (<=12 blocks) and list-schedule (>12 blocks) paths.
        real_milp = balance.milp
        for requested in (2, 100, 2000):
            with self.subTest(requested=requested):
                snap = {
                    "revision": 0,
                    "stock": {
                        301000: {"last_count": 30000, "consumed": 0},
                        350000: {"last_count": 5, "consumed": 0},
                    },
                    "requests": [],
                    "batches": [],
                }
                snap = planner.preview_request(snap, 1200022, requested, kiln=True)

                def timeout_milp(*args, **kwargs):
                    res = real_milp(*args, **kwargs)
                    res.status = 1
                    return res

                with patch.object(balance, "milp", side_effect=timeout_milp):
                    plan_res = planner.plan(snap, executing=True)
                self.assertFalse(plan_res.degraded)
                self.assertEqual(plan_res.status, "feasible")
                totals = Counter()
                for step in plan_res.steps:
                    totals[step.item] += step.runs
                self.assertEqual(totals, Counter({351000: 5, 1200022: 1}))

    def test_balance_status_propagates_and_wide_food_keeps_priority_under_budget(self):
        # P1 regression: 625-variant high-priority food must keep index-0 full high-grade
        # ingredients under the default 150 ms budget without premature gap-extrapolation.
        food_stock = {
            1400405: 4,
            1400505: 2,
            1400305: 2,
            400605: 2,
            1400401: 4,
            1400501: 2,
            1400301: 2,
            400601: 2,
        }
        snap = {
            "revision": 0,
            "stock": {k: {"last_count": v, "consumed": 0} for k, v in food_stock.items()},
            "requests": [],
            "batches": [],
        }
        snap = planner.preview_request(snap, -18202002, 1, kiln=True)
        for ms in (150, None):
            with self.subTest(ms=ms):
                res = planner.plan(snap, executing=True, limit=opt.TimeLimit(ms))
                self.assertEqual(res.status, "optimal")
                self.assertEqual(res.steps[0].inputs, ((1400505, 2), (1400405, 4), (1400305, 2), (400605, 2)))

        # Unproven balance (status="feasible") must never be overwritten to "optimal"
        # by downstream scheduling, in both executing and preview modes.
        simple = {
            "revision": 0,
            "stock": {300000: {"last_count": 1, "consumed": 0}},
            "requests": [],
            "batches": [],
        }
        simple = planner.preview_request(simple, 350006, 1, kiln=True)
        orig_balance = opt.solve_balance

        def unproven_balance(*args, **kwargs):
            return replace(orig_balance(*args, **kwargs), status="feasible")

        for executing in (True, False):
            with (
                self.subTest(executing=executing),
                patch.object(opt, "solve_balance", side_effect=unproven_balance),
            ):
                self.assertEqual(planner.plan(simple, executing=executing).status, "feasible")

    def test_board_strict_lexicographic_order(self):
        # P1 regression: equal index sum [0, 3] vs [1, 2] and larger index sum
        # [0, 4] vs [1, 2] must both strictly prefer keeping card 0 first.
        snap = {"revision": 0, "stock": {303000: {"last_count": 4, "consumed": 0}}, "requests": [], "batches": []}
        for quantities, expected in (
            ((3, 2, 2, 1), ((303000, 3), (303000, 1))),
            ((3, 2, 2, 5, 1), ((303000, 3), (303000, 1))),
        ):
            with self.subTest(quantities=quantities):
                cards = [Order(303000, q) for q in quantities]
                selected = planner.select_orders(snap, cards, False)
                assert selected is not None
                self.assertEqual(selected.ingredients, expected)

    def test_deterministic_fast_path_respects_dual_track_isolation(self):
        # P1 regression: restricted consumer must not consume unrestricted producer
        # even when each item appears only once in groups.
        groups = [
            Group("r", 1, (Counter(k=1),), restricted=True),
            Group("k", 1, (Counter(z=1),), restricted=False),
        ]
        res = opt.solve_balance(groups, Counter(z=1), opt.TimeLimit())
        assert res is not None
        self.assertEqual(res.status, "optimal")
        self.assertEqual(res.missing, {"k": 1})
        self.assertIsNone(opt.solve_balance(groups, Counter(z=1), opt.TimeLimit(), exact_only=True))
        ok = opt.solve_balance(groups, Counter(k=1, z=1), opt.TimeLimit(), exact_only=True)
        self.assertIsNotNone(ok)
        assert ok is not None
        self.assertFalse(ok.missing)

    def test_max_craftable_variantless_and_perturbed_dual_bound(self):
        # P2 regressions: variantless target returns (0, True, 1); perturbed dual
        # bound rounds conservatively so upper never undercuts the true optimum.
        self.assertEqual(
            opt.solve_max_craftable(
                [Group("x", 0, ())], {}, opt.TimeLimit(), target_group=0, base_target=0, max_qty=99
            ),
            (0, True, 1),
        )
        # Cancelled limit takes precedence over non-positive max_qty.
        for qty in (0, -5):
            with self.subTest(qty=qty):
                self.assertEqual(
                    opt.solve_max_craftable(
                        [Group("x", 0, (Counter(a=1),))],
                        {},
                        opt.TimeLimit(cancel=lambda: True),
                        target_group=0,
                        base_target=0,
                        max_qty=qty,
                    ),
                    (0, False, None),
                )
        groups = [Group("a", 0, (Counter(z=1),))]
        for dual in (-5.0, -4.99999999):
            with (
                self.subTest(dual=dual),
                patch.object(balance, "milp", return_value=SimpleNamespace(status=1, x=[3, 3], mip_dual_bound=dual)),
            ):
                self.assertEqual(
                    opt.solve_max_craftable(
                        groups, Counter(z=5), opt.TimeLimit(), target_group=0, base_target=0, max_qty=10
                    ),
                    (3, False, 6),
                )

    def test_wide_food_empty_stock_stays_optimal_within_default_budget(self):
        # P1-1 regression: 625-variant food with empty stock must finish well
        # inside the 150 ms default budget without overrunning or degrading.
        snap = {"revision": 0, "stock": {}, "requests": [], "batches": []}
        snap = planner.preview_request(snap, -18202002, 1, kiln=True)
        res = planner.plan(snap, executing=True, limit=opt.TimeLimit(150))
        self.assertFalse(res.degraded)
        self.assertEqual(res.status, "optimal")
        self.assertEqual(res.missing.total(), 26)
        self.assertFalse(res.steps)

    def test_nested_hard_reached_preserves_local_timeout_and_component_retry(self):
        # P1-2 regression: child hard_reached / mark_timeout must never trip
        # parent cooperative gap extrapolation and prevent component retries.
        from src.home.optimization import limits

        with patch.object(limits, "perf_counter_ns", return_value=0) as clock:
            parent = opt.TimeLimit(150)
            child = parent.nested(75)
            clock.return_value = 76_000_000
            self.assertTrue(balance._budget_exhausted(child))
            self.assertTrue(child.local_timeout)
            self.assertFalse(parent.stopped)

        groups = [Group(i, 1, (Counter({i + 2: 1}), Counter({i + 2: 2}))) for i in range(2)]

        def expire_once(*args, **kwargs):
            clock.return_value = 76_000_000
            return SimpleNamespace(status=1, x=None, mip_dual_bound=None)

        with (
            patch.object(limits, "perf_counter_ns", return_value=0) as clock,
            patch.object(balance, "milp", side_effect=expire_once) as mocked,
        ):
            opt.solve_balance(groups, Counter({2: 1, 3: 1}), opt.TimeLimit(150))
            self.assertGreaterEqual(mocked.call_count, 2)
