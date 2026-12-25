"""Integer feasibility checks for the anytime balance and board routes."""

import unittest
from collections import Counter

from src.home import optimization as opt
from src.home import planner
from src.home.optimization import BalanceGroup as Group
from src.home.optimization import pdlp


class AnytimeTests(unittest.TestCase):
    def test_repair_prices_intermediates_and_preserves_floors(self):
        groups = [
            Group("product", 100, (Counter(a=1), Counter(b=1))),
            Group("a", 10, (Counter(raw=3),)),
            Group("b", 0, (Counter(raw=1),)),
            Group("raw", 0, ()),
        ]
        stock = Counter(raw=120)
        initial = pdlp._replay(groups, stock)
        self.assertEqual(initial.missing, {"raw": 180})
        fixed = pdlp._repair(groups, stock, initial, opt.TimeLimit())
        self.assertFalse(fixed.missing)
        self.assertEqual(sum(fixed.counts.values()), 200)

    def test_tight_board_budget_skips_exact_enumeration(self):
        result = opt.solve_balance(
            [Group("a", 0, (), True)], Counter(a=3), opt.TimeLimit(19), cards=[("a", 2), ("a", 3), ("a", 1)]
        )
        self.assertEqual(result.status, "feasible")
        self.assertEqual(result.selected, (0, 2))

    def test_large_shared_stock_reserves_fixed_consumers(self):
        groups = [Group(i, 1, (Counter(a=1), Counter(b=1))) for i in range(1000)]
        groups.extend(Group(i, 1, (Counter(a=1),)) for i in range(1000, 2000))
        groups.extend([Group("a", 0, ()), Group("b", 0, ())])
        result = opt.solve_balance(groups, Counter(a=900, b=1000), opt.TimeLimit())
        self.assertEqual(result.status, "feasible")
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
                self.assertEqual(result.status, "feasible")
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
        result = opt.solve_pdlp(groups, Counter(ingot=1, ore=3), opt.TimeLimit())
        self.assertEqual(result.missing, {"ingot": 2})
        self.assertEqual(result.counts, {(0, 0): 3, (1, 0): 2, (3, 0): 3})

    def test_overlapping_drop_pools_are_locked(self):
        groups = [
            Group("A", 2, (Counter(a=1),), exclusive=(frozenset("xy"),)),
            Group("B", 2, (Counter(b=1), Counter(c=1)), exclusive=(frozenset("yz"), frozenset("w"))),
            *(Group(k, 0, ()) for k in "abc"),
        ]
        result = opt.solve_pdlp(groups, Counter(a=2, b=2, c=1), opt.TimeLimit())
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
        self.assertEqual(len(result.selected), 20)
        self.assertEqual(sum(cards[i][1] for i in result.selected), 30)
        self.assertFalse(result.missing)
        self.assertEqual(result.counts, {(0, 0): 1, (1, 0): 30})

    def test_cancelled_before_first_incumbent(self):
        limit = opt.TimeLimit(cancel=lambda: True)
        self.assertIsNone(opt.solve_pdlp([Group("a", 1, ())], Counter(), limit))
        self.assertIsNone(opt.select_orders_heuristic([], Counter(), limit, cards=[("a", 1)]))

    def test_board_heuristic_uses_upstream_production_for_kiln_chain(self):
        from src.data.home_tabs import Order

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
        from src.data.home_tabs import Order

        snapshot = {
            "revision": 0,
            "stock": {353005: {"last_count": 13, "consumed": 0}},
            "requests": [],
            "batches": [],
        }
        snapshot = planner.preview_request(snapshot, 350000, 1)
        selected = planner.select_orders(snapshot, [Order(353005, 1)] * 13, False)
        self.assertEqual(selected.ingredients, ((353005, 1),) * 13)

    def test_board_heuristic_proven_empty_vs_unproven(self):
        from src.data.home_tabs import Order

        empty = {"revision": 0, "stock": {}, "requests": [], "batches": []}
        cards = [Order(350000, 1)] * 13
        self.assertIsNone(planner.select_orders(empty, cards, False))

    def test_exact_only_falls_back_to_exact_when_pdlp_misses_fit(self):
        from unittest.mock import patch

        groups = [Group(f"p{i}", 1, (Counter(a=1), Counter(b=1))) for i in range(16)]
        groups.extend([Group("a", 0, ()), Group("b", 0, ())])
        missed = opt.balance.BalanceResult({}, Counter(a=1), (), "feasible")
        with patch.object(pdlp, "solve_pdlp", return_value=missed):
            result = opt.solve_balance(
                groups, Counter(a=8, b=8), opt.TimeLimit(500), exact_only=True, first_feasible=True
            )
        self.assertIsNotNone(result)
        self.assertFalse(result.missing)

    def test_max_craftable_recovers_after_probe_subbudget_expiry(self):
        from unittest.mock import patch

        from src.home.optimization import balance

        snap = {"revision": 0, "requests": [], "batches": [], "stock": {300000: {"last_count": 3, "consumed": 0}}}
        exact = balance._exact_component
        miss = balance.BalanceResult({}, Counter({300000: 1}), (), "feasible")
        for pdlp_result in (miss, None):
            with self.subTest(pdlp_result=pdlp_result):
                expired = []

                def expire_probe(groups, stock, limit, *, expired=expired, **kw):
                    if kw["exact_only"] and not expired:
                        expired.append(True)
                        limit.stopped = True
                        return None
                    return exact(groups, stock, limit, **kw)

                with (
                    patch.object(balance, "_exact_component", side_effect=expire_probe),
                    patch.object(pdlp, "solve_pdlp", return_value=pdlp_result),
                ):
                    bound = planner.craftable_bound(snap, 350000)
                self.assertEqual(bound, planner.CraftableBound(1, True, 2))
                self.assertEqual(planner.max_craftable(snap, 350000), 1)

    def test_craftable_bound_distinguishes_unproven_and_respects_cancellation(self):
        from unittest.mock import patch

        from src.home.optimization import balance

        empty = {"revision": 0, "requests": [], "batches": [], "stock": {}}
        self.assertEqual(planner.craftable_bound(empty, 350000), planner.CraftableBound(0, True, 1))

        snap = {"revision": 0, "requests": [], "batches": [], "stock": {300000: {"last_count": 30, "consumed": 0}}}
        # Already-cancelled limit starts no solver search at all.
        cancelled = opt.TimeLimit(cancel=lambda: True)
        with (
            patch.object(balance, "_exact_component", side_effect=AssertionError("unexpected exact search")),
            patch.object(pdlp, "solve_pdlp", side_effect=AssertionError("unexpected pdlp search")),
        ):
            self.assertEqual(planner.craftable_bound(snap, 350000, limit=cancelled), planner.CraftableBound(0, False))

        # First-probe outer budget expiry reports unproven 0 rather than proven infeasible.
        real_settle = planner._settle_balance
        calls = 0

        def fail_first(snapshot, graph, limit, **kwargs):
            nonlocal calls
            if kwargs.get("allowance") is None:
                return real_settle(snapshot, graph, limit, **kwargs)
            calls += 1
            limit.stopped = True
            return None

        with patch.object(planner, "_settle_balance", side_effect=fail_first):
            self.assertEqual(planner.craftable_bound(snap, 350000), planner.CraftableBound(0, False, None))
        self.assertEqual(calls, 1)

        # Mid-search expiry keeps proven lower bound and does not tighten upper to the timed-out probe.
        seen = []

        def fail_mid(snapshot, graph, limit, **kwargs):
            if kwargs.get("allowance") is None:
                return real_settle(snapshot, graph, limit, **kwargs)
            target = next((g.target for g in graph.groups if g.item == 350000), 0)
            seen.append(target)
            if target == 4:
                limit.stopped = True
                return None
            return real_settle(snapshot, graph, limit, **kwargs)

        with patch.object(planner, "_settle_balance", side_effect=fail_mid):
            bound = planner.craftable_bound(snap, 350000)
        self.assertEqual(bound, planner.CraftableBound(2, False, None))
        self.assertEqual(seen, [1, 2, 4])

    def test_board_heuristic_rechecks_unproven_card_before_timing_out(self):
        from unittest.mock import patch

        from src.data.home_tabs import Order
        from src.home.optimization import balance

        exact = balance._exact_component
        snap = {"revision": 0, "requests": [], "batches": [], "stock": {}}
        cards = [Order(350000, n) for n in range(1, 14)]

        # Transient per-card slice expiry is re-checked with remaining parent budget and proved empty.
        timed_once = []

        def timeout_once(groups, stock, limit, **kw):
            if kw["cards"] == ((350000, 1),) and not timed_once:
                timed_once.append(True)
                limit.stopped = True
                return None
            return exact(groups, stock, limit, **kw)

        with patch.object(balance, "_exact_component", side_effect=timeout_once):
            self.assertIsNone(planner.select_orders(snap, cards, False))
        self.assertEqual(len(timed_once), 1)

        # Persistent timeout still raises OrderSelectionTimeout instead of falsely clearing old orders.
        def always_timeout(groups, stock, limit, **kw):
            if kw["cards"] == ((350000, 1),):
                limit.stopped = True
                return None
            return exact(groups, stock, limit, **kw)

        with (
            patch.object(balance, "_exact_component", side_effect=always_timeout),
            self.assertRaises(planner.OrderSelectionTimeout),
        ):
            planner.select_orders(snap, cards, False)

    def test_board_retries_base_local_timeout_and_prunes_impossible_kiln_card(self):
        from unittest.mock import patch

        from src.data.home_tabs import Order
        from src.home.optimization import balance
        from src.home.terminal import request_row

        exact = balance._exact_component
        hit = []

        def expire_base_once(groups, stock, limit, **kw):
            if kw["cards"] == () and not hit:
                hit.append(True)
                limit.stopped = True
                return None
            return exact(groups, stock, limit, **kw)

        snap = {
            "revision": 1,
            "requests": [request_row(1, 351000, 1, kiln=False)],
            "stock": {350000: {"last_count": 13, "consumed": 0}},
            "batches": [],
        }
        with patch.object(balance, "_exact_component", side_effect=expire_base_once):
            selected = planner.select_orders(snap, [Order(350000, 1)] * 13, False)
        self.assertIsNotNone(selected)
        self.assertEqual(len(selected.ingredients), 13)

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

    def test_solve_components_retries_non_exact_local_timeout(self):
        from unittest.mock import patch

        from src.home.optimization import balance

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
