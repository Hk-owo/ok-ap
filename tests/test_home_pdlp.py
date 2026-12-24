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
