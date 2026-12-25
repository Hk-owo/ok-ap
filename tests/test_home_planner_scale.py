"""End-to-end planner budgets. Fixtures and schedule replay stay outside the timer."""

import unittest
from collections import Counter
from functools import cache
from time import perf_counter
from unittest.mock import patch

from src.data.home_tabs import Order
from src.home import optimization as opt
from src.home import planner
from src.home.terminal import request_row


def snapshot(stock, requests=()):
    return {
        "revision": len(requests),
        "stock": {k: {"last_count": n, "consumed": 0} for k, n in stock.items()},
        "requests": [request_row(i, k, n, kiln=True) for i, (k, n) in enumerate(requests, 1)],
        "batches": [],
    }


class PlannerScaleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Warm catalog and HiGHS solver so cold-start overhead does not skew timed cases.
        planner._catalog()
        warm = snapshot({350000: 1})
        planner.select_orders(warm, [Order(350000, 1)], False)

    def test_catalog(self):
        # Bypass both process caches without evicting other tests' entries.
        with patch.object(opt, "load_catalog", opt.load_catalog.__wrapped__):
            start = perf_counter()
            catalog = planner._catalog.__wrapped__()
            elapsed = (perf_counter() - start) * 1000
        print(f"catalog: {elapsed:.2f} ms")
        self.assertIsNotNone(catalog)
        self.assertLess(elapsed, 100)

        data = snapshot({1400503: 4, 1400402: 8, 1400305: 4, 400603: 4}, [(9001403, 2)])

        def expand(source):
            with (
                patch.object(planner, "_catalog", return_value=source),
                patch.object(planner, "_food_cache", {}),
                patch.object(planner, "_mill_input", cache(planner._mill_input.__wrapped__)),
                patch.object(planner, "_item_closure", cache(planner._item_closure.__wrapped__)),
            ):
                return (
                    planner._item_closure(1200021, True, target=True),
                    planner._food_choices(9001403),
                    planner._mill_input(1400402),
                    planner.plan(data, now=0, lightweight=True),
                )

        cached = expand(catalog)
        self.assertFalse(cached[-1].degraded)
        self.assertFalse(cached[-1].missing)
        self.assertEqual(cached, expand(None))

    def schedule(self, name, stock, requests, budget=150, *, preview=False):
        data = snapshot(stock, requests)
        options = planner.PlanningOptions(budget_ms=budget)
        start = perf_counter()
        result = planner.plan(data, now=0, executing=not preview, options=options)
        span = result.makespan
        elapsed = (perf_counter() - start) * 1000
        print(
            f"{name}: {elapsed:.2f} ms, {len(result.steps)} batches, makespan={span}s, missing={result.missing.total()}"
        )
        self.assertLess(elapsed, budget * 1.5)
        self.assertFalse(result.degraded)
        self.assertIn(result.status, ("optimal", "feasible"))
        self.assertEqual(span, max(s.end for s in result.steps))
        if not preview:
            self.assertFalse(result.missing)

        events = []
        free = Counter()
        produced = Counter()
        consumed = Counter()
        for step in sorted(result.steps, key=lambda s: s.start):
            machine = step.building, step.number
            self.assertIn(step.building, step.recipe.buildings)
            self.assertGreaterEqual(step.start, free[machine])
            self.assertGreater(step.runs, 0)
            self.assertLessEqual(step.runs, step.recipe.batch_limit)
            self.assertEqual(step.end - step.start, step.recipe.seconds * step.runs)
            free[machine] = step.end
            produced[step.item] += step.runs
            events.append((step.end, 0, step.item, step.runs))
            for slot, (item, n) in zip(step.recipe.ingredients, step.inputs, strict=True):
                self.assertIn((item, n), {(o.item.item_id, o.count) for o in slot.options})
                consumed[item] += n * step.runs
                events.append((step.start, 1, item, -n * step.runs))

        demand = Counter()
        for item, n in requests:
            demand[item] += n
        self.assertEqual(produced + Counter(stock) + result.missing, consumed + demand)
        self.assertEqual(result.missing, (consumed + demand) - produced - Counter(stock))
        # Preview supplies only the declared deficit. Credit completions before
        # debiting starts at the same instant, including repeated input slots.
        inventory = Counter(stock) + result.missing
        for t, _, item, delta in sorted(events):
            inventory[item] += delta
            self.assertGreaterEqual(inventory[item], 0, (t, item))
        self.assertTrue(demand <= inventory)
        return result

    def test_five_levels(self):
        stock = {300000: 10000, 301000: 180000, 303000: 810000, 700: 390000}
        result = self.schedule("chain", stock, [(1200021, 2000)])
        for item, qty in zip(
            (303001, 303004, 303007, 353005, 1200021), (270000, 90000, 30000, 10000, 2000), strict=True
        ):
            self.assertEqual(sum(s.runs for s in result.steps if s.item == item), qty)

    def test_mixed_food(self):
        stock = {1400503: 400, 1400402: 800, 1400304: 400, 400603: 400}
        result = self.schedule("food", stock, [(9001403, 2000)], preview=True)
        self.assertEqual(result.missing.total(), 46800)
        dishes = [s for s in result.steps if s.item == 9001403]
        self.assertEqual(sum(s.runs for s in dishes), 2000)
        mixed = False
        for step in dishes:
            self.assertEqual(len(step.inputs), 4)
            grades = {planner.BACKPACK_ITEMS[k].grade for k, _ in step.inputs}
            mixed |= len(grades) > 1
            self.assertEqual(sum((planner.BACKPACK_ITEMS[k].grade - 3) * n for k, n in step.inputs), 0)
        self.assertTrue(mixed)

    def test_coupled_requests(self):
        # Both products draw on the same two raw stocks.
        stock = {300000: 20000, 301000: 105000, 303000: 405000, 700: 195000}
        requests = [(1200021, 1), (1200022, 1)] * 1000
        with patch.object(opt, "improve", side_effect=lambda problem, initial, **kw: initial) as skip:
            initial = self.schedule("initial", stock, requests, 300)
        skip.assert_called_once()
        with patch.object(opt, "improve", wraps=opt.improve) as improve:
            refined = self.schedule("refined", stock, requests, 1500)
        improve.assert_called_once()
        self.assertTrue(improve.call_args.kwargs["dispatch"])
        self.assertEqual(improve.call_args.args[1].makespan, initial.makespan)
        self.assertLessEqual(refined.makespan, initial.makespan)

    def test_board(self):
        stock = {350000: 15, 351000: 15}
        data = snapshot(stock)
        cards = [Order(k, n) for k in (350000, 351000) for n in range(1, 6)] * 5
        start = perf_counter()
        result = planner.select_orders(data, cards, False)
        elapsed = (perf_counter() - start) * 1000
        self.assertIsNotNone(result)
        print(f"board: {elapsed:.2f} ms, {len(result.ingredients)}/50 cards")
        self.assertLess(elapsed, 100)
        self.assertTrue(result.ingredients)
        self.assertTrue(Counter(result.ingredients) <= Counter((c.item, c.quantity) for c in cards))
        remaining = Counter(stock)
        for item, n in result.ingredients:
            remaining[item] -= n
            self.assertGreaterEqual(remaining[item], 0)
