from collections import Counter
from fractions import Fraction
from itertools import product
from random import Random
from unittest import TestCase

from src.home.planning.default_planner.production import Batch, Goal, solve


class TestHomeSolver(TestCase):
    def test_shared_material_bound(self):
        goals = [Goal(str(i), 16) for i in range(5)]
        batches = [
            Batch(str(slot), goal.id, 3, {"x": n}, {goal.id: n})
            for slot in range(16)
            for goal in goals
            for n in range(1, 4)
        ]
        result = solve(goals, batches, {"x": 32}, max_nodes=1, seconds=5)
        self.assertEqual((result.status, result.score), ("OPTIMAL", (2, 0)))

    def test_order_search_and_budget(self):
        goals = [Goal(k, 1, weight=w, scope="order") for k, w in zip("abc", (10, 9, 9), strict=True)]
        options = [Batch(k, k, 1, {"wood": cost}, {k: 1}) for k, cost in zip("abc", (6, 5, 5), strict=True)]
        goals.append(Goal("d", 1))
        options.append(Batch("d", "d", 1, {}, {"d": 1}))
        for seed in (solve(goals, options, {"wood": 10}, seconds=0), solve(goals, options, {"wood": 10}, max_nodes=0)):
            self.assertEqual((seed.status, seed.score), ("FEASIBLE", (11, 0)))
        result = solve(goals, options, {"wood": 10})
        self.assertEqual((result.status, result.score), ("OPTIMAL", (19, 0)))
        self.assertEqual({b.item for b in result.batches}, set("bcd"))

    def test_tiers_and_limits(self):
        goals = [Goal("a", 4, 1, completed=2), Goal("b", 1, 0, 10000), Goal("c", 1, 99, 100000, "long_term")]
        options = [Batch("s", k, 2, {"x": 1}, {k: 1}) for k in "abc"]
        options.extend(
            [
                Batch("t", "a", 1, {}, {"a": 2}),
                Batch("t", "disabled", 1, {}, {"b": 1}),
                Batch("u", "a", 2, {"x": 2}, {"a": 2}),
            ]
        )
        stock = {"x": 2}
        result = solve(goals, options, stock, reserve={"x": 1}, disabled=frozenset({"disabled"}))
        self.assertEqual(result.batches, (options[0],))
        self.assertEqual(result.score, (Fraction(1, 4), 0, 0, 0))
        self.assertEqual(stock, {"x": 2})

    def test_shared_balance_and_order(self):
        goals = [Goal("a", 2), Goal("b", 3, scope="order")]
        options = [
            Batch("s", "x", 5, {}, {"a": 2, "b": 3}),
            Batch("t", "x", 2, {}, {"a": 1}),
            Batch("u", "x", 3, {}, {"b": 2}, 100),
        ]
        self.assertEqual(solve(goals, options, {}).batches, (options[0],))
        self.assertEqual(solve(goals, options[1:], {}).batches, (options[1],))
        with self.assertRaises(ValueError):
            solve(goals, [Batch("s", "x", 1, {"unknown": 1}, {"a": 1})], {})

    def test_against_exhaustive_search(self):
        rng = Random(124)
        goals = [Goal("a", 3, weight=0.5), Goal("b", 2), Goal("c", 4, scope="long_term")]
        for _ in range(100):
            stock = {"x": rng.randrange(6), "y": rng.randrange(6)}
            slots = [
                [
                    Batch(
                        str(i), k, 2, {rng.choice("xy"): rng.randint(1, 3)}, {k: rng.randint(1, 2)}, rng.randint(-2, 2)
                    )
                    for k in rng.sample("abc", 2)
                ]
                for i in range(4)
            ]
            best = (0, 0, 0)
            for choices in product(*[[None, *s] for s in slots]):
                costs, shares = Counter(), Counter()
                preference = 0
                for batch in choices:
                    if batch:
                        costs.update(batch.costs)
                        shares.update(batch.shares)
                        preference += batch.preference
                if costs <= Counter(stock) and shares <= Counter(a=3, b=2, c=4):
                    best = max(
                        best,
                        (Fraction(shares["a"], 6) + Fraction(shares["b"], 2), Fraction(shares["c"], 4), preference),
                    )
            result = solve(goals, [b for slot in slots for b in slot], stock, seconds=5)
            self.assertEqual((result.status, result.score), ("OPTIMAL", best))

    def test_parallel_makespan_splits_evenly_across_instances(self):
        goals = [Goal("flour", 60)]
        batches = []
        for machine in ("mill#0", "mill#1"):
            slot = f"{machine}:0"
            for qty in (30, 60):
                batches.append(
                    Batch(
                        slot,
                        "flour",
                        60,
                        {"wheat": qty},
                        {"flour": qty},
                        duration=qty * 10,
                        machine=machine,
                    )
                )
        result = solve(goals, batches, {"wheat": 60}, seconds=1.0)
        self.assertEqual(result.status, "OPTIMAL")
        self.assertEqual(result.makespan, 300)
        self.assertEqual(sorted(b.machine_id for b in result.batches), ["mill#0", "mill#1"])
        self.assertEqual([b.shares["flour"] for b in result.batches], [30, 30])

    def test_bounded_time_returns_feasible_parallel_schedule(self):
        goals = [Goal("flour", 60)]
        batches = [
            Batch(f"mill#{i}:0", "flour", 60, {"wheat": q}, {"flour": q}, duration=q * 10, machine=f"mill#{i}")
            for i in range(4)
            for q in range(1, 31)
        ]
        result = solve(goals, batches, {"wheat": 60}, seconds=0.5, max_nodes=20)
        self.assertIn(result.status, ("OPTIMAL", "FEASIBLE"))
        self.assertLessEqual(result.nodes, 20)
        self.assertTrue(result.batches)

    def test_no_search_budget_still_balances_four_slots_per_machine(self):
        batches = [
            Batch(f"mill#{i}:{j}", "flour", 60, {"wheat": q}, {"d": q}, duration=q * 10)
            for i in range(2)
            for j in range(4)
            for q in range(1, 61)
        ]
        for loads, expected in [({}, [30, 30]), ({"mill#0": 200}, [20, 40])]:
            solution = solve([Goal("d", 60)], batches, {"wheat": 60}, max_nodes=0, initial_loads=loads)
            self.assertEqual(
                [sum(b.shares["d"] for b in solution.batches if b.machine_id == f"mill#{i}") for i in range(2)],
                expected,
            )
