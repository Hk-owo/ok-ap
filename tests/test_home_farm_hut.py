import random
import unittest
from collections import deque
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import combinations, permutations
from pathlib import Path
from unittest.mock import Mock, call, patch

import cv2
import numpy as np

from src.data.feature_list import FeatureList as F
from src.data.home_orders import BACKPACK_ITEMS
from src.data.home_seeds import SEED_KINDS, SEED_PRODUCTS, SLOT_COUNT, SeedKind, SeedStack
from src.data.page import page_home_seed_storage
from src.home.farm_hut import FarmHut, _read_slots
from src.home.reading import HomeReadError
from src.home.seed_plan import (
    AllGrades,
    LeastProduct,
    MostAbundant,
    SeedStock,
    before_withdrawal,
    deposit_order,
    requested_products,
)
from src.image import home_farm_hut as hut
from src.image.home_inventory import grid
from src.image.home_items import reference_frame

ROOT = Path(__file__).resolve().parents[1]
WHEAT, CORN, PIE = SeedKind.WHEAT, SeedKind.CORN, SeedKind.PIE


def slots(*items):
    return (*items, *((None,) * (SLOT_COUNT - len(items))))


class SeedSelectionTest(unittest.TestCase):
    def test_minimum_actions_against_all_small_layouts(self):
        # 反向 BFS 独立求解：任意互换、下架非目标、从同一视口整堆追加缺项。
        universe = tuple(range(1, 6))
        for size in range(1, len(universe) + 1):
            target = universe[:size]
            distance = {target: 0}
            queue = deque([target])
            while queue:
                state = queue.popleft()
                previous = []
                if state and state[-1] in target:
                    previous.append(state[:-1])
                for k in universe[size:]:
                    if k not in state:
                        previous.extend((*state[:i], k, *state[i:]) for i in range(len(state) + 1))
                for i, j in combinations(range(len(state)), 2):
                    swap = list(state)
                    swap[i], swap[j] = swap[j], swap[i]
                    previous.append(tuple(swap))
                for other in previous:
                    if other not in distance:
                        distance[other] = distance[state] + 1
                        queue.append(other)
            for length in range(len(universe) + 1):
                for state in permutations(universe, length):
                    prepared, deferred = before_withdrawal(slots(*state), slots(*target))
                    swaps = sum(a != b for a, b in zip(state, prepared[:length], strict=True)) // 2
                    kept = [k for k in prepared if k in target or k in deferred]
                    missing = [k for k in target if k not in kept]
                    actions = swaps + length - len(kept) + 2 * len(deferred) + len(missing)
                    layout = slots(*(k if k in target else None for k in kept))
                    for k in deposit_order(layout, slots(*target), missing):
                        if deferred:
                            kept[kept.index(deferred[0])] = k
                            deferred = deferred[1:]
                        else:
                            kept.append(k)
                    for i, k in enumerate(target):
                        if kept[i] != k:
                            j = kept.index(k)
                            kept[i], kept[j] = kept[j], kept[i]
                            actions += 1
                    self.assertEqual(actions, distance[state], (state, target, prepared))

    def test_daily_scans_all_product_grades_once_and_orders_multiple_crops_by_scarcity_and_count(self):
        ratios = {WHEAT: 9, CORN: 3, PIE: 0, SeedKind.FLAX: 1}
        products = dict.fromkeys(requested_products([LeastProduct([WHEAT, CORN, SeedKind.FLAX])]), 0)
        # 80 / 9 < 30 / 3。若只比较有种子的星级，会漏掉玉米五星，把玉米误排在金麦前面。
        products.update({SEED_PRODUCTS[WHEAT.at(1)]: 80, SEED_PRODUCTS[CORN.at(5)]: 30})
        stored = slots(SeedStack(WHEAT.at(3), 80), SeedStack(PIE.at(1), 3))
        bag = {WHEAT.at(1): 100, WHEAT.at(3): 25, WHEAT.at(5): 7, CORN.at(1): 1}
        farm = FarmHut(Mock())
        farm.read_slots = Mock(return_value=stored)
        farm.ensure = Mock()
        with patch("src.home.farm_hut.HomeInventory.scan", return_value=products | bag) as scan:
            farm.adjust_daily(ratios)
        scan.assert_called_once_with(SEED_KINDS.keys() | products.keys())
        targets = (WHEAT.at(3), WHEAT.at(1), WHEAT.at(5), CORN.at(1))
        stock = farm.ensure.call_args.kwargs["stock"]
        farm.ensure.assert_called_once_with(targets, exact=True, stock=stock)
        plan = stock.plan(targets, exact=True)
        self.assertEqual(plan.slots, slots(*targets))
        self.assertEqual(plan.withdraw, (PIE.at(1),))

    def test_daily_ties_use_list_order_and_include_ungraded_crops(self):
        flax = SeedKind.FLAX
        products = dict.fromkeys(requested_products([LeastProduct([WHEAT, flax])]), 0)
        products.update({SEED_PRODUCTS[WHEAT.at(5)]: 9, SEED_PRODUCTS[flax.value]: 1})
        stock = SeedStock(slots(SeedStack(flax.value, 6)), (SeedStack(WHEAT.at(1), 8),), products)
        self.assertEqual(stock.daily_targets({flax: 1, WHEAT: 9}), (flax.value, WHEAT.value))
        self.assertEqual(stock.daily_targets({WHEAT: 9, flax: 1}), (WHEAT.value, flax.value))
        self.assertEqual(stock.daily_targets({WHEAT: 8, flax: 1}), (flax.value, WHEAT.value))
        del products[SEED_PRODUCTS[WHEAT.at(5)]]
        with self.assertRaisesRegex(ValueError, "not scanned"):
            stock.daily_targets({WHEAT: 9})

    def test_daily_round_robin_fills_twelve_slots_and_orders_by_scarcity_count_grade(self):
        kinds = [WHEAT, SeedKind.TOMATO, PIE, SeedKind.POTATO, CORN, SeedKind.PEPPER, SeedKind.CABBAGE]
        ratios = dict.fromkeys(kinds, 1)
        products = dict.fromkeys(requested_products([LeastProduct(kinds)]), 0)
        for rank, kind in enumerate(kinds):
            products[SEED_PRODUCTS[kind.at(1)]] = rank
        # 无支配冲突：首轮取 7 种最大堆，次轮取前 5 种次大堆，合计 12 格。
        counts = {
            WHEAT: [(1, 500), (2, 80), (4, 10)],
            SeedKind.TOMATO: [(1, 400), (3, 60), (5, 5)],
            PIE: [(1, 300), (2, 40), (4, 2)],
            SeedKind.POTATO: [(1, 200), (3, 30), (5, 1)],
            CORN: [(1, 150), (2, 20), (3, 1)],
            SeedKind.PEPPER: [(1, 120), (2, 15)],
            SeedKind.CABBAGE: [(1, 100), (2, 12)],
        }
        bag = tuple(SeedStack(kind.at(grade), count) for kind, stacks in counts.items() for grade, count in stacks)
        stock = SeedStock(slots(), bag, products)
        expected = (
            WHEAT.at(1),
            WHEAT.at(2),
            SeedKind.TOMATO.at(1),
            SeedKind.TOMATO.at(3),
            PIE.at(1),
            PIE.at(2),
            SeedKind.POTATO.at(1),
            SeedKind.POTATO.at(3),
            CORN.at(1),
            CORN.at(2),
            SeedKind.PEPPER.at(1),
            SeedKind.CABBAGE.at(1),
        )
        self.assertEqual(stock.daily_targets(ratios), expected)

    def test_daily_dominance_prioritizes_scarcer_and_more_abundant_stacks(self):
        all_kinds = [
            WHEAT,
            SeedKind.TOMATO,
            PIE,
            SeedKind.POTATO,
            CORN,
            SeedKind.PEPPER,
            SeedKind.CABBAGE,
            SeedKind.CARROT,
            SeedKind.MELON,
            SeedKind.PUMPKIN,
            SeedKind.FLAX,
            SeedKind.COTTON,
        ]

        def run(spec: list[list[int]]) -> tuple[int, ...]:
            used = all_kinds[: len(spec)]
            ratios = dict.fromkeys(used, 1)
            products = dict.fromkeys(requested_products([LeastProduct(used)]), 0)
            bag = []
            for rank, (kind, counts) in enumerate(zip(used, spec, strict=True)):
                first_grade = 0 if kind in (SeedKind.FLAX, SeedKind.COTTON) else 1
                products[SEED_PRODUCTS[kind.at(first_grade)]] = rank
                for offset, count in enumerate(counts):
                    bag.append(SeedStack(kind.at(first_grade + offset), count))
            return SeedStock(slots(), tuple(bag), products).daily_targets(ratios)

        # 1. 最缺作物多档大堆支配后续作物，必先入选；次轮最缺的 20 仍支配 10。
        self.assertEqual(
            run([[500, 400, 350, 20, 5], [300, 10], [250, 10], [200, 10], [150, 10], [100, 10], [50, 10]]),
            (
                WHEAT.at(1),
                WHEAT.at(2),
                WHEAT.at(3),
                WHEAT.at(4),
                SeedKind.TOMATO.at(1),
                SeedKind.TOMATO.at(2),
                PIE.at(1),
                PIE.at(2),
                SeedKind.POTATO.at(1),
                CORN.at(1),
                SeedKind.PEPPER.at(1),
                SeedKind.CABBAGE.at(1),
            ),
        )
        # 2. 次缺作物多档大堆支配第三作物时，不把最缺作物的极小堆提前拉入。
        self.assertEqual(
            run([[500, 10, 5, 3, 1], [400, 350, 320, 310, 20], [300], [290], [280], [270], [260], [250], [240], [230]]),
            (
                WHEAT.at(1),
                SeedKind.TOMATO.at(1),
                SeedKind.TOMATO.at(2),
                SeedKind.TOMATO.at(3),
                SeedKind.TOMATO.at(4),
                PIE.at(1),
                SeedKind.POTATO.at(1),
                CORN.at(1),
                SeedKind.PEPPER.at(1),
                SeedKind.CABBAGE.at(1),
                SeedKind.CARROT.at(1),
                SeedKind.MELON.at(1),
            ),
        )
        # 3. 十二种作物均有货且首作物占两格时，保留更缺的第二作物(300)，舍弃最不缺的第十二作物(450)。
        self.assertEqual(
            run([[500, 400], [300], *([[450]] * 10)]),
            (
                WHEAT.at(1),
                WHEAT.at(2),
                SeedKind.TOMATO.at(1),
                PIE.at(1),
                SeedKind.POTATO.at(1),
                CORN.at(1),
                SeedKind.PEPPER.at(1),
                SeedKind.CABBAGE.at(1),
                SeedKind.CARROT.at(1),
                SeedKind.MELON.at(1),
                SeedKind.PUMPKIN.at(1),
                SeedKind.FLAX.at(0),
            ),
        )
        # 4. 首作物前两档已入选且第三档极小时，其余作物先拿第二档(150)而不浪费格子给 3 颗。
        self.assertEqual(
            run([[500, 400, 3, 2, 1], *([[300, 150]] * 6)]),
            (
                WHEAT.at(1),
                WHEAT.at(2),
                SeedKind.TOMATO.at(1),
                SeedKind.TOMATO.at(2),
                PIE.at(1),
                PIE.at(2),
                SeedKind.POTATO.at(1),
                SeedKind.POTATO.at(2),
                CORN.at(1),
                CORN.at(2),
                SeedKind.PEPPER.at(1),
                SeedKind.CABBAGE.at(1),
            ),
        )

    def test_daily_equal_count_prefers_scarcer_kind_and_higher_grade_over_stored(self):
        kinds = [WHEAT, SeedKind.TOMATO, PIE, SeedKind.POTATO]
        ratios = dict.fromkeys(kinds, 1)
        products = dict.fromkeys(requested_products([LeastProduct(kinds)]), 0)
        for rank, kind in enumerate(kinds):
            products[SEED_PRODUCTS[kind.at(1)]] = rank
        # 1★ 已在仓但数量与 5★ 相同：同种类同数量仍优先高星，不偏向在仓低星。
        # 第 12 格边界：WHEAT 1★(50) 与 TOMATO 5★(50) 同量，优先更缺的 WHEAT。
        stored = slots(SeedStack(WHEAT.at(1), 50), SeedStack(WHEAT.at(2), 100))
        bag = (
            SeedStack(WHEAT.at(5), 100),
            SeedStack(WHEAT.at(3), 100),
            SeedStack(WHEAT.at(4), 50),
            SeedStack(SeedKind.TOMATO.at(1), 100),
            SeedStack(SeedKind.TOMATO.at(2), 100),
            SeedStack(SeedKind.TOMATO.at(3), 100),
            SeedStack(SeedKind.TOMATO.at(5), 50),
            SeedStack(PIE.at(1), 100),
            SeedStack(PIE.at(2), 100),
            SeedStack(PIE.at(3), 100),
            SeedStack(SeedKind.POTATO.at(1), 100),
            SeedStack(SeedKind.POTATO.at(2), 100),
        )
        stock = SeedStock(stored, bag, products)
        # 11 堆 100 全入（WHEAT 3 + TOMATO 3 + PIE 3 + POTATO 2），
        # 剩余 1 格在 WHEAT 4★(50)、WHEAT 1★(50)、TOMATO 5★(50) 中选 WHEAT 4★(50)。
        expected = (
            WHEAT.at(5),
            WHEAT.at(3),
            WHEAT.at(2),
            WHEAT.at(4),
            SeedKind.TOMATO.at(3),
            SeedKind.TOMATO.at(2),
            SeedKind.TOMATO.at(1),
            PIE.at(3),
            PIE.at(2),
            PIE.at(1),
            SeedKind.POTATO.at(2),
            SeedKind.POTATO.at(1),
        )
        self.assertEqual(stock.daily_targets(ratios), expected)
        # 去掉 WHEAT 4★(50) 后，剩余 1 格在 WHEAT 1★(50) 与 TOMATO 5★(50) 中选更缺的 WHEAT 1★(50)。
        without_w4 = SeedStock(stored, tuple(s for s in bag if s.item_id != WHEAT.at(4)), products)
        self.assertEqual(without_w4.daily_targets(ratios), (*expected[:3], WHEAT.at(1), *expected[4:]))

    def test_daily_randomized_dominance_monotonicity_and_order_invariants(self):
        rng = random.Random(2026)
        pool = [
            WHEAT,
            SeedKind.TOMATO,
            PIE,
            SeedKind.POTATO,
            CORN,
            SeedKind.PEPPER,
            SeedKind.CABBAGE,
            SeedKind.CARROT,
            SeedKind.MELON,
            SeedKind.PUMPKIN,
            SeedKind.FLAX,
            SeedKind.COTTON,
        ]
        all_products = dict.fromkeys(requested_products([LeastProduct(pool)]), 0)

        def reference_frontier(ranked_stacks: list[list[tuple[int, int, int]]]) -> set[int]:
            # 独立参考实现：每步仅从当前未被支配的帕累托前沿挑选，键为 (最小被支配轮次与类型, -数量, 类型, -星级)。
            pos = [0] * len(ranked_stacks)
            selected: set[int] = set()
            while len(selected) < SLOT_COUNT:
                frontier = []
                max_c = -1
                for i, stacks in enumerate(ranked_stacks):
                    if pos[i] < len(stacks):
                        count = stacks[pos[i]][0]
                        if count > max_c:
                            max_c = count
                            frontier.append(i)
                if not frontier:
                    break
                best = None
                for i in frontier:
                    tier = pos[i]
                    count, grade, item_id = ranked_stacks[i][tier]
                    p_star = (tier, i)
                    for j in range(i + 1, len(ranked_stacks)):
                        upper = min(p_star[0] + 1, len(ranked_stacks[j]))
                        for t2 in range(pos[j], upper):
                            if ranked_stacks[j][t2][0] <= count:
                                p_star = min(p_star, (t2, j))
                                break
                    key = (p_star, -count, i, -grade, item_id)
                    if best is None or key < best:
                        best = key
                assert best is not None
                selected.add(best[4])
                pos[best[2]] += 1
            return selected

        for _ in range(200):
            chosen_kinds = rng.sample(pool, rng.randint(1, len(pool)))
            ratios = {kind: rng.choice([0, 1, 2, 3, 6, 9]) for kind in chosen_kinds}
            products = all_products.copy()
            for kind in chosen_kinds:
                for key in SEED_PRODUCTS:
                    if SEED_KINDS[key] is kind:
                        products[SEED_PRODUCTS[key]] = rng.randint(0, 30)
            bag_counts: dict[int, int] = {}
            for kind in chosen_kinds:
                available_grades = [0] if kind in (SeedKind.FLAX, SeedKind.COTTON) else list(range(1, 6))
                for grade in rng.sample(available_grades, rng.randint(0, len(available_grades))):
                    bag_counts[kind.at(grade)] = rng.randint(1, 25)
            # 随机拆一部分进仓库，验证合计数量生效。
            stored_list: list[SeedStack] = []
            bag_list: list[SeedStack] = []
            for item_id, total in bag_counts.items():
                if len(stored_list) < SLOT_COUNT and rng.random() < 0.35:
                    in_hut = rng.randint(1, total)
                    stored_list.append(SeedStack(item_id, in_hut))
                    if total > in_hut:
                        bag_list.append(SeedStack(item_id, total - in_hut))
                else:
                    bag_list.append(SeedStack(item_id, total))
            stock = SeedStock(slots(*stored_list), tuple(bag_list), products)
            result = stock.daily_targets(ratios)

            # 构造按稀缺度排序的参与作物列表，检验全部不变量。
            ranked: list[tuple[Fraction, SeedKind, list[tuple[int, int, int]]]] = []
            for kind, ratio in ratios.items():
                if ratio <= 0:
                    continue
                stacks = sorted(
                    ((bag_counts[k], BACKPACK_ITEMS[k].grade, k) for k in bag_counts if SEED_KINDS[k] is kind),
                    reverse=True,
                )
                if not stacks:
                    continue
                group = tuple(k for k in SEED_PRODUCTS if SEED_KINDS[k] is kind)
                ranked.append((Fraction(sum(products[SEED_PRODUCTS[k]] for k in group), ratio), kind, stacks))
            ranked.sort(key=lambda item: item[0])

            rank_of = {kind: idx for idx, (_, kind, _) in enumerate(ranked)}
            total_stacks = sum(len(stacks) for _, _, stacks in ranked)
            self.assertEqual(len(result), min(SLOT_COUNT, total_stacks))
            self.assertEqual(len(set(result)), len(result))
            self.assertEqual(set(result), reference_frontier([stacks for _, _, stacks in ranked]))

            # 1. 最终顺序严格按 (稀缺排名, -总数量, -星级) 递增。
            place_keys = [(rank_of[SEED_KINDS[k]], -bag_counts[k], -BACKPACK_ITEMS[k].grade) for k in result]
            self.assertEqual(place_keys, sorted(place_keys))

            # 2. 支配不变量：不存在未入选种子比任一已入选种子更缺且数量不少于它，或同种更优。
            selected_set = set(result)
            unselected = [k for _, _, stacks in ranked for _, _, k in stacks if k not in selected_set]
            for s in result:
                sr, sc, sg = rank_of[SEED_KINDS[s]], bag_counts[s], BACKPACK_ITEMS[s].grade
                for u in unselected:
                    ur, uc, ug = rank_of[SEED_KINDS[u]], bag_counts[u], BACKPACK_ITEMS[u].grade
                    self.assertFalse(ur < sr and uc >= sc, (u, s))
                    self.assertFalse(ur == sr and (uc, ug) > (sc, sg), (u, s))

            # 3. 单调性：任一已入选种子数量增加后必然继续入选。
            if result:
                boost = rng.choice(result)
                boosted_bag = {**bag_counts, boost: bag_counts[boost] + rng.randint(1, 50)}
                boosted_stock = SeedStock(slots(), tuple(SeedStack(k, n) for k, n in boosted_bag.items()), products)
                self.assertIn(boost, boosted_stock.daily_targets(ratios))

    def test_daily_never_clears_storage_when_no_candidates(self):
        farm = FarmHut(Mock())
        farm.read = Mock(return_value=SeedStock(slots(SeedStack(CORN.value, 5)), ()))
        farm.ensure = Mock()
        farm.adjust_daily({CORN: 0})
        farm.read.assert_not_called()
        farm.adjust_daily({WHEAT: 9, PIE: 6})
        farm.ensure.assert_not_called()

    def test_catalog_covers_backpack_including_ungraded_seeds(self):
        self.assertEqual(set(SEED_KINDS), {i for i, item in BACKPACK_ITEMS.items() if item.name.endswith("种子")})
        for key, kind in SEED_KINDS.items():
            self.assertEqual(kind.at(BACKPACK_ITEMS[key].grade), key)
        self.assertEqual(SeedKind.FLAX.at(0), 310901)
        with self.assertRaises(ValueError):
            SeedKind.COTTON.at(1)

    def test_all_owned_grades_and_specific_id_merge_without_duplicate_slots(self):
        stock = SeedStock(
            slots(SeedStack(310005, 4), None, SeedStack(310006, 9)),
            (SeedStack(310005, 3), SeedStack(310001, 30), SeedStack(310901, 1)),
        )
        plan = stock.plan([AllGrades(WHEAT), WHEAT.at(1), AllGrades(SeedKind.FLAX)])
        self.assertEqual(stock.slot_ids, slots(310005, None, 310006))
        self.assertEqual(plan.required, (310005, 310001, 310901))
        self.assertEqual(plan.slots, slots(310005, 310001, 310901, 310006))
        self.assertFalse(plan.deposit)
        self.assertEqual(plan.refill, (310005, 310001, 310901))
        self.assertFalse(plan.withdraw)
        exact = stock.plan([310001, AllGrades(WHEAT), 310001], exact=True)
        self.assertEqual(exact.slots, slots(310001, 310005))
        self.assertEqual(exact.withdraw, (310006,))

    def test_expanded_targets_keep_first_occurrence_independent_of_stock_order(self):
        seeds = tuple(SeedStack(WHEAT.at(i), i) for i in (3, 1, 5, 4))
        targets = [WHEAT.at(3), CORN.value, AllGrades(WHEAT), MostAbundant(WHEAT)]
        expected = (WHEAT.at(3), CORN.value, WHEAT.at(5), WHEAT.at(4), WHEAT.at(1))
        for bag in (seeds, seeds[::-1]):
            stock = SeedStock(slots(SeedStack(CORN.value, 3)), bag)
            plan = stock.plan(iter(targets), exact=True)
            self.assertEqual(plan.required, expected)
            self.assertEqual(plan.slots, slots(*expected))
            self.assertFalse(plan.deposit)
            self.assertEqual(plan.refill, (WHEAT.at(3), WHEAT.at(5), WHEAT.at(4), WHEAT.at(1)))

    def test_empty_request_preserves_even_sparse_slots_and_exact_rejects_it(self):
        stock = SeedStock(slots(None, SeedStack(CORN.value, 5)), (SeedStack(WHEAT.value, 8),))
        self.assertEqual(stock.plan([]).slots, stock.slot_ids)
        self.assertIs(FarmHut(Mock()).ensure([], stock=stock), stock)
        with self.assertRaises(ValueError):
            stock.plan([], exact=True)

    def test_most_uses_totals_then_prefers_existing_and_higher_grades(self):
        stock = SeedStock(
            slots(SeedStack(310002, 7)), (SeedStack(310002, 6), SeedStack(310004, 12), SeedStack(310005, 13))
        )
        self.assertEqual(stock.plan([MostAbundant(WHEAT)]).deposit, (310002,))
        stock = SeedStock(slots(), (SeedStack(310003, 13), SeedStack(310005, 13)))
        self.assertEqual(stock.plan([MostAbundant(WHEAT)]).deposit, (310005,))

    def test_ordered_prefix_keeps_extras_in_place_relative_to_one_another(self):
        items = tuple(SeedStack(310001 + i, 1) for i in range(12))
        stock = SeedStock(items, (SeedStack(310002, 2), SeedStack(310016, 3)))
        plan = stock.plan([310016, 310012, 310002])
        self.assertEqual(plan.slots, (310016, 310012, 310002, 310001, *range(310003, 310011)))
        self.assertEqual(plan.withdraw, (310011,))
        self.assertFalse(stock.plan([310002]).withdraw)
        plan = SeedStock(items, ()).plan([s.item_id for s in reversed(items)], exact=True)
        self.assertEqual(plan.slots, stock.stored[::-1])
        self.assertEqual((plan.deposit, plan.withdraw), ((), ()))

    def test_no_edits_on_missing_or_over_capacity(self):
        stock = SeedStock(slots(), tuple(SeedStack(310001 + i, 2) for i in range(15)))
        task = Mock()
        farm = FarmHut(task)
        farm.read = Mock(return_value=stock)
        for targets in (
            [310016],
            [AllGrades(PIE)],
            [MostAbundant(PIE)],
            [AllGrades(k) for k in (WHEAT, CORN, SeedKind.CARROT)],
        ):
            with self.subTest(targets=targets), self.assertRaises(ValueError):
                farm.ensure(targets)
        task.click.assert_not_called()

    def test_crop_index_matches_same_grade_including_flax_and_cotton(self):
        self.assertEqual(len(SEED_PRODUCTS), 52)
        for seed, product in SEED_PRODUCTS.items():
            self.assertEqual(BACKPACK_ITEMS[seed].grade, BACKPACK_ITEMS[product].grade)
            self.assertEqual(BACKPACK_ITEMS[seed].name, BACKPACK_ITEMS[product].name + "种子")
            self.assertEqual(BACKPACK_ITEMS[product].tab, 33)

    def test_least_product_uses_owned_candidates_all_crop_grades_and_most_seeds(self):
        targets = [LeastProduct([PIE, WHEAT, CORN]), MostAbundant(WHEAT)]
        products = dict.fromkeys(requested_products(targets), 0)
        products.update({400101: 2, 400105: 20, 400301: 10, 400302: 6})
        stock = SeedStock(
            slots(SeedStack(CORN.at(2), 9)),
            (SeedStack(WHEAT.at(1), 20), SeedStack(CORN.at(2), 8), SeedStack(CORN.at(1), 15)),
            products,
        )
        self.assertEqual(stock.least_product([PIE, WHEAT, CORN]), CORN.at(2))
        self.assertEqual(stock.least_product([CORN.at(2), WHEAT.at(1)]), WHEAT.at(1))
        self.assertEqual(stock.plan(targets).required, (CORN.at(2), WHEAT.at(1)))
        self.assertEqual(stock.products[401001], 0)

    def test_least_product_allows_zero_stock_keeps_input_order_and_rejects_missing_data(self):
        a, b = WHEAT.at(1), CORN.at(3)
        stock = SeedStock(slots(SeedStack(a, 1)), (SeedStack(b, 1),), {400101: 0, 400303: 0})
        self.assertEqual(stock.least_product([b, a]), b)
        self.assertEqual(stock.least_product([a, b]), a)
        for choices in ([], [WHEAT], [PIE], [SeedKind.ORIGIN_TREE], [123]):
            with self.subTest(choices=choices), self.assertRaises(ValueError):
                stock.least_product(choices)

    def test_full_storage_only_places_missing_kinds_then_refills_in_one_click(self):
        full = tuple(SeedStack(310001 + i, 1) for i in range(12))
        bag = (SeedStack(310001, 6), SeedStack(310021, 2), SeedStack(310016, 5))
        plan = SeedStock(full, bag).plan([310016, 310001])
        self.assertEqual(plan.withdraw, (310012,))
        self.assertEqual(plan.deposit, (310016,))
        self.assertEqual(plan.refill, (310001,))
        self.assertEqual(plan, SeedStock(full, bag[::-1]).plan([310016, 310001]))
        # 所有余量都能安全放入时，连新种子也无需单点。
        plan = SeedStock(slots(*full[:-1]), bag[::2]).plan([310016])
        self.assertFalse(plan.deposit)
        self.assertEqual(plan.refill, (310016, 310001))


def fixture(name, x, y):
    image = np.zeros((1080, 1920, 3), np.uint8)
    area = cv2.imread(str(ROOT / "tests/fixtures/home_farm_hut" / f"{name}.webp"))
    assert area is not None
    h, w = area.shape[:2]
    image[y : y + h, x : x + w] = area
    return image


class SeedImageTest(unittest.TestCase):
    def test_bright_materials_background_does_not_hide_last_row_or_prompt_extra_wheels(self):
        image = fixture("bright_inventory_end", 245, 642)
        for size in ((1920, 1080), (1280, 720), (2560, 1440)):
            with self.subTest(size=size):
                cells, ticks = grid(reference_frame(cv2.resize(image, size)), 33)
                self.assertEqual([cell.items[0] for cell in cells[-2:]], [353006, 360005])
                self.assertEqual(ticks, 0)

    def test_entry_batches_slots_once_without_reading_bar(self):
        task = Mock()
        frame = fixture("slots", 481, 380)
        task.next_frame.return_value = frame
        task.is_loading_screen.return_value = False
        task.find_one.return_value = True
        task.loop.return_value = [None, frame, frame, frame]
        task.active_time.side_effect = [0, 0.1, 0.2]
        with (
            patch.object(hut, "bag_cards") as bar,
            patch.object(hut, "slot_items", wraps=hut.slot_items) as slots_read,
            patch("src.home.farm_hut.recognize", return_value=["1"] * 11) as ocr,
        ):
            result = FarmHut(task).read_slots()
        self.assertEqual(len(result), SLOT_COUNT)
        self.assertIsNone(result[-1])
        task.ui_ensure.assert_called_once_with(page_home_seed_storage)
        slots_read.assert_called_once()
        ocr.assert_called_once()
        bar.assert_not_called()

    def test_full_template_and_numeric_reads(self):
        image = cv2.imread(str(ROOT / "ok_templates/home_seed_storage.png"))
        expected = (310026, 310001, 311909, 310016, 310006, 310007, 310011, 310012, 310017, 310021, 310023, 310024)
        self.assertEqual(hut.slot_items(image), expected)
        cards = hut.bag_cards(image)
        assert cards is not None
        self.assertEqual([c.item_id for c in cards], [310031, 310032, 310036, 310037, 310038, 310039, 310046, 310047])
        self.assertEqual(hut.SeedCard(310031, cards[1].x).relocate(image), cards[0])
        self.assertFalse(hut.bag_end(image, cards))
        counts = ["130", "558", "487", "438", "450", "91", "37", "22", "7", "312", "2", "15"]
        with patch("src.home.farm_hut.recognize", return_value=counts) as ocr:
            result = _read_slots(Mock(), image)
        assert result is not None
        self.assertEqual(len(ocr.call_args.args[1]), 12)
        self.assertEqual([s.count for s in result if s], list(map(int, counts)))
        counts[6] = ""
        with patch("src.home.farm_hut.recognize", return_value=counts):
            self.assertIsNone(_read_slots(Mock(), image))

    def test_slots_empty_and_all_star_counts_at_different_resolutions(self):
        image = fixture("slots", 481, 380)
        expected = (310004, 310005, 310009, 310008, 310007, 310006, 310014, 310013, 310012, 310001, 310002, None)
        for size in ((1920, 1080), (1280, 720), (2560, 1440), (3840, 2160)):
            with self.subTest(size=size):
                self.assertEqual(hut.slot_items(reference_frame(cv2.resize(image, size))), expected)
        for region in (np.s_[480:503, 680:765], np.s_[405:480, 510:610], np.s_[550:690, 1280:1420]):
            unknown = image.copy()
            unknown[region] = 255
            self.assertIsNone(hut.slot_items(unknown))

    def test_real_last_card_and_trailing_blank(self):
        for name in ("bag_end", "bag_full_end"):
            image = fixture(name, 1160, 884)
            for size in ((1920, 1080), (1280, 720), (2560, 1440)):
                with self.subTest(name=name, size=size):
                    frame = reference_frame(cv2.resize(image, size))
                    cards = hut.bag_cards(frame)
                    assert cards is not None
                    self.assertEqual(cards[-1].item_id, 311911)
                    self.assertEqual(cards[-2].item_id, 311909)
                    self.assertTrue(hut.bag_end(frame, cards))

    def test_selected_card_requires_matching_deposit_panel(self):
        image = fixture("deposit", 151, 732)
        cards = hut.bag_cards(image)
        assert cards is not None
        card = cards[0]
        self.assertEqual(card.item_id, WHEAT.at(3))
        self.assertTrue(card.deposit_panel(image))
        self.assertEqual(card.number(image).shape, (21, 68, 3))
        image[809:874, 180:530] = 255
        self.assertFalse(card.deposit_panel(image))

    def test_card_number_strips_stay_inside_dark_bar_across_resolutions(self):
        image = cv2.imread(str(ROOT / "ok_templates/home_seed_storage.png"))
        assert image is not None
        for size in ((1920, 1080), (1280, 720), (2560, 1440), (3840, 2160)):
            with self.subTest(size=size):
                frame = reference_frame(cv2.resize(image, size))
                cards = hut.bag_cards(frame)
                assert cards is not None
                for card in cards:
                    strip = card.number(frame)
                    self.assertEqual(strip.shape, (21, 68, 3))
                    self.assertLess(strip.mean(), 130)
                    self.assertGreater(strip.max(), 200)


@dataclass
class Screen:
    stored: tuple[SeedStack, ...] = ()
    cards: tuple[hut.SeedCard, ...] = ()
    selected: hut.SeedCard | None = None
    amount: int = 0
    end: bool = False
    enabled: bool = True
    card_counts: dict[int, int] = field(default_factory=dict)

    def __getitem__(self, region):
        # 停稳检测用的缩略图只在视口变化时改变。
        return np.full((35, 64, 3), self.cards[0].item_id % 255 if self.cards else 0, np.uint8)


class FarmHutOperationTest(unittest.TestCase):
    def setUp(self):
        self.task = Mock()
        self.hut = FarmHut(self.task)
        self.wheat = SeedStack(WHEAT.at(3), 12)
        self.corn = SeedStack(CORN.at(2), 10)
        self.pie = SeedStack(PIE.at(1), 5)
        self.card = hut.SeedCard(self.wheat.item_id, 356)
        self.other = hut.SeedCard(self.corn.item_id, 512)
        self.now = 0.0
        self.task.active_time.side_effect = lambda: self.now
        self.task.is_loading_screen.side_effect = lambda f: f == "loading"
        self.task.height = 1440
        self.close = Mock(y=565)
        self.task.find_panel_close_button.side_effect = lambda f: self.close if f == "popup" else None
        self.task.find_one.side_effect = lambda feature, frame: (
            isinstance(frame, Screen) and feature == F.home_seed_storage
        )
        default_card_counts = {
            self.wheat.item_id: self.wheat.count,
            self.corn.item_id: self.corn.count,
            self.pie.item_id: self.pie.count,
        }
        self.enterContext(patch("src.home.farm_hut.reference_frame", side_effect=lambda frame: frame))
        self.enterContext(
            patch.object(hut, "slot_seed", side_effect=lambda f, i: f.stored[i].item_id if i < len(f.stored) else None)
        )
        self.enterContext(patch.object(hut, "slot_number", side_effect=lambda f, i: str(f.stored[i].count)))
        self.enterContext(patch.object(hut, "empty_slot", side_effect=lambda f, i: i >= len(f.stored)))
        self.enterContext(patch.object(hut, "add_enabled", side_effect=lambda f: f.enabled))
        self.bar = self.enterContext(patch.object(hut, "bag_cards", side_effect=lambda f: f.cards))
        self.enterContext(patch.object(hut, "card_centers", side_effect=lambda f: tuple(c.x for c in f.cards)))
        self.enterContext(patch.object(hut, "bag_end", side_effect=lambda f, cards: f.end))
        self.enterContext(patch.object(hut.SeedCard, "matches", lambda c, f: c in f.cards))
        self.enterContext(patch.object(hut.SeedCard, "selected", lambda c, f: c == f.selected))
        self.enterContext(patch.object(hut.SeedCard, "deposit_panel", lambda c, f: c == f.selected and f.amount > 0))
        self.enterContext(patch.object(hut.SeedCard, "deposit_number", lambda c, f: str(f.amount)))
        self.enterContext(
            patch.object(
                hut.SeedCard,
                "number",
                lambda c, f: str(f.card_counts.get(c.item_id, default_card_counts.get(c.item_id, 1))),
            )
        )
        self.ocr = self.enterContext(patch("src.home.farm_hut.recognize", side_effect=lambda task, strips: strips))
        self.inventory = self.enterContext(patch("src.home.farm_hut.HomeInventory")).return_value

    def sequence(self, *views):
        # 各个操作循环共享新帧流，超时必须报错，不能折返重扫。
        frames = iter(views)

        def loop(timeout, *, raise_if_time_out):
            for view in frames:
                self.now += 0.4
                yield view
            raise raise_if_time_out

        self.task.loop.side_effect = loop

    def test_mixed_targets_issue_one_scan_and_one_slot_read_without_touching_bar(self):
        self.inventory.scan.return_value = {400103: 2, 400302: 1}
        self.hut.read_slots = Mock(return_value=slots(self.wheat, self.corn))
        result = self.hut.ensure(iter([AllGrades(WHEAT), MostAbundant(CORN), LeastProduct([310003, 310007])]))
        self.inventory.scan.assert_called_once_with(set(SEED_KINDS) | {400103, 400302})
        self.hut.read_slots.assert_called_once_with()
        self.assertEqual(result.stored, (310003, 310007))
        self.bar.assert_not_called()
        self.task.click.assert_not_called()
        self.task.long_press_drag.assert_not_called()

    def test_read_once_records_zero_product_and_reuses_preview_for_execution(self):
        self.inventory.scan.return_value = {400103: 1, 311909: 5}
        self.hut.read_slots = Mock(return_value=slots(self.wheat))
        stock = self.hut.read()
        self.assertEqual(stock.products[401001], 0)
        self.assertEqual(stock.bag, (self.pie,))
        self.assertEqual(self.hut.ensure([MostAbundant(WHEAT)], stock=stock), stock)
        self.inventory.scan.assert_called_once()
        self.hut.read_slots.assert_called_once_with()

    def test_standalone_least_product_scans_only_requested_products_with_seeds(self):
        self.inventory.scan.return_value = {400103: 1}
        self.hut.read_slots = Mock(return_value=slots(self.wheat, self.corn))
        initial, done = Screen((self.wheat, self.corn)), Screen((self.corn, self.wheat))
        self.sequence(initial, initial, done, done)
        stock = self.hut.ensure_least_product([310003, 310007])
        self.assertEqual(stock.slots, slots(self.corn, self.wheat))
        self.assertEqual(stock.least_product([310003, 310007]), 310007)
        self.inventory.scan.assert_called_once_with(set(SEED_KINDS) | {400103, 400302})
        self.bar.assert_not_called()
        self.task.long_press_drag.assert_called_once_with((724 / 1920, 451 / 1080), (568 / 1920, 451 / 1080))

    def test_failed_scan_exits_before_entering_hut(self):
        self.inventory.scan.side_effect = HomeReadError("Backpack did not settle")
        self.hut.read_slots = Mock()
        with self.assertRaises(HomeReadError):
            self.hut.ensure_most(PIE)
        self.inventory.scan.assert_called_once()
        self.hut.read_slots.assert_not_called()
        self.task.click.assert_not_called()

    def test_quick_add_before_withdrawing_avoids_mixing_unwanted_seeds_into_bar(self):
        self.inventory.scan.return_value = {310003: 12, 310007: 10, 400103: 2, 400302: 5}
        original = (self.pie, SeedStack(310011, 3))
        self.hut.read_slots = Mock(return_value=slots(*original))
        added = Screen((*original, self.wheat, self.corn))
        one = Screen((self.pie, self.wheat, self.corn))
        done = Screen((self.wheat, self.corn))
        self.sequence(Screen(original), added, added, one, one, done, done, done)
        result = self.hut.ensure([LeastProduct([310003, 310007]), MostAbundant(CORN)], exact=True)
        self.assertEqual(result.slots, slots(self.wheat, self.corn))
        self.assertCountEqual(result.bag, original)
        self.assertEqual(
            self.task.click.call_args_list,
            [call(0.884, 0.896), call(677 / 1920, 413 / 1080), call(521 / 1920, 413 / 1080)],
        )
        self.hut.read_slots.assert_called_once()
        self.inventory.scan.assert_called_once()
        self.bar.assert_not_called()
        self.task.scroll_relative.assert_not_called()
        self.task.long_press_drag.assert_not_called()

    def test_swap_before_withdrawal_uses_compaction_to_preserve_other_positions(self):
        last = SeedStack(310011, 4)
        initial = Screen((self.pie, self.wheat, self.corn, last))
        swapped = Screen((last, self.wheat, self.corn, self.pie))
        done = Screen(swapped.stored[:-1])
        stock = SeedStock(slots(*initial.stored), ())
        self.sequence(initial, initial, swapped, swapped, swapped, done, done, done)
        result = self.hut.ensure([310011, 310003, 310007], exact=True, stock=stock)
        self.assertEqual(result.slots, slots(*done.stored))
        self.assertEqual(result.bag, (self.pie,))
        self.task.long_press_drag.assert_called_once_with((1036 / 1920, 451 / 1080), (568 / 1920, 451 / 1080))
        self.task.click.assert_called_once_with(989 / 1920, 413 / 1080)
        self.bar.assert_not_called()

    def test_replace_first_in_three_actions_by_deferring_withdrawal(self):
        last = SeedStack(310011, 3)
        initial = Screen((self.pie, self.corn, last), (self.card,))
        appended = Screen((*initial.stored, self.wheat))
        swapped = Screen((self.wheat, self.corn, last, self.pie))
        done = Screen(swapped.stored[:-1])
        self.sequence(
            initial, initial, initial, appended, appended, appended, swapped, swapped, swapped, done, done, done
        )
        other = SeedStack(310012, 2)
        stock = SeedStock(slots(*initial.stored), (self.wheat, other))
        result = self.hut.ensure([310003, 310007, 310011], exact=True, stock=stock)
        self.assertEqual(result.slots, slots(*done.stored))
        self.assertCountEqual(result.bag, (self.pie, other))
        self.assertEqual(
            self.task.long_press_drag.call_args_list,
            [
                call((356 / 1920, 953 / 1080), (1036 / 1920, 451 / 1080)),
                call((1036 / 1920, 451 / 1080), (568 / 1920, 451 / 1080)),
            ],
        )
        self.task.click.assert_called_once_with(989 / 1920, 413 / 1080)
        self.task.scroll_relative.assert_not_called()

    def test_full_replacement_removes_two_drags_two_and_swaps_once(self):
        prefix = tuple(SeedStack(k, 1) for k in range(310011, 310020))
        a, b = SeedStack(310001, 2), SeedStack(310002, 3)
        initial = Screen((*prefix, a, b, self.pie))
        stock = SeedStock(initial.stored, (self.wheat, self.corn, SeedStack(310005, 5)))
        one = Screen((*prefix, a, self.pie))
        ready = Screen((*prefix, self.pie), (self.card, self.other))
        first = Screen((*ready.stored, self.corn), (self.card,))
        both = Screen((*first.stored, self.wheat))
        done = Screen((*prefix, self.wheat, self.corn, self.pie))
        self.sequence(
            initial, one, one, ready, ready, ready, ready, first, first, first, first, both, both, both, done, done
        )
        result = self.hut.ensure([*stock.stored[:9], 310003, 310007, 311909], exact=True, stock=stock)
        self.assertEqual(result.slots, done.stored)
        self.assertCountEqual(result.bag, (a, b, stock.bag[-1]))
        self.assertEqual(self.task.click.call_count, 2)
        self.assertEqual(self.task.long_press_drag.call_count, 3)
        self.task.scroll_relative.assert_not_called()

    def test_full_replace_first_avoids_shifting_eleven_stacks(self):
        middle = tuple(SeedStack(k, 1) for k in range(310011, 310021))
        initial = Screen((self.pie, *middle, self.corn))
        prepared = Screen((self.corn, *middle, self.pie))
        ready = Screen(prepared.stored[:-1], (self.card,))
        added = Screen((*ready.stored, self.wheat))
        done = Screen((self.wheat, *middle, self.corn))
        self.sequence(
            initial, initial, prepared, prepared, prepared, ready, ready, ready, ready, added, added, added, done, done
        )
        stock = SeedStock(initial.stored, (self.wheat,))
        result = self.hut.ensure([310003, *stock.stored[1:]], exact=True, stock=stock)
        self.assertEqual(result.slots, done.stored)
        self.assertEqual(result.bag, (self.pie,))
        self.task.click.assert_called_once_with(1301 / 1920, 574 / 1080)
        self.assertEqual(self.task.long_press_drag.call_count, 3)
        self.task.scroll_relative.assert_not_called()

    def test_slide_once_retries_swallowed_wheel_no_reverse_no_ocr(self):
        left = Screen(cards=(self.card,))
        right = Screen(cards=(self.other,), end=True)
        self.sequence(left, left, left, left, None, "other", "loading", left, left, right, right)
        self.assertEqual(list(self.hut._find_cards((310007,), list(slots()), slots(310007))), [self.other])
        self.assertEqual(self.task.scroll_relative.call_count, 3)
        self.assertTrue(all(c.args[2] < 0 for c in self.task.scroll_relative.call_args_list))
        self.task.click.assert_not_called()
        self.ocr.assert_not_called()

    def test_no_rescan_or_input_on_missing_seed_at_right_boundary(self):
        end = Screen(cards=(self.other,), end=True)
        self.sequence(end, end)
        self.inventory.scan.return_value = {310003: 12, 310007: 10}
        self.hut.read_slots = Mock(return_value=slots())
        with self.assertRaises(HomeReadError):
            self.hut.ensure_all(WHEAT)
        self.inventory.scan.assert_called_once()
        self.hut.read_slots.assert_called_once()
        self.task.click.assert_not_called()
        self.task.scroll_relative.assert_not_called()

    def test_no_input_on_unknown_or_disappearing_source(self):
        self.sequence(None, "loading", "other", None)
        with self.assertRaises(HomeReadError):
            self.hut._deposit(self.card, slots(), 0, 12)
        self.task.click.assert_not_called()
        self.task.scroll_relative.assert_not_called()
        self.task.click_box.assert_not_called()
        self.task.long_press_drag.assert_not_called()

    def test_withdraw_delays_and_retries_only_same_seed(self):
        initial = Screen((self.wheat, self.corn))
        self.sequence(initial, initial, "other", initial, Screen((self.pie,)), initial, Screen((self.corn,)), initial)
        self.hut._withdraw(slots(310003, 310007), 310003)
        self.assertEqual(self.task.click.call_args_list, [call(521 / 1920, 413 / 1080)] * 3)
        self.bar.assert_not_called()

    def test_deposit_rechecks_after_dropped_drags_and_closes_accidental_panel(self):
        initial = Screen(cards=(self.card,))
        panel = Screen(cards=(self.card,), selected=self.card, amount=1)
        self.sequence(initial, initial, initial, None, panel, panel, "loading", initial, initial, Screen((self.wheat,)))
        self.hut._deposit(self.card, slots(), 0, 12)
        self.assertEqual(
            self.task.long_press_drag.call_args_list,
            [call((356 / 1920, 953 / 1080), (568 / 1920, 451 / 1080))] * 3,
        )
        self.task.click.assert_called_once_with(0.5, 0.32)
        self.bar.assert_not_called()

    def test_no_drag_on_wrong_card_unknown_slot_or_changed_merge_quantity(self):
        wrong = hut.SeedCard(310007, 356)
        self.sequence(Screen(cards=(wrong,)), Screen((self.pie,), (self.card,)), None, "other")
        with self.assertRaises(HomeReadError):
            self.hut._deposit(self.card, slots(), 0, 12)
        self.task.long_press_drag.assert_not_called()
        initial = Screen((self.wheat,), (self.card,))
        partial = Screen((SeedStack(310003, 15),), (self.card,))
        self.sequence(initial, partial, initial, initial, Screen((SeedStack(310003, 24),)))
        self.hut._deposit(self.card, slots(310003), 12, 12)
        self.task.long_press_drag.assert_called_once()
        self.task.click.assert_not_called()

    def test_already_done_merge_never_clicks_again(self):
        self.sequence(Screen((SeedStack(310003, 24),)))
        self.hut._deposit(self.card, slots(310003), 12, 12)
        self.sequence(Screen((self.corn,)))
        self.hut._withdraw(slots(310003, 310007), 310003)
        self.task.click.assert_not_called()
        self.task.long_press_drag.assert_not_called()
        self.bar.assert_not_called()

    def test_merge_waits_for_readable_source_and_does_not_repeat_after_partial_result(self):
        initial = Screen((self.wheat,), (self.card,))
        self.ocr.side_effect = [["", "12"], ["12", "12"], ["15", "12"], ["12", "12"], ["24"]]
        self.sequence(initial, initial, initial, initial, Screen((SeedStack(310003, 24),)))
        self.hut._deposit(self.card, slots(310003), 12, 12)
        self.task.long_press_drag.assert_called_once()
        self.task.click.assert_not_called()

    def test_partial_quick_add_does_not_retry_on_stale_frame_or_accept_wrong_amount(self):
        stock = SeedStock(slots(), (self.wheat, self.corn))
        partial = Screen((self.corn,))
        wrong = Screen((self.corn, SeedStack(310003, 1)))
        self.sequence(Screen(), partial, Screen(), Screen(), wrong, wrong)
        with self.assertRaises(HomeReadError):
            self.hut.ensure([310007, 310003], exact=True, stock=stock)
        self.task.click.assert_called_once_with(0.884, 0.896)
        self.task.long_press_drag.assert_not_called()
        self.bar.assert_not_called()

    def test_drag_whole_stacks_in_target_order_without_max_refill_or_sort(self):
        initial = tuple(SeedStack(i, 2) for i in range(310011, 310021))
        left = Screen(initial, (self.card, self.other))
        one = Screen((*initial, self.corn), (self.card,))
        done = Screen((*initial, self.corn, self.wheat))
        self.sequence(left, left, left, one, one, one, one, done, done, done)
        stock = SeedStock(slots(*initial), (self.wheat, self.corn, self.pie))
        result = self.hut.ensure([*stock.stored, 310007, 310003], stock=stock)
        self.assertEqual(result.slots, done.stored)
        self.assertEqual(result.bag, (self.pie,))
        self.task.click.assert_not_called()
        self.assertEqual(
            self.task.long_press_drag.call_args_list,
            [
                call((512 / 1920, 953 / 1080), (1192 / 1920, 612 / 1080)),
                call((356 / 1920, 953 / 1080), (1348 / 1920, 612 / 1080)),
            ],
        )
        self.assertEqual(self.bar.call_count, 2)
        self.inventory.scan.assert_not_called()
        self.task.scroll_relative.assert_not_called()

    def test_deposit_chain_chooses_reverse_append_to_save_a_swap_and_relocates(self):
        a, b = SeedStack(310011, 1), SeedStack(310012, 2)
        stock = SeedStock(slots(a, b), (self.wheat, self.corn, self.pie))
        # AB + XY -> YXAB. 先追加 YX 只需两个互换；追加 XY 则需要三个。
        left = Screen((a, b), (self.other, self.card))
        moved = hut.SeedCard(310003, 300)
        one = Screen((a, b, self.corn), (moved,))
        both = Screen((*one.stored, self.wheat))
        swapped = Screen((self.corn, b, a, self.wheat))
        done = Screen((self.corn, self.wheat, a, b))
        stale = Screen(one.stored, left.cards)
        self.sequence(
            left, left, left, stale, stale, stale, one, one, one, one, both, both, both, swapped, swapped, done, done
        )
        result = self.hut.ensure([310007, 310003], stock=stock)
        self.assertEqual(result.slots, slots(*done.stored))
        self.assertEqual(result.bag, (self.pie,))
        self.assertEqual(self.task.long_press_drag.call_count, 4)
        self.assertEqual(self.task.long_press_drag.call_args_list[1].args[0], (300 / 1920, 953 / 1080))
        self.task.click.assert_not_called()

    def test_full_quick_add_retries_only_while_no_quantity_changed(self):
        rest = tuple(SeedStack(i, 2) for i in range(310011, 310021))
        initial = (self.wheat, self.corn, *rest)
        stock = SeedStock(initial, (self.wheat, self.corn, self.pie))
        partial = (SeedStack(310003, 24), self.corn, *rest)
        done = (partial[0], SeedStack(310007, 20), *rest)
        self.sequence(
            Screen(initial, enabled=False),
            Screen(initial),
            None,
            Screen(initial),
            Screen(initial),
            Screen(initial),
            Screen(partial),
            Screen(partial),
            Screen(done),
            Screen(done),
            Screen(done),
        )
        self.assertEqual(self.hut.ensure([310003, 310007], stock=stock).slots, done)
        self.assertEqual(self.task.click.call_args_list, [call(0.884, 0.896)] * 3)
        self.bar.assert_not_called()
        self.task.scroll_relative.assert_not_called()
        self.task.long_press_drag.assert_not_called()

    def test_quick_add_verifies_and_corrects_the_games_insertion_order(self):
        rest = tuple(SeedStack(i, 1) for i in range(310011, 310021))
        stock = SeedStock(slots(*rest), (self.wheat, self.corn))
        added = Screen((*rest, self.corn, self.wheat))
        done = Screen((*rest, self.wheat, self.corn))
        self.sequence(Screen(rest), added, added, added, done, done)
        result = self.hut.ensure([*stock.stored, 310003, 310007], exact=True, stock=stock)
        self.assertEqual(result, SeedStock(done.stored, ()))
        self.task.click.assert_called_once_with(0.884, 0.896)
        self.task.long_press_drag.assert_called_once()
        self.bar.assert_not_called()
        self.task.scroll_relative.assert_not_called()

    def test_reversed_full_hut_drags_across_rows_without_moving_stacks_to_the_bag(self):
        stacks = [SeedStack(310001 + i, i + 1) for i in range(SLOT_COUNT)]
        stock = SeedStock(tuple(stacks), (self.pie,), {400101: 17})
        target = stock.stored[::-1]
        screens = [Screen(tuple(stacks))] * 2
        for i in range(SLOT_COUNT // 2):
            stacks[i], stacks[-1 - i] = stacks[-1 - i], stacks[i]
            screens.extend([Screen(tuple(stacks))] * 2)
        self.sequence(*screens)
        result = self.hut.ensure(target, exact=True, stock=stock)
        self.assertEqual(result, SeedStock(stock.slots[::-1], stock.bag, stock.products))
        self.assertEqual(self.task.long_press_drag.call_count, 6)
        self.assertEqual(
            self.task.long_press_drag.call_args_list[0], call((1348 / 1920, 612 / 1080), (568 / 1920, 451 / 1080))
        )
        self.ocr.assert_not_called()
        self.inventory.scan.assert_not_called()
        self.bar.assert_not_called()
        self.task.click.assert_not_called()
        self.assertIs(self.hut.ensure(target, exact=True, stock=result), result)
        self.task.loop.assert_called_once()

    def test_reorder_retries_swallowed_drags_and_relocates_after_insertion(self):
        initial = Screen((self.pie, self.corn, self.wheat))
        shifted = Screen((self.wheat, self.pie, self.corn))
        done = Screen((self.wheat, self.corn, self.pie))
        self.sequence(
            *([initial] * 6),
            initial,  # 拖动已发出，但画面尚未变化。
            None,
            "loading",
            "other",
            Screen((self.wheat, self.wheat, self.corn)),
            shifted,
            shifted,
            done,
            done,
        )
        stock = SeedStock(slots(*initial.stored), ())
        result = self.hut.ensure([310003, 310007, 311909], exact=True, stock=stock)
        self.assertEqual(result.slots, slots(*done.stored))
        third = (880 / 1920, 451 / 1080)
        self.assertEqual(
            self.task.long_press_drag.call_args_list,
            [call(third, (568 / 1920, 451 / 1080))] * 3 + [call(third, (724 / 1920, 451 / 1080))],
        )

    def test_reorder_requires_the_right_stacks_and_a_confirmed_result(self):
        initial = Screen((self.corn, self.wheat))
        stock = SeedStock(slots(*initial.stored), ())
        wrong = Screen((self.pie, self.wheat))
        done = Screen((self.wheat, self.corn))
        self.sequence(None, "loading", "other", wrong, wrong, initial, "other", done, done)
        self.assertEqual(self.hut.ensure([310003, 310007], stock=stock).slots, slots(*done.stored))
        self.task.long_press_drag.assert_not_called()
        self.sequence(initial, initial, None, wrong, wrong, "other", done)
        with self.assertRaises(HomeReadError):
            self.hut.ensure([310003, 310007], stock=stock)
        self.task.long_press_drag.assert_called_once()
        self.task.click.assert_not_called()

    def test_deposit_merge_tolerates_planting_drift_swallowed_retry_and_harvest_residual(self):
        # 拖前种植消耗 2 颗且背包收获 +2；首拖被吞后继续波动，重拖以新基线为准；
        # 拖入后上方被种掉 2 颗（不等于严格和），下方横栏因实时收获仍残留 2 颗（未消失）。
        before_drag = Screen(
            (SeedStack(310003, 10),),
            (self.card,),
            card_counts={310003: 14},
        )
        drifted = Screen(
            (SeedStack(310003, 9),),
            (self.card,),
            card_counts={310003: 15},
        )
        merged = Screen(
            (SeedStack(310003, 22),),
            (self.card,),
            card_counts={310003: 2},
        )
        self.sequence(before_drag, drifted, drifted, merged)
        current, count = self.hut._deposit(self.card, slots(310003), 12, 12)
        self.assertEqual(current, slots(310003))
        self.assertEqual(count, 22)
        self.assertEqual(self.task.long_press_drag.call_count, 2)
        self.task.click.assert_not_called()

    def test_deposit_retargets_after_another_seed_takes_the_empty_slot(self):
        # 310007 已入仓，拖入 310006 期间 310037 占用了第九格（#464）。
        prior = (310036, 311910, 311909, 310017, 310016, 310002, 310001, 310007)
        card = hut.SeedCard(310006, 1138)
        initial = Screen(tuple(SeedStack(k, 1) for k in prior), (card,), card_counts={310006: 257})
        extra = Screen((*initial.stored, SeedStack(310037, 1)), (card,), card_counts={310006: 257})
        stale = Screen((*extra.stored, SeedStack(310006, 257)), (card,), card_counts={310006: 257})
        done = Screen(stale.stored)
        self.sequence(initial, extra, extra, extra, extra, stale, stale, stale, done)
        current, count = self.hut._deposit(card, slots(*prior), 0, 257)
        self.assertEqual(current, slots(*prior, 310037, 310006))
        self.assertEqual(count, 257)
        start = (1138 / 1920, 953 / 1080)
        retry = call(start, (1036 / 1920, 612 / 1080))
        self.assertEqual(
            self.task.long_press_drag.call_args_list, [call(start, (880 / 1920, 612 / 1080)), retry, retry]
        )
        self.task.click.assert_not_called()

    def test_adjust_daily_cleans_up_unplanned_seeds_arriving_before_drag_and_on_confirmation(self):
        self.inventory.scan.return_value = {310006: 257, 310007: 10, 310011: 3}
        self.hut.read_slots = Mock(return_value=slots(self.wheat))
        corn = SeedStack(310006, 257)
        cards = (hut.SeedCard(310006, 356), self.other)
        ready = Screen((self.wheat,), cards, card_counts={310006: 257})
        extra = Screen((self.wheat, self.pie), cards, card_counts={310006: 257})
        one = Screen((*extra.stored, corn), (self.other,))
        both = Screen((*one.stored, self.corn, SeedStack(310037, 1)))
        one_left = Screen(both.stored[:-1])
        done = Screen((self.wheat, corn, self.corn))
        self.sequence(ready, ready, extra, extra, one, one, one, one, both, both, one_left, one_left, done, done, done)
        self.hut.adjust_daily({WHEAT: 1, CORN: 1})
        self.inventory.scan.assert_called_once()
        self.hut.read_slots.assert_called_once()
        self.assertEqual(
            self.task.long_press_drag.call_args_list,
            [
                call((356 / 1920, 953 / 1080), (880 / 1920, 451 / 1080)),
                call((512 / 1920, 953 / 1080), (1036 / 1920, 451 / 1080)),
            ],
        )
        self.assertEqual(self.task.click.call_args_list, [call(1145 / 1920, 413 / 1080), call(677 / 1920, 413 / 1080)])

    def test_deposit_frees_last_slot_and_relocates_card_after_unplanned_arrival(self):
        prior = tuple(SeedStack(i, 2) for i in range(310011, 310022))
        stock = SeedStock(slots(*prior), (self.wheat, self.corn))
        ready = Screen(prior, (self.card,))
        full = Screen((*prior, self.pie), (self.card,))
        freed = Screen(prior, (hut.SeedCard(310003, 512),))
        done = Screen((*prior, self.wheat))
        self.sequence(ready, ready, full, full, full, freed, freed, done, done, done)
        result = self.hut.ensure([*stock.stored, 310003], exact=True, stock=stock)
        self.assertEqual(result.slots, done.stored)
        self.task.click.assert_called_once_with(1301 / 1920, 574 / 1080)
        self.task.long_press_drag.assert_called_once_with((512 / 1920, 953 / 1080), (1348 / 1920, 612 / 1080))

    def test_delayed_deposit_can_fill_last_slot_as_soon_as_it_is_freed(self):
        prior = tuple(SeedStack(i, 2) for i in range(310011, 310022))
        stock = SeedStock(slots(*prior), (self.wheat, self.corn))
        ready = Screen(prior, (self.card,))
        full = Screen((*prior, self.pie), (self.card,))
        done = Screen((*prior, self.wheat))
        # 腾位点击连续被吞，最后减号生效与先前拖拽的结果在同一帧可见。
        self.sequence(ready, ready, ready, full, full, full, full, full, full, done, done, done)
        result = self.hut.ensure([*stock.stored, 310003], exact=True, stock=stock)
        self.assertEqual(result.slots, done.stored)
        self.task.long_press_drag.assert_called_once()
        self.assertEqual(self.task.click.call_args_list, [call(1301 / 1920, 574 / 1080)] * 3)

    def test_next_deposit_already_in_storage_requires_its_own_count(self):
        stock = SeedStock(slots(), (self.wheat, self.corn, self.pie))
        ready = Screen(cards=(self.card, self.other))
        for amount in (1, self.corn.count):
            with self.subTest(amount=amount):
                self.task.reset_mock()
                end = Screen((self.wheat, SeedStack(310007, amount)), (hut.SeedCard(311909, 356),), end=True)
                self.sequence(ready, ready, ready, end, end, end, end, end)
                if amount == 1:
                    with self.assertRaises(HomeReadError):
                        self.hut.ensure([310003, 310007], exact=True, stock=stock)
                else:
                    result = self.hut.ensure([310003, 310007], exact=True, stock=stock)
                    self.assertEqual(result, SeedStock(slots(self.wheat, self.corn), (self.pie,)))
                self.task.long_press_drag.assert_called_once()
                self.task.click.assert_not_called()
                self.task.scroll_relative.assert_not_called()

    def test_empty_bar_with_unreadable_count_rechecks_without_another_drag(self):
        stock = SeedStock(slots(), (self.wheat, self.corn, self.pie))
        ready = Screen(cards=(self.card, self.other))
        done = Screen((self.wheat, self.corn))
        self.ocr.side_effect = [["12"], ["12"], [""], ["10"]]
        self.sequence(ready, ready, ready, done, done, done, done, done, done)
        result = self.hut.ensure([310003, 310007], exact=True, stock=stock)
        self.assertEqual(result, SeedStock(slots(*done.stored), (self.pie,)))
        self.task.long_press_drag.assert_called_once()
        self.task.click.assert_not_called()
        self.task.scroll_relative.assert_not_called()

    def test_cleanup_rechecks_a_slot_reoccupied_by_another_unplanned_seed(self):
        stock = SeedStock(slots(), (self.wheat, SeedStack(310011, 2)))
        ready = Screen(cards=(self.card,))
        added = Screen((self.wheat, self.corn))
        replaced = Screen((self.wheat, self.pie))
        done = Screen((self.wheat,))
        self.sequence(ready, ready, ready, added, added, replaced, None, "other", replaced, replaced, done, done, done)
        result = self.hut.ensure([310003], exact=True, stock=stock)
        self.assertEqual(result.slots, slots(self.wheat))
        self.assertEqual(self.task.click.call_args_list, [call(677 / 1920, 413 / 1080)] * 2)
        self.task.long_press_drag.assert_called_once()

    def test_reappearing_target_stack_uses_its_new_count(self):
        stock = SeedStock(slots(SeedStack(310011, 2)), (self.wheat, self.corn, self.pie))
        ready = Screen((SeedStack(310011, 2),), (self.card,))
        one = Screen((self.wheat,), (self.other,))
        both = Screen((self.wheat, self.corn, SeedStack(310011, 1)))
        self.sequence(ready, ready, ready, one, one, one, one, both, both, both)
        result = self.hut.ensure([310003, 310007, 310011], exact=True, stock=stock)
        self.assertEqual(result.slots, slots(*both.stored))
        self.assertEqual(self.task.long_press_drag.call_count, 2)
        self.task.click.assert_not_called()

    def test_another_seed_is_not_evidence_of_a_successful_deposit(self):
        initial = Screen(cards=(self.card,))
        missing = Screen((self.pie,))
        self.sequence(initial, missing, None, "other", missing, missing, missing)
        with self.assertRaisesRegex(HomeReadError, "Could not deposit seed 310003"):
            self.hut._deposit(self.card, slots(), 0, 12)
        self.task.long_press_drag.assert_called_once()
        self.task.click.assert_not_called()

    def test_deposit_and_find_cards_continue_when_harvest_keeps_deposited_card_in_bar(self):
        # 存入玉米后，玉米因实时收获仍留在下方横栏（数量由 10 降至 1），且上方已种掉 1 颗；
        # _deposit 与 _find_cards 不得因玉米未从横栏消失而卡死，应继续存入金麦。
        a = SeedStack(310011, 5)
        stock = SeedStock(slots(a), (self.wheat, self.corn, self.pie))
        left = Screen((a,), (self.other, self.card), card_counts={310007: 10, 310003: 12})
        after_corn = Screen(
            (a, SeedStack(310007, 9)),
            (self.other, self.card),
            card_counts={310007: 1, 310003: 13},
        )
        after_both = Screen(
            (a, SeedStack(310007, 9), SeedStack(310003, 12)),
            (self.other, self.card),
            card_counts={310007: 1, 310003: 1},
        )
        self.sequence(
            left,
            left,
            left,
            after_corn,
            after_corn,
            after_corn,
            after_corn,
            after_both,
            after_both,
            after_both,
        )
        result = self.hut.ensure([310011, 310007, 310003], stock=stock)
        self.assertEqual(
            result.slots,
            slots(a, SeedStack(310007, 9), SeedStack(310003, 12)),
        )
        self.assertEqual(self.task.long_press_drag.call_count, 2)
        self.task.click.assert_not_called()

    def test_deposit_small_stack_confirmed_when_harvest_refills_same_bar_count(self):
        # 1 颗新种拖入后，实时收获立即把横栏补回 1 颗（横栏既未消失也未减少）；
        # 上方槽位稳定确认入仓，不重复拖动并正常完成。
        initial = Screen(cards=(self.card,), card_counts={310003: 1})
        after = Screen((SeedStack(310003, 1),), (self.card,), card_counts={310003: 1})
        self.sequence(initial, after, after, after, after)
        current, count = self.hut._deposit(self.card, slots(), 0, 1)
        self.assertEqual(current, slots(310003))
        self.assertEqual(count, 1)
        self.task.long_press_drag.assert_called_once()

    def test_deposit_small_stack_confirmed_when_planting_cancels_top_gain(self):
        # 小堆合并或新入仓时增量恰好被实时播种抵消，下方横栏稳定消失且差额在种植容差内。
        before_merge = Screen((SeedStack(310003, 100),), (self.card,), card_counts={310003: 2})
        cancelled_merge = Screen((SeedStack(310003, 100),))
        self.sequence(before_merge, cancelled_merge, cancelled_merge, cancelled_merge)
        current, count = self.hut._deposit(self.card, slots(310003), 100, 2)
        self.assertEqual(current, slots(310003))
        self.assertEqual(count, 100)
        self.task.long_press_drag.assert_called_once()

        self.task.long_press_drag.reset_mock()
        before_new = Screen(cards=(self.card,), card_counts={310003: 2})
        depleted_new = Screen()
        self.sequence(before_new, depleted_new, depleted_new, depleted_new)
        current, count = self.hut._deposit(self.card, slots(), 0, 2)
        self.assertEqual(current, slots())
        self.assertIsNone(count)
        self.task.long_press_drag.assert_called_once()

    def test_deposit_rejects_large_stack_vanishing_from_bar_without_top_increase(self):
        # 不能将下方栏种子消失当作唯一判据：大堆消失但上方数量未增加时必须报错。
        initial = Screen((SeedStack(310003, 100),), (self.card,), card_counts={310003: 50})
        unchanged_top = Screen((SeedStack(310003, 100),))
        self.sequence(initial, unchanged_top, unchanged_top, unchanged_top, unchanged_top)
        with self.assertRaises(HomeReadError):
            self.hut._deposit(self.card, slots(310003), 100, 50)
        self.task.long_press_drag.assert_called_once()

    def test_deposit_relocates_when_earlier_or_existing_slot_depleted_before_drag(self):
        # 1. 前槽耗尽导致首个空位前移，拖入新种时自动瞄准新的首个空位。
        initial = Screen((self.corn,), (self.card,))
        after = Screen((self.corn, SeedStack(310003, 11)))
        self.sequence(initial, after)
        current, count = self.hut._deposit(self.card, slots(311909, 310007), 0, 12)
        self.assertEqual(current, slots(310007, 310003))
        self.assertEqual(count, 11)
        self.task.long_press_drag.assert_called_once_with((356 / 1920, 953 / 1080), (724 / 1920, 451 / 1080))

        # 2. 原先准备合并的槽位在拖前被种空，自动转为向首个空位拖入。
        self.task.long_press_drag.reset_mock()
        empty_before = Screen((self.corn,), (self.card,))
        inserted = Screen((self.corn, SeedStack(310003, 12)))
        self.sequence(empty_before, inserted)
        current, count = self.hut._deposit(self.card, slots(310003, 310007), 2, 12)
        self.assertEqual(current, slots(310007, 310003))
        self.assertEqual(count, 12)
        self.task.long_press_drag.assert_called_once_with((356 / 1920, 953 / 1080), (724 / 1920, 451 / 1080))

    def test_full_refill_already_merged_while_other_seeds_keep_button_enabled(self):
        rest = tuple(SeedStack(k, 2) for k in range(310011, 310022))
        stock = SeedStock((*rest, SeedStack(310006, 1)), (SeedStack(310006, 1071), self.corn))
        done = Screen((*rest, SeedStack(310006, 1072)), (self.other,), end=True)
        self.sequence(done, done, done, done, done)
        result = self.hut.ensure(stock.stored, exact=True, stock=stock)
        self.assertEqual(result, SeedStock(done.stored, (self.corn,)))
        self.task.click.assert_not_called()
        self.task.long_press_drag.assert_not_called()

    def test_refill_checks_remaining_cards_when_only_one_target_arrived_early(self):
        stock = SeedStock(slots(self.wheat, self.corn), (self.wheat, self.corn))
        arrived = Screen((SeedStack(310003, 24), self.corn), (self.other,), end=True)
        done = Screen((SeedStack(310003, 24), SeedStack(310007, 20)), enabled=False)
        self.sequence(arrived, arrived, arrived, arrived, done, done, done, done, done)
        result = self.hut.ensure(stock.stored, exact=True, stock=stock)
        self.assertEqual(result, SeedStock(slots(*done.stored), ()))
        self.task.click.assert_not_called()
        self.task.long_press_drag.assert_called_once_with((512 / 1920, 953 / 1080), (724 / 1920, 451 / 1080))

    def test_refill_tolerates_planting_before_swallowed_click_and_harvest_drift(self):
        rest = tuple(SeedStack(i, 5) for i in range(310011, 310021))
        stock = SeedStock((self.wheat, self.corn, *rest), (self.wheat, self.corn, self.pie))
        # 点击前种植消耗 2 颗；第一次点击被吞且又种掉 1 颗；第二次点击成功后有种植 -2 和收获 +3。
        pre = Screen((SeedStack(310003, 10), self.corn, *rest))
        swallowed = Screen((SeedStack(310003, 9), self.corn, *rest))
        done = Screen((SeedStack(310003, 19), SeedStack(310007, 23), *rest))
        self.sequence(pre, swallowed, swallowed, done, done, done)
        result = self.hut.ensure([310003, 310007], stock=stock)
        self.assertEqual(result.slots, done.stored)
        self.assertEqual(self.task.click.call_args_list, [call(0.884, 0.896)] * 2)

    def test_refill_confirms_small_stack_masked_by_planting_via_other_stack_or_disabled_button(self):
        # 1. 多堆一键添加中，大堆确认入仓，小堆增量被实时播种抵消，即使按钮因收获保持亮起也能确认。
        pre = Screen((SeedStack(310003, 100), SeedStack(311909, 50)))
        done = Screen((SeedStack(310003, 111), SeedStack(311909, 50)), enabled=True)
        self.sequence(pre, done, done, done)
        current, counts = self.hut._refill(
            slots(310003, 311909),
            {310003: 100, 311909: 50},
            {310003: 12, 311909: 1},
            require_full=False,
        )
        self.assertEqual(current, slots(310003, 311909))
        self.assertEqual(counts, {310003: 111, 311909: 50})
        self.task.click.assert_called_once_with(0.884, 0.896)

        # 2. 单一小堆增量被播种抵消，按钮置灰并停稳后确认。
        self.task.click.reset_mock()
        pre_one = Screen((SeedStack(311909, 50),), enabled=True)
        done_one = Screen((SeedStack(311909, 50),), enabled=False)
        self.sequence(pre_one, done_one, done_one)
        current, counts = self.hut._refill(
            slots(311909),
            {311909: 50},
            {311909: 1},
            require_full=False,
        )
        self.assertEqual(current, slots(311909))
        self.assertEqual(counts, {311909: 50})
        self.task.click.assert_called_once_with(0.884, 0.896)

    def test_refill_non_full_withdraws_newly_harvested_unwanted_seed(self):
        # 非满仓一键添加期间，实时收获把计划外的派派种子带入空槽，ensure 应主动移出再排序。
        stock = SeedStock(slots(), (self.wheat, self.corn))
        surprise = Screen((self.wheat, self.corn, self.pie))
        cleaned = Screen((self.wheat, self.corn))
        self.sequence(Screen(), surprise, surprise, cleaned, cleaned, cleaned)
        result = self.hut.ensure([310003, 310007], exact=True, stock=stock)
        self.assertEqual(result.slots, slots(self.wheat, self.corn))
        self.assertEqual(
            self.task.click.call_args_list,
            [call(0.884, 0.896), call(833 / 1920, 413 / 1080)],
        )

    def test_refill_rechecks_after_unplanned_arrivals_before_and_between_clicks(self):
        stock = SeedStock(slots(self.wheat), (self.wheat,))
        extra = Screen((self.wheat, self.pie))
        more = Screen((*extra.stored, self.corn))
        merged = SeedStack(310003, 24)
        added = Screen((merged, self.pie, self.corn))
        one = Screen((merged, self.pie))
        done = Screen((merged,))
        self.sequence(
            extra,
            None,
            "loading",
            extra,
            extra,
            more,
            "other",
            more,
            more,
            more,
            more,
            added,
            added,
            one,
            one,
            done,
            done,
        )
        result = self.hut.ensure([310003], exact=True, stock=stock)
        self.assertEqual(result.slots, slots(merged))
        self.assertEqual(
            self.task.click.call_args_list,
            [call(0.884, 0.896)] * 3 + [call(833 / 1920, 413 / 1080), call(677 / 1920, 413 / 1080)],
        )
        self.task.long_press_drag.assert_not_called()

    def test_refill_falls_back_if_an_arrival_occupies_the_only_free_slot(self):
        prior = tuple(SeedStack(k, 2) for k in range(310011, 310022))
        stock = SeedStock(slots(*prior), (self.wheat,))
        full = Screen((*prior, self.pie), (self.card,))
        ready = Screen(prior, (self.card,))
        done = Screen((*prior, self.wheat))
        self.sequence(full, full, full, full, full, full, ready, ready, done, done, done)
        result = self.hut.ensure([*stock.stored, 310003], exact=True, stock=stock)
        self.assertEqual(result.slots, done.stored)
        self.task.click.assert_called_once_with(1301 / 1920, 574 / 1080)
        self.task.long_press_drag.assert_called_once()

    def test_full_refill_can_confirm_despite_an_unrelated_replacement(self):
        prior = (self.wheat, *(SeedStack(k, 2) for k in range(310011, 310022)))
        done = Screen((SeedStack(310003, 23), *prior[1:-1], self.pie))
        self.sequence(Screen(prior), done)
        current, counts = self.hut._refill(
            tuple(s.item_id for s in prior), {310003: 12}, {310003: 12}, require_full=True
        )
        self.assertEqual(current, tuple(s.item_id for s in done.stored))
        self.assertEqual(counts, {310003: 23})
        self.task.click.assert_called_once_with(0.884, 0.896)

    def test_refill_full_merge_falls_back_to_drag_when_slot_depleted_before_click(self):
        # 满仓合并计划在点击一键添加前因种植空出一格，不能点击一键添加以免带入无关种子，应回退到单堆拖入。
        rest = tuple(SeedStack(i, 2) for i in range(310011, 310021))
        stock = SeedStock((self.wheat, self.corn, *rest), (self.wheat, self.pie))
        depleted = Screen((self.wheat, self.corn, *rest[:-1]), (self.card,))
        merged = Screen((SeedStack(310003, 23), self.corn, *rest[:-1]))
        self.sequence(depleted, depleted, depleted, depleted, depleted, merged, merged, merged)
        result = self.hut.ensure([310003, 310007], stock=stock)
        self.assertEqual(result.slots, slots(*merged.stored))
        self.task.click.assert_not_called()
        self.task.long_press_drag.assert_called_once_with((356 / 1920, 953 / 1080), (568 / 1920, 451 / 1080))

    def test_withdraw_does_not_trust_shifted_slot_and_handles_concurrent_depletion(self):
        # 1. 前槽 pie 耗尽前移后，原 1 号位变成 corn（following），不能把原位消失当作移出成功；
        #    必须重新定位到 0 号位点击减号移出 wheat。
        shifted = Screen((self.wheat, self.corn))
        after = Screen((self.corn,))
        self.sequence(shifted, after, after)
        current = self.hut._withdraw(slots(311909, 310003, 310007), 310003)
        self.assertEqual(current, slots(310007))
        self.task.click.assert_called_once_with(521 / 1920, 413 / 1080)

        # 2. 移出 wheat 的同时后槽 corn 也因实时播种耗尽，连续稳定帧确认后正常返回。
        self.task.click.reset_mock()
        before = Screen((self.wheat, self.corn, self.pie))
        both_gone = Screen((self.pie,))
        self.sequence(before, both_gone, both_gone)
        current = self.hut._withdraw(slots(310003, 310007, 311909), 310003)
        self.assertEqual(current, slots(311909))
        self.task.click.assert_called_once_with(521 / 1920, 413 / 1080)

    def test_withdraw_handles_arrivals_before_and_after_the_click(self):
        initial = Screen((self.wheat, self.corn))
        shifted = Screen((self.corn, self.pie))
        done = Screen((self.pie, SeedStack(310037, 1)))
        self.sequence(initial, shifted, "other", shifted, shifted, shifted, shifted, done, done)
        current = self.hut._withdraw(slots(310003, 310007), 310007)
        self.assertEqual(current, slots(311909, 310037))
        self.assertEqual(
            self.task.click.call_args_list, [call(677 / 1920, 413 / 1080)] + [call(521 / 1920, 413 / 1080)] * 2
        )
        self.task.click.reset_mock()
        self.sequence(done, done)
        self.assertEqual(self.hut._withdraw(slots(310007, 311909), 310007), current)
        self.task.click.assert_not_called()

    def test_withdraw_closes_shortage_popup_then_rechecks_storage(self):
        # 点击减号后游戏弹出「种子数量不足」，挡住仓库。
        before = Screen((self.wheat, self.corn))
        for after, clicks in ((Screen((self.wheat,)), 1), (before, 2)):
            with self.subTest(still_stored=clicks == 2):
                self.task.click.reset_mock()
                self.sequence(before, "popup", None, after, after, Screen((self.wheat,)))
                self.assertEqual(self.hut._withdraw(slots(310003, 310007), 310007), slots(310003))
                minus = call(677 / 1920, 413 / 1080)
                self.assertEqual(self.task.click.call_args_list[:2], [minus, call(self.close)])
                self.assertEqual(self.task.click.call_args_list.count(call(self.close)), 1)

    def test_storage_popup_close_ignores_page_corner_and_repeated_popup_times_out(self):
        self.close.y = 60
        self.sequence("popup", "popup")
        with self.assertRaises(HomeReadError):
            self.hut._withdraw(slots(310003), 310003)
        self.task.click.assert_not_called()
        self.close.y = 565
        self.sequence(*(["popup"] * 6))
        with self.assertRaisesRegex(HomeReadError, "Could not withdraw seed 310003"):
            self.hut._withdraw(slots(310003), 310003)
        # 帧间隔 0.4 秒，关闭动画期间不重复点击。
        self.assertEqual(self.task.click.call_args_list, [call(self.close)] * 3)

    def test_withdraw_rejects_reordered_known_stacks_even_with_an_arrival(self):
        wrong = Screen((self.corn, self.wheat, self.pie))
        self.sequence(wrong, wrong, None, "loading", wrong, wrong)
        with self.assertRaises(HomeReadError):
            self.hut._withdraw(slots(310003, 310007), 310003)
        self.task.click.assert_not_called()

    def test_sort_only_removes_a_stable_new_seed_then_rechecks_the_order(self):
        stock = SeedStock(slots(self.corn, self.wheat), ())
        extra = Screen((self.corn, self.wheat, self.pie))
        cleaned = Screen((self.corn, self.wheat))
        done = Screen((self.wheat, self.corn))
        self.sequence(extra, "loading", extra, extra, extra, extra, cleaned, cleaned, done, done)
        result = self.hut.ensure([310003, 310007], exact=True, stock=stock)
        self.assertEqual(result.slots, slots(*done.stored))
        self.assertEqual(self.task.click.call_args_list, [call(833 / 1920, 413 / 1080)] * 2)
        self.task.long_press_drag.assert_called_once_with((724 / 1920, 451 / 1080), (568 / 1920, 451 / 1080))

    def test_intermediate_swap_preserves_new_seed_until_final_cleanup(self):
        initial = Screen((self.pie, self.wheat, self.corn, SeedStack(310011, 4)))
        stock = SeedStock(slots(*initial.stored), ())
        extra = SeedStack(310037, 1)
        swapped = Screen((initial.stored[-1], self.wheat, self.corn, self.pie, extra))
        one = Screen(swapped.stored[:-1])
        done = Screen(one.stored[:-1])
        self.sequence(initial, initial, swapped, swapped, swapped, one, one, done, done, done)
        result = self.hut.ensure([310011, 310003, 310007], exact=True, stock=stock)
        self.assertEqual(result.slots, slots(*done.stored))
        self.assertEqual(self.task.click.call_args_list, [call(1145 / 1920, 413 / 1080), call(989 / 1920, 413 / 1080)])
        self.task.long_press_drag.assert_called_once()

    def test_order_slots_adapts_when_stack_depletes_during_reordering(self):
        # 排序期间玉米耗尽消失，稳定确认后按剩余种子的相对顺序完成排序并返回准确快照。
        stock = SeedStock(slots(self.pie, self.corn, self.wheat), ())
        depleted = Screen((self.pie, self.wheat))
        done = Screen((self.wheat, self.pie))
        self.sequence(depleted, depleted, done, done)
        result = self.hut.ensure([310003, 310007, 311909], exact=True, stock=stock)
        self.assertEqual(result.slots, slots(self.wheat, self.pie))
        self.task.long_press_drag.assert_called_once_with((724 / 1920, 451 / 1080), (568 / 1920, 451 / 1080))

    def test_large_stale_bar_waits_for_bar_drop_and_fallback_reverse_scans_left(self):
        # 1. 大堆拖入后若横栏延迟刷新，即使持续超过 1.2s 也不提前结束，等横栏真正回落或消失。
        initial = Screen((SeedStack(310003, 100),), (self.card,), card_counts={310003: 50})
        stale = Screen((SeedStack(310003, 150),), (self.card,), card_counts={310003: 50})
        updated = Screen((SeedStack(310003, 149),), (self.card,), card_counts={310003: 2})
        self.sequence(initial, stale, stale, stale, stale, updated)
        current, count = self.hut._deposit(self.card, slots(310003), 100, 50)
        self.assertEqual(current, slots(310003))
        self.assertEqual(count, 149)
        self.task.long_press_drag.assert_called_once()

        # 2. 满仓一键添加回退到拖入时，若目标卡位于此前已滚过的左侧，触右端后折返向左找到。
        right_end = Screen(cards=(self.other,), end=True)
        left = Screen(cards=(self.card,))
        self.sequence(right_end, right_end, left, left)
        found = list(self.hut._find_cards((310003,), list(slots()), slots(310003), allow_reverse=True))
        self.assertEqual(found, [self.card])
        self.assertEqual(self.task.scroll_relative.call_args_list, [call(512 / 1920, 953 / 1080, 30)])
