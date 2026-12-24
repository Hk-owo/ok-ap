"""Build assets/data/home_planner* from live recipes, never from an earlier catalog.

All columns model one run (equipment columns are attempts, not guaranteed drops).
Variant inputs preserve slot order. CSR coalesces repeated slots. Mode axes are
kiln=False/True, target=False/True and instance counts 1/2/3 respectively.
"""

import hashlib
import json
import sys
from collections import Counter
from dataclasses import dataclass
from functools import cache
from math import ceil, gcd
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.home_buildings import HomeBuilding
from src.data.home_forging import EQUIPMENT_TARGETS_BY_ID
from src.data.home_orders import BACKPACK_ITEMS, FOOD_PRIORITIES, ITEM_RECIPES, PARTICLE_IDS, TERMINAL_RECIPES
from src.home import planner
from src.home.optimization.presolve import ASSETS, SCHEMA, fingerprint, source_hash


@dataclass(frozen=True)
class Variant:
    item: int
    recipe: int
    inputs: tuple[tuple[int, int], ...]
    buildings: tuple[HomeBuilding, ...]
    seconds: int


def offsets(groups):
    return np.cumsum([0, *(len(g) for g in groups)], dtype=np.int32)


def expand(ids, arrays):
    foods = []
    mills = []
    groups = {}
    for key in ids:
        variants = []
        choices = []
        mill_index = -1
        if recipe := TERMINAL_RECIPES.get(key):
            if any(p.count != 1 for p in recipe.products):
                raise ValueError(f"Expected unit yield for {key}")
            mill = planner._find_mill_input(key)
            if mill:
                mill_index = ITEM_RECIPES[key].ingredients[0].options.index(mill)
            slots = [s.options for s in recipe.ingredients if s.affects_quality]
            rows = planner._expand_food(key)
            choices = [tuple(s.index(o) for s, o in zip(slots, row, strict=True)) for row in rows]
            for inputs in planner._expand_variants(recipe, mill, rows, None):
                variants.append(Variant(key, recipe.recipe_id, inputs, recipe.buildings, recipe.seconds))
        elif key in EQUIPMENT_TARGETS_BY_ID:
            for candidate in EQUIPMENT_TARGETS_BY_ID[key].candidates:
                forge = candidate.recipe
                for inputs in planner._forge_parts(forge):
                    variants.append(Variant(key, forge.recipe_id, inputs, forge.buildings, forge.seconds))
        foods.append(choices)
        mills.append(mill_index)
        groups[key] = variants

    width = [len(g[0]) if g else 0 for g in foods]
    rows = [row for g in foods for row in g]
    options = np.zeros((len(rows), max(width)), dtype=np.int16)
    for i, row in enumerate(rows):
        options[i, : len(row)] = row
    arrays.update(
        food_ptr=offsets(foods),
        food_width=np.array(width, np.int16),
        food_options=options,
        mill_option=np.array(mills, np.int16),
        variant_ptr=offsets(groups.values()),
    )
    return groups


def matrix(variants, index, buildings, arrays):
    inputs = [v.inputs for v in variants]
    entries = []
    for col, v in enumerate(variants):
        net = Counter({v.item: 1})
        for k, n in v.inputs:
            net[k] -= n
        entries.extend((index[k], col, n) for k, n in net.items() if n)
    rows, cols, vals = np.array(sorted(entries), np.int32).T
    ptr = np.cumsum([0, *np.bincount(rows, minlength=len(index))], dtype=np.int32)
    arrays.update(
        rows=rows,
        cols=cols,
        vals=vals,
        indptr=ptr,
        recipe_id=np.array([v.recipe for v in variants], np.int64),
        output_row=np.array([index[v.item] for v in variants], np.int32),
        seconds=np.array([v.seconds for v in variants], np.int32),
        eligible=np.array([[b in v.buildings for b in buildings] for v in variants]),
        input_ptr=offsets(inputs),
        inputs=np.array([pair for g in inputs for pair in g], np.int64),
    )

    # Symmetric Ruiz equilibration on [0 A; A.T 0]. Leave empty rows at unit scale.
    rs = np.ones(len(index))
    cs = np.ones(len(variants))
    for _ in range(64):
        values = abs(vals) * rs[rows] * cs[cols]
        rn = np.zeros_like(rs)
        cn = np.zeros_like(cs)
        np.maximum.at(rn, rows, values)
        np.maximum.at(cn, cols, values)
        rs /= np.sqrt(np.where(rn, rn, 1))
        cs /= np.sqrt(np.where(cn, cn, 1))
    scaled = np.zeros((len(rs), len(cs)))
    scaled[rows, cols] = vals * rs[rows] * cs[cols]
    # Full symmetric eigensolve avoids a power-iteration stopping heuristic.
    norm = np.sqrt(np.linalg.eigvalsh(scaled @ scaled.T)[-1])
    arrays.update(row_scale=rs, col_scale=cs, spectral_norm=norm, eta=0.999 / norm)


def dependencies(groups, index, buildings, arrays):
    n = len(index)
    closure = np.zeros((2, 2, n, n), bool)
    affected = np.zeros((2, len(buildings), n), bool)

    @cache
    def stations(item, allow, root=False):
        used = set()
        for v in groups[item]:
            if not root and not allow and HomeBuilding.ELEMENTAL_KILN in v.buildings:
                continue
            used.update(v.buildings)
            for child, _ in v.inputs:
                used.update(stations(child, allow and item not in EQUIPMENT_TARGETS_BY_ID))
        return frozenset(used)

    for kiln in (False, True):
        for key, i in index.items():
            for target in (False, True):
                reachable = planner._expand_closure(key, kiln, target=target)
                closure[int(kiln), int(target), i, [index[k] for k in reachable]] = True

            for b in stations(key, kiln, True):
                affected[int(kiln), buildings.index(b), i] = True
    arrays.update(
        closure=np.packbits(closure, axis=-1, bitorder="little"),
        item_affected=np.packbits(closure.swapaxes(-1, -2), axis=-1, bitorder="little"),
        building_affected=np.packbits(affected, axis=-1, bitorder="little"),
    )


def pareto(costs):
    """Keep all ties: equal scalar costs need not mean interchangeable inventory."""
    unique, inverse = np.unique(costs, axis=0, return_inverse=True)
    keep = [not np.any(np.all(unique <= c, axis=1) & np.any(unique < c, axis=1)) for c in unique]
    return np.asarray(keep)[inverse.reshape(-1)]


def profiles(groups, variants, index, buildings, arrays):
    """Per run, raw materials on hand, no intermediate inventory or travel.

    A fixed fold stops at the first choice (including particle substitutions).
    CPM uses an ideal parallel lower bound: precedence plus shared building work.
    Model each building family by its upgraded station, with m identical copies.
    """
    n = len(index)
    costs = np.zeros((2, len(variants), 4), np.int64)
    cycles = np.zeros((2, n, 3), np.int64)
    depth = np.zeros((2, n, 3), np.int32)
    weights = np.zeros((2, n, 3, len(buildings)))
    basis = np.zeros((2, len(variants)), bool)
    folds = []
    steps = []

    def options(key, allow):
        choices = groups[key]
        if choices and not allow and HomeBuilding.ELEMENTAL_KILN in choices[0].buildings:
            return ()
        return choices

    @cache
    def fold(v, allow):
        leaves = Counter()
        runs = 1
        for k, count in v.inputs:
            choices = options(k, allow)
            if len(choices) == 1:
                child, size = fold(choices[0], allow)
                runs += count * size
                for leaf, qty in child.items():
                    leaves[leaf] += count * qty
            else:
                leaves[k] += count
        return leaves, runs

    @cache
    def cost(v, allow):
        result = np.array([0, 0, v.seconds, 1], np.int64)
        for k, count in v.inputs:
            if choices := options(k, allow):
                # Componentwise ideal costs are bounds, not a stock allocation.
                result += count * np.min([cost(c, allow) for c in choices], axis=0)
            else:
                grade = BACKPACK_ITEMS[k].grade
                result[0] += count * max(grade - 1, 0) ** 2
                result[1] += count * (k in PARTICLE_IDS)
        return result

    @cache
    def cpm(v, quantity, allow, machines):
        work = Counter()
        duration = 0
        levels = 0
        for k, count in v.inputs:
            if choices := options(k, allow):
                child_time, child_depth, load = min(
                    (cpm(c, quantity * count, allow, machines) for c in choices), key=lambda t: t[:2]
                )
                work.update(load)
                if (child_time, child_depth) > (duration, levels):
                    duration, levels = child_time, child_depth
        # Round shared work up to whole operations (e.g. three mill slots on two mills).
        for station in {b for b, _ in work}:
            quantum = gcd(*(s for b, s in work if b == station))
            total = sum(t for (b, _), t in work.items() if b == station)
            duration = max(duration, quantum * ceil(total / (machines * quantum)))
        work[v.buildings[-1], v.seconds] += v.seconds * quantity
        return duration + v.seconds * ceil(quantity / machines), levels + 1, work

    for mode in range(2):
        for i, v in enumerate(variants):
            allow = bool(mode) and v.item not in EQUIPMENT_TARGETS_BY_ID
            leaves, size = fold(v, allow)
            folds.append(sorted(leaves.items()))
            steps.append(size)
            costs[mode, i] = cost(v, allow)
        for k, choices in groups.items():
            if not choices:
                continue
            row = index[k]
            lo, hi = arrays["variant_ptr"][row : row + 2]
            basis[mode, lo:hi] = pareto(costs[mode, lo:hi])
            allow = bool(mode) and k not in EQUIPMENT_TARGETS_BY_ID
            for j in range(3):
                time, levels, work = min((cpm(v, 1, allow, j + 1) for v in choices), key=lambda t: t[:2])
                cycles[mode, row, j] = time
                depth[mode, row, j] = levels
                for (building, _), seconds in work.items():
                    weights[mode, row, j, buildings.index(building)] += seconds / max(work.total(), 1)

    arrays.update(
        fold_ptr=offsets(folds),
        fold_inputs=np.array([x for g in folds for x in g], np.int64),
        fold_steps=np.array(steps, np.int64).reshape(2, -1),
        costs=costs,
        pareto_ptr=offsets([np.flatnonzero(mask) for mask in basis]),
        pareto_cols=np.nonzero(basis)[1].astype(np.int32),
        cpm_seconds=cycles,
        critical_depth=depth,
        bottleneck_weight=weights,
    )


def main():
    ids = sorted(BACKPACK_ITEMS.keys() | TERMINAL_RECIPES.keys() | EQUIPMENT_TARGETS_BY_ID.keys())
    index = {k: i for i, k in enumerate(ids)}
    arrays = {}
    groups = expand(ids, arrays)
    variants = [v for group in groups.values() for v in group]
    buildings = sorted({b for v in variants for b in v.buildings})
    matrix(variants, index, buildings, arrays)
    dependencies(groups, index, buildings, arrays)
    profiles(groups, variants, index, buildings, arrays)

    folder = ASSETS / "data"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "home_planner.npz"
    np.savez(path, **arrays)
    meta = {
        "schema": SCHEMA,
        "source_sha256": source_hash(),
        "table_sha256": planner._table_hash(),
        "npz_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "item_ids": ids,
        "buildings": buildings,
        "food_priorities": {str(k): v for k, v in FOOD_PRIORITIES.items()},
        "ordinary": len(TERMINAL_RECIPES),
        "equipment": len(EQUIPMENT_TARGETS_BY_ID),
        "variants": len(variants),
        "variant_ranges": {str(k): arrays["variant_ptr"][i : i + 2].tolist() for k, i in index.items() if groups[k]},
        "cost_axes": ["squared_grade_excess", "particles", "work_seconds", "runs"],
        "fold_index": "kiln * variants + column",
        "bit_order": "little",
    }
    meta["metadata_sha256"] = fingerprint(meta)
    path.with_name("home_planner_meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(
        f"{len(TERMINAL_RECIPES)} ordinary, {len(EQUIPMENT_TARGETS_BY_ID)} equipment, "
        f"{len(ids)} x {len(variants)}, nnz={len(arrays['vals'])}, norm={arrays['spectral_norm']:.10g}"
    )


if __name__ == "__main__":
    main()
