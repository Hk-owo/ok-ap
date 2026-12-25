"""Build assets/data/home_planner* from live recipes, never from an earlier catalog.

Only the 7 runtime arrays read by planner/presolve are persisted in compressed
NPZ format. Mode axes are kiln=False/True, target=False/True and instance counts 1/2/3.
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
from src.data.home_orders import BACKPACK_ITEMS, FOOD_PRIORITIES, ITEM_RECIPES, TERMINAL_RECIPES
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
    )
    return groups


def dependencies(index, arrays):
    n = len(index)
    closure = np.zeros((2, 2, n, n), bool)
    for kiln in (False, True):
        for key, i in index.items():
            for target in (False, True):
                reachable = planner._expand_closure(key, kiln, target=target)
                closure[int(kiln), int(target), i, [index[k] for k in reachable]] = True
    arrays.update(closure=np.packbits(closure, axis=-1, bitorder="little"))


def profiles(groups, index, buildings, arrays):
    """Per run, raw materials on hand, no intermediate inventory or travel.

    CPM uses an ideal parallel lower bound: precedence plus shared building work.
    Model each building family by its upgraded station, with m identical copies.
    """
    n = len(index)
    depth = np.zeros((2, n, 3), np.int32)
    weights = np.zeros((2, n, 3, len(buildings)))

    def options(key, allow):
        choices = groups[key]
        if choices and not allow and HomeBuilding.ELEMENTAL_KILN in choices[0].buildings:
            return ()
        return choices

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
        for k, choices in groups.items():
            if not choices:
                continue
            row = index[k]
            allow = bool(mode) and k not in EQUIPMENT_TARGETS_BY_ID
            for j in range(3):
                _, levels, work = min((cpm(v, 1, allow, j + 1) for v in choices), key=lambda t: t[:2])
                depth[mode, row, j] = levels
                for (building, _), seconds in work.items():
                    weights[mode, row, j, buildings.index(building)] += seconds / max(work.total(), 1)

    arrays.update(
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
    dependencies(index, arrays)
    profiles(groups, index, buildings, arrays)

    folder = ASSETS / "data"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "home_planner.npz"
    np.savez_compressed(path, **arrays)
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
        "bit_order": "little",
    }
    meta["metadata_sha256"] = fingerprint(meta)
    path.with_name("home_planner_meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(
        f"{len(TERMINAL_RECIPES)} ordinary, {len(EQUIPMENT_TARGETS_BY_ID)} equipment, "
        f"{len(ids)} x {len(variants)}, size={path.stat().st_size}B"
    )


if __name__ == "__main__":
    main()
