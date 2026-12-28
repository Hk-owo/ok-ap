"""Translate ledger requests into production and selection problems."""

import logging
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import cache
from graphlib import TopologicalSorter
from itertools import groupby, pairwise, product
from math import ceil

from src.data.home_buildings import HomeBuilding
from src.data.home_forging import EQUIPMENT_TARGETS_BY_ID
from src.data.home_orders import (
    BACKPACK_ITEMS,
    FOOD_PRIORITIES,
    ITEM_RECIPES,
    TERMINAL_RECIPES,
    output_ids,
)
from src.data.home_recipes import ForgingRecipe, HomeRecipe
from src.home import optimization as opt
from src.home.optimization.presolve import fingerprint
from src.home.terminal import (
    CONSUMERS,
    MAX_EQUIP_QUANTITY,
    MAX_QUANTITY,
    VirtualRecipe,
    allocate_batches,
    available_stock,
    batch_outputs,
    remaining_inputs,
    request_row,
)

FORGE_VISIT_LIMIT = 4
_EXACT_BLOCK_LIMIT = 12
_CAPACITY_PREFIX = "capacity:"


@dataclass(frozen=True, slots=True)
class PlanningOptions:
    budget_ms: float | None = 1500
    node_limit: int | None = 3000
    forge_upgrade_ms: float = 50.0


DEFAULT_OPTIONS = PlanningOptions()


@dataclass(frozen=True, slots=True)
class Step:
    item: int | str
    recipe: HomeRecipe | ForgingRecipe | dict
    runs: int
    inputs: tuple[tuple[int, int], ...]
    first_request: int
    building: HomeBuilding | None = None
    number: int | None = None
    start: int = 0
    end: int = 0

    @property
    def key(self):
        return self.item if isinstance(self.recipe, dict) else self.recipe.recipe_id

    def costs(self):
        costs = Counter()
        for key, cost in self.inputs:
            costs[key] += cost
        return costs


def _key_order(key):
    return isinstance(key, str), key


_food_cache = {}


def _table_hash():
    """Hash ordered choices and derived IDs too, independent of absolute asset paths."""

    def recipe_data(r):
        return (
            r.recipe_id,
            r.buildings,
            r.seconds,
            [(s.affects_quality, [(o.item.item_id, o.count, o.grade) for o in s.options]) for s in r.ingredients],
        )

    return fingerprint(
        (
            {k: (v.grade, v.tab) for k, v in BACKPACK_ITEMS.items()},
            FOOD_PRIORITIES,
            {k: v.recipe_id for k, v in ITEM_RECIPES.items()},
            {k: (recipe_data(r), [(o.item.item_id, o.count) for o in r.products]) for k, r in TERMINAL_RECIPES.items()},
            {
                k: [
                    (recipe_data(c.recipe), c.weight_bps, [o.item.item_id for o in c.recipe.possible_products])
                    for c in v.candidates
                ]
                for k, v in EQUIPMENT_TARGETS_BY_ID.items()
            },
        )
    )


@cache
def _catalog():
    catalog = opt.load_catalog()
    if catalog is not None and catalog.table_sha256 != _table_hash():
        logging.getLogger(__name__).warning("Home planner tables changed, using live recipes")
        return None
    return catalog


def _food_choices(item, limit=None):
    """A slot selects one stack for the entire batch. Unstarred sides have no weight."""
    if item in _food_cache:
        return _food_cache[item]
    catalog = _catalog()
    if catalog is not None and item in catalog.index and item in TERMINAL_RECIPES:
        groups = [s.options for s in TERMINAL_RECIPES[item].ingredients if s.affects_quality]
        rows = []
        for indices in catalog.food_choices(item).tolist():
            _check_limit(limit)
            rows.append(tuple(group[i] for group, i in zip(groups, indices, strict=True)))
        _check_limit(limit)
        result = tuple(rows)
    else:
        result = _expand_food(item, limit)
    _food_cache[item] = result
    return result


def _expand_food(item, limit=None):
    recipe = TERMINAL_RECIPES[item]
    priority = FOOD_PRIORITIES.get(item)
    target = None if priority else BACKPACK_ITEMS[item].grade
    groups = [
        tuple(reversed(s.options)) if priority == "high" else s.options for s in recipe.ingredients if s.affects_quality
    ]
    choices = []
    for ingredients in product(*groups):
        _check_limit(limit)
        if target and sum((o.grade - target) * o.count for o in ingredients):
            continue  # A fractional average can promote the output to another backpack ID.
        choices.append(ingredients)
    if target:
        choices.sort(key=lambda row: sum(abs(o.grade - target) * o.count for o in row))
    _check_limit(limit)
    return tuple(choices)


@cache
def _mill_input(item):
    catalog = _catalog()
    if catalog is not None and item in catalog.index:
        index = catalog.arrays["mill_option"][catalog.index[item]]
        return ITEM_RECIPES[item].ingredients[0].options[index] if index >= 0 else None
    return _find_mill_input(item)


def _find_mill_input(item):
    recipe = ITEM_RECIPES.get(item)
    if recipe and HomeBuilding.MILL in recipe.buildings:
        grade = BACKPACK_ITEMS[item].grade
        return next(o for o in recipe.ingredients[0].options if (o.grade or 0) == grade)
    return None


class _BudgetExpired(Exception):
    pass


class OrderSelectionTimeout(TimeoutError):
    """Raised when board order selection cannot be certified within its solver budget."""


@dataclass(frozen=True, slots=True)
class CraftableBound:
    quantity: int
    proven: bool
    upper: int | None = None


def _check_limit(limit):
    if limit is not None and limit.reached():
        raise _BudgetExpired


def _forge_parts(recipe, limit=None):
    for opts in product(*(s.options for s in recipe.ingredients)):
        _check_limit(limit)
        yield tuple((o.item.item_id, o.count) for o in opts)


def _requests(snapshot, include_equipment):
    return [
        r
        for r in snapshot["requests"]
        if (include_equipment or r["item"] not in EQUIPMENT_TARGETS_BY_ID)
        and ("recipe" not in r or r["recipe"]["consumer"] in CONSUMERS)
    ]


@cache
def _item_closure(item, kiln=False, *, target=False):
    """All real/virtual keys and same-pool equipment IDs reachable from ``item``."""
    catalog = _catalog()
    if catalog is not None and item in catalog.index:
        return catalog.closure(item, bool(kiln), target)
    return _expand_closure(item, kiln, target=target)


def _expand_closure(item, kiln=False, *, target=False):
    found = set()
    visited = set()

    def visit(key, allow_kiln, *, is_target=False):
        found.add(key)
        found.update(output_ids(key))
        state = (key, allow_kiln, is_target)
        if state in visited:
            return
        visited.add(state)
        if key in TERMINAL_RECIPES:
            recipe = TERMINAL_RECIPES[key]
            if not is_target and not allow_kiln and HomeBuilding.ELEMENTAL_KILN in recipe.buildings:
                return
            recipes = (recipe,)
        elif key in EQUIPMENT_TARGETS_BY_ID:
            candidates = EQUIPMENT_TARGETS_BY_ID[key].candidates
            for candidate in candidates:
                for prod in candidate.recipe.possible_products:
                    found.add(prod.item.item_id)
            recipes = tuple(candidate.recipe for candidate in candidates)
            allow_kiln = False
        else:
            return
        for recipe in recipes:
            for slot in recipe.ingredients:
                for option in slot.options:
                    visit(option.item.item_id, allow_kiln)

    visit(item, kiln, is_target=target)
    return frozenset(found)


def _row_closure(row):
    kiln = row.get("kiln", False)
    if "recipe" in row:
        items = {row["item"]}
        for key, _ in remaining_inputs(row).values():
            items.update(_item_closure(key, kiln, target=False))
        return items
    return set(_item_closure(row["item"], kiln, target=True))


def isolated_snapshot(snapshot, item, *, kiln=False):
    """Return the connected component of ``snapshot`` that can interact with ``item``."""
    rows = _requests(snapshot, True)
    if isinstance(item, VirtualRecipe):
        frontier = set()
        for key, _ in item.ingredients:
            frontier.update(_item_closure(key, kiln, target=False))
    else:
        frontier = set(_item_closure(item, kiln, target=True))
    closures = [(row, _row_closure(row)) for row in rows]
    included = set()
    changed = True
    while changed:
        changed = False
        for i, (_, items) in enumerate(closures):
            if i not in included and not frontier.isdisjoint(items):
                included.add(i)
                frontier.update(items)
                changed = True
    comp_rows = [row for i, (row, _) in enumerate(closures) if i in included]
    comp_batches = [
        batch
        for batch in snapshot["batches"]
        if batch["item"] in frontier or not frontier.isdisjoint(batch_outputs(batch))
    ]
    return {
        "revision": snapshot["revision"],
        "requests": comp_rows,
        "batches": comp_batches,
        "stock": snapshot["stock"],
    }


def _sub_limit(limit, cap_ms, *, share=1.0):
    return opt.TimeLimit(cap_ms) if limit is None else limit.nested(cap_ms, share=share)


def _upgrade_forging_balance(snapshot, rows, unavailable, graph, result, counts, limit, *, lightweight, options):
    """Top up single-combo forging waves up to 4 slots without increasing deficits or switching variants."""
    if result.incomplete or (limit is not None and limit.stopped):
        return graph, result, counts
    forge_steps = defaultdict(list)
    for step in result.steps:
        if isinstance(step.recipe, ForgingRecipe):
            forge_steps[step.item].append(step)
    candidates = [steps[0] for steps in forge_steps.values() if len(steps) == 1 and steps[0].runs < FORGE_VISIT_LIMIT]
    if not candidates:
        return graph, result, counts

    free = available_stock(snapshot)
    for step in result.steps:
        for key, cost in step.inputs:
            free[key] -= cost * step.runs

    fixed: dict[int | str, list[Step]] = {item: list(steps) for item, steps in forge_steps.items()}
    scoped = {**snapshot, "requests": rows}
    upgraded = False
    pure_ready = True
    probe_limit = None

    for step in candidates:
        costs = step.costs()
        ready_extra = (
            min(FORGE_VISIT_LIMIT - step.runs, *(max(0, free[k]) // cost for k, cost in costs.items()))
            if pure_ready
            else 0
        )
        best_runs = step.runs + ready_extra
        if best_runs < FORGE_VISIT_LIMIT and not any(k in result.missing for k in costs):
            if probe_limit is None:
                probe_limit = _sub_limit(limit, options.forge_upgrade_ms)
            if not probe_limit.reached():
                sub = isolated_snapshot(scoped, step.item)
                sub_rows = _requests(sub, True)
                for target_runs in range(FORGE_VISIT_LIMIT, best_runs, -1):
                    if probe_limit.reached():
                        break
                    trial_fixed = {**fixed, step.item: [replace(step, runs=target_runs)]}
                    try:
                        p_graph = _graph(sub, sub_rows, unavailable, probe_limit, fixed_forge=trial_fixed)
                        probe = _settle_balance(sub, p_graph, probe_limit, allowance=result.missing)
                    except _BudgetExpired:
                        break
                    if probe is not None:
                        best_runs = target_runs
                        pure_ready = False
                        break
        if best_runs > step.runs:
            extra = best_runs - step.runs
            fixed[step.item] = [replace(step, runs=best_runs)]
            if pure_ready:
                for key, cost in step.inputs:
                    free[key] -= cost * extra
            upgraded = True

    if not upgraded:
        return graph, result, counts
    if lightweight and pure_ready:
        steps = tuple(
            fixed[step.item][0]
            if isinstance(step.recipe, ForgingRecipe) and len(fixed.get(step.item, ())) == 1
            else step
            for step in result.steps
        )
        return graph, replace(result, steps=steps), counts

    rebuild_limit = _sub_limit(limit, options.forge_upgrade_ms)
    try:
        new_graph = _graph(snapshot, rows, unavailable, rebuild_limit, fixed_forge=fixed)
        new_balance = _settle_balance(snapshot, new_graph, rebuild_limit, allowance=result.missing)
    except _BudgetExpired:
        return graph, result, counts
    if new_balance is None:
        return graph, result, counts
    new_steps = [
        replace(new_graph.variants[p][i], runs=new_balance.counts[p, i]) for p, i in sorted(new_balance.counts)
    ]
    new_steps.sort(key=lambda s: (s.first_request, _key_order(s.key)))
    return new_graph, Plan(tuple(new_steps), result.missing, result.status, None), new_balance.counts


def _baseline_balance(snapshot, unavailable=(), *, limit=None):
    """Run lightweight baseline balance without opportunistic forge-slot filling."""
    budget = limit or opt.TimeLimit(150)
    try:
        graph = _graph(snapshot, _requests(snapshot, True), unavailable, budget)
        result, _ = _balance(snapshot, graph, budget)
    except _BudgetExpired:
        return None
    return result


def ready_forging(snapshot, locked, *, limit=None, options=DEFAULT_OPTIONS):
    """Yield immediately affordable single-combo batches in request and candidate order, filling surplus up to 4 slots."""
    if limit is not None and limit.reached():
        return
    available = available_stock(snapshot)
    active = {key for b in snapshot["batches"] if "attempts" in b for key in batch_outputs(b)}
    # Combining non-adjacent orders would let later runs jump the queue.
    requests = sorted(snapshot["requests"], key=lambda r: r["id"])
    global_plans = {}
    for item, rows in groupby(requests, key=lambda r: r["item"]):
        if item not in EQUIPMENT_TARGETS_BY_ID or item in active:
            continue
        orders = list(rows)
        first_id = orders[0]["id"]
        quantity = sum(r["remaining"] for r in orders)
        sub = isolated_snapshot(snapshot, item)
        stock = available.copy()
        earlier = [r for r in sub["requests"] if r["id"] < first_id]
        if earlier:
            prefix = _baseline_balance({**sub, "requests": earlier}, locked, limit=limit)
            if not prefix or prefix.incomplete:
                return
            # Reserve even inputs of steps blocked on slots or other materials.
            for pending in prefix.steps:
                for key, cost in pending.inputs:
                    stock[key] -= cost * pending.runs
        if any(r["item"] != item for r in sub["requests"]):
            comp_key = tuple(r["id"] for r in sub["requests"])
            if comp_key not in global_plans:
                fill_limit = _sub_limit(limit, options.forge_upgrade_ms, share=0.5)
                global_plans[comp_key] = plan(
                    sub, unavailable=locked, lightweight=True, limit=fill_limit, options=options
                )
            global_plan = global_plans[comp_key]
            if global_plan.incomplete:
                fill_stock = Counter()
            else:
                surplus = available.copy()
                for pending in global_plan.steps:
                    if isinstance(pending.recipe, ForgingRecipe) and pending.item == item:
                        continue
                    for key, cost in pending.inputs:
                        surplus[key] -= cost * pending.runs
                fill_stock = Counter({k: min(stock[k], surplus[k]) for k in stock.keys() | surplus.keys()})
        else:
            fill_stock = stock
        for candidate in EQUIPMENT_TARGETS_BY_ID[item].candidates:
            recipe = candidate.recipe
            if limit is not None and limit.reached():
                return
            if recipe.recipe_id in locked or any(p.item.item_id in active for p in recipe.possible_products):
                continue
            best = None
            for inputs in _forge_parts(recipe):
                if limit is not None and limit.reached():
                    return
                step = Step(item, recipe, 1, inputs, first_id)
                costs = step.costs()
                base_runs = min(quantity, FORGE_VISIT_LIMIT, *(max(0, stock[k]) // cost for k, cost in costs.items()))
                fill_runs = min(FORGE_VISIT_LIMIT, *(max(0, fill_stock[k]) // cost for k, cost in costs.items()))
                runs = max(base_runs, fill_runs)
                if runs > 0 and (best is None or runs > best.runs):
                    best = replace(step, runs=runs)
            if best:
                yield best


def plan_crafting(snapshot, *, include_equipment=True):
    """Return outstanding runs keyed by game recipe ID (or virtual ID), and missing material counts."""
    result = plan(snapshot, include_equipment, lightweight=True)
    return result.recipe_runs(), result.missing


@dataclass(frozen=True, slots=True)
class MaterialNeed:
    item: int
    covered: int
    craft: int
    missing: int


def _plan_inputs(planned) -> Counter[int]:
    inputs: Counter[int] = Counter()
    for step in planned.steps:
        for item_id, cost in step.inputs:
            inputs[item_id] += cost * step.runs
    return inputs


def _plan_production(planned) -> Counter[int]:
    outputs: Counter[int] = Counter()
    for step in planned.steps:
        if isinstance(step.recipe, HomeRecipe):
            outputs[step.item] += step.recipe.products[0].count * step.runs
    return outputs


def preview_materials(result, baseline) -> tuple[MaterialNeed, ...]:
    """Incremental material breakdown (covered by stock/in-flight supply, intermediate craft, missing)."""
    inputs = _plan_inputs(result) - _plan_inputs(baseline)
    production = _plan_production(result) - _plan_production(baseline)
    missing = result.missing - baseline.missing
    covered: Counter[int] = Counter()
    for key, need in inputs.items():
        amount = need - production[key] - missing[key]
        if amount > 0:
            covered[key] = amount
    craft = Counter({key: count for key, count in production.items() if key in inputs})
    return tuple(
        MaterialNeed(key, covered[key], craft[key], missing[key]) for key in dict.fromkeys((*missing, *craft, *covered))
    )


def preview_request(snapshot, item, quantity, *, kiln=False):
    row = request_row(snapshot["revision"] + 1, item, quantity, kiln=kiln)
    return {**snapshot, "requests": [*snapshot["requests"], row]}


def preview_equipment_plan(snapshot, item, quantity, *, baseline=None, kiln=False, limit=None):
    """Preview material requirements for ``quantity`` forging attempts without active-pool suppression or 4-slot cap."""
    budget = limit or opt.TimeLimit(150)
    if baseline is None:
        baseline = plan(snapshot, lightweight=True, limit=budget)
    if baseline.incomplete:
        return Plan((), baseline.missing, baseline.status, None, baseline.degradation)
    fixed_forge: dict[int | str, list[Step]] = defaultdict(list)
    for step in baseline.steps:
        if isinstance(step.recipe, ForgingRecipe):
            fixed_forge[step.item].append(step)
    try:
        graph = _graph(
            snapshot,
            _requests(snapshot, True),
            (),
            budget,
            kiln=kiln,
            capacity_probe=(item, quantity),
            fixed_forge=fixed_forge,
        )
        result, _ = _balance(snapshot, graph, budget)
    except _BudgetExpired:
        return Plan((), Counter(), "unknown", None, 2)
    return result or Plan((), Counter(), "unknown", None, 2)


def craftable_bound(snapshot, item, *, kiln=False, limit=None) -> CraftableBound:
    """Return proven lower bound and completion status without increasing existing shortfalls."""
    budget = limit or opt.TimeLimit(500)
    if budget.reached():
        return CraftableBound(0, False, None)
    equip = item in EQUIPMENT_TARGETS_BY_ID
    sub = isolated_snapshot(snapshot, item, kiln=kiln)
    baseline = plan(sub, lightweight=True, limit=budget)
    if budget.stopped or baseline.incomplete:
        return CraftableBound(0, False, None)
    before = baseline.missing
    fixed_forge: dict[int | str, list[Step]] | None = None
    if equip:
        fixed_forge = defaultdict(list)
        for step in baseline.steps:
            if isinstance(step.recipe, ForgingRecipe):
                fixed_forge[step.item].append(step)
    max_qty = MAX_EQUIP_QUANTITY if equip else MAX_QUANTITY
    probe_key = f"{_CAPACITY_PREFIX}{item}"
    trial = sub if equip else preview_request(sub, item, 1, kiln=kiln)
    try:
        graph = _graph(
            trial,
            _requests(trial, True),
            (),
            budget,
            kiln=kiln,
            capacity_probe=(item, max_qty) if equip else None,
            fixed_forge=fixed_forge,
        )
    except _BudgetExpired:
        return CraftableBound(0, False, None)

    if equip:
        target_group = next((p for p, g in enumerate(graph.groups) if g.item == probe_key), None)
        base_target = 0
    else:
        recipe = TERMINAL_RECIPES.get(item)
        restricted = not kiln and not (recipe and HomeBuilding.ELEMENTAL_KILN in recipe.buildings)
        target_group = next(
            (p for p, g in enumerate(graph.groups) if g.item == item and g.restricted == restricted),
            None,
        )
        base_target = graph.groups[target_group].target - 1 if target_group is not None else 0

    if target_group is None or not graph.groups[target_group].variants:
        return CraftableBound(0, True, 1)

    stock = available_stock(trial)
    for batch in trial["batches"]:
        if "remaining" in batch:
            stock[batch["item"]] += batch["remaining"]
    stock.update(before)

    qty, proven, upper = opt.solve_max_craftable(
        graph.groups,
        stock,
        budget,
        target_group=target_group,
        base_target=base_target,
        max_qty=max_qty,
    )
    return CraftableBound(qty, proven, upper)


def max_craftable(snapshot, item, *, kiln=False, limit=None) -> int:
    """Additional units or attempts without increasing an existing shortfall."""
    return craftable_bound(snapshot, item, kiln=kiln, limit=limit).quantity


@dataclass(frozen=True, slots=True)
class Plan:
    steps: tuple[Step, ...]
    missing: Counter
    status: str
    next_ready_at: float | None
    degradation: int = 0

    @property
    def makespan(self):
        """Seconds through the last scheduled production step."""
        return max((s.end for s in self.steps), default=0)

    @property
    def degraded(self):
        return bool(self.degradation)

    @property
    def incomplete(self):
        return self.status == "unknown" or self.degraded or (self.status == "feasible" and bool(self.missing))

    def recipe_runs(self):
        runs = Counter()
        for step in self.steps:
            runs[step.key] += step.runs
        return runs


def _direct_fallback(snapshot, rows):
    # After cancellation do not restart recursive expansion. Only try the
    # first request, with fixed costs and no unconfirmed intermediate goods.
    if not rows:
        return []
    row = rows[0]
    item = row["item"]
    recipe = TERMINAL_RECIPES.get(item)
    if not recipe or any(len(slot.options) != 1 for slot in recipe.ingredients):
        return []
    remaining = allocate_batches([row], snapshot["batches"])[1].get(row["id"])
    if not remaining:
        return []
    inputs = tuple((s.options[0].item.item_id, s.options[0].count) for s in recipe.ingredients)
    return [Step(item, recipe, remaining, inputs, row["id"])]


def _locations(step, observations, excluded):
    if isinstance(step.recipe, dict):
        return [(None, None)]
    if observations is None:
        return [(step.recipe.buildings[0], None)]
    return [
        (o.building, o.number)
        for o in observations
        if o.building in step.recipe.buildings and o.free_slots > 0 and (step.key, o.building, o.number) not in excluded
    ]


def plan(
    snapshot,
    include_equipment=True,
    unavailable=(),
    *,
    observations=None,
    excluded=(),
    now=None,
    limit=None,
    lightweight=False,
    executing=False,
    keep_dependencies=False,
    options=DEFAULT_OPTIONS,
):
    """Times are seconds relative to now, except next_ready_at (ledger wall clock)."""
    now = time.time() if now is None else now
    if observations is not None:
        observations = tuple(observations.values())
    rows = _requests(snapshot, include_equipment)
    budget = limit or opt.TimeLimit(options.budget_ms)
    shortage: Counter | None = None
    steps = []
    status = "unknown"
    for level in range(2):
        if level and (lightweight or len(rows) < 2 or budget.reached()):
            break
        if level and executing and steps and not shortage:
            # A separately balanced prefix can consume another request's inputs.
            break
        primary = budget
        if not level and len(rows) > 1 and not lightweight and budget.remaining_ms() is not None:
            primary = budget.nested(share=0.8)
        try:
            current = rows[: min(3, len(rows) // 2)] if level else rows
            graph = _graph(snapshot, current, unavailable, primary)
            accounting = primary
            if not lightweight and primary.remaining_ms() is not None:
                accounting = primary.nested(share=0.5)
            result, counts = _balance(snapshot, graph, accounting)
            if not result:
                continue
            graph, result, counts = _upgrade_forging_balance(
                snapshot,
                current,
                unavailable,
                graph,
                result,
                counts,
                accounting,
                lightweight=lightweight,
                options=options,
            )
            if not level:
                shortage = result.missing
                steps = result.steps
            elif shortage is None:
                shortage = result.missing
            if lightweight:
                return result
            scheduled, level_status = _schedule(
                snapshot, graph, result, counts, observations, now, primary, excluded, executing, options
            )
            if not level:
                status = level_status
            if scheduled and (not level or scheduled.steps):
                return replace(scheduled, degradation=level, missing=shortage)
        except _BudgetExpired:
            continue
    resolved_shortage = Counter() if shortage is None else shortage
    if lightweight:
        return Plan((), resolved_shortage, status, None, 2)
    if executing:
        steps = [step for step in steps if isinstance(step.recipe, HomeRecipe)]
        if keep_dependencies and steps and not resolved_shortage:
            # 建筑探测和回访还需要尚未到料的下游工序，不能只保留此刻可开工的批次。
            return Plan(tuple(steps), resolved_shortage, status, None, 2)
    return ready_batches(
        snapshot,
        steps or _direct_fallback(snapshot, rows),
        observations,
        excluded,
        resolved_shortage,
        status,
        now,
        balanced=executing and bool(steps) and not resolved_shortage,
    )


def ready_batches(snapshot, steps, observations, excluded, shortage, status, now, *, balanced=False):
    """排程未完成时保留已算出的批量。只有全量配平成功才同时派发多个批次。"""
    stock = available_stock(snapshot)
    free = {(o.building, o.number): o.free_slots for o in observations or ()}
    tails = Counter()
    ready = []
    for step in steps:
        locations = _locations(step, observations, excluded)
        costs = step.costs()
        remaining = min([step.runs, *(stock[k] // n for k, n in costs.items())])
        batch_limit = (step.recipe.batch_limit or remaining) if isinstance(step.recipe, HomeRecipe) else 1
        # 探测前只需列出候选建筑。探测后，每一批都必须占用一个实际空位。
        while remaining > 0 and locations:
            location = min(locations, key=tails.__getitem__)
            if not free.get(location, 1):
                locations.remove(location)
                continue
            building, number = location
            runs = min(remaining, batch_limit)
            start = tails[location]
            end = start + (1 if building is None else max(1, step.recipe.seconds) * runs)
            ready.append(replace(step, runs=runs, building=building, number=number, start=start, end=end))
            if not balanced:
                return Plan(tuple(ready), shortage, status, now, 2)
            remaining -= runs
            tails[location] = end
            # 不能把本次拟开工的产物或尚未入包的在制品当作下一批现货。
            for key, cost in costs.items():
                stock[key] -= cost * runs
            if observations is None:
                break
            free[location] -= 1
    return Plan(tuple(ready), shortage, status, now if ready else None, 2)


def _variants(item, recipe, limit):
    mill = _mill_input(item)
    foods = _food_choices(item, limit) if not mill and len(recipe.products) > 1 else ()
    yield from _expand_variants(recipe, mill, foods, limit)


def _expand_variants(recipe, mill, foods, limit):
    if mill:
        yield ((mill.item.item_id, mill.count),)
    elif len(recipe.products) > 1:
        for row in foods:
            _check_limit(limit)
            selected = iter(row)
            options = [next(selected) if s.affects_quality else s.options[0] for s in recipe.ingredients]
            yield tuple((o.item.item_id, o.count) for o in options)
    else:
        for options in product(*(s.options for s in recipe.ingredients)):
            _check_limit(limit)
            yield tuple((o.item.item_id, o.count) for o in options)


@dataclass
class _Graph:
    groups: list[opt.BalanceGroup]
    variants: list[tuple[Step, ...]]


def _graph(
    snapshot,
    rows,
    unavailable,
    limit,
    *,
    cards=(),
    kiln=False,
    capacity_probe=None,
    fixed_forge=None,
):
    """Collect legal variants and their dependencies without consulting inventory."""
    _, outstanding = allocate_batches(rows, snapshot["batches"])
    active = {key for b in snapshot["batches"] if "attempts" in b for key in batch_outputs(b)}
    targets = Counter()
    virtual = {}
    edges = TopologicalSorter()
    variants = {}
    locks: dict[tuple[int | str, bool], tuple[frozenset[int | str], ...]] = {}

    def visit(item, restricted, rid):
        _check_limit(limit)
        node = item, restricted
        if node in variants:
            return
        edges.add(node)
        choices = []
        if item in virtual:
            row = virtual[item]
            choices.append(Step(item, row["recipe"], 1, tuple(remaining_inputs(row).values()), rid))
        elif item in EQUIPMENT_TARGETS_BY_ID:
            pools: list[frozenset[int | str]] = []
            if fixed_forge is not None and item in fixed_forge:
                for planned in fixed_forge[item]:
                    choices.append(replace(planned, runs=1))
                    pools.append(frozenset(p.item.item_id for p in planned.recipe.possible_products))
            else:
                for candidate in EQUIPMENT_TARGETS_BY_ID[item].candidates:
                    recipe = candidate.recipe
                    pool = frozenset(p.item.item_id for p in recipe.possible_products)
                    if recipe.recipe_id in unavailable or pool & active:
                        continue
                    for inputs in _forge_parts(recipe, limit):
                        choices.append(Step(item, recipe, 1, inputs, rid))
                        pools.append(pool)
            locks[node] = tuple(pools)
        elif home := TERMINAL_RECIPES.get(item):
            if not restricted or HomeBuilding.ELEMENTAL_KILN not in home.buildings:
                choices.extend(Step(item, home, 1, inputs, rid) for inputs in _variants(item, home, limit))
        variants[node] = tuple(choices)
        for key in dict.fromkeys(k for step in choices for k, _ in step.inputs):
            edges.add((key, restricted), node)
            visit(key, restricted, rid)

    for row in rows:
        _check_limit(limit)
        item = row["item"]
        equip = item in EQUIPMENT_TARGETS_BY_ID
        n = row["remaining"] if equip else outstanding.get(row["id"], 0)
        if not n or item in active:
            continue
        if equip and fixed_forge is not None and item not in fixed_forge:
            continue
        if "recipe" in row:
            virtual[item] = row
        recipe = TERMINAL_RECIPES.get(item)
        restricted = not row.get("kiln") and not (recipe and HomeBuilding.ELEMENTAL_KILN in recipe.buildings)
        node = item, restricted
        if equip and fixed_forge is not None:
            targets[node] = sum(step.runs for step in fixed_forge[item])
        else:
            targets[node] += n
            if equip:
                targets[node] = min(targets[node], FORGE_VISIT_LIMIT)
        visit(item, restricted, row["id"])
    probe_node: tuple[str, bool] | None = None
    if capacity_probe is not None:
        probe_item, probe_runs = capacity_probe
        probe_key = f"{_CAPACITY_PREFIX}{probe_item}"
        probe_restricted = not kiln
        probe_node = probe_key, probe_restricted
        rid = snapshot["revision"] + 1
        edges.add(probe_node)
        choices = []
        probe_pools: list[frozenset[int | str]] = []
        for candidate in EQUIPMENT_TARGETS_BY_ID[probe_item].candidates:
            recipe = candidate.recipe
            if recipe.recipe_id in unavailable:
                continue
            pool = frozenset((f"{_CAPACITY_PREFIX}{recipe.recipe_id}",))
            for inputs in _forge_parts(recipe, limit):
                choices.append(Step(probe_key, recipe, 1, inputs, rid))
                probe_pools.append(pool)
        targets[probe_node] = probe_runs
        locks[probe_node] = tuple(probe_pools)
        variants[probe_node] = tuple(choices)
        for key in dict.fromkeys(k for step in choices for k, _ in step.inputs):
            edges.add((key, probe_restricted), probe_node)
            visit(key, probe_restricted, rid)
    for key, _ in cards:
        visit(key, not kiln, snapshot["revision"] + 1)
    for item, restricted in variants:
        if not restricted and (item, True) in variants:
            edges.add((item, False), (item, True))
    graph = _Graph([], [])
    for node in edges.static_order():
        _check_limit(limit)
        item, restricted = node
        choices = variants[node]
        if (item in EQUIPMENT_TARGETS_BY_ID or node == probe_node) and not choices:
            continue
        graph.groups.append(
            opt.BalanceGroup(
                item,
                targets[node],
                tuple(s.costs() for s in choices),
                restricted,
                locks.get(node, ()),
            )
        )
        graph.variants.append(choices)
    return graph


def _settle_balance(snapshot, graph, limit, cards=(), kiln=False, allowance=None):
    stock = available_stock(snapshot)
    for batch in snapshot["batches"]:
        _check_limit(limit)
        if "remaining" in batch:
            stock[batch["item"]] += batch["remaining"]
    if allowance is not None:
        stock.update(allowance)
    return opt.solve_balance(
        graph.groups,
        stock,
        limit,
        cards=cards,
        licensed=kiln,
        balance_only=True,
        exact_only=allowance is not None,
        first_feasible=allowance is not None,
    )


def _balance(snapshot, graph, limit):
    result = _settle_balance(snapshot, graph, limit)
    if result is None:
        return None, {}
    steps = [replace(graph.variants[p][i], runs=result.counts[p, i]) for p, i in sorted(result.counts)]
    steps.sort(key=lambda s: (s.first_request, _key_order(s.key)))
    return Plan(tuple(steps), result.missing, result.status, None), result.counts


def select_orders(snapshot, cards, kiln):
    lines = tuple((card.item, card.quantity) for card in cards)
    if not lines:
        return None
    limit = opt.TimeLimit(500)
    try:
        graph = _graph(snapshot, _requests(snapshot, False), (), limit, cards=lines, kiln=kiln)
        result = _settle_balance(snapshot, graph, limit, lines, kiln)
    except _BudgetExpired as exc:
        raise OrderSelectionTimeout("Order selection timed out") from exc
    if limit.stopped and (result is None or not result.selected or (result.missing and not result.baseline_verified)):
        raise OrderSelectionTimeout("Order selection timed out")
    if result and result.selected and (not result.missing or result.status == "optimal" or result.baseline_verified):
        return VirtualRecipe(tuple(lines[i] for i in result.selected), "home.submit_orders")
    if result is not None and not result.selected and result.status == "optimal":
        return None
    raise OrderSelectionTimeout("Order selection timed out")


def production_plan(snapshot, include_equipment, unavailable, *, limit=None, options=DEFAULT_OPTIONS):
    return plan(
        snapshot, include_equipment, unavailable, executing=True, keep_dependencies=True, limit=limit, options=options
    )


def production_steps(snapshot, include_equipment, unavailable, *, limit=None, options=DEFAULT_OPTIONS):
    result = production_plan(snapshot, include_equipment, unavailable, limit=limit, options=options)
    return [step for step in result.steps if isinstance(step.recipe, HomeRecipe)]


def _resize(problem, index, old, new):
    def scaled(changes):
        if index not in changes:
            return changes
        return {**changes, index: changes[index] // old * new}

    reservoirs = tuple(replace(r, starts=scaled(r.starts), ends=scaled(r.ends)) for r in problem.reservoirs)
    task = problem.tasks[index]
    modes = tuple(replace(m, duration=m.duration // old * new) for m in task.modes)
    tasks = list(problem.tasks)
    tasks[index] = replace(task, modes=modes)
    return replace(problem, tasks=tuple(tasks), reservoirs=reservoirs)


def _stop_refining(limit) -> bool:
    """Abort on genuine external cancel; return True to stop optional post-processing on TIME."""
    if limit is None:
        return False
    state = limit.current_state()
    if state is opt.LimitState.EXTERNAL:
        root = limit
        while root._parent is not None:
            root = root._parent
        if root.current_state() is opt.LimitState.EXTERNAL:
            raise _BudgetExpired
        return True
    return state is opt.LimitState.TIME


def _close_gaps(problem, intervals, limit):
    # Keep machine order. The earliest feasible start is a release, an
    # arrival or a producer completion. Check all consumers after each move.
    free = Counter()
    events = {t for r in problem.reservoirs for t in r.arrivals}
    for i, job in sorted(intervals.items(), key=lambda pair: pair[1].start):
        if _stop_refining(limit):
            return
        ready = free[job.machine]
        for start in sorted({ready} | {t for t in events if ready < t < job.start}):
            if start >= job.start:
                break
            if _stop_refining(limit):
                return
            earlier = replace(job, start=start, end=start + job.end - job.start)
            if opt.delays(problem, intervals | {i: earlier}) is None:
                intervals[i] = earlier
                break
        free[job.machine] = intervals[i].end
        events.add(intervals[i].end)


def _priority(group, locations):
    catalog = _catalog()
    if catalog is None or group.item not in catalog.index:
        return 0, 0
    key = int(not group.restricted), catalog.index[group.item], min(3, len(locations)) - 1
    weights = catalog.arrays["bottleneck_weight"][key]
    weight = max((weights[catalog.buildings.index(b)] for b, _ in locations if b in catalog.buildings), default=0)
    return int(catalog.arrays["critical_depth"][key]), float(weight)


def _schedule(snapshot, graph, balance, chosen, observations, now, limit, excluded, executing, options=DEFAULT_OPTIONS):
    stock = available_stock(snapshot)
    arrivals = defaultdict(Counter)
    for batch in snapshot["batches"]:
        _check_limit(limit)
        if "remaining" not in batch:
            continue
        delay = ceil(batch.get("eta_at", now) - now)
        item = batch["item"]
        if delay > 0:
            arrivals[item][delay] += batch["remaining"]
        else:
            stock[item] += batch["remaining"]
    tasks = []
    certified = []
    priority_groups = []
    starts = defaultdict(dict)
    ends = defaultdict(dict)
    jobs = {}
    machines = {}
    caps = []
    reward_caps = []
    restricted_items = {g.item for g in graph.groups if g.restricted}
    dual = restricted_items & {g.item for g in graph.groups if not g.restricted}
    # The preview may buy only the deficits certified by terminal balance.
    # Never introduce these events in an execution problem.
    if not executing:
        for item, n in balance.missing.items():
            certified.append(len(tasks))
            starts[item][len(tasks)] = n
            if item in dual:
                starts[item, True][len(tasks)] = n
            tasks.append(opt.Task((opt.Mode(f"missing:{item}", 1),), optional=True, reward=(0, -n)))
    certified_exec = executing and bool(balance.missing)
    exec_status = "optimal"
    if certified_exec:
        exec_stock = stock.copy()
        for item, events in arrivals.items():
            exec_stock[item] += events.total()
        exec_unavailable = set()
        exec_sinks = set()
        for p, g in enumerate(graph.groups):
            _check_limit(limit)
            if not g.variants:
                continue
            sample = graph.variants[p][0]
            locs = [] if g.exclusive else _locations(sample, observations, excluded)
            if g.exclusive or isinstance(sample.recipe, dict) or (g.target and not locs):
                exec_sinks.add(p)
            elif not locs:
                exec_unavailable.add(p)
        exec_limit = limit.nested(share=0.5) if limit.remaining_ms() is not None else limit
        exec_res = opt.solve_executable_mix(
            graph.groups, exec_stock, exec_limit, unavailable=exec_unavailable, sinks=exec_sinks
        )
        if exec_res is None:
            return None, "unknown"
        exec_status = exec_res.status
        if not exec_res.counts:
            empty_status = "feasible" if balance.status != "optimal" else exec_status
            return Plan((), balance.missing, empty_status, None), empty_status
        chosen = exec_res.counts
    need = Counter()
    forge_keys = {}
    if certified_exec:
        for (p, i), n in chosen.items():
            if n and graph.groups[p].exclusive:
                forge_keys[graph.groups[p].item] = graph.variants[p][i].key
    else:
        for step in balance.steps:
            if isinstance(step.recipe, ForgingRecipe):
                forge_keys[step.item] = step.key
    bounds = {}
    locations = {}
    sinks = set()
    targets = {}
    chosen_totals = Counter()
    for (p, _), n in chosen.items():
        if n:
            chosen_totals[p] += n
    # Upper bounds ignore future arrivals. Alternative inputs are mutually
    # exclusive per run, so propagate the maximum, not their sum.
    for p, g in enumerate(graph.groups):
        _check_limit(limit)
        if not g.variants:
            continue
        sample = graph.variants[p][0]
        if g.exclusive and g.item not in forge_keys:
            continue
        target_p = chosen_totals[p] if certified_exec and g.target else g.target
        targets[p] = target_p
        available = stock[g.item]
        if not g.restricted and g.item in dual:
            available = max(0, available - need[g.item, True])
        if certified_exec and not g.target and not arrivals[g.item]:
            qty = chosen_totals[p]
        else:
            qty = max(target_p, need[g.item, g.restricted] - available)
        if not qty:
            continue
        bounds[p] = qty
        # Forge visits and delivery happen outside ordinary machines. Model
        # them as demand sinks so their inputs compete for the same inventory.
        locations[p] = [] if g.exclusive else _locations(sample, observations, excluded)
        if g.exclusive or isinstance(sample.recipe, dict) or (g.target and not locations[p]):
            sinks.add(p)
            locations[p] = [(None, p)]
        if certified_exec and chosen_totals[p] >= qty:
            for i, variant in enumerate(g.variants):
                if n := chosen.get((p, i), 0):
                    for k, cost in variant.items():
                        need[k, g.restricted] += cost * n
        else:
            costs = Counter()
            for variant in g.variants:
                costs |= variant
            for k, n in costs.items():
                need[k, g.restricted] += n * qty
    # An optimistic material ceiling removes impossible modes, without
    # reserving any stock or selecting a supplier.
    possible = stock.copy()
    for item, events in arrivals.items():
        possible[item] += events.total()
    if not executing:
        possible.update(balance.missing)
    # When even the selected mix alone exceeds the exact threshold,
    # avoid materializing thousands of unused alternative blocks.
    fixed = (
        sum(
            ceil(n / (graph.variants[p][i].recipe.batch_limit or n))
            for (p, i), n in chosen.items()
            if n and p not in sinks and p in bounds and locations[p]
        )
        > _EXACT_BLOCK_LIMIT
    )
    capacities = {}
    for p in reversed(bounds):
        if not locations[p]:
            continue
        g = graph.groups[p]
        active_caps = []
        allow_arrival_alt = (
            certified_exec and not fixed and not g.target and bool(arrivals[g.item]) and len(g.variants) == 1
        )
        for i, costs in enumerate(g.variants):
            _check_limit(limit)
            if g.exclusive and graph.variants[p][i].key != forge_keys[g.item]:
                continue
            cap = min([bounds[p], *(possible[k] // n for k, n in costs.items())])
            # In a MILP-certified executable mix, lock variant quantities exactly
            # except single-variant intermediates that may beat distant arrivals.
            if (certified_exec and not allow_arrival_alt) or (
                executing and not balance.missing and len(g.variants) > 1
            ):
                cap = min(cap, chosen.get((p, i), 0))
            if cap:
                capacities[p, i] = cap
                active_caps.append((i, cap))
        if active_caps and p not in sinks:
            group_cap = min(bounds[p], sum(c for _, c in active_caps))
            common = set.intersection(*(set(g.variants[i]) for i, _ in active_caps))
            for k in common:
                min_cost = min(g.variants[i][k] for i, _ in active_caps)
                group_cap = min(group_cap, possible[k] // min_cost)
            possible[g.item] += group_cap
    for p, qty in bounds.items():
        g = graph.groups[p]
        group = {}
        target = targets.get(p, g.target)
        for i, step in enumerate(graph.variants[p]):
            cap = capacities.get((p, i), 0)
            if fixed:
                cap = min(cap, chosen.get((p, i), 0))
            if not cap:
                continue
            locs = locations[p]
            virtual = p in sinks
            seconds = 1 if virtual else max(1, step.recipe.seconds)
            batch = cap if virtual else step.recipe.batch_limit or cap
            size = min(batch, ceil(cap / len(locs)))
            # Include the residual after confirmed arrivals as a separate
            # block so the solver can choose either supply path.
            residual = chosen.get((p, i), 0)
            cuts = {0, cap, min(cap, residual), min(cap, target)}
            # A single large job would otherwise wait for the last ingredient
            # even when a smaller batch could run while it is being made.
            costs = g.variants[i]
            if executing and not virtual and any(arrivals.get(k) for k in costs):
                funded = min(stock[k] // n for k, n in costs.items())
                if 0 < funded < size:
                    cuts.add(funded)
            if not fixed and not target and arrivals[g.item]:
                remaining = qty
                for delay in sorted(arrivals[g.item]):
                    _check_limit(limit)
                    remaining -= arrivals[g.item][delay]
                    if remaining <= 0:
                        break
                    if remaining < cap:
                        cuts.add(remaining)
            priority_groups.append((len(tasks), g, locs))
            for left, right in pairwise(sorted(cuts)):
                for offset in range(left, right, size):
                    _check_limit(limit)
                    n = min(size, right - offset)
                    modes = []
                    for building, number in locs:
                        machine = f"{building}:{number}"
                        machines[machine] = building, number
                        modes.append(opt.Mode(machine, seconds * n))
                    j = len(tasks)
                    if offset < residual:
                        certified.append(j)
                    reward = (n,) if target and offset < target else ()
                    tasks.append(
                        opt.Task(tuple(modes), optional=executing or not reward or len(g.variants) > 1, reward=reward)
                    )
                    if not virtual or (not executing and isinstance(step.recipe, dict)):
                        jobs[j] = replace(step, runs=n)
                    group[j] = n
                    for k, cost in g.variants[i].items():
                        starts[k][j] = -cost * n
                        if g.restricted and k in dual:
                            starts[(k, True)][j] = -cost * n
                    if not virtual:
                        ends[g.item][j] = n
                        if g.restricted and g.item in dual:
                            ends[(g.item, True)][j] = n
        rewarded = {i: -n for i, n in group.items() if tasks[i].reward}
        if -sum(rewarded.values()) > target and target < qty:
            reward_caps.append(opt.Reservoir(target, starts=rewarded))
        if sum(group.values()) > qty:
            caps.append(opt.Reservoir(qty, starts={i: -n for i, n in group.items()}))
    for key in starts.keys() | ends.keys():
        item = key[0] if isinstance(key, tuple) else key
        caps.append(opt.Reservoir(stock[item], starts=starts[key], ends=ends[key], arrivals=arrivals[item]))
    _check_limit(limit)
    # Reward caps only arbitrate competing optional variants. The fixed mix
    # can legitimately split target and intermediate demand across variants.
    if len(tasks) <= _EXACT_BLOCK_LIMIT:
        caps.extend(reward_caps)
    problem = opt.Problem(tuple(tasks), reservoirs=tuple(caps))
    if len(tasks) > _EXACT_BLOCK_LIMIT:
        certified_set = set(certified)
        priorities = [(0, 0, 0, 0)] * len(tasks)
        end = len(tasks)
        for start, group, locs in reversed(priority_groups):
            depth, weight = _priority(group, locs)
            for j in range(start, end):
                priorities[j] = (depth, weight, int(j in certified_set), tasks[j].modes[0].duration)
            end = start
        result = opt.list_schedule(problem, active=certified, priorities=priorities, limit=limit, partial=False)
        if result.makespan is None or not any(j is not None for j in result.intervals):
            return None, result.status
        # The certified mix already excludes speculative producers. Refinement
        # changes only placement, never the quantities or the inventory proof.
        if not limit.reached():
            refinement = limit.nested(share=0.85)
            result = opt.improve(problem, result, limit=refinement, dispatch=True)
        plan_res, final_status = _finalize(problem, result, jobs, machines, balance, now, limit, fixed_mix=True)
        if final_status == "optimal" and (balance.status != "optimal" or (certified_exec and exec_status != "optimal")):
            plan_res = replace(plan_res, status="feasible")
            final_status = "feasible"
        return plan_res, final_status
    hint = {}
    if executing and (certified_exec or any(len(g.variants) > 1 for g in graph.groups)):
        # Consumer-first groups reversed give a serial supplier-first incumbent.
        # solve validates the complete hint, including unavailable machines.
        hint = dict.fromkeys(range(len(tasks)))
        cursor = max((max(events, default=0) for events in arrivals.values()), default=0)
        for j in reversed(certified):
            _check_limit(limit)
            mode = tasks[j].modes[0]
            hint[j] = opt.Interval(mode.machine, cursor, cursor + mode.duration)
            cursor += mode.duration
    search_limit = limit
    if limit.remaining_ms() is not None:
        # Leave time to verify and trim the incumbent even on a search timeout.
        search_limit = limit.nested(share=0.9)
    result = opt.solve(problem, limit=search_limit, node_limit=options.node_limit, hint=hint)
    if result.status in ("unknown", "infeasible"):
        return None, result.status
    plan_res, final_status = _finalize(problem, result, jobs, machines, balance, now, limit)
    if final_status == "optimal" and (balance.status != "optimal" or (certified_exec and exec_status != "optimal")):
        plan_res = replace(plan_res, status="feasible")
        final_status = "feasible"
    return plan_res, final_status


def _compact_intervals(problem, intervals, jobs, machines, limit):
    """Single-machine lossless clustering and merging without delaying any reservoir event."""
    if problem.resources or len(intervals) < 2:
        return jobs
    referenced = {p for task in problem.tasks for p in task.predecessors}
    constrained = {i for i, task in enumerate(problem.tasks) if task.predecessors} | referenced
    reservoirs = list(problem.reservoirs)
    reservoirs_by_task: dict[int, set[int]] = defaultdict(set)
    for r_idx, r in enumerate(reservoirs):
        for mapping in (r.starts, r.ends):
            for i, delta in mapping.items():
                if delta and i in intervals:
                    reservoirs_by_task[i].add(r_idx)

    def compactable(task_id: int) -> bool:
        if task_id in constrained or task_id not in jobs:
            return False
        part = jobs[task_id]
        building, _ = machines[intervals[task_id].machine]
        return isinstance(part.recipe, HomeRecipe) and building is not None and building != HomeBuilding.FORGE

    def group_key(task_id: int):
        part = jobs[task_id]
        return part.item, part.key, part.inputs

    def check_reservoirs(r_indices, trial_intervals) -> bool:
        if not r_indices:
            return True
        sub = opt.Problem((), reservoirs=tuple(reservoirs[r] for r in r_indices))
        return opt.delays(sub, trial_intervals) is None

    def merge_reservoir(r, keep: int, drop: int):
        starts = dict(r.starts)
        if drop in starts:
            delta = starts.pop(drop)
            starts[keep] = starts.get(keep, 0) + delta
        ends = dict(r.ends)
        if drop in ends:
            delta = ends.pop(drop)
            ends[keep] = ends.get(keep, 0) + delta
        return replace(r, starts=starts, ends=ends)

    by_machine: dict[str, list[int]] = defaultdict(list)
    for i, interval in sorted(intervals.items(), key=lambda pair: pair[1].start):
        by_machine[interval.machine].append(i)

    jobs = dict(jobs)
    for machine, line in by_machine.items():
        if len(line) < 2:
            continue
        # Pass 1: pull matching contiguous blocks right behind their prior sibling
        # when shifting the intervening block(s) forward keeps every reservoir feasible.
        last_seen: dict[tuple, int] = {}
        for idx in range(len(line)):
            if _stop_refining(limit):
                return jobs
            curr = line[idx]
            if not compactable(curr):
                continue
            key = group_key(curr)
            prev_idx = last_seen.get(key)
            if prev_idx is not None and prev_idx < idx - 1:
                target = prev_idx + 1
                segment = line[target : idx + 1]
                if all(compactable(t) for t in segment) and all(
                    intervals[segment[k]].end == intervals[segment[k + 1]].start for k in range(len(segment) - 1)
                ):
                    reordered = [curr, *line[target:idx]]
                    cursor = intervals[line[target]].start
                    trial = dict(intervals)
                    affected: set[int] = set()
                    for t in reordered:
                        dur = intervals[t].end - intervals[t].start
                        trial[t] = opt.Interval(machine, cursor, cursor + dur)
                        cursor += dur
                        affected.update(reservoirs_by_task.get(t, ()))
                    if check_reservoirs(affected, trial):
                        for t in reordered:
                            intervals[t] = trial[t]
                        line[target : idx + 1] = reordered
                        for k in range(target, idx + 1):
                            last_seen[group_key(line[k])] = k
                        continue
            last_seen[key] = idx

        # Pass 2: merge adjacent identical batches up to batch_limit when pulling
        # consumption earlier and delaying output still satisfies all reservoirs.
        pos = 1
        while pos < len(line):
            if _stop_refining(limit):
                return jobs
            prev, curr = line[pos - 1], line[pos]
            if (
                compactable(prev)
                and compactable(curr)
                and intervals[prev].end == intervals[curr].start
                and group_key(prev) == group_key(curr)
            ):
                p_job, c_job = jobs[prev], jobs[curr]
                total = p_job.runs + c_job.runs
                cap = p_job.recipe.batch_limit
                duration = intervals[curr].end - intervals[prev].start
                if (cap is None or total <= cap) and duration == max(1, p_job.recipe.seconds) * total:
                    merged_ids = tuple(
                        sorted(reservoirs_by_task.get(prev, set()) | reservoirs_by_task.get(curr, set()))
                    )
                    merged_r = tuple(merge_reservoir(reservoirs[r], prev, curr) for r in merged_ids)
                    trial = dict(intervals)
                    trial[prev] = opt.Interval(machine, intervals[prev].start, intervals[curr].end)
                    del trial[curr]
                    if opt.delays(opt.Problem((), reservoirs=merged_r), trial) is None:
                        for r_idx, updated in zip(merged_ids, merged_r, strict=True):
                            reservoirs[r_idx] = updated
                        reservoirs_by_task[prev] = set(merged_ids)
                        reservoirs_by_task.pop(curr, None)
                        intervals[prev] = trial[prev]
                        del intervals[curr]
                        jobs[prev] = replace(
                            p_job,
                            runs=total,
                            first_request=min(p_job.first_request, c_job.first_request),
                        )
                        del jobs[curr]
                        del line[pos]
                        continue
            pos += 1
    return jobs


def _finalize(problem, result, jobs, machines, balance, now, limit, *, fixed_mix=False):
    intervals = {i: job for i, job in enumerate(result.intervals) if job is not None}
    if not fixed_mix:
        problem = _trim_producers(problem, intervals, jobs, limit)
    jobs = _compact_intervals(problem, intervals, jobs, machines, limit)
    scheduled = []
    for i, part in jobs.items():
        if not fixed_mix:
            _stop_refining(limit)
        interval = intervals.get(i)
        if not interval:
            continue
        building, number = machines[interval.machine]
        scheduled.append(replace(part, building=building, number=number, start=interval.start, end=interval.end))
    scheduled.sort(key=lambda s: (s.start, s.first_request))
    ready = now + scheduled[0].start if scheduled else None
    return Plan(tuple(scheduled), balance.missing, result.status, ready), result.status


def _trim_producers(problem, intervals, jobs, limit):
    # Exact search may choose redundant producers on parallel machines.
    changed = False
    for i in sorted(intervals, key=lambda j: intervals[j].end, reverse=True):
        if _stop_refining(limit):
            return problem
        if problem.tasks[i].reward:
            continue
        job = intervals.pop(i)
        if opt.delays(problem, intervals) is None:
            changed = True
            continue
        intervals[i] = job
        if i not in jobs or jobs[i].runs == 1:
            continue
        # At fixed start, more output by the original end can only help
        # consumers. Smaller runs free inputs and shorten machine occupancy.
        part = jobs[i]
        low, high = 1, part.runs
        base = problem
        while low < high:
            if _stop_refining(limit):
                return problem
            n = (low + high) // 2
            trial = _resize(base, i, part.runs, n)
            shorter = replace(job, end=job.start + (job.end - job.start) // part.runs * n)
            if opt.delays(trial, intervals | {i: shorter}) is None:
                high = n
                changed = True
                problem = trial
                intervals[i] = shorter
                jobs[i] = replace(part, runs=n)
            else:
                low = n + 1
    if changed:
        _close_gaps(problem, intervals, limit)
    return problem
