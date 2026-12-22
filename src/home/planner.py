"""Translate ledger requests into production and selection problems."""

import time
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import cache
from graphlib import TopologicalSorter
from itertools import combinations_with_replacement, product
from math import ceil

from src.data.home_buildings import HomeBuilding
from src.data.home_forging import EQUIPMENT_TARGETS_BY_ID
from src.data.home_orders import (
    BACKPACK_ITEMS,
    FOOD_PRIORITIES,
    ITEM_RECIPES,
    TERMINAL_RECIPES,
)
from src.data.home_recipes import ForgingRecipe, HomeRecipe
from src.home import optimization as opt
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


@cache
def _food_choices(item):
    """A slot selects one stack for the entire batch. Unstarred sides have no weight."""
    recipe = TERMINAL_RECIPES[item]
    priority = FOOD_PRIORITIES.get(item)
    target = None if priority else BACKPACK_ITEMS[item].grade
    groups = [
        tuple(reversed(s.options)) if priority == "high" else s.options for s in recipe.ingredients if s.affects_quality
    ]
    choices = []
    for ingredients in product(*groups):
        if target and sum((o.grade - target) * o.count for o in ingredients):
            continue  # A fractional average can promote the output to another backpack ID.
        choices.append(ingredients)
    if target:
        choices.sort(key=lambda row: sum(abs(o.grade - target) * o.count for o in row))
    return tuple(choices)


@cache
def _mill_input(item):
    recipe = ITEM_RECIPES.get(item)
    if recipe and HomeBuilding.MILL in recipe.buildings:
        grade = BACKPACK_ITEMS[item].grade
        return next(o for o in recipe.ingredients[0].options if o.grade == grade)
    return None


def _constrained_mixture(rows, limits, needed):
    """Choose a row and bound how often it can be used in a complete plan."""
    capacities = [min(limits[o.item.item_id] for o in row) for row in rows]
    chosen, minimum, rank = 0, 0, None
    for slot in zip(*rows, strict=True):
        partners = defaultdict(list)
        for i, option in enumerate(slot):
            partners[option.item.item_id].append(i)
        spare = sum(limits[key] for key in partners) - needed
        if spare < 0:
            return None
        for key, matches in partners.items():
            # Even using every other grade in the slot leaves this many
            # servings that must use this grade. Prefer its scarcest matches.
            required = limits[key] - spare
            if required <= 0:
                continue
            slack = sum(capacities[i] for i in matches) - required
            if slack < 0:
                return None
            if rank is None or (len(matches), slack) < rank:
                rank = len(matches), slack
                chosen = matches[0]
                minimum = max(0, capacities[chosen] - slack)
    return chosen, minimum, capacities[chosen]


def _food_batches(item, quantity, available):
    """Choose whole batches on a copy. Only the common expansion books the actual costs."""
    choices = _food_choices(item)
    priority = item in FOOD_PRIORITIES
    stock = Counter(available)

    def cost(row, runs):
        # A crop can be needed both directly and as flour in the same dish.
        costs = Counter()
        for option in row:
            key = option.item.item_id
            needed = runs * option.count
            if stock[key] < needed and (raw := _mill_input(key)):
                costs[raw.item.item_id] += (needed - stock[key]) * raw.count
                needed = stock[key]
            costs[key] += needed
        return costs

    def fits(row, runs):
        return all(stock[key] >= n for key, n in cost(row, runs).items())

    def servings(option):
        key = option.item.item_id
        raw = _mill_input(key)
        extra = stock[raw.item.item_id] // raw.count if raw else 0
        return (stock[key] + extra) // option.count

    def capacity(row, limit):
        limit = min(limit, min(map(servings, row)))
        if fits(row, limit):
            return limit
        # Only a crop shared between slots can reduce this upper bound.
        if limit == 1 or not fits(row, 1):
            return 0
        low, high = 1, limit - 1
        while low < high:
            middle = (low + high + 1) // 2
            if fits(row, middle):
                low = middle
            else:
                high = middle - 1
        return low

    if priority:
        # Consume ready stacks in game order. Don't make more flour of the
        # first grade while another ready stack could supply the next batch.
        batches = []
        while quantity:
            best = None
            selected, limit = choices[0], quantity
            for row in choices:
                short = sum(max(0, n - stock[k]) for k, n in cost(row, 1).items())
                ready = [stock[o.item.item_id] // o.count for o in row]
                rank = short, ready.count(0)
                if best is None or rank < best:
                    best, selected = rank, row
                    limit = min(quantity, min((n for n in ready if n), default=quantity))
                if rank == (0, 0):
                    break
            count = capacity(selected, limit) or quantity
            batches.append((selected, count))
            stock.subtract(cost(selected, count))
            quantity -= count
        return batches

    # Try the same grade first, then mixtures needing the least extra milling.
    # Taking the maximum from one row can strand two complementary mixtures.
    rows = sorted(
        (row for row in choices if fits(row, 1)),
        key=lambda row: (row != choices[0], sum(max(0, o.count - stock[o.item.item_id]) for o in row)),
    )
    batches = []
    remaining = quantity
    for row in rows:
        if runs := capacity(row, remaining):
            batches.append((row, runs))
            remaining -= runs
            if not remaining:
                return batches
            stock.subtract(cost(row, runs))

    # A greedy split failed. If a slot has room for 20 servings and needs
    # all 20, each grade in it must be used. Resolve the grades with the
    # fewest partners first instead of enumerating all distributions.
    stock = Counter(available)
    options = {o.item.item_id: o for row in rows for o in row}

    def allocate(candidates, needed):
        nonlocal checks
        checks -= 1
        limits = {k: min(needed, servings(o)) for k, o in options.items()}
        viable = [row for row in candidates if all(limits[o.item.item_id] for o in row)]
        if not viable or not (bounds := _constrained_mixture(viable, limits, needed)):
            return None
        index, minimum, maximum = bounds
        chosen = viable.pop(index)
        for runs in range(capacity(chosen, maximum), minimum - 1, -1):
            if runs == needed:
                return [(chosen, runs)]
            if not checks or not viable:
                return None
            debit = cost(chosen, runs)
            stock.subtract(debit)
            rest = allocate(viable, needed - runs)
            stock.update(debit)
            if rest:
                return [(chosen, runs), *rest] if runs else rest
        return None

    if len(rows) > 1:
        # Bound backtracking on the GUI thread. If the first search exhausted
        # its budget, reverse tie breaks to explore a different allocation.
        for candidates in (rows, rows[::-1]):
            checks = 2048
            if alternative := allocate(candidates, quantity):
                return alternative
            if checks:
                break
    # Report missing materials at the requested grade. Never lower it.
    return [*batches, (choices[0], remaining)]


def _choices(recipe, item, runs, stock):
    """Split a batch only where an actual selected ingredient changes."""
    if len(recipe.products) > 1:
        for row, n in _food_batches(item, runs, stock):
            selected = iter(row)
            options = [next(selected) if s.affects_quality else s.options[0] for s in recipe.ingredients]
            yield n, tuple((o.item.item_id, o.count) for o in options)
        return
    while runs:
        n = runs
        costs = Counter()
        inputs = []
        for slot in recipe.ingredients:
            choices = slot.options
            if choices[0].item.item_type == 10:
                choices = sorted(choices, key=lambda o: -stock[o.item.item_id])
            option = next((o for o in choices if stock[o.item.item_id] >= costs[o.item.item_id] + o.count), choices[0])
            key = option.item.item_id
            inputs.append((key, option.count))
            costs[key] += option.count
            if len(choices) > 1 and stock[key] >= costs[key]:
                n = min(n, stock[key] // costs[key])
        yield n, tuple(inputs)
        runs -= n
        for key, cost in costs.items():
            stock[key] -= cost * n


def _expand(snapshot, rows, forging):
    """Merge all parent costs before expanding a material. P − A is already in unassigned."""
    batches = snapshot["batches"]
    _, unassigned = allocate_batches(rows, batches)
    supply = available_stock(snapshot)
    for batch in batches:
        if "remaining" in batch:
            supply[batch["item"]] += batch["remaining"]
    targets, kiln_targets = Counter(), Counter()
    demand, kiln_demand = Counter(), Counter()
    first: dict[int | str, int] = {}
    recipes = {}
    for row in rows:
        item = row["item"]
        if item not in forging and not unassigned.get(row["id"]):
            continue
        first.setdefault(item, row["id"])
        if "recipe" in row:
            recipes[item] = row
        if n := unassigned.get(row["id"], 0):
            targets[item] += n
            if row.get("kiln"):
                kiln_targets[item] += n

    # Each material waits for all its parents, including any virtual recipe.
    # Independent fixed costs must be known before assigning interchangeable stacks.
    graph = TopologicalSorter()
    seen = set()

    def visit(item):
        if item in seen:
            return
        seen.add(item)
        graph.add(item)
        if item in recipes:
            children = {k for k, _ in remaining_inputs(recipes[item]).values()}
        elif item in forging:
            children = {k for _, inputs in forging[item][1] for k, _ in inputs}
        elif recipe := TERMINAL_RECIPES.get(item):
            recipes[item] = recipe
            children = {o.item.item_id for s in recipe.ingredients for o in s.options}
        else:
            return
        for key in children:
            graph.add(key, item)
            visit(key)

    for item in first:
        visit(item)
    graph.prepare()

    steps, missing = [], Counter()

    def reserve(item, recipe, runs, inputs, permitted):
        steps.append(Step(item, recipe, runs, inputs, first[item]))
        for key, cost in inputs:
            demand[key] += runs * cost
            kiln_demand[key] += permitted * cost
            first[key] = min(first.get(key, first[item]), first[item])

    def ordering(item):
        recipe = recipes.get(item)
        flexible = isinstance(recipe, HomeRecipe) and any(s.material_group for s in recipe.ingredients)
        return bool(flexible), item in FOOD_PRIORITIES, first.get(item, float("inf")), _key_order(item)

    ready = set()
    while graph.is_active():
        ready.update(graph.get_ready())
        item = min(ready, key=ordering)
        ready.remove(item)
        graph.done(item)
        if item in forging:
            recipe, parts = forging[item]
            for n, inputs in parts:
                reserve(item, recipe, n, inputs, 0)
            continue
        shortage = demand[item] - supply[item]
        quantity = max(0, targets[item], shortage)
        if not quantity:
            continue
        recipe = recipes.get(item)
        if not recipe:
            missing[item] += quantity
            continue
        # The unlicensed share can use stock, WIP and explicit requests, but cannot authorize conversions.
        permitted = max(kiln_targets[item], min(kiln_demand[item], shortage))
        if isinstance(recipe, dict):
            reserve(item, recipe, 1, tuple(remaining_inputs(recipe).values()), permitted)
            continue
        if HomeBuilding.ELEMENTAL_KILN in recipe.buildings:
            allowed = max(targets[item], permitted)
            if quantity > allowed:
                missing[item] += quantity - allowed
                quantity = allowed
        if not quantity:
            continue
        size = recipe.products[0].count
        runs = (quantity + size - 1) // size
        permitted = (permitted + size - 1) // size
        remaining = Counter({k: max(0, supply[k] + targets[k] - demand[k]) for k in seen})
        for n, inputs in _choices(recipe, item, runs, remaining):
            reserve(item, recipe, n, inputs, min(n, permitted))
            permitted = max(0, permitted - n)
    steps.sort(key=lambda s: (s.first_request, _key_order(s.key)))
    return steps, missing


def _forge_parts(recipe, runs, stock):
    """At most four attempts per visit. Enumerate the possible slot splits, including mixed batches."""
    rows = [
        tuple((o.item.item_id, o.count) for o in opts) for opts in product(*(s.options for s in recipe.ingredients))
    ]
    if runs > FORGE_VISIT_LIMIT and len(rows) > 1:
        # The catalog has independent raw-gem and craftable-ingot slots. Allocate the
        # gems once per stack. Try each ingot split against the common expansion.
        columns = []
        for slot in recipe.ingredients:
            options = [(o.item.item_id, o.count) for o in slot.options]
            if len(options) == 1:
                columns.append([options * runs])
            elif any(key in TERMINAL_RECIPES for key, _ in options):
                a, b = options
                ready = min(runs, stock[a[0]] // a[1])
                splits = sorted(range(runs + 1), key=lambda k: abs(ready - k))
                columns.append([a] * n + [b] * (runs - n) for n in splits)
            else:
                stacks = []
                for key, cost in options:
                    n = min(runs - len(stacks), stock[key] // cost)
                    stacks.extend([(key, cost)] * n)
                if len(stacks) != runs:
                    return
                columns.append([stacks])
        for selection in product(*columns):
            yield [(n, inputs) for inputs, n in Counter(zip(*selection, strict=True)).items()]
        return
    for choices in combinations_with_replacement(rows, runs):
        yield [(n, inputs) for inputs, n in Counter(choices).items()]


def _requests(snapshot, include_equipment):
    return [
        r
        for r in snapshot["requests"]
        if (include_equipment or r["item"] not in EQUIPMENT_TARGETS_BY_ID)
        and ("recipe" not in r or r["recipe"]["consumer"] in CONSUMERS)
    ]


def _translate(snapshot, include_equipment, unavailable=(), *, capacity_item=None, executing=False):
    rows = _requests(snapshot, include_equipment)
    active = {key for b in snapshot["batches"] if "attempts" in b for key in batch_outputs(b)}
    equipment = Counter()
    if include_equipment:
        for r in rows:
            if r["item"] in EQUIPMENT_TARGETS_BY_ID:
                equipment[r["item"]] += r["remaining"]
    forging = {}
    shortfall = Counter()
    # Probe candidates against the same expansion and inventory as ordinary requests.
    for item, quantity in equipment.items():
        capacity = item == capacity_item
        if item in active:
            continue
        index = next(i for i, row in enumerate(rows) if row["item"] == item)
        target, earlier = rows[index], rows[:index]
        previous, baseline = _expand(snapshot, earlier, forging)
        stock = available_stock(snapshot)
        for step in previous:
            stock.subtract({k: n * step.runs for k, n in step.costs().items()})
        conflicts = active if executing else active & equipment.keys()
        best, fallback = None, None
        for candidate in EQUIPMENT_TARGETS_BY_ID[item].candidates:
            recipe = candidate.recipe
            pool = {p.item.item_id for p in recipe.possible_products}
            if recipe.recipe_id in unavailable or pool & conflicts:
                continue
            for runs in [quantity] if capacity else range(min(quantity, FORGE_VISIT_LIMIT), 0, -1):
                for parts in _forge_parts(recipe, runs, +stock):
                    trial = {**forging, item: (recipe, parts)}
                    steps, missing = _expand(snapshot, [*earlier, target], trial)
                    rank = ((missing - baseline).total(), sum(s.runs for s in steps if s.item != item))
                    if runs == 1 and fallback is None:
                        fallback = recipe, parts
                    if not rank[0] and (best is None or rank < best[0]):
                        best = rank, (recipe, parts)
                        if capacity:
                            break
                if best:
                    break
            if best:
                break
        if capacity and not best:
            return [], Counter({item: quantity})
        if best:
            forging[item] = best[1]
            active.update(p.item.item_id for p in best[1][0].possible_products)
        elif fallback:
            if executing:
                shortfall[item] += 1
            else:
                forging[item] = fallback
    steps, missing = _expand(snapshot, rows, forging)
    if executing:
        # Expand the entire graph first so processed ingredients stay in the ordinary plan.
        steps = [s for s in steps if not isinstance(s.recipe, ForgingRecipe)]
    return steps, missing + shortfall


def ready_forging(snapshot, locked):
    """Yield immediately affordable batches in request and candidate order, ignoring future supply."""
    stock = available_stock(snapshot)
    active = {key for b in snapshot["batches"] if "attempts" in b for key in batch_outputs(b)}
    quantities = Counter()
    first: dict[int, int] = {}
    for row in snapshot["requests"]:
        item = row["item"]
        if item in EQUIPMENT_TARGETS_BY_ID and item not in active:
            first.setdefault(item, row["id"])
            quantities[item] += row["remaining"]
    for item, quantity in quantities.items():
        for candidate in EQUIPMENT_TARGETS_BY_ID[item].candidates:
            recipe = candidate.recipe
            if recipe.recipe_id in locked or any(p.item.item_id in active for p in recipe.possible_products):
                continue
            best = None
            for parts in _forge_parts(recipe, 1, stock):
                ((n, inputs),) = parts
                step = Step(item, recipe, n, inputs, first[item])
                runs = min(quantity, FORGE_VISIT_LIMIT, *(stock[k] // cost for k, cost in step.costs().items()))
                if runs > 0 and (best is None or runs > best.runs):
                    best = replace(step, runs=runs)
            if best:
                yield best


def plan_crafting(snapshot, *, include_equipment=True):
    """Return outstanding runs keyed by game recipe ID (or virtual ID), and missing material counts."""
    result = plan(snapshot, include_equipment, lightweight=True)
    runs = Counter()
    for step in result.steps:
        runs[step.key] += step.runs
    return runs, result.missing


def preview_request(snapshot, item, quantity, *, kiln=False):
    row = request_row(snapshot["revision"] + 1, item, quantity, kiln=kiln)
    return {**snapshot, "requests": [*snapshot["requests"], row]}


def max_craftable(snapshot, item, *, kiln=False):
    """Additional units or attempts without increasing an existing shortfall."""
    equip = item in EQUIPMENT_TARGETS_BY_ID
    if equip and any(item in batch_outputs(b) for b in snapshot["batches"]):
        return 0
    before = plan(snapshot, lightweight=True).missing

    def fits(n):
        trial = preview_request(snapshot, item, n, kiln=kiln)
        result = plan(trial, lightweight=True, capacity_item=item if equip else None)
        return not (result.missing - before) and (not equip or any(s.item == item for s in result.steps))

    if not fits(1):
        return 0
    lo, hi = 1, MAX_EQUIP_QUANTITY if equip else MAX_QUANTITY
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


@dataclass(frozen=True, slots=True)
class Plan:
    steps: tuple[Step, ...]
    missing: Counter
    status: str
    next_ready_at: float | None
    degradation: int = 0

    @property
    def degraded(self):
        return bool(self.degradation)


class _Model:
    def __init__(self, stock):
        self.stock = stock
        self.tasks = []
        self.resources = []
        self.starts = defaultdict(dict)
        self.ends = defaultdict(dict)

    def add(self, task):
        index = len(self.tasks)
        self.tasks.append(task)
        return index

    def production(self, step, task, *, balance_only=False):
        index = self.add(task)
        costs = self.ends if balance_only else self.starts
        for key, count in step.costs().items():
            costs[key][index] = -count * step.runs
        if isinstance(step.recipe, HomeRecipe):
            self.ends[step.item][index] = step.recipe.products[0].count * step.runs
        return index

    def solve(self, limit, nodes):
        reservoirs = tuple(
            opt.Reservoir(self.stock[k], starts=self.starts[k], ends=self.ends[k])
            for k in sorted(self.starts.keys() | self.ends.keys(), key=_key_order)
        )
        return opt.solve(
            opt.Problem(tuple(self.tasks), tuple(self.resources), reservoirs), limit=limit, node_limit=nodes
        )


def production_steps(snapshot, include_equipment, unavailable):
    """Expand actual demand before visiting buildings, without solving a schedule."""
    steps, _ = _translate(snapshot, include_equipment, unavailable, executing=True)
    return [step for step in steps if not isinstance(step.recipe, dict)]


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


def _schedule(snapshot, steps, shortage, observations, now, limit, lightweight, excluded):
    model = _Model(available_stock(snapshot))
    for batch in snapshot["batches"]:
        if "remaining" not in batch:
            continue
        delay = ceil(batch.get("eta_at", now) - now)
        if delay <= 0:
            model.stock[batch["item"]] += batch["remaining"]
        else:
            i = model.add(opt.Task((opt.Mode(f"wip:{batch['id']}", delay),), deadline=delay))
            model.ends[batch["item"]][i] = batch["remaining"]

    machines = {}
    jobs = {}
    groups = defaultdict(dict)
    for step in steps:
        locations = _locations(step, observations, excluded)
        if not locations:
            return None, "infeasible"
        virtual = isinstance(step.recipe, dict)
        seconds = 1 if virtual else max(1, step.recipe.seconds)
        size = ceil(step.runs / len(locations))
        if not virtual and not lightweight:
            size = min(size, step.recipe.batch_limit or size)
        for offset in range(0, step.runs, size):
            if limit.reached():
                return None, "unknown"
            part = replace(step, runs=min(size, step.runs - offset))
            modes = []
            for building, number in locations:
                machine = f"{building}:{number}" if not lightweight else f"preview:{len(jobs)}"
                machines[machine] = building, number
                modes.append(opt.Mode(machine, seconds * part.runs))
            i = model.production(part, opt.Task(tuple(modes)))
            jobs[i] = part
            if not virtual:
                groups[tuple(locations)][i] = 1
    for locations, demands in groups.items():
        capacity = (
            len(demands)
            if observations is None
            else sum(o.free_slots for o in observations if (o.building, o.number) in locations)
        )
        model.resources.append(opt.Cumulative(capacity, demands))

    # Fixed ingredient choices bound each deficit exactly. One optional purchase
    # per stack avoids enumerating individual units even for 99999-run previews.
    slack = {}
    missing = Counter()
    for item, amount in shortage.items():
        if item not in model.starts:
            # Unavailable forge attempts have no material consumption event.
            missing[item] = amount
            continue
        i = model.add(opt.Task((opt.Mode(f"missing:{item}", 1),), optional=True, reward=(-10000 * amount, -1)))
        model.starts[item][i] = amount
        slack[i] = item, amount
    result = model.solve(limit, 64 if lightweight else 3000)
    if result.status in ("unknown", "infeasible"):
        return None, result.status
    for i, (item, amount) in slack.items():
        if result.intervals[i] is not None:
            missing[item] += amount
    scheduled = []
    for i, part in jobs.items():
        interval = result.intervals[i]
        building, number = machines[interval.machine]
        scheduled.append(replace(part, building=building, number=number, start=interval.start, end=interval.end))
    if not lightweight:
        scheduled.sort(key=lambda s: (s.start, s.first_request))
    ready = min((now + s.start for s in scheduled), default=None)
    return Plan(tuple(scheduled), missing, result.status, ready), result.status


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
    capacity_item=None,
    executing=False,
):
    """Times are seconds relative to now, except next_ready_at (ledger wall clock)."""
    now = time.time() if now is None else now
    if observations is not None:
        observations = tuple(observations.values())
    rows = _requests(snapshot, include_equipment)
    options = {"capacity_item": capacity_item, "executing": executing}
    steps, shortage = _translate(snapshot, include_equipment, unavailable, **options)
    budget = limit or opt.TimeLimit(20 if lightweight else 150)
    # Reserve part of the wall-clock budget for a smaller model.
    primary = budget
    if len(rows) > 1 and not lightweight and budget.deadline is not None:
        remaining_ms = max(0, budget.deadline - time.monotonic_ns()) / 1_000_000
        primary = opt.TimeLimit(remaining_ms * 0.8, cancel=budget.reached)
    result, status = _schedule(snapshot, steps, shortage, observations, now, primary, lightweight, excluded)
    if result:
        return result
    # Keep the complete accounting for capacity queries even when only a
    # prefix can be scheduled. Never reset a caller's cancellation/deadline.
    if len(rows) > 1 and not lightweight and not budget.reached():
        prefix = {**snapshot, "requests": rows[: min(3, len(rows) // 2)]}
        subset, gaps = _translate(prefix, include_equipment, unavailable, **options)
        result, status = _schedule(prefix, subset, gaps, observations, now, budget, lightweight, excluded)
        if result and result.steps:
            return replace(result, degradation=1, missing=shortage)
    if lightweight:
        return Plan(tuple(steps), shortage, status, None, 2)
    stock = available_stock(snapshot)
    for step in steps:
        locations = _locations(step, observations, excluded)
        if locations and all(stock[k] >= n for k, n in step.costs().items()):
            building, number = locations[0]
            duration = 1 if building is None else max(1, step.recipe.seconds)
            single = replace(step, runs=1, building=building, number=number, end=duration)
            return Plan((single,), shortage, status, now, 2)
    return Plan((), shortage, status, None, 2)


def select_orders(snapshot, cards, kiln):
    """Reserve prior requests, then optimize whole cards against residual inventory."""
    cards = tuple(cards)
    if not cards:
        return None
    base, _ = _translate(snapshot, False)
    stock = available_stock(snapshot)
    for batch in snapshot["batches"]:
        if "remaining" in batch:
            stock[batch["item"]] += batch["remaining"]
    for step in base:
        stock.subtract({k: n * step.runs for k, n in step.costs().items()})
        if isinstance(step.recipe, HomeRecipe):
            stock[step.item] += step.runs * step.recipe.products[0].count
    stock = +stock
    model = _Model(stock)
    lines = tuple((card.item, card.quantity) for card in cards)
    consumer = "home.submit_orders"
    row = request_row(snapshot["revision"] + 1, VirtualRecipe(lines, consumer), 1, kiln=kiln)
    residual = {"batches": [], "stock": {k: {"last_count": n, "consumed": 0} for k, n in stock.items()}}
    candidates, _ = _expand(residual, [row], {})
    # A rejected card must not reserve the only usable interchangeable stack.
    # Include choices from each card alone as well as the shared expansion.
    variants = {(s.item, s.inputs): s for s in candidates if isinstance(s.recipe, HomeRecipe)}
    if len(lines) > 1 and any(
        len(s.recipe.products) > 1 or any(len(slot.options) > 1 for slot in s.recipe.ingredients)
        for s in variants.values()
    ):
        for line in dict.fromkeys(lines):
            single = {**row, "recipe": {**row["recipe"], "ingredients": (line,)}}
            alternatives, _ = _expand(residual, [single], {})
            for step in alternatives:
                if isinstance(step.recipe, HomeRecipe):
                    key = step.item, step.inputs
                    if key not in variants or variants[key].runs < step.runs:
                        variants[key] = step
    # All events settle at t=1. The recipe graph is acyclic, so final balances
    # suffice for selection. Actual execution uses the timed model above.
    for i, (item, count) in enumerate(lines):
        task = opt.Task((opt.Mode(f"card:{i}", 1),), optional=True, reward=(1, 1 << (len(lines) - i - 1)))
        model.ends[item][model.add(task)] = -count
    products = {s.item for s in variants.values()}
    for step in variants.values():
        left = step.runs
        for item, cost in step.costs().items():
            if item not in products:
                left = min(left, stock[item] // cost)
        chunk = 1
        while left:
            n = min(left, chunk)
            # A positive last column lets solve certify an all-present seed.
            # It cannot change which cards win either board objective.
            task = opt.Task((opt.Mode(f"make:{len(model.tasks)}", 1),), optional=True, reward=(0, 0, 1))
            model.production(replace(step, runs=n), task, balance_only=True)
            left -= n
            chunk *= 2
    result = model.solve(opt.TimeLimit(500), 50000)
    chosen = tuple(line for line, interval in zip(lines, result.intervals, strict=False) if interval is not None)
    return VirtualRecipe(chosen, consumer) if chosen else None
