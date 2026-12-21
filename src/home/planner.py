"""Plan backpack item requests. No screenshots, clocks, or mutable inventory here."""

from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field, replace
from functools import cache
from itertools import combinations, product
from typing import Literal

from src.data.home_buildings import HomeBuilding
from src.data.home_forging import EQUIPMENT_TARGETS_BY_ID, ForgingCandidate
from src.data.home_orders import (
    BACKPACK_ITEMS,
    FOOD_PRIORITIES,
    ITEM_RECIPES,
    PARTICLE_IDS,
    TERMINAL_RECIPES,
    output_ids,
)
from src.data.home_recipes import FORGING_RECIPES_BY_ID, ForgingRecipe, HomeRecipe, Ingredient, IngredientSlot
from src.data.home_tabs import (
    PARTICLES as PARTICLES,
)
from src.data.home_tabs import (
    REGULAR_TABS as REGULAR_TABS,
)
from src.data.home_tabs import (
    CraftKind as CraftKind,
)
from src.data.home_tabs import (
    Order as Order,
)
from src.data.home_tabs import (
    TabKey as TabKey,
)
from src.data.home_tabs import (
    bag_tab_items as bag_tab_items,
)
from src.data.home_tabs import (
    equip_tab_key as equip_tab_key,
)
from src.data.home_tabs import (
    forge_verify_tabs as forge_verify_tabs,
)
from src.data.home_tabs import (
    item_output_tabs as item_output_tabs,
)
from src.data.home_tabs import (
    item_tab_key as item_tab_key,
)
from src.data.home_tabs import (
    item_verify_tabs as item_verify_tabs,
)
from src.data.home_tabs import (
    normalize_bag_tab as normalize_bag_tab,
)
from src.data.home_tabs import (
    recipe_input_tabs as recipe_input_tabs,
)
from src.data.home_tabs import (
    recipe_overlapping_tabs as recipe_overlapping_tabs,
)
from src.data.home_tabs import (
    recursive_forge_tabs as recursive_forge_tabs,
)
from src.data.home_tabs import (
    recursive_item_tabs as recursive_item_tabs,
)


@dataclass(frozen=True, slots=True)
class Batch(Order):
    inputs: tuple[tuple[int, int], ...]

    @property
    def recipe(self):
        return TERMINAL_RECIPES[self.item]

    @property
    def seconds(self):
        return self.recipe.seconds * self.quantity

    def available(self, stock):
        costs = Counter()
        for key, count in self.inputs:
            costs[key] += count
        return min([self.quantity, *(stock.get(i, 0) // cost for i, cost in costs.items())])


@dataclass(slots=True)
class Plan:
    used: Counter[int] = field(default_factory=Counter)
    missing: Counter[int] = field(default_factory=Counter)
    jobs: list[Batch] = field(default_factory=list)
    # Existing end products reserved for delivery, never used as ingredients.
    kept: Counter[int] = field(default_factory=Counter)
    targets: Counter[int] = field(default_factory=Counter)

    @property
    def production(self):
        result = Counter()
        for job in self.jobs:
            result[job.item] += job.quantity
        return result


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


def _food_batches(item, quantity, available, buildings):
    """Choose whole batches on a copy. The regular recursion below books the actual costs."""
    choices = _food_choices(item)
    priority = item in FOOD_PRIORITIES
    mill = buildings is None or HomeBuilding.MILL in buildings
    stock = Counter(available)

    def cost(row, runs):
        # A crop can be needed both directly and as flour in the same dish.
        costs = Counter()
        for option in row:
            key = option.item.item_id
            needed = runs * option.count
            if mill and stock[key] < needed and (raw := _mill_input(key)):
                costs[raw.item.item_id] += (needed - stock[key]) * raw.count
                needed = stock[key]
            costs[key] += needed
        return costs

    def fits(row, runs):
        return all(stock[key] >= n for key, n in cost(row, runs).items())

    def servings(option):
        key = option.item.item_id
        raw = _mill_input(key) if mill else None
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


def plan_items(orders, stock, *, extra=True, kiln=False, buildings=None) -> Plan:
    """Reserve shared materials once. Manual requests specify additional units.

    A board order instead requests an absolute quantity including existing stock.
    Priority requests accept any grade from the same recipe.
    """
    available = Counter(stock)
    plan = Plan()
    for order in orders:
        if order.quantity <= 0:
            raise ValueError("Quantity must be positive")
        plan.targets[order.item] += order.quantity
    if not extra:
        plan.kept = available & plan.targets
        plan.targets -= plan.kept
        available -= plan.kept

    batches = Counter()

    def require(item, quantity, parents):
        if parents:
            used = min(available[item], quantity)
            if used:
                available[item] -= used
                plan.used[item] += used
                quantity -= used
        if not quantity:
            return
        recipe = TERMINAL_RECIPES.get(item)
        if (
            not recipe
            or item in parents
            or ((parents or not extra) and not kiln and HomeBuilding.ELEMENTAL_KILN in recipe.buildings)
            or (buildings is not None and not any(b in buildings for b in recipe.buildings))
        ):
            plan.missing[item] += quantity
            return
        if len(recipe.products) > 1:
            for row, runs in _food_batches(item, quantity, available, buildings):
                selected = iter(row)
                inputs = []
                for slot in recipe.ingredients:
                    option = next(selected) if slot.affects_quality else slot.options[0]
                    key = option.item.item_id
                    require(key, option.count * runs, parents | {item})
                    inputs.append((key, option.count))
                batches[item, tuple(inputs)] += runs
            return
        inputs = []
        for slot in recipe.ingredients:
            first = slot.options[0]
            if first.item.item_type == 10:
                key, cost = PARTICLES, first.count
                plan.used[key] += cost * quantity
                if key in stock:
                    short = max(0, cost * quantity - available[key])
                    if short:
                        plan.missing[key] += short
                    available[key] = max(0, available[key] - cost * quantity)
            elif slot.material_group:
                # Allocate interchangeable woods and herbs after all fixed costs.
                inputs.append(None)
                continue
            else:
                key, cost = first.item.item_id, first.count
                require(key, cost * quantity, parents | {item})
            inputs.append((key, cost))
        batches[item, tuple(inputs)] += quantity

    for item, quantity in sorted(plan.targets.items(), key=lambda pair: pair[0] in FOOD_PRIORITIES):
        require(item, quantity, set())

    for (item, inputs), quantity in batches.items():
        # Split only at a change of ingredient, never once per unit requested.
        while quantity:
            count = quantity
            chosen = list(inputs)
            costs = Counter()
            missing = Counter()
            for index, slot in enumerate(TERMINAL_RECIPES[item].ingredients):
                if inputs[index] is not None:
                    continue
                option = next(
                    (o for o in slot.options if available[o.item.item_id] - costs[o.item.item_id] >= o.count), None
                )
                if option is None:
                    first = slot.options[0]
                    missing[first.item.item_id] += first.count
                    chosen[index] = (first.item.item_id, first.count)
                    continue
                key = option.item.item_id
                chosen[index] = key, option.count
                costs[key] += option.count
                count = min(count, available[key] // costs[key])
            for key, cost in costs.items():
                available[key] -= count * cost
                plan.used[key] += count * cost
            for key, cost in missing.items():
                plan.missing[key] += count * cost
            plan.jobs.append(Batch(item, count, tuple(chosen)))
            quantity -= count
    return plan


def plan_orders(orders, stock, *, kiln=False, buildings=None):
    """Choose the most complete cards (at most 15), retaining board order on ties."""

    def candidate(cards):
        return plan_items(cards, stock, extra=False, kiln=kiln, buildings=buildings)

    possible = [o for o in orders if o.quantity > 0 and not candidate([o]).missing]
    for size in range(len(possible), 0, -1):
        for group in combinations(possible, size):
            plan = candidate(group)
            if not plan.missing:
                return list(group), plan
    return [], Plan()


def _binary_max(feasible: Callable[[int], bool], limit: int) -> int:
    if limit <= 0 or not feasible(1):
        return 0
    low = high = 1
    while high < limit:
        probe = min(limit, high * 2)
        if feasible(probe):
            low = high = probe
        else:
            high = probe
            break
    else:
        return low
    while low + 1 < high:
        mid = (low + high) // 2
        if feasible(mid):
            low = mid
        else:
            high = mid
    return low


def max_item_quantity(item: int, stock, *, kiln: bool = False, limit: int = 99999) -> int:
    """Return the maximum additional quantity of ``item`` craftable from ``stock``, including elemental particles."""
    if item not in TERMINAL_RECIPES or limit <= 0:
        return 0
    available = Counter(stock)
    if PARTICLES not in available:
        available[PARTICLES] = sum(available[pid] for pid in PARTICLE_IDS)
    return _binary_max(lambda n: not plan_items([Order(item, n)], available, kiln=kiln).missing, limit)


def _split_forging_slots(
    recipe: ForgingRecipe,
) -> tuple[list[IngredientSlot], list[Ingredient], list[IngredientSlot], list[IngredientSlot]] | None:
    particle_slots = [s for s in recipe.ingredients if all(o.item.item_type == 10 for o in s.options)]
    fixed_slots = [s.options[0] for s in recipe.ingredients if len(s.options) == 1 and s.options[0].item.item_type == 3]
    multi_slots = [
        s for s in recipe.ingredients if len(s.options) > 1 and all(o.item.item_type == 3 for o in s.options)
    ]
    if len(particle_slots) + len(fixed_slots) + len(multi_slots) != len(recipe.ingredients):
        return None
    raw_multi = [s for s in multi_slots if all(o.item.item_id not in TERMINAL_RECIPES for o in s.options)]
    craft_multi = [s for s in multi_slots if any(o.item.item_id in TERMINAL_RECIPES for o in s.options)]
    return particle_slots, fixed_slots, raw_multi, craft_multi


def _merge_forging_plan(target: Plan, part: Plan, remaining: Counter[int]) -> None:
    target.used.update(part.kept)
    target.used.update(part.used)
    target.jobs.extend(part.jobs)
    target.missing.update(part.missing)
    remaining.subtract(part.kept)
    remaining.subtract(part.used)


def _max_option_crafts(option: Ingredient, stock: Counter[int], limit: int) -> int:
    item_id = option.item.item_id
    count = option.count
    if limit <= 0:
        return 0
    if item_id not in TERMINAL_RECIPES:
        return min(limit, stock[item_id] // count)
    return _binary_max(
        lambda k: not plan_items([Order(item_id, k * count)], stock, extra=False, kiln=False).missing,
        limit,
    )


def _plan_craft_slots(
    fixed_orders: list[Order],
    craft_slots: list[IngredientSlot],
    quantity: int,
    remaining: Counter[int],
) -> Plan:
    """Solve craftable forging slots exactly so max/preview is strictly monotonic."""
    if not craft_slots:
        return plan_items(fixed_orders, remaining, extra=False, kiln=False) if fixed_orders else Plan()

    # After reserving fixed-slot inputs, evaluate exact convex breakpoints for each craftable multi-slot.
    rem_for_bounds = remaining
    if fixed_orders:
        fixed_probe = plan_items(fixed_orders, remaining, extra=False, kiln=False)
        if not fixed_probe.missing:
            rem_for_bounds = remaining.copy()
            rem_for_bounds.subtract(fixed_probe.kept)
            rem_for_bounds.subtract(fixed_probe.used)

    def slot_allocations(slot: IngredientSlot) -> list[list[Order]]:
        options = slot.options
        if len(options) == 2:
            o0, o1 = options
            c0, c1 = o0.count, o1.count
            s0, s1 = rem_for_bounds[o0.item.item_id], rem_for_bounds[o1.item.item_id]
            max0 = _max_option_crafts(o0, rem_for_bounds, quantity)
            max1 = _max_option_crafts(o1, rem_for_bounds, quantity)
            lo, hi = max(0, quantity - max1), min(quantity, max0)
            if lo <= hi:
                raw_k0 = {
                    lo,
                    hi,
                    s0 // c0,
                    (s0 + c0 - 1) // c0,
                    quantity - s1 // c1,
                    quantity - (s1 + c1 - 1) // c1,
                }
                ks = sorted(k for k in raw_k0 if lo <= k <= hi)
            else:
                raw_k0 = {
                    0,
                    quantity,
                    min(quantity, max0),
                    max(0, quantity - max1),
                    min(quantity, s0 // c0),
                    max(0, quantity - s1 // c1),
                }
                ks = sorted(k for k in raw_k0 if 0 <= k <= quantity)
            out: list[list[Order]] = []
            for k0 in ks:
                k1 = quantity - k0
                orders: list[Order] = []
                if k0:
                    orders.append(Order(o0.item.item_id, k0 * c0))
                if k1:
                    orders.append(Order(o1.item.item_id, k1 * c1))
                out.append(orders)
            return out

        # General bounded enumeration for 3+ craftable options in a single slot.
        caps = [_max_option_crafts(o, rem_for_bounds, quantity) for o in options]
        out = []

        def dfs(idx: int, left: int, acc: list[Order]) -> None:
            if len(out) >= 64:
                return
            if idx == len(options) - 1:
                if left <= caps[idx]:
                    row = [*acc, Order(options[idx].item.item_id, left * options[idx].count)] if left else list(acc)
                    out.append(row)
                return
            opt = options[idx]
            cap = min(left, caps[idx])
            s = rem_for_bounds[opt.item.item_id]
            choices = sorted({0, cap, s // opt.count, (s + opt.count - 1) // opt.count} & set(range(cap + 1)))
            for k in choices:
                next_acc = [*acc, Order(opt.item.item_id, k * opt.count)] if k else list(acc)
                dfs(idx + 1, left - k, next_acc)

        dfs(0, quantity, [])
        if not out:
            out.append([Order(options[0].item.item_id, quantity * options[0].count)])
        return out

    best_plan: Plan | None = None
    best_rank: tuple[int, int, int] | None = None
    for idx, combo in enumerate(product(*(slot_allocations(s) for s in craft_slots))):
        orders = list(fixed_orders)
        for part_orders in combo:
            orders.extend(part_orders)
        candidate = plan_items(orders, remaining, extra=False, kiln=False)
        rank = (candidate.missing.total(), candidate.production.total(), idx)
        if best_rank is None or rank < best_rank:
            best_rank = rank
            best_plan = candidate
            if rank[:2] == (0, 0):
                break
    return best_plan if best_plan is not None else Plan()


def plan_forging(recipe: ForgingRecipe, quantity: int, stock) -> Plan:
    """Plan material consumption and exact recursive sub-crafting for ``quantity`` crafts of ``recipe``."""
    if quantity <= 0:
        raise ValueError("Quantity must be positive")
    split = _split_forging_slots(recipe)
    if split is None:
        return Plan()
    particle_slots, fixed_slots, raw_multi, craft_multi = split
    remaining = Counter(stock)
    plan = Plan()

    for slot in (*particle_slots, *raw_multi):
        need = quantity
        for opt in slot.options:
            item_id = opt.item.item_id
            have = min(need, remaining[item_id] // opt.count)
            if have:
                used = have * opt.count
                remaining[item_id] -= used
                plan.used[item_id] += used
                need -= have
                if not need:
                    break
        if need:
            first = slot.options[0]
            item_id = first.item.item_id
            total = first.count * need
            used = min(remaining[item_id], total)
            if used:
                remaining[item_id] -= used
                plan.used[item_id] += used
            plan.missing[item_id] += total - used

    fixed_orders = [Order(opt.item.item_id, opt.count * quantity) for opt in fixed_slots]
    if fixed_orders or craft_multi:
        _merge_forging_plan(plan, _plan_craft_slots(fixed_orders, craft_multi, quantity, remaining), remaining)
    return plan


def max_ready_forging_quantity(recipe: ForgingRecipe, stock, *, limit: int = 999) -> int:
    """Return the maximum number of ``recipe`` crafts immediately ready in ``stock`` without sub-crafting."""
    if limit <= 0:
        return 0
    available = Counter(stock)

    def feasible(n: int) -> bool:
        rem = Counter(available)
        for slot in recipe.ingredients:
            need = n
            for opt in slot.options:
                have = min(need, rem[opt.item.item_id] // opt.count)
                if have:
                    rem[opt.item.item_id] -= have * opt.count
                    need -= have
                    if not need:
                        break
            if need:
                return False
        return True

    return _binary_max(feasible, limit)


def max_forging_quantity(recipe: ForgingRecipe, stock, *, limit: int = 999) -> int:
    """Return the maximum number of ``recipe`` crafts supported by ``stock``, recursively crafting backpack inputs."""
    if limit <= 0:
        return 0
    split = _split_forging_slots(recipe)
    if split is None:
        return 0
    particle_slots, _, raw_multi, _ = split
    available = Counter(stock)
    upper = limit
    for slot in (*particle_slots, *raw_multi):
        upper = min(upper, sum(available[opt.item.item_id] // opt.count for opt in slot.options))
    if upper <= 0:
        return 0
    return _binary_max(lambda n: not plan_forging(recipe, n, available).missing, upper)


def plan_equipment(item: int, quantity: int, stock, *, skip_recipes: Collection[str] = ()) -> Plan:
    """Plan materials for ``quantity`` crafts of ``item`` using its best non-skipped forging recipe."""
    cand = select_forging_candidate(item, skip_recipes=skip_recipes)
    if cand is None:
        raise ValueError(f"Invalid equipment target: {item}")
    plan = plan_forging(cand.recipe, quantity, stock)
    plan.targets[item] = quantity
    return plan


def max_equipment_quantity(item: int, stock, *, limit: int = 999, skip_recipes: Collection[str] = ()) -> int:
    """Return max craftable quantity for ``item`` using its best non-skipped forging recipe."""
    cand = select_forging_candidate(item, skip_recipes=skip_recipes)
    if cand is None or limit <= 0:
        return 0
    return max_forging_quantity(cand.recipe, stock, limit=limit)


def plan_item_direct(item: int, quantity: int, stock, *, skip_slots: Collection[int] = ()) -> Plan:
    """Plan direct single-layer ingredients for ``item`` without expanding craftable intermediates."""
    if quantity <= 0:
        raise ValueError("Quantity must be positive")
    plan = Plan()
    plan.targets[item] = quantity
    recipe = TERMINAL_RECIPES.get(item)
    if recipe is None:
        plan.missing[item] = quantity
        return plan

    skipped = set(skip_slots)
    available = Counter(stock)
    if PARTICLES not in available:
        available[PARTICLES] = sum(available[pid] for pid in PARTICLE_IDS)

    if len(recipe.products) > 1:
        # buildings=() disables mill sub-crafting so only ready ingredients are considered.
        for row, runs in _food_batches(item, quantity, available, ()):
            selected = iter(row)
            inputs = []
            for slot_index, slot in enumerate(recipe.ingredients):
                option = next(selected) if slot.affects_quality else slot.options[0]
                if slot_index in skipped:
                    continue
                key = option.item.item_id
                need = option.count * runs
                used = min(available[key], need)
                if used:
                    available[key] -= used
                    plan.used[key] += used
                if used < need:
                    plan.missing[key] += need - used
                inputs.append((key, option.count))
            plan.jobs.append(Batch(item, runs, tuple(inputs)))
        return plan

    fixed_inputs: list[tuple[int, int] | None] = []
    for slot_index, slot in enumerate(recipe.ingredients):
        if slot_index in skipped:
            fixed_inputs.append(None)
            continue
        first = slot.options[0]
        if first.item.item_type == 10:
            key, cost = PARTICLES, first.count
            need = cost * quantity
            plan.used[key] += need
            short = max(0, need - available[key])
            if short:
                plan.missing[key] += short
            available[key] = max(0, available[key] - need)
            fixed_inputs.append((key, cost))
        elif slot.material_group:
            fixed_inputs.append(None)
        else:
            key, cost = first.item.item_id, first.count
            need = cost * quantity
            used = min(available[key], need)
            if used:
                available[key] -= used
                plan.used[key] += used
            if used < need:
                plan.missing[key] += need - used
            fixed_inputs.append((key, cost))

    remaining_qty = quantity
    while remaining_qty:
        count = remaining_qty
        chosen = list(fixed_inputs)
        costs: Counter[int] = Counter()
        missing: Counter[int] = Counter()
        for index, slot in enumerate(recipe.ingredients):
            if index in skipped or fixed_inputs[index] is not None:
                continue
            option = next(
                (o for o in slot.options if available[o.item.item_id] - costs[o.item.item_id] >= o.count), None
            )
            if option is None:
                first = slot.options[0]
                missing[first.item.item_id] += first.count
                chosen[index] = (first.item.item_id, first.count)
                continue
            key = option.item.item_id
            chosen[index] = (key, option.count)
            costs[key] += option.count
            count = min(count, available[key] // costs[key])
        for key, cost in costs.items():
            available[key] -= count * cost
            plan.used[key] += count * cost
        for key, cost in missing.items():
            plan.missing[key] += count * cost
        plan.jobs.append(Batch(item, count, tuple(entry for entry in chosen if entry is not None)))
        remaining_qty -= count
    return plan


def max_ready_item_quantity(item: int, stock, *, limit: int = 99999) -> int:
    """Return max runs of ``item`` craftable directly from ready ``stock`` without sub-crafting."""
    if item not in TERMINAL_RECIPES or limit <= 0:
        return 0
    available = Counter(stock)
    if PARTICLES not in available:
        available[PARTICLES] = sum(available[pid] for pid in PARTICLE_IDS)
    return _binary_max(lambda n: not plan_item_direct(item, n, available).missing, limit)


def plan_forging_direct(
    recipe: ForgingRecipe,
    quantity: int,
    stock,
    *,
    skip_slots: Collection[int] = (),
) -> Plan:
    """Plan direct single-layer consumption for ``quantity`` crafts of ``recipe`` without sub-crafting."""
    if quantity <= 0:
        raise ValueError("Quantity must be positive")
    skipped = set(skip_slots)
    remaining = Counter(stock)
    plan = Plan()
    for slot_index, slot in enumerate(recipe.ingredients):
        if slot_index in skipped:
            continue
        need = quantity
        for opt in slot.options:
            item_id = opt.item.item_id
            have = min(need, remaining[item_id] // opt.count)
            if have:
                used = have * opt.count
                remaining[item_id] -= used
                plan.used[item_id] += used
                need -= have
                if not need:
                    break
        if need:
            first = slot.options[0]
            item_id = first.item.item_id
            total = first.count * need
            used = min(remaining[item_id], total)
            if used:
                remaining[item_id] -= used
                plan.used[item_id] += used
            plan.missing[item_id] += total - used
    return plan


def select_forging_candidate(
    item: int,
    *,
    skip_recipes: Collection[str] = (),
) -> ForgingCandidate | None:
    """Choose the highest-priority non-skipped forging candidate for ``item``."""
    target = EQUIPMENT_TARGETS_BY_ID.get(item)
    if target is None:
        return None
    for cand in target.candidates:
        if cand.recipe_key not in skip_recipes:
            return cand
    return None


def plan_equipment_direct(item: int, quantity: int, stock, *, skip_recipes: Collection[str] = ()) -> Plan:
    """Plan direct single-layer materials for ``quantity`` crafts of ``item`` without sub-crafting."""
    cand = select_forging_candidate(item, skip_recipes=skip_recipes)
    if cand is None:
        raise ValueError(f"Invalid equipment target: {item}")
    plan = plan_forging_direct(cand.recipe, quantity, stock)
    plan.targets[item] = quantity
    return plan


def max_ready_equipment_quantity(
    item: int,
    stock,
    *,
    limit: int = 999,
    skip_recipes: Collection[str] = (),
) -> int:
    """Return max direct runs of ``item`` from ready ``stock`` without sub-crafting."""
    cand = select_forging_candidate(item, skip_recipes=skip_recipes)
    if cand is None or limit <= 0:
        return 0
    return max_ready_forging_quantity(cand.recipe, stock, limit=limit)


@dataclass(frozen=True, slots=True)
class RequestSpec:
    """Immutable view of one pending request passed from ledger into the pure planner."""

    id: str
    kind: CraftKind
    target: int
    remaining: int
    verify_output: bool = True
    kiln: bool = False
    awaiting_baseline: bool = False
    baseline: int | None = None
    locked_recipes: tuple[str, ...] = ()
    source: str = "manual"


@dataclass(frozen=True, slots=True)
class PlannedJob:
    """One dispatchable crafting or forging batch produced by the planner."""

    kind: CraftKind
    target: int
    recipe_id: int
    recipe_key: str
    buildings: tuple[HomeBuilding, ...]
    quantity: int
    inputs: tuple[tuple[int, int], ...]
    slot_mode: Literal["batch", "unit"]
    verify_output: bool
    request_ids: tuple[str, ...] = ()
    verify_tabs: frozenset[TabKey] = frozenset()
    seconds_per_unit: int = 0
    batch_limit: int | None = None
    direct_run: bool = False
    constrained_by_delivery: bool = False
    delivery_capped: bool = False

    @property
    def recipe(self) -> HomeRecipe | ForgingRecipe:
        if self.kind == "equip":
            return FORGING_RECIPES_BY_ID[self.recipe_id]
        return TERMINAL_RECIPES[self.target]

    @property
    def seconds(self) -> int:
        return self.seconds_per_unit * self.quantity

    def available(self, stock) -> int:
        if self.direct_run and not self.constrained_by_delivery:
            return self.quantity
        costs: Counter[int] = Counter()
        for key, count in self.inputs:
            costs[key] += count
        if not costs:
            return self.quantity
        return min([self.quantity, *(stock.get(i, 0) // cost for i, cost in costs.items())])


@dataclass(slots=True)
class ExecutionPlan:
    """Unified output of planning across regular items, equipment, and delivery reservations."""

    used: Counter[int] = field(default_factory=Counter)
    missing: Counter[int] = field(default_factory=Counter)
    jobs: list[PlannedJob] = field(default_factory=list)
    targets: Counter[int] = field(default_factory=Counter)
    equip_targets: Counter[int] = field(default_factory=Counter)
    needed_fresh_tabs: set[TabKey] = field(default_factory=set)
    needed_equip_ids: set[int] = field(default_factory=set)
    blocked_request_ids: set[str] = field(default_factory=set)
    locked_request_ids: set[str] = field(default_factory=set)

    @property
    def item_production(self) -> Counter[int]:
        result: Counter[int] = Counter()
        for job in self.jobs:
            if job.kind == "item":
                result[job.target] += job.quantity
        return result


def _batch_to_planned_job(
    batch: Batch,
    *,
    request_ids: tuple[str, ...],
    verify_output: bool,
    recipe_key: str = "",
    direct_run: bool = False,
    constrained_by_delivery: bool = False,
    delivery_capped: bool = False,
) -> PlannedJob:
    recipe = TERMINAL_RECIPES[batch.item]
    return PlannedJob(
        kind="item",
        target=batch.item,
        recipe_id=recipe.recipe_id,
        recipe_key=recipe_key,
        buildings=recipe.buildings,
        quantity=batch.quantity,
        inputs=batch.inputs,
        slot_mode="batch",
        verify_output=verify_output,
        request_ids=request_ids,
        verify_tabs=item_verify_tabs(batch.item, batch.inputs) if verify_output else frozenset(),
        seconds_per_unit=recipe.seconds,
        batch_limit=recipe.batch_limit,
        direct_run=direct_run,
        constrained_by_delivery=constrained_by_delivery,
        delivery_capped=delivery_capped,
    )


def _plan_forging_batches(
    recipe: ForgingRecipe,
    stock: Counter[int],
    *,
    limit: int,
    active_slots: set[int] | None = None,
) -> tuple[list[tuple[int, tuple[tuple[int, int], ...]]], Counter[int]]:
    """Split forging runs into single-option-per-slot batches so no batch mixes options or breaches reservations."""
    if limit <= 0:
        return [], Counter()
    rem = stock.copy()
    slot_indices = [i for i in range(len(recipe.ingredients)) if active_slots is None or i in active_slots]
    if not slot_indices:
        return [(limit, ())], Counter()
    indexed_options = [
        [(opt_idx, opt) for opt_idx, opt in enumerate(recipe.ingredients[i].options)] for i in slot_indices
    ]
    batches: list[tuple[int, tuple[tuple[int, int], ...]]] = []
    used: Counter[int] = Counter()
    remaining_limit = limit

    while remaining_limit > 0:
        best_qty = 0
        best_rank: tuple[int, ...] = ()
        best_inputs: tuple[tuple[int, int], ...] = ()
        best_costs: Counter[int] = Counter()
        for combo in product(*indexed_options):
            costs: Counter[int] = Counter()
            for _, opt in combo:
                costs[opt.item.item_id] += opt.count
            qty = min([remaining_limit, *(rem[k] // c for k, c in costs.items())])
            if qty <= 0:
                continue
            # Prefer larger single-click batch, breaking ties toward earlier default options.
            rank = (qty, *(-opt_idx for opt_idx, _ in combo))
            if qty > best_qty or (qty == best_qty and rank > best_rank):
                best_qty = qty
                best_rank = rank
                best_inputs = tuple((opt.item.item_id, opt.count) for _, opt in combo)
                best_costs = costs
        if best_qty <= 0:
            break
        batches.append((best_qty, best_inputs))
        for k, c in best_costs.items():
            spent = best_qty * c
            rem[k] -= spent
            used[k] += spent
        remaining_limit -= best_qty
    return batches, used


def _plan_item_overlap_batches(
    item: int,
    stock: Counter[int],
    *,
    limit: int,
    overlap_slots: set[int],
) -> tuple[list[tuple[int, tuple[tuple[int, int], ...]]], Counter[int]]:
    """Constrain only delivery-overlapping slots for an unverified item without requiring unscanned tabs."""
    if limit <= 0:
        return [], Counter()
    recipe = TERMINAL_RECIPES[item]
    rem = stock.copy()
    batches: list[tuple[int, tuple[tuple[int, int], ...]]] = []
    used: Counter[int] = Counter()
    remaining_limit = limit

    while remaining_limit > 0:
        costs: Counter[int] = Counter()
        priority_slots: list[IngredientSlot] = []
        chosen: list[tuple[int, int]] = []
        qty = remaining_limit
        feasible = True
        exact_grade = BACKPACK_ITEMS[item].grade if item not in FOOD_PRIORITIES and len(recipe.products) > 1 else 0
        for idx in sorted(overlap_slots):
            slot = recipe.ingredients[idx]
            if item in FOOD_PRIORITIES and slot.affects_quality:
                # Native high/low food priority can draw from any grade; cap by aggregate non-reserved total.
                total_avail = sum(max(0, rem[o.item.item_id]) for o in slot.options)
                unit_cost = slot.options[0].count
                possible = total_avail // unit_cost
                if possible <= 0:
                    feasible = False
                    break
                qty = min(qty, possible)
                priority_slots.append(slot)
                continue
            candidates = (
                tuple(o for o in slot.options if o.grade == exact_grade)
                if exact_grade and slot.affects_quality
                else slot.options
            )
            if not candidates:
                feasible = False
                break
            best_opt = max(
                enumerate(candidates),
                key=lambda pair: (
                    rem[pair[1].item.item_id] // (costs[pair[1].item.item_id] + pair[1].count),
                    -pair[0],
                ),
            )[1]
            key = best_opt.item.item_id
            new_cost = costs[key] + best_opt.count
            possible = rem[key] // new_cost
            if possible <= 0:
                feasible = False
                break
            chosen.append((key, best_opt.count))
            costs[key] = new_cost
            qty = min(qty, possible)
        if not feasible or qty <= 0:
            break
        batches.append((qty, tuple(chosen)))
        for k, c in costs.items():
            spent = qty * c
            rem[k] -= spent
            used[k] += spent
        for slot in priority_slots:
            need = qty * slot.options[0].count
            ordered = tuple(reversed(slot.options)) if FOOD_PRIORITIES[item] == "high" else slot.options
            for o in ordered:
                take = min(need, max(0, rem[o.item.item_id]))
                if take:
                    rem[o.item.item_id] -= take
                    used[o.item.item_id] += take
                    need -= take
                    if not need:
                        break
        remaining_limit -= qty
    return batches, used


def _combined_request_ids(jobs: Sequence[Batch], requests: Sequence[RequestSpec]) -> list[tuple[str, ...]]:
    """Attribute each batch in a combined plan only to requests that directly or transitively depend on it."""
    by_target: defaultdict[int, list[str]] = defaultdict(list)
    for req in requests:
        by_target[req.target].append(req.id)
    consumers: defaultdict[int, set[int]] = defaultdict(set)
    for batch in jobs:
        for key, _ in batch.inputs:
            consumers[key].add(batch.item)

    result: list[tuple[str, ...]] = []
    for batch in jobs:
        seen_items: set[int] = {batch.item}
        stack = [batch.item]
        req_ids: list[str] = []
        while stack:
            cur = stack.pop()
            for rid in by_target.get(cur, ()):
                if rid not in req_ids:
                    req_ids.append(rid)
            for parent in consumers.get(cur, ()):
                if parent not in seen_items:
                    seen_items.add(parent)
                    stack.append(parent)
        result.append(tuple(req_ids))
    return result


def _debit_stock(available: Counter[int], used: Counter[int], particle_pool: int) -> int:
    available.subtract(used)
    for key in list(available):
        if key != PARTICLES and available[key] <= 0:
            del available[key]
    spent_particles = used.get(PARTICLES, 0) + sum(used.get(pid, 0) for pid in PARTICLE_IDS)
    particle_pool = max(0, particle_pool - spent_particles)
    available[PARTICLES] = particle_pool
    return particle_pool


def _merge_verified_item_jobs(jobs: list[PlannedJob]) -> list[PlannedJob]:
    """Merge identical verified item jobs (including shared equipment intermediates) into one batch."""
    merged: list[PlannedJob] = []
    index_by_key: dict[tuple[int, tuple[tuple[int, int], ...]], int] = {}
    for job in jobs:
        if job.kind == "item" and job.verify_output and not job.direct_run and not job.constrained_by_delivery:
            key = (job.target, job.inputs)
            if key in index_by_key:
                idx = index_by_key[key]
                prev = merged[idx]
                merged[idx] = replace(
                    prev,
                    quantity=prev.quantity + job.quantity,
                    request_ids=tuple(dict.fromkeys((*prev.request_ids, *job.request_ids))),
                    verify_tabs=prev.verify_tabs | job.verify_tabs,
                    recipe_key=prev.recipe_key if prev.recipe_key == job.recipe_key else "",
                )
                continue
            index_by_key[key] = len(merged)
        merged.append(job)
    return merged


def build_execution_plan(
    requests: Sequence[RequestSpec],
    stock: Counter[int],
    delivery: Counter[int],
    *,
    tab_fresh: Callable[[TabKey], bool] = lambda _: True,
    equip_fresh: Callable[[int], bool] | None = None,
    particles: int | None = None,
    include_equipment: bool = True,
    forge_wave_limit: int | None = 4,
    check_freshness: bool = True,
    delivery_needs_fresh: bool = False,
    reserve_full_equipment: bool = False,
) -> ExecutionPlan:
    """Plan dispatchable item and equipment jobs in FIFO order (board orders first) with shared-intermediate merging."""
    plan = ExecutionPlan()
    equip_is_fresh = (lambda eid: tab_fresh(equip_tab_key(eid))) if equip_fresh is None else equip_fresh
    available = stock - delivery
    particle_pool = sum(available[pid] for pid in PARTICLE_IDS) if particles is None else max(0, particles)
    available[PARTICLES] = particle_pool

    if check_freshness and delivery_needs_fresh and delivery:
        for key in delivery:
            for tab in item_output_tabs(key):
                if not tab_fresh(tab):
                    plan.needed_fresh_tabs.add(tab)

    active = [r for r in requests if r.remaining > 0 and (include_equipment or r.kind == "item")]
    ordered = sorted(active, key=lambda r: 0 if r.source == "board" else 1)

    # 1. Record all targets and collect every stale tab up front so one backpack visit refreshes all needed tabs.
    ready: list[RequestSpec] = []
    for req in ordered:
        if req.kind == "item":
            plan.targets[req.target] += req.remaining
            if req.verify_output:
                if check_freshness:
                    needed = recursive_item_tabs(req.target, kiln=req.kiln)
                    stale_tabs = {tab for tab in needed if not tab_fresh(tab)}
                    if req.awaiting_baseline:
                        stale_tabs.update(item_output_tabs(req.target))
                    if stale_tabs:
                        plan.needed_fresh_tabs.update(stale_tabs)
                        continue
            else:
                overlap_tabs = recipe_overlapping_tabs(TERMINAL_RECIPES[req.target], delivery)
                if overlap_tabs and check_freshness:
                    stale_tabs = {tab for tab in overlap_tabs if not tab_fresh(tab)}
                    if stale_tabs:
                        plan.needed_fresh_tabs.update(stale_tabs)
                        continue
            ready.append(req)
        else:
            plan.equip_targets[req.target] += req.remaining
            target = EQUIPMENT_TARGETS_BY_ID[req.target]
            candidates = [c for c in target.candidates if c.recipe_key not in req.locked_recipes]
            if not candidates:
                plan.locked_request_ids.add(req.id)
                plan.blocked_request_ids.add(req.id)
                continue
            if not req.verify_output:
                overlap_tabs = recipe_overlapping_tabs(candidates[0].recipe, delivery)
                if overlap_tabs and check_freshness:
                    stale_tabs = {tab for tab in overlap_tabs if not tab_fresh(tab)}
                    if stale_tabs:
                        plan.needed_fresh_tabs.update(stale_tabs)
                        continue
            elif check_freshness:
                equip_tab = equip_tab_key(req.target)
                needed_eq: set[TabKey] = set()
                for cand in candidates:
                    needed_eq.update(recursive_forge_tabs(cand.recipe.recipe_id, req.target))
                stale_tabs = {tab for tab in needed_eq if tab[0] != "equip" and not tab_fresh(tab)}
                if not equip_is_fresh(req.target) or req.awaiting_baseline or req.baseline is None:
                    stale_tabs.add(equip_tab)
                if stale_tabs:
                    plan.needed_fresh_tabs.update(stale_tabs)
                    if equip_tab in stale_tabs:
                        plan.needed_equip_ids.add(req.target)
                    continue
            ready.append(req)

    # 2. Plan ready requests in FIFO order, combining contiguous verified item runs and merging shared intermediates.
    idx = 0
    while idx < len(ready):
        req = ready[idx]
        if req.kind == "item" and req.verify_output:
            run_end = idx + 1
            while run_end < len(ready) and ready[run_end].kind == "item" and ready[run_end].verify_output:
                run_end += 1
            run = sorted(ready[idx:run_end], key=lambda r: r.target in FOOD_PRIORITIES)
            idx = run_end
            if len({r.kiln for r in run}) == 1:
                combined = plan_items([Order(r.target, r.remaining) for r in run], available, kiln=run[0].kiln)
                if not combined.missing:
                    batch_rids = _combined_request_ids(combined.jobs, run)
                    plan.used.update(combined.used)
                    for batch, rids in zip(combined.jobs, batch_rids, strict=True):
                        plan.jobs.append(_batch_to_planned_job(batch, request_ids=rids, verify_output=True))
                    particle_pool = _debit_stock(available, combined.used, particle_pool)
                    continue
            for item_req in run:
                part = plan_items([Order(item_req.target, item_req.remaining)], available, kiln=item_req.kiln)
                plan.missing.update(part.missing)
                if part.missing:
                    plan.blocked_request_ids.add(item_req.id)
                    continue
                plan.used.update(part.used)
                for batch in part.jobs:
                    plan.jobs.append(_batch_to_planned_job(batch, request_ids=(item_req.id,), verify_output=True))
                particle_pool = _debit_stock(available, part.used, particle_pool)
            continue

        idx += 1
        if req.kind == "item":
            # Direct (unverified) ordinary item: skip intermediate expansion; only constrain delivery-overlapping slots.
            recipe = TERMINAL_RECIPES[req.target]
            overlap_tabs = recipe_overlapping_tabs(recipe, delivery)
            if overlap_tabs:
                overlap_slots = {
                    slot_i
                    for slot_i, slot in enumerate(recipe.ingredients)
                    if any(o.item.item_id in delivery for o in slot.options)
                }
                batches, used = _plan_item_overlap_batches(
                    req.target, available, limit=req.remaining, overlap_slots=overlap_slots
                )
                allowed = sum(qty for qty, _ in batches)
                if allowed <= 0:
                    part = plan_item_direct(req.target, req.remaining, available)
                    plan.missing.update(part.missing)
                    plan.blocked_request_ids.add(req.id)
                    continue
                pre_available = available.copy() if len(recipe.products) > 1 else None
                plan.used.update(used)
                particle_pool = _debit_stock(available, used, particle_pool)
                if len(overlap_slots) < len(recipe.ingredients):
                    if pre_available is not None:
                        est = plan_item_direct(req.target, allowed, pre_available, skip_slots=overlap_slots)
                        extra_used = Counter(
                            {k: min(available[k], v) for k, v in est.used.items() if min(available[k], v) > 0}
                        )
                    else:
                        extra_used = plan_item_direct(req.target, allowed, available, skip_slots=overlap_slots).used
                    if extra_used:
                        plan.used.update(extra_used)
                        particle_pool = _debit_stock(available, extra_used, particle_pool)
                capped = allowed < req.remaining
                for qty, inputs in batches:
                    plan.jobs.append(
                        _batch_to_planned_job(
                            Batch(req.target, qty, inputs),
                            request_ids=(req.id,),
                            verify_output=False,
                            direct_run=True,
                            constrained_by_delivery=True,
                            delivery_capped=capped,
                        )
                    )
            else:
                est = plan_item_direct(req.target, req.remaining, available)
                if est.used:
                    plan.used.update(est.used)
                    particle_pool = _debit_stock(available, est.used, particle_pool)
                particle_inputs = tuple(
                    (PARTICLES, slot.options[0].count)
                    for slot in recipe.ingredients
                    if all(o.item.item_type == 10 for o in slot.options)
                )
                plan.jobs.append(
                    _batch_to_planned_job(
                        Batch(req.target, req.remaining, particle_inputs),
                        request_ids=(req.id,),
                        verify_output=False,
                        direct_run=True,
                        constrained_by_delivery=False,
                    )
                )
            continue

        # Equipment request (verified or direct).
        target = EQUIPMENT_TARGETS_BY_ID[req.target]
        scoped = available.copy()
        for pid in PARTICLE_IDS:
            scoped[pid] = min(scoped[pid], particle_pool)
        candidates = [c for c in target.candidates if c.recipe_key not in req.locked_recipes]

        if not req.verify_output:
            cand = candidates[0]
            wave_cap = req.remaining if forge_wave_limit is None else min(forge_wave_limit, req.remaining)
            overlap_tabs = recipe_overlapping_tabs(cand.recipe, delivery)
            if overlap_tabs:
                overlap_slots = {
                    slot_i
                    for slot_i, slot in enumerate(cand.recipe.ingredients)
                    if any(o.item.item_id in delivery for o in slot.options)
                }
                batches, used = _plan_forging_batches(cand.recipe, scoped, limit=wave_cap, active_slots=overlap_slots)
                allowed_total, used_total = _plan_forging_batches(
                    cand.recipe, scoped, limit=req.remaining, active_slots=overlap_slots
                )
                total_possible = sum(qty for qty, _ in allowed_total)
                if not batches:
                    part = plan_forging_direct(cand.recipe, req.remaining, scoped)
                    plan.missing.update(part.missing)
                    plan.blocked_request_ids.add(req.id)
                    continue
                planned_this_wave = sum(qty for qty, _ in batches)
                reserve_qty = total_possible if reserve_full_equipment else planned_this_wave
                reserved_overlap = used_total if reserve_full_equipment else used
                plan.used.update(reserved_overlap)
                particle_pool = _debit_stock(available, reserved_overlap, particle_pool)
                if len(overlap_slots) < len(cand.recipe.ingredients) and reserve_qty > 0:
                    scoped_after = available.copy()
                    for pid in PARTICLE_IDS:
                        scoped_after[pid] = min(scoped_after[pid], particle_pool)
                    extra_used = plan_forging_direct(
                        cand.recipe, reserve_qty, scoped_after, skip_slots=overlap_slots
                    ).used
                    if extra_used:
                        plan.used.update(extra_used)
                        particle_pool = _debit_stock(available, extra_used, particle_pool)
                capped = total_possible <= planned_this_wave and total_possible < req.remaining
                for qty, inputs in batches:
                    plan.jobs.append(
                        PlannedJob(
                            kind="equip",
                            target=req.target,
                            recipe_id=cand.recipe.recipe_id,
                            recipe_key=cand.recipe_key,
                            buildings=(HomeBuilding.FORGE,),
                            quantity=qty,
                            inputs=inputs,
                            slot_mode="unit",
                            verify_output=False,
                            request_ids=(req.id,),
                            verify_tabs=frozenset(),
                            seconds_per_unit=cand.recipe.seconds,
                            batch_limit=forge_wave_limit or 4,
                            direct_run=True,
                            constrained_by_delivery=True,
                            delivery_capped=capped,
                        )
                    )
            else:
                qty = wave_cap
                est = plan_forging_direct(cand.recipe, qty, scoped)
                if est.used:
                    plan.used.update(est.used)
                    particle_pool = _debit_stock(available, est.used, particle_pool)
                plan.jobs.append(
                    PlannedJob(
                        kind="equip",
                        target=req.target,
                        recipe_id=cand.recipe.recipe_id,
                        recipe_key=cand.recipe_key,
                        buildings=(HomeBuilding.FORGE,),
                        quantity=qty,
                        inputs=(),
                        slot_mode="unit",
                        verify_output=False,
                        request_ids=(req.id,),
                        verify_tabs=frozenset(),
                        seconds_per_unit=cand.recipe.seconds,
                        batch_limit=forge_wave_limit or 4,
                        direct_run=True,
                        constrained_by_delivery=False,
                    )
                )
            continue

        ready_limit = req.remaining if forge_wave_limit is None else forge_wave_limit
        chosen_forge: tuple[ForgingCandidate, list[tuple[int, tuple[tuple[int, int], ...]]], Counter[int]] | None = None
        chosen_sub: tuple[ForgingCandidate, Plan] | None = None
        for cand in candidates:
            batches, used = _plan_forging_batches(cand.recipe, scoped, limit=ready_limit)
            if batches:
                chosen_forge = (cand, batches, used)
                break
        if chosen_forge is None:
            for cand in candidates:
                craftable = max_forging_quantity(cand.recipe, scoped, limit=req.remaining)
                if craftable > 0:
                    sub = plan_forging(cand.recipe, craftable, scoped)
                    if not sub.missing and sub.jobs:
                        chosen_sub = (cand, sub)
                        break

        if chosen_forge is not None:
            cand, batches, used = chosen_forge
            plan.used.update(used)
            particle_pool = _debit_stock(available, used, particle_pool)
            has_delivery_overlap = bool(recipe_overlapping_tabs(cand.recipe, delivery))
            for qty, inputs in batches:
                plan.jobs.append(
                    PlannedJob(
                        kind="equip",
                        target=req.target,
                        recipe_id=cand.recipe.recipe_id,
                        recipe_key=cand.recipe_key,
                        buildings=(HomeBuilding.FORGE,),
                        quantity=qty,
                        inputs=inputs,
                        slot_mode="unit",
                        verify_output=True,
                        request_ids=(req.id,),
                        verify_tabs=forge_verify_tabs(cand.recipe, req.target),
                        seconds_per_unit=cand.recipe.seconds,
                        batch_limit=forge_wave_limit or 4,
                        direct_run=False,
                        constrained_by_delivery=has_delivery_overlap,
                    )
                )
            if reserve_full_equipment:
                ready_qty = sum(qty for qty, _ in batches)
                left = req.remaining - ready_qty
                if left > 0:
                    scoped_left = available.copy()
                    for pid in PARTICLE_IDS:
                        scoped_left[pid] = min(scoped_left[pid], particle_pool)
                    for cand_left in candidates:
                        craftable = max_forging_quantity(cand_left.recipe, scoped_left, limit=left)
                        if craftable > 0:
                            sub_left = plan_forging(cand_left.recipe, craftable, scoped_left)
                            if not sub_left.missing:
                                consumed_left = sub_left.kept + sub_left.used
                                plan.used.update(consumed_left)
                                particle_pool = _debit_stock(available, consumed_left, particle_pool)
                                break
        elif chosen_sub is not None:
            cand, sub = chosen_sub
            consumed = sub.kept + sub.used
            plan.used.update(consumed)
            particle_pool = _debit_stock(available, consumed, particle_pool)
            for batch in sub.jobs:
                plan.jobs.append(
                    _batch_to_planned_job(batch, request_ids=(req.id,), verify_output=True, recipe_key=cand.recipe_key)
                )
        else:
            fallback = plan_forging(candidates[0].recipe, req.remaining, scoped)
            plan.missing.update(fallback.missing)
            plan.blocked_request_ids.add(req.id)

    plan.jobs = _merge_verified_item_jobs(plan.jobs)
    return plan


def select_wave_jobs(jobs: Sequence[PlannedJob]) -> list[PlannedJob]:
    """Select a conflict-free parallel wave: never produce and consume the same verified item."""
    verified_items = [j for j in jobs if j.kind == "item" and j.verify_output and j.target not in FOOD_PRIORITIES]
    verified_products = {j.target for j in verified_items}

    wave: list[PlannedJob] = []
    for job in verified_items:
        if all(key not in verified_products for key, _ in job.inputs):
            wave.append(job)

    verified_inputs = {key for job in wave for key, _ in job.inputs}
    occupied = verified_products | {key for job in verified_items for key, _ in job.inputs}

    for job in jobs:
        if job.kind == "item" and job.verify_output and job.target in FOOD_PRIORITIES:
            affected = set(output_ids(job.target))
            affected.update(o.item.item_id for s in job.recipe.ingredients if s.affects_quality for o in s.options)
            if occupied.isdisjoint(affected):
                wave.append(job)
                verified_inputs.update(key for key, _ in job.inputs)
            occupied.update(affected)

    for job in jobs:
        if job.kind == "equip" and job.verify_output:
            all_forge_non_particles = {
                opt.item.item_id for slot in job.recipe.ingredients for opt in slot.options if opt.item.item_type != 10
            }
            if not all(key not in verified_products for key, _ in job.inputs):
                continue
            if not all_forge_non_particles.isdisjoint(verified_products):
                continue
            wave.append(job)
            for key, _ in job.inputs:
                verified_inputs.add(key)
                occupied.add(key)
                if key in PARTICLE_IDS:
                    verified_inputs.add(PARTICLES)
                    occupied.add(PARTICLES)

    for job in jobs:
        if job.kind == "item" and not job.verify_output:
            direct_inputs = {
                PARTICLES if opt.item.item_type == 10 else opt.item.item_id
                for slot in job.recipe.ingredients
                for opt in slot.options
            }
            direct_outputs = set(output_ids(job.target))
            if (
                all(key not in verified_products for key, _ in job.inputs)
                and direct_inputs.isdisjoint(verified_products)
                and direct_inputs.isdisjoint(verified_inputs)
                and direct_outputs.isdisjoint(occupied)
            ):
                wave.append(job)
        elif job.kind == "equip" and not job.verify_output:
            all_forge_non_particles = {
                opt.item.item_id for slot in job.recipe.ingredients for opt in slot.options if opt.item.item_type != 10
            }
            all_forge_inputs = {opt.item.item_id for slot in job.recipe.ingredients for opt in slot.options}
            uses_particles = any(opt.item.item_type == 10 for slot in job.recipe.ingredients for opt in slot.options)
            if (
                all(key not in verified_products for key, _ in job.inputs)
                and all_forge_non_particles.isdisjoint(verified_products)
                and all_forge_inputs.isdisjoint(verified_inputs)
                and not (uses_particles and PARTICLES in verified_inputs)
            ):
                wave.append(job)
    return wave
