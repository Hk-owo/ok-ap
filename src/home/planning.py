"""Pure planning queries over read-only TerminalState snapshots (zero game automation imports)."""

from collections import Counter

from src.data.home_forging import EQUIPMENT_TARGETS_BY_ID, FORGING_RECIPES
from src.data.home_orders import PARTICLE_IDS
from src.data.home_tabs import PARTICLES, CraftKind, Order
from src.home.planner import (
    ExecutionPlan,
    Plan,
    RequestSpec,
    build_execution_plan,
    max_equipment_quantity,
    max_item_quantity,
    max_ready_equipment_quantity,
    max_ready_item_quantity,
    plan_equipment,
    plan_equipment_direct,
    plan_forging,
    plan_item_direct,
    plan_items,
)
from src.home.terminal import MAX_EQUIP_QUANTITY, MAX_QUANTITY, CraftRequest, TerminalState


def request_to_spec(req: CraftRequest) -> RequestSpec:
    return RequestSpec(
        id=req.id,
        kind=req.kind,
        target=req.target,
        remaining=req.remaining,
        verify_output=req.verify_output,
        kiln=req.kiln,
        awaiting_baseline=req.awaiting_baseline,
        baseline=req.baseline,
        locked_recipes=tuple(req.locked_recipes),
        source=req.source,
    )


def still_needed_verified(state: TerminalState) -> tuple[set[int], set[int]]:
    """Return ``(needed_item_keys, needed_equip_ids)`` for open verified requests in FIFO order."""
    needed_items: set[int] = set()
    needed_equips: set[int] = set()
    verified = sorted((r for r in state.pending if r.verify_output), key=lambda r: 0 if r.source == "board" else 1)
    if not verified:
        return needed_items, needed_equips

    available = state.stock - state.delivery
    available[PARTICLES] = sum(available[pid] for pid in PARTICLE_IDS)
    equip_by_id = {r.id: r for r in verified if r.kind == "equip"}
    pre_equip_stock: dict[str, Counter[int]] = {}
    ready_equips: set[str] = set()

    idx = 0
    while idx < len(verified):
        req = verified[idx]
        if req.kind == "item":
            run_end = idx + 1
            while run_end < len(verified) and verified[run_end].kind == "item":
                run_end += 1
            run = verified[idx:run_end]
            idx = run_end
            for kiln in {r.kiln for r in run}:
                orders = [Order(r.target, r.remaining) for r in run if r.kiln == kiln]
                plan = plan_items(orders, available, kiln=kiln)
                needed_items.update(plan.production.keys())
                available -= plan.used
            continue

        idx += 1
        needed_equips.add(req.target)
        pre_equip_stock[req.id] = available.copy()
        target = EQUIPMENT_TARGETS_BY_ID[req.target]
        recipe = None
        if req.recipe and req.recipe not in req.locked_recipes:
            recipe = FORGING_RECIPES.get(req.recipe)
        if recipe is None:
            cand = next((c for c in target.candidates if c.recipe_key not in req.locked_recipes), None)
            recipe = cand.recipe if cand is not None else None
        if recipe is not None:
            plan = plan_forging(recipe, req.remaining, available)
            needed_items.update(plan.production.keys())
            if not plan.missing and not plan.production:
                ready_equips.add(req.id)
            available -= plan.used
            spent_particles = sum(plan.used.get(pid, 0) for pid in PARTICLE_IDS)
            available[PARTICLES] = max(0, available[PARTICLES] - spent_particles)

    # Keep active intermediate batches linked to still-pending equipment requests until their stock is ready,
    # even when fallback candidates or spent raw ore would make plan_forging prefer another slot option.
    for active_batch in (*state.running, *state.uncertain):
        if not active_batch.verify_output or active_batch.kind != "item":
            continue
        item_id = active_batch.target
        if item_id in needed_items:
            continue
        for rid in active_batch.request_ids:
            req = equip_by_id.get(rid)
            if req is None or rid in ready_equips:
                continue
            req_stock = pre_equip_stock.get(rid, available)
            target = EQUIPMENT_TARGETS_BY_ID[req.target]
            recipes_to_check = []
            if req.recipe and req.recipe not in req.locked_recipes and req.recipe in FORGING_RECIPES:
                recipes_to_check.append(FORGING_RECIPES[req.recipe])
            else:
                recipes_to_check.extend(c.recipe for c in target.candidates if c.recipe_key not in req.locked_recipes)
            for recipe in recipes_to_check:
                req_per_craft = next(
                    (opt.count for slot in recipe.ingredients for opt in slot.options if opt.item.item_id == item_id),
                    0,
                )
                if req_per_craft > 0 and req_stock[item_id] < req_per_craft:
                    needed_items.add(item_id)
                    break
    return needed_items, needed_equips


def plan_state_execution(
    state: TerminalState,
    *,
    particles: int | None = None,
    include_equipment: bool = True,
    check_freshness: bool = True,
    forge_wave_limit: int | None = 4,
) -> ExecutionPlan:
    specs = [request_to_spec(r) for r in state.pending]
    return build_execution_plan(
        specs,
        state.stock,
        state.delivery,
        tab_fresh=state.is_tab_fresh if check_freshness else (lambda _: True),
        equip_fresh=state.is_equip_fresh if check_freshness else (lambda _: True),
        particles=particles,
        include_equipment=include_equipment,
        forge_wave_limit=forge_wave_limit,
        check_freshness=check_freshness,
        delivery_needs_fresh=bool(state.deliver_after or state.delivery_kiln is not None),
    )


def available_state_stock(
    state: TerminalState,
    *,
    exclude_request_id: str | None = None,
    for_equipment: bool = False,
) -> Counter[int]:
    specs = [request_to_spec(r) for r in state.pending if r.id != exclude_request_id]
    planned = build_execution_plan(
        specs,
        state.stock,
        state.delivery,
        tab_fresh=lambda _: True,
        equip_fresh=lambda _: True,
        include_equipment=True,
        forge_wave_limit=None,
        check_freshness=False,
        reserve_full_equipment=True,
    )
    available = state.stock - state.delivery - planned.used
    particle_pool = max(
        0,
        sum(available[pid] for pid in PARTICLE_IDS) - planned.used.get(PARTICLES, 0),
    )
    if for_equipment:
        for pid in PARTICLE_IDS:
            available[pid] = min(available[pid], particle_pool)
    else:
        available[PARTICLES] = particle_pool
    return available


def preview_state(
    state: TerminalState,
    target: int,
    quantity: int,
    *,
    kind: CraftKind = "item",
    verify_output: bool = True,
    kiln: bool = False,
    exclude_request_id: str | None = None,
    available: Counter[int] | None = None,
) -> Plan:
    stock = (
        available.copy()
        if available is not None
        else available_state_stock(state, exclude_request_id=exclude_request_id, for_equipment=(kind == "equip"))
    )
    if kind == "equip":
        if verify_output:
            return plan_equipment(target, quantity, stock)
        return plan_equipment_direct(target, quantity, stock)
    if verify_output:
        return plan_items([Order(target, quantity)], stock, kiln=kiln)
    return plan_item_direct(target, quantity, stock)


def max_state_craftable(
    state: TerminalState,
    target: int,
    *,
    kind: CraftKind = "item",
    verify_output: bool = True,
    kiln: bool = False,
    exclude_request_id: str | None = None,
    available: Counter[int] | None = None,
) -> int:
    stock = (
        available.copy()
        if available is not None
        else available_state_stock(state, exclude_request_id=exclude_request_id, for_equipment=(kind == "equip"))
    )
    if kind == "equip":
        if verify_output:
            return max_equipment_quantity(target, stock, limit=MAX_EQUIP_QUANTITY)
        return max_ready_equipment_quantity(target, stock, limit=MAX_EQUIP_QUANTITY)
    if verify_output:
        return max_item_quantity(target, stock, kiln=kiln, limit=MAX_QUANTITY)
    return max_ready_item_quantity(target, stock, limit=MAX_QUANTITY)
