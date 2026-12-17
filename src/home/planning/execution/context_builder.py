"""Shared terminal inputs for live runs and read-only schedule previews."""

from collections import Counter
from dataclasses import replace

from src.data.home_orders import BACKPACK_ITEMS, output_ids
from src.home.planner import PARTICLES
from src.home.terminal import stock_count

from ..data.state import HomeSnapshot
from ..runtime.demand import Ledger, initial_record
from ..runtime.models import Context, Demand
from ..runtime.plan_store import PLAN_ONCE
from .terminal import eligible, terminal_demands


def reserved_stock(state, stock):
    """Use the terminal's allocation on a private copy, never credit its requests."""
    counts = Counter({int(k): n for k, n in stock.items()})
    reserved = state.delivery.copy()
    if state.pending:
        plan = replace(state, stock=counts).schedule(counts.get(PARTICLES))
        reserved.update(plan.used)
    return {str(k): max(0, n - reserved[int(k)]) for k, n in stock.items()}


def evaluate_replenish_rules(active_rules, term_state, ledger: Ledger, counts) -> list[Demand]:
    """Explicitly derive ephemeral short-term demands from replenish rules after a clean bag scan."""
    if not active_rules:
        return []
    busy = (
        {r.item for r in term_state.pending}
        | set(term_state.running)
        | set(term_state.uncertain)
        | {
            int(d.item)
            for d in ledger.demands.values()
            if d.scope != "long_term" and ledger.records[d.id]["remaining"] and d.item.isdecimal()
        }
    )
    ephemeral: list[Demand] = []
    for item, rule in active_rules:
        if item not in busy and stock_count(counts, item) < rule.threshold:
            ephemeral.append(
                Demand(
                    id=f"rule_{item}",
                    item=str(item),
                    quantity=rule.quantity,
                    scope="short_term",
                    priority=0,
                    weight=1,
                    allow_kiln=rule.kiln,
                )
            )
    return ephemeral


def plan_sources(state, index, store, config, *, terminal_only=False, consume_once=False):
    """Only a real launch can take ownership of one-shot entries."""
    demands = terminal_demands(state, index)
    plans = {"terminal": demands} if demands else {}
    if terminal_only:
        return plans, ()
    ids = [key.strip() for key in str(config.get("计划列表") or "").split(",") if key.strip()]
    for key in dict.fromkeys(ids or store.list_plan_ids()):
        entries = store.load_entries(key)
        selected = tuple(
            Demand(e.demand_id, e.item, e.quantity, e.scope, e.priority, e.weight, e.reset, e.allow_kiln)
            for e in entries
            if e.enabled and e.item in index.products
        )
        if selected:
            if key == "terminal":
                raise ValueError("reserved plan id: terminal")
            plans[key] = selected
    rules = tuple((k, r) for k, r in state.rules.items() if r.enabled and str(k) in index.products)
    if consume_once and PLAN_ONCE in plans:
        for demand in plans[PLAN_ONCE]:
            store.remove_demand(PLAN_ONCE, demand.id)
    return plans, rules


def build_plan_context(state, index, ledger, counts, limits, limit, now, *, rules=(), buildings=None):
    """Project confirmed inventory and reachable capacity without writing either ledger.

    Live callers replace simulated slots with a fresh facility scan before dispatch.
    """
    excluded = replace(state, requests=[r for r in state.pending if not eligible(r, index)])
    protected = {str(item) for req in excluded.pending for item in output_ids(req.item)}
    protected.difference_update(d.item for d in terminal_demands(state, index))
    raw = {str(k): counts.get(k, 0) for k in BACKPACK_ITEMS}
    stock = reserved_stock(excluded, raw)
    if buildings is not None:
        stock.setdefault(str(PARTICLES), 0)
    progress = dict(ledger.records)
    demands = list(ledger.demands.values())
    for d in evaluate_replenish_rules(rules, state, ledger, counts):
        if d.id not in progress:
            demands.append(d)
            progress[d.id] = initial_record(d)
    pending = {(d.item, d.allow_kiln, True) for d in demands if progress[d.id]["remaining"]}
    visited = set()
    capacity, sizes = {}, {}
    while pending:
        item, kiln, root = pending.pop()
        if (item, kiln, root) in visited:
            continue
        visited.add((item, kiln, root))
        for recipe in index.products.get(item, ()):
            if not root and not kiln and "elemental_kiln" in recipe.buildings:
                continue
            pending.update((k, kiln, False) for k in recipe.inputs)
            for b in recipe.buildings:
                capacity[b, recipe.id] = limits.limit(b, item, limit)
                if buildings is not None:
                    sizes[b] = buildings.get(b, 1)
    slots = {b: tuple(f"{b}#{i}:{j}" for i in range(n) for j in range(4)) for b, n in sizes.items()}
    snapshot = HomeSnapshot(
        ledger.account,
        "initial",
        1,
        stock,
        slots,
        capacity,
        frozenset(b for b, n in sizes.items() if not n),
        buildings=sizes,
    )
    return Context(snapshot, index, tuple(demands), progress, disabled=frozenset(protected), now=now), excluded
