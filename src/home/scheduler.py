"""从一次账本快照展开配方。只有 refresh_inventory 和 run_once 操作游戏。"""

import sys
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from itertools import batched
from threading import get_ident
from types import MappingProxyType
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary

from src.data.home_buildings import HomeBuilding
from src.data.home_forging import EQUIPMENT_TARGETS_BY_ID
from src.data.home_orders import (
    BACKPACK_ITEMS,
    TERMINAL_RECIPES,
    output_ids,
)
from src.data.home_recipes import ForgingRecipe, HomeRecipe
from src.data.home_tabs import item_tab_key
from src.home import market
from src.home import optimization as opt
from src.home.building_session import BuildingObservation, BuildingSession, queue_head_at
from src.home.buildings import BuildingNavigator
from src.home.forge import ForgePanel, ForgeRecipeLockedError, planned_slot_targets
from src.home.harvest import claim_home
from src.home.inventory import HomeInventory
from src.home.orders.board import consume_home_orders
from src.home.planner import (
    DEFAULT_OPTIONS,
    CraftableBound,
    OrderSelectionTimeout,
    Plan,
    PlanningOptions,
    Step,
    craftable_bound,
    max_craftable,
    plan,
    plan_crafting,
    preview_request,
    production_plan,
    ready_batches,
    ready_forging,
    select_orders,
)
from src.home.production import (
    QUEUE_CAPACITY,
    InsufficientMaterials,
    ProductionPanel,
    RecipeNotFoundError,
    find_claim_baskets,
)
from src.home.reading import HomeReadError
from src.home.sales import HomeSales
from src.home.terminal import (
    CONSUMERS,
    HomeTerminal,
    RevisionChanged,
    allocate_batches,
    available_stock,
    batch_outputs,
    batch_remaining,
    remaining_inputs,
)
from src.home.workshop import Workshop
from src.tasks.account_session import check_terminal_account

if TYPE_CHECKING:
    from src.core.base_game_task import BaseGameTask

__all__ = [
    "CommitConflictError",
    "CraftableBound",
    "OrderSelectionTimeout",
    "craftable_bound",
    "due_for_collection",
    "max_craftable",
    "plan_crafting",
    "preview_request",
    "process_sales",
    "refresh_inventory",
    "required_items",
    "run_once",
    "select_orders",
]

if CONSUMERS.setdefault("home.submit_orders", consume_home_orders) is not consume_home_orders:
    raise ValueError("Duplicate home consumer")


def required_items(snapshot, *, include_equipment=True, materials_only=False):
    """Real IDs only. Include alternate materials so a stale snapshot cannot decide recipe selection."""
    wanted, visited = set(), set()

    def add(item, kiln=False, *, target=False):
        if not target or not materials_only:
            wanted.update(output_ids(item))
        if item in TERMINAL_RECIPES:
            recipe = TERMINAL_RECIPES[item]
            if not target and not kiln and HomeBuilding.ELEMENTAL_KILN in recipe.buildings:
                return
            recipes = (recipe,)
        elif item in EQUIPMENT_TARGETS_BY_ID:
            recipes = (c.recipe for c in EQUIPMENT_TARGETS_BY_ID[item].candidates)
        else:
            return
        if (item, kiln) in visited:
            return
        visited.add((item, kiln))
        for recipe in recipes:
            for slot in recipe.ingredients:
                for option in slot.options:
                    add(option.item.item_id, kiln)

    for r in snapshot["requests"]:
        kiln = r.get("kiln", False)
        if "recipe" in r:
            if r["recipe"]["consumer"] in CONSUMERS:
                for key, _ in remaining_inputs(r).values():
                    add(key, kiln)
        elif include_equipment or r["item"] not in EQUIPMENT_TARGETS_BY_ID:
            add(r["item"], kiln, target=True)
    for b in snapshot["batches"]:
        if not materials_only and (include_equipment or "attempts" not in b):
            wanted.update(output_ids(b["item"]))
    return wanted


def refresh_inventory(task, terminal, items=None, *, scanned=None, collected_at=None):
    """One collection, one backpack visit and one commit, including explicit zeroes."""
    wanted = set(BACKPACK_ITEMS if items is None else items)
    if not wanted.issubset(BACKPACK_ITEMS.keys() | EQUIPMENT_TARGETS_BY_ID.keys()):
        raise ValueError("Only real inventory IDs can be scanned")
    tabs = {item_tab_key(k) for k in wanted}
    for _ in task.loop(time_out=300, yield_frame=False):
        check_terminal_account(task, terminal)
        snapshot = terminal.read()
        if not wanted:
            return snapshot
        if collected_at is None:
            collected_at = time.time()
            claim_home(task)
            if scanned is not None:
                # Collection may deliver any in-flight batch output (including cross-slot forge drops).
                for batch in snapshot["batches"]:
                    scanned.difference_update(batch_outputs(batch))
        counts = HomeInventory(task).scan_tabs(tabs)
        check_terminal_account(task, terminal)
        if not counts:
            raise HomeReadError("No verified inventory counts")
        try:
            updated = terminal.apply_scan(snapshot["revision"], counts, collected_at)
        except RevisionChanged:
            collected_at = None
            continue
        memory = _manual_memory.get(terminal)
        if memory and memory.account == terminal.account:
            memory.update_sale_checks(snapshot, updated, collected_at, counts)
        if scanned is not None:
            scanned.update(counts)
        if not wanted.issubset(counts):
            raise HomeReadError(f"Incomplete inventory scan: {wanted - counts.keys()}")
        return updated


class CommitConflictError(RevisionChanged):
    """The game may already have applied this input. Never replay it."""


def process_sales(
    task,
    terminal,
    scanned,
    *,
    window: market.SaleWindow | None = None,
    collected_at=None,
    sale_plan: dict[int, str] | None = None,
):
    """合并本次到点和完工的目标，保留在办用料，按实际成交数量扣账。"""
    check_terminal_account(task, terminal)
    day = market.market_day()
    sales = HomeSales(task, expected_day=day)
    timed = False
    if window:
        if window.account != sales.account():
            raise HomeReadError("Sale account changed")
        now = time.time()
        start = window.next_at(now)
        timed = window.claim(now)
        # 跨过设定时间时，启动时的收菜不计作本次定时收菜。
        if timed and collected_at is not None and collected_at < start:
            collected_at = None
    memory = _manual_memory.get(terminal)

    def ready_sales(data):
        checks = memory.sale_checks if memory and memory.account == terminal.account else {}
        return [row for row in data.get("sales", ()) if row["id"] not in checks]

    snapshot = terminal.read()
    pending = ready_sales(snapshot)
    if not timed and not pending:
        return
    account = sales.account()
    if market.weekly_full(account):
        # 定时收菜仍执行。完工出售待办只检查一次，不让队列反复回访已满的账号。
        if timed and collected_at is None:
            claim_home(task)
            scanned.clear()
            check_terminal_account(task, terminal)
        if pending:
            terminal.finish_sales(snapshot["revision"], completed={r["id"] for r in pending})
        return

    def selected(row):
        # 旧待办和优先级配方可能包含多个星级，只允许本次清单选中的实际物品。
        keys = output_ids(row["item"])
        if sale_plan is None:
            return dict.fromkeys(keys, row["sale"])
        return {key: sale_plan[key] for key in keys if key in sale_plan}

    policies = dict.fromkeys(window.items, window.policy) if timed and window else {}
    completed = set()
    for row in pending:
        completed.add(row["id"])
        policies.update(selected(row))
    # 到点仍固定收菜。普通完工若已有行情，先排除未涨价的物品，避免为它们再次收菜和扫包。
    wanted = policies.keys()
    if not timed and not scanned.issuperset(wanted):
        wanted = sales.eligible(policies, cached_only=True)
    if (timed and collected_at is None) or not scanned.issuperset(wanted):
        snapshot = refresh_inventory(task, terminal, wanted, scanned=scanned, collected_at=collected_at)
        # 收菜可能同时结清其他请求，只合并这次也核实了库存的产物。
        for row in ready_sales(snapshot):
            keys = selected(row)
            if row["id"] not in completed and scanned.issuperset(keys):
                completed.add(row["id"])
                policies.update(keys)
    if sale_plan is not None:
        policies = {key: policy for key, policy in sale_plan.items() if key in policies}
    stock = available_stock(snapshot)
    protected = required_items(snapshot, materials_only=True)
    policies = {k: mode for k, mode in policies.items() if k in scanned and stock[k] > 0 and k not in protected}
    revision = snapshot["revision"]
    if day != market.market_day():
        raise HomeReadError("Market refreshed during collection")
    if policies:
        daily_sale_recorded = timed
        require_increase = sales.requires_increase(policies)
        for group in batched(sales.eligible(policies), 16):
            check_terminal_account(task, terminal)
            with terminal.execution() as current:
                if current != revision:
                    raise RevisionChanged
                sales.sell_max(group, require_increase=require_increase.intersection(group))
                if sales.last_sold:
                    try:
                        revision = terminal.finish_sales(revision, sold=sales.last_sold)
                    except (RevisionChanged, ValueError) as exc:
                        raise CommitConflictError(task.tr("出售结果待核对")) from exc
            if sales.last_sold and not daily_sale_recorded:
                # 只有确认成交才取消当天的定时出售，后续完工待办仍照常处理。
                market.claim_daily_sale(account, day)
                daily_sale_recorded = True
            if market.weekly_full(account):
                break
        sales.leave()
    if completed:
        terminal.finish_sales(revision, completed=completed)


def _consume(task, terminal, revision, row):
    inputs = remaining_inputs(row)
    consume = CONSUMERS[row["recipe"]["consumer"]]
    confirmed = set()
    active = True
    thread = get_ident()

    def confirm(slots):
        nonlocal revision
        indices = tuple(slots)
        if (
            not active
            or get_ident() != thread
            or not indices
            or len(set(indices)) != len(indices)
            or any(type(i) is not int or i not in inputs or i in confirmed for i in indices)
        ):
            raise ValueError("Invalid or expired consumption confirmation")
        check_terminal_account(task, terminal)
        try:
            revision = terminal.confirm_consumption(revision, row["id"], {i: inputs[i] for i in indices})
        except RevisionChanged as exc:
            raise CommitConflictError(task.tr("游戏操作已生效，但账本已变更。请核对库存和制作请求后再继续。")) from exc
        confirmed.update(indices)

    with terminal.execution() as current:
        if current != revision:
            return "changed", None
        check_terminal_account(task, terminal)
        try:
            consume(task, MappingProxyType(inputs), confirm)
        finally:
            active = False
    if len(confirmed) != len(inputs):
        return "blocked", ("consumption", task.tr("配方原料未全部确认消耗。"))
    return "progress", revision


def _start(nav, terminal, snapshot, step, runs, expected_free, machine_eta):
    building = step.building
    recipe = step.recipe
    panel = ProductionPanel(nav, building)
    frame, free = panel.read_queue("free production slots")
    if not free or free < expected_free:
        return "full", (frame, free, len(find_claim_baskets(nav.task, frame)))
    frame = panel.open_recipe(frame, recipe)
    verify = Workshop(panel).select_materials(frame, recipe, step.item, step.inputs)

    def start():
        return panel.start_batch(
            recipe,
            min(runs, recipe.batch_limit or runs),
            inputs=step.inputs,
            selection_ok=verify,
            expected_free=free,
        )

    return _commit(nav.task, terminal, snapshot, step, machine_eta, start)


def _start_forge(nav, terminal, snapshot, step, runs, expected_free, machine_eta):
    recipe = step.recipe
    forge = ForgePanel(nav)
    frame, free, baskets = forge.read_queue()
    if baskets:
        return "collect", None
    if not free or free < expected_free:
        return "full", (frame, free, baskets)
    frame = forge.open_recipe(frame, recipe)
    preferred = set(step.costs())
    slots = planned_slot_targets(recipe, preferred)
    frame = forge.select_planned_materials(frame, recipe, preferred)
    frame = forge.ensure_materials(frame, recipe, locked_slots=slots)

    def start():
        return forge.start_batch(frame, recipe, min(runs, free), free, planned_slots=slots)

    return _commit(nav.task, terminal, snapshot, step, machine_eta, start)


def _commit(task, terminal, snapshot, step, machine_eta, start):
    recipe = step.recipe
    building = step.building
    location = building, step.number
    revision = snapshot["revision"]
    with terminal.execution() as current:
        if current != revision:
            return "changed", None
        check_terminal_account(task, terminal)
        result = start()
        if not result.quantity:
            return "blocked", ("start", task.tr("未确认开工，已停止本次制作。"))
        check_terminal_account(task, terminal)
        consumed = Counter()
        for key, cost in result.inputs:
            consumed[key] += result.quantity * cost
        now = time.time()
        tail, preview_tail = machine_eta.get(location, (0, 0))
        duration = recipe.seconds * result.quantity
        eta = max(now, tail) + duration
        # 提前回访只影响本次调度。账本仍使用基础时长，避免误读时提前清掉未入包的批次。
        check_at = max(now, preview_tail) + (result.preview_seconds or duration)
        try:
            batch_id = terminal.confirm_start(revision, step.item, recipe, building, result.quantity, consumed, eta)
        except RevisionChanged as exc:
            raise CommitConflictError(task.tr("游戏操作已生效，但账本已变更。请核对库存和制作请求后再继续。")) from exc
        machine_eta[location] = eta, check_at
        return "progress", (batch_id, result.quantity, check_at if check_at < eta else None)


class _BuildingSession(BuildingSession):
    def __init__(self, task):
        super().__init__(task, BuildingNavigator)


def _due_items(snapshot, batches, now):
    items = set()
    for batch in batches:
        if batch["eta_at"] > now:
            continue
        items.update(output_ids(batch["item"]))
        if "attempts" in batch:
            pool = batch_outputs(batch)
            items.update(r["item"] for r in snapshot["requests"] if r["item"] in pool)
    if items:
        items.update(k for k, entry in snapshot["stock"].items() if entry["consumed"])
    return items


def due_for_collection(batches, now, cooldowns, *, include_equipment=True):
    """One sweep covers all due batches. Keep cooldowns local to this visit."""
    active = {b["id"] for b in batches}
    for key in cooldowns.keys() - active:
        del cooldowns[key]
    due = False
    for batch in batches:
        if not include_equipment and "attempts" in batch:
            continue
        key = batch["id"]
        if batch["eta_at"] <= now and now >= cooldowns.get(key, 0):
            cooldowns[key] = now + 15
            due = True
    return due


def _order_costs(row):
    costs = Counter()
    for item, count in remaining_inputs(row).values():
        costs[item] += count
    return costs


class State(Enum):
    SYNC_INVENTORY = auto()
    CONSUME_READY = auto()
    PROBE_BUILDINGS = auto()
    PLAN = auto()
    DISPATCH = auto()
    WAIT = auto()
    DONE = auto()
    BLOCKED = auto()


Location = tuple[HomeBuilding, int]


@dataclass
class _ProductionMemory:
    """Batch locations and backoff for one live terminal."""

    account: str
    locations: dict[int, Location] = field(default_factory=dict)
    stall_count: dict[tuple, int] = field(default_factory=dict)
    locked: set = field(default_factory=set)
    early_checks: dict[int, float] = field(default_factory=dict)
    sale_checks: dict[int, float] = field(default_factory=dict)

    def clear(self):
        self.locations.clear()
        self.stall_count.clear()
        self.locked.clear()
        self.early_checks.clear()
        self.sale_checks.clear()

    def update_sale_checks(self, before, after, collected_at, counts):
        # 额外产出会提前达标。仅对本轮已确认开工且有预览时间的尾批，
        # 保留完工出售待办，最后一批到期并盘点过对应品质后再出售。
        sales = {row["id"]: row for row in after.get("sales", ())}
        for rid in list(self.sale_checks):
            if rid not in sales or (
                self.sale_checks[rid] <= collected_at and counts.keys() >= set(output_ids(sales[rid]["item"]))
            ):
                del self.sale_checks[rid]
        new = sales.keys() - {row["id"] for row in before.get("sales", ())}
        if new:
            for bid, rid, _ in allocate_batches(before["requests"], before["batches"])[0]:
                at = self.early_checks.get(bid, 0)
                if rid in new and at > collected_at:
                    self.sale_checks[rid] = max(at, self.sale_checks.get(rid, 0))

    def tails(self, batches, observations):
        active = {b["id"] for b in batches}
        self.locations = {i: loc for i, loc in self.locations.items() if i in active}
        tails = {}
        for batch in batches:
            location = self.locations.get(batch["id"])
            if location is None:
                # Old ledger entries have no instance number. Only a unique match is unambiguous.
                matches = [loc for loc in observations if loc[0] == batch["building"]]
                if len(matches) != 1:
                    continue
                location = matches[0]
            tail, preview_tail = tails.get(location, (0, 0))
            eta = batch["eta_at"]
            check_at = self.early_checks.get(batch["id"], eta)
            tails[location] = max(tail, eta), max(preview_tail, check_at)
        return tails


@dataclass
class ProductionSession:
    task: "BaseGameTask"
    terminal: HomeTerminal
    scanned: set
    include_equipment: bool
    session: BuildingSession
    memory: _ProductionMemory
    state: State = State.SYNC_INVENTORY
    rescanned: set = field(default_factory=set)
    collected: bool = False
    excluded: set = field(default_factory=set)
    shortage_excluded: set = field(default_factory=set)
    recipe_excluded: set = field(default_factory=set)
    attempted_keys: set = field(default_factory=set)
    observations: dict[Location, BuildingObservation] = field(default_factory=dict)
    machine_eta: dict[Location, tuple[float, float]] = field(default_factory=dict)
    snapshot: dict = field(default_factory=dict)
    demand: list[Step] = field(default_factory=list)
    demand_status: str = "optimal"
    current_plan: Plan | None = None
    failure: tuple | None = None
    wake_at: float | None = None
    options: PlanningOptions = DEFAULT_OPTIONS

    def __post_init__(self):
        if self.memory.account != self.terminal.account:
            self.memory.clear()
            self.memory.account = self.terminal.account
            self.scanned.clear()

    @property
    def locked(self):
        return self.memory.locked

    def _read(self):
        data = self.terminal.read()
        if not self.include_equipment:
            data["requests"] = [r for r in data["requests"] if r["item"] not in EQUIPMENT_TARGETS_BY_ID]
            data["batches"] = [b for b in data["batches"] if "attempts" not in b]
        self.snapshot = data

    def _refresh(self, items):
        self.session.leave()
        self.observations.clear()
        items.update(_due_items(self.snapshot, self.snapshot["batches"], float("inf")))
        refresh_inventory(self.task, self.terminal, items, scanned=self.scanned)
        return State.SYNC_INVENTORY

    def sync_inventory(self):
        self.attempted_keys.clear()
        self._read()
        batches = self.snapshot["batches"]
        checks = self.memory.early_checks
        for key in checks.keys() - {b["id"] for b in batches}:
            del checks[key]
        sales = {row["id"]: row for row in self.snapshot.get("sales", ())}
        sale_checks = self.memory.sale_checks
        for rid in sale_checks.keys() - sales.keys():
            del sale_checks[rid]
        now = time.time()
        wanted = {k for rid, at in sale_checks.items() if at <= now for k in output_ids(sales[rid]["item"])}
        if not self.snapshot["requests"] and not batches and not wanted:
            self.memory.stall_count.clear()
            if sale_checks:
                self.wake_at = min(sale_checks.values())
                return State.WAIT
            return State.DONE
        wanted.update(required_items(self.snapshot) - self.scanned)
        wanted.update(_due_items(self.snapshot, batches, now))
        early = [key for key, at in checks.items() if at <= now]
        if wanted or early:
            state = self._refresh(wanted)
            # 一次收取会核对所有在制品。预览到期但只收到一部分时，保留原定回访时间。
            for key in early:
                del checks[key]
            return state
        return State.CONSUME_READY

    def consume_ready(self):
        stock = available_stock(self.snapshot)
        for row in self.snapshot["requests"]:
            if "recipe" not in row or row["recipe"]["consumer"] not in CONSUMERS:
                continue
            if _order_costs(row) <= stock:
                self.session.leave()
                self.scanned.clear()
                status, detail = _consume(self.task, self.terminal, self.snapshot["revision"], row)
                if status == "blocked":
                    self.failure = detail
                    return State.BLOCKED
                return State.SYNC_INVENTORY
        return State.PROBE_BUILDINGS

    def _production_steps(self):
        result = production_plan(
            self.snapshot,
            self.include_equipment,
            self.locked,
            options=self.options,
            limit=opt.TimeLimit(self.options.budget_ms, cancel=self._cancelled),
        )
        self.demand_status = result.status
        return [step for step in result.steps if isinstance(step.recipe, HomeRecipe)]

    def _expected_slots(self, building, number):
        # 老批次缺少实例号时，只能在同类建筑唯一时归入该队列。
        loc = building, number
        default = loc if len(self.session.locations[building]) == 1 else None
        return sum(
            batch_remaining(b) if "attempts" in b else 1
            for b in self.snapshot["batches"]
            if b["building"] == building and self.memory.locations.get(b["id"], default) == loc
        )

    def _probe(self, targets):
        groups = self.session.probe_all(targets, keep_last_open=True, expected_slots=self._expected_slots)
        self.observations = {(o.building, o.number): o for group in groups.values() for o in group}
        self.machine_eta = self.memory.tails(self.snapshot["batches"], self.observations)
        return groups

    def probe_buildings(self):
        self.demand = self._production_steps()
        stock = available_stock(self.snapshot)
        targets = dict.fromkeys(b for step in self.demand for b in step.recipe.buildings)
        if targets and any(step.costs() <= stock for step in self.demand):
            first_recipe = self.demand[0].recipe
            first_buildings = () if isinstance(first_recipe, dict) else first_recipe.buildings
            ordered = sorted(targets, key=lambda b: b in first_buildings)
            self._probe(ordered)
            for key in list(self.memory.stall_count):
                if any(o.free_slots and o.building in key for o in self.observations.values()):
                    del self.memory.stall_count[key]
        else:
            self.observations.clear()
        return State.PLAN

    def _cancelled(self):
        # check_enabled raises the framework's cancellation exception.
        self.task.executor.check_enabled()
        return False

    def make_plan(self):
        self.current_plan = plan(
            self.snapshot,
            self.include_equipment,
            self.locked,
            observations=self.observations.copy(),
            excluded=self.excluded,
            now=time.time(),
            options=self.options,
            limit=opt.TimeLimit(self.options.budget_ms, cancel=self._cancelled),
            executing=True,
        )
        self._cancelled()
        if self.current_plan.degraded:
            self.task.log_info(
                f"Production fallback level={self.current_plan.degradation}, status={self.current_plan.status}, "
                f"batches={[(s.item, s.runs) for s in self.current_plan.steps]}"
            )
        return State.DISPATCH

    def _submit(self, step, runs, start=_start):
        location = step.building, step.number
        obs = self.observations[location]
        self.session.open(*location, obs.page, obs.card)
        try:
            status, detail = start(
                self.session.nav, self.terminal, self.snapshot, step, runs, obs.free_slots, self.machine_eta
            )
        except InsufficientMaterials:
            items = set(step.costs())
            if items - self.rescanned:
                self.rescanned.update(items)
                return self._refresh(items)
            self.excluded.add((step.key, *location))
            self.shortage_excluded.add((step.key, *location))
            return State.PLAN
        except RecipeNotFoundError:
            self.excluded.add((step.key, *location))
            self.recipe_excluded.add((step.key, *location))
            return State.PLAN

        match status:
            case "changed":
                return State.SYNC_INVENTORY
            case "full":
                frame, free, baskets = detail
                at = queue_head_at(self.task, frame, obs.building, free, baskets, self._expected_slots(*location))
                self.observations[location] = replace(obs, free_slots=free, baskets=baskets, head_at=at)
                return State.PLAN
            case "collect":
                return self._collect_products()
            case "blocked":
                self.failure = detail
                return State.BLOCKED
            case "progress":
                batch_id, quantity, check_at = detail
                self.memory.locations[batch_id] = location
                if check_at is not None:
                    self.memory.early_checks[batch_id] = check_at
                used = quantity if isinstance(step.recipe, ForgingRecipe) else 1
                self.observations[location] = replace(obs, free_slots=max(0, obs.free_slots - used))
                self._read()
                if self.snapshot["revision"] != batch_id or quantity != runs:
                    return State.SYNC_INVENTORY
                return None
            case _:
                raise ValueError(status)

    def dispatch(self):
        result = self.current_plan
        assert result is not None
        steps = [
            s
            for s in result.steps
            if not isinstance(s.recipe, (dict, ForgingRecipe)) and s.building != HomeBuilding.FORGE
        ]
        # 先按原计划顺序用当前现货与空位预留本轮可立即入队的步骤，
        # 防止跨建筑重排时提前抢走其他建筑链路启动所需的原料；
        # 再按建筑实例分组连续派发，避免 A -> B -> A 来回切换。
        sim_stock = available_stock(self.snapshot)
        sim_free = {loc: obs.free_slots for loc, obs in self.observations.items()}
        sim_queued = {}
        ready_steps = []
        for step in steps:
            assert step.building is not None and step.number is not None
            location = step.building, step.number
            if step.start > 0 and step.start != sim_queued.get(location):
                continue
            if not sim_free.get(location, 0):
                continue
            costs = step.costs()
            runs = min([step.runs, *(sim_stock[k] // n for k, n in costs.items())])
            if not runs:
                continue
            ready_steps.append(step)
            if runs < step.runs:
                # 部分开工后会触发 SYNC_INVENTORY，不再越过它预留共享原料。
                break
            for k, n in costs.items():
                sim_stock[k] -= n * runs
            sim_free[location] -= 1
            sim_queued[location] = step.end

        grouped: dict[Location, list[Step]] = {}
        order: list[Location] = []
        for step in ready_steps:
            assert step.building is not None and step.number is not None
            location = step.building, step.number
            if location not in grouped:
                order.append(location)
                grouped[location] = []
            grouped[location].append(step)
        order.sort(key=lambda loc: loc != self.session.current)

        queued = {}
        for location in order:
            for step in grouped[location]:
                self.task.executor.check_enabled()
                assert step.building is not None and step.number is not None
                if step.start > 0 and step.start != queued.get(location):
                    continue
                obs = self.observations[location]
                if not obs.free_slots:
                    break
                stock = available_stock(self.snapshot)
                planned = step.runs
                runs = min([planned, *(stock[k] // n for k, n in step.costs().items())])
                if not runs:
                    continue
                self.attempted_keys.add(step.key)
                if transition := self._submit(step, runs):
                    self.current_plan = None
                    return transition
                queued[location] = step.end
                if runs < planned:
                    return State.SYNC_INVENTORY
        if queued:
            if result.degraded:
                return State.SYNC_INVENTORY
            self.demand = self._production_steps()
        return State.WAIT

    def _collect_products(self):
        if self.collected:
            for loc, obs in self.observations.items():
                self.observations[loc] = replace(obs, free_slots=0)
            return State.PLAN
        self.collected = True
        return self._refresh(required_items(self.snapshot))

    def _leave(self):
        error = sys.exception()
        try:
            self.session.leave()
        except BaseException:
            if error is None:
                raise
            self.task.logger.exception("Failed to leave building during production cleanup")

    def _wake_times(self, backoffs):
        times = list(backoffs)
        times.extend(self.memory.sale_checks.values())
        ordinary = []
        for batch in self.snapshot["batches"]:
            if "attempts" in batch:
                times.append(batch["eta_at"])
            else:
                ordinary.append(batch)
                if batch["id"] in self.memory.early_checks:
                    times.append(self.memory.early_checks[batch["id"]])
        if not ordinary:
            return times

        # One run can start a partial batch. Delivery needs every remaining slot.
        ordinary.sort(key=lambda b: b["eta_at"])
        stock = available_stock(self.snapshot)
        costs = [step.costs() for step in self.demand]
        costs.extend(
            _order_costs(row)
            for row in self.snapshot["requests"]
            if "recipe" in row and row["recipe"]["consumer"] in CONSUMERS
        )
        for cost in costs:
            missing = cost - stock
            if not missing:
                continue
            for batch in ordinary:
                item = batch["item"]
                if item not in missing:
                    continue
                missing[item] -= batch["remaining"]
                if missing[item] <= 0:
                    del missing[item]
                if not missing:
                    times.append(batch["eta_at"])
                    break
        # Settle outstanding batches even if no downstream step is funded.
        times.append(ordinary[-1]["eta_at"])
        return times

    def forge_gap(self, backoffs):
        """Use only the gap before the next ordinary wake-up. Never wait inside the forge."""
        deadline = min(self._wake_times(backoffs), default=None)
        building = HomeBuilding.FORGE
        changed_recipe = False

        def checkpoint():
            if deadline is not None and time.time() >= deadline:
                if not self.snapshot["requests"] and not self.snapshot["batches"]:
                    return State.DONE
                self.wake_at = min(self._wake_times(backoffs), default=None)
                return State.WAIT if self.wake_at is not None else State.SYNC_INVENTORY
            return None

        def resync():
            self._read()
            now = time.time()
            backoffs[:] = [t for t in backoffs if t > now]
            return checkpoint() or State.SYNC_INVENTORY

        def ready():
            return ready_forging(
                self.snapshot,
                self.locked,
                options=self.options,
                limit=opt.TimeLimit(self.options.budget_ms, cancel=self._cancelled),
            )

        if next(ready(), None) is None:
            return None
        try:
            if stop := checkpoint():
                return stop
            rows = self._probe([building])[building]
            if any(o.free_slots for o in rows):
                self.memory.stall_count.pop((building,), None)
            if any(o.baskets for o in rows) and self._collect_products() == State.SYNC_INVENTORY:
                return resync()
            for _ in self.task.loop(time_out=600, yield_frame=False):
                if stop := checkpoint():
                    return stop
                occupied = False
                for step in ready():
                    candidates = [o for loc, o in self.observations.items() if (step.key, *loc) not in self.excluded]
                    obs = next((o for o in candidates if o.free_slots), None)
                    if obs is not None:
                        break
                    occupied |= bool(candidates)
                else:
                    if occupied and not any("attempts" in b for b in self.snapshot["batches"]):
                        self._queue_revisit((building,), self.observations.values(), backoffs)
                    return State.SYNC_INVENTORY if changed_recipe else None
                step = replace(step, building=building, number=obs.number)
                try:
                    transition = self._submit(step, min(step.runs, obs.free_slots), _start_forge)
                except ForgeRecipeLockedError:
                    self.locked.add(step.key)
                    changed_recipe = True
                else:
                    if transition == State.BLOCKED:
                        return transition
                    if transition == State.SYNC_INVENTORY:
                        return resync()
                    if transition == State.PLAN:
                        continue
                    if stop := checkpoint():
                        return stop
            raise TimeoutError("Loop time out.")
        finally:
            self.observations.clear()
            self._leave()

    def _queue_revisit(self, key, candidates, times):
        # 仅替代外部占槽的退避时间，已有批次和其他任务的唤醒时间照常生效。
        heads = [o.head_at for o in candidates if o.head_at is not None]
        if heads:
            times.append(min(heads))
            self.memory.stall_count.pop(key, None)
            return
        count = self.memory.stall_count.get(key, 0)
        times.append(time.time() + (120, 300, 600)[count])
        self.memory.stall_count[key] = min(count + 1, 2)

    def wait(self):
        if self.terminal.read()["revision"] != self.snapshot["revision"]:
            self.current_plan = None
            return State.SYNC_INVENTORY
        result = self.current_plan
        assert result is not None
        batches = self.snapshot["batches"]
        backoffs = []
        stock = available_stock(self.snapshot)
        stalled = {}
        for step in self.demand:
            if isinstance(step.recipe, dict):
                continue
            buildings = step.recipe.buildings
            candidates = [
                o
                for loc, o in self.observations.items()
                if o.building in buildings and (step.key, *loc) not in self.excluded
            ]
            if not candidates or any(o.free_slots for o in candidates) or not step.costs() <= stock:
                continue
            # 加成产出可能提前结清账本批次，建筑里仍有已完成但尚未收取的槽位。
            if not self.collected and any(o.baskets for o in candidates):
                return self._collect_products()
            locations = {(o.building, o.number) for o in candidates}
            types = {o.building for o in candidates}
            occupied = [
                b
                for b in batches
                if b["building"] in types
                and (b["id"] not in self.memory.locations or self.memory.locations[b["id"]] in locations)
            ]
            if sum(b.get("attempts", 1) for b in occupied) < QUEUE_CAPACITY * len(candidates):
                stalled.setdefault(tuple(buildings), []).extend(candidates)
            if occupied:
                # Keep the release deadline when forge_gap replaces observations.
                backoffs.append(min(b["eta_at"] for b in occupied))
        for key, candidates in stalled.items():
            self._queue_revisit(key, candidates, backoffs)
        if not batches and not backoffs:
            fallback = ready_batches(
                self.snapshot,
                self.demand,
                self.observations.values(),
                self.excluded,
                result.missing,
                result.status,
                time.time(),
            )
            if fallback.steps:
                self.current_plan = fallback
                return State.DISPATCH
        if self.include_equipment and any(r["item"] in EQUIPMENT_TARGETS_BY_ID for r in self.snapshot["requests"]):
            transition = self.forge_gap(backoffs)
            if transition:
                return transition
        if times := self._wake_times(backoffs):
            self.wake_at = min(times)
            return State.WAIT
        if any("recipe" in r and r["recipe"]["consumer"] not in CONSUMERS for r in self.snapshot["requests"]):
            self.failure = ("consumer", self.task.tr("未注册配方的消耗函数。"))
        elif self.failure is None:
            active_keys = {step.key for step in self.demand} | self.attempted_keys
            active_keys.update(
                c.recipe.recipe_id
                for r in self.snapshot["requests"]
                if r["item"] in EQUIPMENT_TARGETS_BY_ID
                for c in EQUIPMENT_TARGETS_BY_ID[r["item"]].candidates
            )
            if any(
                all(c.recipe.recipe_id in self.locked for c in EQUIPMENT_TARGETS_BY_ID[r["item"]].candidates)
                for r in self.snapshot["requests"]
                if r["item"] in EQUIPMENT_TARGETS_BY_ID
            ):
                self.failure = ("locked", self.task.tr("该套装或难度尚未解锁"))
            elif result.missing or any(key in active_keys for key, _, _ in self.shortage_excluded):
                self.failure = ("materials", self.task.tr("原材料不足"))
            elif any(key in active_keys for key, _, _ in self.recipe_excluded):
                self.failure = ("recipe", self.task.tr("未找到配方"))
            elif result.status in ("unknown", "infeasible") or (
                not self.demand and self.demand_status in ("unknown", "infeasible")
            ):
                self.failure = ("planning", self.task.tr("生产规划超时或未完成"))
            else:
                self.failure = ("building", self.task.tr("未找到建筑"))
        return State.BLOCKED

    def run(self):
        handlers = {
            State.SYNC_INVENTORY: self.sync_inventory,
            State.CONSUME_READY: self.consume_ready,
            State.PROBE_BUILDINGS: self.probe_buildings,
            State.PLAN: self.make_plan,
            State.DISPATCH: self.dispatch,
            State.WAIT: self.wait,
        }
        try:
            check_terminal_account(self.task, self.terminal)
            for _ in self.task.loop(time_out=600, yield_frame=False):
                try:
                    self.state = handlers[self.state]()
                except CommitConflictError:
                    raise
                except RevisionChanged:
                    self.current_plan = None
                    self.state = State.SYNC_INVENTORY
                if self.state == State.DONE:
                    return "done", None
                if self.state == State.BLOCKED:
                    return "blocked", self.failure
                if self.wake_at is not None:
                    return "waiting", self.wake_at
            raise TimeoutError("Loop time out.")
        finally:
            self.observations.clear()
            self._leave()


# Manual callers share instance tails and backoff only while their terminal lives.
_manual_memory = WeakKeyDictionary()


def run_once(task, terminal, *, scanned=None, include_equipment=True, options=DEFAULT_OPTIONS, sale_plan=None):
    """Advance production until the host must wait or resolve a blocker."""
    memory = _manual_memory.setdefault(terminal, _ProductionMemory(terminal.account))
    memory.locked.clear()
    scanned = set() if scanned is None else scanned
    result = ProductionSession(
        task,
        terminal,
        scanned,
        include_equipment,
        _BuildingSession(task),
        memory,
        options=options,
    ).run()
    if terminal.read().get("sales"):
        process_sales(task, terminal, scanned, sale_plan=sale_plan)
    return result
