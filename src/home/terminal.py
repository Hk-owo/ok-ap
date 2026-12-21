"""Durable v3 terminal ledger uniting item and equipment crafting with tab-level freshness."""

import json
import math
import os
import time
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock
from typing import Protocol
from uuid import uuid4

from PySide6.QtCore import QLockFile

from src.core.user_data import HOME_TERMINAL_FILE
from src.data.home_buildings import HomeBuilding
from src.data.home_forging import EQUIPMENT_TARGETS_BY_ID
from src.data.home_orders import (
    BACKPACK_ITEMS,
    FOOD_PRIORITIES,
    PARTICLE_IDS,
    TERMINAL_RECIPES,
    output_ids,
    stock_count,
)
from src.data.home_recipes import FORGING_RECIPES_BY_ID, ForgingRecipe, HomeRecipe
from src.data.home_tabs import (
    PARTICLES,
    REGULAR_TABS,
    CraftKind,
    Order,
    TabKey,
    bag_tab_items,
    equip_tab_key,
    item_output_tabs,
    item_tab_key,
    recipe_input_tabs,
)

LEDGER_VERSION = 3
MAX_QUANTITY = 99999
MIN_EQUIP_QUANTITY = 1
MAX_EQUIP_QUANTITY = 999

STATUS_CRAFTING = "制作中"
STATUS_UNCERTAIN = "批次待核对"
STATUS_INSUFFICIENT_MATERIALS = "原材料不足"
STATUS_RECIPE_NOT_FOUND = "未找到配方"
STATUS_RECIPE_LOCKED = "该套装或难度尚未解锁"

_VALID_BAG_TABS = frozenset(tab for kind, tab in REGULAR_TABS if kind == "bag")
_VALID_EQUIP_SLOTS = frozenset({1, 2, 3, 4, 5})


def _encode_tab(tab: TabKey) -> str:
    return f"{tab[0]}:{tab[1]}"


def _decode_tab(raw: str) -> TabKey:
    if not isinstance(raw, str) or ":" not in raw:
        raise ValueError(f"Invalid tab key: {raw!r}")
    kind, num_s = raw.split(":", 1)
    if not num_s.isdecimal():
        raise ValueError(f"Invalid tab key: {raw!r}")
    num = int(num_s)
    if kind == "bag" and num in _VALID_BAG_TABS:
        return ("bag", num)
    if kind == "equip" and num in _VALID_EQUIP_SLOTS:
        return ("equip", num)
    raise ValueError(f"Invalid tab key: {raw!r}")


class StartJob(Protocol):
    """Read-only structural view of a planned job required to reserve or confirm a batch start."""

    @property
    def kind(self) -> CraftKind: ...

    @property
    def target(self) -> int: ...

    @property
    def recipe_id(self) -> int: ...

    @property
    def recipe_key(self) -> str: ...

    @property
    def request_ids(self) -> tuple[str, ...]: ...

    @property
    def verify_output(self) -> bool: ...

    @property
    def seconds_per_unit(self) -> int: ...

    @property
    def delivery_capped(self) -> bool: ...

    @property
    def inputs(self) -> tuple[tuple[int, int], ...]: ...

    @property
    def verify_tabs(self) -> frozenset[TabKey]: ...

    @property
    def recipe(self) -> HomeRecipe | ForgingRecipe: ...


StillNeededFn = Callable[["TerminalState"], tuple[set[int], set[int]]]


@dataclass(slots=True)
class Rule:
    threshold: int
    quantity: int
    enabled: bool = True
    kiln: bool = False


@dataclass(slots=True)
class CraftRequest:
    target: int
    quantity: int
    source: str = "manual"
    kind: CraftKind = "item"
    queued: int = 0
    done: int = 0
    verify_output: bool = True
    kiln: bool = False
    owner: str = ""
    baseline: int | None = None
    awaiting_baseline: bool = False
    locked_recipes: list[str] = field(default_factory=list)
    status: str = ""
    recipe: str = ""
    id: str = field(default_factory=lambda: uuid4().hex)

    @property
    def item(self) -> int:
        return self.target

    @property
    def remaining(self) -> int:
        progress = self.done if self.verify_output else self.queued
        return max(0, self.quantity - progress)


@dataclass(slots=True)
class UncertainBatch:
    kind: CraftKind
    target: int
    recipe_id: int
    building: str
    quantity: int
    request_ids: list[str] = field(default_factory=list)
    verify_output: bool = True
    created_at: float = 0.0
    id: str = field(default_factory=lambda: uuid4().hex)


@dataclass(slots=True)
class RunningBatch:
    kind: CraftKind
    target: int
    recipe_id: int
    building: str
    slot: int
    quantity: int
    started_at: float
    eta_at: float
    visible_buildings: int = 1
    request_ids: list[str] = field(default_factory=list)
    verify_output: bool = True
    verify_tabs: list[TabKey] = field(default_factory=list)
    consumed_snapshot: dict[int, int] = field(default_factory=dict)
    id: str = field(default_factory=lambda: uuid4().hex)


@dataclass(frozen=True, slots=True)
class ScanOutcome:
    output_progressed: bool
    materials_consumed: bool
    remaining_running: int


@dataclass(slots=True)
class TerminalState:
    updated: float = 0.0
    stale: bool = False
    tab_updated: dict[TabKey, float] = field(default_factory=dict)
    equip_updated: dict[int, float] = field(default_factory=dict)
    stock: Counter[int] = field(default_factory=Counter)
    equip_stock: dict[int, int] = field(default_factory=dict)
    delta: Counter[int] = field(default_factory=Counter)
    # Keep the pre-wave stock baseline visible across partial collections.
    wave_stock: Counter[int] | None = None
    # Per physical stack, initial stock plus units already spent on closed requests.
    request_base: Counter[int] = field(default_factory=Counter)
    rules: dict[int, Rule] = field(default_factory=dict)
    requests: list[CraftRequest] = field(default_factory=list)
    running: list[RunningBatch] = field(default_factory=list)
    uncertain: list[UncertainBatch] = field(default_factory=list)
    delivery: Counter[int] = field(default_factory=Counter)
    next_check: float = 0.0
    issued: list[int] = field(default_factory=list)
    account: str = ""
    saved_rules: dict[str, dict[int, Rule]] = field(default_factory=dict)
    deliver_after: int = 0
    delivery_orders: list[Order] = field(default_factory=list)
    # None means no further board production is armed, even if stock is still reserved.
    delivery_kiln: bool | None = None

    @property
    def pending(self) -> list[CraftRequest]:
        return [r for r in self.requests if r.remaining > 0]

    @property
    def item_requests(self) -> list[CraftRequest]:
        return [r for r in self.pending if r.kind == "item"]

    @property
    def equip_requests(self) -> list[CraftRequest]:
        return [r for r in self.pending if r.kind == "equip"]

    @property
    def has_item_work(self) -> bool:
        """Restock suppression lasts through ordinary item production, including blocked requests."""
        return bool(
            self.item_requests
            or any(b.kind == "item" for b in self.running)
            or any(u.kind == "item" for u in self.uncertain)
        )

    @property
    def has_work(self) -> bool:
        return bool(self.pending or self.running or self.uncertain)

    @property
    def unsettled(self) -> bool:
        return bool(self.has_work or self.delivery or self.delivery_orders or self.deliver_after)

    @property
    def has_full_regular_stock(self) -> bool:
        return bool(self.updated and not self.stale and self.tab_updated.keys() >= REGULAR_TABS)

    def is_tab_fresh(self, tab: TabKey) -> bool:
        return self.tab_updated.get(tab, 0.0) > 0.0

    def is_equip_fresh(self, equip_id: int) -> bool:
        return self.equip_updated.get(equip_id, 0.0) > 0.0 and equip_id in self.equip_stock

    def mark_stale(self) -> None:
        self.stale = True
        self.tab_updated.clear()
        self.equip_updated.clear()

    def mark_tabs_stale(self, tabs: Iterable[TabKey]) -> None:
        for tab in tabs:
            self.tab_updated.pop(tab, None)
            if tab in REGULAR_TABS:
                self.stale = True
            elif tab[0] == "equip":
                slot = tab[1]
                for eid in [k for k in self.equip_updated if EQUIPMENT_TARGETS_BY_ID[k].slot == slot]:
                    self.equip_updated.pop(eid, None)

    def bind_empty(self, account: str) -> None:
        """Only a pristine ledger (including freshly reset legacy stale state) may acquire an owner."""
        if self not in (TerminalState(), TerminalState(stale=True)) or not account:
            raise ValueError("Home ledger already in use")
        self.account = account

    def rebind(self, account: str) -> None:
        if account == self.account:
            return
        if self.unsettled:
            raise ValueError("Unsettled home requests")
        if self.rules:
            self.saved_rules[self.account] = self.rules
        self.rules = self.saved_rules.pop(account, {})
        self.account = account
        self.updated = 0.0
        self.stale = True
        self.tab_updated.clear()
        self.equip_updated.clear()
        self.stock.clear()
        self.equip_stock.clear()
        self.delta.clear()
        self.wave_stock = None
        self.request_base.clear()
        self.delivery_kiln = None
        self.requests.clear()
        self.running.clear()
        self.uncertain.clear()
        self.issued.clear()
        self.next_check = 0.0

    def queue_order(
        self,
        member: str,
        item: int,
        quantity: int,
        *,
        kiln: bool = False,
        verify_output: bool = True,
    ) -> bool:
        if any(r.owner == member for r in self.pending):
            return False
        kind: CraftKind = "equip" if item in EQUIPMENT_TARGETS_BY_ID else "item"
        self.request(
            item,
            quantity,
            "queue",
            kind=kind,
            kiln=kiln if (kind == "item" and verify_output) else False,
            verify_output=verify_output,
            owner=member,
        )
        return True

    def request(
        self,
        target: int,
        quantity: int,
        source: str = "manual",
        *,
        kind: CraftKind | None = None,
        verify_output: bool = True,
        kiln: bool = False,
        owner: str = "",
    ) -> CraftRequest:
        if type(quantity) is not int or quantity <= 0:
            raise ValueError("Invalid crafting request")
        if source in ("board", "rule") and not verify_output:
            raise ValueError("Board and rule requests require output verification")
        resolved_kind: CraftKind = ("equip" if target in EQUIPMENT_TARGETS_BY_ID else "item") if kind is None else kind
        if resolved_kind == "item":
            if (
                target not in TERMINAL_RECIPES
                or quantity > MAX_QUANTITY
                or (source == "board" and target in FOOD_PRIORITIES)
            ):
                raise ValueError("Invalid crafting request")
            if not verify_output:
                req = CraftRequest(
                    target=target,
                    quantity=quantity,
                    source=source,
                    kind="item",
                    verify_output=False,
                    kiln=False,
                    owner=owner,
                )
            else:
                output_tabs = item_output_tabs(target)
                fresh = all(self.is_tab_fresh(t) for t in output_tabs) and not self.uncertain
                awaiting = (not fresh) and source != "board"
                baseline = None if (awaiting or target in FOOD_PRIORITIES) else self.stock[target]
                req = CraftRequest(
                    target=target,
                    quantity=quantity,
                    source=source,
                    kind="item",
                    verify_output=True,
                    kiln=kiln,
                    owner=owner,
                    baseline=baseline,
                    awaiting_baseline=awaiting,
                )
            self.requests.append(req)
            return req

        if resolved_kind == "equip":
            if (
                type(target) is not int
                or target not in EQUIPMENT_TARGETS_BY_ID
                or not (MIN_EQUIP_QUANTITY <= quantity <= MAX_EQUIP_QUANTITY)
                or source in ("board", "rule")
            ):
                raise ValueError("Invalid equipment request")
            if not verify_output:
                req = CraftRequest(
                    target=target,
                    quantity=quantity,
                    source=source,
                    kind="equip",
                    verify_output=False,
                    kiln=False,
                    owner=owner,
                )
            else:
                fresh = self.is_equip_fresh(target) and not self.uncertain
                awaiting = not fresh
                baseline = None if awaiting else self.equip_stock[target]
                req = CraftRequest(
                    target=target,
                    quantity=quantity,
                    source=source,
                    kind="equip",
                    verify_output=True,
                    kiln=False,
                    owner=owner,
                    baseline=baseline,
                    awaiting_baseline=awaiting,
                )
            self.requests.append(req)
            return req

        raise ValueError(f"Unknown request kind: {resolved_kind!r}")

    def request_equipment(
        self,
        item: int,
        quantity: int,
        *,
        verify_output: bool = True,
    ) -> CraftRequest:
        """Append a manual equipment crafting request (unified additive semantics with items)."""
        return self.request(item, quantity, "manual", kind="equip", verify_output=verify_output)

    def _retained_request_base_keys(self) -> set[int]:
        keys: set[int] = set()
        for req in self.requests:
            if not req.verify_output:
                continue
            if req.kind == "equip":
                keys.add(req.target)
            else:
                keys.update(output_ids(req.target))
        return keys

    def cancel_request(self, request_id: str, *, still_needed: StillNeededFn | None = None) -> bool:
        """Cancel one pending request and prune batches/reservations belonging exclusively to it."""
        target_req = next((r for r in self.requests if r.id == request_id), None)
        if target_req is None:
            return False

        self.requests = [r for r in self.requests if r.id != request_id]

        if target_req.source == "board":
            if self.delivery_orders:
                removed_qty = sum(o.quantity for o in self.delivery_orders if o.item == target_req.target)
                self.delivery_orders = [o for o in self.delivery_orders if o.item != target_req.target]
                if removed_qty:
                    self.delivery -= Counter({target_req.target: removed_qty})
                self.deliver_after = len(self.delivery_orders) if self.deliver_after else 0
            else:
                self.delivery.pop(target_req.target, None)
            if not self.delivery:
                self.delivery_kiln = None
        elif (
            target_req.kind == "item"
            and target_req.verify_output
            and target_req.target in self.delivery
            and self.delivery_kiln is not None
            and (self.deliver_after or not self.delivery_orders)
        ):
            self._reconcile_board()

        if target_req.verify_output and target_req.done > 0:
            if target_req.kind == "equip":
                if any(r.kind == "equip" and r.verify_output and r.target == target_req.target for r in self.requests):
                    key = target_req.target
                    cur_base = (
                        self.request_base[key]
                        if key in self.request_base
                        else (
                            target_req.baseline
                            if target_req.baseline is not None
                            else max(0, self.equip_stock.get(key, 0) - target_req.done)
                        )
                    )
                    self.request_base[key] = cur_base + target_req.done
                    consumed_end = (target_req.baseline or 0) + target_req.done
                    for r in self.requests:
                        if r.kind == "equip" and r.verify_output and r.target == key and r.baseline is not None:
                            r.baseline = max(r.baseline, consumed_end)
            else:
                target_outputs = set(output_ids(target_req.target))
                has_family_sibling = any(
                    r.kind == "item" and r.verify_output and not target_outputs.isdisjoint(output_ids(r.target))
                    for r in self.requests
                )
                if has_family_sibling:
                    if target_req.target in FOOD_PRIORITIES:
                        open_exact_done: Counter[int] = Counter()
                        for r in self.requests:
                            if r.kind == "item" and r.verify_output and r.target in target_outputs:
                                open_exact_done[r.target] += r.done
                        left = target_req.done
                        for key in output_ids(target_req.target):
                            cur_base = self.request_base.get(key, self.stock[key])
                            avail = max(0, self.stock[key] - cur_base - open_exact_done[key])
                            take = min(left, avail)
                            if take:
                                self.request_base[key] = cur_base + take
                                left -= take
                                if not left:
                                    break
                    else:
                        key = target_req.target
                        cur_base = (
                            self.request_base[key]
                            if key in self.request_base
                            else (
                                target_req.baseline
                                if target_req.baseline is not None
                                else max(0, self.stock[key] - target_req.done)
                            )
                        )
                        self.request_base[key] = cur_base + target_req.done
                        consumed_end = (target_req.baseline or 0) + target_req.done
                        for r in self.requests:
                            if r.kind == "item" and r.verify_output and r.target == key and r.baseline is not None:
                                r.baseline = max(r.baseline, consumed_end)

        retained = self._retained_request_base_keys()
        self.request_base = Counter({k: v for k, v in self.request_base.items() if k in retained})

        pending_ids = {r.id for r in self.requests}
        needed_items, needed_equips = self._resolve_still_needed(still_needed)

        kept_running: list[RunningBatch] = []
        for batch in self.running:
            had_rids = bool(batch.request_ids)
            batch.request_ids = [rid for rid in batch.request_ids if rid != request_id]
            if not batch.verify_output:
                if any(rid in pending_ids for rid in batch.request_ids):
                    kept_running.append(batch)
                continue
            needed = batch.target in needed_items if batch.kind == "item" else batch.target in needed_equips
            if needed and (not had_rids or any(rid in pending_ids for rid in batch.request_ids)):
                kept_running.append(batch)
        self.running = kept_running

        removed_uncertain: list[UncertainBatch] = []
        kept_uncertain: list[UncertainBatch] = []
        for u in self.uncertain:
            had_rids = bool(u.request_ids)
            u.request_ids = [rid for rid in u.request_ids if rid != request_id]
            if not u.verify_output:
                if any(rid in pending_ids for rid in u.request_ids):
                    kept_uncertain.append(u)
                else:
                    removed_uncertain.append(u)
                continue
            needed = u.target in needed_items if u.kind == "item" else u.target in needed_equips
            if needed and (not had_rids or any(rid in pending_ids for rid in u.request_ids)):
                kept_uncertain.append(u)
            else:
                removed_uncertain.append(u)
        self.uncertain = kept_uncertain

        if removed_uncertain:
            self._invalidate_uncertain_tabs(removed_uncertain)

        active_rids = {rid for b in self.running for rid in b.request_ids} | {
            rid for u in self.uncertain for rid in u.request_ids
        }
        for req in self.requests:
            if req.status in (STATUS_CRAFTING, STATUS_UNCERTAIN) and req.id not in active_rids:
                req.status = ""

        self.next_check = self._compute_next_check(time.time())
        if not self.running and not self.uncertain:
            self.wave_stock = None
        if not self.has_item_work:
            self.issued.clear()
        return True

    def running_count(self, kind: CraftKind, target: int, *, verified_only: bool = False) -> int:
        return sum(
            b.quantity
            for b in self.running
            if b.kind == kind and b.target == target and (not verified_only or b.verify_output)
        )

    def uncertain_count(self, kind: CraftKind, target: int) -> int:
        return sum(u.quantity for u in self.uncertain if u.kind == kind and u.target == target)

    def running_buildings_required(self, *, include_equipment: bool = True) -> dict[HomeBuilding, int]:
        required: dict[HomeBuilding, int] = {}
        for batch in self.running:
            if not include_equipment and batch.kind != "item":
                continue
            building = HomeBuilding(batch.building)
            required[building] = max(required.get(building, 0), batch.visible_buildings)
        return required

    def clear_expired_unverified(self, now: float, *, include_equipment: bool = True) -> None:
        """Drop expired direct-run cooldown batches within scope and refresh wake / wave baselines."""
        self.running = [
            b
            for b in self.running
            if b.verify_output or (not include_equipment and b.kind == "equip") or b.eta_at > now
        ]
        still_active = {rid for b in self.running for rid in b.request_ids}
        for req in self.requests:
            if req.status == STATUS_CRAFTING and req.id not in still_active:
                req.status = ""
        self.next_check = self._compute_next_check(now)
        if not self.running and not self.uncertain:
            self.wave_stock = None

    def clear_running_wave(self, now: float, *, include_equipment: bool = True) -> None:
        """Clear active running batches within scope after all required buildings are confirmed idle."""
        if include_equipment:
            self.running.clear()
        else:
            self.running = [b for b in self.running if b.kind == "equip"]
        still_active = {rid for b in self.running for rid in b.request_ids}
        for req in self.requests:
            if req.status == STATUS_CRAFTING and req.id not in still_active:
                req.status = ""
        self.next_check = self._compute_next_check(now)
        if not self.running:
            self.wave_stock = None

    def mark_recipe_locked(self, request_ids: Collection[str], recipe_key: str) -> None:
        """Persist a locked recipe key on matching requests and mark them locked."""
        for req in self.requests:
            if req.id in request_ids:
                if recipe_key and recipe_key not in req.locked_recipes:
                    req.locked_recipes.append(recipe_key)
                req.status = STATUS_RECIPE_LOCKED

    def mark_requests_status(self, request_ids: Collection[str], status: str) -> None:
        """Update the user-visible status on matching requests."""
        for req in self.requests:
            if req.id in request_ids:
                req.status = status

    def estimated_check(self) -> float:
        """Jobs on one building are serial; distinct buildings work in parallel (verified batches only)."""
        ends: dict[str, float] = {}
        for batch in self.running:
            if not batch.verify_output:
                continue
            duration = max(0.0, batch.eta_at - batch.started_at)
            ends[batch.building] = max(ends.get(batch.building, 0.0), batch.started_at) + duration
        return max(ends.values(), default=0.0)

    def _compute_next_check(self, now: float) -> float:
        """Compute next wake time: verified waves cap at +300s; direct cooldowns wake at earliest slot release."""
        verified = [b for b in self.running if b.verify_output]
        if verified:
            return min(self.estimated_check(), now + 300)
        unverified = [b for b in self.running if not b.verify_output]
        if unverified:
            return min(b.eta_at for b in unverified)
        return 0.0

    def reserve_start(self, job: StartJob, building: HomeBuilding, count: int) -> UncertainBatch:
        """Freeze the pre-click inventory and persist an unconfirmed start before clicking Start."""
        if job.verify_output and self.wave_stock is None:
            self.wave_stock = self.stock.copy()
        if job.verify_output and job.kind == "item":
            item = job.target
            if item in FOOD_PRIORITIES:
                ids = output_ids(item)
                available = Counter({key: self.stock[key] for key in ids})
                for req in self.requests:
                    if req.kind == "item" and req.verify_output and req.target in ids:
                        available[req.target] -= req.done
                if available.total() < sum(self.request_base.get(key, available[key]) for key in ids):
                    for key in ids:
                        self.request_base[key] = available[key]
            else:
                for req in self.requests:
                    if req.kind == "item" and req.verify_output and req.target == item and req.baseline is not None:
                        req.baseline = min(req.baseline, self.stock[item])
                if item in self.request_base and not any(
                    r.kind == "item"
                    and r.verify_output
                    and r.target in FOOD_PRIORITIES
                    and item in output_ids(r.target)
                    for r in self.requests
                ):
                    self.request_base[item] = min(self.request_base[item], self.stock[item])
        elif job.verify_output and job.kind == "equip" and job.target in self.equip_stock:
            equip_id = job.target
            current_count = self.equip_stock[equip_id]
            for req in self.requests:
                if req.kind == "equip" and req.verify_output and req.target == equip_id and req.baseline is not None:
                    req.baseline = min(req.baseline, current_count)
            if equip_id in self.request_base:
                self.request_base[equip_id] = min(self.request_base[equip_id], current_count)

        entry = UncertainBatch(
            kind=job.kind,
            target=job.target,
            recipe_id=job.recipe_id,
            building=building.value,
            quantity=count,
            request_ids=list(job.request_ids),
            verify_output=job.verify_output,
            created_at=time.time(),
        )
        self.uncertain.append(entry)
        for req in self.requests:
            if req.id in job.request_ids:
                req.status = STATUS_UNCERTAIN
                if job.recipe_key:
                    req.recipe = job.recipe_key
        return entry

    def _record_queued(self, job: StartJob, count: int) -> None:
        """Credit confirmed enqueued units to matching target requests in FIFO order."""
        if count <= 0:
            return
        matched = [
            req
            for req in self.requests
            if req.id in job.request_ids
            and req.kind == job.kind
            and req.verify_output == job.verify_output
            and req.target == job.target
        ]
        if not matched:
            return
        left = count
        for req in matched:
            headroom = max(0, req.quantity - req.queued)
            take = min(left, headroom)
            if take:
                req.queued += take
                left -= take
                if not left:
                    return
        target = next((req for req in matched if req.remaining > 0), matched[-1])
        target.queued += left

    def confirm_start(
        self,
        uncertain_id: str,
        *,
        job: StartJob,
        building: HomeBuilding,
        slot: int,
        count: int,
        visible_buildings: int = 1,
        started_at: float | None = None,
    ) -> RunningBatch | None:
        """Promote a confirmed start out of ``uncertain`` and update running / queued facts."""
        self.uncertain = [u for u in self.uncertain if u.id != uncertain_id]
        now = time.time() if started_at is None else started_at

        duration = job.seconds_per_unit * count
        eta = now + duration
        self._record_queued(job, count)

        if not job.verify_output:
            # Clicking Start immediately spends raw inputs and queues output without a follow-up scan.
            stale_tabs = set(recipe_input_tabs(job.recipe))
            if job.kind == "equip":
                stale_tabs.add(equip_tab_key(job.target))
            else:
                stale_tabs.update(item_output_tabs(job.target))
            if stale_tabs:
                self.mark_tabs_stale(stale_tabs)
            still_remaining = False
            for req in self.requests:
                if req.id in job.request_ids and not req.verify_output:
                    req.status = STATUS_CRAFTING if req.remaining > 0 else ""
                    if job.recipe_key:
                        req.recipe = job.recipe_key
                    if req.remaining > 0:
                        still_remaining = True
            self.requests = self.pending
            pending_ids = {r.id for r in self.requests}
            # Drop cooldown batches whose unverified requests have already finished queuing.
            self.running = [
                b for b in self.running if b.verify_output or any(rid in pending_ids for rid in b.request_ids)
            ]
            # Only record a slot-cooldown batch when more runs are waiting for building slots,
            # not when delivery reservations already capped this request.
            if not still_remaining or job.delivery_capped:
                if not self.running and not self.uncertain:
                    self.wave_stock = None
                    self.next_check = 0.0
                elif self.running:
                    self.next_check = self._compute_next_check(now)
                return None
            batch = RunningBatch(
                kind=job.kind,
                target=job.target,
                recipe_id=job.recipe_id,
                building=building.value,
                slot=slot,
                quantity=count,
                started_at=now,
                eta_at=eta,
                visible_buildings=max(1, visible_buildings),
                request_ids=list(job.request_ids),
                verify_output=False,
                verify_tabs=[],
                consumed_snapshot={},
            )
            self.running.append(batch)
            self.next_check = self._compute_next_check(now)
            return batch

        # Verified batch: capture pre-start raw counts so revisit can prove materials were consumed.
        consumed_snapshot: dict[int, int] = {}
        for key, _ in job.inputs:
            if key == PARTICLES:
                for pid in PARTICLE_IDS:
                    consumed_snapshot[pid] = self.stock.get(pid, 0)
            elif key in BACKPACK_ITEMS:
                consumed_snapshot[key] = self.stock.get(key, 0)
        if job.kind == "equip":
            for s in job.recipe.ingredients:
                for opt in s.options:
                    if opt.item.item_id in BACKPACK_ITEMS:
                        consumed_snapshot[opt.item.item_id] = self.stock.get(opt.item.item_id, 0)

        batch = RunningBatch(
            kind=job.kind,
            target=job.target,
            recipe_id=job.recipe_id,
            building=building.value,
            slot=slot,
            quantity=count,
            started_at=now,
            eta_at=eta,
            visible_buildings=max(1, visible_buildings),
            request_ids=list(job.request_ids),
            verify_output=True,
            verify_tabs=sorted(job.verify_tabs),
            consumed_snapshot=consumed_snapshot,
        )
        self.running.append(batch)
        self.next_check = min(self.estimated_check(), now + 300)
        for req in self.requests:
            if req.id in job.request_ids:
                req.status = STATUS_CRAFTING
                if job.recipe_key:
                    req.recipe = job.recipe_key
        return batch

    def _invalidate_uncertain_tabs(self, batches: Iterable[UncertainBatch]) -> None:
        affected: set[TabKey] = set()
        for u in batches:
            if u.kind == "equip":
                affected.add(equip_tab_key(u.target))
                affected.update(recipe_input_tabs(FORGING_RECIPES_BY_ID[u.recipe_id]))
            else:
                affected.update(item_output_tabs(u.target))
                affected.update(recipe_input_tabs(TERMINAL_RECIPES[u.target]))
        if affected:
            self.mark_tabs_stale(affected)

    def clear_uncertain(self) -> None:
        """Clear manual-review blocks after the user confirms the in-game queues."""
        batches = list(self.uncertain)
        self.uncertain.clear()
        for req in self.requests:
            if req.status == STATUS_UNCERTAIN:
                req.status = ""
        if batches:
            self._invalidate_uncertain_tabs(batches)

    @staticmethod
    def _credit_exact_requests(
        reqs: Iterable[CraftRequest],
        before: Mapping[int, int],
        current: Mapping[int, int],
        base: Counter[int],
        *,
        available: Counter[int] | None = None,
    ) -> tuple[Counter[int], set[int], set[int]]:
        """FIFO-credit exact-ID verified requests (items or equipment) and lock awaiting baselines."""
        allocated: Counter[int] = Counter()
        open_done: Counter[int] = Counter()
        open_keys: set[int] = set()
        locked_keys: set[int] = set()
        batch = list(reqs)

        for req in batch:
            if req.awaiting_baseline:
                continue
            key = req.target
            cur = current.get(key, 0)
            start = max(before.get(key, 0) - req.done, base[key]) if req.baseline is None else req.baseline
            req.baseline = max(start, allocated[key])
            req.done = min(req.quantity, max(0, cur - req.baseline))
            allocated[key] = req.baseline + req.done
            if available is not None:
                available[key] -= req.done
            if not req.remaining:
                base[key] += req.done
            else:
                open_done[key] += req.done
                open_keys.add(key)

        for req in batch:
            if not req.awaiting_baseline:
                continue
            key = req.target
            cur = current.get(key, 0)
            req.awaiting_baseline = False
            req.baseline = max(cur, allocated[key])
            req.done = 0
            allocated[key] = req.baseline
            locked_keys.add(key)

        return open_done, open_keys, locked_keys

    def _credit_requests(
        self,
        before_items: Counter[int],
        current_items: Counter[int],
        scanned_tabs: set[TabKey],
        scanned_bag_items: set[int],
        equip_counts: dict[int, int],
    ) -> None:
        """Recompute verified item and equipment requests from scanned tabs without double-counting dips."""
        if scanned_bag_items:
            base = before_items.copy()
            for key, count in self.request_base.items():
                base[key] = count
            available = current_items.copy()
            available.subtract(base)

            eligible_items = [
                req
                for req in self.requests
                if req.kind == "item" and req.verify_output and item_output_tabs(req.target) <= scanned_tabs
            ]
            exact_items = [req for req in eligible_items if req.target not in FOOD_PRIORITIES]
            priority_items = [req for req in eligible_items if req.target in FOOD_PRIORITIES]

            open_exact_done, open_exact_keys, locked_exact_keys = self._credit_exact_requests(
                exact_items,
                before_items,
                current_items,
                base,
                available=available,
            )

            open_priority_ids: set[int] = set()
            for req in priority_items:
                if req.awaiting_baseline:
                    continue
                req.done = min(req.quantity, max(0, stock_count(available, req.target)))
                left = req.done
                for key in output_ids(req.target):
                    used = min(left, max(0, available[key]))
                    available[key] -= used
                    if not req.remaining:
                        base[key] += used
                    left -= used
                if req.remaining:
                    open_priority_ids.update(output_ids(req.target))

            for key in locked_exact_keys:
                if key not in open_priority_ids:
                    base[key] = (
                        max(base[key], current_items[key] - open_exact_done[key])
                        if key in open_exact_keys
                        else current_items[key]
                    )

            for req in priority_items:
                if not req.awaiting_baseline:
                    continue
                req.awaiting_baseline = False
                req.done = 0
                ids = output_ids(req.target)
                if open_priority_ids.isdisjoint(ids):
                    for key in ids:
                        base[key] = current_items[key] - open_exact_done[key]

            for req in eligible_items:
                if req.remaining:
                    for key in output_ids(req.target):
                        self.request_base[key] = base[key]

        if equip_counts:
            before_equip = {eid: self.equip_stock.get(eid, count) for eid, count in equip_counts.items()}
            self.equip_stock.update(equip_counts)
            equip_base = Counter({eid: self.request_base.get(eid, before_equip[eid]) for eid in equip_counts})
            eligible_equips = [
                req for req in self.requests if req.kind == "equip" and req.verify_output and req.target in equip_counts
            ]
            open_done, open_keys, locked_keys = self._credit_exact_requests(
                eligible_equips,
                before_equip,
                equip_counts,
                equip_base,
            )
            for key in locked_keys:
                equip_base[key] = (
                    max(equip_base[key], equip_counts[key] - open_done[key]) if key in open_keys else equip_counts[key]
                )
            for eid in equip_counts:
                self.request_base[eid] = equip_base[eid]

    def _resolve_still_needed(self, still_needed: StillNeededFn | None) -> tuple[set[int], set[int]]:
        """Resolve verified targets that still need active batches.

        Callers operating on ledgers that may contain intermediate-item batches must pass
        ``still_needed=still_needed_verified`` (from ``src.home.planning``). When omitted,
        direct pending request targets are used and batches linked to another still-pending
        verified request raise instead of being silently pruned.
        """
        if still_needed is not None:
            return still_needed(self)
        needed_items = {r.target for r in self.item_requests if r.verify_output}
        needed_equips = {r.target for r in self.equip_requests if r.verify_output}
        pending_by_id = {r.id: r for r in self.pending if r.verify_output}
        if any(
            b.verify_output
            and b.kind == "item"
            and b.target not in needed_items
            and any(
                (req := pending_by_id.get(rid)) is not None and (req.kind == "equip" or req.target != b.target)
                for rid in b.request_ids
            )
            for b in (*self.running, *self.uncertain)
        ):
            raise ValueError("still_needed callback is required when active intermediate item batches exist")
        return needed_items, needed_equips

    def apply_tab_scan(
        self,
        tabs: Iterable[TabKey],
        bag_counts: dict[int, int] | Counter[int] | None = None,
        equip_counts: dict[int, int] | None = None,
        *,
        full_regular: bool = False,
        now: float | None = None,
        still_needed: StillNeededFn | None = None,
    ) -> ScanOutcome:
        """Apply a full or partial tab scan to the ledger without corrupting unscanned tabs."""
        scanned_tabs = set(REGULAR_TABS) if full_regular else set(tabs)
        bag_counts = bag_counts or {}
        equip_counts = equip_counts or {}
        if any(k not in BACKPACK_ITEMS or type(v) is not int or v < 0 for k, v in bag_counts.items()):
            raise ValueError("Invalid inventory")
        if any(k not in EQUIPMENT_TARGETS_BY_ID or type(v) is not int or v < 0 for k, v in equip_counts.items()):
            raise ValueError("Invalid equipment inventory")

        stamp = time.time() if now is None else now
        new_stock = self.stock.copy()
        scanned_bag_items: set[int] = set()
        for kind, tab_id in scanned_tabs:
            if kind != "bag":
                continue
            tab_items = bag_tab_items(tab_id)
            scanned_bag_items.update(tab_items)
            for key in tab_items:
                new_stock.pop(key, None)
            for key, value in bag_counts.items():
                if key in tab_items and value > 0:
                    new_stock[key] = value

        # Check material consumption against probabilistic forge batches before overwriting stock,
        # and ratchet each snapshot down so a stalled wave cannot report consumption twice.
        materials_consumed = False
        for batch in self.running:
            if batch.kind != "equip":
                continue
            for item_id, snap_qty in list(batch.consumed_snapshot.items()):
                if item_id in scanned_bag_items:
                    cur_qty = new_stock.get(item_id, 0)
                    if cur_qty < snap_qty:
                        materials_consumed = True
                        batch.consumed_snapshot[item_id] = cur_qty

        before_wave = self.wave_stock if self.wave_stock is not None else self.stock
        if full_regular:
            delta = new_stock.copy()
            delta.subtract(before_wave if self.updated else new_stock)
            self.delta = Counter({k: v for k, v in delta.items() if v})
        elif scanned_bag_items:
            for key in scanned_bag_items:
                had_prior = self.updated > 0 or self.wave_stock is not None or self.is_tab_fresh(item_tab_key(key))
                prev = before_wave.get(key, 0) if had_prior else new_stock.get(key, 0)
                diff = new_stock.get(key, 0) - prev
                if diff:
                    self.delta[key] = diff
                else:
                    self.delta.pop(key, None)

        orig_requests = list(self.requests)
        prev_done = {r.id: r.done for r in orig_requests}
        credit_before = self.stock if self.wave_stock is not None else before_wave
        if scanned_bag_items or equip_counts:
            self._credit_requests(credit_before, new_stock, scanned_tabs, scanned_bag_items, equip_counts)

        output_progressed = any(r.done > prev_done.get(r.id, 0) for r in orig_requests)
        self.requests = self.pending
        retained = self._retained_request_base_keys()
        self.request_base = Counter({k: v for k, v in self.request_base.items() if k in retained})

        self.stock = new_stock
        for tab in scanned_tabs:
            if tab[0] == "equip":
                continue
            self.tab_updated[tab] = stamp
        for eid in equip_counts:
            self.equip_updated[eid] = stamp
        if full_regular or self.tab_updated.keys() >= REGULAR_TABS:
            self.updated = stamp
            self.stale = False

        if self.delivery_kiln is not None and (self.deliver_after or not self.delivery_orders):
            board_tabs = {tab for key in self.delivery for tab in item_output_tabs(key)}
            if board_tabs <= self.tab_updated.keys():
                self._reconcile_board()

        needed_items, needed_equips = self._resolve_still_needed(still_needed)
        pending_ids = {r.id for r in self.requests}

        kept_running: list[RunningBatch] = []
        for batch in self.running:
            if not batch.verify_output:
                if any(rid in pending_ids for rid in batch.request_ids) and stamp < batch.eta_at:
                    kept_running.append(batch)
                continue
            if batch.kind == "item":
                if batch.target in needed_items:
                    kept_running.append(batch)
            else:
                if batch.target in needed_equips:
                    kept_running.append(batch)
        self.running = kept_running
        if any(not b.verify_output for b in self.running):
            self.next_check = self._compute_next_check(stamp)
        else:
            self.next_check = 0.0

        kept_uncertain: list[UncertainBatch] = []
        for u in self.uncertain:
            if not u.verify_output:
                if any(rid in pending_ids for rid in u.request_ids):
                    kept_uncertain.append(u)
                continue
            if u.kind == "item":
                if u.target in needed_items:
                    kept_uncertain.append(u)
            else:
                if u.target in needed_equips:
                    kept_uncertain.append(u)
        self.uncertain = kept_uncertain

        # Reset transient crafting status on requests no longer attached to running/uncertain batches.
        active_rids = {rid for b in self.running for rid in b.request_ids} | {
            rid for u in self.uncertain for rid in u.request_ids
        }
        for req in self.requests:
            if req.status == STATUS_CRAFTING and req.id not in active_rids:
                req.status = ""

        self.wave_stock = before_wave if (self.running or self.uncertain) else None
        return ScanOutcome(
            output_progressed=output_progressed,
            materials_consumed=materials_consumed,
            remaining_running=len(self.running),
        )

    def apply_full_scan(
        self,
        counts: dict[int, int] | Counter[int],
        *,
        now: float | None = None,
        still_needed: StillNeededFn | None = None,
    ) -> ScanOutcome:
        """Commit a complete regular backpack scan (all 5 categories + elemental particles)."""
        return self.apply_tab_scan(
            REGULAR_TABS,
            bag_counts=counts,
            full_regular=True,
            now=now,
            still_needed=still_needed,
        )

    def snapshot(
        self,
        counts: dict[int, int] | Counter[int],
        *,
        still_needed: StillNeededFn | None = None,
    ) -> list[RunningBatch]:
        """Convenience alias for a full regular scan returning remaining running batches."""
        self.apply_full_scan(counts, still_needed=still_needed)
        return list(self.running)

    def replenish(self, issued: set[int]) -> None:
        """Run at most once per item per operation, only when full regular stock is fresh."""
        if not self.has_full_regular_stock:
            return
        busy = (
            {r.target for r in self.item_requests}
            | {b.target for b in self.running if b.kind == "item"}
            | {u.target for u in self.uncertain if u.kind == "item"}
        )
        for item, rule in self.rules.items():
            if (
                rule.enabled
                and item not in issued
                and item not in busy
                and stock_count(self.stock, item) < rule.threshold
            ):
                self.request(item, rule.quantity, "rule", kiln=rule.kiln, verify_output=True)
                issued.add(item)

    def order(self, targets, *, kiln: bool, followup=()) -> None:
        """Reserve the board's full demand and issue verified requests for uncovered quantities."""
        if any(key not in BACKPACK_ITEMS for key in targets):
            raise ValueError("Invalid delivery item")
        if any(b.kind == "item" for b in self.running) or self.uncertain:
            raise ValueError("Reconcile active batches before replacing board orders")
        self.delivery = Counter(targets)
        self.delivery_orders = list(followup)
        self.deliver_after = len(self.delivery_orders)
        self.delivery_kiln = kiln if self.delivery else None
        self._reconcile_board(replace=True)

    def _reconcile_board(self, *, replace: bool = False) -> None:
        requested: Counter[int] = Counter()
        for req in self.item_requests:
            if req.source != "board" and req.verify_output:
                requested[req.target] += req.remaining
        missing = self.delivery - self.stock - requested

        kept: list[CraftRequest] = []
        for req in self.pending:
            if req.kind == "item" and req.source == "board":
                remaining = 0 if replace else missing.pop(req.target, 0)
                if remaining <= 0:
                    if req.target in self.request_base:
                        self.request_base[req.target] += req.done
                    continue
                req.quantity = req.done + remaining
            kept.append(req)
        self.requests = kept
        retained = self._retained_request_base_keys()
        self.request_base = Counter({k: v for k, v in self.request_base.items() if k in retained})
        if not self.deliver_after and self.delivery <= self.stock:
            self.delivery_kiln = None
        if self.delivery_kiln is not None:
            for key, count in missing.items():
                if key in TERMINAL_RECIPES:
                    self.request(key, count, "board", kiln=self.delivery_kiln, verify_output=True)

    @property
    def ready_to_deliver(self) -> bool:
        if not (
            self.deliver_after
            and not any(b.kind == "item" for b in self.running)
            and not self.uncertain
            and self.delivery <= self.stock
        ):
            return False
        if self.has_full_regular_stock:
            return True
        delivery_tabs = {tab for key in self.delivery for tab in item_output_tabs(key)}
        return bool(delivery_tabs) and all(self.is_tab_fresh(tab) for tab in delivery_tabs)

    def confirm_delivery(self, order: Order) -> None:
        """Release one matching card's reservation after the board counter confirms it."""
        self.delivery_orders.remove(order)
        self.deliver_after = 0
        self.delivery_kiln = None
        self.delivery -= Counter({order.item: order.quantity})
        self.mark_stale()

    def cancel_pending(self) -> None:
        self.requests.clear()
        self.request_base.clear()
        self.wave_stock = None
        self.running.clear()
        self.uncertain.clear()
        self.delivery.clear()
        self.delivery_orders.clear()
        self.deliver_after = 0
        self.delivery_kiln = None
        self.issued.clear()
        self.next_check = 0.0
        self.mark_stale()


def _counts(values) -> Counter[int]:
    if not isinstance(values, dict):
        raise ValueError("Invalid inventory counts")
    return Counter({int(k): v for k, v in values.items()})


def _valid_amount(n) -> bool:
    return type(n) is int and 0 < n <= MAX_QUANTITY


def _valid_ts(v) -> bool:
    return type(v) in (int, float) and math.isfinite(v) and v >= 0


def _valid_tab(tab) -> bool:
    return (
        isinstance(tab, tuple)
        and len(tab) == 2
        and type(tab[1]) is int
        and ((tab[0] == "bag" and tab[1] in _VALID_BAG_TABS) or (tab[0] == "equip" and tab[1] in _VALID_EQUIP_SLOTS))
    )


def _clone_state(state: TerminalState) -> TerminalState:
    return TerminalState(
        updated=state.updated,
        stale=state.stale,
        tab_updated=dict(state.tab_updated),
        equip_updated=dict(state.equip_updated),
        stock=Counter(state.stock),
        equip_stock=dict(state.equip_stock),
        delta=Counter(state.delta),
        wave_stock=Counter(state.wave_stock) if state.wave_stock is not None else None,
        request_base=Counter(state.request_base),
        rules={k: Rule(v.threshold, v.quantity, v.enabled, v.kiln) for k, v in state.rules.items()},
        requests=[
            CraftRequest(
                target=r.target,
                quantity=r.quantity,
                source=r.source,
                kind=r.kind,
                queued=r.queued,
                done=r.done,
                verify_output=r.verify_output,
                kiln=r.kiln,
                owner=r.owner,
                baseline=r.baseline,
                awaiting_baseline=r.awaiting_baseline,
                locked_recipes=list(r.locked_recipes),
                status=r.status,
                recipe=r.recipe,
                id=r.id,
            )
            for r in state.requests
        ],
        running=[
            RunningBatch(
                kind=b.kind,
                target=b.target,
                recipe_id=b.recipe_id,
                building=b.building,
                slot=b.slot,
                quantity=b.quantity,
                started_at=b.started_at,
                eta_at=b.eta_at,
                visible_buildings=b.visible_buildings,
                request_ids=list(b.request_ids),
                verify_output=b.verify_output,
                verify_tabs=list(b.verify_tabs),
                consumed_snapshot=dict(b.consumed_snapshot),
                id=b.id,
            )
            for b in state.running
        ],
        uncertain=[
            UncertainBatch(
                kind=u.kind,
                target=u.target,
                recipe_id=u.recipe_id,
                building=u.building,
                quantity=u.quantity,
                request_ids=list(u.request_ids),
                verify_output=u.verify_output,
                created_at=u.created_at,
                id=u.id,
            )
            for u in state.uncertain
        ],
        delivery=Counter(state.delivery),
        next_check=state.next_check,
        issued=list(state.issued),
        account=state.account,
        saved_rules={
            owner: {k: Rule(v.threshold, v.quantity, v.enabled, v.kiln) for k, v in owner_rules.items()}
            for owner, owner_rules in state.saved_rules.items()
        },
        deliver_after=state.deliver_after,
        delivery_orders=list(state.delivery_orders),
        delivery_kiln=state.delivery_kiln,
    )


class TerminalStore:
    """Short transactions shared between the Qt thread and executor. Never hold a lock during game I/O."""

    def __init__(self, path: Path = HOME_TERMINAL_FILE):
        self.path = path
        self._lock = RLock()
        self._version = 0
        self._cached_path: Path | None = None
        self._cached_bytes: bytes | None = None
        self._cached_state: TerminalState | None = None

    def _parse_bytes(self, raw: bytes) -> TerminalState:
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Invalid terminal file")
        version = data.get("version")
        if version in (1, 2):
            # Clean break from legacy v1/v2 ledgers: prompt the user to refresh once.
            return TerminalState(stale=True)
        if version != LEDGER_VERSION:
            raise ValueError("Invalid terminal file")

        try:
            tab_updated = {_decode_tab(k): v for k, v in data.get("tab_updated", {}).items()}
            equip_updated = {int(k): v for k, v in data.get("equip_updated", {}).items()}
            equip_stock = {int(k): v for k, v in data.get("equip_stock", {}).items()}
            requests = [CraftRequest(**r) for r in data["requests"]]
            running = [
                RunningBatch(
                    kind=row["kind"],
                    target=row["target"],
                    recipe_id=row["recipe_id"],
                    building=row["building"],
                    slot=row["slot"],
                    quantity=row["quantity"],
                    started_at=row["started_at"],
                    eta_at=row["eta_at"],
                    visible_buildings=row.get("visible_buildings", 1),
                    request_ids=row.get("request_ids", []),
                    verify_output=row.get("verify_output", True),
                    verify_tabs=[_decode_tab(t) for t in row.get("verify_tabs", [])],
                    consumed_snapshot={int(k): v for k, v in row.get("consumed_snapshot", {}).items()},
                    id=row.get("id", uuid4().hex),
                )
                for row in data.get("running", [])
            ]
            uncertain = [UncertainBatch(**row) for row in data.get("uncertain", [])]
            rules = {int(key): Rule(**value) for key, value in data.get("rules", {}).items()}
            saved_rules = {
                owner: {int(key): Rule(**value) for key, value in owner_rules.items()}
                for owner, owner_rules in data.get("saved_rules", {}).items()
            }
            delivery_orders = [Order(**row) for row in data.get("delivery_orders", [])]
            state = TerminalState(
                updated=data["updated"],
                stale=data["stale"],
                tab_updated=tab_updated,
                equip_updated=equip_updated,
                stock=_counts(data["stock"]),
                equip_stock=equip_stock,
                delta=_counts(data["delta"]),
                wave_stock=_counts(data["wave_stock"]) if data.get("wave_stock") is not None else None,
                request_base=_counts(data.get("request_base", {})),
                rules=rules,
                requests=requests,
                running=running,
                uncertain=uncertain,
                delivery=_counts(data["delivery"]),
                next_check=data.get("next_check", 0.0),
                issued=data.get("issued", []),
                account=data.get("account", ""),
                saved_rules=saved_rules,
                deliver_after=data.get("deliver_after", 0),
                delivery_orders=delivery_orders,
                delivery_kiln=data.get("delivery_kiln"),
            )
        except (TypeError, ValueError, KeyError, AttributeError) as error:
            raise ValueError("Invalid terminal data") from error
        self._validate(state)
        state.requests = state.pending
        return state

    def read_snapshot(self) -> tuple[int, TerminalState]:
        """Return ``(version, isolated_state)`` reusing the parsed snapshot whenever file bytes match."""
        with self._lock:
            path = self.path
            try:
                raw = path.read_bytes()
            except FileNotFoundError:
                if self._cached_bytes is not None or self._cached_path != path:
                    self._cached_path = path
                    self._cached_bytes = None
                    self._cached_state = None
                    self._version += 1
                return self._version, TerminalState()
            if path == self._cached_path and raw == self._cached_bytes and self._cached_state is not None:
                return self._version, _clone_state(self._cached_state)
            try:
                state = self._parse_bytes(raw)
            except Exception:
                self._cached_path = None
                self._cached_bytes = None
                self._cached_state = None
                self._version += 1
                raise
            self._cached_path = path
            self._cached_bytes = raw
            self._cached_state = _clone_state(state)
            self._version += 1
            return self._version, state

    def read(self) -> TerminalState:
        return self.read_snapshot()[1]

    @staticmethod
    def _validate(state: TerminalState) -> None:
        try:
            time.localtime(state.updated)
        except (OSError, OverflowError, TypeError, ValueError) as error:
            raise ValueError("Invalid terminal timestamp") from error

        reserved: Counter[int] = Counter()
        for order in state.delivery_orders:
            if type(order.item) is not int or order.item not in BACKPACK_ITEMS or not _valid_amount(order.quantity):
                raise ValueError("Invalid delivery order")
            reserved[order.item] += order.quantity

        if (
            not _valid_ts(state.updated)
            or type(state.stale) is not bool
            or any(not _valid_tab(tab) or not _valid_ts(ts) for tab, ts in state.tab_updated.items())
            or any(
                type(k) is not int or k not in EQUIPMENT_TARGETS_BY_ID or not _valid_ts(ts)
                for k, ts in state.equip_updated.items()
            )
            or not _valid_ts(state.next_check)
            or type(state.deliver_after) is not int
            or state.deliver_after < 0
            or (state.delivery_kiln is not None and type(state.delivery_kiln) is not bool)
            or len(state.delivery_orders) > 15
            or (state.delivery_orders and reserved != state.delivery)
            or state.deliver_after not in (0, len(state.delivery_orders))
            or not isinstance(state.account, str)
            or state.account in state.saved_rules
            or not isinstance(state.issued, list)
            or any(k not in TERMINAL_RECIPES for k in state.issued)
            or any(
                k not in TERMINAL_RECIPES
                or not _valid_amount(v.threshold)
                or not _valid_amount(v.quantity)
                or type(v.enabled) is not bool
                or type(v.kiln) is not bool
                for rules in (state.rules, *state.saved_rules.values())
                for k, v in rules.items()
            )
            or len({r.id for r in state.requests}) != len(state.requests)
            or any(
                not isinstance(r.id, str)
                or not r.id
                or r.kind not in ("item", "equip")
                or type(r.quantity) is not int
                or type(r.queued) is not int
                or r.queued < 0
                or type(r.done) is not int
                or type(r.verify_output) is not bool
                or (not r.verify_output and r.done != 0)
                or type(r.kiln) is not bool
                or type(r.awaiting_baseline) is not bool
                or not isinstance(r.owner, str)
                or not isinstance(r.status, str)
                or not isinstance(r.recipe, str)
                or not isinstance(r.locked_recipes, list)
                or any(not isinstance(k, str) for k in r.locked_recipes)
                or r.source not in ("board", "manual", "rule", "queue")
                or (r.source in ("board", "rule") and not r.verify_output)
                or not 0 <= r.done <= r.quantity
                or (r.kind == "item" and (r.target not in TERMINAL_RECIPES or not _valid_amount(r.quantity)))
                or (r.kind == "item" and r.source == "board" and r.target in FOOD_PRIORITIES)
                or (
                    r.kind == "equip"
                    and (
                        r.target not in EQUIPMENT_TARGETS_BY_ID
                        or not (MIN_EQUIP_QUANTITY <= r.quantity <= MAX_EQUIP_QUANTITY)
                        or r.source in ("board", "rule")
                    )
                )
                or (
                    r.baseline is not None
                    and (
                        type(r.baseline) is not int
                        or r.baseline < 0
                        or (r.kind == "item" and r.target in FOOD_PRIORITIES)
                    )
                )
                for r in state.requests
            )
            or len({b.id for b in state.running}) != len(state.running)
            or any(
                not isinstance(b.id, str)
                or not b.id
                or b.kind not in ("item", "equip")
                or type(b.recipe_id) is not int
                or not isinstance(b.request_ids, list)
                or any(not isinstance(rid, str) for rid in b.request_ids)
                or not _valid_amount(b.quantity)
                or type(b.slot) is not int
                or not 0 <= b.slot < 4
                or type(b.visible_buildings) is not int
                or b.visible_buildings <= 0
                or type(b.verify_output) is not bool
                or not isinstance(b.verify_tabs, list)
                or any(not _valid_tab(tab) for tab in b.verify_tabs)
                or not _valid_ts(b.started_at)
                or not _valid_ts(b.eta_at)
                or (
                    b.kind == "item"
                    and (
                        b.target not in TERMINAL_RECIPES
                        or HomeBuilding(b.building) not in TERMINAL_RECIPES[b.target].buildings
                    )
                )
                or (
                    b.kind == "equip"
                    and (
                        b.target not in EQUIPMENT_TARGETS_BY_ID
                        or b.recipe_id not in FORGING_RECIPES_BY_ID
                        or HomeBuilding(b.building) != HomeBuilding.FORGE
                    )
                )
                or any(k not in BACKPACK_ITEMS or type(v) is not int or v < 0 for k, v in b.consumed_snapshot.items())
                for b in state.running
            )
            or len({u.id for u in state.uncertain}) != len(state.uncertain)
            or any(
                not isinstance(u.id, str)
                or not u.id
                or u.kind not in ("item", "equip")
                or type(u.recipe_id) is not int
                or not isinstance(u.request_ids, list)
                or any(not isinstance(rid, str) for rid in u.request_ids)
                or not _valid_amount(u.quantity)
                or type(u.verify_output) is not bool
                or not _valid_ts(u.created_at)
                or (
                    u.kind == "item"
                    and (
                        u.target not in TERMINAL_RECIPES
                        or HomeBuilding(u.building) not in TERMINAL_RECIPES[u.target].buildings
                    )
                )
                or (
                    u.kind == "equip"
                    and (
                        u.target not in EQUIPMENT_TARGETS_BY_ID
                        or u.recipe_id not in FORGING_RECIPES_BY_ID
                        or HomeBuilding(u.building) != HomeBuilding.FORGE
                    )
                )
                for u in state.uncertain
            )
            or any(k not in BACKPACK_ITEMS or type(v) is not int for k, v in state.delta.items())
            or any(
                k not in BACKPACK_ITEMS or type(v) is not int or v < 0
                for table in (state.stock, state.wave_stock or {}, state.delivery)
                for k, v in table.items()
            )
            or any(
                (k not in BACKPACK_ITEMS and k not in EQUIPMENT_TARGETS_BY_ID) or type(v) is not int or v < 0
                for k, v in state.request_base.items()
            )
            or any(
                type(k) is not int or k not in EQUIPMENT_TARGETS_BY_ID or type(v) is not int or v < 0
                for k, v in state.equip_stock.items()
            )
        ):
            raise ValueError("Invalid terminal data")

    @contextmanager
    def _write_lock(self):
        self.path.parent.mkdir(exist_ok=True, parents=True)
        lock = QLockFile(str(self.path) + ".lock")
        if not lock.tryLock(1000):
            raise BlockingIOError(str(self.path))
        try:
            yield
        finally:
            lock.unlock()

    @contextmanager
    def edit(self, *, account=None):
        with self._lock, self._write_lock():
            state = self.read()
            if account is not None and state.account != account:
                raise ValueError("Home account confirmation required")
            yield state
            self.path.parent.mkdir(exist_ok=True, parents=True)
            data = {
                "version": LEDGER_VERSION,
                "account": state.account,
                "saved_rules": {
                    owner: {k: asdict(v) for k, v in rules.items()} for owner, rules in state.saved_rules.items()
                },
                "issued": state.issued,
                "next_check": state.next_check,
                "deliver_after": state.deliver_after,
                "delivery_orders": [asdict(order) for order in state.delivery_orders],
                "delivery_kiln": state.delivery_kiln,
                "updated": state.updated,
                "stale": state.stale,
                "tab_updated": {_encode_tab(tab): ts for tab, ts in state.tab_updated.items()},
                "equip_updated": state.equip_updated,
                "rules": {k: asdict(v) for k, v in state.rules.items()},
                "requests": [asdict(r) for r in state.requests],
                "running": [
                    {
                        **asdict(b),
                        "verify_tabs": [_encode_tab(tab) for tab in b.verify_tabs],
                    }
                    for b in state.running
                ],
                "uncertain": [asdict(u) for u in state.uncertain],
                "stock": state.stock,
                "equip_stock": state.equip_stock,
                "delta": state.delta,
                "wave_stock": state.wave_stock,
                "request_base": state.request_base,
                "delivery": state.delivery,
            }
            encoded = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
            temp = None
            try:
                with NamedTemporaryFile(dir=self.path.parent, delete=False) as output:
                    temp = Path(output.name)
                    output.write(encoded)
                    output.flush()
                    os.fsync(output.fileno())
                temp.replace(self.path)
            finally:
                if temp is not None:
                    temp.unlink(missing_ok=True)
            self._cached_path = None
            self._cached_bytes = None
            self._cached_state = None
            self._version += 1
            try:
                self._validate(state)
            except (ValueError, TypeError, KeyError, AttributeError):
                pass
            else:
                cached = _clone_state(state)
                cached.requests = cached.pending
                self._cached_path = self.path
                self._cached_bytes = encoded
                self._cached_state = cached


terminal_store = TerminalStore()
