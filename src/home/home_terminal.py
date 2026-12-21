"""Unified home-terminal business facade composing ledger, version-cached planning, and per-task execution."""

import math
from collections import Counter
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from threading import RLock
from typing import TYPE_CHECKING

from src.data.home_tabs import CraftKind, Order
from src.home.planner import ExecutionPlan, Plan
from src.home.planning import (
    available_state_stock,
    max_state_craftable,
    plan_state_execution,
    preview_state,
    still_needed_verified,
)
from src.home.terminal import (
    CraftRequest,
    Rule,
    TerminalState,
    TerminalStore,
    UncertainBatch,
    terminal_store,
)

if TYPE_CHECKING:
    from src.core.base_game_task import BaseGameTask
    from src.home.scheduler import TerminalScheduler, Visit
    from src.home.session import HomeGameSession

StateSnapshot = TerminalState | tuple[int, TerminalState]


def _clone_execution_plan(plan: ExecutionPlan) -> ExecutionPlan:
    return ExecutionPlan(
        used=plan.used.copy(),
        missing=plan.missing.copy(),
        jobs=list(plan.jobs),
        targets=plan.targets.copy(),
        equip_targets=plan.equip_targets.copy(),
        needed_fresh_tabs=set(plan.needed_fresh_tabs),
        needed_equip_ids=set(plan.needed_equip_ids),
        blocked_request_ids=set(plan.blocked_request_ids),
        locked_request_ids=set(plan.locked_request_ids),
    )


class HomeTerminal:
    """Unified facade: short-transaction ledger edits, lazy versioned planning cache, and per-task runs."""

    def __init__(self, store: TerminalStore = terminal_store):
        self.store = store
        self._cache_lock = RLock()
        self._cache_version = -1
        self._plan_cache: dict[tuple[int | None, bool, bool, int | None], ExecutionPlan] = {}
        self._avail_cache: dict[tuple[str | None, bool], Counter[int]] = {}

    def read_snapshot(self) -> tuple[int, TerminalState]:
        return self.store.read_snapshot()

    def read(self) -> TerminalState:
        return self.store.read()

    @contextmanager
    def edit(self, *, account: str | None = None):
        with self.store.edit(account=account) as state:
            yield state

    def _advance_cache_locked(self, version: int) -> None:
        if version > self._cache_version:
            self._plan_cache.clear()
            self._avail_cache.clear()
            self._cache_version = version

    def _cached_available(
        self,
        version: int,
        state: TerminalState,
        *,
        exclude_request_id: str | None = None,
        for_equipment: bool = False,
    ) -> Counter[int]:
        key = (exclude_request_id, for_equipment)
        with self._cache_lock:
            self._advance_cache_locked(version)
            if version == self._cache_version:
                cached = self._avail_cache.get(key)
                if cached is not None:
                    return cached.copy()
        computed = available_state_stock(
            state,
            exclude_request_id=exclude_request_id,
            for_equipment=for_equipment,
        )
        with self._cache_lock:
            self._advance_cache_locked(version)
            if version == self._cache_version:
                self._avail_cache[key] = computed.copy()
        return computed

    def plan_execution(
        self,
        *,
        snapshot: StateSnapshot | None = None,
        particles: int | None = None,
        include_equipment: bool = True,
        check_freshness: bool = True,
        forge_wave_limit: int | None = 4,
    ) -> ExecutionPlan:
        if isinstance(snapshot, TerminalState):
            return plan_state_execution(
                snapshot,
                particles=particles,
                include_equipment=include_equipment,
                check_freshness=check_freshness,
                forge_wave_limit=forge_wave_limit,
            )
        version, snap = snapshot if snapshot is not None else self.store.read_snapshot()
        key = (particles, include_equipment, check_freshness, forge_wave_limit)
        with self._cache_lock:
            self._advance_cache_locked(version)
            if version == self._cache_version:
                cached = self._plan_cache.get(key)
                if cached is not None:
                    return _clone_execution_plan(cached)
        computed = plan_state_execution(
            snap,
            particles=particles,
            include_equipment=include_equipment,
            check_freshness=check_freshness,
            forge_wave_limit=forge_wave_limit,
        )
        with self._cache_lock:
            self._advance_cache_locked(version)
            if version == self._cache_version:
                self._plan_cache[key] = _clone_execution_plan(computed)
        return computed

    def preview(
        self,
        target: int,
        quantity: int,
        *,
        snapshot: StateSnapshot | None = None,
        kind: CraftKind = "item",
        verify_output: bool = True,
        kiln: bool = False,
        exclude_request_id: str | None = None,
    ) -> Plan:
        if isinstance(snapshot, TerminalState):
            return preview_state(
                snapshot,
                target,
                quantity,
                kind=kind,
                verify_output=verify_output,
                kiln=kiln,
                exclude_request_id=exclude_request_id,
            )
        version, snap = snapshot if snapshot is not None else self.store.read_snapshot()
        available = self._cached_available(
            version,
            snap,
            exclude_request_id=exclude_request_id,
            for_equipment=(kind == "equip"),
        )
        return preview_state(
            snap,
            target,
            quantity,
            kind=kind,
            verify_output=verify_output,
            kiln=kiln,
            exclude_request_id=exclude_request_id,
            available=available,
        )

    def max_craftable(
        self,
        target: int,
        *,
        snapshot: StateSnapshot | None = None,
        kind: CraftKind = "item",
        verify_output: bool = True,
        kiln: bool = False,
        exclude_request_id: str | None = None,
    ) -> int:
        if isinstance(snapshot, TerminalState):
            return max_state_craftable(
                snapshot,
                target,
                kind=kind,
                verify_output=verify_output,
                kiln=kiln,
                exclude_request_id=exclude_request_id,
            )
        version, snap = snapshot if snapshot is not None else self.store.read_snapshot()
        available = self._cached_available(
            version,
            snap,
            exclude_request_id=exclude_request_id,
            for_equipment=(kind == "equip"),
        )
        return max_state_craftable(
            snap,
            target,
            kind=kind,
            verify_output=verify_output,
            kiln=kiln,
            exclude_request_id=exclude_request_id,
            available=available,
        )

    def add_request(
        self,
        target: int,
        quantity: int,
        source: str = "manual",
        *,
        account: str | None = None,
        kind: CraftKind | None = None,
        verify_output: bool = True,
        kiln: bool = False,
        owner: str = "",
    ) -> CraftRequest:
        with self.store.edit(account=account) as state:
            return state.request(
                target,
                quantity,
                source,
                kind=kind,
                verify_output=verify_output,
                kiln=kiln,
                owner=owner,
            )

    def queue_order(
        self,
        member: str,
        item: int,
        quantity: int,
        *,
        kiln: bool = False,
        verify_output: bool = True,
    ) -> bool:
        with self.store.edit() as state:
            return state.queue_order(member, item, quantity, kiln=kiln, verify_output=verify_output)

    def cancel_request(self, request_id: str, *, account: str | None = None) -> bool:
        with self.store.edit(account=account) as state:
            return state.cancel_request(request_id, still_needed=still_needed_verified)

    def cancel_pending(self, *, account: str | None = None) -> None:
        with self.store.edit(account=account) as state:
            state.cancel_pending()

    def clear_uncertain(
        self,
        *,
        account: str | None = None,
        expected: list[UncertainBatch] | None = None,
    ) -> bool:
        with self.store.edit(account=account) as state:
            if expected is not None and state.uncertain != expected:
                return False
            state.clear_uncertain()
            return True

    def set_rule(self, item: int, rule: Rule, *, account: str | None = None) -> None:
        with self.store.edit(account=account) as state:
            state.rules[item] = rule

    def delete_rule(self, item: int, *, account: str | None = None) -> None:
        with self.store.edit(account=account) as state:
            state.rules.pop(item, None)

    def mark_stale(self, *, account: str | None = None) -> None:
        with self.store.edit(account=account) as state:
            state.mark_stale()

    def bind_empty(
        self,
        account: str,
        *,
        resolve_accounts: Callable[[TerminalState], None] | None = None,
    ) -> None:
        with self.store.edit() as state:
            if resolve_accounts is not None:
                resolve_accounts(state)
            if state.account != account:
                state.bind_empty(account)

    def _scheduler(
        self,
        task: "BaseGameTask",
        *,
        session: "HomeGameSession | None" = None,
        issued: set[int] | None = None,
    ) -> "TerminalScheduler":
        from src.home.scheduler import TerminalScheduler

        return TerminalScheduler(task, self.store, session=session, issued=issued)

    def refresh(
        self,
        task: "BaseGameTask",
        *,
        session: "HomeGameSession | None" = None,
        issued: set[int] | None = None,
        collected: bool = False,
        replenish: bool = True,
    ) -> TerminalState:
        return self._scheduler(task, session=session, issued=issued).refresh(collected=collected, replenish=replenish)

    def advance(
        self,
        task: "BaseGameTask",
        *,
        session: "HomeGameSession | None" = None,
        issued: set[int] | None = None,
        threshold: float = math.inf,
        should_yield: Callable[[], bool] | None = None,
        refresh: bool = False,
        include_equipment: bool = True,
    ) -> "Visit":
        return self._scheduler(task, session=session, issued=issued).advance(
            threshold=threshold,
            should_yield=should_yield,
            refresh=refresh,
            include_equipment=include_equipment,
        )

    def run(
        self,
        task: "BaseGameTask",
        *,
        session: "HomeGameSession | None" = None,
        issued: set[int] | None = None,
        refresh: bool = False,
        include_equipment: bool = True,
    ) -> bool:
        return self._scheduler(task, session=session, issued=issued).run(
            refresh=refresh,
            include_equipment=include_equipment,
        )

    def fulfil_orders(
        self,
        task: "BaseGameTask",
        orders: Iterable[Order],
        *,
        session: "HomeGameSession | None" = None,
        issued: set[int] | None = None,
        kiln: bool,
        followup: bool = False,
    ) -> int:
        return self._scheduler(task, session=session, issued=issued).fulfil_orders(orders, kiln=kiln, followup=followup)


home_terminal = HomeTerminal(terminal_store)
