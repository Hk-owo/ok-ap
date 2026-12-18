"""CRUD storage for GUI-managed once/daily/weekly plans and post-run progress snapshots."""

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from threading import RLock
from uuid import uuid4

from src.core.user_data import HOME_PLANS, HOME_PROGRESS

from .demand import (
    PROGRESS_FILE_NAME,
    RESERVED_PLANS,
    SLOT_LIMITS_FILE_NAME,
    atomic_write,
    load_plan,
    safe_id,
    safe_plan_id,
    validate,
)
from .models import Demand

_plan_lock = RLock()
PLAN_ONCE = "once"
PLAN_DAILY = "daily"
PLAN_WEEKLY = "weekly"
MANAGED_PLANS = (PLAN_ONCE, PLAN_DAILY, PLAN_WEEKLY)


@dataclass(frozen=True)
class PlanEntry:
    plan_id: str
    demand_id: str
    item: str
    quantity: int
    scope: str
    reset: dict | None = None
    priority: int = 0
    weight: float = 1
    allow_kiln: bool = True
    enabled: bool = True


class PlanStore:
    """Manage JSON plan definitions and post-launch progress snapshots."""

    def __init__(self, plans_root: Path = HOME_PLANS, progress_root: Path = HOME_PROGRESS):
        self.plans_root = Path(plans_root)
        self.progress_root = Path(progress_root)

    def slot_limits(self, account):
        return SlotLimits(self._progress_path(account).with_name(SLOT_LIMITS_FILE_NAME))

    def _plan_path(self, plan_id: str) -> Path:
        key = safe_plan_id(plan_id)
        path = self.plans_root / f"{key}.json"
        if not path.resolve().is_relative_to(self.plans_root.resolve()):
            raise ValueError(f"invalid plan path: {plan_id}")
        return path

    def _read_raw(self, plan_id: str) -> dict:
        path = self._plan_path(plan_id)
        if not path.exists():
            return {"plan_id": plan_id, "name": plan_id, "demands": []}
        return json.loads(path.read_text(encoding="utf-8-sig"))

    def load_entries(self, plan_id: str) -> list[PlanEntry]:
        path = self._plan_path(plan_id)
        if not path.exists():
            return []
        key, demands = load_plan(path)
        if key != path.stem:
            raise ValueError(f"plan_id {key} does not match {path.name}")
        return [
            PlanEntry(
                plan_id=key,
                demand_id=d.id,
                item=d.item,
                quantity=d.quantity,
                scope=d.scope,
                reset=dict(d.reset) if d.reset else None,
                priority=d.priority,
                weight=d.weight,
                allow_kiln=d.allow_kiln,
                enabled=d.enabled,
            )
            for d in demands
        ]

    def list_plan_ids(self) -> list[str]:
        ids = list(MANAGED_PLANS)
        if self.plans_root.exists():
            for path in sorted(self.plans_root.glob("*.json")):
                if path.stem not in ids and path.stem.casefold() not in RESERVED_PLANS:
                    ids.append(path.stem)
        return ids

    def all_entries(self) -> list[PlanEntry]:
        rows: list[PlanEntry] = []
        for plan_id in self.list_plan_ids():
            rows.extend(self.load_entries(plan_id))
        return rows

    def add_demand(
        self,
        plan_id: str,
        item: str,
        quantity: int,
        *,
        scope: str,
        reset: dict | None = None,
        priority: int = 0,
        weight: float = 1,
        demand_id: str | None = None,
        allow_kiln: bool | None = None,
    ) -> PlanEntry:
        return self.add_batch(
            plan_id,
            {item: quantity},
            scope=scope,
            reset=reset,
            priority=priority,
            weight=weight,
            demand_id=demand_id,
            allow_kiln=allow_kiln,
        )[0]

    def add_batch(
        self, plan_id, quantities, *, scope, reset=None, priority=0, weight=1, demand_id=None, allow_kiln=None
    ):
        """Validate the whole selection and append it with a single atomic file replacement."""
        if not quantities or (demand_id and len(quantities) != 1):
            raise ValueError("invalid batch")
        if scope not in ("short_term", "long_term") or (scope == "long_term" and not reset):
            raise ValueError("invalid scope or missing reset")
        with _plan_lock:
            doc = self._read_raw(plan_id)
            existing = {entry.demand_id for entry in self.load_entries(plan_id)}
            entries = []
            for item, quantity in quantities.items():
                item = str(item)
                key = safe_id(demand_id or f"{plan_id}_{item}_{uuid4().hex[:12]}")
                if key in existing:
                    raise ValueError("duplicate demand id")
                existing.add(key)
                kiln_flag = True if allow_kiln is None else bool(allow_kiln)
                validate(
                    Demand(key, item, quantity, scope, priority, weight, reset, allow_kiln=kiln_flag), datetime.now()
                )
                row = {
                    "id": key,
                    "type": "produce",
                    "item": item,
                    "quantity": quantity,
                    "scope": scope,
                    "priority": priority,
                    "weight": weight,
                }
                if allow_kiln is not None:
                    row["allow_kiln"] = bool(allow_kiln)
                if reset is not None:
                    row["reset"] = dict(reset)
                doc["demands"].append(row)
                entries.append(
                    PlanEntry(
                        plan_id,
                        key,
                        item,
                        quantity,
                        scope,
                        dict(reset) if reset else None,
                        priority,
                        weight,
                        allow_kiln=kiln_flag,
                    )
                )
            atomic_write(self._plan_path(plan_id), doc)
            return entries

    def take_once(self, ids: set[str] | None = None) -> list[PlanEntry]:
        """Move the selected launch's enabled one-shot entries into memory."""
        with _plan_lock:
            entries = [
                entry
                for entry in self.load_entries(PLAN_ONCE)
                if entry.enabled and (ids is None or entry.demand_id in ids)
            ]
            if entries:
                doc = self._read_raw(PLAN_ONCE)
                taken = {entry.demand_id for entry in entries}
                doc["demands"] = [r for r in doc.get("demands", ()) if r["id"] not in taken]
                atomic_write(self._plan_path(PLAN_ONCE), doc)
            return entries

    def update_settings(self, entry: PlanEntry, quantity: int, priority: int, weight: float):
        with _plan_lock:
            doc = self._read_raw(entry.plan_id)
            for row in doc["demands"]:
                if row["id"] != entry.demand_id:
                    continue
                if row.get("item") != entry.item or row.get("scope") != entry.scope:
                    raise ValueError("stale plan entry")
                if row.get("scope") != "short_term" and quantity != row["quantity"]:
                    raise ValueError("cannot change a recurring target with active progress")
                validate(
                    Demand(entry.demand_id, entry.item, quantity, entry.scope, priority, weight, entry.reset),
                    datetime.now(),
                )
                row.update(quantity=quantity, priority=priority, weight=weight)
                atomic_write(self._plan_path(entry.plan_id), doc)
                return
            raise ValueError("plan no longer pending")

    def set_enabled(self, plan_id: str, demand_id: str, enabled: bool) -> bool:
        with _plan_lock:
            path = self._plan_path(plan_id)
            if not path.exists():
                return False
            doc = self._read_raw(plan_id)
            for row in doc.get("demands", ()):
                if row.get("id") == demand_id:
                    row["enabled"] = bool(enabled)
                    atomic_write(path, doc)
                    return True
            return False

    def remove_demand(self, plan_id: str, demand_id: str) -> bool:
        with _plan_lock:
            path = self._plan_path(plan_id)
            if not path.exists():
                return False
            doc = self._read_raw(plan_id)
            before = len(doc.get("demands", ()))
            doc["demands"] = [r for r in doc.get("demands", ()) if r.get("id") != demand_id]
            if len(doc["demands"]) == before:
                return False
            atomic_write(path, doc)
            return True

    def _progress_path(self, account: str) -> Path:
        folder = self.progress_root / hashlib.sha256(account.encode()).hexdigest()
        if not folder.resolve().is_relative_to(self.progress_root.resolve()):
            raise ValueError("invalid progress path")
        return folder / PROGRESS_FILE_NAME

    def save_run_progress(
        self, account: str, ledger, *, now: datetime | None = None, timings=None, buildings=None, rates=None
    ) -> Path:
        """Persist a post-run progress snapshot for the GUI. Called only after a run settles."""
        if getattr(ledger, "account", account) != account:
            raise ValueError("account mismatch")
        stamp = (now or datetime.now()).isoformat(timespec="seconds")
        existing = self.read_progress(account)
        demands = {key: rec for key, rec in existing.get("demands", {}).items() if rec.get("cycle_id")}
        for demand_id, rec in ledger.records.items():
            if demand_id not in ledger.owners:
                continue
            demands[demand_id] = {
                "target": rec["target"],
                "completed": rec["completed"],
                "remaining": rec["remaining"],
                "cycle_id": rec.get("cycle_id"),
                "updated_at": stamp,
            }
        payload = {"schema_version": 1, "updated_at": stamp, "demands": demands}
        payload["visit_seconds"] = timings if timings is not None else existing.get("visit_seconds", {})
        for key, observations in (("buildings", buildings), ("rates", rates)):
            # A run may visit only a subset of buildings.
            payload[key] = {**existing.get(key, {}), **(observations or {})}
        path = self._progress_path(account)
        atomic_write(path, payload)
        return path

    def read_progress(self, account: str) -> dict:
        path = self._progress_path(account)
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return {"schema_version": 1, "updated_at": None, "demands": {}}


class SlotLimits:
    """Per-account output units. Treat a clipped batch as evidence, never a guaranteed game maximum."""

    def __init__(self, path):
        self.path = path
        self.session = {}
        self.data = self._read()

    def _read(self):
        return (
            json.loads(self.path.read_text(encoding="utf8")) if self.path.exists() else {"manual": {}, "observed": {}}
        )

    def limit(self, building, item, fallback):
        key = f"{building}:{item}"
        value, hits = self.data["observed"].get(key, (0, 0))
        manual = self.data["manual"].get(str(item))
        ceiling = manual or (value if hits >= 2 else fallback)
        return min(ceiling, self.session.get(key, ceiling))

    def set_manual(self, item, amount):
        if type(amount) is not int or not 0 <= amount <= 99999:
            raise ValueError("invalid slot limit")
        with _plan_lock:
            self.data = self._read()
            if amount:
                self.data["manual"][str(item)] = amount
            else:
                self.data["manual"].pop(str(item), None)
                for group in (self.session, self.data["observed"]):
                    for key in list(group):
                        if key.endswith(f":{item}"):
                            del group[key]
            atomic_write(self.path, self.data)

    def observe(self, building, item, requested, confirmed):
        if not 0 < confirmed <= requested:
            return
        key = f"{building}:{item}"
        if confirmed == requested and key not in self.data["observed"]:
            return
        with _plan_lock:
            self.data = self._read()
            previous, hits = self.data["observed"].get(key, (0, 0))
            if confirmed == requested:
                if confirmed <= previous:
                    return
                self.data["observed"].pop(key, None)
                self.session.pop(key, None)
            else:
                self.session[key] = confirmed
                self.data["observed"][key] = [confirmed, min(2, hits + 1) if previous == confirmed else 1]
            atomic_write(self.path, self.data)
