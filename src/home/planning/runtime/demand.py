"""Plan validation, local cycle boundaries and write-ahead settlement."""

import calendar
import hashlib
import json
import os
import re
from dataclasses import asdict
from datetime import date, datetime, time, timedelta
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

from src.core.user_data import HOME_PROGRESS

from .models import Demand, MerchandiseDemand, Share, frozen

PROGRESS_FILE_NAME = "_gui_progress.json"
SLOT_LIMITS_FILE_NAME = "slot_limits.json"
RESERVED_PLANS = {Path(name).stem.casefold() for name in (PROGRESS_FILE_NAME, SLOT_LIMITS_FILE_NAME)}


def safe_plan_id(value):
    key = safe_id(value)
    if key.casefold() in RESERVED_PLANS:
        raise ValueError(f"reserved plan id: {key}")
    return key


def safe_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[\w-]+", value) or Path(value).is_reserved():
        raise ValueError(f"invalid id: {value!r}")
    return value


def cycle(reset, now):
    period = reset["period"]
    if not re.fullmatch(r"[0-9]{2}:[0-9]{2}", reset["time"]):
        raise ValueError("time")
    at = time.fromisoformat(reset["time"])
    day = now.date() - timedelta(days=int(now.time() < at))
    if period == "weekly":
        n = reset["weekday"]
        if type(n) is not int or not 1 <= n <= 7:
            raise ValueError("weekday")
        day -= timedelta(days=(day.isoweekday() - n) % 7)
    elif period == "monthly":
        n = reset["day"]
        if type(n) is not int or not 1 <= n <= 31:
            raise ValueError("day")

        def boundary(d):
            return d.replace(day=min(n, calendar.monthrange(d.year, d.month)[1]))

        if boundary(day) > day:
            day = day.replace(day=1) - timedelta(days=1)
        day = boundary(day)
    elif period == "interval_days":
        n = reset["days"]
        if type(n) is not int or n < 1:
            raise ValueError("days")
        anchor = date.fromisoformat(reset["start_date"])
        day -= timedelta(days=(day - anchor).days % n)
    elif period != "daily":
        raise ValueError("period")
    return datetime.combine(day, at).isoformat()


def validate(d, now):
    safe_id(d.id)
    if type(d.allow_kiln) is not bool or type(d.enabled) is not bool:
        raise ValueError("invalid kiln or enabled setting")
    if not isinstance(d.item, str) or not d.item or type(d.quantity) is not int or d.quantity <= 0:
        raise ValueError("item/quantity")
    if type(d.priority) is not int or type(d.weight) not in (int, float) or not isfinite(d.weight) or d.weight <= 0:
        raise ValueError("priority/weight")
    if d.scope == "long_term":
        cycle(d.reset, now)
    elif isinstance(d, MerchandiseDemand):
        if d.scope != "extra" or not 0 < d.unit_price <= d.budget:
            raise ValueError("invalid merchandise offer")
    elif d.scope not in ("short_term", "order") or d.reset is not None:
        raise ValueError("scope/reset")


def load_plan(path, items=None):
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    plan = safe_plan_id(data["plan_id"])
    demands = {}
    for i, row in enumerate(data["demands"]):
        try:
            fields = dict(row)
            if fields.pop("type") != "produce" or fields["scope"] not in ("short_term", "long_term"):
                raise ValueError("type/scope")
            if "reset" in fields:
                fields["reset"] = frozen(fields["reset"])
            d = Demand(**fields)
            validate(d, datetime.now())
            if d.id in demands or (items is not None and d.item not in items):
                raise ValueError("duplicate id or unknown item")
            demands[d.id] = d
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            raise ValueError(f"{plan} demands[{i}] {row}: {exc}") from exc
    return plan, tuple(demands.values())


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf8") as tmp:
        name = Path(tmp.name)
        try:
            json.dump(data, tmp, ensure_ascii=False)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            tmp.close()
            name.unlink(missing_ok=True)
            raise
    try:
        os.replace(name, path)
    finally:
        name.unlink(missing_ok=True)


def check_record(r):
    if (
        any(type(r[k]) is not int or r[k] < 0 for k in ("target", "completed", "remaining"))
        or r["remaining"] != r["target"] - r["completed"]
    ):
        raise ValueError("invalid saved progress")
    if type(r["paused"]) is not bool or not isinstance(r["derived"], list):
        raise ValueError("invalid progress flags")
    for v in r["derived"]:
        if (
            not v["path"]
            or any(type(v[k]) is not int or v[k] < 0 for k in ("covered", "target", "completed"))
            or v["completed"] > v["target"]
        ):
            raise ValueError("invalid derived progress")


def initial_record(d, boundary=None):
    return {
        "cycle_id": boundary,
        "item": d.item,
        "target": d.quantity,
        "completed": 0,
        "remaining": d.quantity,
        "derived": [],
        "paused": False,
    }


class Ledger:
    """One writer per account. All long-term shares are journalled before dispatch."""

    def __init__(self, account, plans, now, root=HOME_PROGRESS, *, preview=False):
        if not isinstance(account, str) or not account.strip():
            raise ValueError("missing home account")
        if len({plan.casefold() for plan in plans}) != len(plans):
            raise ValueError("ambiguous plan filenames")
        self.account = account
        self.folder = Path(root) / hashlib.sha256(account.encode()).hexdigest()
        if not self.folder.resolve().is_relative_to(Path(root).resolve()):
            raise ValueError("progress path")
        self.demands = {}
        self.owners = {}
        self.files: dict[str, tuple[Path, dict]] = {}
        self.records = {}
        self.seen = set()
        self.inflight = {}
        self.failed = False
        for plan, demands in plans.items():
            path = self.folder / (safe_plan_id(plan) + ".json")
            if path.is_symlink():
                raise ValueError("progress link")
            doc: dict | None = None
            for d in demands:
                if not d.enabled:
                    continue
                validate(d, now)
                if d.id in self.demands:
                    raise ValueError(f"duplicate demand {d.id}")
                self.demands[d.id] = d
                if d.scope != "long_term":
                    continue
                if doc is None:
                    doc = (
                        json.loads(path.read_text(encoding="utf8"))
                        if path.exists()
                        else {"schema_version": 1, "plan_id": plan, "demands": {}, "pending": []}
                    )
                    if doc["schema_version"] != 1 or doc["plan_id"] != plan or not isinstance(doc["pending"], list):
                        raise ValueError("unsupported progress")
                    for rec in doc["demands"].values():
                        check_record(rec)
                    self.files[plan] = (path, doc)
                    self.seen.add(doc.get("last_settled_action_id"))
                self.owners[d.id] = plan
                if d.id in doc["demands"]:
                    self.records[d.id] = doc["demands"][d.id]
        repaired = self._recover_pending()
        self.reset(now, persist=not preview)
        if repaired and not preview:
            self.save(repaired)

    def _recover_pending(self):
        # A sibling plan may have committed the same action before a crash.
        settled = {}
        for _, doc in self.files.values():
            receipts = doc.get("settled", {})
            if not isinstance(receipts, dict):
                raise ValueError("invalid settlement receipts")
            for key, count in receipts.items():
                if not isinstance(key, str) or not key or type(count) is not int or count < 0:
                    raise ValueError("invalid settlement receipt")
                settled[key] = count

        repaired = set()
        for plan, (_, doc) in self.files.items():
            unresolved = []
            for pending in doc["pending"]:
                key = pending["id"]
                self.seen.add(key)
                confirmed = settled.get(key)
                for s in pending["shares"]:
                    rec = doc["demands"][s["demand"]]
                    if rec["cycle_id"] != s["cycle_id"]:
                        continue
                    if confirmed is None:
                        rec["paused"] = True
                        continue
                    n = max(0, min(s["quantity"], confirmed - s["offset"]))
                    share = Share(s["demand"], s["quantity"], tuple(s["path"]), s["target"], s["covered"])
                    self.credit(rec, share, n)
                    demand = self.demands.get(share.demand)
                    if n and not share.path and (demand is None or demand.scope != "order"):
                        doc["collect_on_start"] = True
                if confirmed is None:
                    unresolved.append(pending)
                else:
                    doc["last_settled_action_id"] = key
                    repaired.add(plan)
            doc["pending"] = unresolved
        return repaired

    def reset(self, now, *, persist=True):
        changed = []
        for key, d in self.demands.items():
            boundary = cycle(d.reset, now) if d.scope == "long_term" else None
            old = self.records.get(key)
            if old:
                if boundary and old["cycle_id"] > boundary:
                    raise ValueError("clock moved behind saved cycle")
                if old["cycle_id"] == boundary:
                    if old["target"] != d.quantity or old.get("item", d.item) != d.item:
                        raise ValueError(f"changed active demand {key}")
                    continue
            r = initial_record(d, boundary)
            self.records[key] = r
            if boundary:
                doc = self.files[self.owners[key]][1]
                doc["demands"][key] = r
                changed.append(key)
        if changed:
            for _, doc in self.files.values():
                doc["pending"] = [
                    p
                    for p in doc["pending"]
                    if any(doc["demands"][s["demand"]]["cycle_id"] == s["cycle_id"] for s in p["shares"])
                ]
            if persist:
                self.save({self.owners[k] for k in changed})
        return changed

    def add_ephemeral(self, demands, now=None):
        """Register in-memory short-term demands for the current run without writing progress files."""
        ts = now or datetime.now()
        added = []
        for d in demands:
            if not d.enabled or d.id in self.demands:
                continue
            if d.scope != "short_term" and not isinstance(d, MerchandiseDemand):
                raise ValueError("unsupported ephemeral demand")
            validate(d, ts)
            self.demands[d.id] = d
            self.records[d.id] = initial_record(d)
            added.append(d)
        return added

    def pending_collection(self):
        return {plan for plan, (_, doc) in self.files.items() if doc.get("collect_on_start")}

    def acknowledge_collection(self):
        plans = self.pending_collection()
        for plan in plans:
            self.files[plan][1].pop("collect_on_start", None)
        self.save(plans)

    def save(self, plans):
        if self.failed:
            raise RuntimeError("progress writer halted")
        try:
            for plan in sorted(plans):
                path, doc = self.files[plan]
                for r in doc["demands"].values():
                    check_record(r)
                atomic_write(path, doc)
        except BaseException:
            self.failed = True
            raise

    def begin(self, action):
        if self.failed or action.id in self.seen or self.inflight:
            raise ValueError("dispatch blocked")
        plans = {self.owners[s.demand] for s in action.shares if s.demand in self.owners}
        for plan in plans:
            shares = []
            offset = 0
            for s in action.shares:
                if self.owners.get(s.demand) == plan:
                    shares.append(dict(**asdict(s), cycle_id=self.records[s.demand]["cycle_id"], offset=offset))
                offset += s.quantity
            self.files[plan][1]["pending"].append(
                {
                    "id": action.id,
                    "shares": shares,
                    "module": action.module,
                    "behavior": action.behavior,
                    "item": action.params.get("item"),
                    "quantity": offset,
                }
            )
        self.save(plans)
        self.inflight[action.id] = (action, plans)
        self.seen.add(action.id)

    @staticmethod
    def credit(r, s, n):
        if not n:
            return
        if s.path:
            entry = next((v for v in r["derived"] if tuple(v["path"]) == s.path), None)
            if entry is None:
                entry = {"path": list(s.path), "completed": 0, "target": 0, "covered": 0}
                r["derived"].append(entry)
            entry.update(
                covered=max(entry["covered"], s.covered),
                target=max(entry["target"], s.target),
                completed=entry["completed"] + n,
            )
        else:
            r["completed"] += n
            r["remaining"] -= n
        check_record(r)

    def settle(self, result):
        if result.id not in self.inflight:
            return False
        action, plans = self.inflight.pop(result.id)
        left = result.confirmed
        for s in action.shares:
            r = self.records[s.demand]
            if result.status == "UNKNOWN":
                r["paused"] = True
                continue
            n = min(s.quantity, left)
            left -= n
            self.credit(r, s, n)
            if n and s.demand in self.owners and self.demands[s.demand].scope != "order" and not s.path:
                self.files[self.owners[s.demand]][1]["collect_on_start"] = True
        for plan in plans:
            doc = self.files[plan][1]
            if result.status != "UNKNOWN":
                doc["pending"] = [p for p in doc["pending"] if p["id"] != action.id]
                doc["last_settled_action_id"] = action.id
                if len(plans) > 1:
                    settled = doc.setdefault("settled", {})
                    settled[action.id] = result.confirmed
                    while len(settled) > 20:
                        del settled[next(iter(settled))]
        self.save(plans)
        return True
