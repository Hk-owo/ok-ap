"""Plan validation, local cycle boundaries and confirmed progress."""

import calendar
import hashlib
import json
import os
import re
from datetime import date, datetime, time, timedelta
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

from src.core.user_data import HOME_PROGRESS

from .models import Demand, MerchandiseDemand, frozen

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
    if not isinstance(r["derived"], list):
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
    }


class Ledger:
    """One writer per account. Only confirmed long-term progress is persisted."""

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
                        else {"schema_version": 1, "plan_id": plan, "demands": {}}
                    )
                    if doc["schema_version"] != 1 or doc["plan_id"] != plan:
                        raise ValueError("unsupported progress")
                    doc.pop("pending", None)
                    doc.pop("settled", None)
                    for rec in doc["demands"].values():
                        rec.pop("paused", None)
                        check_record(rec)
                    self.files[plan] = (path, doc)
                    self.seen.add(doc.get("last_settled_action_id"))
                self.owners[d.id] = plan
                if d.id in doc["demands"]:
                    self.records[d.id] = doc["demands"][d.id]
        self.reset(now, persist=not preview)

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
        if changed and persist:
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
        self.inflight[action.id] = action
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
        action = self.inflight.pop(result.id, None)
        if action is None:
            return False
        if result.status not in ("SUCCESS", "PARTIAL") or result.confirmed <= 0:
            return True
        plans = set()
        left = result.confirmed
        for share in action.shares:
            if not left:
                break
            n = min(share.quantity, left)
            left -= n
            self.credit(self.records[share.demand], share, n)
            if share.demand in self.owners:
                plan = self.owners[share.demand]
                plans.add(plan)
                doc = self.files[plan][1]
                doc["last_settled_action_id"] = action.id
                if not share.path and self.demands[share.demand].scope != "order":
                    doc["collect_on_start"] = True
        self.save(plans)
        return True
