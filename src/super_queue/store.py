"""Queue plans and per-member scheduling times."""

import json
import logging
from dataclasses import asdict
from pathlib import Path

from src.core import queue_plans
from src.core.user_data import (
    PATROL_PLANS_FILE,
    QUEUE_PLANS_FILE,
    QUEUE_TIMING_FILE,
    ROUTE_PLANS_FILE,
    queue_selection_file,
)
from src.super_queue.model import Member, Plan, digest
from src.super_queue.scheduler import History
from src.workshop.store import atomic_write


def _timing_key(plan: Plan, member: Member):
    # Labels, row order, lateness tolerance and hidden dialog fields do not change the trigger.
    rule = None
    if s := member.schedule:
        rule = [plan.offset, s.mode, s.clock]
        if s.mode in ("once", "interval"):
            rule.append(s.day)
        if s.mode == "weekly":
            rule.append(s.weekday)
        if s.mode == "interval":
            rule.append(s.interval)
    return digest([plan.id, plan.account, member.id, member.kind, member.target, rule])


class TimingStore:
    """Keep the latest timestamps for timed rows and rows with a cooldown."""

    def __init__(self, plan: Plan):
        self.keys = {m.id: _timing_key(plan, m) for m in plan.members if m.enabled and (m.schedule or m.cooldown)}
        self.records: dict[str, dict] = {}
        if self.keys and QUEUE_TIMING_FILE.exists():
            self.records = json.loads(QUEUE_TIMING_FILE.read_bytes())

    def load(self) -> dict[str, History]:
        return {uid: History(**self.records[key]) for uid, key in self.keys.items() if key in self.records}

    def save(self, history: dict[str, History]):
        updates = {}
        for uid, key in self.keys.items():
            h = history[uid]
            if h.last_slot < 0 and h.start is None:
                continue
            times = {"last_slot": h.last_slot, "start": h.start, "end": h.end}
            if self.records.get(key) != times:
                updates[key] = times
        if updates:
            # 写入失败时保留旧缓存，否则下一次保存会误认为已落盘。
            records = self.records | updates
            atomic_write(QUEUE_TIMING_FILE, json.dumps(records, separators=(",", ":")).encode())
            self.records = records


def save_plan(name, plan, path=QUEUE_PLANS_FILE, *, overwrite=False):
    return queue_plans.save_plan(path, name, asdict(plan), overwrite=overwrite)


def load_plan(name, path=QUEUE_PLANS_FILE):
    return Plan.parse(queue_plans.read_plans(path)[name])


def delete_plan(name, path=QUEUE_PLANS_FILE):
    removed = queue_plans.delete_plan(path, name)
    try:
        if selected_plan(path) == name:
            select_plan("", path)
    except (OSError, ValueError) as exc:
        # The deletion is committed. A stale selection cannot load a missing plan.
        logging.getLogger(__name__).warning("Could not clear the queue selection: %s", exc)
    return removed


def select_plan(name: str, path=QUEUE_PLANS_FILE):
    atomic_write(queue_selection_file(path), json.dumps({"plan": name}, ensure_ascii=False).encode())


def selected_plan(path=QUEUE_PLANS_FILE) -> str:
    try:
        data = json.loads(queue_selection_file(path).read_bytes())
    except FileNotFoundError:
        return ""
    if not isinstance(data, dict) or not isinstance(data.get("plan"), str):
        raise ValueError("Invalid queue selection")
    return data["plan"]


def load_selected_plan(path=QUEUE_PLANS_FILE) -> tuple[str, Plan] | None:
    """Only restore the last explicit selection. Never substitute another saved plan."""
    try:
        if name := selected_plan(path):
            return name, load_plan(name, path)
    except (OSError, KeyError, TypeError, AttributeError, ValueError, RuntimeError, OverflowError) as exc:
        logging.getLogger(__name__).warning("Could not restore the last queue plan: %s", exc)
    return None


def legacy_plans(config_dir, route_file=ROUTE_PLANS_FILE, patrol_file=PATROL_PLANS_FILE, *, skipped=None):
    """Explicit read-only import. Keep missing folders visible, never fall back to older route formats."""
    if skipped is None:
        skipped = []
    for kind, path, task, key in (
        ("route", route_file, "RunRouteTask", "路线队列"),
        ("patrol", patrol_file, "RunPatrolTask", "巡游队列"),
    ):
        try:
            plans = json.loads(Path(path).read_text(encoding="utf-8-sig"))
            if not isinstance(plans, dict):
                raise ValueError
        except FileNotFoundError:
            plans = {}
        except (OSError, ValueError):
            skipped.append(Path(path).name)
            plans = {}
        config = Path(config_dir) / f"{task}.json"
        try:
            raw = json.loads(config.read_text(encoding="utf-8-sig"))
            if not isinstance(raw, dict):
                raise ValueError
            queue = raw.get(key, raw.get("路线" if kind == "route" else "巡游路线"))
            if isinstance(queue, str):
                queue = [queue] if queue else []
            if queue:
                name = config.name
                while name in plans:
                    name += " (1)"
                plans[name] = {"queue": queue}
        except FileNotFoundError:
            pass
        except (OSError, ValueError):
            skipped.append(config.name)
        for name, legacy in plans.items():
            if (
                not name.strip()
                or name != name.strip()
                or not isinstance(legacy, dict)
                or not isinstance(legacy.get("queue"), list)
                or not legacy["queue"]
                or type(legacy.get("repeat", False)) is not bool
            ):
                skipped.append(f"{key} · {name}")
                continue
            members = []
            for i, target in enumerate(legacy["queue"]):
                try:
                    members.append(Member(kind, target, id=digest([str(config_dir), kind, name, i, target])[:32]))
                except ValueError:
                    skipped.append(f"{key} · {name} #{i + 1}")
            if members:
                yield f"{key} · {name}", Plan(tuple(members), id=digest([str(config_dir), kind, name])[:32])
