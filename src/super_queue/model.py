"""Versioned plan data. Calendar triggers use civil time and intervals use epoch seconds."""

import json
import math
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from uuid import uuid4


def new_id():
    return uuid4().hex


def number(value, minimum=0):
    return type(value) in (int, float) and math.isfinite(value) and value >= minimum


def valid_id(value):
    return isinstance(value, str) and len(value) == 32 and all(ch in "0123456789abcdef" for ch in value)


def digest(data):
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class Schedule:
    mode: str = "daily"
    clock: str = "08:00"
    day: str = ""  # first day for one-offs and anchored intervals
    weekday: int = 0
    interval: int = 3600
    grace: int = 600

    def __post_init__(self):
        if self.mode not in ("once", "daily", "weekly", "interval"):
            raise ValueError("Invalid schedule")
        if time.fromisoformat(self.clock).strftime("%H:%M") != self.clock:
            raise ValueError("Invalid time")
        if self.mode in ("once", "interval"):
            date.fromisoformat(self.day)
        if not (
            type(self.interval) is int
            and self.interval > 0
            and type(self.grace) is int
            and self.grace >= 0
            and type(self.weekday) is int
            and 0 <= self.weekday <= 6
        ):
            raise ValueError("Invalid recurrence")

    def is_late(self, now: float, slot: float) -> bool:
        """The configured tolerance is in whole seconds, including the due second."""
        return math.floor(now - slot) > self.grace

    def window(self, now: float, offset: int | None = None) -> tuple[float | None, float | None]:
        """Latest due occurrence and next one. Never enumerate missed intervals."""
        zone = timezone(timedelta(minutes=offset)) if offset is not None else None
        clock = time.fromisoformat(self.clock)

        def at(day):
            local = datetime.combine(day, clock, tzinfo=zone)
            stamp = local.timestamp()
            # fold=0 chooses the first occurrence. Skip missing civil times.
            return stamp if datetime.fromtimestamp(stamp, zone) == local else None

        if self.mode in ("once", "interval"):
            anchor = at(date.fromisoformat(self.day))
            if anchor is None:
                return None, None
            if now < anchor:
                return None, anchor
            if self.mode == "once":
                return anchor, None
            last = anchor + math.floor((now - anchor) / self.interval) * self.interval
            return last, last + self.interval
        today = datetime.fromtimestamp(now, zone).date()
        step = 1
        if self.mode == "weekly":
            today -= timedelta(days=(today.weekday() - self.weekday) % 7)
            step = 7
        latest = None
        for shift in range(-2, 3):
            stamp = at(today + timedelta(days=shift * step))
            if stamp is not None:
                if stamp > now:
                    return latest, stamp
                latest = stamp
        return latest, None


@dataclass(frozen=True)
class Member:
    kind: str
    target: str
    id: str = field(default_factory=new_id)
    label: str = ""
    enabled: bool = True
    schedule: Schedule | None = None
    cooldown: int = 0
    from_start: bool = False
    retries: int = 2
    pause_on_failure: bool = False
    stall_timeout: int = 900
    options: dict = field(default_factory=dict)

    def __post_init__(self):
        if (
            self.kind not in ("route", "patrol", "order", "task", "production")
            or not isinstance(self.target, str)
            or not self.target.strip()
            or (self.kind != "production" and not valid_id(self.id))
            or not isinstance(self.label, str)
            or not isinstance(self.options, dict)
            or not all(isinstance(key, str) for key in self.options)
            or not all(
                type(n) is int and 0 <= n <= 2147483647 for n in (self.cooldown, self.retries, self.stall_timeout)
            )
            or self.retries > 20
            or not all(type(b) is bool for b in (self.enabled, self.from_start, self.pause_on_failure))
            or (self.schedule is not None and not isinstance(self.schedule, Schedule))
        ):
            raise ValueError("Invalid member")
        if self.kind in ("route", "patrol") and (
            Path(self.target).name != self.target or self.target in (".", "..") or ":" in self.target
        ):
            raise ValueError("Invalid folder")
        if self.kind == "order":
            quantity = self.options.get("quantity", 1)
            if not self.target.isdecimal():
                from src.data.home_orders import FOOD_PRIORITIES

                if self.target not in map(str, FOOD_PRIORITIES):
                    raise ValueError("Invalid order")
                max_quantity = 99999
            else:
                from src.data.home_forging import EQUIPMENT_TARGETS_BY_ID

                max_quantity = 999 if int(self.target) in EQUIPMENT_TARGETS_BY_ID else 99999
            if (
                type(quantity) is not int
                or not 1 <= quantity <= max_quantity
                or type(self.options.get("kiln", False)) is not bool
                or type(self.options.get("verify_output", True)) is not bool
            ):
                raise ValueError("Invalid order")


PRODUCTION = Member("production", "production", id="production")


@dataclass(frozen=True)
class Plan:
    members: tuple[Member, ...] = ()
    id: str = field(default_factory=new_id)
    production: bool = True
    threshold: int = 120
    account: str = ""
    offset: int | None = None
    failure_limit: int = 3
    isolate_seconds: int = 1800
    version: int = 1

    def __post_init__(self):
        if (
            type(self.version) is not int
            or self.version != 1
            or not valid_id(self.id)
            or type(self.production) is not bool
            or not isinstance(self.account, str)
            or (self.offset is not None and (type(self.offset) is not int or not -720 <= self.offset <= 840))
            or not all(
                type(n) is int and 0 <= n <= 2147483647
                for n in (self.threshold, self.failure_limit, self.isolate_seconds)
            )
            or self.failure_limit < 1
            or self.isolate_seconds < 1
            or any(m.kind == "production" for m in self.members)
            or len({m.id for m in self.members}) != len(self.members)
        ):
            raise ValueError("Invalid queue plan")

    def can_start(self, *, trial=False) -> bool:
        if trial:
            return any(m.enabled and not m.schedule for m in self.members)
        return self.production or any(m.enabled for m in self.members)

    @classmethod
    def parse(cls, raw):
        if not isinstance(raw, dict) or not {"id", "version", "members"} <= raw.keys():
            raise ValueError("Invalid plan header")
        data = raw.copy()
        data.pop("auto_resume", None)  # Older saved plans included this option.
        members = []
        for row in data.pop("members"):
            if not isinstance(row, dict) or "id" not in row:
                raise ValueError("Invalid member")
            values = row.copy()
            schedule = values.pop("schedule", None)
            members.append(Member(**values, schedule=None if schedule is None else Schedule(**schedule)))
        return cls(tuple(members), **data)
