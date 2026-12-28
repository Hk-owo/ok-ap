"""跨切人的事件记录与时序查询。"""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.combat.combat_events import CombatEvent


@dataclass(frozen=True)
class BoardEntry:
    """事件黑板条目：记录某事件最近一次快照及其可选过期时间。"""

    event: CombatEvent
    timestamp: float
    expires_at: float | None = None
    seq: int = 0


class EventBoard:
    """跨切人保留的事件黑板，支持 AND / OR / 顺序组合、时间窗与自动过期。"""

    def __init__(self) -> None:
        self._entries: dict[str, BoardEntry] = {}
        self._seq: int = 0
        self._lock = RLock()

    def record(self, event: CombatEvent, *, ttl: float | None = None) -> BoardEntry:
        with self._lock:
            self._seq += 1
            expires_at = event.timestamp + ttl if ttl is not None else None
            entry = BoardEntry(
                event=event,
                timestamp=event.timestamp,
                expires_at=expires_at,
                seq=self._seq,
            )
            self._entries[event.name] = entry
            return entry

    def prune(self, now: float) -> None:
        with self._lock:
            expired = [
                name for name, entry in self._entries.items() if entry.expires_at is not None and now > entry.expires_at
            ]
            for name in expired:
                self._entries.pop(name, None)

    def _valid_entry(self, name: str, *, now: float, within: float | None = None) -> BoardEntry | None:
        entry = self._entries.get(name)
        if entry is None:
            return None
        if entry.expires_at is not None and now > entry.expires_at:
            self._entries.pop(name, None)
            return None
        if within is not None and now - entry.timestamp > within:
            return None
        return entry

    def latest(self, name: str, *, now: float, within: float | None = None) -> BoardEntry | None:
        with self._lock:
            return self._valid_entry(name, now=now, within=within)

    def has(self, name: str, *, now: float, within: float | None = None) -> bool:
        return self.latest(name, now=now, within=within) is not None

    def all_of(self, names: tuple[str, ...] | list[str], *, now: float, within: float | None = None) -> bool:
        with self._lock:
            return all(self._valid_entry(name, now=now, within=within) is not None for name in names)

    def any_of(self, names: tuple[str, ...] | list[str], *, now: float, within: float | None = None) -> bool:
        with self._lock:
            return any(self._valid_entry(name, now=now, within=within) is not None for name in names)

    def in_order(self, names: tuple[str, ...] | list[str], *, now: float, within: float | None = None) -> bool:
        if not names:
            return True
        with self._lock:
            prev_seq = -1
            for name in names:
                entry = self._valid_entry(name, now=now, within=within)
                if entry is None or entry.seq <= prev_seq:
                    return False
                prev_seq = entry.seq
            return True

    def consume(self, *names: str) -> None:
        with self._lock:
            for name in names:
                self._entries.pop(name, None)

    def consume_entries(self, entries: dict[str, BoardEntry]) -> None:
        """消费指定的条目，保留切人期间产生的同名新事件。"""
        with self._lock:
            for name, entry in entries.items():
                if self._entries.get(name) is entry:
                    self._entries.pop(name)

    def clear(self, *names: str) -> None:
        with self._lock:
            if not names:
                self._entries.clear()
                return
            for name in names:
                self._entries.pop(name, None)
