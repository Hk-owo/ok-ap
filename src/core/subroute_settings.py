"""Shared route and patrol indexing and per-subroute enabled states in user_data/configs."""

from __future__ import annotations

import hashlib
import json
import re
from contextlib import contextmanager
from pathlib import Path
from threading import RLock

from PySide6.QtCore import QLockFile

from src.core import user_data
from src.workshop.store import atomic_write

KINDS = ("route", "patrol")


def _validate_kind(kind: str) -> str:
    if kind not in KINDS:
        raise ValueError(f"Unsupported subroute settings kind: {kind!r}")
    return kind


def _validate_key(key: str) -> str:
    if not isinstance(key, str) or not key.strip() or key in (".", "..") or Path(key).name != key:
        raise ValueError(f"Invalid subroute settings key: {key!r}")
    return key


def _validate_bool(value: object) -> bool:
    if type(value) is not bool:
        raise ValueError("Invalid subroute enabled flag")
    return value


def subroutes_fingerprint(kind: str, target) -> str:
    """Stable digest of the ordered sub-route list. Any structural update invalidates old toggles."""
    kind = _validate_kind(kind)
    if kind == "route":
        items = [[sub.id, sub.name, sub.area_id, sub.waypoint_id] for sub in target.subroutes]
    else:
        items = [[sub.name, sub.area_id, sub.waypoint_id] for sub in target.subroutes]
    payload = json.dumps(items, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _entry_key(data: dict, kind: str, key: str) -> str:
    """Look up existing keys using Windows directory semantics, including older mixed-case entries."""
    section = data.get(kind, {})
    if not isinstance(section, dict):
        raise ValueError(f"Invalid {kind} settings")
    folded = key.casefold()
    matches = [name for name in section if name.casefold() == folded]
    if len(matches) > 1:
        raise ValueError(f"Duplicate {kind} settings for {key}")
    return matches[0] if matches else folded


def _validate_entry(kind: str, entry: object) -> None:
    if (
        not isinstance(entry, dict)
        or set(entry) != {"fingerprint", "disabled"}
        or not isinstance(entry["fingerprint"], str)
        or not re.fullmatch("[0-9a-f]{16}", entry["fingerprint"])
        or not isinstance(entry["disabled"], list)
    ):
        raise ValueError("Invalid subroute settings entry")
    if kind == "route":
        if not all(isinstance(item, str) for item in entry["disabled"]):
            raise ValueError("Invalid route subroute id in settings")
    elif not all(type(item) is int and item >= 0 for item in entry["disabled"]):
        raise ValueError("Invalid patrol subroute index in settings")


def subroute_of(subroutes, index: int) -> tuple[int, int]:
    """将全局点位索引转换为子路线索引和路线内索引。"""
    if index < 0:
        raise IndexError(index)
    offset = 0
    for sub_index, sub in enumerate(subroutes):
        if index < offset + len(sub.points):
            return sub_index, index - offset
        offset += len(sub.points)
    raise IndexError(index)


def subroute_offset(subroutes, subroute: int) -> int:
    """返回指定子路线首个点位的全局偏移量。"""
    if not 0 <= subroute < len(subroutes):
        raise IndexError(subroute)
    return sum(len(sub.points) for sub in subroutes[:subroute])


def runnable_subroutes(target, states: tuple[bool, ...]) -> bool:
    return any(states) and all(sub.points for sub, on in zip(target.subroutes, states, strict=True) if on)


class SubrouteSettingsStore:
    """Thread- and process-safe store for disabled sub-routes under user_data/configs."""

    _lock = RLock()

    def __init__(self, path: Path | str | None = None):
        self._path = Path(path) if path is not None else None

    @property
    def path(self) -> Path:
        return self._path if self._path is not None else user_data.SUBROUTE_SETTINGS_FILE

    def _read(self) -> dict:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        if not isinstance(raw, dict):
            raise ValueError("Invalid subroute settings file")
        return raw

    def _write(self, data: dict) -> None:
        if not data:
            self.path.unlink(missing_ok=True)
            return
        payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        atomic_write(self.path, payload.encode("utf-8"))

    @contextmanager
    def _locked(self):
        with self._lock:
            target = self.path
            target.parent.mkdir(parents=True, exist_ok=True)
            lock = QLockFile(str(target.absolute()) + ".lock")
            lock.setStaleLockTime(0)
            if not lock.tryLock(5000):
                raise OSError(str(lock.error()))
            try:
                yield self._read()
            finally:
                lock.unlock()

    def enabled_states(self, kind: str, target) -> tuple[bool, ...]:
        kind = _validate_kind(kind)
        subroutes = target.subroutes
        with self._lock:
            data = self._read()
        key = _entry_key(data, kind, target.directory.name)
        section = data.get(kind, {})
        if key not in section:
            return (True,) * len(subroutes)
        entry = section[key]
        _validate_entry(kind, entry)
        # A tab, report or running task may still hold an older snapshot. Reads never invalidate newer edits.
        if entry["fingerprint"] != subroutes_fingerprint(kind, target):
            return (True,) * len(subroutes)
        disabled = set(entry["disabled"])
        ids = [sub.id for sub in subroutes] if kind == "route" else range(len(subroutes))
        if not disabled.issubset(ids):
            raise ValueError(f"Unknown disabled subroute in {key}")
        return tuple(item not in disabled for item in ids)

    def has_enabled(self, kind: str, target) -> bool:
        return any(self.enabled_states(kind, target))

    def runnable(self, kind: str, target) -> bool:
        return runnable_subroutes(target, self.enabled_states(kind, target))

    def set_enabled(self, kind: str, target, states) -> tuple[bool, ...]:
        kind = _validate_kind(kind)
        key = _validate_key(target.directory.name)
        subroutes = target.subroutes
        normalized = tuple(_validate_bool(value) for value in states)
        if len(normalized) != len(subroutes):
            raise ValueError("Subroute count changed while editing")
        if kind == "route":
            disabled: list = [sub.id for sub, on in zip(subroutes, normalized, strict=True) if not on]
        else:
            disabled = [index for index, on in enumerate(normalized) if not on]
        fingerprint = subroutes_fingerprint(kind, target)
        with self._locked() as data:
            stored = _entry_key(data, kind, key)
            section = data.setdefault(kind, {})
            if stored in section:
                _validate_entry(kind, section.pop(stored))
            elif not disabled:
                return normalized
            if disabled:
                section[key.casefold()] = {"fingerprint": fingerprint, "disabled": disabled}
            elif not section:
                del data[kind]
            self._write(data)
        return normalized

    @contextmanager
    def changing(self, kind: str, key: str):
        """Invalidate before committing a structural edit. Restore the entry if the commit fails."""
        kind = _validate_kind(kind)
        key = _validate_key(key)
        with self._locked() as data:
            stored = _entry_key(data, kind, key)
            section = data.get(kind, {})
            if stored not in section:
                yield
                return
            remaining = section.copy()
            del remaining[stored]
            updated = data.copy()
            if remaining:
                updated[kind] = remaining
            else:
                del updated[kind]
            self._write(updated)
            try:
                yield
            except BaseException:
                self._write(data)
                raise

    def delete(self, kind: str, key: str) -> None:
        with self.changing(kind, key):
            pass


subroute_settings = SubrouteSettingsStore()
