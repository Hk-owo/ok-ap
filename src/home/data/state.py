"""Run-local home observations. The reader returns confirmed facts, never inferred output."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from uuid import uuid4


class MissingFacts(ValueError):
    pass


@dataclass(frozen=True)
class HomeSnapshot:
    account: str
    run_id: str
    version: int
    stock: Mapping[str, int]
    # Building -> free slot ids. An empty tuple means known busy.
    slots: Mapping[str, tuple[str, ...]]
    capacity: Mapping[tuple[str, str], int]  # building, recipe
    unavailable: frozenset[str]


class HomeState:
    def __init__(self, account, reader):
        self.account = account
        self.reader = reader
        self.run_id = uuid4().hex
        self._current = None

    def snapshot(self):
        if self._current is None:
            raise MissingFacts("initial scan required")
        return self._current

    def refresh_all(self):
        return self._refresh(None)

    def refresh_partial(self, scope):
        return self._refresh(scope)

    def _refresh(self, scope):
        old = self._current
        data = self.reader(scope)
        if not data or (scope is None and not {"stock", "slots", "capacity"} <= data.keys()):
            raise MissingFacts("incomplete home scan")
        if data.get("account", self.account) != self.account:
            raise RuntimeError("home account changed")

        def merged(key):
            base = dict(getattr(old, key)) if old and scope is not None else {}
            base.update(data.get(key, {}))
            return base

        stock, capacity = merged("stock"), merged("capacity")
        slots = merged("slots")
        for name, ids in slots.items():
            if ids is None or isinstance(ids, str):
                raise MissingFacts(f"invalid slots: {name}")
            slots[name] = tuple(ids)
        ids = [s for group in slots.values() for s in group]
        if len(set(ids)) != len(ids) or any(not isinstance(s, str) or not s for s in ids):
            raise MissingFacts("ambiguous free slot")
        if any(type(n) is not int or n < 0 for n in stock.values()) or any(
            type(n) is not int or n < 1 for n in capacity.values()
        ):
            raise MissingFacts("invalid stock or capacity")
        unavailable = frozenset(data.get("unavailable", old.unavailable if old and scope is not None else ()))
        facts = (stock, slots, capacity, unavailable)
        if old and facts == (old.stock, old.slots, old.capacity, old.unavailable):
            return old
        self._current = HomeSnapshot(
            self.account,
            self.run_id,
            old.version + 1 if old else 1,
            MappingProxyType(stock),
            MappingProxyType(slots),
            MappingProxyType(capacity),
            unavailable,
        )
        return self._current
