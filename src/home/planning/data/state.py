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
    cached: bool = False
    buildings: Mapping[str, int] = MappingProxyType({})


def _validate_facts(stock, slots, capacity, buildings, occupied=()):
    for name, ids in slots.items():
        if ids is None or isinstance(ids, str):
            raise MissingFacts(f"invalid slots: {name}")
        slots[name] = tuple(slot for slot in ids if slot not in occupied)
    ids = [s for group in slots.values() for s in group]
    if len(set(ids)) != len(ids) or any(not isinstance(s, str) or not s for s in ids):
        raise MissingFacts("ambiguous free slot")
    if any(type(n) is not int or n < 0 for n in stock.values()) or any(
        type(n) is not int or n < 1 for n in capacity.values()
    ):
        raise MissingFacts("invalid stock or capacity")
    if any(type(n) is not int or n < 0 for n in buildings.values()):
        raise MissingFacts("invalid building count")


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

    def seed(self, data: Mapping) -> HomeSnapshot:
        """Initialize snapshot directly from pre-collected facts without calling reader."""
        if not data or not {"stock", "slots", "capacity"} <= data.keys():
            raise MissingFacts("incomplete home scan")
        if data.get("account", self.account) != self.account:
            raise RuntimeError("home account changed")
        stock = dict(data["stock"])
        capacity = dict(data["capacity"])
        slots = dict(data["slots"])
        buildings = dict(data.get("buildings", {}))
        _validate_facts(stock, slots, capacity, buildings)
        unavailable = frozenset(data.get("unavailable", ()))
        self._current = HomeSnapshot(
            self.account,
            self.run_id,
            self._current.version + 1 if self._current else 1,
            MappingProxyType(stock),
            MappingProxyType(slots),
            MappingProxyType(capacity),
            unavailable,
            buildings=MappingProxyType(buildings),
        )
        return self._current

    def update_building_slots(self, building: str, instance: int, free_count: int, *, occupied=()) -> HomeSnapshot:
        """Update known free slots for one building instance from executor observation."""
        old = self.snapshot()
        slots = {name: list(ids) for name, ids in old.slots.items()}
        current = slots.get(building, [])
        prefix = f"{building}#{instance}:"
        other_instances = [s for s in current if not s.startswith(prefix)]
        if free_count <= 0:
            slots[building] = other_instances
        else:
            occupied = set(occupied)
            existing_inst = [s for s in current if s.startswith(prefix) and s not in occupied]
            if len(existing_inst) > free_count:
                existing_inst = existing_inst[:free_count]
            elif len(existing_inst) < free_count:
                existing_set = set(existing_inst) | occupied
                idx = 0
                while len(existing_inst) < free_count:
                    cand = f"{prefix}{idx}"
                    if cand not in existing_set:
                        existing_inst.append(cand)
                        existing_set.add(cand)
                    idx += 1
            slots[building] = other_instances + existing_inst
        self._current = HomeSnapshot(
            old.account,
            old.run_id,
            old.version + 1,
            old.stock,
            MappingProxyType({name: tuple(ids) for name, ids in slots.items()}),
            old.capacity,
            old.unavailable,
            cached=old.cached,
            buildings=old.buildings,
        )
        return self._current

    def refresh_all(self, *, occupied=()):
        return self._refresh(None, occupied)

    def refresh_partial(self, scope, *, occupied=()):
        return self._refresh(scope, occupied)

    def apply_cached_update(
        self,
        *,
        stock_delta: Mapping[str, int] | None = None,
        consume_slots: Mapping[str, int | tuple[str, ...] | list[str]] | None = None,
        release_slots: Mapping[str, tuple[str, ...] | list[str]] | None = None,
    ) -> HomeSnapshot:
        """Publish an immutable cached snapshot without rescanning the game UI."""
        old = self.snapshot()
        stock = dict(old.stock)
        if stock_delta:
            for item, delta in stock_delta.items():
                if type(delta) is not int:
                    raise ValueError(f"invalid stock delta for {item}")
                stock[item] = max(0, stock.get(item, 0) + delta)
        slots = {name: list(ids) for name, ids in old.slots.items()}
        if consume_slots:
            for name, spec in consume_slots.items():
                if name not in slots:
                    continue
                current = slots[name]
                if isinstance(spec, int):
                    slots[name] = current[spec:]
                else:
                    drop = set(spec)
                    slots[name] = [s for s in current if s not in drop]
        if release_slots:
            for name, ids in release_slots.items():
                current = slots.setdefault(name, [])
                existing = set(current)
                for slot_id in ids:
                    if slot_id and slot_id not in existing:
                        current.append(slot_id)
                        existing.add(slot_id)
        self._current = HomeSnapshot(
            old.account,
            old.run_id,
            old.version + 1,
            MappingProxyType(stock),
            MappingProxyType({name: tuple(ids) for name, ids in slots.items()}),
            old.capacity,
            old.unavailable,
            cached=True,
            buildings=old.buildings,
        )
        return self._current

    def _refresh(self, scope, occupied):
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
        slots = dict(old.slots) if old and scope == "inventory" else merged("slots")
        buildings = merged("buildings")
        _validate_facts(stock, slots, capacity, buildings, occupied)
        unavailable = frozenset(data.get("unavailable", old.unavailable if old and scope is not None else ()))
        facts = (stock, slots, capacity, unavailable, buildings)
        verified = old and old.cached and scope in (None, "inventory", "planning") and bool(data.get("stock"))
        if old and not verified and facts == (old.stock, old.slots, old.capacity, old.unavailable, old.buildings):
            return old
        self._current = HomeSnapshot(
            self.account,
            self.run_id,
            old.version + 1 if old else 1,
            MappingProxyType(stock),
            MappingProxyType(slots),
            MappingProxyType(capacity),
            unavailable,
            cached=bool(old and old.cached and not verified),
            buildings=MappingProxyType(buildings),
        )
        return self._current
