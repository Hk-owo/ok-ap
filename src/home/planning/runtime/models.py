from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from types import MappingProxyType
from typing import Protocol
from uuid import uuid4

from ..data.recipes import RecipeIndex
from ..data.state import HomeSnapshot


def frozen(value):
    if isinstance(value, Mapping):
        return MappingProxyType({k: frozen(v) for k, v in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(map(frozen, value))
    return value


@dataclass(frozen=True)
class Demand:
    id: str
    item: str
    quantity: int
    scope: str = "short_term"
    priority: int = 0
    weight: float = 1
    reset: Mapping | None = None
    allow_kiln: bool = True
    enabled: bool = True


@dataclass(frozen=True, kw_only=True)
class MerchandiseDemand(Demand):
    """Direct workshop offer for one run. All offers share a sales ceiling."""

    scope: str = "extra"
    recipe_id: str
    unit_price: int
    grade: int
    budget: int
    protected: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True)
class Context:
    snapshot: HomeSnapshot
    recipes: RecipeIndex
    demands: tuple[Demand, ...]
    progress: Mapping
    queue: tuple = ()
    reserve: Mapping = field(default_factory=dict)
    disabled: frozenset = frozenset()
    next_completion_seconds: float | None = None
    now: datetime | None = None
    completions: tuple = ()


@dataclass(frozen=True)
class Share:
    demand: str
    quantity: int
    path: tuple[str, ...] = ()
    target: int = 0
    covered: int = 0


@dataclass(frozen=True)
class Action:
    module: str
    behavior: str
    params: Mapping = field(default_factory=dict)
    shares: tuple[Share, ...] = ()
    id: str = field(default_factory=lambda: uuid4().hex)
    best_effort: bool = False

    @property
    def blocked(self):
        return "requires_stock" in self.params

    def __post_init__(self):
        object.__setattr__(self, "params", frozen(self.params))
        object.__setattr__(self, "shares", tuple(self.shares))


ActionQueue = tuple[Action, ...]


@dataclass(frozen=True)
class ActionResult:
    id: str
    status: str
    confirmed: int = 0
    reason: str = ""
    unit_rate: tuple[str, float] | None = None
    observed_free_slots: tuple[str, int, int] | None = None


class ProductionMonitor(Protocol):
    def before_action(self, action: Action) -> None: ...
    def read_remaining(self, action_id: str) -> int: ...
    def on_collected(self, action_ids: list[str], outputs: Mapping[str, int]) -> None: ...
    def leave(self) -> None: ...


@dataclass(frozen=True)
class Event:
    id: str
    kind: str
    target: str = ""
    version: int = 0
    payload: Mapping = field(default_factory=dict)


@dataclass(frozen=True)
class QueueChange:
    kind: str = "KEEP"
    actions: ActionQueue = ()
    ids: tuple[str, ...] = ()
    check_interval: float = 1
    timeout: float | None = None
    reason: str = ""
