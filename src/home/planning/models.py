from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from uuid import uuid4

from src.home.data.recipes import RecipeIndex
from src.home.data.state import HomeSnapshot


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


@dataclass(frozen=True)
class Context:
    snapshot: HomeSnapshot
    recipes: RecipeIndex
    demands: tuple[Demand, ...]
    progress: Mapping
    queue: tuple = ()
    reserve: Mapping = field(default_factory=dict)
    disabled: frozenset = frozenset()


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
