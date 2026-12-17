from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True)
class Recipe:
    id: str
    item: str
    inputs: Mapping[str, int]
    buildings: tuple[str, ...]
    output: int = 1
    seconds: int = 0
    selections: tuple[tuple[int, int], ...] = ()

    def __post_init__(self):
        if (
            not self.id
            or not self.item
            or not self.buildings
            or type(self.seconds) is not int
            or self.seconds < 0
            or any(type(n) is not int or n <= 0 for n in (*self.inputs.values(), self.output))
        ):
            raise ValueError(f"invalid recipe {self.id}")
        object.__setattr__(self, "inputs", MappingProxyType(dict(self.inputs)))
        object.__setattr__(self, "buildings", tuple(dict.fromkeys(self.buildings)))

    def costs(self, quantity):
        if quantity % self.output:
            raise ValueError("incomplete recipe unit")
        return {k: n * (quantity // self.output) for k, n in self.inputs.items()}


@dataclass(frozen=True, init=False)
class RecipeIndex:
    recipes: Mapping
    products: Mapping
    downstream: Mapping
    buildings: Mapping
    producers: Mapping

    def __init__(self, recipes):
        lookup = {}
        products, downstream, buildings = defaultdict(list), defaultdict(list), defaultdict(list)
        for r in recipes:
            if r.id in lookup:
                raise ValueError(f"duplicate recipe {r.id}")
            lookup[r.id] = r
            products[r.item].append(r)
            for material in r.inputs:
                downstream[material].append(r)
            for building in r.buildings:
                buildings[building].append(r)
        object.__setattr__(self, "recipes", MappingProxyType(lookup))
        object.__setattr__(self, "producers", MappingProxyType({k: v.buildings for k, v in lookup.items()}))
        for name, index in (("products", products), ("downstream", downstream), ("buildings", buildings)):
            object.__setattr__(self, name, MappingProxyType({k: tuple(v) for k, v in index.items()}))
