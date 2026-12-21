"""Static backpack-tab mappings and shared value primitives for home crafting."""

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Literal

from src.data.home_buildings import HomeBuilding
from src.data.home_forging import EQUIPMENT_TARGETS_BY_ID
from src.data.home_orders import (
    BACKPACK_ITEMS,
    PARTICLE_IDS,
    PARTICLE_TAB,
    TERMINAL_RECIPES,
    output_ids,
)
from src.data.home_recipes import FORGING_RECIPES_BY_ID, ForgingRecipe, HomeRecipe

# The nine elemental particles are interchangeable in the kiln picker.
PARTICLES = -1

CraftKind = Literal["item", "equip"]
TabKey = tuple[Literal["bag", "equip"], int]

REGULAR_TABS: frozenset[TabKey] = frozenset(
    {
        ("bag", PARTICLE_TAB),
        ("bag", 31),
        ("bag", 32),
        ("bag", 33),
        ("bag", 34),
        ("bag", 203),
    }
)


@dataclass(frozen=True, slots=True)
class Order:
    item: int
    quantity: int


def normalize_bag_tab(tab: int) -> int:
    return 203 if tab in (204, 206) else tab


def item_tab_key(item_id: int) -> TabKey:
    if item_id == PARTICLES:
        return ("bag", PARTICLE_TAB)
    return ("bag", normalize_bag_tab(BACKPACK_ITEMS[item_id].tab))


def equip_tab_key(equip_id: int) -> TabKey:
    return ("equip", EQUIPMENT_TARGETS_BY_ID[equip_id].slot)


@cache
def bag_tab_items(tab: int) -> frozenset[int]:
    norm = normalize_bag_tab(tab)
    return frozenset(k for k, v in BACKPACK_ITEMS.items() if normalize_bag_tab(v.tab) == norm)


def item_output_tabs(item: int) -> frozenset[TabKey]:
    return frozenset(item_tab_key(k) for k in output_ids(item))


def recipe_input_tabs(recipe: HomeRecipe | ForgingRecipe) -> frozenset[TabKey]:
    tabs: set[TabKey] = set()
    for slot in recipe.ingredients:
        for opt in slot.options:
            if opt.item.item_type == 10:
                tabs.add(("bag", PARTICLE_TAB))
            elif opt.item.item_id in BACKPACK_ITEMS:
                tabs.add(item_tab_key(opt.item.item_id))
    return frozenset(tabs)


def item_verify_tabs(item: int, inputs: Sequence[tuple[int, int]] = ()) -> frozenset[TabKey]:
    tabs = set(item_output_tabs(item))
    if inputs:
        for key, _ in inputs:
            if key == PARTICLES:
                tabs.add(("bag", PARTICLE_TAB))
            elif key in BACKPACK_ITEMS:
                tabs.add(item_tab_key(key))
    else:
        tabs.update(recipe_input_tabs(TERMINAL_RECIPES[item]))
    return frozenset(tabs)


def forge_verify_tabs(recipe: ForgingRecipe, target_equip_id: int | None = None) -> frozenset[TabKey]:
    tabs = set(recipe_input_tabs(recipe))
    if target_equip_id is not None:
        tabs.add(equip_tab_key(target_equip_id))
    return frozenset(tabs)


@cache
def recursive_item_tabs(item: int, *, kiln: bool = False) -> frozenset[TabKey]:
    tabs: set[TabKey] = set()
    visited: set[int] = set()

    def walk(cur: int, is_root: bool) -> None:
        if cur in visited:
            return
        visited.add(cur)
        if cur in TERMINAL_RECIPES:
            tabs.update(item_output_tabs(cur))
        elif cur in BACKPACK_ITEMS:
            tabs.add(item_tab_key(cur))
            return
        recipe = TERMINAL_RECIPES.get(cur)
        if recipe is None:
            return
        if not is_root and not kiln and HomeBuilding.ELEMENTAL_KILN in recipe.buildings:
            return
        for slot in recipe.ingredients:
            for opt in slot.options:
                if opt.item.item_type == 10:
                    tabs.add(("bag", PARTICLE_TAB))
                    continue
                child = opt.item.item_id
                if child in BACKPACK_ITEMS:
                    tabs.add(item_tab_key(child))
                if child in TERMINAL_RECIPES and not slot.material_group:
                    walk(child, False)

    walk(item, True)
    return frozenset(tabs)


@cache
def recursive_forge_tabs(recipe_id: int, target_equip_id: int | None = None) -> frozenset[TabKey]:
    recipe = FORGING_RECIPES_BY_ID[recipe_id]
    tabs = set(forge_verify_tabs(recipe, target_equip_id))
    for slot in recipe.ingredients:
        for opt in slot.options:
            if opt.item.item_type == 3 and opt.item.item_id in TERMINAL_RECIPES:
                tabs.update(recursive_item_tabs(opt.item.item_id, kiln=False))
    return frozenset(tabs)


def recipe_overlapping_tabs(recipe: HomeRecipe | ForgingRecipe, items: Collection[int]) -> frozenset[TabKey]:
    """Return ingredient tabs whose items overlap with ``items`` (e.g. board delivery reservations)."""
    if not items:
        return frozenset()
    tabs: set[TabKey] = set()
    for slot in recipe.ingredients:
        for opt in slot.options:
            if opt.item.item_type == 10:
                if any(pid in items for pid in PARTICLE_IDS):
                    tabs.add(("bag", PARTICLE_TAB))
            elif opt.item.item_id in items and opt.item.item_id in BACKPACK_ITEMS:
                tabs.add(item_tab_key(opt.item.item_id))
    return frozenset(tabs)
