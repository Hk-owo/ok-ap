"""Scan workshop offers and verify prices before committing materials."""

from collections import Counter

import cv2
import numpy as np

from src.data.home_buildings import HomeBuilding
from src.data.home_orders import CRAFTS_BY_BUILDING
from src.home.inventory import HomeInventory
from src.home.production import (
    MAX_RECIPE_SCROLLS,
    InsufficientMaterials,
)
from src.home.reading import recognize
from src.image.home_items import crop
from src.image.home_recipes import (
    RECIPE_GRID,
    active_recipe_tab,
    find_recipe_cards,
    recipe_tab_pos,
    visible_recipe_tabs,
)

from ..runtime.models import MerchandiseDemand

SHOP = HomeBuilding.WORKSHOP
MERCHANDISE_TAB = 1008


def marked(frame, card):
    """The green arrow occupies the upper right corner, outside the item texture."""
    x, y = card.center()
    scale = frame.shape[0] / 1152
    area = frame[round(y - 62 * scale) : round(y - 13 * scale), round(x + 24 * scale) : round(x + 65 * scale)]
    if not area.size:
        return False
    hsv = cv2.cvtColor(cv2.resize(area, (41, 49)), cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array((55, 95, 105), dtype=np.uint8), np.array((85, 255, 255), dtype=np.uint8))
    return any(
        14 <= w <= 29 and 25 <= h <= 41 and 160 <= size <= 550
        for _, _, w, h, size in cv2.connectedComponentsWithStats(mask)[2][1:]
    )


def tier(frame, card):
    # Sample the paper above the icon before the gold selection outline appears.
    x, y = card.center()
    scale = frame.shape[0] / 1152
    strip = frame[round(y - 43 * scale) : round(y - 26 * scale), round(x - 34 * scale) : round(x + 24 * scale)]
    hue, saturation, _ = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV).mean(axis=(0, 1))
    if saturation < 7:
        return 0
    if hue < 40:
        return 4
    return 3 if hue >= 108 else 2 if hue >= 87 else 1


def price(task, frame):
    # Exclude the coin and the owned count on the preceding line.
    (value,) = recognize(task, [crop(frame, 0.707, 0.256, 0.76, 0.282)])
    return int(value) if value.isdecimal() and len(value) <= 6 else 0


def offers(panel, recipes):
    task = panel.task
    retry_at = 0.0
    for frame in task.loop(6, raise_if_time_out=False):
        if frame is None or not panel.on_building(frame):
            continue
        active = active_recipe_tab(frame, SHOP)
        if active == MERCHANDISE_TAB:
            break
        if active is None or task.active_time() < retry_at:
            continue
        tabs = visible_recipe_tabs(frame, SHOP)
        if tabs and MERCHANDISE_TAB in tabs:
            task.click(*recipe_tab_pos(len(tabs), tabs.index(MERCHANDISE_TAB)))
            retry_at = task.active_time() + 0.45
    else:
        return

    for current in panel._scroll_views(
        RECIPE_GRID, lambda: task.scroll_relative(0.46, 0.49, 90, after_sleep=0.35), MAX_RECIPE_SCROLLS
    ):
        if active_recipe_tab(current, SHOP) != MERCHANDISE_TAB:
            return
    seen = set()
    for frame in panel._scroll_views(
        RECIPE_GRID, lambda: task.scroll_relative(0.46, 0.49, -18, after_sleep=0.35), MAX_RECIPE_SCROLLS
    ):
        if active_recipe_tab(frame, SHOP) != MERCHANDISE_TAB:
            return
        for recipe in recipes:
            if recipe.recipe_id in seen:
                continue
            cards = find_recipe_cards(frame, recipe, SHOP)
            if not cards or not marked(frame, cards[0]):
                continue
            selected = panel._select_visible_recipe(frame, recipe)
            if selected is None:
                continue
            seen.add(recipe.recipe_id)
            unit = price(task, selected)
            if unit:
                yield unit, tier(frame, cards[0]), recipe


def fill(
    panel,
    offers_by_price,
    stock,
    budget,
    limits,
    fallback,
    free,
    *,
    offset=0,
    report=None,
    share=1,
    before_start=None,
):
    def ingredients(recipe):
        costs = Counter()
        for slot in recipe.ingredients:
            option = slot.options[0]
            costs[option.item.item_id] += option.count
        return costs.items()

    def value(offer):
        unit, grade, recipe = offer
        scarcity = sum(n / max(1, stock.get(k, 0)) for k, n in ingredients(recipe))
        return (unit / scarcity if scarcity else float("inf"), unit, grade)

    earned = 0
    # Each confirmed start consumes one of the initially free slots, even if it finishes immediately.
    for unit, _, recipe in sorted(offers_by_price, key=value, reverse=True):
        if not free or earned == budget:
            break
        item = recipe.products[0].item.item_id
        costs = ingredients(recipe)
        cap = limits.limit(SHOP.value, item, fallback)
        available = min([(budget - earned) // unit, *(stock.get(k, 0) // n for k, n in costs)])
        quota = (available + share - 1) // share
        planned = quota
        for _ in range(free):
            amount = min(quota, cap, (budget - earned) // unit, *(stock.get(k, 0) // n for k, n in costs))
            if amount <= 0:
                break
            frame = panel.open_recipe(panel.next_frame(), recipe)
            if not offer_matches(panel, frame, recipe, unit):
                break
            try:
                batch = panel.start_batch(recipe, amount, expected_free=free, before_start=before_start)
            except InsufficientMaterials:
                break
            free -= 1
            earned += unit * batch.quantity
            quota -= batch.quantity
            if report:
                report(offset + earned)
            for k, n in costs:
                stock[k] -= batch.quantity * n
            panel.task.log_info(f"{recipe.name} × {batch.quantity} @ {unit} · {earned + offset}/{budget + offset}")
            if batch.quantity < amount:
                break
        # Leave shared material and value for the same preferred item in later workshops.
        if available > planned and planned > 0 and quota == 0:
            break
    return earned


def candidates(stock):
    return [
        r
        for r in CRAFTS_BY_BUILDING[SHOP].values()
        if r.tab_id == MERCHANDISE_TAB
        and len(r.products) == 1
        and r.products[0].count == 1
        and r.ingredients
        and all(
            len(s.options) == 1
            and s.options[0].item.item_type == 3
            and stock.get(s.options[0].item.item_id, 0) >= s.options[0].count
            for s in r.ingredients
        )
    ]


def scan_offers(actions, recipes, terminal, budget):
    floors = tuple((str(k), rule.threshold) for k, rule in terminal.rules.items() if rule.enabled)
    with actions.production.open_panel(SHOP.value, instance=0) as panel:
        for unit, grade, native in offers(panel, recipes):
            if 0 < unit <= budget:
                yield MerchandiseDemand(
                    f"extra_{native.recipe_id}",
                    str(native.products[0].item.item_id),
                    budget // unit,
                    recipe_id=f"{native.recipe_id}:0",
                    unit_price=unit,
                    grade=grade,
                    budget=budget,
                    protected=floors,
                )


def offer_matches(panel, frame, recipe, unit):
    cards = find_recipe_cards(frame, recipe, SHOP)
    return bool(cards and marked(frame, cards[0]) and price(panel.task, frame) == unit)


def run_extra(
    actions,
    ledger,
    terminal,
    budget,
    limits,
    fallback,
    report=None,
    *,
    stock_snapshot=None,
    before_start=None,
):
    stock = (
        HomeInventory(actions.task).scan()
        if stock_snapshot is None
        else Counter({int(k): n for k, n in stock_snapshot.items()})
    )
    for key, rule in terminal.rules.items():
        if rule.enabled:
            stock[key] -= rule.threshold
    for demand in ledger.demands.values():
        if demand.scope in ("order", "long_term"):
            continue
        key = int(demand.item)
        stock[key] = stock.get(key, 0) - demand.quantity
    for key, n in terminal.delivery.items() if stock_snapshot is None else ():
        stock[int(key)] = stock.get(int(key), 0) - n
    recipes = candidates(stock)
    if not recipes:
        return 0
    slots, counts, _ = actions.scan_buildings([SHOP.value])
    available = [
        i
        for i in range(counts.get(SHOP.value, 0))
        if any(s.startswith(f"{SHOP.value}#{i}:") for s in slots.get(SHOP.value, ()))
    ]
    total = 0
    for index, instance in enumerate(available):
        with actions.production.open_panel(SHOP.value, instance=instance) as panel:
            _, free = panel.read_queue("workshop slots")
            initial = sum(s.startswith(f"{SHOP.value}#{instance}:") for s in slots[SHOP.value])
            if not 0 < free <= initial:
                continue
            total += fill(
                panel,
                offers(panel, recipes),
                stock,
                budget - total,
                limits,
                fallback,
                free,
                offset=total,
                report=report,
                share=len(available) - index,
                before_start=before_start,
            )
            if total >= budget:
                break
    return total
