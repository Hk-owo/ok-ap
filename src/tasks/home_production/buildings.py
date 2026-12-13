"""Execute individual production requests in home buildings."""

import re
from dataclasses import dataclass
from enum import Enum
from itertools import chain

import cv2
from cv2.typing import MatLike
from ok import WaitFailedException
from ok.feature.Box import Box

from src.core.base_game_task import BaseGameTask
from src.data.feature_list import FeatureList
from src.data.home_products import (
    ALCHEMY,
    BUILDINGS,
    COOKING_POT,
    COOKING_SHOP,
    ELEMENTAL_KILN,
    FURNACE,
    HOME_PRODUCTS,
    MILL,
    RESONANCE,
    SMELTERY,
    SPINNING_WHEEL,
    TANNERY,
    TANNING_TABLE,
    WEAVERY,
    WORKBENCH,
    WORKSHOP,
)
from src.data.page import PageNotFoundError, page_home_building
from src.image.stability import hamming_distance, perceptual_hash
from src.tasks.home_orders.interface import OrderReadError, clean, crop, is_workshop, item_name, ratio
from src.tasks.onetime.home_building_task import HomeBuildingTask

BUILDING_TITLE = (0.044, 0.144, 0.221, 0.197)
RECIPE_GRID = (0.245, 0.155, 0.627, 0.861)
RECIPE_TITLE = (0.653, 0.185, 0.797, 0.226)
QUALITY_SWITCH = (0.636, 0.483, 0.827, 0.546)
INGREDIENT_COUNTS = ((0.676, 0.373), (0.703, 0.469), (0.777, 0.496), (0.840, 0.489))
QUANTITY_ROW_Y = 0.762
QUEUE_IDLE_BOX = (0.105, 0.510, 0.165, 0.866)
QUEUE_CLAIM_BOX = (0.210, 0.490, 0.248, 0.883)
QUEUE_STATUS_BOX = (0.149, 0.535, 0.237, 0.874)
QUEUE_SLOT_COUNT = 4
QUEUE_SLOT_CENTERS = tuple(0.540 + index * 0.092 for index in range(QUEUE_SLOT_COUNT))
MAX_RECIPE_SCROLLS = 18
RECIPE_TABS = {
    COOKING_POT: ("all_recipes",),
    COOKING_SHOP: ("all_recipes",),
    WORKBENCH: ("merchandise", "exploration_tools", "other_recipes"),
    WORKSHOP: ("merchandise", "exploration_tools", "other_recipes"),
    ELEMENTAL_KILN: ("elemental_fusion", "elemental_conversion"),
    RESONANCE: ("starbond_cards", "memories"),
}


class RecipeNotFoundError(OrderReadError):
    """The available recipe lists were checked without finding the requested recipe."""


class ProductionStatus(Enum):
    BUSY = "建筑忙碌"
    READ_FAILED = "无法读取建筑队列"
    BUILDING_NOT_FOUND = "未找到建筑"
    RECIPE_NOT_FOUND = "未找到产品"
    OUT_OF_MATERIALS = "原材料不足以再制作 1 件"
    UNCONFIRMED = "批次待核对"


@dataclass
class ProductionEntry:
    building: str
    product: str
    quantity: int
    scheduled: int = 0
    status: ProductionStatus | None = None

    @property
    def selection(self):
        return self.building, self.product, self.quantity

    @property
    def needs_batch(self):
        return self.scheduled < self.quantity and self.status in (
            None,
            ProductionStatus.BUSY,
            ProductionStatus.READ_FAILED,
        )


class ProductionBuildingTask(HomeBuildingTask):
    """One building type, operating within the scheduler's existing task run."""

    building: str
    BUILDING_GRID = (0.0880, 0.1213, 0.7995, 0.8694)

    def __init__(self, scheduler: BaseGameTask):
        super().__init__(scheduler.executor, scheduler._app)
        self.building_feature = BUILDINGS[self.building][1]
        self._scheduler = scheduler
        self._entry: ProductionEntry | None = None

    @property
    def paused(self):
        return self._scheduler.paused

    def active_time(self) -> float:
        return self._scheduler.active_time()

    def is_building_open(self) -> bool:
        return self._on_building(self.frame)

    def _return_to_building_list(self):
        frame = self._next_production_frame()
        if is_workshop(frame):
            self.send_key("esc", after_sleep=0.6)
        if not self.ui_ensure(page_home_building):
            raise OrderReadError("Could not reach Building Management")

    def _log_read_failure(self, entry: ProductionEntry, error: Exception):
        entry.status = ProductionStatus.READ_FAILED
        self.log_warning(f"{self.building}: {error}")

    def produce(self, entry: ProductionEntry) -> None:
        """Try available buildings for this product and record the result on the entry."""
        self._entry = entry
        try:
            self._produce_entry(entry)
        except (PageNotFoundError, WaitFailedException, OrderReadError) as exc:
            self._log_read_failure(entry, exc)
        finally:
            self._entry = None

    def _produce_entry(self, entry: ProductionEntry) -> None:
        found = self._on_building(self._next_production_frame())
        if found:
            self.process_building()
            if not entry.needs_batch:
                return
        self._return_to_building_list()

        for tiles in self._building_scan_pages():
            for index, cell in enumerate(sorted(tiles, reverse=True)):
                # Returning from the detail panel can update the grid.
                if index:
                    tiles = self._find_row_buildings()
                if (target := tiles.get(cell)) is None:
                    continue
                found = True
                try:
                    self.click_box(target)
                    self.wait_until(self.is_building_open, time_out=5, raise_if_not_found=True)
                except WaitFailedException as exc:
                    self._log_read_failure(entry, exc)
                else:
                    self.process_building()
                    if not entry.needs_batch:
                        return
                self._return_to_building_list()
        if not found:
            entry.status = ProductionStatus.BUILDING_NOT_FOUND

    def _scroll_building_list(self, *, down: bool) -> bool:
        """Move two rows; report whether the grid stayed at the same boundary."""
        area = self.box_of_screen(*self.BUILDING_GRID)
        before = perceptual_hash(area.crop_frame(self._next_production_frame()))
        self.scroll_relative(0.5, 0.5, -18 if down else 18, after_sleep=0.2)
        after = perceptual_hash(area.crop_frame(self._next_production_frame()))
        return hamming_distance(before, after) <= 3

    def _building_scan_pages(self):
        """Check the current page before restarting the list scan from the top."""
        yield self._find_row_buildings()
        started_at_top = self._scroll_building_list(down=False)
        if not started_at_top:
            for _ in range(self.MAX_SCROLLS - 1):
                if self._scroll_building_list(down=False):
                    break
        for page in range(self.MAX_SCROLLS):
            if (page or started_at_top) and self._scroll_building_list(down=True):
                return
            yield self._find_row_buildings()

    def process_building(self) -> None:
        """Process the current product in a verified building detail panel."""
        entry = self._entry
        if entry is None:
            raise OrderReadError("No product was assigned to this building")
        try:
            self._schedule_in_building(entry)
        except OrderReadError as exc:
            self._log_read_failure(entry, exc)

    def _require_building(self, frame):
        if not self._on_building(frame):
            raise OrderReadError("The production building changed")

    def _wait_queue(self, label, accept=None):
        previous = None

        def read(frame):
            nonlocal previous
            self._require_building(frame)
            free = self._count_idle_slots(frame)
            assert free is not None
            stable = free == previous
            previous = free
            return stable and (accept is None or accept(frame, free))

        frame = self._wait_view(read, label)
        assert previous is not None
        return frame, previous

    def _make_room(self):
        """Return a frame with a free slot, and whether collection changed inventory."""
        frame, free = self._wait_queue("production queue slots")
        if free:
            return frame, False

        area = self.box_of_screen(*QUEUE_CLAIM_BOX)
        for current in chain((frame,), self.loop(2, raise_if_time_out=False)):
            if current is None:
                continue
            self._require_building(current)
            frame = current
            if claim := self._find_claim(frame, area):
                self.click_box(claim, after_sleep=0)
                break
        else:
            if (completed_slot := self._completed_production_slot(frame)) is None:
                return None, False
            self.click_box(completed_slot)
        frame, available = self._wait_queue("a free slot after collection", lambda _frame, count: count > free)
        self.log_info(f"{self.building}: Collected production, free slots {free} -> {available}")
        return frame, True

    def _enqueue_in_building(self, entry):
        product = HOME_PRODUCTS[entry.product]
        remaining = entry.quantity - entry.scheduled
        may_have_started = False
        free_before = 0

        def queue_ready(frame):
            nonlocal free_before
            count = self._count_idle_slots(frame)
            if count is None:
                raise OrderReadError("Screenshot timed out while reading production queue slots")
            free_before = count
            return free_before > 0

        def verify_recipe(frame):
            if not self._on_product(frame, entry.product):
                return False
            if not product.selectable_quality:
                return True
            control = self._quality_control(frame)
            return control is not None and control[0] == "high"

        def record_start(_actual):
            nonlocal may_have_started
            may_have_started = True

        def confirm(actual):
            index = QUEUE_SLOT_COUNT - free_before
            self._wait_queue(
                "new production slot",
                lambda frame, free: free == free_before - 1 and self._new_slot_quantity(frame, index) == actual,
            )
            entry.scheduled += actual

        try:
            actual = self._enqueue_batch(
                remaining,
                verify=verify_recipe,
                before_start=record_start,
                queue_ready=queue_ready,
                after_start=confirm,
            )
            if actual == 0:
                raise OrderReadError("Ingredient counts became red while setting the batch quantity")
        except OrderReadError as exc:
            if may_have_started:
                entry.status = ProductionStatus.UNCONFIRMED
                self.log_warning(f"{self.building}: {exc}")
                return False
            raise
        entry.status = None
        self.log_info(f"Queued {self.building}: {product.name} x{actual} (remaining {remaining})")
        return True

    def _mark_material_shortage(self, entry):
        entry.status = ProductionStatus.OUT_OF_MATERIALS
        self.log_info(f"{self.building}: {HOME_PRODUCTS[entry.product].name} has insufficient ingredients")

    def _schedule_in_building(self, entry):
        selectable_quality = HOME_PRODUCTS[entry.product].selectable_quality
        previous_selection_lacked_materials = False
        retry_at_scheduled_count = None
        batches_started = 0
        while entry.needs_batch and batches_started < QUEUE_SLOT_COUNT:
            frame, collected = self._make_room()
            if frame is None:
                entry.status = ProductionStatus.BUSY
                return
            if collected:
                previous_selection_lacked_materials = False
                retry_at_scheduled_count = None

            try:
                frame = self._open_product(frame, entry.product)
            except RecipeNotFoundError as exc:
                self.log_warning(f"{self.building} / {entry.product}: {exc}")
                entry.status = ProductionStatus.RECIPE_NOT_FOUND
                return

            if selectable_quality:
                frame = self._refresh_quality(entry.product, "high")
            selection_lacks_materials = self._has_red_ingredient_count(frame)
            if selection_lacks_materials and (not selectable_quality or previous_selection_lacked_materials):
                self._mark_material_shortage(entry)
                return

            if not selection_lacks_materials:
                if not self._enqueue_in_building(entry):
                    return
                batches_started += 1
            if not selectable_quality or not entry.needs_batch or batches_started >= QUEUE_SLOT_COUNT:
                continue

            # Another refresh can use different stock once a batch starts or products are collected.
            if selection_lacks_materials and retry_at_scheduled_count == entry.scheduled:
                raise OrderReadError("Ingredient counts became red again after restoring high quality priority")
            frame = self._refresh_quality(entry.product, "low")
            low_selection_lacks_materials = self._has_red_ingredient_count(frame)
            if low_selection_lacks_materials and selection_lacks_materials:
                self._mark_material_shortage(entry)
                return
            if selection_lacks_materials:
                retry_at_scheduled_count = entry.scheduled
            previous_selection_lacked_materials = low_selection_lacks_materials

    def _words(self, frame, region):
        h, w = frame.shape[:2]
        return [(b.name, b.center()[0] / w, b.center()[1] / h) for b in self.ocr(*region, frame=frame, threshold=0.55)]

    def _text(self, frame, region):
        words = sorted(self._words(frame, region), key=lambda word: word[1])
        return clean("".join(word for word, _, _ in words))

    def _wait_view(self, check, label, timeout=5):
        reason = None
        for frame in self.loop(timeout, raise_if_time_out=False):
            if frame is None:
                continue
            try:
                if check(frame):
                    return frame
            except OrderReadError as exc:
                reason = exc
            self.sleep(0.10)
        raise OrderReadError(f"Timed out waiting for {label}") from reason

    def _production_match(self, key, text, *, suffix=False):
        original = clean(text).casefold()
        name = item_name(text).casefold()
        spellings = (original, name) if original != name else (name,)
        for match in self.lang.home_production.matchers_for_all_locales(key):
            if isinstance(match, re.Pattern):
                if any(
                    match.fullmatch(spelling)
                    or (suffix and any(m.end() == len(spelling) for m in match.finditer(spelling)))
                    for spelling in spellings
                ):
                    return True
            else:
                expected = item_name(match).casefold()
                if name == expected or (suffix and name.endswith(expected)):
                    return True
        return False

    def _on_building(self, frame):
        return (
            frame is not None
            and is_workshop(frame)
            and self._production_match(self.building, self._text(frame, BUILDING_TITLE))
        )

    def _on_product(self, frame, product):
        if not self._on_building(frame):
            return False
        quality = HOME_PRODUCTS[product].selectable_quality
        for region in (RECIPE_TITLE, (0.653, 0.185, 0.874, 0.226)):
            title = clean(self._text(frame, region))
            if self._production_match(product, title, suffix=quality):
                return True
            if (
                quality
                and title.endswith(")")
                and self._production_match(product, title.rsplit("(", 1)[0], suffix=True)
            ):
                return True
        return False

    def _next_production_frame(self):
        frame = self.next_frame()
        if frame is None:
            raise OrderReadError("Screenshot timed out while reading home production")
        return frame

    def _scroll_views(self, region, scroll, limit):
        """Yield the initial view and each changed view, including the last page."""
        previous = None
        for index in range(limit + 1):
            frame = self._next_production_frame()
            fingerprint = perceptual_hash(crop(frame, *region))
            if previous is not None and hamming_distance(previous, fingerprint) <= 2:
                return
            yield frame
            previous = fingerprint
            if index < limit:
                scroll()

    def _recipe_cards(self, frame, product, *, tabbed=False, compact=False):
        names = [
            item_name(label).casefold()
            for label in self.lang.home_production.matchers_for_all_locales(product)
            if isinstance(label, str)
        ]
        top = 0.242 if tabbed else RECIPE_GRID[1]
        # The workbench can put a card directly over the split. Scan the seam after the two halves.
        seam = (0.398, 0.474)
        columns = (
            ((RECIPE_GRID[0], RECIPE_GRID[2]),) if compact else ((RECIPE_GRID[0], 0.436), (0.436, RECIPE_GRID[2]), seam)
        )
        found = False
        for left, right in columns:
            if (left, right) == seam and found:
                break
            for label, x, y in self._words(frame, (left, top, right, RECIPE_GRID[3])):
                name = item_name(label).casefold().rstrip(".。…")
                if self._production_match(product, name) or (
                    len(name) >= 3 and any(value.startswith(name) for value in names)
                ):
                    found = True
                    yield x, y
                elif compact and any(value in name for value in names):
                    yield from self._split_cooking_card_label(frame, product, x, y, top)

    def _split_cooking_card_label(self, frame, product, x, y, top):
        # A broad OCR pass can combine adjacent food names on the same row.
        column_width = 0.067
        centers = (0.306 + column * column_width for column in range(5))
        for center in sorted(centers, key=lambda center: abs(center - x))[:2]:
            region = (center - column_width / 2, max(top, y - 0.017), center + column_width / 2, y + 0.017)
            for label, card_x, card_y in self._words(frame, region):
                if self._production_match(product, label):
                    yield card_x, card_y

    def _recipe_tab_positions(self, frame):
        tabs = RECIPE_TABS.get(self.building)
        if not tabs:
            return {}
        positions = {}
        for label, x, y in self._words(frame, (0.245, 0.185, 0.627, 0.224)):
            for tab in tabs:
                if self._production_match(tab, label):
                    positions[tab] = (x, y - 0.033)
                    break
        return positions

    def _select_visible_recipe(self, frame, product, *, tabbed):
        offsets = ((0, -0.055), (0, 0), (0.075, 0)) if tabbed else ((0, 0), (0, -0.055), (0.075, 0))
        compact = self.building in (COOKING_POT, COOKING_SHOP)
        for x, y in self._recipe_cards(frame, product, tabbed=tabbed, compact=compact):
            for dx, dy in offsets:
                self.click(min(x + dx, RECIPE_GRID[2] - 0.012), y + dy)
                try:
                    return self._wait_view(lambda current: self._on_product(current, product), product, 1.5)
                except OrderReadError:
                    continue
        return None

    def _search_recipe_panel(self, frame, product, *, tabbed, title_checked=False):
        if not title_checked and self._on_product(frame, product):
            return frame
        if (selected := self._select_visible_recipe(frame, product, tabbed=tabbed)) is not None:
            return selected
        self.scroll_relative(0.46, 0.49, 90, after_sleep=0.35)
        views = self._scroll_views(
            RECIPE_GRID,
            lambda: self.scroll_relative(0.46, 0.49, -5, after_sleep=0.30),
            MAX_RECIPE_SCROLLS,
        )
        for current in views:
            if self._on_product(current, product):
                return current
            if (selected := self._select_visible_recipe(current, product, tabbed=tabbed)) is not None:
                return selected
        return None

    def _open_product(self, frame, product):
        if self._on_product(frame, product):
            return frame
        tabs = self._recipe_tab_positions(frame)
        cooking = self.building in (COOKING_POT, COOKING_SHOP)
        preferred_tab = "all_recipes" if cooking else HOME_PRODUCTS[product].preferred_tab
        preferred = tabs.pop(preferred_tab, None)
        if cooking and preferred is None:
            raise OrderReadError("The All recipes tab could not be found")
        tabbed = preferred is not None or bool(tabs)
        if preferred is not None:
            self.click(*preferred, after_sleep=0.45)
            frame = self._next_production_frame()
        if (
            selected := self._search_recipe_panel(frame, product, tabbed=tabbed, title_checked=preferred is None)
        ) is not None:
            return selected
        for point in tabs.values():
            self.click(*point, after_sleep=0.45)
            if (selected := self._search_recipe_panel(self._next_production_frame(), product, tabbed=True)) is not None:
                return selected
        raise RecipeNotFoundError(f"Recipe details could not be verified: {product}")

    def _quality_control(self, frame):
        for label, x, y in self._words(frame, QUALITY_SWITCH):
            if self._production_match("prefer_high_quality", label):
                return "high", x, y
            if self._production_match("prefer_low_quality", label):
                return "low", x, y
        return None

    def _quantity(self, frame):
        value = self._text(frame, (0.730, 0.747, 0.797, 0.789))
        if value.isdecimal():
            return int(value)
        # A slim digit can touch the standard crop's top edge on cooking panels.
        value = self._text(frame, (0.730, 0.735, 0.798, 0.789))
        return int(value) if value.isdecimal() else None

    def _refresh_quality(self, product, target):
        control = None

        def at_priority(frame, priority=None):
            nonlocal control
            if not self._on_product(frame, product):
                return False
            found = self._quality_control(frame)
            if found is None or (priority is not None and found[0] != priority):
                return False
            control = found
            return True

        frame = self._wait_view(at_priority, "ingredient quality control")
        assert control is not None
        if control[0] == target:
            if target == "low":
                return frame
            priorities = ("low", "high")
        else:
            priorities = (target,)
        for priority in priorities:
            self.click(*control[1:], after_sleep=0.30)
            frame = self._wait_view(
                lambda frame, expected=priority: at_priority(frame, expected), f"{priority} ingredient quality priority"
            )
        return frame

    @staticmethod
    def _has_red_ingredient_count(frame):
        height, width = frame.shape[:2]
        for x, y in INGREDIENT_COUNTS:
            number = crop(frame, x - 0.035, y - 0.012, x + 0.035, y + 0.012)
            hue, saturation, brightness = cv2.split(cv2.cvtColor(number, cv2.COLOR_BGR2HSV))
            red = ((hue <= 9) | (hue >= 173)) & (saturation >= 108) & (brightness >= 175)
            _, _, glyphs, _ = cv2.connectedComponentsWithStats(red.astype("uint8"))
            # Only count red marks with the size of a digit. Nearby ingredient artwork can also be red.
            if any(
                top > 0
                and top + h < number.shape[0]
                and width * 0.001 <= w <= width * 0.013
                and height * 0.007 <= h <= height * 0.021
                and area >= 0.16 * w * h
                for _, top, w, h, area in glyphs[1:]
            ):
                return True
        return False

    def _wait_quantity_preview(self, verify, limit=None):
        previous = None

        def settled(frame):
            nonlocal previous
            number = None
            if verify(frame):
                number = 0 if self._has_red_ingredient_count(frame) else (self._quantity(frame) or None)
            if number is not None and limit is not None and number > limit:
                number = None
            unchanged = number is not None and number == previous
            previous = number
            return unchanged

        frame = self._wait_view(settled, "production quantity preview")
        assert previous is not None
        return frame, previous

    def _enqueue_batch(self, remaining, *, verify, before_start, queue_ready, after_start):
        self.click(0.865, QUANTITY_ROW_Y, after_sleep=0.4)
        frame, actual = self._wait_quantity_preview(verify)
        if actual > remaining:
            self.click(0.765, QUANTITY_ROW_Y)
            for digit in str(remaining):
                self.send_key(digit)
            self.send_key("enter", after_sleep=0.4)
            frame, actual = self._wait_quantity_preview(verify, limit=remaining)
        if actual == 0:
            return 0
        try:
            has_free_slot = queue_ready(frame)
        except OrderReadError:
            # Retry a transient queue read only while the same batch is still ready.
            self._wait_view(
                lambda current: (
                    verify(current)
                    and self._quantity(current) == actual
                    and not self._has_red_ingredient_count(current)
                    and queue_ready(current)
                ),
                "the same production quantity with a free slot",
            )
        else:
            if not has_free_slot:
                raise OrderReadError("Production queue changed before confirming the batch")
        before_start(actual)
        self.click(0.820, 0.839)
        after_start(actual)
        return actual

    def _count_idle_slots(self, frame: MatLike | None) -> int | None:
        if frame is None:
            return None
        return len(
            self.find_feature(
                FeatureList.home_production_idle,
                box=self.box_of_screen(*QUEUE_IDLE_BOX),
                frame=frame,
                limit=QUEUE_SLOT_COUNT,
            )
        )

    def _find_claim(self, frame: MatLike, area: Box):
        return self.find_one(FeatureList.home_hatch_collect, box=area, frame=frame)

    def _completed_production_slot(self, frame):
        for label, _, text_y in self._words(frame, QUEUE_STATUS_BOX):
            if not self._production_match("queue_finished", label):
                continue
            for y in QUEUE_SLOT_CENTERS:
                if abs(text_y - (y + 0.029)) < 0.019:
                    # Clicking the product icon also collects the finished batch.
                    return self.box_of_screen(0.112, y - 0.008, 0.152, y + 0.032)
        return None

    def _new_slot_quantity(self, frame, index):
        y = QUEUE_SLOT_CENTERS[index]
        region = (0.150, y - 0.016, 0.208, y + 0.018)
        number = ratio(self._text(frame, region))
        if number is None:
            count = crop(frame, region[0], region[1], 0.196, region[3])
            count = cv2.resize(count, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            text = self._text(count, (0, 0, 1, 1))
            number = ratio(text)
            # A completed batch can display the same number on both sides of the slash.
            if (
                number is None
                and (repeated := re.fullmatch(r"([1-9]\d{0,4})1\1", text))
                and self._find_claim(
                    frame, self.box_of_screen(QUEUE_CLAIM_BOX[0], y - 0.05, QUEUE_CLAIM_BOX[2], y + 0.04)
                )
            ):
                number = repeated[1], int(repeated[1])
        if number is not None and number[0].isdecimal() and int(number[0]) <= number[1]:
            return number[1]
        return None


class WorkbenchProduction(ProductionBuildingTask):
    building = WORKBENCH


class WorkshopProduction(ProductionBuildingTask):
    building = WORKSHOP


class FurnaceProduction(ProductionBuildingTask):
    building = FURNACE


class SmelteryProduction(ProductionBuildingTask):
    building = SMELTERY


class TanningTableProduction(ProductionBuildingTask):
    building = TANNING_TABLE


class TanneryProduction(ProductionBuildingTask):
    building = TANNERY


class SpinningWheelProduction(ProductionBuildingTask):
    building = SPINNING_WHEEL


class WeaveryProduction(ProductionBuildingTask):
    building = WEAVERY


class ElementalKilnProduction(ProductionBuildingTask):
    building = ELEMENTAL_KILN


class AlchemyProduction(ProductionBuildingTask):
    building = ALCHEMY


class ResonanceProduction(ProductionBuildingTask):
    building = RESONANCE


class MillProduction(ProductionBuildingTask):
    building = MILL


class CookingPotProduction(ProductionBuildingTask):
    building = COOKING_POT


class CookingShopProduction(ProductionBuildingTask):
    building = COOKING_SHOP


PRODUCTION_BUILDINGS = {
    WORKBENCH: WorkbenchProduction,
    WORKSHOP: WorkshopProduction,
    FURNACE: FurnaceProduction,
    SMELTERY: SmelteryProduction,
    TANNING_TABLE: TanningTableProduction,
    TANNERY: TanneryProduction,
    SPINNING_WHEEL: SpinningWheelProduction,
    WEAVERY: WeaveryProduction,
    ELEMENTAL_KILN: ElementalKilnProduction,
    ALCHEMY: AlchemyProduction,
    RESONANCE: ResonanceProduction,
    MILL: MillProduction,
    COOKING_POT: CookingPotProduction,
    COOKING_SHOP: CookingShopProduction,
}
