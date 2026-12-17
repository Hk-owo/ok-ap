"""One building visit at a time. The caller owns retry, allocation and progress."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.data.home_buildings import HomeBuilding
from src.home.reading import HomeReadError

from .executors import claim_building_finished, ensure_building_list

if TYPE_CHECKING:
    from src.home.production import ProductionPanel


class ProductionVisits:
    def __init__(self, task):
        from src.home.buildings import BuildingNavigator

        self.task = task
        self.nav = BuildingNavigator(task)

    def locations(self, building):
        """Yield a panel or a recoverable open error. Stop immediately when the caller stops iterating."""
        from ok import WaitFailedException

        from src.home.production import ProductionPanel

        panel = ProductionPanel(self.nav, building)
        if panel.on_building(panel.next_frame()):
            yield panel, None
        ensure_building_list(self.nav)
        for tiles in self.scan_pages(building):
            for index, cell in enumerate(sorted(tiles, reverse=True)):
                if index:
                    tiles = self.nav.cards(building)
                target = tiles.get(cell)
                if target is None:
                    continue
                try:
                    self.nav.open(building, target)
                except WaitFailedException as exc:
                    yield None, exc
                else:
                    yield panel, None
                ensure_building_list(self.nav)

    def scan_pages(self, building: HomeBuilding):
        """Scan downward from the current page first; only sweep upward if still needed."""
        yield self.nav.cards(building)
        for _ in range(self.nav.MAX_SCROLLS):
            if self.nav.scroll(down=True):
                break
            yield self.nav.cards(building)
        for _ in range(self.nav.MAX_SCROLLS):
            if self.nav.scroll(down=False):
                return
            yield self.nav.cards(building)

    def make_room(self, panel: ProductionPanel, *, allow_claim=False):
        """Only manual queues may claim old jobs to free up space."""
        frame, free = panel.read_queue("production queue slots")
        if free:
            return frame, False
        if not allow_claim or not claim_building_finished(panel):
            return None, False
        previous = None
        for current in panel.task.loop(5, raise_if_time_out=False):
            if current is None or not panel.on_building(current):
                previous = None
                continue
            available = panel.count_idle_slots(current)
            if available is not None and available > free and available == previous:
                self.task.log_info(f"{panel.building}: Collected production, free slots {free} -> {available}")
                return current, True
            previous = available
            panel.task.sleep(0.1)
        raise HomeReadError("Could not verify a free slot after collection")

    @staticmethod
    def prepare(panel, frame, recipe):
        frame = panel.open_recipe(frame, recipe)
        if recipe.selectable_quality:
            frame = panel.refresh_quality(recipe, "high")
        return not panel.has_red_ingredient_count(frame)

    @staticmethod
    def low_quality_available(panel, recipe):
        return not panel.has_red_ingredient_count(panel.refresh_quality(recipe, "low"))

    @staticmethod
    def start(panel, recipe, quantity, *, expected_free=None, selection_ok=None, before_start=None):
        return panel.start_batch(
            recipe,
            quantity,
            expected_free=expected_free,
            selection_ok=selection_ok,
            before_start=before_start,
        )
