"""Building management session shared by dispatch and read-only queue probes."""

import time
from collections.abc import Callable, Collection
from dataclasses import dataclass

from ok.feature.Box import Box

from src.core.base_game_task import BaseGameTask
from src.data.home_buildings import HomeBuilding
from src.home.buildings import BuildingNavigator
from src.home.forge import ForgePanel
from src.home.production import QUEUE_CAPACITY, ProductionPanel, find_claim_baskets, queue_head_seconds


@dataclass(frozen=True, slots=True)
class BuildingObservation:
    """Instance numbers are zero-based within each building's index."""

    building: HomeBuilding
    number: int
    page: int
    card: Box
    free_slots: int
    baskets: int = 0
    head_at: float | None = None


def queue_head_at(task, frame, building, free, baskets, expected_slots):
    occupied = QUEUE_CAPACITY - free
    if not occupied or baskets or expected_slots is None or occupied == expected_slots:
        return None
    now = time.time()
    seconds = queue_head_seconds(task, frame, building)
    task.log_info(f"Queue {building}: occupied={occupied}, ledger={expected_slots}, head_seconds={seconds}")
    return now + seconds if seconds else None


class BuildingSession:
    """Reuse list positions and a confirmed open panel until leave()."""

    def __init__(self, task: BaseGameTask, navigator: Callable[[BaseGameTask], BuildingNavigator] = BuildingNavigator):
        self.task = task
        self._navigator = navigator
        self.nav: BuildingNavigator | None = None
        self.locations: dict[HomeBuilding, list[tuple[int, Box]]] = {}
        self.page = 0
        self.current: tuple[HomeBuilding, int] | None = None
        self._needs_close = False

    def _index(self, targets: set[HomeBuilding]) -> None:
        if self.nav is None:
            self.nav = self._navigator(self.task)
        else:
            self.close_panel()
            if self.page:
                self.nav.seek(self.page, 0)
                self.page = 0
        result = self.nav.index_buildings(targets, exhaustive=True)
        for building in targets:
            self.locations[building] = result.locations.get(building, [])
        self.page = result.page

    def open(self, building: HomeBuilding, number: int, target_page: int, card: Box) -> None:
        location = building, number
        if self.current == location:
            return
        if self.nav is None:
            self.nav = self._navigator(self.task)
            self.nav.ensure_list()
        self.close_panel()
        self.nav.seek(self.page, target_page)
        self.page = target_page
        # An interrupted open may already have entered the detail page.
        self._needs_close = True
        self.nav.open(building, card)
        self.current = location

    def probe(
        self, building: HomeBuilding, number: int, page: int, card: Box, *, expected_slots: int | None = None
    ) -> BuildingObservation:
        """Read one queue and leave its panel open. On failure let the caller decide when to leave."""
        self.open(building, number, page, card)
        assert self.nav is not None
        try:
            if building == HomeBuilding.FORGE:
                frame, free, baskets = ForgePanel(self.nav).read_queue()
            else:
                frame, free = ProductionPanel(self.nav, building).read_queue("free production slots")
                baskets = 0 if free else len(find_claim_baskets(self.task, frame))
            head_at = queue_head_at(self.task, frame, building, free, baskets, expected_slots)
            return BuildingObservation(building, number, page, card, free, baskets, head_at)
        except BaseException:
            self.current = None
            raise

    def probe_all(
        self,
        targets: Collection[HomeBuilding],
        *,
        keep_last_open: bool = False,
        expected_slots: Callable[[HomeBuilding, int], int] | None = None,
    ) -> dict[HomeBuilding, list[BuildingObservation]]:
        """Refresh the full target index, then probe each instance in index order."""
        observations = {building: [] for building in targets}
        if not observations:
            return observations
        self._index(set(observations))
        for building, rows in observations.items():
            for number, (page, card) in enumerate(self.locations[building]):
                expected = expected_slots(building, number) if expected_slots else None
                rows.append(self.probe(building, number, page, card, expected_slots=expected))
        if not keep_last_open:
            self.close_panel()
        return observations

    def close_panel(self) -> None:
        try:
            if self._needs_close:
                assert self.nav is not None
                self.nav.close()
        finally:
            self.current = None
            self._needs_close = False

    def leave(self) -> None:
        try:
            self.close_panel()
            if self.nav is not None:
                self.nav.leave_to_home()
        finally:
            self.nav = None
            self.locations.clear()
            self.page = 0
