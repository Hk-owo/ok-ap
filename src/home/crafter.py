"""Unified building-crafter protocol and building-management session separating execution from scheduling."""

from collections import Counter
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from ok.feature.Box import Box

from src.core.base_game_task import BaseGameTask
from src.data.home_buildings import HomeBuilding
from src.data.home_recipes import FORGING_RECIPES_BY_ID, HomeRecipe
from src.home.buildings import BuildingNavigator
from src.home.forge import ForgePanel, ForgeRecipeLockedError, ForgeTargetingOccupiedError, planned_slot_targets
from src.home.planner import Batch, PlannedJob
from src.home.production import (
    QUEUE_CAPACITY,
    BatchUnconfirmed,
    InsufficientMaterials,
    ProductionPanel,
    RecipeNotFoundError,
)
from src.home.workshop import Workshop


class EnqueueStatus(Enum):
    ENQUEUED = "enqueued"
    QUEUE_FULL = "queue_full"
    INSUFFICIENT_MATERIALS = "insufficient_materials"
    RECIPE_LOCKED = "recipe_locked"
    RECIPE_NOT_FOUND = "recipe_not_found"
    TARGETING_SLOT_OCCUPIED = "targeting_slot_occupied"
    BATCH_UNCONFIRMED = "batch_unconfirmed"


@dataclass(frozen=True, slots=True)
class EnqueueResult:
    status: EnqueueStatus
    quantity: int = 0
    slot: int = 0
    eta_seconds: int = 0
    detail: str = ""


class BuildingCrafter(Protocol):
    building: HomeBuilding

    def idle(self) -> bool: ...

    def enqueue(
        self,
        job: PlannedJob,
        *,
        before_start: Callable[[int], None] | None = None,
    ) -> EnqueueResult: ...


class OrdinaryCrafter:
    """Adapter for standard production buildings (one batch per queue slot)."""

    def __init__(self, workshop: Workshop):
        self.workshop = workshop
        self.building = workshop.building

    def idle(self) -> bool:
        return self.workshop.idle()

    def particle_stock(self, recipe, required: int) -> int:
        return self.workshop.particle_stock(recipe, required)

    def enqueue(
        self,
        job: PlannedJob,
        *,
        before_start: Callable[[int], None] | None = None,
    ) -> EnqueueResult:
        batch = Batch(job.target, job.quantity, job.inputs)
        try:
            running = self.workshop.enqueue(
                batch,
                before_start=before_start,
                auto_substitute=job.direct_run,
            )
        except InsufficientMaterials as exc:
            return EnqueueResult(EnqueueStatus.INSUFFICIENT_MATERIALS, detail=str(exc))
        except RecipeNotFoundError as exc:
            return EnqueueResult(EnqueueStatus.RECIPE_NOT_FOUND, detail=str(exc))
        except BatchUnconfirmed as exc:
            return EnqueueResult(EnqueueStatus.BATCH_UNCONFIRMED, detail=str(exc))
        if running is None:
            return EnqueueResult(EnqueueStatus.QUEUE_FULL)
        count = running.batch.quantity
        return EnqueueResult(
            EnqueueStatus.ENQUEUED,
            quantity=count,
            slot=running.slot,
            eta_seconds=job.seconds_per_unit * count,
        )


class ForgeCrafter:
    """Adapter for HomeBuilding.FORGE (one piece per queue slot, no inventory policy)."""

    def __init__(self, panel: ForgePanel):
        self.panel = panel
        self.building = panel.building

    def idle(self) -> bool:
        return self.panel.idle()

    def enqueue(
        self,
        job: PlannedJob,
        *,
        before_start: Callable[[int], None] | None = None,
    ) -> EnqueueResult:
        recipe = FORGING_RECIPES_BY_ID[job.recipe_id]
        frame, free_slots, _baskets = self.panel.read_queue("forge queue")
        if free_slots <= 0:
            return EnqueueResult(EnqueueStatus.QUEUE_FULL)
        try:
            frame = self.panel.open_recipe(frame, recipe)
            planned_items = {k for k, _ in job.inputs}
            locked_slots = planned_slot_targets(recipe, planned_items)
            if planned_items:
                frame = self.panel.select_planned_materials(frame, recipe, planned_items)
            frame = self.panel.ensure_materials(frame, recipe, locked_slots=locked_slots)
            actual = self.panel.start_batch(
                frame,
                recipe,
                min(job.quantity, free_slots),
                free_slots,
                before_start=before_start,
                planned_slots=locked_slots,
            )
        except InsufficientMaterials as exc:
            return EnqueueResult(EnqueueStatus.INSUFFICIENT_MATERIALS, detail=str(exc))
        except ForgeRecipeLockedError as exc:
            return EnqueueResult(EnqueueStatus.RECIPE_LOCKED, detail=str(exc))
        except RecipeNotFoundError as exc:
            return EnqueueResult(EnqueueStatus.RECIPE_NOT_FOUND, detail=str(exc))
        except ForgeTargetingOccupiedError as exc:
            return EnqueueResult(EnqueueStatus.TARGETING_SLOT_OCCUPIED, detail=str(exc))
        except BatchUnconfirmed as exc:
            return EnqueueResult(EnqueueStatus.BATCH_UNCONFIRMED, detail=str(exc))
        self.panel.task.log_info(f"Queued {self.building.value}: {recipe.name} × {actual}")
        return EnqueueResult(
            EnqueueStatus.ENQUEUED,
            quantity=actual,
            slot=QUEUE_CAPACITY - free_slots,
            eta_seconds=recipe.seconds * actual,
        )


def crafter_for(nav: BuildingNavigator, building: HomeBuilding) -> BuildingCrafter:
    if building == HomeBuilding.FORGE:
        return ForgeCrafter(ForgePanel(nav))
    return OrdinaryCrafter(Workshop(ProductionPanel(nav, building)))


class BuildingSession:
    """Manage one building-management visit: indexing, opening/closing crafter panels, and leaving to home."""

    def __init__(self, nav: BuildingNavigator):
        self.nav = nav
        self.locations: dict[HomeBuilding, list[tuple[int, Box]]] = {}
        self.page = 0
        self.current: BuildingCrafter | None = None

    @classmethod
    def for_task(cls, task: BaseGameTask) -> "BuildingSession":
        return cls(BuildingNavigator(task))

    def has_building(self, building: HomeBuilding) -> bool:
        return bool(self.locations.get(building))

    def available_buildings(self) -> set[HomeBuilding]:
        return {b for b, locs in self.locations.items() if locs}

    def index_buildings(
        self,
        buildings: Collection[HomeBuilding],
        *,
        exhaustive: bool = False,
        ready: Callable[[Mapping[HomeBuilding, list[tuple[int, Box]]]], bool] | None = None,
    ) -> Counter[HomeBuilding]:
        self.locations.clear()
        self.page = 0
        if not buildings:
            return Counter()
        index = self.nav.index_buildings(buildings, exhaustive=exhaustive, ready=ready)
        self.locations = {b: list(locs) for b, locs in index.locations.items() if locs}
        self.page = index.page
        return index.visible

    def close(self) -> None:
        if self.current is not None:
            self.nav.close()
            self.current = None

    def open(
        self,
        building: HomeBuilding,
        *,
        location: tuple[int, Box] | None = None,
    ) -> BuildingCrafter:
        if location is None and self.current is not None and self.current.building == building:
            return self.current
        self.close()
        page, target = location if location is not None else self.locations[building][0]
        self.nav.seek(self.page, page)
        self.page = page
        self.nav.open(building, target)
        self.current = crafter_for(self.nav, building)
        return self.current

    def read_kiln_particles(self, recipe: HomeRecipe, required: int) -> int:
        """Open the indexed Elemental Kiln and read live particle stock for ``recipe``."""
        if not self.has_building(HomeBuilding.ELEMENTAL_KILN):
            return 0
        worker = self.open(HomeBuilding.ELEMENTAL_KILN)
        if not isinstance(worker, OrdinaryCrafter):
            raise TypeError(f"Expected OrdinaryCrafter for elemental kiln, got {type(worker).__name__}")
        return worker.particle_stock(recipe, required)

    def advance_instance(self, building: HomeBuilding) -> bool:
        """Close the active panel and move to the next indexed copy of the same building if available."""
        locs = self.locations.get(building)
        if not locs or len(locs) <= 1:
            return False
        self.close()
        locs.pop(0)
        return True

    def all_idle(self, required: Mapping[HomeBuilding, int]) -> bool:
        """Exhaustively index required buildings and return True iff counts hold and every instance is idle."""
        if not required:
            return True
        visible = self.index_buildings(set(required), exhaustive=True)
        try:
            if any(visible[b] < count for b, count in required.items()):
                return False
            for building, locs in self.locations.items():
                if any(not self.open(building, location=loc).idle() for loc in locs):
                    return False
            return True
        finally:
            self.finish_visit()

    def finish_visit(self) -> None:
        try:
            self.close()
            self.nav.leave_to_home()
        finally:
            self.locations.clear()
            self.page = 0
