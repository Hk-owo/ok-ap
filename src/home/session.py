"""Short-lived per-task game session aggregating home building and backpack verification controls."""

from src.core.base_game_task import BaseGameTask
from src.home.crafter import BuildingSession
from src.home.verifier import HomeVerifier


class HomeGameSession:
    """Created locally for one task invocation and discarded on exit; never retained on long-lived facades."""

    def __init__(
        self,
        task: BaseGameTask,
        *,
        buildings: BuildingSession | None = None,
        verifier: HomeVerifier | None = None,
    ):
        self.task = task
        self.buildings = BuildingSession.for_task(task) if buildings is None else buildings
        self.verifier = HomeVerifier(task) if verifier is None else verifier
