"""Farm actions using host controls."""

from ok import TaskDisabledException, WaitFailedException

from src.data.page import PageNotFoundError
from src.home.reading import HomeReadError

from ..runtime.models import Action, ActionResult
from ..runtime.registry import FARM_ADD_SEEDS, ActionRegistry


class DailyExecutor:
    def __init__(self, task, *, add_seeds=None):
        self.task = task
        self._add_seeds = add_seeds

    def add_seeds(self, action: Action) -> ActionResult:
        if action.blocked:
            raise ValueError("deferred action cannot execute")
        if (action.module, action.behavior) != FARM_ADD_SEEDS:
            raise ValueError(f"unsupported daily action: {action.module}.{action.behavior}")
        try:
            if self._add_seeds is None:
                return ActionResult(action.id, "FAILED", reason="farm unavailable")
            self._add_seeds(self.task, action.params)
        except TaskDisabledException:
            raise
        except (HomeReadError, WaitFailedException, PageNotFoundError, TimeoutError) as exc:
            return ActionResult(action.id, "UNKNOWN", reason=str(exc))
        return ActionResult(action.id, "SUCCESS", 1)

    def register(self, registry: ActionRegistry) -> ActionRegistry:
        registry.register(*FARM_ADD_SEEDS, self.add_seeds)
        return registry
