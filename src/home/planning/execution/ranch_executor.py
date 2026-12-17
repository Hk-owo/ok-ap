"""Ranch domain executor: collect ranch outputs without touching production buildings."""

from ok import TaskDisabledException, WaitFailedException

from src.data.page import PageNotFoundError
from src.home.reading import HomeReadError

from ..runtime.models import Action, ActionResult
from ..runtime.registry import RANCH_COLLECT, ActionRegistry
from .host_bridge import claim_ranch


class RanchExecutor:
    """Register ranch.collect onto ActionRegistry."""

    def __init__(self, task, *, claim=None):
        self.task = task
        self.claim = claim

    def collect(self, action: Action) -> ActionResult:
        if action.blocked:
            raise ValueError("deferred action cannot execute")
        if (action.module, action.behavior) != RANCH_COLLECT:
            raise ValueError(f"unsupported ranch action: {action.module}.{action.behavior}")
        try:
            (self.claim or claim_ranch)(self.task)
        except TaskDisabledException:
            raise
        except (HomeReadError, WaitFailedException, PageNotFoundError) as exc:
            return ActionResult(action.id, "UNKNOWN", reason=str(exc))
        return ActionResult(action.id, "SUCCESS", 1)

    def register(self, registry: ActionRegistry) -> ActionRegistry:
        registry.register(*RANCH_COLLECT, self.collect)
        return registry
