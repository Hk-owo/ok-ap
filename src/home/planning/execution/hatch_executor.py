"""Hatch domain executor: collect completed eggs and optionally incubate new eggs."""

from ok import TaskDisabledException, WaitFailedException

from src.home.hatch import HatchClaimFailed
from src.home.reading import HomeReadError

from ..runtime.models import Action, ActionResult
from ..runtime.registry import HATCH_COLLECT, HATCH_INCUBATE, ActionRegistry


class HatchExecutor:
    """Register hatch.collect and hatch.incubate onto ActionRegistry."""

    def __init__(self, task, *, collector=None, incubator=None):
        self.task = task
        self.collector = collector
        self.incubator = incubator

    def collect(self, action: Action) -> ActionResult:
        if action.blocked:
            raise ValueError("deferred action cannot execute")
        if (action.module, action.behavior) != HATCH_COLLECT:
            raise ValueError(f"unsupported hatch action: {action.module}.{action.behavior}")
        try:
            if self.collector is None:
                from src.home.hatch import HatchCollector

                self.collector = HatchCollector(self.task)
            self.collector.run()
        except TaskDisabledException:
            raise
        except (HatchClaimFailed, WaitFailedException, HomeReadError) as exc:
            return ActionResult(action.id, "UNKNOWN", reason=str(exc))
        return ActionResult(action.id, "SUCCESS", 1)

    def incubate(self, action: Action) -> ActionResult:
        if action.blocked:
            raise ValueError("deferred action cannot execute")
        if (action.module, action.behavior) != HATCH_INCUBATE:
            raise ValueError(f"unsupported hatch action: {action.module}.{action.behavior}")
        include_special = bool(action.params.get("include_special", False))
        try:
            if self.incubator is None:
                from src.home.incubate import HatchIncubator

                self.incubator = HatchIncubator(self.task, include_special=include_special)
            else:
                self.incubator.include_special = include_special
            self.incubator.run()
        except TaskDisabledException:
            raise
        except (HatchClaimFailed, WaitFailedException, HomeReadError) as exc:
            return ActionResult(action.id, "UNKNOWN", reason=str(exc))
        return ActionResult(action.id, "SUCCESS", 1)

    def register(self, registry: ActionRegistry, *, include_incubate: bool = True) -> ActionRegistry:
        registry.register(*HATCH_COLLECT, self.collect)
        if include_incubate:
            registry.register(*HATCH_INCUBATE, self.incubate)
        return registry
