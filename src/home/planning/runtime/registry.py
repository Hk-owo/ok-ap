"""Planner-facing action contracts. No game controls or implicit registrations."""

from collections.abc import Callable

from .models import Action, ActionResult

ActionHandler = Callable[[Action], ActionResult]

HOME_COLLECT = ("home", "collect")
PRODUCTION_COLLECT = ("production", "collect")
FARM_COLLECT = ("farm", "collect")
FARM_ADD_SEEDS = ("farm", "add_seeds")
RANCH_COLLECT = ("ranch", "collect")
HATCH_COLLECT = ("hatch", "collect")
HATCH_INCUBATE = ("hatch", "incubate")


class ActionRegistry:
    """Pass an instance as the engine execute argument. Keys match exactly."""

    def __init__(self):
        self._handlers: dict[tuple[str, str], ActionHandler] = {}

    def register(self, module: str, behavior: str, handler: ActionHandler) -> None:
        if not all(isinstance(part, str) and part.strip() == part and part for part in (module, behavior)):
            raise ValueError("module and behavior must be non-empty names")
        if not callable(handler):
            raise TypeError("expected an action handler")
        key = module, behavior
        if key in self._handlers:
            raise ValueError(f"duplicate home action: {module}.{behavior}")
        self._handlers[key] = handler

    def resolve(self, action: Action) -> ActionHandler:
        handler = self._handlers.get((action.module, action.behavior))
        if handler is None:
            raise ValueError(f"unregistered home action: {action.module}.{action.behavior}")
        return handler

    def __call__(self, action: Action) -> ActionResult:
        if action.blocked:
            raise ValueError("blocked action requires a fresh plan")
        return self.resolve(action)(action)
