"""A single engine owns dispatch. Other threads may submit registered business actions."""

from collections import deque
from concurrent.futures import Future
from threading import Lock

from .models import Action, ActionResult
from .registry import HATCH_COLLECT, PRODUCTION_COLLECT, RANCH_COLLECT

MANUAL_ACTIONS = (PRODUCTION_COLLECT, RANCH_COLLECT, HATCH_COLLECT)


class ActionRequests:
    """One FIFO per run. Repeated clicks share a receipt until the action finishes."""

    def __init__(self, allowed):
        self._allowed = frozenset(allowed)
        self._lock = Lock()
        self._pending = deque()
        self._active = {}
        self._closed = False

    def submit(self, module: str, behavior: str) -> Future[ActionResult]:
        key = module, behavior
        if key not in self._allowed or behavior in ("produce", "submit"):
            raise ValueError(f"unsupported manual request: {module}.{behavior}")
        with self._lock:
            if self._closed:
                raise RuntimeError("request queue closed")
            existing = self._active.get(key)
            if existing is not None and not existing.done():
                return existing
            if existing is not None:
                kept = deque()
                for action, pending in self._pending:
                    if pending.cancelled():
                        pending.set_running_or_notify_cancel()
                    elif not pending.done():
                        kept.append((action, pending))
                self._pending = kept
            future = Future()
            self._active[key] = future
            self._pending.append((Action(module, behavior), future))
            return future

    def pending(self) -> bool:
        with self._lock:
            return any(not future.cancelled() for _, future in self._pending)

    def take(self):
        with self._lock:
            while self._pending:
                action, future = self._pending.popleft()
                if future.set_running_or_notify_cancel():
                    return action, future
        return None

    def close(self):
        with self._lock:
            self._closed = True
            pending, self._pending = self._pending, deque()
        for _, future in pending:
            if future.cancel():
                future.set_running_or_notify_cancel()
