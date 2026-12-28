"""当前站场角色的待执行微动作队列。"""

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .actions import ActionStep


@dataclass(frozen=True)
class QueuedAction:
    step: ActionStep
    event_insertion: int = 0


class ActionQueue:
    def __init__(self) -> None:
        self._steps: deque[QueuedAction] = deque()
        self._owner_index: int | None = None
        self.revision = 0
        self.event_insertion = 0

    def __bool__(self) -> bool:
        return bool(self._steps)

    def clear(self) -> None:
        self._steps.clear()
        self._owner_index = None
        self.revision += 1

    def clear_failed_plan(self, since_event_insertion: int) -> None:
        """放弃旧计划，保留本动作执行期间由事件插入的追击。"""
        interrupts = deque(entry for entry in self._steps if entry.event_insertion > since_event_insertion)
        owner_index = self._owner_index
        self.clear()
        if interrupts:
            self._steps = interrupts
            self._owner_index = owner_index

    def clear_if_other_owner(self, current_index: int) -> None:
        if self._owner_index is not None and self._owner_index != current_index:
            self.clear()

    def enqueue(
        self,
        steps: Sequence[ActionStep],
        mode: str,
        owner_index: int | None,
        current_index: int | None,
        *,
        event_prepend: bool = False,
    ) -> None:
        if mode not in ("append", "prepend", "replace"):
            raise ValueError(f"Unsupported step_mode: {mode!r}")
        if mode == "replace":
            self._steps.clear()
            self.revision += 1
        if owner_index is not None:
            self._owner_index = owner_index
        elif self._owner_index is None:
            self._owner_index = current_index
        if event_prepend and steps:
            self.event_insertion += 1
        insertion = self.event_insertion if event_prepend else 0
        if mode == "prepend":
            self._steps.extendleft(QueuedAction(step, insertion) for step in reversed(steps))
        else:
            self._steps.extend(QueuedAction(step, insertion) for step in steps)

    def next_name(self) -> str:
        return self._steps[0].step.name if self._steps else ""

    def peek_next(self) -> ActionStep | None:
        return self._steps[0].step if self._steps else None

    def has_action(self, name: str) -> bool:
        return any(entry.step.name == name for entry in self._steps)

    def pop_ready(self, is_ready: Callable[[ActionStep], bool]) -> ActionStep | None:
        while self._steps:
            entry = self._steps[0]
            ready = is_ready(entry.step)
            # 条件可能通过取帧回调切轴或插入事件动作。
            if not self._steps or self._steps[0] is not entry:
                return None
            self._steps.popleft()
            if ready:
                return entry.step
        return None
