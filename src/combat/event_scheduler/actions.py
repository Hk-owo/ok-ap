"""微动作定义、GAS 能力生命周期执行器（AbilityRunner）与动作构造器。"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum, StrEnum
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from src.combat.combat_events import FlashDefensePreempted, InterruptKind, PreemptBlockedError

from .tags import TagContainer, TagQuery, any_tag_matches

if TYPE_CHECKING:
    import numpy as np

    from src.char.base_char import BaseChar
    from src.combat.combat import Combat

    from .chars.base import BaseBehavior


class PerformResult(Enum):
    COMPLETE = "complete"
    RETRY = "retry"


class AbilityOutcome(StrEnum):
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    BLOCKED = "blocked"


@dataclass(frozen=True)
class AbilityExecution:
    outcome: AbilityOutcome
    result: PerformResult
    reason: str = ""


@dataclass(frozen=True)
class ActionStep:
    """调度器微动作队列中的单个原子能力步（支持 GAS 层级标签门控与 RAII 持有标签）。"""

    kind: str
    name: str = ""
    key: str = ""
    count: int = 1
    duration: float = 0.0
    interval: float | None = None
    down_time: float | None = None
    settle: float = 0.0
    stop_when: Callable[[Any], bool] | None = None
    target: BaseChar | type[BaseChar] | str | None = None
    op: str = ""
    params: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    fn: Callable[[Combat, Any], PerformResult | bool | None] | None = None
    uninterruptible: bool = False
    interrupt_block: InterruptKind | None = None
    condition: Callable[[Combat, Any], bool] | None = None
    on_done_event: str = ""
    on_fail: str = "retry"  # "retry" | "skip" | "clear"
    tags: frozenset[str] = frozenset()
    owned_tags: tuple[str, ...] = ()
    required_tags: tuple[str, ...] = ()
    blocked_tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.params, MappingProxyType):
            object.__setattr__(self, "params", MappingProxyType(dict(self.params)))
        if not isinstance(self.tags, frozenset):
            object.__setattr__(self, "tags", frozenset(self.tags))

    def has_tag(self, prefix: str) -> bool:
        return any_tag_matches(self.tags, prefix)


class AbilityRunner:
    """GAS 风格统一能力执行器（CanActivate -> Commit -> Execute -> End）。"""

    def __init__(self, combat: Combat, tags: TagContainer) -> None:
        self.combat = combat
        self.tags = tags

    def can_activate(self, step: ActionStep, behavior: BaseBehavior) -> bool:
        if (step.required_tags or step.blocked_tags) and not self.tags.matches(
            TagQuery(require_all=step.required_tags, block_any=step.blocked_tags)
        ):
            return False
        return step.condition is None or bool(step.condition(self.combat, behavior))

    def execute_step(
        self,
        current: BaseChar,
        behavior: BaseBehavior,
        step: ActionStep,
        *,
        frame: np.ndarray | None,
        still_current: Callable[[], bool],
        execute_switch: Callable[[ActionStep], PerformResult],
        tracer: Callable[[dict[str, Any]], None] | None = None,
    ) -> AbilityExecution:
        combat = self.combat

        def _invoke() -> PerformResult:
            with self.tags.scoped(*step.owned_tags):
                if step.kind == "switch":
                    return execute_switch(step)
                with behavior.use_step_frame(frame):
                    return behavior.execute_step(step, still_current=still_current)

        try:
            if combat.flash_monitor is None:
                res = _invoke()
            else:
                with combat.preempt_perform_on_flash() as preempted:
                    res = _invoke()
                if preempted.is_set():
                    out = AbilityExecution(AbilityOutcome.CANCELLED, PerformResult.RETRY, "flash_preempt")
                    if tracer is not None:
                        tracer(
                            {
                                "kind": "ability_end",
                                "step": step.name,
                                "outcome": out.outcome.value,
                                "reason": out.reason,
                            }
                        )
                    return out
        except FlashDefensePreempted:
            out = AbilityExecution(AbilityOutcome.CANCELLED, PerformResult.RETRY, "flash_preempt")
        except PreemptBlockedError:
            out = AbilityExecution(AbilityOutcome.BLOCKED, PerformResult.RETRY, "switch_blocked")
        else:
            if not combat.state.active or (step.kind != "switch" and combat.get_current_char() is not current):
                out = AbilityExecution(AbilityOutcome.CANCELLED, PerformResult.RETRY, "state_changed")
            elif res is PerformResult.RETRY:
                out = AbilityExecution(AbilityOutcome.FAILED, PerformResult.RETRY, "step_retry")
            else:
                out = AbilityExecution(AbilityOutcome.COMPLETED, PerformResult.COMPLETE)

        if tracer is not None:
            tracer({"kind": "ability_end", "step": step.name, "outcome": out.outcome.value, "reason": out.reason})
        return out

    def execute_legacy_perform(
        self,
        current: BaseChar,
        behavior: BaseBehavior,
        action: Callable[[], PerformResult | None] | None,
    ) -> AbilityExecution:
        combat = self.combat
        try:
            if combat.flash_monitor is None:
                res = behavior.perform(action)
            else:
                with combat.preempt_perform_on_flash() as preempted:
                    res = behavior.perform(action)
                if preempted.is_set():
                    return AbilityExecution(AbilityOutcome.CANCELLED, PerformResult.RETRY, "flash_preempt")
        except FlashDefensePreempted:
            return AbilityExecution(AbilityOutcome.CANCELLED, PerformResult.RETRY, "flash_preempt")
        if not combat.state.active or combat.get_current_char() is not current:
            return AbilityExecution(AbilityOutcome.CANCELLED, PerformResult.RETRY, "state_changed")
        if res is PerformResult.RETRY:
            return AbilityExecution(AbilityOutcome.FAILED, PerformResult.RETRY, "perform_retry")
        return AbilityExecution(AbilityOutcome.COMPLETED, PerformResult.COMPLETE)


def act_normal(
    count: int = 1,
    *,
    interval: float | None = None,
    down_time: float | None = None,
    uninterruptible: bool = False,
    interrupt_block: InterruptKind | None = None,
    condition: Callable[[Combat, Any], bool] | None = None,
    on_done_event: str = "",
    on_fail: str = "retry",
    name: str = "",
    tags: Iterable[str] = (),
) -> ActionStep:
    return ActionStep(
        "normal",
        name or f"normal:{count}",
        count=count,
        interval=interval,
        down_time=down_time,
        uninterruptible=uninterruptible,
        interrupt_block=interrupt_block,
        condition=condition,
        on_done_event=on_done_event,
        on_fail=on_fail,
        tags=frozenset(tags),
    )


def act_hold(
    duration: float,
    *,
    settle: float = 0.0,
    stop_when: Callable[[Any], bool] | None = None,
    uninterruptible: bool = False,
    interrupt_block: InterruptKind | None = None,
    condition: Callable[[Combat, Any], bool] | None = None,
    on_done_event: str = "",
    on_fail: str = "retry",
    name: str = "",
    tags: Iterable[str] = (),
) -> ActionStep:
    return ActionStep(
        "hold",
        name or f"hold:{duration}",
        duration=duration,
        settle=settle,
        stop_when=stop_when,
        uninterruptible=uninterruptible,
        interrupt_block=interrupt_block,
        condition=condition,
        on_done_event=on_done_event,
        on_fail=on_fail,
        tags=frozenset(tags),
    )


def act_skill(
    key: str,
    *,
    uninterruptible: bool = False,
    interrupt_block: InterruptKind | None = None,
    condition: Callable[[Combat, Any], bool] | None = None,
    on_done_event: str = "",
    on_fail: str = "retry",
    name: str = "",
    tags: Iterable[str] = (),
) -> ActionStep:
    return ActionStep(
        "skill",
        name or f"skill:{key}",
        key=key,
        uninterruptible=uninterruptible,
        interrupt_block=interrupt_block,
        condition=condition,
        on_done_event=on_done_event,
        on_fail=on_fail,
        tags=frozenset(tags),
    )


def act_skill_once(
    key: str,
    *,
    settle: float = 0.35,
    uninterruptible: bool = False,
    interrupt_block: InterruptKind | None = None,
    condition: Callable[[Combat, Any], bool] | None = None,
    on_done_event: str = "",
    on_fail: str = "retry",
    name: str = "",
    tags: Iterable[str] = (),
) -> ActionStep:
    return ActionStep(
        "skill_once",
        name or f"skill_once:{key}",
        key=key,
        settle=settle,
        uninterruptible=uninterruptible,
        interrupt_block=interrupt_block,
        condition=condition,
        on_done_event=on_done_event,
        on_fail=on_fail,
        tags=frozenset(tags),
    )


def _simple_action(kind: str):
    def make_step(
        *,
        uninterruptible: bool = False,
        interrupt_block: InterruptKind | None = None,
        condition: Callable[[Combat, Any], bool] | None = None,
        on_done_event: str = "",
        on_fail: str = "skip",
        name: str = kind,
        tags: Iterable[str] = (),
    ) -> ActionStep:
        return ActionStep(
            kind,
            name,
            uninterruptible=uninterruptible,
            interrupt_block=interrupt_block,
            condition=condition,
            on_done_event=on_done_event,
            on_fail=on_fail,
            tags=frozenset(tags),
        )

    make_step.__name__ = make_step.__qualname__ = f"act_{kind}"
    return make_step


act_dodge = _simple_action("dodge")
act_jump = _simple_action("jump")
act_block = _simple_action("block")


def act_sleep(
    duration: float,
    *,
    condition: Callable[[Combat, Any], bool] | None = None,
    on_done_event: str = "",
    name: str = "",
    tags: Iterable[str] = (),
) -> ActionStep:
    return ActionStep(
        "sleep",
        name or f"sleep:{duration}",
        duration=duration,
        condition=condition,
        on_done_event=on_done_event,
        tags=frozenset(tags),
    )


def act_switch(
    target: BaseChar | type[BaseChar] | str | None = None,
    *,
    condition: Callable[[Combat, Any], bool] | None = None,
    on_done_event: str = "",
    on_fail: str = "skip",
    name: str = "",
    tags: Iterable[str] = (),
) -> ActionStep:
    return ActionStep(
        "switch",
        name or "switch",
        target=target,
        condition=condition,
        on_done_event=on_done_event,
        on_fail=on_fail,
        tags=frozenset(tags),
    )


def act_char(
    op: str,
    *,
    uninterruptible: bool = False,
    interrupt_block: InterruptKind | None = None,
    condition: Callable[[Combat, Any], bool] | None = None,
    on_done_event: str = "",
    on_fail: str = "retry",
    name: str = "",
    tags: Iterable[str] = (),
    **params: object,
) -> ActionStep:
    return ActionStep(
        "char_op",
        name or f"char_op:{op}",
        op=op,
        params=MappingProxyType(params),
        uninterruptible=uninterruptible,
        interrupt_block=interrupt_block,
        condition=condition,
        on_done_event=on_done_event,
        on_fail=on_fail,
        tags=frozenset(tags),
    )


def act_custom(
    fn: Callable[[Combat, Any], PerformResult | bool | None],
    *,
    uninterruptible: bool = False,
    interrupt_block: InterruptKind | None = None,
    condition: Callable[[Combat, Any], bool] | None = None,
    on_done_event: str = "",
    on_fail: str = "retry",
    name: str = "custom",
    tags: Iterable[str] = (),
) -> ActionStep:
    return ActionStep(
        "custom",
        name,
        fn=fn,
        uninterruptible=uninterruptible,
        interrupt_block=interrupt_block,
        condition=condition,
        on_done_event=on_done_event,
        on_fail=on_fail,
        tags=frozenset(tags),
    )
