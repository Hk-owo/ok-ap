"""轻量 GTPyhop 风格 HTN 任务分解器与声明式交接转换表。

借鉴 GTPyhop 的核心思想：
1. TaskMethod：同一角色/阶段声明有序候选方法，按前置条件自上而下匹配，不满足自动回退到下一个候选方法；
2. run_lazy_lookahead：当动作序列执行完毕、被抢占打断或外部状态偏移时，从最新真实状态重新调用 HTNPlanner 展开计划；
3. TransitionSpec：将多阶段交接（含完整铺场/残缺降级双档）收口为紧凑声明表，由编译器统一生成 AxisRule。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .actions import ActionStep
from .rules import AxisRule

if TYPE_CHECKING:
    from src.char.base_char import BaseChar
    from src.char.behavior import BaseBehavior

    from .axes.base import TeamAxis


@dataclass(frozen=True)
class TaskMethod:
    """单个 HTN 候选分解方法：命中 actor 且 condition 成立时展开 plan。"""

    name: str
    actor: str | tuple[str, ...]
    plan: Callable[[BaseChar, BaseBehavior], Sequence[ActionStep] | None]
    condition: Callable[[BaseChar, BaseBehavior], bool] | None = None
    priority: int = 0

    def matches_actor(self, char_name: str) -> bool:
        if self.actor == "*":
            return True
        if isinstance(self.actor, str):
            return self.actor == char_name
        return char_name in self.actor


@dataclass(frozen=True)
class TransitionSpec:
    """声明式阶段交接条目：统一描述单档交接与完整/残缺双档爆发交接。"""

    name: str
    event: str | tuple[str, ...]
    source: str
    target: str
    phase: str = ""
    priority: int = 40
    unbroken: bool = False
    when: Callable[[], bool] | None = None
    post_action: Callable[[BaseChar], object] | None = None
    consume: tuple[str, ...] | None = None
    extra_consume: tuple[str, ...] = ()
    record_dps_end: bool = False
    # 双档爆发交接字段（setup_events 非空时编译为完整/残缺双规则）
    setup_events: tuple[str, ...] = ()
    within: float = 12.0
    partial_name: str = ""
    partial_phase: str = ""
    partial_priority: int = 40


class HTNPlanner:
    """有序候选 Method 解析器（GTPyhop seek_plan 的零回溯开销实时化版本）。"""

    @staticmethod
    def resolve_plan(
        current: BaseChar,
        behavior: BaseBehavior,
        methods: Sequence[TaskMethod],
        *,
        tracer: Callable[[dict[str, Any]], None] | None = None,
    ) -> Sequence[ActionStep] | None:
        ordered = sorted(methods, key=lambda m: -m.priority)
        for method in ordered:
            if not method.matches_actor(current.char_name):
                continue
            if method.condition is not None and not method.condition(current, behavior):
                if tracer is not None:
                    tracer(
                        {"kind": "htn_reject", "method": method.name, "char": current.char_name, "reason": "condition"}
                    )
                continue
            steps = method.plan(current, behavior)
            if steps is not None:
                if tracer is not None:
                    tracer(
                        {"kind": "htn_select", "method": method.name, "char": current.char_name, "steps": len(steps)}
                    )
                return steps
        return None


def compile_transitions(
    axis: TeamAxis,
    specs: Sequence[TransitionSpec],
    *,
    consume_fn: Callable[[str, BaseBehavior, BaseBehavior, str], tuple[str, ...]] | None = None,
) -> tuple[AxisRule, ...]:
    """将声明式 TransitionSpec 序列编译为标准 AxisRule 元组。"""
    rules: list[AxisRule] = []
    for spec in specs:
        src = axis._member(spec.source)
        dst = axis._member(spec.target)
        consume = spec.consume
        if consume is None and consume_fn is not None and isinstance(spec.event, str):
            consume = consume_fn(spec.event, src, dst, spec.phase)

        if spec.setup_events:
            assert isinstance(spec.event, str)
            rules.extend(
                axis._burst_handoffs(
                    spec.name,
                    spec.partial_name or f"{spec.name}_partial",
                    spec.event,
                    src,
                    dst,
                    setup_events=spec.setup_events,
                    within=spec.within,
                    full_phase=spec.phase,
                    partial_phase=spec.partial_phase,
                    full_priority=spec.priority,
                    partial_priority=spec.partial_priority,
                    full_when=spec.when,
                    consume=consume,
                    extra_consume=spec.extra_consume,
                )
            )
        else:
            rules.append(
                axis._handoff(
                    spec.name,
                    spec.event,
                    src,
                    dst,
                    phase=spec.phase,
                    priority=spec.priority,
                    unbroken=spec.unbroken,
                    when=spec.when,
                    post_action=spec.post_action,
                    consume=consume,
                    extra_consume=spec.extra_consume,
                    record_dps_end=spec.record_dps_end,
                )
            )
    return tuple(rules)
