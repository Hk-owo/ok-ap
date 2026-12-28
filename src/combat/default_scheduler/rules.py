"""声明、合并并分派战斗事件规则。"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .actions import ActionStep
from .tags import TagContainer, TagQuery

if TYPE_CHECKING:
    from src.char.base_char import BaseChar
    from src.combat.combat import Combat
    from src.combat.combat_events import CombatEvent

    from .event_board import EventBoard


@dataclass(frozen=True)
class AxisRule:
    """事件到动作、微队列改写或切轴的声明式规则。"""

    event: str | tuple[str, ...]
    name: str = ""
    source_index: int | None = None
    target: type[BaseChar] | str | BaseChar | None = None
    condition: Callable[[Combat, CombatEvent], bool] | None = None
    action: Callable[[Combat, CombatEvent], bool | None] | None = None
    switch: bool = True
    post_action: Callable[[BaseChar], object] | None = None
    priority: int = 0
    enabled: bool = True
    stay: bool = False
    require_all: tuple[str, ...] = ()
    require_any: tuple[str, ...] = ()
    require_order: tuple[str, ...] = ()
    within: float | None = None
    consume_events: tuple[str, ...] = ()
    steps: tuple[ActionStep, ...] = ()
    step_mode: str = "prepend"  # "prepend" | "replace" | "append"
    revalidate: Callable[[Combat, BaseChar], bool] | None = None
    require_tags: tuple[str, ...] = ()
    block_tags: tuple[str, ...] = ()


def merge_rules(*groups: Iterable[AxisRule]) -> list[AxisRule]:
    merged: list[AxisRule] = []
    named_positions: dict[str, int] = {}

    def add_rule(rule: AxisRule) -> None:
        if rule.name and rule.name in named_positions:
            merged[named_positions[rule.name]] = rule
            return
        if rule.name:
            named_positions[rule.name] = len(merged)
        merged.append(rule)

    for group in groups:
        for rule in group:
            add_rule(rule)
    return sorted((rule for rule in merged if rule.enabled), key=lambda rule: -rule.priority)


def _event_matches_rule(event_name: str, spec: str | tuple[str, ...]) -> bool:
    if isinstance(spec, str):
        return spec in ("*", event_name)
    return "*" in spec or event_name in spec


def board_matches_rule(board: EventBoard, rule: AxisRule, now: float) -> bool:
    if rule.require_all and not board.all_of(rule.require_all, now=now, within=rule.within):
        return False
    if rule.require_any and not board.any_of(rule.require_any, now=now, within=rule.within):
        return False
    return not rule.require_order or board.in_order(rule.require_order, now=now, within=rule.within)


def dispatch_events(
    combat: Combat,
    board: EventBoard,
    rules: Sequence[AxisRule],
    get_epoch: Callable[[], int],
    apply_rule: Callable[[AxisRule, CombatEvent], None],
    *,
    tags: TagContainer | None = None,
    tracer: Callable[[dict[str, object]], None] | None = None,
) -> bool:
    """写入事件板，匹配规则并按顺序应用动作和交接。"""
    events = combat.state.events.drain()
    if not events:
        return False
    consumed = False
    invalidated_sources: set[int] = set()
    replacements: list[tuple[AxisRule, CombatEvent, int | None, int]] = []
    now = combat.state.clock.now
    for event in events:
        if not combat.state.active:
            break
        event_epoch = event.payload.get("_epoch")
        if event_epoch is not None and event_epoch != get_epoch():
            continue
        ttl = event.payload.get("_ttl")
        board.record(event, ttl=ttl if isinstance(ttl, (int, float)) else None)
        if event.source_index is not None and event.source_index in invalidated_sources:
            continue
        for rule in rules:
            if not combat.state.active:
                break
            if event.source_index is not None and event.source_index in invalidated_sources:
                break
            if not _event_matches_rule(event.name, rule.event):
                continue
            if rule.source_index is not None and rule.source_index != event.source_index:
                continue
            replace_queue = not rule.switch and bool(rule.steps) and rule.step_mode == "replace"
            owner = combat.state.current_index
            epoch = get_epoch() if replace_queue else None
            if not board_matches_rule(board, rule, now):
                if tracer is not None:
                    tracer({"kind": "rule_reject", "rule": rule.name, "event": event.name, "reason": "board"})
                continue
            if (
                tags is not None
                and (rule.require_tags or rule.block_tags)
                and not tags.matches(TagQuery(require_all=rule.require_tags, block_any=rule.block_tags))
            ):
                if tracer is not None:
                    tracer({"kind": "rule_reject", "rule": rule.name, "event": event.name, "reason": "tags"})
                continue
            if rule.condition is not None and not rule.condition(combat, event):
                if tracer is not None:
                    tracer({"kind": "rule_reject", "rule": rule.name, "event": event.name, "reason": "condition"})
                continue
            if tracer is not None:
                tracer({"kind": "rule_match", "rule": rule.name, "event": event.name, "switch": rule.switch})
            if epoch is not None:
                replacements.append((rule, event, owner, epoch))
                continue
            if rule.action is not None:
                before_index = combat.state.current_index
                if rule.action(combat, event):
                    consumed = True
                if combat.state.current_index != before_index and before_index is not None:
                    invalidated_sources.add(before_index)
                if not combat.state.active:
                    break
                if event.source_index is not None and event.source_index in invalidated_sources:
                    break
            if rule.consume_events and not rule.switch:
                board.consume(*rule.consume_events)
            apply_rule(rule, event)

    # 同一批事件中的队列替换互斥，只有胜出的规则提交动作和消费事件。
    for rule, event, owner, epoch in sorted(replacements, key=lambda item: -item[0].priority):
        if not combat.state.active:
            break
        if (
            epoch != get_epoch()
            or owner != combat.state.current_index
            or event.source_index in invalidated_sources
            or not board_matches_rule(board, rule, combat.state.clock.now)
        ):
            continue
        if rule.action is not None and rule.action(combat, event):
            consumed = True
        if combat.state.active and owner == combat.state.current_index and epoch == get_epoch():
            if rule.consume_events:
                board.consume(*rule.consume_events)
            apply_rule(rule, event)
        break
    return consumed
