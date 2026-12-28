"""显式切人交接状态机（HandoffController）：统一处理交接注册、冷却等待、标签/条件复核与安全切人。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from src.char.base_char import BaseChar
from src.combat.combat_events import CombatEvent, PreemptBlockedError

from .actions import ActionStep
from .rules import AxisRule, board_matches_rule
from .tags import TagContainer, TagQuery

if TYPE_CHECKING:
    from src.combat.combat import Combat

    from .event_board import EventBoard


class HandoffState(StrEnum):
    IDLE = "idle"
    PENDING = "pending"
    WAITING_CD = "waiting_cd"
    SWITCHING = "switching"


@dataclass(frozen=True)
class PendingHandoff:
    rule: AxisRule
    event: CombatEvent
    expires_at: float


class HandoffController:
    """切人交接的唯一事实来源，并支持将全流程事件写入可选 DecisionTracer。"""

    def __init__(
        self,
        combat: Combat,
        board: EventBoard,
        tags: TagContainer,
        *,
        can_accept_target: Callable[[BaseChar], bool] | None = None,
        useful_turn: Callable[[BaseChar], bool] | None = None,
    ) -> None:
        self.combat = combat
        self.board = board
        self.tags = tags
        self.can_accept_target = can_accept_target
        self.useful_turn = useful_turn
        self.pending: dict[tuple[int, str, int | None], PendingHandoff] = {}
        self.requested: PendingHandoff | None = None
        self.state: HandoffState = HandoffState.IDLE
        self.tracer: Callable[[dict[str, Any]], None] | None = None

    @property
    def switch_in_progress(self) -> bool:
        return self.state is HandoffState.SWITCHING

    @property
    def waiting(self) -> bool:
        return self.state is HandoffState.WAITING_CD

    @waiting.setter
    def waiting(self, value: bool) -> None:
        if value:
            self.state = HandoffState.WAITING_CD
        elif self.state is HandoffState.WAITING_CD:
            self.state = HandoffState.PENDING if self.pending else HandoffState.IDLE

    def _trace(self, kind: str, **data: object) -> None:
        if self.tracer is not None:
            self.tracer({"kind": kind, **data})

    def clear(self) -> None:
        if self.requested is not None:
            self.combat.consume_preempt()
        self.requested = None
        self.pending.clear()
        if self.state is not HandoffState.SWITCHING:
            self.state = HandoffState.IDLE

    def register(self, rule: AxisRule, event: CombatEvent) -> None:
        if self.switch_in_progress or not self.combat.state.policy.allow_preempt:
            return
        if rule.target is not None:
            target = rule.target if isinstance(rule.target, BaseChar) else self.combat.has_char(rule.target)
            if target is None or target is self.combat.get_current_char():
                return
        now = self.combat.state.clock.now
        expires_at = now + max(0.0, self.combat.switch_cd) + 0.15
        ttl = event.payload.get("_ttl")
        if isinstance(ttl, (int, float)):
            expires_at = min(expires_at, event.timestamp + ttl)
        key = (id(rule), event.name, event.source_index)
        self.pending.pop(key, None)
        self.pending[key] = PendingHandoff(rule, event, expires_at)
        if self.state is HandoffState.IDLE:
            self.state = HandoffState.PENDING
        self._trace("handoff_register", rule=rule.name, event=event.name)

    def _resolve_target(
        self,
        current: BaseChar,
        handoff: PendingHandoff,
        resolve_char: Callable[[BaseChar, object], BaseChar | None],
    ) -> BaseChar | None:
        rule = handoff.rule
        now = self.combat.state.clock.now
        if now > handoff.expires_at or not board_matches_rule(self.board, rule, now):
            return None
        if (rule.require_tags or rule.block_tags) and not self.tags.matches(
            TagQuery(require_all=rule.require_tags, block_any=rule.block_tags)
        ):
            return None
        if rule.condition is not None and not rule.condition(self.combat, handoff.event):
            return None
        target = resolve_char(current, rule.target)
        if target is None:
            return None
        if self.can_accept_target is not None and not self.can_accept_target(target):
            self._trace("handoff_skip_useless", rule=rule.name, target=target.char_name)
            return None
        if rule.revalidate is None or rule.revalidate(self.combat, target):
            return target
        return None

    def _ranked_candidates(self) -> list[PendingHandoff]:
        """同一事件的普通轮换优先有效回合，保留原候选作为退路。"""
        candidates = sorted(self.pending.values(), key=lambda h: -h.rule.priority)
        if len(candidates) < 2 or self.useful_turn is None or self.combat.state.boss.broken:
            return candidates
        # 只调整普通交接与备选交接，不改变不同事件、破防及强制切人的优先级。
        first = candidates[0]
        if first.rule.priority != 40 or any(
            h.event is not first.event or h.rule.priority not in (35, 40) for h in candidates
        ):
            return candidates
        for index, handoff in enumerate(candidates):
            spec = handoff.rule.target
            if spec is None:
                continue
            target = spec if isinstance(spec, BaseChar) else self.combat.has_char(spec)
            if target is not None and target is not self.combat.get_current_char() and self.useful_turn(target):
                if index:
                    self._trace("handoff_prefer_useful", rule=handoff.rule.name, deferred=first.rule.name)
                    candidates.insert(0, candidates.pop(index))
                break
        return candidates

    def request_best(self, current: BaseChar, resolve_char: Callable[[BaseChar, object], BaseChar | None]) -> None:
        now = self.combat.state.clock.now
        for key in [k for k, h in self.pending.items() if now > h.expires_at]:
            expired = self.pending.pop(key)
            self._trace("handoff_expired", rule=expired.rule.name)
        if self.requested is not None:
            self.combat.consume_preempt()
            self.requested = None
        if not self.pending and self.state is HandoffState.PENDING:
            self.state = HandoffState.IDLE
        for handoff in self._ranked_candidates():
            if self._resolve_target(current, handoff, resolve_char) is None:
                continue
            rule = handoff.rule
            if self.combat.request_preempt(
                rule.target,
                reason=f"event:{handoff.event.name}",
                post_action=rule.post_action,
                priority=rule.priority,
                rule_name=rule.name,
            ):
                self.requested = handoff
            break

    def execute_switch(
        self,
        target: BaseChar,
        *,
        on_switched: Callable[[BaseChar, Sequence[ActionStep], BaseChar], None],
        post_action: Callable[[BaseChar], object] | None = None,
        abort_on_unexpected_switch: bool = False,
        steps: Sequence[ActionStep] = (),
    ) -> BaseChar:
        prev_state = self.state
        self.state = HandoffState.SWITCHING
        try:
            switched = self.combat.switch_to(
                target,
                post_action=post_action,
                abort_on_unexpected_switch=abort_on_unexpected_switch,
            )
        finally:
            self.state = HandoffState.IDLE if prev_state is HandoffState.SWITCHING else prev_state
        on_switched(switched, steps, target)
        self._trace("handoff_switched", target=target.char_name, observed=switched.char_name)
        return switched

    def apply_pending(
        self,
        current: BaseChar,
        resolve_char: Callable[[BaseChar, object], BaseChar | None],
        *,
        on_switched: Callable[[BaseChar, Sequence[ActionStep], BaseChar], None],
        on_before_switch: Callable[[], None],
    ) -> bool:
        preempt = self.combat.consume_preempt()
        handoff = self.requested
        self.requested = None
        if preempt is None:
            return False
        if handoff is not None and preempt.rule_name != handoff.rule.name:
            handoff = None
        target = (
            self._resolve_target(current, handoff, resolve_char)
            if handoff is not None
            else resolve_char(current, preempt.target)
        )
        if target is None:
            self._trace("handoff_rejected", rule=preempt.rule_name)
            return False

        rule = handoff.rule if handoff is not None else None
        on_before_switch()
        now = self.combat.state.clock.now
        entries = {
            name: entry
            for name in (rule.consume_events if rule is not None else ())
            if (entry := self.board.latest(name, now=now)) is not None
        }
        try:
            switched = self.execute_switch(
                target,
                on_switched=on_switched,
                post_action=preempt.post_action,
                abort_on_unexpected_switch=True,
                steps=rule.steps if rule is not None else (),
            )
        except PreemptBlockedError:
            self._trace("handoff_blocked", target=target.char_name)
            return False
        if rule is not None and switched is target:
            self.board.consume_entries(entries)
        return True
