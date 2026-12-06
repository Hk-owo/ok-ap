from __future__ import annotations

from typing import TYPE_CHECKING

from src.char.base_char import BaseChar, PerformResult, SwitchPriority
from src.combat.base_scheduler import BaseScheduler
from src.combat.combat_events import AxisRule
from src.combat.team_axis import TeamAxis, resolve_team_axes

if TYPE_CHECKING:
    from src.combat.combat import Combat


class EventDrivenScheduler(BaseScheduler):
    """事件驱动的默认调度器：优先响应首领破盾与角色/外部轴规则，无命中时回退轮换。"""

    def __init__(self, combat: Combat) -> None:
        super().__init__(combat)
        self._opening = True
        self._last_break_press = -float("inf")
        self._rules_loaded = False
        self._axis_rules: list[AxisRule] = []
        self._team_axes: list[TeamAxis] = []
        self._stay_index: int | None = None

    def reload_axis_rules(self) -> list[AxisRule]:
        """收集队员默认轴规则、命中队伍轴规则并合并 META['axis_rules'] 覆写，按优先级降序排列。"""
        merged: list[AxisRule] = []
        named_positions: dict[str, int] = {}

        def add_rule(rule: AxisRule) -> None:
            if rule.name and rule.name in named_positions:
                merged[named_positions[rule.name]] = rule
                return
            if rule.name:
                named_positions[rule.name] = len(merged)
            merged.append(rule)

        self._team_axes = resolve_team_axes(self.combat)

        # 队伍禁用项在角色默认规则之后生效，避免槽位顺序影响覆盖。
        char_rules = [rule for char in self.combat.chars for rule in char.get_axis_rules()]
        for rule in sorted(char_rules, key=lambda rule: not rule.enabled):
            add_rule(rule)
        team_rules = [rule for axis in self._team_axes for rule in axis.get_axis_rules()]
        for rule in sorted(team_rules, key=lambda rule: not rule.enabled):
            add_rule(rule)
        for rule in self.combat.meta.get("axis_rules", ()):
            add_rule(rule)

        self._axis_rules = sorted((rule for rule in merged if rule.enabled), key=lambda rule: -rule.priority)
        self._rules_loaded = True
        return self._axis_rules

    def _ensure_rules_loaded(self) -> None:
        if not self._rules_loaded:
            self.reload_axis_rules()

    def process_events(self) -> bool:
        """消费事件队列，匹配激活的轴规则。切人仅登记挂起请求，不在此处重入。"""
        self._ensure_rules_loaded()
        events = self.combat.state.events.drain()
        if not events:
            return False
        consumed = False
        invalidated_sources: set[int] = set()
        for event in events:
            if not self.combat.state.active:
                break
            if event.source_index is not None and event.source_index in invalidated_sources:
                continue
            for rule in self._axis_rules:
                if not self.combat.state.active:
                    break
                if event.source_index is not None and event.source_index in invalidated_sources:
                    break
                if rule.event not in ("*", event.name):
                    continue
                if rule.source_index is not None and rule.source_index != event.source_index:
                    continue
                if rule.condition is not None and not rule.condition(self.combat, event):
                    continue
                if rule.action is not None:
                    before_index = self.combat.state.current_index
                    if rule.action(self.combat, event):
                        consumed = True
                    if self.combat.state.current_index != before_index and before_index is not None:
                        invalidated_sources.add(before_index)
                    if not self.combat.state.active:
                        break
                    if event.source_index is not None and event.source_index in invalidated_sources:
                        break
                if rule.stay and event.source_index == self.combat.state.current_index:
                    self._stay_index = event.source_index
                if rule.switch:
                    current = self.combat.get_current_char()
                    if current is not None and self._resolve_switch_target(current, rule.target) is not None:
                        self.combat.request_preempt(
                            rule.target,
                            reason=f"event:{event.name}",
                            post_action=rule.post_action,
                            priority=rule.priority,
                            rule_name=rule.name,
                        )
        return consumed

    def _on_frame(self) -> bool:
        if self.try_break_shield():
            return True
        return self.process_events()

    def run(self) -> None:
        self._ensure_rules_loaded()
        previous = self.combat.frame_action
        self.combat.frame_action = self._on_frame
        try:
            for _ in self.combat.frames():
                self.step()
        finally:
            self.combat.frame_action = previous

    def try_break_shield(self) -> bool:
        if not self.combat.state.boss.can_break_shield:
            return False
        # 按键后提示会短暂保留；若第一次输入被技能动作挡住，仍可在窗口内重试。
        now = self.combat.task.active_time()
        if now - self._last_break_press >= 0.35:
            self._last_break_press = now
            self.combat.task.send_key("f")
        return True

    def _resolve_switch_target(
        self,
        current: BaseChar,
        spec: type[BaseChar] | str | BaseChar | None,
    ) -> BaseChar | None:
        if spec is None:
            return self.choose_switch_target(current)
        if isinstance(spec, BaseChar):
            resolved = spec if any(ally is spec for ally in self.combat.chars) else None
        else:
            resolved = self.combat.has_char(spec)
        return resolved if resolved is not None and resolved is not current and resolved.can_take_turn() else None

    def step(self) -> None:
        self._ensure_rules_loaded()
        combat = self.combat
        current = combat.get_current_char()
        if current is None:
            self._stay_index = None
            combat.raise_not_in_combat("cannot find current char")
        if self._stay_index != current.index:
            self._stay_index = None
        if self._opening:
            self._opening = False
            opener = self.choose_opener(current)
            if opener is not current:
                self._stay_index = None
                combat.switch_to(opener)
                return
        self.process_events()
        if not combat.state.active or combat.get_current_char() is not current:
            self._stay_index = None
            return
        if (preempt := combat.consume_preempt()) is not None:
            target = self._resolve_switch_target(current, preempt.target)
            if target is not None:
                self._stay_index = None
                combat.switch_to(target, post_action=preempt.post_action, abort_on_unexpected_switch=True)
                return
        self._ensure_rules_loaded()
        team_actions = [action for axis in self._team_axes if (action := axis.action_for(current)) is not None]
        result = current.perform(team_actions[0]) if len(team_actions) == 1 else current.perform()
        if not combat.state.active or combat.get_current_char() is not current:
            self._stay_index = None
            return
        self.process_events()
        if not combat.state.active or combat.get_current_char() is not current:
            self._stay_index = None
            return
        stay = self._stay_index == current.index
        self._stay_index = None
        if (preempt := combat.consume_preempt()) is not None:
            target = self._resolve_switch_target(current, preempt.target)
            if target is not None:
                combat.switch_to(target, post_action=preempt.post_action, abort_on_unexpected_switch=True)
                return
        if result is PerformResult.RETRY or stay:
            # 显式切轴请求仍优先。只跳过当前回合的默认轮换。
            return
        target = self.choose_switch_target(current)
        if target is None:
            combat.sleep(0.1)
        else:
            combat.switch_to(target)

    def choose_opener(self, current: BaseChar) -> BaseChar:
        """只在本场第一次行动前选首发；固定配队可直接返回 require_char() 的结果。"""
        self._ensure_rules_loaded()
        openers = {opener.index: opener for axis in self._team_axes
                   if (opener := axis.choose_opener()) is not None}
        if len(openers) == 1:
            return next(iter(openers.values()))
        if current.defer_opening:
            target = self.choose_switch_target(current)
            if target is not None and not target.defer_opening:
                return target
        return current

    def choose_switch_target(self, current: BaseChar) -> BaseChar | None:
        """沿原有职业轮换顺序，跳过技能仍在冷却的队员。"""
        from src.char.roles import RoleAmplify

        candidates = []
        for char in self.combat.chars:
            priority = char.get_switch_priority(current_char=current)
            if char is current or not char.can_take_turn() or priority <= SwitchPriority.NO:
                continue
            if char.defer_opening and not self.combat.allies_acted_since(char, char.last_perform_end):
                defer_tier = 2
            elif (
                isinstance(char, RoleAmplify)
                and not self.combat.allies_acted_since(
                    char,
                    char.last_perform_end,
                    predicate=lambda ally: not ally.defer_opening and not isinstance(ally, RoleAmplify),
                )
            ):
                defer_tier = 1
            else:
                defer_tier = 0
            rank = (-priority, defer_tier, self.combat.on_switch_cooldown(char), char.last_switch_in_time, char.index)
            candidates.append((rank, char))
        pending_opening_group: tuple[int, int] | None = None
        for (neg_priority, tier, _, _, _), char in sorted(candidates, key=lambda candidate: candidate[0]):
            if pending_opening_group is not None and (neg_priority, tier) > pending_opening_group:
                break
            if not char.should_defer_skill_turn():
                return char
            if char.last_perform_end < 0:
                # 首轮铺场还没完成，先在同一优先级和阶段找能接棒的队员。
                pending_opening_group = (neg_priority, tier)
        return None
