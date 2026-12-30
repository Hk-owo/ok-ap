"""队伍轴接口与统一复用的 GAS 标签/效应交接、动作和兜底规则封装。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from src.char.roles import (
    RoleAmplifyBehavior,
    RoleAssaultBehavior,
    RoleBreakBehavior,
    RoleBurstBehavior,
    RoleEndowBehavior,
)
from src.combat.combat_events import InterruptKind

from ..actions import ActionStep, PerformResult, act_custom, act_hold, act_skill, act_skill_once
from ..effects import EffectPolicy, GameplayEffect
from ..htn import HTNPlanner, TaskMethod, TransitionSpec, compile_transitions
from ..rules import AxisRule
from ..tags import TAG_BOSS_BROKEN

if TYPE_CHECKING:
    from src.char.base_char import BaseChar
    from src.char.behavior import BaseBehavior
    from src.combat.combat import Combat
    from src.combat.combat_events import CombatEvent

_SUPPORT_COOLDOWNS = {"q": 8.0, "e": 16.0, "r": 20.0}


class TeamAxis(ABC):
    """基于当前实机队伍组合激活的队伍轴策略。"""

    core_character: str
    # 通用轮换中需要保留角色专属连招的队友。其余队友按职业执行。
    custom_allies: tuple[str, ...] = ()
    axis_id: str = ""
    display_name: str = ""
    priority: int = 0
    team_signature: tuple[str, ...] = ()

    def __init__(self, combat: Combat, behaviors: dict[int, BaseBehavior]) -> None:
        self.combat = combat
        self.behaviors = behaviors
        self._phase: str = ""
        core_char = combat.has_char(self.core_character)
        self._core: BaseBehavior | None = behaviors.get(core_char.index) if core_char is not None else None

    @classmethod
    def effective_id(cls) -> str:
        return cls.axis_id or cls.__name__

    @classmethod
    def source_name(cls) -> str:
        return f"{cls.__module__.rsplit('.', 1)[-1]}.py"

    @classmethod
    def label(cls) -> str:
        return f"{cls.effective_id()} ({cls.source_name()})"

    @classmethod
    @abstractmethod
    def matches(cls, combat: Combat, behaviors: dict[int, BaseBehavior]) -> bool:
        """当前队伍是否匹配该队伍轴。"""

    def choose_opener(self) -> BaseChar | None:
        return None

    def get_htn_methods(self) -> Sequence[TaskMethod]:
        return ()

    def plan_for(self, current: BaseChar) -> Sequence[ActionStep] | None:
        methods = self.get_htn_methods()
        if not methods:
            return None
        behavior = self.behaviors.get(current.index)
        if behavior is None:
            return None
        tracer = getattr(self.combat.scheduler, "trace_sink", None)
        return HTNPlanner.resolve_plan(current, behavior, methods, tracer=tracer)

    def get_axis_rules(self) -> Sequence[AxisRule]:
        return ()

    def max_field_duration_for(self, current: BaseChar) -> float | None:
        return None

    def on_switch_out(self, char: BaseChar) -> None:
        """角色确认离开驻场时清理队伍轴的驻场状态。"""

    def _member(self, name: str) -> BaseBehavior:
        char = self.combat.has_char(name)
        assert char is not None
        return self.behaviors[char.index]

    def _can_switch_to(self, combat: Combat, target: BaseChar) -> bool:
        behavior = self.behaviors.get(target.index)
        return behavior is not None and not combat.on_switch_cooldown(target) and behavior.can_execute_role_turn()

    def _compile_transitions(
        self,
        specs: Sequence[TransitionSpec],
        *,
        consume_fn: Callable[[str, BaseBehavior, BaseBehavior, str], tuple[str, ...]] | None = None,
    ) -> tuple[AxisRule, ...]:
        return compile_transitions(self, specs, consume_fn=consume_fn)

    def _switch_rule(
        self,
        name: str,
        event: str | tuple[str, ...],
        target: str | BaseChar,
        *,
        consume: tuple[str, ...],
        source_index: int | None = None,
        condition=None,
        post_action=None,
        priority: int = 40,
        require_tags: tuple[str, ...] = (),
        block_tags: tuple[str, ...] = (),
    ) -> AxisRule:
        return AxisRule(
            name=name,
            event=event,
            source_index=source_index,
            consume_events=consume,
            condition=condition,
            switch=True,
            target=target,
            post_action=post_action,
            revalidate=self._can_switch_to,
            priority=priority,
            require_tags=require_tags,
            block_tags=block_tags,
        )

    def _handoff(
        self,
        name: str,
        event: str | tuple[str, ...],
        source: BaseBehavior,
        target: BaseBehavior,
        *,
        phase: str = "",
        priority: int = 40,
        unbroken: bool = False,
        when: Callable[[], bool] | None = None,
        post_action: Callable[[BaseChar], object] | None = None,
        consume: tuple[str, ...] | None = None,
        extra_consume: tuple[str, ...] = (),
    ) -> AxisRule:
        """统一构造带站场校验、GAS 标签门控、阶段推进与事件清理的切人交接规则。"""

        def valid(combat: Combat, _msg: CombatEvent) -> bool:
            return combat.get_current_char() is source.char and (when is None or when())

        def arrived(char: BaseChar) -> None:
            if phase:
                self._phase = phase
            self.combat.slot_state(source.char).last_perform_end = self.combat.task.active_time()
            if post_action is not None:
                post_action(char)

        if consume is None:
            base_events = event if isinstance(event, tuple) else (event,)
            consume = base_events + tuple(ev for ev in extra_consume if ev not in base_events)

        return self._switch_rule(
            name,
            event,
            target.char,
            source_index=source.index,
            consume=consume,
            condition=valid,
            post_action=arrived,
            priority=priority,
            block_tags=(TAG_BOSS_BROKEN,) if unbroken else (),
        )

    def _burst_handoffs(
        self,
        full_name: str,
        partial_name: str,
        event: str,
        source: BaseBehavior,
        target: BaseBehavior,
        *,
        setup_events: tuple[str, ...],
        within: float = 12.0,
        full_phase: str = "",
        partial_phase: str = "",
        full_priority: int = 45,
        partial_priority: int = 40,
        full_when: Callable[[], bool] | None = None,
        consume: tuple[str, ...] | None = None,
        extra_consume: tuple[str, ...] = (),
    ) -> tuple[AxisRule, AxisRule]:
        full = self._handoff(
            full_name,
            event,
            source,
            target,
            phase=full_phase,
            priority=full_priority,
            when=full_when,
            consume=consume,
            extra_consume=extra_consume,
        )
        partial = self._handoff(
            partial_name,
            event,
            source,
            target,
            phase=partial_phase,
            priority=partial_priority,
            consume=consume,
            extra_consume=extra_consume,
        )
        return (
            replace(
                full,
                require_order=setup_events if len(setup_events) > 1 else (),
                require_all=setup_events if len(setup_events) == 1 else (),
                within=within,
            ),
            partial,
        )

    def _allies_sorted(self) -> list[BaseBehavior]:
        allies = (
            self.behaviors[char.index]
            for char in self.combat.chars
            if char.char_name != self.core_character and char.index in self.behaviors
        )
        return sorted(allies, key=lambda b: (b.role_order, b.index))

    def _disabled_ally_rules(self) -> tuple[AxisRule, ...]:
        # 仅屏蔽队友的切人规则，保留在场弹反派生等非切人规则（switch=False）。
        return tuple(
            AxisRule(event=rule.event, name=rule.name, enabled=False)
            for ally in self._allies_sorted()
            for rule in ally.get_axis_rules()
            if rule.name and rule.enabled and rule.switch
        )

    @staticmethod
    def _skill(
        key: str,
        name: str,
        *,
        require_ready: bool = False,
        condition=None,
        on_fail: str = "skip",
        settle: float = 0.35,
        hold_cast: bool = False,
    ) -> ActionStep:
        cond = condition
        if require_ready:
            cond = (
                (lambda c, b, _k=key: b.skill_ready(_k))
                if cond is None
                else (lambda c, b, _k=key, _f=cond: b.skill_ready(_k) and _f(c, b))
            )
        if hold_cast:
            return act_skill(
                key,
                interrupt_block=InterruptKind.PREEMPT,
                condition=cond,
                on_fail=on_fail,
                name=name,
            )
        return act_skill_once(
            key,
            settle=settle,
            interrupt_block=InterruptKind.PREEMPT,
            condition=cond,
            on_fail=on_fail,
            name=name,
        )

    def _skills(self, prefix: str, keys: str, *, ready: str = "", hold_cast: bool = False) -> tuple[ActionStep, ...]:
        """按 keys 展开连招，只有 ready 中的技能在执行前检查就绪。"""
        return tuple(
            self._skill(key, f"{prefix}_{key}", require_ready=key in ready, hold_cast=hold_cast) for key in keys
        )

    def _char_has_any_skill(self, char_name: str, keys: Sequence[str]) -> bool:
        """检查指定队友是否至少有一个列出的技能当前就绪（纯判定，无副作用）。"""
        char = self.combat.has_char(char_name)
        if char is None:
            return False
        beh = self.behaviors.get(char.index)
        if beh is None:
            return False
        if self.combat.get_current_char() is char:
            return any(beh.skill_ready(k) for k in keys)
        if "r" in keys and self.combat.slot_state(char).burst_ready:
            return True
        # 场外角色无法通过前台 HUD 直接读取 Q/E 就绪状态；保守返回 True 保留交接退路。
        return True

    @staticmethod
    def _cached_r_ready(combat: Combat, beh: BaseBehavior) -> bool:
        """仅读取已有帧或槽位缓存的 R 就绪态，避免后台恒假或在交接复核中触发取帧递归。"""
        if beh.is_current_char:
            frame = getattr(combat.task, "frame", None)
            if frame is not None:
                return beh.skill_ready("r", frame=frame)
        return combat.slot_state(beh.char).burst_ready

    def _support_available(self, char: BaseChar, namespace: str) -> bool:
        state = self.combat.state
        if not state.policy.track_timers or self.combat.slot_state(char).burst_ready:
            return True
        return any(
            not state.timers.is_active(("char", char.index, f"{namespace}_{key}_cd")) for key in _SUPPORT_COOLDOWNS
        )

    def _support_skills(self, behavior: BaseBehavior, namespace: str, prefix: str) -> list[ActionStep]:
        """执行后按实际结果登记冷却；未就绪时记录短期复检期限。"""
        state = self.combat.state
        steps: list[ActionStep] = []
        for key, cooldown in _SUPPORT_COOLDOWNS.items():
            cd_key = ("char", behavior.index, f"{namespace}_{key}_cd")
            if behavior.skill_ready(key):

                def _cast(_combat: Combat, beh: BaseBehavior, _k=key, _cd=cooldown, _cd_key=cd_key) -> PerformResult:
                    if not beh.skill_ready(_k):
                        if beh.state.policy.track_timers and not beh.timers.is_active(_cd_key):
                            beh.timers.set(_cd_key, 8.0)
                        return PerformResult.COMPLETE
                    result = beh.cast_skill_once(_k, settle=0.35)
                    if result.sent and beh.state.policy.track_timers:
                        beh.timers.set(_cd_key, _cd)
                    if not result.sent:
                        return PerformResult.RETRY
                    return PerformResult.COMPLETE if beh._can_continue() else PerformResult.RETRY

                steps.append(
                    act_custom(
                        _cast,
                        interrupt_block=InterruptKind.PREEMPT,
                        on_fail="skip",
                        name=f"{prefix}_{key}",
                    )
                )
            elif state.policy.track_timers and not state.timers.is_active(cd_key):
                state.timers.set(cd_key, 8.0)
        return steps

    @staticmethod
    def _hold(duration: float, name: str, *, settle: float = 0.25, condition=None, on_fail: str = "skip") -> ActionStep:
        return act_hold(
            duration,
            settle=settle,
            interrupt_block=InterruptKind.PREEMPT,
            condition=condition,
            on_fail=on_fail,
            name=name,
        )

    @staticmethod
    def _finish_step(
        name: str,
        events: tuple[tuple[str, float], ...],
        *,
        buff_name: str | None = None,
        buff_duration: float = 0.0,
        marker: tuple[str, float] | None = None,
        setup_skills: tuple[str, ...] = (),
        wait_switch_target: str | None = None,
        tags: tuple[str, ...] = (),
        granted_tags: tuple[str, ...] = (),
    ) -> ActionStep:
        """统一收尾步骤：可选等待切人冷却，并通过 GAS GameplayEffect 原子提交计时、标签与事件。"""
        all_events = ((marker,) if marker is not None else ()) + tuple(events)
        eff_duration = max((buff_duration, *(ttl for _, ttl in all_events)), default=0.0)
        eff_tags = (*granted_tags, *((f"Buff.Team.{buff_name}",) if buff_name else ()))
        effect = GameplayEffect(
            name=f"effect.{name}",
            policy=EffectPolicy.DURATION if eff_tags and eff_duration > 0 else EffectPolicy.INSTANT,
            duration=eff_duration,
            granted_tags=eff_tags,
            buff_timer=(buff_name, buff_duration) if buff_name and buff_duration > 0 else None,
            events=all_events,
        )

        def _finish(combat: Combat, behavior: BaseBehavior) -> PerformResult:
            if not behavior._can_continue():
                return PerformResult.COMPLETE
            if wait_switch_target is not None:
                target = combat.has_char(wait_switch_target)
                if target is not None and not combat.state.boss.broken and combat.on_switch_cooldown(target):
                    for frame in combat.task.loop(time_out=max(0.0, combat.switch_cd + 0.15), raise_if_time_out=False):
                        combat.update_state(frame)
                        if (
                            not behavior._can_continue()
                            or combat.state.boss.broken
                            or not combat.on_switch_cooldown(target)
                        ):
                            break
                        if combat.switch_cooldown_remaining(target) >= 0.22:
                            behavior.normal_attack(1)
                        else:
                            combat.sleep(0.05)
                if not behavior._can_continue():
                    return PerformResult.COMPLETE
            # 回合结束始终推进交接。只有已确认且尚未过期的铺场才授予增益与标记。
            applied = effect
            if setup_skills:
                remaining = behavior.confirmed_remaining(setup_skills, buff_duration)
                if remaining <= 0:
                    applied = GameplayEffect(name=name, policy=EffectPolicy.INSTANT, events=tuple(events))
                else:
                    valid_events = ((marker[0], min(marker[1], remaining)),) if marker else ()
                    applied = replace(
                        effect,
                        duration=remaining,
                        buff_timer=(buff_name, remaining) if buff_name else None,
                        events=valid_events + tuple(events),
                    )
            behavior.apply_effect(applied)
            return PerformResult.COMPLETE

        return act_custom(_finish, on_fail="skip", name=name, tags=tags)

    def _support_method(
        self,
        name: str,
        actor: str,
        role: type[RoleAmplifyBehavior] | type[RoleEndowBehavior],
        event: str,
        steps: Callable[[BaseBehavior], Sequence[ActionStep]],
        *,
        event_ttl: float = 12.0,
        buff_duration: float | None = None,
        setup_skills: tuple[str, ...] = (),
        priority: int = 0,
    ) -> TaskMethod:
        """命中候选后再构建动作。队伍交接、职业事件和增益各自计时。"""

        def plan(current: BaseChar, behavior: BaseBehavior) -> tuple[ActionStep, ...]:
            return (
                *steps(behavior),
                self._finish_step(
                    f"finish_{name.replace('.', '_')}",
                    ((event, event_ttl), (role.DONE_EVENT, role.BUFF_DURATION)),
                    buff_name=role.BUFF_NAME,
                    buff_duration=role.BUFF_DURATION if buff_duration is None else buff_duration,
                    setup_skills=setup_skills,
                ),
            )

        return TaskMethod(name, actor, plan, priority=priority)

    def _ally_method(self, name: str) -> TaskMethod:
        return TaskMethod(name, "*", lambda c, b: None if c.char_name == self.core_character else self._ally_plan(b))

    def _ally_plan(self, behavior: BaseBehavior) -> Sequence[ActionStep] | None:
        return self._generic_role_plan(behavior, preserve_chars=self.custom_allies)

    @staticmethod
    def _generic_role_plan(
        behavior: BaseBehavior, *, preserve_chars: tuple[str, ...] = ()
    ) -> Sequence[ActionStep] | None:
        if behavior.char_name in preserve_chars:
            return behavior.plan_actions()
        if isinstance(behavior, RoleEndowBehavior):
            return RoleEndowBehavior.plan_actions(behavior)
        if isinstance(behavior, RoleAmplifyBehavior):
            return RoleAmplifyBehavior.plan_actions(behavior)
        if isinstance(behavior, RoleBreakBehavior):
            return RoleBreakBehavior.plan_actions(behavior)
        if isinstance(behavior, RoleBurstBehavior):
            return RoleBurstBehavior.plan_actions(behavior)
        if isinstance(behavior, RoleAssaultBehavior):
            return RoleAssaultBehavior.plan_actions(behavior)
        return None

    def _build_break_rules(
        self,
        *,
        prefix: str,
        consume: tuple[str, ...] = ("boss.broken", "role.break_done"),
        phase: str = "",
        allow_dual_burst: bool = True,
        on_field_rules: Sequence[AxisRule] = (),
    ) -> tuple[AxisRule, ...]:
        core = self._core
        assert core is not None
        allies = self._allies_sorted()
        rules = list(on_field_rules)
        if not allies:
            return tuple(rules)

        other_burst = next((a for a in allies if isinstance(a, RoleBurstBehavior)), None)
        dual = (
            allow_dual_burst
            and other_burst is not None
            and any(isinstance(a, (RoleEndowBehavior, RoleAmplifyBehavior)) for a in allies)
        )
        post = (lambda _t: setattr(self, "_phase", phase)) if phase else None

        rules.append(
            self._switch_rule(
                f"{prefix}.broken_to_core",
                "boss.broken",
                core.char,
                consume=consume,
                require_tags=(TAG_BOSS_BROKEN,),
                condition=lambda c, e: (
                    not core.is_current_char and (not dual or not c.skill_cooldown_blocks_turn(core.char))
                ),
                post_action=post,
                priority=45,
            )
        )
        if dual and other_burst is not None:
            rules.append(
                self._switch_rule(
                    f"{prefix}.broken_to_other_burst",
                    "boss.broken",
                    other_burst.char,
                    consume=consume,
                    require_tags=(TAG_BOSS_BROKEN,),
                    condition=lambda c, e: not core.is_current_char,
                    priority=44,
                )
            )
        return tuple(rules)

    def _build_generic_role_rules(
        self,
        *,
        prefix: str,
        core_event: str,
        dual_dps_mode: str = "alternate",
        include_break_rules: bool = True,
        stay_on_solo_break: bool = True,
    ) -> tuple[AxisRule, ...]:
        """基于 TransitionSpec 统一编译通用职业兜底交接规则。"""
        core = self._core
        assert core is not None
        allies = self._allies_sorted()
        if not allies:
            return ()

        core_name = core.char_name
        core_extra = (core.DONE_EVENT,) if core_event != core.DONE_EVENT else ()
        rules: list[AxisRule] = list(self._build_break_rules(prefix=prefix)) if include_break_rules else []

        first = allies[0]
        f_name = first.char_name
        if len(allies) == 1:
            specs = (
                TransitionSpec(f"{prefix}.gen_ally_to_core", first.DONE_EVENT, f_name, core_name),
                TransitionSpec(
                    f"{prefix}.gen_core_to_ally",
                    core_event,
                    core_name,
                    f_name,
                    unbroken=isinstance(first, RoleBreakBehavior),
                    extra_consume=core_extra,
                ),
            )
            rules.extend(self._compile_transitions(specs))
            if stay_on_solo_break and isinstance(first, RoleBreakBehavior):
                rules.append(
                    AxisRule(
                        name=f"{prefix}.gen_stay_broken",
                        event=core_event,
                        source_index=core.index,
                        require_tags=(TAG_BOSS_BROKEN,),
                        switch=False,
                        stay=True,
                        consume_events=(core_event, *core_extra),
                    )
                )
            return tuple(rules)

        second = allies[1]
        s_name = second.char_name
        if isinstance(first, (RoleEndowBehavior, RoleAmplifyBehavior)) and isinstance(
            second, (RoleBurstBehavior, RoleAssaultBehavior)
        ):
            if dual_dps_mode == "relay" and isinstance(second, RoleBurstBehavior):
                specs = (
                    TransitionSpec(f"{prefix}.gen_sup_to_core", first.DONE_EVENT, f_name, core_name),
                    TransitionSpec(
                        f"{prefix}.gen_sup_to_burst_fallback", first.DONE_EVENT, f_name, s_name, priority=35
                    ),
                    TransitionSpec(
                        f"{prefix}.gen_core_to_burst", core_event, core_name, s_name, extra_consume=core_extra
                    ),
                    TransitionSpec(
                        f"{prefix}.gen_core_to_sup_fallback",
                        core_event,
                        core_name,
                        f_name,
                        priority=35,
                        extra_consume=core_extra,
                    ),
                    TransitionSpec(f"{prefix}.gen_burst_to_sup", second.DONE_EVENT, s_name, f_name),
                    TransitionSpec(
                        f"{prefix}.gen_burst_to_core_fallback", second.DONE_EVENT, s_name, core_name, priority=35
                    ),
                )
                return (*rules, *self._compile_transitions(specs))

            def core_turn() -> bool:
                return core.last_perform_end <= second.last_perform_end

            specs = (
                TransitionSpec(f"{prefix}.gen_sup_to_core_turn", first.DONE_EVENT, f_name, core_name, when=core_turn),
                TransitionSpec(
                    f"{prefix}.gen_sup_to_other_turn", first.DONE_EVENT, f_name, s_name, when=lambda: not core_turn()
                ),
                TransitionSpec(
                    f"{prefix}.gen_sup_to_core_fallback",
                    first.DONE_EVENT,
                    f_name,
                    core_name,
                    priority=35,
                    when=lambda: not core_turn(),
                ),
                TransitionSpec(
                    f"{prefix}.gen_sup_to_other_fallback", first.DONE_EVENT, f_name, s_name, priority=35, when=core_turn
                ),
                TransitionSpec(
                    f"{prefix}.gen_core_to_sup",
                    core_event,
                    core_name,
                    f_name,
                    extra_consume=core_extra,
                ),
                TransitionSpec(
                    f"{prefix}.gen_core_to_other_fallback",
                    core_event,
                    core_name,
                    s_name,
                    priority=35,
                    extra_consume=core_extra,
                ),
                TransitionSpec(f"{prefix}.gen_other_to_sup", second.DONE_EVENT, s_name, f_name),
                TransitionSpec(
                    f"{prefix}.gen_other_to_core_fallback",
                    second.DONE_EVENT,
                    s_name,
                    core_name,
                    priority=35,
                ),
            )
            return (*rules, *self._compile_transitions(specs))

        specs = (
            TransitionSpec(f"{prefix}.gen_first_to_second", first.DONE_EVENT, f_name, s_name, unbroken=True),
            TransitionSpec(f"{prefix}.gen_first_to_core_fallback", first.DONE_EVENT, f_name, core_name, priority=35),
            TransitionSpec(f"{prefix}.gen_second_to_core", second.DONE_EVENT, s_name, core_name),
            TransitionSpec(
                f"{prefix}.gen_second_to_first_fallback", second.DONE_EVENT, s_name, f_name, priority=35, unbroken=True
            ),
            TransitionSpec(f"{prefix}.gen_core_to_first", core_event, core_name, f_name, extra_consume=core_extra),
            TransitionSpec(
                f"{prefix}.gen_core_to_second_fallback",
                core_event,
                core_name,
                s_name,
                priority=35,
                extra_consume=core_extra,
            ),
        )
        return (*rules, *self._compile_transitions(specs))
