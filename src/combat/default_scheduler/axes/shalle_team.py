"""夏儿专属队伍轴（HTN 任务分解 + 声明式交接转换表）。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

from src.char.luruka import LurukaBehavior
from src.char.roles import RoleEndowBehavior
from src.char.shalle import ShalleBehavior, break_extend_steps, refill_steps, team_burst_steps

from ..actions import ActionStep, act_char, act_normal
from ..htn import TaskMethod, TransitionSpec
from ..rules import AxisRule
from ..tags import TAG_ACTION_WARMUP_REPLACEABLE
from .base import TeamAxis

if TYPE_CHECKING:
    from src.char.base_char import BaseChar
    from src.char.behavior import BaseBehavior
    from src.combat.combat import Combat

    from ..scheduler import DefaultScheduler


class ShalleTeamAxis(TeamAxis):
    core_character = "Shalle"
    axis_id = "ShalleTeamAxis"
    display_name = "夏儿队伍轴"
    priority = 20
    team_signature = ("Shalle",)

    MAX_BREAK_EXTENDS = 2
    MAX_BREAK_EXTEND_ELAPSED = 12.0

    def __init__(self, combat: Combat, behaviors: dict[int, BaseBehavior]) -> None:
        super().__init__(combat, behaviors)
        self._mode = self._resolve_mode()
        self._phase = "abby_open"
        self._break_extends: int = 0

    @classmethod
    def matches(cls, combat: Combat, behaviors: dict[int, BaseBehavior]) -> bool:
        if combat.has_char("Shalle") is None:
            return False
        return not any(combat.has_char(name) is not None for name in ("Peipei", "Morwyn", "TushanXiaoyu", "Ruby"))

    def max_field_duration_for(self, current: BaseChar) -> float | None:
        return 20.0

    def _resolve_mode(self) -> str:
        if self.combat.has_char("Abby") is not None:
            if self.combat.has_char("Luruka") is not None:
                return "abby_luruka"
            if self.combat.has_char("Anais") is not None:
                return "abby_anais"
        return "generic_roles"

    def choose_opener(self) -> BaseChar | None:
        if self._mode == "abby_luruka":
            return self.combat.has_char("Abby")
        if self._mode == "abby_anais":
            return self.combat.has_char("Anais")
        allies = self._allies_sorted()
        return allies[0].char if allies else self._core.char if self._core else None

    def _abby_open_steps(self, behavior: BaseBehavior) -> tuple[ActionStep, ...]:
        steps: list[ActionStep] = []
        if behavior.skill_ready("e"):
            steps.append(self._skill("e", "shalle_al_abby_open_e", require_ready=True))
        else:
            steps.append(act_normal(2, on_fail="skip", name="shalle_al_abby_open_fill"))
        steps.append(self._finish_step("finish_shalle_al_abby_open", (("shalle.abby_open_done", 8.0),)))
        return tuple(steps)

    def _abby_consume_steps(self, behavior: BaseBehavior) -> tuple[ActionStep, ...]:
        if self.combat.state.boss.broken:
            steps: list[ActionStep] = []
            acted = False
            for key in ("q", "r", "e"):
                if behavior.skill_ready(key):
                    steps.append(self._skill(key, f"shalle_al_abby_consume_{key}", require_ready=True))
                    acted = True
            if not acted:
                steps.append(act_normal(2, on_fail="skip", name="shalle_al_abby_consume_broken_fill"))
            steps.append(self._finish_step("finish_shalle_al_abby_consume", (("shalle.abby_consume_done", 8.0),)))
            return tuple(steps)
        return (
            act_char(
                "qte_heavy3",
                uninterruptible=True,
                condition=lambda c2, b2: not c2.state.boss.broken and b2._should_qte_heavy3(),
                on_fail="skip",
                name="shalle_al_abby_consume_z",
            ),
            self._hold(
                0.85,
                "shalle_al_abby_consume_fallback_z",
                condition=lambda c2, b2: (
                    not c2.state.boss.broken and b2._last_qte_switch_time != b2.last_switch_in_time
                ),
            ),
            self._finish_step("finish_shalle_al_abby_consume", (("shalle.abby_consume_done", 8.0),)),
        )

    def _luruka_turn_steps(self, behavior: BaseBehavior, kind: str, *, include_r: bool) -> tuple[ActionStep, ...]:
        steps: list[ActionStep] = []
        acted = False
        if behavior.skill_ready("q"):
            steps.append(self._skill("q", f"shalle_al_luruka_{kind}_q", require_ready=True))
            acted = True
        if behavior.skill_ready("e"):
            steps.append(LurukaBehavior.spirit_step(f"shalle_al_luruka_{kind}_e"))
            acted = True
        if isinstance(behavior, LurukaBehavior) and not behavior._should_skip_heavy():
            steps.append(LurukaBehavior.half_heavy_step(f"shalle_al_luruka_{kind}_z"))
            acted = True
        if include_r:
            steps.append(act_char("luruka_r", uninterruptible=True, on_fail="skip", name=f"shalle_al_luruka_{kind}_r"))
            acted = acted or behavior.skill_ready("r")
        if not acted:
            steps.append(act_normal(2, on_fail="skip", name=f"shalle_al_luruka_{kind}_fill"))
        steps.append(
            self._finish_step(
                f"finish_shalle_al_luruka_{kind}",
                ((f"shalle.luruka_{kind}_done", 10.0), ("role.endow_ready", 12.0)),
                wait_switch_target="Abby",
                buff_name="endow_buff",
                buff_duration=12.0,
                setup_skills=("e",),
            )
        )
        return tuple(steps)

    def _abby_luruka_burst_steps(self) -> tuple[ActionStep, ...]:
        return (
            *team_burst_steps(),
            act_normal(
                4,
                condition=lambda c, b: (
                    isinstance(b, ShalleBehavior)
                    and not b.has_courage()
                    and not b.can_chain_5a()
                    and not b.skill_ready("e")
                    and not b.skill_ready("r")
                ),
                on_fail="skip",
                name="shalle_al_burst_fill",
            ),
            self._finish_step("finish_shalle_al_burst", (("shalle.rotation_ended", 10.0), ("role.dps_done", 10.0))),
        )

    def _abby_luruka_break_extend_steps(self) -> tuple[ActionStep, ...]:
        self._break_extends += 1
        return (
            *break_extend_steps(),
            self._finish_step(
                "finish_shalle_al_break_extend", (("shalle.rotation_ended", 10.0), ("role.dps_done", 10.0))
            ),
        )

    def _can_extend_shalle_break(self) -> bool:
        core = self._core
        if (
            not isinstance(core, ShalleBehavior)
            or not core.is_current_char
            or not self.combat.state.boss.broken
            or self._break_extends >= self.MAX_BREAK_EXTENDS
            or core.turn_elapsed() >= self.MAX_BREAK_EXTEND_ELAPSED
        ):
            return False
        # 辅助减防已过期时不再续打，确保切回辅助补减防。
        if self.combat.has_char("Luruka") is not None and LurukaBehavior.needs_def_shred(self.combat):
            return False
        # 投枪窗口本身不提供勇毅，续场必须能投枪、派生普攻或施放 E/R。
        return core.has_courage() or core.can_chain_5a() or core.skill_ready("e") or core.skill_ready("r")

    def _fill_before_handoff(self, combat: Combat, behavior: BaseBehavior) -> bool:
        # 只利用交接必须等待的时间，不阻塞已可切入的辅助或破防爆发。
        support = combat.has_char("Luruka")
        return (
            not combat.state.boss.broken
            and support is not None
            and combat.on_switch_cooldown(support)
            and isinstance(behavior, ShalleBehavior)
            and not behavior.can_refill()
        )

    def _can_replace_refill(self, combat: Combat) -> bool:
        assert self._core is not None
        if self._phase != "shalle_refill" or not self._core.is_current_char or not combat.state.boss.broken:
            return False
        scheduler = cast("DefaultScheduler | None", combat.scheduler)
        if scheduler is None:
            return False
        return not scheduler.next_action_name() or scheduler.next_action_has_tag(TAG_ACTION_WARMUP_REPLACEABLE)

    def get_htn_methods(self) -> Sequence[TaskMethod]:
        if self._mode == "generic_roles":
            return (self._ally_method("shalle.generic_ally"),)
        if self._mode == "abby_luruka":
            return (
                TaskMethod(
                    "shalle.al_abby_open",
                    "Abby",
                    lambda c, b: self._abby_open_steps(b),
                    condition=lambda c, b: self._phase in ("abby_open", "idle"),
                    priority=20,
                ),
                TaskMethod(
                    "shalle.al_abby_consume",
                    "Abby",
                    lambda c, b: self._abby_consume_steps(b),
                    condition=lambda c, b: self._phase == "abby_consume",
                    priority=15,
                ),
                TaskMethod(
                    "shalle.al_abby_break",
                    "Abby",
                    lambda c, b: (
                        *self._skills("shalle_al_abby", "qre", ready="qre"),
                        self._hold(0.8, "shalle_al_abby_break_z", condition=lambda c2, b2: not c2.state.boss.broken),
                        self._finish_step(
                            "finish_shalle_al_abby_break",
                            (("shalle.abby_break_done", 10.0), ("role.break_done", 10.0)),
                        ),
                    ),
                ),
                TaskMethod(
                    "shalle.al_luruka_ult",
                    "Luruka",
                    lambda c, b: self._luruka_turn_steps(b, "ult", include_r=True),
                    condition=lambda c, b: self._phase == "luruka_ult",
                    priority=10,
                ),
                TaskMethod(
                    "shalle.al_luruka_setup",
                    "Luruka",
                    lambda c, b: self._luruka_turn_steps(b, "setup", include_r=False),
                ),
                TaskMethod(
                    "shalle.al_break_extend",
                    "Shalle",
                    lambda c, b: self._abby_luruka_break_extend_steps(),
                    condition=lambda c, b: self._phase == "shalle_break_extend" and self.combat.state.boss.broken,
                    priority=15,
                ),
                TaskMethod(
                    "shalle.al_refill",
                    "Shalle",
                    lambda c, b: (
                        act_normal(
                            2,
                            condition=self._fill_before_handoff,
                            on_fail="skip",
                            name="shalle_al_refill_wait_2a",
                            tags=(TAG_ACTION_WARMUP_REPLACEABLE,),
                        ),
                        *refill_steps(),
                        self._finish_step(
                            "finish_shalle_al_warmup",
                            (("shalle.warmup_done", 8.0),),
                            tags=(TAG_ACTION_WARMUP_REPLACEABLE,),
                        ),
                    ),
                    condition=lambda c, b: self._phase == "shalle_refill" and not self.combat.state.boss.broken,
                    priority=10,
                ),
                TaskMethod("shalle.al_burst", "Shalle", lambda c, b: self._abby_luruka_burst_steps()),
            )
        return (
            self._support_method(
                "shalle.aa_anais",
                "Anais",
                RoleEndowBehavior,
                "shalle.anais_done",
                lambda b: self._skills("shalle_aa_anais", "qer"),
                setup_skills=("e", "r"),
            ),
            TaskMethod(
                "shalle.aa_abby",
                "Abby",
                lambda c, b: (
                    *self._skills("shalle_aa_abby", "qe"),
                    self._hold(0.85, "shalle_aa_abby_z"),
                    self._skill("r", "shalle_aa_abby_r"),
                    self._finish_step(
                        "finish_shalle_aa_abby",
                        (("shalle.abby_done", 10.0), ("role.break_done", 10.0)),
                    ),
                ),
            ),
        )

    def get_axis_rules(self) -> Sequence[AxisRule]:
        disabled = self._disabled_ally_rules()
        if self._mode == "abby_luruka":
            assert self._core is not None
            break_stay = AxisRule(
                name="shalle.al_break_stay",
                event="shalle.rotation_ended",
                source_index=self._core.index,
                condition=lambda c, e: self._can_extend_shalle_break(),
                action=lambda c, e: setattr(self, "_phase", "shalle_break_extend"),
                switch=False,
                stay=True,
                consume_events=("shalle.rotation_ended", "role.dps_done"),
                priority=45,
            )

            def _left_shalle(_char: BaseChar) -> None:
                self._break_extends = 0

            refill_replace = AxisRule(
                event="boss.broken",
                name="shalle.al_refill_to_burst",
                condition=lambda c, e: self._can_replace_refill(c),
                action=lambda c, e: (setattr(self, "_break_extends", 0), setattr(self, "_phase", "shalle_burst"))[0],
                switch=False,
                steps=self._abby_luruka_burst_steps(),
                step_mode="replace",
                priority=50,
            )
            specs = (
                TransitionSpec(
                    "shalle.al_abby_open_to_luruka", "shalle.abby_open_done", "Abby", "Luruka", phase="luruka_setup"
                ),
                TransitionSpec(
                    "shalle.al_luruka_setup_to_shalle_broken",
                    "shalle.luruka_setup_done",
                    "Luruka",
                    "Shalle",
                    phase="shalle_burst",
                    priority=45,
                    when=lambda: self.combat.state.boss.broken,
                    extra_consume=("role.endow_ready",),
                ),
                TransitionSpec(
                    "shalle.al_luruka_setup_to_abby",
                    "shalle.luruka_setup_done",
                    "Luruka",
                    "Abby",
                    phase="abby_consume",
                    extra_consume=("role.endow_ready",),
                ),
                TransitionSpec(
                    "shalle.al_abby_consume_to_shalle",
                    "shalle.abby_consume_done",
                    "Abby",
                    "Shalle",
                    phase="shalle_refill",
                ),
                TransitionSpec(
                    "shalle.al_warmup_to_luruka",
                    "shalle.warmup_done",
                    "Shalle",
                    "Luruka",
                    phase="luruka_ult",
                    when=lambda: self._phase == "shalle_refill",
                ),
                TransitionSpec(
                    "shalle.al_luruka_ult_to_shalle_broken",
                    "shalle.luruka_ult_done",
                    "Luruka",
                    "Shalle",
                    phase="shalle_burst",
                    priority=45,
                    when=lambda: self.combat.state.boss.broken,
                    extra_consume=("role.endow_ready",),
                ),
                TransitionSpec(
                    "shalle.al_luruka_ult_to_shalle_broken",
                    "shalle.luruka_ult_done",
                    "Luruka",
                    "Shalle",
                    phase="shalle_burst",
                    priority=45,
                    when=lambda: (
                        self.combat.state.boss.broken and not self._char_has_any_skill("Abby", ("q", "r", "e"))
                    ),
                    extra_consume=("role.endow_ready",),
                ),
                TransitionSpec(
                    "shalle.al_luruka_ult_to_abby",
                    "shalle.luruka_ult_done",
                    "Luruka",
                    "Abby",
                    phase="abby_break",
                    when=lambda: not self.combat.state.boss.broken or self._char_has_any_skill("Abby", ("q", "r", "e")),
                    extra_consume=("role.endow_ready",),
                ),
                TransitionSpec(
                    "shalle.al_abby_break_to_shalle",
                    "shalle.abby_break_done",
                    "Abby",
                    "Shalle",
                    phase="shalle_burst",
                    when=lambda: self.combat.state.boss.broken,
                    extra_consume=("role.break_done",),
                ),
                TransitionSpec(
                    "shalle.al_abby_break_to_shalle_unbroken",
                    "shalle.abby_break_done",
                    "Abby",
                    "Shalle",
                    phase="shalle_refill",
                    priority=40,
                    unbroken=True,
                    when=lambda: (
                        (luruka := self.combat.has_char("Luruka")) is not None
                        and isinstance(lbeh := self.behaviors.get(luruka.index), LurukaBehavior)
                        and not lbeh.has_useful_turn()
                    ),
                    extra_consume=("role.break_done",),
                ),
                TransitionSpec(
                    "shalle.al_abby_break_to_luruka",
                    "shalle.abby_break_done",
                    "Abby",
                    "Luruka",
                    phase="luruka_setup",
                    priority=35,
                    unbroken=True,
                    extra_consume=("role.break_done",),
                ),
                TransitionSpec(
                    "shalle.al_shalle_to_abby",
                    "shalle.rotation_ended",
                    "Shalle",
                    "Abby",
                    phase="abby_open",
                    when=lambda: not self._can_extend_shalle_break(),
                    post_action=_left_shalle,
                    extra_consume=("role.dps_done",),
                ),
                TransitionSpec(
                    "shalle.al_shalle_to_luruka",
                    "shalle.rotation_ended",
                    "Shalle",
                    "Luruka",
                    phase="luruka_setup",
                    priority=35,
                    when=lambda: not self._can_extend_shalle_break(),
                    post_action=_left_shalle,
                    extra_consume=("role.dps_done",),
                ),
            )
            return (
                *disabled,
                *self._build_break_rules(
                    prefix="shalle.al",
                    consume=("boss.broken", "shalle.abby_break_done", "role.break_done"),
                    phase="shalle_burst",
                    allow_dual_burst=False,
                    on_field_rules=(refill_replace,),
                ),
                break_stay,
                *self._compile_transitions(specs),
            )

        if self._mode == "abby_anais":
            specs = (
                TransitionSpec(
                    "shalle.aa_anais_to_abby",
                    "shalle.anais_done",
                    "Anais",
                    "Abby",
                    unbroken=True,
                    extra_consume=("role.endow_ready",),
                ),
                TransitionSpec(
                    "shalle.aa_anais_to_shalle",
                    "shalle.anais_done",
                    "Anais",
                    "Shalle",
                    priority=35,
                    extra_consume=("role.endow_ready",),
                ),
                TransitionSpec(
                    "shalle.aa_abby_to_shalle", "shalle.abby_done", "Abby", "Shalle", extra_consume=("role.break_done",)
                ),
                TransitionSpec(
                    "shalle.aa_shalle_to_anais",
                    "shalle.rotation_ended",
                    "Shalle",
                    "Anais",
                    extra_consume=("role.dps_done",),
                ),
                TransitionSpec(
                    "shalle.aa_shalle_to_abby",
                    "shalle.rotation_ended",
                    "Shalle",
                    "Abby",
                    priority=35,
                    extra_consume=("role.dps_done",),
                ),
            )
            return (
                *disabled,
                *self._build_break_rules(
                    prefix="shalle.aa",
                    consume=("boss.broken", "shalle.abby_done", "role.break_done"),
                    allow_dual_burst=False,
                ),
                *self._compile_transitions(specs),
            )

        return (
            *disabled,
            *self._build_generic_role_rules(
                prefix="shalle", core_event="shalle.rotation_ended", dual_dps_mode="alternate"
            ),
        )
