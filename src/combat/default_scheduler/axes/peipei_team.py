"""佩佩专属队伍轴（HTN 任务分解 + 声明式交接转换表）。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

from src.char.cathbelle import CathbelleBehavior
from src.char.luruka import LurukaBehavior
from src.char.peipei import PeipeiBehavior
from src.char.roles import RoleAmplifyBehavior, RoleEndowBehavior
from src.combat.combat_events import InterruptKind

from ..actions import ActionStep, act_char, act_custom, act_normal, act_sleep
from ..htn import TaskMethod, TransitionSpec
from ..rules import AxisRule
from ..tags import TAG_ACTION_SETUP_REPLACEABLE, TAG_BOSS_BROKEN
from .base import TeamAxis

if TYPE_CHECKING:
    from src.char.base_char import BaseChar
    from src.char.behavior import BaseBehavior
    from src.combat.combat import Combat
    from src.combat.combat_events import CombatEvent

    from ..scheduler import DefaultScheduler


class PeipeiTeamAxis(TeamAxis):
    core_character = "Peipei"
    custom_allies = ("Ruby",)
    axis_id = "PeipeiTeamAxis"
    display_name = "佩佩队伍轴"
    priority = 20
    team_signature = ("Peipei",)

    BREAKERS = ("Nono", "Abby", "Cathbelle")

    def __init__(self, combat: Combat, behaviors: dict[int, BaseBehavior]) -> None:
        super().__init__(combat, behaviors)
        self._mode, self._roles = self._resolve_mode()
        self._abby_break_r_active = False
        self._abby_break_r_epoch: int | None = None

    @classmethod
    def matches(cls, combat: Combat, behaviors: dict[int, BaseBehavior]) -> bool:
        return combat.has_char("Peipei") is not None and combat.has_char("TushanXiaoyu") is None

    def max_field_duration_for(self, current: BaseChar) -> float | None:
        return 20.0

    def _resolve_mode(self) -> tuple[str, dict[str, BaseBehavior]]:
        teammates = {char.char_name: char for char in self.combat.chars if char.char_name != "Peipei"}
        if "Luruka" in teammates and "Abby" in teammates:
            return "luruka_abby", {
                "support": self.behaviors[teammates["Luruka"].index],
                "breaker": self.behaviors[teammates["Abby"].index],
            }
        breaker = next((teammates[name] for name in self.BREAKERS if name in teammates), None)
        if breaker is not None and "Anais" in teammates:
            return "break_anais", {
                "support": self.behaviors[teammates["Anais"].index],
                "breaker": self.behaviors[breaker.index],
            }
        if breaker is not None and "Pengpeng" in teammates:
            return "break_pengpeng", {
                "support": self.behaviors[teammates["Pengpeng"].index],
                "breaker": self.behaviors[breaker.index],
            }
        return "generic_roles", {}

    def choose_opener(self) -> BaseChar | None:
        if "support" in self._roles:
            return self._roles["support"].char
        allies = self._allies_sorted()
        return allies[0].char if allies else self._core.char if self._core else None

    def _plan_breaker(self, current: BaseChar) -> Sequence[ActionStep] | None:
        if current.char_name == "Nono":
            return (
                *self._skills("peipei_nono", "qe"),
                self._hold(0.85, "peipei_nono_heavy_1"),
                self._skill("r", "peipei_nono_r", require_ready=True),
                self._hold(
                    0.85,
                    "peipei_nono_heavy_2",
                    condition=lambda c, b: (
                        not c.state.boss.broken
                        and (
                            not c.state.policy.collect_element_marks or int(c.state.element_marks.get("earth", 0)) >= 1
                        )
                    ),
                ),
                self._finish_step(
                    "finish_peipei_breaker_nono", (("peipei.breaker_done", 10.0), ("role.break_done", 10.0))
                ),
            )
        if current.char_name == "Abby":
            return (
                act_char(
                    "qte_heavy3",
                    interrupt_block=InterruptKind.PREEMPT | InterruptKind.FRAME_ACTION,
                    condition=lambda c, b: (
                        not c.state.boss.broken and b._should_qte_heavy3() and b._usable_marks() >= 2
                    ),
                    on_fail="skip",
                    name="peipei_abby_qte_heavy3",
                ),
                self._skill("q", "peipei_abby_q", require_ready=True),
                act_char(
                    "cast_e_for_heavy",
                    interrupt_block=InterruptKind.PREEMPT | InterruptKind.FRAME_ACTION,
                    on_fail="skip",
                    name="peipei_abby_e",
                ),
                act_char(
                    "gather_heavy_hold",
                    require_e_casted=True,
                    interrupt_block=InterruptKind.PREEMPT | InterruptKind.FRAME_ACTION,
                    condition=lambda c, b: b._e_casted_for_heavy,
                    on_fail="skip",
                    name="peipei_abby_heavy",
                ),
                act_char(
                    "cast_burst",
                    interrupt_block=InterruptKind.ALL,
                    condition=lambda c, b: b.skill_ready("r"),
                    on_fail="skip",
                    name="peipei_abby_r",
                ),
                self._finish_step(
                    "finish_peipei_breaker_abby", (("peipei.breaker_done", 10.0), ("role.break_done", 10.0))
                ),
            )
        if current.char_name == "Cathbelle":
            return (
                act_char(
                    "qte_heavy2",
                    interrupt_block=InterruptKind.PREEMPT | InterruptKind.FRAME_ACTION,
                    condition=lambda c, b: (
                        not c.state.boss.broken and b._should_qte_heavy2() and not b._has_poise_active()
                    ),
                    on_fail="skip",
                    name="peipei_cathbelle_qte_heavy2",
                ),
                self._skill("q", "peipei_cathbelle_q", require_ready=True),
                act_char(
                    "cast_e_for_heavy",
                    interrupt_block=InterruptKind.PREEMPT | InterruptKind.FRAME_ACTION,
                    on_fail="skip",
                    name="peipei_cathbelle_e",
                ),
                act_char(
                    "heavy_hold",
                    heavy_kind=None,
                    consume_e_casted=True,
                    interrupt_block=InterruptKind.PREEMPT | InterruptKind.FRAME_ACTION,
                    condition=lambda c, b: b._e_casted_for_heavy,
                    on_fail="skip",
                    name="peipei_cathbelle_heavy",
                ),
                act_char(
                    "cast_r_for_heavy",
                    interrupt_block=InterruptKind.ALL,
                    on_fail="skip",
                    name="peipei_cathbelle_r",
                ),
                act_sleep(
                    CathbelleBehavior.ULT_AXE_LAND_DELAY,
                    condition=lambda c, b: b._r_casted_for_heavy,
                    name="peipei_cathbelle_r_delay",
                ),
                act_char(
                    "heavy_hold",
                    heavy_kind=3,
                    switch_cancel=True,
                    interrupt_block=InterruptKind.PREEMPT | InterruptKind.FRAME_ACTION,
                    condition=lambda c, b: b._r_casted_for_heavy and not c.state.boss.broken,
                    on_fail="skip",
                    name="peipei_cathbelle_r_heavy3",
                ),
                self._finish_step(
                    "finish_peipei_breaker_cathbelle", (("peipei.breaker_done", 10.0), ("role.break_done", 10.0))
                ),
            )
        return None

    def get_htn_methods(self) -> Sequence[TaskMethod]:
        if self._mode == "generic_roles":
            return (self._ally_method("peipei.generic_ally"),)
        if self._mode == "luruka_abby":
            return (
                self._support_method(
                    "peipei.la_luruka",
                    "Luruka",
                    RoleEndowBehavior,
                    "peipei.luruka_done",
                    lambda b: (
                        self._skill("q", "peipei_la_luruka_q", require_ready=True),
                        *LurukaBehavior.support_steps("peipei_la_luruka"),
                    ),
                    setup_skills=("e",),
                ),
                TaskMethod(
                    "peipei.la_abby",
                    "Abby",
                    lambda c, b: (
                        act_char(
                            "qte_heavy3",
                            interrupt_block=InterruptKind.PREEMPT | InterruptKind.FRAME_ACTION,
                            condition=lambda c2, b2: (
                                not c2.state.boss.broken and b2._should_qte_heavy3() and b2._usable_marks() >= 2
                            ),
                            on_fail="skip",
                            name="peipei_la_abby_qte_heavy3",
                        ),
                        self._skill("q", "peipei_la_abby_q", require_ready=True),
                        act_char(
                            "cast_e_for_heavy",
                            interrupt_block=InterruptKind.PREEMPT | InterruptKind.FRAME_ACTION,
                            on_fail="skip",
                            name="peipei_la_abby_e",
                        ),
                        act_char(
                            "gather_heavy_hold",
                            require_e_casted=True,
                            interrupt_block=InterruptKind.PREEMPT | InterruptKind.FRAME_ACTION,
                            condition=lambda c2, b2: b2._e_casted_for_heavy,
                            on_fail="skip",
                            name="peipei_la_abby_heavy",
                        ),
                        act_char(
                            "cast_burst",
                            interrupt_block=InterruptKind.ALL,
                            condition=lambda c2, b2: b2.skill_ready("r"),
                            on_fail="skip",
                            name="peipei_la_abby_r",
                        ),
                        self._finish_step(
                            "finish_peipei_la_abby", (("peipei.abby_done", 10.0), ("role.break_done", 10.0))
                        ),
                    ),
                ),
            )
        if self._mode == "break_anais":
            return (
                self._support_method(
                    "peipei.ba_anais",
                    "Anais",
                    RoleEndowBehavior,
                    "peipei.anais_done",
                    lambda b: self._skills("peipei_ba_anais", "qer", ready="r"),
                    setup_skills=("e", "r"),
                ),
                TaskMethod("peipei.ba_breaker", self.BREAKERS, lambda c, b: self._plan_breaker(c)),
            )
        return (
            self._support_method(
                "peipei.bp_pengpeng",
                "Pengpeng",
                RoleAmplifyBehavior,
                "peipei.pengpeng_done",
                lambda b: (
                    self._skill("q", "peipei_bp_pengpeng_q"),
                    act_normal(4, on_fail="skip", name="peipei_bp_pengpeng_4a"),
                    self._hold(0.65, "peipei_bp_pengpeng_heavy"),
                    *self._skills("peipei_bp_pengpeng", "er", ready="r"),
                ),
                buff_duration=12.0,
                setup_skills=("e", "r"),
            ),
            TaskMethod("peipei.bp_breaker", self.BREAKERS, lambda c, b: self._plan_breaker(c)),
        )

    def _on_field_break_rules(self) -> tuple[AxisRule, ...]:
        behavior = self._core
        if not isinstance(behavior, PeipeiBehavior):
            return ()

        def can_skip_setup(combat: Combat, _event: CombatEvent) -> bool:
            scheduler = cast("DefaultScheduler | None", combat.scheduler)
            if (
                not behavior.is_current_char
                or not combat.state.boss.broken
                or not combat.state.policy.collect_element_marks
                or not behavior.has_earth_light_marks(combat)
                or scheduler is None
                or not scheduler.next_action_has_tag(TAG_ACTION_SETUP_REPLACEABLE)
            ):
                return False
            frame = combat.task.executor.nullable_frame()
            return behavior.skill_ready("r") if frame is None else behavior.skill_ready("r", frame=frame)

        return (
            AxisRule(
                event="boss.broken",
                name="peipei.broken_skip_setup",
                condition=can_skip_setup,
                switch=False,
                steps=behavior.burst_tail(prioritize_break=True),
                step_mode="replace",
                priority=50,
            ),
        )

    def _support_has_useful_turn(self, support: BaseBehavior) -> bool:
        if isinstance(support, LurukaBehavior):
            return support.has_useful_turn()
        return True

    def _should_peipei_stay_broken(self, support: BaseBehavior) -> bool:
        core = self._core
        if (
            not isinstance(core, PeipeiBehavior)
            or not core.is_current_char
            or not self.combat.state.boss.broken
            or core.turn_elapsed() >= 11.0
        ):
            return False
        if isinstance(support, LurukaBehavior) and LurukaBehavior.needs_def_shred(self.combat):
            return False
        return core._has_enhanced_window() and core.has_earth_light_marks(self.combat, 2)

    def _support_break_rules(self, tag: str, sup_ev: str, brk_ev: str) -> tuple[AxisRule, ...]:
        support = self._roles["support"]
        breaker = self._roles["breaker"]
        s_name, b_name = support.char_name, breaker.char_name
        assert self._core is not None
        on_field: list[AxisRule] = list(self._on_field_break_rules())
        if b_name == "Abby":
            clear_step_name = f"clear_peipei_{tag}_abby_break_r"

            def _finish_abby_break_r(c, b):
                self._abby_break_r_active = False
                self._abby_break_r_epoch = None
                return None

            def _start_abby_break_r(c, e):
                self._abby_break_r_active = True
                self._abby_break_r_epoch = cast("DefaultScheduler", c.scheduler).epoch

            def _abby_break_r_running(c) -> bool:
                if not self._abby_break_r_active:
                    return False
                scheduler = cast("DefaultScheduler", c.scheduler)
                if (
                    not breaker.is_current_char
                    or not c.state.boss.broken
                    or self._abby_break_r_epoch != scheduler.epoch
                    or not scheduler.has_queued_action(clear_step_name)
                ):
                    self._abby_break_r_active = False
                    self._abby_break_r_epoch = None
                    return False
                return True

            def _abby_ready_for_break_r(c) -> bool:
                return c.state.boss.broken and breaker.is_current_char and self._cached_r_ready(c, breaker)

            on_field.append(
                AxisRule(
                    event="boss.broken",
                    name=f"peipei.{tag}_abby_r_on_break",
                    condition=lambda c, e: _abby_ready_for_break_r(c),
                    action=_start_abby_break_r,
                    consume_events=("boss.broken", brk_ev, "role.break_done"),
                    switch=False,
                    stay=True,
                    steps=(
                        act_char(
                            "cast_burst",
                            interrupt_block=InterruptKind.ALL,
                            condition=lambda c2, b2: b2.skill_ready("r"),
                            on_fail="skip",
                            name=f"peipei_{tag}_abby_break_r",
                        ),
                        act_custom(_finish_abby_break_r, on_fail="skip", name=clear_step_name),
                        self._finish_step(
                            f"finish_peipei_{tag}_abby_break_r", ((brk_ev, 10.0), ("role.break_done", 10.0))
                        ),
                    ),
                    step_mode="replace",
                    priority=50,
                )
            )
            on_field.append(
                AxisRule(
                    name="routine.boss_broken_dps",
                    event="boss.broken",
                    enabled=False,
                )
            )
            on_field.append(
                self._switch_rule(
                    f"peipei.{tag}.broken_to_core",
                    "boss.broken",
                    self._core.char,
                    consume=("boss.broken", brk_ev, "role.break_done"),
                    require_tags=(TAG_BOSS_BROKEN,),
                    condition=lambda c, e: (
                        self._core is not None
                        and not self._core.is_current_char
                        and not _abby_break_r_running(c)
                        and not _abby_ready_for_break_r(c)
                    ),
                    priority=45,
                )
            )
        stay_broken = AxisRule(
            name=f"peipei.{tag}_stay_broken",
            event="peipei.rotation_ended",
            source_index=self._core.index,
            condition=lambda c, e: self._should_peipei_stay_broken(support),
            switch=False,
            stay=True,
            consume_events=("peipei.rotation_ended", "role.dps_done"),
            priority=45,
        )

        def not_stay() -> bool:
            return not self._should_peipei_stay_broken(support)

        specs = (
            TransitionSpec(
                f"peipei.{tag}_sup_to_breaker",
                sup_ev,
                s_name,
                b_name,
                unbroken=True,
                extra_consume=(support.DONE_EVENT,),
            ),
            TransitionSpec(
                f"peipei.{tag}_sup_to_peipei",
                sup_ev,
                s_name,
                "Peipei",
                priority=35,
                extra_consume=(support.DONE_EVENT,),
            ),
            TransitionSpec(
                f"peipei.{tag}_breaker_to_peipei", brk_ev, b_name, "Peipei", extra_consume=("role.break_done",)
            ),
            TransitionSpec(
                f"peipei.{tag}_peipei_to_sup",
                "peipei.rotation_ended",
                "Peipei",
                s_name,
                priority=42,
                when=lambda: not_stay() and self._support_has_useful_turn(support),
                extra_consume=("role.dps_done",),
            ),
            TransitionSpec(
                f"peipei.{tag}_peipei_to_breaker",
                "peipei.rotation_ended",
                "Peipei",
                b_name,
                priority=38,
                when=not_stay,
                extra_consume=("role.dps_done",),
            ),
            TransitionSpec(
                f"peipei.{tag}_peipei_to_sup_fallback",
                "peipei.rotation_ended",
                "Peipei",
                s_name,
                priority=32,
                when=not_stay,
                extra_consume=("role.dps_done",),
            ),
        )
        if b_name == "Abby":
            return (
                *on_field,
                stay_broken,
                *self._compile_transitions(specs),
            )
        return (
            *self._build_break_rules(
                prefix=f"peipei.{tag}",
                consume=("boss.broken", brk_ev, "role.break_done"),
                allow_dual_burst=False,
                on_field_rules=tuple(on_field),
            ),
            stay_broken,
            *self._compile_transitions(specs),
        )

    def get_axis_rules(self) -> Sequence[AxisRule]:
        disabled = self._disabled_ally_rules()
        mode_map = {
            "luruka_abby": ("la", "peipei.luruka_done", "peipei.abby_done"),
            "break_anais": ("ba", "peipei.anais_done", "peipei.breaker_done"),
            "break_pengpeng": ("bp", "peipei.pengpeng_done", "peipei.breaker_done"),
        }
        if self._mode in mode_map:
            return (*disabled, *self._support_break_rules(*mode_map[self._mode]))
        return (
            *disabled,
            *self._on_field_break_rules(),
            *self._build_generic_role_rules(
                prefix="peipei", core_event="peipei.rotation_ended", dual_dps_mode="alternate"
            ),
        )
