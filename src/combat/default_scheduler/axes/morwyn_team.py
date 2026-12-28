"""末音专属队伍轴（HTN 任务分解 + 声明式交接转换表）。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

from src.char.mitty import MittyBehavior
from src.char.morwyn import MorwynBehavior, quickswap_burst_steps, quickswap_sustain_steps, quickswap_warmup_steps
from src.char.roles import RoleAmplifyBehavior
from src.char.starborn import StarbornBehavior
from src.combat.combat_events import InterruptKind

from ..actions import ActionStep, act_char
from ..htn import TaskMethod, TransitionSpec
from ..rules import AxisRule
from .base import TeamAxis

if TYPE_CHECKING:
    from src.char.base_char import BaseChar
    from src.char.behavior import BaseBehavior
    from src.combat.combat import Combat


class MorwynTeamAxis(TeamAxis):
    core_character = "Morwyn"
    custom_allies = ("Ruby",)
    priority = 20
    MITTY_SETUP_DONE = "morwyn.qs_mitty_setup_done"
    SUSTAIN_MAX_STAY = 16.0

    def __init__(self, combat: Combat, behaviors: dict[int, BaseBehavior]) -> None:
        super().__init__(combat, behaviors)
        self._mode = self._resolve_mode()
        self._phase = "idle"

    @classmethod
    def matches(cls, combat: Combat, behaviors: dict[int, BaseBehavior]) -> bool:
        if combat.has_char("Morwyn") is None:
            return False
        return not any(combat.has_char(name) is not None for name in ("Peipei", "TushanXiaoyu"))

    def max_field_duration_for(self, current: BaseChar) -> float | None:
        return 30.0

    def _resolve_mode(self) -> str:
        if self.combat.has_char("Mitty") is None:
            return "generic_roles"
        if self.combat.has_char("Starborn") is not None:
            return "mitty_starborn"
        if self.combat.has_char("Lily") is not None or self.combat.has_char("LanXiangzi") is not None:
            return "mitty_wind_alt"
        allies = [char for char in self.combat.chars if char.char_name != "Morwyn"]
        return "mitty_duo" if len(allies) == 1 else "generic_roles"

    def choose_opener(self) -> BaseChar | None:
        if self._mode in ("mitty_starborn", "mitty_wind_alt", "mitty_duo"):
            return self.combat.has_char("Mitty")
        allies = self._allies_sorted()
        return allies[0].char if allies else self._core.char if self._core else None

    def _morwyn_has_e_charge(self) -> bool:
        if not isinstance(self._core, MorwynBehavior):
            return True
        return self._core.estimated_e_charges() > 0

    def _mitty_has_useful_turn(self) -> bool:
        char = self.combat.has_char("Mitty")
        if char is None:
            return False
        beh = self.behaviors.get(char.index)
        return isinstance(beh, MittyBehavior) and beh.has_useful_turn()

    def _starborn_has_useful_turn(self) -> bool:
        char = self.combat.has_char("Starborn")
        if char is None:
            return False
        beh = self.behaviors.get(char.index)
        return isinstance(beh, StarbornBehavior) and beh.has_useful_turn()

    def _should_morwyn_stay_sustain(self) -> bool:
        assert self._core is not None
        if self._core.turn_elapsed() >= self.SUSTAIN_MAX_STAY:
            return False
        return not self._mitty_has_useful_turn() and not self._starborn_has_useful_turn()

    def _wind_has_useful_turn(self, wind_name: str) -> bool:
        char = self.combat.has_char(wind_name)
        return char is not None and self._support_available(char, "morwyn_wind")

    def _wind_steps(self, prefix: str, char_name: str, behavior: BaseBehavior) -> tuple[ActionStep, ...]:
        return (
            *self._support_skills(behavior, "morwyn_wind", f"{prefix}_{char_name}"),
            self._finish_step(
                f"finish_{prefix}_{char_name}",
                (("morwyn.wind_ready", 12.0), ("role.amplify_ready", 10.0)),
                buff_name="amplify_buff",
                buff_duration=10.0,
                setup_skills=("e", "r"),
            ),
        )

    def _plan_morwyn_qs_turn(self, behavior: BaseBehavior) -> tuple[ActionStep, ...]:
        if isinstance(behavior, MorwynBehavior):
            behavior._e_casted_for_followup = False
            behavior._e_casted_this_turn = False
            behavior._r_casted = False
        r_ready = behavior.skill_ready("r")
        e_ready = behavior.skill_ready("e")
        if not e_ready and not r_ready:
            body = quickswap_sustain_steps()
        else:
            # burst_ready=None：在 E1 -> 3A -> Q 执行后再动态重读 R 就绪状态。
            body = quickswap_burst_steps(
                burst_ready=None,
                require_marks_for_tail=(
                    self._phase == "morwyn_burst_partial" and self.combat.state.policy.collect_element_marks
                ),
            )
        return (
            *body,
            self._finish_step(
                "finish_morwyn_qs_burst",
                (("morwyn.rotation_ended", 10.0), ("role.dps_done", 10.0)),
            ),
        )

    def get_htn_methods(self) -> Sequence[TaskMethod]:
        if self._mode == "generic_roles":
            return (self._ally_method("morwyn.generic_ally"),)
        if self._mode == "mitty_starborn":
            return (
                TaskMethod(
                    "morwyn.qs_mitty_e",
                    "Mitty",
                    lambda c, b: (
                        act_char(
                            "mitty_e",
                            uninterruptible=True,
                            interrupt_block=InterruptKind.PREEMPT,
                            on_fail="skip",
                            name="morwyn_qs_mitty_e",
                        ),
                        self._finish_step(
                            "finish_morwyn_qs_mitty_e",
                            (("morwyn.qs_mitty_e", 6.0),),
                            wait_switch_target="Morwyn",
                        ),
                    ),
                    condition=lambda c, b: (
                        self._phase in ("idle", "morwyn_warmup") and b.skill_ready("e") and self._morwyn_has_e_charge()
                    ),
                    priority=10,
                ),
                TaskMethod(
                    "morwyn.qs_mitty_setup",
                    "Mitty",
                    lambda c, b: (
                        *cast(MittyBehavior, b).setup_steps("morwyn_qs_mitty", include_e=True),
                        self._finish_step(
                            "finish_morwyn_qs_mitty_setup",
                            (
                                ("morwyn.mitty_ready", 12.0),
                                (self.MITTY_SETUP_DONE, 10.0),
                                ("role.amplify_ready", 10.0),
                            ),
                            buff_name="amplify_buff",
                            buff_duration=10.0,
                            setup_skills=("e", "r"),
                        ),
                    ),
                ),
                TaskMethod(
                    "morwyn.qs_warmup",
                    "Morwyn",
                    lambda c, b: (
                        *quickswap_warmup_steps(),
                        self._finish_step(
                            "finish_morwyn_qs_warmup",
                            (("morwyn.warmup_done", 8.0),),
                            wait_switch_target="Mitty",
                        ),
                    ),
                    condition=lambda c, b: self._phase == "morwyn_warmup",
                    priority=10,
                ),
                TaskMethod("morwyn.qs_burst", "Morwyn", lambda c, b: self._plan_morwyn_qs_turn(b)),
                self._support_method(
                    "morwyn.qs_starborn",
                    "Starborn",
                    RoleAmplifyBehavior,
                    "morwyn.wind_ready",
                    lambda b: (
                        self._skill("q", "morwyn_qs_starborn_q", require_ready=True),
                        act_char(
                            "starborn_e",
                            uninterruptible=True,
                            interrupt_block=InterruptKind.PREEMPT,
                            condition=lambda c2, b2: b2.skill_ready("e"),
                            on_fail="skip",
                            name="morwyn_qs_starborn_e",
                        ),
                        act_char(
                            "starborn_r",
                            uninterruptible=True,
                            interrupt_block=InterruptKind.PREEMPT,
                            condition=lambda c2, b2: b2.skill_ready("r"),
                            on_fail="skip",
                            name="morwyn_qs_starborn_r",
                        ),
                        act_char("starborn_mark_outro", on_fail="skip", name="morwyn_qs_starborn_outro"),
                    ),
                    setup_skills=("e", "r"),
                ),
            )
        if self._mode == "mitty_wind_alt":
            return (
                self._support_method(
                    "morwyn.alt_mitty",
                    "Mitty",
                    RoleAmplifyBehavior,
                    "morwyn.mitty_ready",
                    lambda b: cast(MittyBehavior, b).setup_steps("morwyn_alt_mitty", include_e=True),
                    setup_skills=("e", "r"),
                ),
                TaskMethod(
                    "morwyn.alt_wind",
                    ("Lily", "LanXiangzi"),
                    lambda c, b: self._wind_steps("morwyn_alt", c.char_name, b),
                ),
            )
        return (
            self._support_method(
                "morwyn.duo_mitty",
                "Mitty",
                RoleAmplifyBehavior,
                "morwyn.mitty_ready",
                lambda b: cast(MittyBehavior, b).setup_steps("morwyn_duo_mitty", include_e=True),
                setup_skills=("e", "r"),
            ),
        )

    def get_axis_rules(self) -> Sequence[AxisRule]:
        disabled = self._disabled_ally_rules()
        if self._mode == "mitty_starborn":
            assert self._core is not None
            stay_sustain = AxisRule(
                name="morwyn.qs_stay_sustain",
                event="morwyn.rotation_ended",
                source_index=self._core.index,
                condition=lambda c, e: (
                    self._core is not None
                    and c.get_current_char() is self._core.char
                    and self._should_morwyn_stay_sustain()
                ),
                action=lambda c, e: setattr(self, "_phase", "morwyn_sustain"),
                switch=False,
                stay=True,
                consume_events=("morwyn.rotation_ended", self.MITTY_SETUP_DONE, "role.dps_done"),
                priority=42,
            )
            specs = (
                TransitionSpec(
                    "morwyn.qs_mitty_e_to_morwyn",
                    "morwyn.qs_mitty_e",
                    "Mitty",
                    "Morwyn",
                    phase="morwyn_warmup",
                    priority=45,
                    extra_consume=(self.MITTY_SETUP_DONE,),
                ),
                TransitionSpec(
                    "morwyn.qs_warmup_to_mitty",
                    "morwyn.warmup_done",
                    "Morwyn",
                    "Mitty",
                    phase="mitty_setup",
                    priority=45,
                ),
                TransitionSpec(
                    "morwyn.qs_warmup_to_starborn",
                    "morwyn.warmup_done",
                    "Morwyn",
                    "Starborn",
                    phase="mitty_setup",
                    priority=40,
                ),
                TransitionSpec(
                    "morwyn.qs_mitty_to_starborn",
                    "morwyn.mitty_ready",
                    "Mitty",
                    "Starborn",
                    phase="starborn_setup",
                    priority=45,
                    when=self._starborn_has_useful_turn,
                    extra_consume=("role.amplify_ready",),
                ),
                TransitionSpec(
                    "morwyn.qs_mitty_to_morwyn",
                    "morwyn.mitty_ready",
                    "Mitty",
                    "Morwyn",
                    phase="morwyn_burst_partial",
                    priority=35,
                    extra_consume=(self.MITTY_SETUP_DONE, "role.amplify_ready"),
                ),
                TransitionSpec(
                    "morwyn.qs_full_setup_to_morwyn",
                    "morwyn.wind_ready",
                    "Starborn",
                    "Morwyn",
                    phase="morwyn_burst",
                    priority=45,
                    when=lambda: self._phase == "starborn_setup",
                    extra_consume=(self.MITTY_SETUP_DONE, "role.amplify_ready"),
                    setup_events=(self.MITTY_SETUP_DONE, "morwyn.wind_ready"),
                    within=10.0,
                    partial_name="morwyn.qs_starborn_to_morwyn",
                    partial_phase="morwyn_burst_partial",
                    partial_priority=40,
                ),
                TransitionSpec(
                    "morwyn.qs_ended_to_mitty",
                    "morwyn.rotation_ended",
                    "Morwyn",
                    "Mitty",
                    phase="idle",
                    priority=45,
                    when=self._mitty_has_useful_turn,
                    extra_consume=(self.MITTY_SETUP_DONE, "role.dps_done"),
                ),
                TransitionSpec(
                    "morwyn.qs_ended_to_starborn",
                    "morwyn.rotation_ended",
                    "Morwyn",
                    "Starborn",
                    phase="starborn_setup",
                    priority=43,
                    when=self._starborn_has_useful_turn,
                    extra_consume=(self.MITTY_SETUP_DONE, "role.dps_done"),
                ),
                TransitionSpec(
                    "morwyn.qs_ended_to_mitty_fallback",
                    "morwyn.rotation_ended",
                    "Morwyn",
                    "Mitty",
                    phase="idle",
                    priority=35,
                    when=lambda: not self._should_morwyn_stay_sustain(),
                    extra_consume=(self.MITTY_SETUP_DONE, "role.dps_done"),
                ),
                TransitionSpec(
                    "morwyn.qs_ended_to_starborn_fallback",
                    "morwyn.rotation_ended",
                    "Morwyn",
                    "Starborn",
                    phase="idle",
                    priority=30,
                    when=lambda: not self._should_morwyn_stay_sustain(),
                    extra_consume=(self.MITTY_SETUP_DONE, "role.dps_done"),
                ),
            )
            return (*disabled, stay_sustain, *self._compile_transitions(specs))

        if self._mode == "mitty_wind_alt":
            assert self._core is not None
            wind_char = self.combat.has_char("Lily") or self.combat.has_char("LanXiangzi")
            assert wind_char is not None
            w = wind_char.char_name
            stay_sustain = AxisRule(
                name="morwyn.alt_stay_sustain",
                event="morwyn.rotation_ended",
                source_index=self._core.index,
                condition=lambda c, e: (
                    self._core is not None
                    and c.get_current_char() is self._core.char
                    and not self._mitty_has_useful_turn()
                    and not self._wind_has_useful_turn(w)
                ),
                action=lambda c, e: setattr(self, "_phase", "morwyn_sustain"),
                switch=False,
                stay=True,
                consume_events=("morwyn.rotation_ended", "role.dps_done"),
                priority=42,
            )
            specs = (
                TransitionSpec(
                    "morwyn.alt_mitty_to_wind",
                    "morwyn.mitty_ready",
                    "Mitty",
                    w,
                    when=lambda wn=w: self._wind_has_useful_turn(wn),
                    extra_consume=("role.amplify_ready",),
                ),
                TransitionSpec(
                    "morwyn.alt_mitty_to_morwyn",
                    "morwyn.mitty_ready",
                    "Mitty",
                    "Morwyn",
                    priority=35,
                    extra_consume=("role.amplify_ready",),
                ),
                TransitionSpec(
                    "morwyn.alt_wind_to_morwyn", "morwyn.wind_ready", w, "Morwyn", extra_consume=("role.amplify_ready",)
                ),
                TransitionSpec(
                    "morwyn.alt_morwyn_to_mitty",
                    "morwyn.rotation_ended",
                    "Morwyn",
                    "Mitty",
                    when=self._mitty_has_useful_turn,
                    extra_consume=("role.dps_done",),
                ),
                TransitionSpec(
                    "morwyn.alt_morwyn_to_wind",
                    "morwyn.rotation_ended",
                    "Morwyn",
                    w,
                    priority=35,
                    when=lambda wn=w: self._wind_has_useful_turn(wn),
                    extra_consume=("role.dps_done",),
                ),
            )
            return (*disabled, stay_sustain, *self._compile_transitions(specs))

        if self._mode == "mitty_duo":
            specs = (
                TransitionSpec(
                    "morwyn.duo_mitty_to_morwyn",
                    "morwyn.mitty_ready",
                    "Mitty",
                    "Morwyn",
                    extra_consume=("role.amplify_ready",),
                ),
                TransitionSpec(
                    "morwyn.duo_morwyn_to_mitty",
                    "morwyn.rotation_ended",
                    "Morwyn",
                    "Mitty",
                    extra_consume=("role.dps_done",),
                ),
            )
            return (*disabled, *self._compile_transitions(specs))

        return (
            *disabled,
            *self._build_generic_role_rules(prefix="morwyn", core_event="morwyn.rotation_ended", dual_dps_mode="relay"),
        )
