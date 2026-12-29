"""红宝石专属队伍轴（HTN 任务分解 + 声明式交接转换表）。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from src.char.faridah import FaridahBehavior
from src.char.luruka import LurukaBehavior
from src.char.roles import RoleEndowBehavior
from src.combat.combat_events import InterruptKind

from ..actions import act_char, act_normal
from ..htn import TaskMethod, TransitionSpec
from ..rules import AxisRule
from .base import TeamAxis

if TYPE_CHECKING:
    from src.char.base_char import BaseChar
    from src.char.behavior import BaseBehavior
    from src.combat.combat import Combat


class RubyTeamAxis(TeamAxis):
    core_character = "Ruby"
    priority = 20

    BREAKERS = ("Faridah", "Cathbelle", "Abby")
    BREAK_SUPPORTS = ("Luruka", "Starborn", "LanXiangzi", "Pengpeng", "Anais")
    FIRE_SUPPLIERS = ("HanYouyou", "Terara")
    FIRE_SUPPORTS = ("Starborn", "Anais")

    def __init__(self, combat: Combat, behaviors: dict[int, BaseBehavior]) -> None:
        super().__init__(combat, behaviors)
        self._mode, self._pair = self._resolve_team_pair()

    @classmethod
    def matches(cls, combat: Combat, behaviors: dict[int, BaseBehavior]) -> bool:
        if combat.has_char("Ruby") is None:
            return False
        return not any(combat.has_char(name) is not None for name in ("Peipei", "Morwyn", "TushanXiaoyu"))

    def max_field_duration_for(self, current: BaseChar) -> float | None:
        return 40.0

    def _resolve_team_pair(self) -> tuple[str, tuple[BaseBehavior, BaseBehavior] | None]:
        teammates = {char.char_name: char for char in self.combat.chars if char.char_name != "Ruby"}
        if len(teammates) == 2:
            for breaker in self.BREAKERS:
                if breaker in teammates:
                    for support in self.BREAK_SUPPORTS:
                        if support in teammates:
                            return "break_team", (
                                self.behaviors[teammates[support].index],
                                self.behaviors[teammates[breaker].index],
                            )
            for supplier in self.FIRE_SUPPLIERS:
                if supplier in teammates:
                    for support in self.FIRE_SUPPORTS:
                        if support in teammates:
                            return "fire_team", (
                                self.behaviors[teammates[supplier].index],
                                self.behaviors[teammates[support].index],
                            )
        return "generic_roles", None

    def choose_opener(self) -> BaseChar | None:
        if self._mode in ("break_team", "fire_team") and self._pair is not None:
            return self._pair[0].char
        allies = self._allies_sorted()
        return allies[0].char if allies else self._core.char if self._core else None

    def _plan_faridah(self, behavior: BaseBehavior):
        if isinstance(behavior, FaridahBehavior):
            behavior._qte_followup_active = False
            behavior._e_followup_active = False
            behavior._did_skill_this_turn = False
            return (
                self._skill("q", "ruby_faridah_q", require_ready=True),
                act_char(
                    "cast_burst",
                    interrupt_block=InterruptKind.PREEMPT,
                    condition=lambda c2, b2: b2._should_cast_r_before_e(),
                    on_fail="skip",
                    name="ruby_faridah_pre_r",
                ),
                *behavior._e_pursuit_steps(
                    "ruby_faridah_e_pursuit",
                    condition=lambda c2, b2: b2.skill_ready("e"),
                ),
                act_char(
                    "cast_burst",
                    interrupt_block=InterruptKind.PREEMPT,
                    condition=lambda c2, b2: b2.skill_ready("r"),
                    on_fail="skip",
                    name="ruby_faridah_post_r",
                ),
                # 若刚完成 E->R 且需为红宝石保雷印记，仅补不耗印记的第 1 段追击叠扬翼，避免 4A 落入 E 的 2s 追击窗偷吃雷印记。
                act_char(
                    "pursuit_hit",
                    condition=lambda c2, b2: (
                        b2._did_skill_this_turn and not b2._e_followup_active and not c2.state.boss.broken
                    ),
                    on_fail="skip",
                    name="ruby_faridah_safe_pursuit1",
                ),
                act_normal(
                    4,
                    interval=behavior.char.ATTACK_INTERVAL,
                    condition=lambda c2, b2: not b2._did_skill_this_turn and not c2.state.boss.broken,
                    on_fail="skip",
                    name="ruby_faridah_normal",
                ),
                *behavior._pursuit_chain_steps(
                    "ruby_faridah_post_pursuit",
                    chains=FaridahBehavior.PURSUIT_CHAIN_COUNT,
                    condition=lambda c2, b2: not b2._did_skill_this_turn and not c2.state.boss.broken,
                    on_fail="skip",
                ),
                self._finish_step("finish_ruby_faridah", (("ruby.support_done", 10.0), ("role.break_done", 10.0))),
            )
        return (
            *self._skills("ruby_faridah", "qre"),
            act_normal(4, interval=0.2, name="ruby_faridah_follow_up"),
            self._finish_step("finish_ruby_faridah", (("ruby.support_done", 10.0), ("role.break_done", 10.0))),
        )

    def _support_has_useful_turn(self, support: BaseBehavior) -> bool:
        if isinstance(support, LurukaBehavior):
            return support.has_useful_turn()
        if support.char_name in ("Starborn", "Anais", "LanXiangzi", "Pengpeng"):
            return self._support_available(support.char, "ruby_support")
        return True

    def _plan_generic_support(self, current: BaseChar, behavior: BaseBehavior):
        is_endow = isinstance(behavior, RoleEndowBehavior)
        buff_name = "endow_buff" if is_endow else "amplify_buff"
        buff_dur = 12.0 if is_endow else 10.0
        role_event = "role.endow_ready" if is_endow else "role.amplify_ready"
        return (
            *self._support_skills(behavior, "ruby_support", f"ruby_{current.char_name}"),
            self._finish_step(
                f"finish_ruby_{current.char_name}",
                (("ruby.support_done", buff_dur), (role_event, buff_dur)),
                buff_name=buff_name,
                buff_duration=buff_dur,
                setup_skills=("e", "r"),
            ),
        )

    def get_htn_methods(self) -> Sequence[TaskMethod]:
        if self._mode == "generic_roles":
            return (self._ally_method("ruby.generic_ally"),)
        return (
            self._support_method(
                "ruby.luruka",
                "Luruka",
                RoleEndowBehavior,
                "ruby.support_done",
                lambda b: (
                    self._skill("q", "ruby_luruka_q", require_ready=True),
                    *LurukaBehavior.support_steps("ruby_luruka"),
                ),
                setup_skills=("e",),
                priority=10,
            ),
            TaskMethod("ruby.faridah", "Faridah", lambda c, b: self._plan_faridah(b), priority=10),
            TaskMethod(
                "ruby.terara",
                "Terara",
                lambda c, b: (
                    *self._skills("ruby_terara", "qe"),
                    self._skill("r", "ruby_terara_r", condition=lambda c2, b2: c2.state.element_marks["fire"] >= 4),
                    self._finish_step(
                        "finish_ruby_terara", (("ruby.supplier_done", 10.0), ("ruby.support_done", 10.0))
                    ),
                ),
                priority=10,
            ),
            TaskMethod(
                "ruby.hanyouyou",
                "HanYouyou",
                lambda c, b: (
                    *self._skills("ruby_hanyouyou", "qer"),
                    self._finish_step(
                        "finish_ruby_hanyouyou",
                        (("ruby.supplier_done", 10.0), ("ruby.support_done", 10.0), ("role.amplify_ready", 10.0)),
                        buff_name="amplify_buff",
                        buff_duration=10.0,
                        setup_skills=("e", "r"),
                    ),
                ),
                priority=10,
            ),
            TaskMethod(
                "ruby.support_qer",
                ("Starborn", "Anais", "LanXiangzi", "Pengpeng"),
                self._plan_generic_support,
                priority=10,
            ),
            self._ally_method("ruby.ally_fallback"),
        )

    def get_axis_rules(self) -> Sequence[AxisRule]:
        disabled = self._disabled_ally_rules()
        if self._mode == "break_team" and self._pair is not None:
            support, breaker = self._pair
            s_name, b_name = support.char_name, breaker.char_name
            specs = (
                TransitionSpec(
                    "ruby.bt_sup_to_break",
                    "ruby.support_done",
                    s_name,
                    b_name,
                    unbroken=True,
                    extra_consume=(support.DONE_EVENT,),
                ),
                TransitionSpec(
                    "ruby.bt_sup_to_ruby",
                    "ruby.support_done",
                    s_name,
                    "Ruby",
                    priority=35,
                    extra_consume=(support.DONE_EVENT,),
                ),
                TransitionSpec(
                    "ruby.bt_break_to_ruby",
                    ("ruby.support_done", "role.break_done"),
                    b_name,
                    "Ruby",
                    consume=("ruby.support_done", "role.break_done"),
                ),
                TransitionSpec(
                    "ruby.bt_ruby_to_sup",
                    "ruby.rotation_ended",
                    "Ruby",
                    s_name,
                    priority=42,
                    when=lambda: self._support_has_useful_turn(support),
                    extra_consume=("role.dps_done",),
                ),
                TransitionSpec(
                    "ruby.bt_ruby_to_break",
                    "ruby.rotation_ended",
                    "Ruby",
                    b_name,
                    priority=38,
                    extra_consume=("role.dps_done",),
                ),
                TransitionSpec(
                    "ruby.bt_ruby_to_sup_fallback",
                    "ruby.rotation_ended",
                    "Ruby",
                    s_name,
                    priority=32,
                    extra_consume=("role.dps_done",),
                ),
            )
            return (
                *disabled,
                *self._build_break_rules(
                    prefix="ruby.bt",
                    consume=("boss.broken", "ruby.support_done", "role.break_done"),
                    allow_dual_burst=False,
                ),
                *self._compile_transitions(specs),
            )

        if self._mode == "fire_team" and self._pair is not None:
            supplier, support = self._pair
            p_name, s_name = supplier.char_name, support.char_name
            specs = (
                TransitionSpec(
                    "ruby.ft_supplier_to_sup",
                    "ruby.supplier_done",
                    p_name,
                    s_name,
                    consume=("ruby.supplier_done", "ruby.support_done", supplier.DONE_EVENT),
                ),
                TransitionSpec(
                    "ruby.ft_supplier_to_ruby",
                    "ruby.supplier_done",
                    p_name,
                    "Ruby",
                    priority=35,
                    consume=("ruby.supplier_done", "ruby.support_done", supplier.DONE_EVENT),
                ),
                TransitionSpec(
                    "ruby.ft_sup_to_ruby", "ruby.support_done", s_name, "Ruby", extra_consume=(support.DONE_EVENT,)
                ),
                TransitionSpec(
                    "ruby.ft_ruby_to_supplier", "ruby.rotation_ended", "Ruby", p_name, extra_consume=("role.dps_done",)
                ),
                TransitionSpec(
                    "ruby.ft_ruby_to_sup",
                    "ruby.rotation_ended",
                    "Ruby",
                    s_name,
                    priority=35,
                    extra_consume=("role.dps_done",),
                ),
            )
            return (*disabled, *self._compile_transitions(specs))

        return (
            *disabled,
            *self._build_generic_role_rules(prefix="ruby", core_event="ruby.rotation_ended", dual_dps_mode="relay"),
        )
