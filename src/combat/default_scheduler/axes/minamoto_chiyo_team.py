"""源千代专属队伍轴（HTN 任务分解 + 声明式交接转换表）。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

from src.char.abby import AbbyBehavior
from src.char.cathbelle import CathbelleBehavior
from src.char.faridah import FaridahBehavior
from src.char.luruka import LurukaBehavior
from src.char.minamoto_chiyo import MinamotoChiyoBehavior
from src.char.roles import RoleBreakBehavior
from src.char.starborn import StarbornBehavior
from src.combat.combat_events import InterruptKind

from ..actions import ActionStep, act_char, act_custom, act_normal, act_sleep
from ..htn import TaskMethod, TransitionSpec
from ..rules import AxisRule
from ..tags import TAG_ACTION_NO_BREAK_INSERT, TAG_ACTION_OPEN_SPEND, TAG_ACTION_REFILL_E, TAG_BOSS_BROKEN
from .base import TeamAxis

if TYPE_CHECKING:
    from src.char.base_char import BaseChar
    from src.char.behavior import BaseBehavior
    from src.combat.combat import Combat
    from src.combat.combat_events import CombatEvent

    from ..scheduler import DefaultScheduler


# 模式名对应事件前缀、辅助角色及完成事件后缀，顺序即匹配优先级。
_CATH_TEAMS = {
    "cathbelle_lanxiangzi": ("cl", "LanXiangzi", "lan"),
    "cathbelle_luruka": ("ck", "Luruka", "luruka"),
    "cathbelle_starborn": ("cs", "Starborn", "starborn"),
}


class MinamotoChiyoTeamAxis(TeamAxis):
    core_character = "MinamotoChiyo"
    custom_allies = ("Luruka", "Abby")
    axis_id = "MinamotoChiyoTeamAxis"
    display_name = "源千代队伍轴"
    priority = 20
    team_signature = ("MinamotoChiyo",)

    def __init__(self, combat: Combat, behaviors: dict[int, BaseBehavior]) -> None:
        super().__init__(combat, behaviors)
        assert isinstance(self._core, MinamotoChiyoBehavior)
        self._chiyo = self._core
        self._mode = self._resolve_mode()
        self._chiyo.break_extension = 4.0 if self._mode == "abby_starborn" else 0.0
        if self._mode == "abby_starborn":
            cast(StarbornBehavior, self._member("Starborn")).use_fury_heavy = True
        self._phase = "cathbelle_open" if self._mode in _CATH_TEAMS else "chiyo_burst"
        self._luruka_break_r_active = False
        self._luruka_break_r_epoch: int | None = None
        self._cath_break_r_active = False
        self._cath_break_r_epoch: int | None = None
        self._abby_break_r_active = False
        self._abby_break_r_epoch: int | None = None

    @classmethod
    def matches(cls, combat: Combat, behaviors: dict[int, BaseBehavior]) -> bool:
        return combat.has_char(cls.core_character) is not None and all(
            combat.has_char(name) is None for name in ("TushanXiaoyu", "Morwyn", "Peipei", "Ruby", "Shalle")
        )

    def _resolve_mode(self) -> str:
        if self.combat.has_char("Abby") is not None and self.combat.has_char("Starborn") is not None:
            return "abby_starborn"
        if self.combat.has_char("Cathbelle") is not None:
            for mode, (_, support, _) in _CATH_TEAMS.items():
                if self.combat.has_char(support) is not None:
                    return mode
        return "generic_roles"

    def _allies_sorted(self) -> list[BaseBehavior]:
        allies = super()._allies_sorted()
        # 阿比也能吃到辉映与离场增益。其他破坏位沿用先破坏、再增幅的顺序。
        if (
            self._mode != "abby_starborn"
            and len(allies) == 2
            and allies[0].char_name == "Starborn"
            and isinstance(allies[1], RoleBreakBehavior)
        ):
            allies.reverse()
        return allies

    def choose_opener(self) -> BaseChar | None:
        if self.combat.state.boss.broken:
            return self._chiyo.char
        if self._mode in _CATH_TEAMS:
            return self.combat.has_char("Cathbelle")
        for ally in self._allies_sorted():
            if ally.can_execute_role_turn(check_switch_cd=not ally.is_current_char):
                return ally.char
        return self._chiyo.char

    def on_switch_out(self, char: BaseChar) -> None:
        super().on_switch_out(char)
        if (char.char_name == "Abby" and self._phase == "abby_break_pursuit") or (
            char.char_name == "Cathbelle" and self._phase == "cathbelle_break_pursuit"
        ):
            self._phase = "chiyo_burst"

    def _cath_break_pursuit_ready(self, c: Combat) -> bool:
        if self._mode not in _CATH_TEAMS:
            return False
        cath_char = self.combat.has_char("Cathbelle")
        cath_beh = self.behaviors.get(cath_char.index) if cath_char is not None else None
        if not isinstance(cath_beh, CathbelleBehavior):
            return False
        return (
            c.state.boss.broken
            and cath_beh.pursuit_stacks() < 5
            and self._cached_r_ready(c, cath_beh)
            and cath_beh._estimated_mark_spend(2) >= 2
        )

    def _setup_events(self) -> tuple[str, ...]:
        if self._mode in _CATH_TEAMS:
            code, _, _ = _CATH_TEAMS[self._mode]
            return (f"chiyo.{code}_chiyo_w1_done", f"chiyo.{code}_buff_ready")
        return ()

    def _plan_abby_break_pursuit(self) -> tuple[ActionStep, ...]:
        return (
            act_char(
                "cast_burst",
                interrupt_block=InterruptKind.ALL,
                condition=lambda c, b: c.state.boss.broken and b.skill_ready("r"),
                on_fail="skip",
                name="chiyo_abby_break_r",
            ),
            self._finish_step(
                "finish_chiyo.abby_break_pursuit_done",
                (("chiyo.abby_break_pursuit_done", 8.0), ("role.break_done", 8.0)),
            ),
        )

    def _plan_cathbelle_break_pursuit(self, code: str) -> tuple[ActionStep, ...]:
        def _need_heavy3(c: Combat, b: BaseBehavior) -> bool:
            assert isinstance(b, CathbelleBehavior)
            return (
                b._r_casted_for_heavy
                and c.state.boss.broken
                and b.pursuit_stacks() < b.PURSUIT_CAP
                and b._estimated_mark_spend(2) >= 1
            )

        return (
            act_char(
                "cast_r_for_heavy",
                interrupt_block=InterruptKind.ALL,
                condition=lambda c, b: c.state.boss.broken and b.skill_ready("r"),
                on_fail="skip",
                name="chiyo_cath_break_r",
            ),
            act_sleep(
                CathbelleBehavior.ULT_AXE_LAND_DELAY,
                condition=_need_heavy3,
                name="chiyo_cath_break_axe_land",
            ),
            act_char(
                "heavy_hold",
                heavy_kind=3,
                switch_cancel=True,
                preserve_dark=False,
                condition=_need_heavy3,
                interrupt_block=InterruptKind.PREEMPT | InterruptKind.FRAME_ACTION,
                on_fail="skip",
                name="chiyo_cath_break_heavy3",
            ),
            self._finish_step(
                f"finish_chiyo.{code}_cath_break_pursuit_done",
                ((f"chiyo.{code}_cath_break_pursuit_done", 8.0),),
            ),
        )

    def _plan_cathbelle_ult(self, code: str) -> tuple[ActionStep, ...]:
        steps: list[ActionStep] = []
        if code == "ck":
            steps.append(self._skill("q", "chiyo_ck_ult_q"))
        steps.extend(
            (
                act_char("cast_r_for_heavy", interrupt_block=InterruptKind.ALL, on_fail="skip", name="chiyo_cath_r"),
                act_sleep(
                    CathbelleBehavior.ULT_AXE_LAND_DELAY,
                    condition=lambda c, b: b._r_casted_for_heavy,
                    name="chiyo_axe_land",
                ),
                act_custom(
                    lambda c, b: (
                        b.char.wait_action(max(0.0, CathbelleBehavior.ENTRY_CANCEL_SETTLE - b.turn_elapsed()))
                        if b.entry_triggered_this_turn() and b.turn_elapsed() < CathbelleBehavior.ENTRY_CANCEL_SETTLE
                        else True
                    ),
                    condition=lambda c, b: (
                        not b._r_casted_for_heavy
                        and b.entry_triggered_this_turn()
                        and b.turn_elapsed() < CathbelleBehavior.ENTRY_CANCEL_SETTLE
                    ),
                    on_fail="skip",
                    name="chiyo_cath_entry_settle",
                ),
                act_normal(
                    4,
                    condition=lambda c, b: not b._r_casted_for_heavy,
                    on_fail="skip",
                    name="chiyo_cath_n4",
                ),
                act_char(
                    "heavy_hold",
                    heavy_kind=3,
                    switch_cancel=True,
                    preserve_dark=False,
                    interrupt_block=InterruptKind.PREEMPT | InterruptKind.FRAME_ACTION,
                    on_fail="skip",
                    name="chiyo_cath_heavy3",
                ),
                self._finish_step(f"finish_chiyo.{code}_cath_ult_done", ((f"chiyo.{code}_cath_ult_done", 8.0),)),
            )
        )
        return tuple(steps)

    def _plan_cathbelle_open_or_break(self, code: str) -> tuple[ActionStep, ...]:
        breaking = self._phase == "cathbelle_break"
        stage = "break" if breaking else "open"
        steps: list[ActionStep] = [
            act_char(
                "cast_e_for_heavy",
                interrupt_block=InterruptKind.PREEMPT | InterruptKind.FRAME_ACTION,
                condition=lambda c, b: b.skill_ready("e"),
                on_fail="skip",
                name=f"chiyo_cath_{stage}_e",
            )
        ]
        if breaking and code != "ck":
            steps.append(self._skill("q", "chiyo_cath_break_q", require_ready=True))
        events: tuple[tuple[str, float], ...] = (
            ((f"chiyo.{code}_cath_break_done", 10.0), ("role.break_done", 10.0))
            if breaking
            else ((f"chiyo.{code}_cath_open_done", 8.0),)
        )
        steps.extend(
            (
                act_char(
                    "heavy_hold",
                    heavy_kind=2,
                    preserve_dark=False,
                    interrupt_block=InterruptKind.PREEMPT | InterruptKind.FRAME_ACTION,
                    on_fail="skip",
                    name=f"chiyo_cath_{stage}_heavy2",
                ),
                self._finish_step(
                    f"finish_chiyo.{code}_cath_{stage}_done",
                    events,
                    wait_switch_target="MinamotoChiyo" if breaking else None,
                ),
            )
        )
        return tuple(steps)

    def _finish_luruka(self, name: str) -> ActionStep:
        return self._finish_step(
            name,
            (("chiyo.ck_luruka_done", 12.0), ("role.endow_ready", 12.0)),
            buff_name="endow_buff",
            buff_duration=12.0,
            marker=("chiyo.ck_buff_ready", 12.0),
            setup_skills=("e",),
        )

    def _plan_luruka(self) -> tuple[ActionStep, ...]:
        return (
            LurukaBehavior.spirit_step("chiyo_spirits"),
            LurukaBehavior.half_heavy_step("chiyo_half_heavy"),
            *self._skills("chiyo_ck", "qr", ready="qr"),
            self._finish_luruka("finish_chiyo.ck_luruka_done"),
        )

    def _plan_starborn(self, *, setup: bool = False) -> tuple[ActionStep, ...]:
        events = (("role.amplify_ready", 10.0),)
        if setup:
            events += (("chiyo.cs_starborn_done", 10.0),)
        return (
            *self._skills("chiyo_cs", "qer", ready="qer"),
            self._finish_step(
                "finish_chiyo.cs_starborn_done" if setup else "finish_starborn",
                events,
                buff_name="amplify_buff",
                buff_duration=10.0,
                marker=("chiyo.cs_buff_ready", 12.0) if setup else None,
                setup_skills=("e",),
            ),
        )

    def _can_chiyo_stay_broken(self) -> bool:
        core = self._chiyo
        if (
            not self.combat.state.boss.broken
            or not core.is_current_char
            or core.turn_timed_out()
            or core._broken_stays >= 1
            or core._e_was_ready_at_extend
        ):
            return False
        return core.skill_ready("e") or core.skill_ready("r")

    def _plan_cath_chiyo_burst(self) -> tuple[ActionStep, ...]:
        if self._phase == "chiyo_broken_extend":
            self._chiyo._broken_stays += 1
            self._phase = "chiyo_burst"
        return self._chiyo.burst_rotation(
            reserve_r=self._phase == "chiyo_burst_partial" or not self.combat.state.boss.broken,
            spend_first=True,
        )

    def _ally_plan(self, behavior: BaseBehavior) -> Sequence[ActionStep] | None:
        ally = behavior
        if isinstance(ally, FaridahBehavior):
            return ally.plan_actions(quick_swap=True)
        if ally.char_name == "Starborn":
            return self._plan_starborn()
        return super()._ally_plan(ally)

    def get_htn_methods(self) -> Sequence[TaskMethod]:
        if self._mode == "abby_starborn":

            def setup(current: BaseChar, behavior: BaseBehavior) -> Sequence[ActionStep] | None:
                core_ready = self._chiyo.can_take_turn()
                if isinstance(behavior, AbbyBehavior):
                    # 源千代有星决可接时，阿比追加三段蓄力争取破防。其余回合聚怪后尽快交还输出。
                    burst = self.combat.state.boss.present and self.combat.slot_state(self._chiyo.char).burst_ready
                    return behavior.plan_actions(
                        quick_swap=core_ready and not burst,
                        reserve_r_for_boss=core_ready,
                    )
                if isinstance(behavior, StarbornBehavior):
                    return behavior.plan_actions(quick_swap=core_ready and not behavior.can_use_fury_heavy())
                return None

            return (
                TaskMethod(
                    "chiyo.as_abby_break_pursuit",
                    "Abby",
                    lambda c, b: self._plan_abby_break_pursuit(),
                    condition=lambda c, b: self._phase == "abby_break_pursuit",
                    priority=15,
                ),
                TaskMethod("chiyo.as_abby", "Abby", setup),
                TaskMethod("chiyo.as_starborn", "Starborn", setup),
                TaskMethod(
                    "chiyo.as_burst",
                    "MinamotoChiyo",
                    lambda c, b: self._chiyo.sustained_rotation(),
                ),
            )
        if self._mode == "generic_roles":
            return (
                TaskMethod(
                    "chiyo.generic_first_turn_reserve",
                    "MinamotoChiyo",
                    lambda c, b: self._chiyo.burst_rotation(reserve_r=True),
                    condition=lambda c, b: (
                        self._chiyo.last_perform < 0
                        and any(isinstance(a, RoleBreakBehavior) for a in self._allies_sorted())
                    ),
                    priority=10,
                ),
                TaskMethod(
                    "chiyo.generic_abby_break_pursuit",
                    "Abby",
                    lambda c, b: self._plan_abby_break_pursuit(),
                    condition=lambda c, b: self._phase == "abby_break_pursuit",
                    priority=15,
                ),
                self._ally_method("chiyo.generic_ally"),
            )
        code, _, _ = _CATH_TEAMS[self._mode]
        return (
            TaskMethod(
                "chiyo.cath_warmup_1",
                "MinamotoChiyo",
                lambda c, b: self._chiyo.warmup_e_steps(
                    finish_event=f"chiyo.{code}_chiyo_w1_done",
                    ttl=12.0,
                    wait_switch_target="Cathbelle" if code == "ck" else None,
                ),
                condition=lambda c, b: not self.combat.state.boss.broken and self._phase == "chiyo_warmup_1",
                priority=20,
            ),
            TaskMethod(
                "chiyo.cath_warmup_2",
                "MinamotoChiyo",
                lambda c, b: self._chiyo.warmup_e_steps(
                    finish_event=f"chiyo.{code}_chiyo_w2_done",
                    follow_normals=0 if code == "ck" else 2,
                    dodge_cancel=code != "ck",
                    wait_switch_target="Cathbelle" if code in ("cl", "cs") else None,
                ),
                condition=lambda c, b: not self.combat.state.boss.broken and self._phase == "chiyo_warmup_2",
                priority=15,
            ),
            TaskMethod("chiyo.cath_burst", "MinamotoChiyo", lambda c, b: self._plan_cath_chiyo_burst()),
            TaskMethod(
                "chiyo.cath_lanxiangzi",
                "LanXiangzi",
                lambda c, b: (
                    *self._skills(f"chiyo_{code}", "erq", ready="erq"),
                    act_normal(
                        2,
                        condition=lambda c2, b2: not any(b2.skill_ready(k) for k in ("e", "r", "q")),
                        on_fail="skip",
                        name=f"chiyo_{code}_lan_filler",
                    ),
                    self._finish_step(
                        "finish_chiyo.cl_lan_done",
                        (("chiyo.cl_lan_done", 12.0), ("role.amplify_ready", 12.0)),
                        buff_name="amplify_buff",
                        buff_duration=12.0,
                        marker=("chiyo.cl_buff_ready", 12.0),
                        setup_skills=("e", "r"),
                    ),
                ),
            ),
            TaskMethod("chiyo.cath_luruka", "Luruka", lambda c, b: self._plan_luruka()),
            TaskMethod("chiyo.cath_starborn", "Starborn", lambda c, b: self._plan_starborn(setup=True)),
            TaskMethod(
                "chiyo.cath_break_pursuit",
                "Cathbelle",
                lambda c, b: self._plan_cathbelle_break_pursuit(code),
                condition=lambda c, b: self._phase == "cathbelle_break_pursuit",
                priority=15,
            ),
            TaskMethod(
                "chiyo.cath_ult",
                "Cathbelle",
                lambda c, b: self._plan_cathbelle_ult(code),
                condition=lambda c, b: self._phase == "cathbelle_ult",
                priority=10,
            ),
            TaskMethod("chiyo.cath_open_or_break", "Cathbelle", lambda c, b: self._plan_cathbelle_open_or_break(code)),
        )

    def _chiyo_consume(self, event: str, source: BaseBehavior, target: BaseBehavior, phase: str) -> tuple[str, ...]:
        consume: tuple[str, ...] = (event,)
        if event == self._chiyo.ROTATION_DONE or event.endswith(
            ("_lan_done", "_luruka_done", "_starborn_done", "_cath_break_done")
        ):
            consume += (source.DONE_EVENT,)
        setup = self._setup_events()
        if setup and event == setup[0] and target is not self._chiyo:
            return setup[1:]
        if phase in ("chiyo_burst", "chiyo_burst_partial") or event == self._chiyo.ROTATION_DONE:
            consume += tuple(name for name in setup if name not in consume)
        return consume

    def _cath_rules(self) -> tuple[AxisRule, ...]:
        code, sup, suffix = _CATH_TEAMS[self._mode]
        buff_phase = f"{sup.lower()}_buff"
        core = self._chiyo
        open_done = f"chiyo.{code}_cath_open_done"
        w1 = f"chiyo.{code}_chiyo_w1_done"
        w2 = f"chiyo.{code}_chiyo_w2_done"
        buff_done = f"chiyo.{code}_{suffix}_done"
        ult = f"chiyo.{code}_cath_ult_done"
        broken = f"chiyo.{code}_cath_break_done"
        break_pursuit = f"chiyo.{code}_cath_break_pursuit_done"
        setup = self._setup_events()

        warmup_replace = AxisRule(
            name="chiyo.warmup_to_burst",
            event=("boss.broken", w1, w2),
            switch=False,
            condition=lambda c, e: (
                c.state.boss.broken
                and core.is_current_char
                and self._phase in ("chiyo_warmup_1", "chiyo_warmup_2")
                and not (
                    self._cath_break_pursuit_ready(c)
                    and (cath_char := self.combat.has_char("Cathbelle")) is not None
                    and self._can_switch_to(c, cath_char)
                )
            ),
            consume_events=("boss.broken", w2, *setup),
            action=lambda c, e: setattr(self, "_phase", "chiyo_burst"),
            steps=core.burst_rotation(spend_first=True),
            step_mode="replace",
            priority=50,
        )

        stay_broken = AxisRule(
            name=f"chiyo.{code}_stay_broken",
            event=core.ROTATION_DONE,
            source_index=core.index,
            condition=lambda c, e: self._can_chiyo_stay_broken(),
            action=lambda c, e: setattr(self, "_phase", "chiyo_broken_extend"),
            switch=False,
            stay=True,
            consume_events=(core.ROTATION_DONE, core.DONE_EVENT),
            priority=45,
        )

        def _can_leave_broken_stay() -> bool:
            return self._phase != "chiyo_broken_extend" and not self._can_chiyo_stay_broken()

        specs: list[TransitionSpec] = [
            TransitionSpec(
                f"chiyo.{code}_break_pursuit_to_burst",
                break_pursuit,
                "Cathbelle",
                "MinamotoChiyo",
                phase="chiyo_burst",
                priority=50,
            ),
            TransitionSpec(
                f"chiyo.{code}_open_to_w1",
                open_done,
                "Cathbelle",
                "MinamotoChiyo",
                phase="chiyo_warmup_1",
                unbroken=True,
            ),
            TransitionSpec(
                f"chiyo.{code}_open_to_buff_fallback",
                open_done,
                "Cathbelle",
                sup,
                phase=buff_phase,
                priority=35,
                unbroken=True,
            ),
            TransitionSpec(
                f"chiyo.{code}_open_to_burst_broken",
                open_done,
                "Cathbelle",
                "MinamotoChiyo",
                phase="chiyo_burst",
                priority=35,
                when=lambda: self.combat.state.boss.broken,
            ),
            TransitionSpec(
                f"chiyo.{code}_ult_to_burst_broken",
                ult,
                "Cathbelle",
                "MinamotoChiyo",
                phase="chiyo_burst",
                priority=35,
                when=lambda: self.combat.state.boss.broken,
            ),
            TransitionSpec(
                f"chiyo.{code}_w2_to_break", w2, "MinamotoChiyo", "Cathbelle", phase="cathbelle_break", unbroken=True
            ),
            TransitionSpec(
                f"chiyo.{code}_w2_to_buff_fallback",
                w2,
                "MinamotoChiyo",
                sup,
                phase=buff_phase,
                priority=35,
                unbroken=True,
            ),
            TransitionSpec(
                f"chiyo.{code}_break_to_burst_full",
                broken,
                "Cathbelle",
                "MinamotoChiyo",
                phase="chiyo_burst",
                priority=45,
                setup_events=setup,
                within=12.0,
                partial_name=f"chiyo.{code}_break_to_burst_partial",
                partial_phase="chiyo_burst_partial",
                partial_priority=40,
            ),
            TransitionSpec(
                f"chiyo.{code}_break_to_buff_fallback", broken, "Cathbelle", sup, phase=buff_phase, priority=35
            ),
            TransitionSpec(
                f"chiyo.{code}_core_to_open",
                core.ROTATION_DONE,
                "MinamotoChiyo",
                "Cathbelle",
                phase="cathbelle_open",
                when=_can_leave_broken_stay,
            ),
            TransitionSpec(
                f"chiyo.{code}_core_to_buff_fallback",
                core.ROTATION_DONE,
                "MinamotoChiyo",
                sup,
                phase=buff_phase,
                priority=35,
                when=_can_leave_broken_stay,
            ),
        ]

        if code == "ck":
            specs.extend(
                (
                    TransitionSpec(
                        "chiyo.ck_w1_to_ult", w1, "MinamotoChiyo", "Cathbelle", phase="cathbelle_ult", unbroken=True
                    ),
                    TransitionSpec(
                        "chiyo.ck_w1_to_buff_fallback",
                        w1,
                        "MinamotoChiyo",
                        sup,
                        phase=buff_phase,
                        priority=35,
                        unbroken=True,
                    ),
                    TransitionSpec("chiyo.ck_ult_to_buff", ult, "Cathbelle", sup, phase=buff_phase, unbroken=True),
                    TransitionSpec(
                        "chiyo.ck_ult_to_w2_fallback",
                        ult,
                        "Cathbelle",
                        "MinamotoChiyo",
                        phase="chiyo_warmup_2",
                        priority=35,
                        unbroken=True,
                    ),
                    TransitionSpec(
                        "chiyo.ck_buff_to_w2", buff_done, sup, "MinamotoChiyo", phase="chiyo_warmup_2", unbroken=True
                    ),
                    TransitionSpec(
                        "chiyo.ck_buff_to_burst_broken",
                        buff_done,
                        sup,
                        "MinamotoChiyo",
                        phase="chiyo_burst",
                        priority=35,
                        when=lambda: self.combat.state.boss.broken,
                    ),
                    TransitionSpec(
                        "chiyo.ck_buff_to_break_fallback",
                        buff_done,
                        sup,
                        "Cathbelle",
                        phase="cathbelle_break",
                        priority=35,
                        unbroken=True,
                    ),
                )
            )
        else:
            specs.extend(
                (
                    TransitionSpec(
                        f"chiyo.{code}_w1_to_buff", w1, "MinamotoChiyo", sup, phase=buff_phase, unbroken=True
                    ),
                    TransitionSpec(
                        f"chiyo.{code}_w1_to_ult_fallback",
                        w1,
                        "MinamotoChiyo",
                        "Cathbelle",
                        phase="cathbelle_ult",
                        priority=35,
                        unbroken=True,
                    ),
                    TransitionSpec(
                        f"chiyo.{code}_buff_to_ult", buff_done, sup, "Cathbelle", phase="cathbelle_ult", unbroken=True
                    ),
                    TransitionSpec(
                        f"chiyo.{code}_buff_to_burst_fallback",
                        buff_done,
                        sup,
                        "MinamotoChiyo",
                        phase="chiyo_burst",
                        priority=35,
                    ),
                    TransitionSpec(
                        f"chiyo.{code}_ult_to_w2",
                        ult,
                        "Cathbelle",
                        "MinamotoChiyo",
                        phase="chiyo_warmup_2",
                        unbroken=True,
                    ),
                    TransitionSpec(
                        f"chiyo.{code}_ult_to_buff_fallback",
                        ult,
                        "Cathbelle",
                        sup,
                        phase=buff_phase,
                        priority=35,
                        unbroken=True,
                    ),
                )
            )
        return (warmup_replace, stay_broken, *self._compile_transitions(specs, consume_fn=self._chiyo_consume))

    def _break_rules(self) -> tuple[AxisRule, ...]:
        core = self._chiyo
        cath = self._mode in _CATH_TEAMS
        consume = ("boss.broken", "role.break_done", *self._setup_events())
        if cath:
            code, _, suffix = _CATH_TEAMS[self._mode]
            consume += tuple(f"chiyo.{code}_{part}_done" for part in ("cath_open", "cath_ult", "cath_break", suffix))

        on_field_rules: list[AxisRule] = []
        luruka_char = self.combat.has_char("Luruka") if self._mode == "cathbelle_luruka" else None
        luruka_beh = self.behaviors.get(luruka_char.index) if luruka_char is not None else None
        cath_char = self.combat.has_char("Cathbelle") if cath else None
        cath_beh = self.behaviors.get(cath_char.index) if cath_char is not None else None

        def _cath_needs_break_pursuit(c: Combat) -> bool:
            return self._cath_break_pursuit_ready(c)

        def _cath_break_r_running(c: Combat) -> bool:
            if not self._cath_break_r_active or cath_beh is None:
                return False
            scheduler = cast("DefaultScheduler", c.scheduler)
            return (
                cath_beh.is_current_char
                and c.state.boss.broken
                and self._cath_break_r_epoch == scheduler.epoch
                and scheduler.has_queued_action("clear_chiyo_cath_break_r")
            )

        def _cath_pursuit_blocks_core(c: Combat) -> bool:
            if not isinstance(cath_beh, CathbelleBehavior):
                return False
            if _cath_break_r_running(c):
                return True
            if self._phase == "cathbelle_break_pursuit" and cath_beh.is_current_char:
                return True
            return _cath_needs_break_pursuit(c) and (cath_beh.is_current_char or self._can_switch_to(c, cath_beh.char))

        if isinstance(cath_beh, CathbelleBehavior):
            code = _CATH_TEAMS[self._mode][0]

            def _clear_cath_break_r(c: Combat, b: BaseBehavior) -> None:
                self._cath_break_r_active = False
                self._cath_break_r_epoch = None

            def _start_cath_break_r(c: Combat, e: CombatEvent) -> None:
                self._cath_break_r_active = True
                self._cath_break_r_epoch = cast("DefaultScheduler", c.scheduler).epoch

            def _need_on_field_heavy3(c: Combat, b: BaseBehavior) -> bool:
                assert isinstance(b, CathbelleBehavior)
                return (
                    b._r_casted_for_heavy
                    and c.state.boss.broken
                    and b.pursuit_stacks() < b.PURSUIT_CAP
                    and b._estimated_mark_spend(2) >= 1
                )

            on_field_rules.append(
                AxisRule(
                    name=f"chiyo.{code}_cath_pursuit_on_break",
                    event="boss.broken",
                    condition=lambda c, e: _cath_needs_break_pursuit(c) and cath_beh.is_current_char,
                    action=_start_cath_break_r,
                    consume_events=consume,
                    switch=False,
                    stay=True,
                    steps=(
                        act_char(
                            "cast_r_for_heavy",
                            interrupt_block=InterruptKind.ALL,
                            condition=lambda c, b: c.state.boss.broken and b.skill_ready("r"),
                            on_fail="skip",
                            name="chiyo_cath_break_r",
                        ),
                        act_sleep(
                            CathbelleBehavior.ULT_AXE_LAND_DELAY,
                            condition=_need_on_field_heavy3,
                            name="chiyo_cath_break_axe_land",
                        ),
                        act_char(
                            "heavy_hold",
                            heavy_kind=3,
                            switch_cancel=True,
                            preserve_dark=False,
                            condition=_need_on_field_heavy3,
                            interrupt_block=InterruptKind.PREEMPT | InterruptKind.FRAME_ACTION,
                            on_fail="skip",
                            name="chiyo_cath_break_heavy3",
                        ),
                        act_custom(_clear_cath_break_r, on_fail="skip", name="clear_chiyo_cath_break_r"),
                        self._finish_step(
                            f"finish_chiyo.{code}_cath_break_pursuit_done",
                            ((f"chiyo.{code}_cath_break_pursuit_done", 8.0),),
                        ),
                    ),
                    step_mode="replace",
                    priority=52,
                )
            )
            on_field_rules.append(
                self._switch_rule(
                    f"chiyo.{code}_broken_to_cath_pursuit",
                    "boss.broken",
                    cath_beh.char,
                    consume=consume,
                    require_tags=(TAG_BOSS_BROKEN,),
                    condition=lambda c, e: (
                        _cath_needs_break_pursuit(c)
                        and not cath_beh.is_current_char
                        and (not core.is_current_char or self._phase.startswith("chiyo_warmup"))
                    ),
                    post_action=lambda _t: setattr(self, "_phase", "cathbelle_break_pursuit"),
                    priority=52,
                )
            )

        def _luruka_ready_for_break_r(c: Combat) -> bool:
            return (
                luruka_beh is not None
                and c.state.boss.broken
                and luruka_beh.is_current_char
                and self._cached_r_ready(c, luruka_beh)
            )

        if luruka_beh is not None:

            def _clear_luruka_break_r(c: Combat, b: BaseBehavior) -> None:
                self._luruka_break_r_active = False
                self._luruka_break_r_epoch = None

            def _start_luruka_break_r(c: Combat, e: CombatEvent) -> None:
                self._luruka_break_r_active = True
                self._luruka_break_r_epoch = cast("DefaultScheduler", c.scheduler).epoch

            def _luruka_break_r_running(c: Combat) -> bool:
                if not self._luruka_break_r_active:
                    return False
                scheduler = cast("DefaultScheduler", c.scheduler)
                if (
                    not luruka_beh.is_current_char
                    or not c.state.boss.broken
                    or self._luruka_break_r_epoch != scheduler.epoch
                    or not scheduler.has_queued_action("clear_chiyo_ck_break_r")
                ):
                    self._luruka_break_r_active = False
                    self._luruka_break_r_epoch = None
                    return False
                return True

            on_field_rules.append(
                AxisRule(
                    name="chiyo.ck_luruka_r_on_break",
                    event="boss.broken",
                    condition=lambda c, e: _luruka_ready_for_break_r(c),
                    action=_start_luruka_break_r,
                    consume_events=consume,
                    switch=False,
                    stay=True,
                    steps=(
                        self._skill("r", "chiyo_ck_break_r", require_ready=True),
                        act_custom(_clear_luruka_break_r, on_fail="skip", name="clear_chiyo_ck_break_r"),
                        self._finish_luruka("finish_chiyo.ck_luruka_break_r"),
                    ),
                    step_mode="replace",
                    priority=50,
                )
            )
            on_field_rules.append(AxisRule(name="routine.boss_broken_dps", event="boss.broken", enabled=False))
            on_field_rules.append(
                self._switch_rule(
                    "chiyo.broken_to_core",
                    "boss.broken",
                    core.char,
                    consume=consume,
                    require_tags=(TAG_BOSS_BROKEN,),
                    condition=lambda c, e: (
                        not core.is_current_char
                        and not _luruka_break_r_running(c)
                        and not _luruka_ready_for_break_r(c)
                        and not _cath_pursuit_blocks_core(c)
                    ),
                    post_action=lambda _t: setattr(self, "_phase", "chiyo_burst"),
                    priority=45,
                )
            )

        def can_insert(combat: Combat, event: CombatEvent) -> bool:
            if not core.is_current_char or not combat.state.boss.broken or self._phase.startswith("chiyo_warmup"):
                return False
            scheduler = cast("DefaultScheduler", combat.scheduler)
            if not scheduler.next_action_name() or scheduler.next_action_has_tag(TAG_ACTION_NO_BREAK_INSERT):
                return False
            fire = core._fire() or 0
            if scheduler.next_action_has_tag(TAG_ACTION_OPEN_SPEND) and fire >= 3:
                return False
            return not (cath and scheduler.next_action_has_tag(TAG_ACTION_REFILL_E) and fire >= 5)

        on_field = AxisRule(
            name="chiyo.broken_on_field",
            event="boss.broken",
            switch=False,
            condition=can_insert,
            consume_events=consume,
            priority=50,
            step_mode="prepend",
            steps=(
                act_char(
                    "cast_r",
                    quick_swap=self._mode == "abby_starborn",
                    condition=lambda c, b: c.state.boss.broken and b.skill_ready("r"),
                    interrupt_block=InterruptKind.PREEMPT,
                    on_fail="skip",
                    name="chiyo_broken_r",
                    tags=(TAG_ACTION_NO_BREAK_INSERT,),
                ),
            ),
        )
        on_field_rules.append(on_field)
        if luruka_beh is not None:
            return tuple(on_field_rules)
        if isinstance(cath_beh, CathbelleBehavior):
            on_field_rules.append(AxisRule(name="routine.boss_broken_dps", event="boss.broken", enabled=False))
            on_field_rules.append(
                self._switch_rule(
                    "chiyo.broken_to_core",
                    "boss.broken",
                    core.char,
                    consume=consume,
                    require_tags=(TAG_BOSS_BROKEN,),
                    condition=lambda c, e: not core.is_current_char and not _cath_pursuit_blocks_core(c),
                    post_action=lambda _t: setattr(self, "_phase", "chiyo_burst"),
                    priority=45,
                )
            )
            return tuple(on_field_rules)
        abby_char = self.combat.has_char("Abby") if not cath else None
        abby_beh = self.behaviors.get(abby_char.index) if abby_char is not None else None
        if isinstance(abby_beh, AbbyBehavior):

            def _clear_abby_break_r(c: Combat, b: BaseBehavior) -> None:
                self._abby_break_r_active = False
                self._abby_break_r_epoch = None

            def _start_abby_break_r(c: Combat, e: CombatEvent) -> None:
                self._abby_break_r_active = True
                self._abby_break_r_epoch = cast("DefaultScheduler", c.scheduler).epoch

            def _abby_break_r_running(c: Combat) -> bool:
                if not self._abby_break_r_active:
                    return False
                scheduler = cast("DefaultScheduler", c.scheduler)
                return (
                    abby_beh.is_current_char
                    and c.state.boss.broken
                    and self._abby_break_r_epoch == scheduler.epoch
                    and scheduler.has_queued_action("clear_chiyo_abby_break_r")
                )

            def _abby_needs_break_r(c: Combat) -> bool:
                return c.state.boss.broken and self._cached_r_ready(c, abby_beh)

            def _abby_blocks_core(c: Combat) -> bool:
                if _abby_break_r_running(c):
                    return True
                if self._phase == "abby_break_pursuit" and abby_beh.is_current_char:
                    return True
                return _abby_needs_break_r(c) and (abby_beh.is_current_char or self._can_switch_to(c, abby_beh.char))

            on_field_rules.append(
                AxisRule(
                    name="chiyo.abby_r_on_break",
                    event="boss.broken",
                    condition=lambda c, e: _abby_needs_break_r(c) and abby_beh.is_current_char,
                    action=_start_abby_break_r,
                    consume_events=consume,
                    switch=False,
                    stay=True,
                    steps=(
                        act_char(
                            "cast_burst",
                            interrupt_block=InterruptKind.ALL,
                            condition=lambda c, b: c.state.boss.broken and b.skill_ready("r"),
                            on_fail="skip",
                            name="chiyo_abby_break_r",
                        ),
                        act_custom(_clear_abby_break_r, on_fail="skip", name="clear_chiyo_abby_break_r"),
                        self._finish_step(
                            "finish_chiyo.abby_break_pursuit_done",
                            (("chiyo.abby_break_pursuit_done", 8.0), ("role.break_done", 8.0)),
                        ),
                    ),
                    step_mode="replace",
                    priority=50,
                )
            )
            on_field_rules.append(
                self._switch_rule(
                    "chiyo.broken_to_abby_pursuit",
                    "boss.broken",
                    abby_beh.char,
                    consume=consume,
                    require_tags=(TAG_BOSS_BROKEN,),
                    condition=lambda c, e: (
                        _abby_needs_break_r(c) and not abby_beh.is_current_char and not core.is_current_char
                    ),
                    post_action=lambda _t: setattr(self, "_phase", "abby_break_pursuit"),
                    priority=50,
                )
            )
            on_field_rules.append(AxisRule(name="routine.boss_broken_dps", event="boss.broken", enabled=False))
            on_field_rules.append(
                self._switch_rule(
                    "chiyo.broken_to_core",
                    "boss.broken",
                    core.char,
                    consume=consume,
                    require_tags=(TAG_BOSS_BROKEN,),
                    condition=lambda c, e: not core.is_current_char and not _abby_blocks_core(c),
                    post_action=lambda _t: setattr(self, "_phase", "chiyo_burst"),
                    priority=45,
                )
            )
            on_field_rules.append(
                self._switch_rule(
                    "chiyo.abby_break_pursuit_to_core",
                    "chiyo.abby_break_pursuit_done",
                    core.char,
                    source_index=abby_beh.index,
                    consume=("chiyo.abby_break_pursuit_done", "role.break_done", abby_beh.DONE_EVENT),
                    post_action=lambda _t: setattr(self, "_phase", "chiyo_burst"),
                    priority=50,
                )
            )
            return tuple(on_field_rules)
        return self._build_break_rules(prefix="chiyo", consume=consume, phase="chiyo_burst", on_field_rules=(on_field,))

    def _abby_starborn_rules(self) -> tuple[AxisRule, ...]:
        core = self._chiyo
        abby = cast(AbbyBehavior, self._member("Abby"))
        star = cast(StarbornBehavior, self._member("Starborn"))

        def refresh_abby() -> bool:
            return abby.can_execute_role_turn() and (
                (self.combat.state.boss.present and self.combat.slot_state(abby.char).burst_ready)
                or not abby._has_dragon_breath_active()
            )

        def refresh_star() -> bool:
            return star.can_execute_role_turn() and (star.can_use_fury_heavy() or star.has_useful_turn())

        def setup_abby() -> bool:
            # 源千代星决就绪时优先清群怪。首领入场时血条可能晚于角色出现。
            slot = self.combat.slot_state(core.char)
            needs_setup = self.combat.state.boss.present or (slot.last_switch_time >= 0 and not slot.burst_ready)
            return needs_setup and refresh_abby() and not star.can_use_fury_heavy()

        def stay(combat: Combat, event: CombatEvent) -> bool:
            if not core.is_current_char or core.turn_timed_out():
                return False
            return combat.state.boss.broken or not (refresh_abby() or refresh_star())

        done = core.ROTATION_DONE
        return (
            AxisRule(
                name="chiyo.as_star_fury",
                event=star.DONE_EVENT,
                source_index=star.index,
                switch=False,
                stay=True,
                condition=lambda c, e: star.is_current_char and core.can_take_turn() and star.can_use_fury_heavy(),
                consume_events=(star.DONE_EVENT,),
                priority=45,
            ),
            self._handoff("chiyo.as_star_to_abby", star.DONE_EVENT, star, abby, unbroken=True, when=setup_abby),
            self._handoff(
                "chiyo.as_star_to_core",
                star.DONE_EVENT,
                star,
                core,
                priority=35,
                when=lambda: not star.can_use_fury_heavy(),
            ),
            self._handoff(
                "chiyo.as_abby_to_star_fury",
                abby.DONE_EVENT,
                abby,
                star,
                unbroken=True,
                when=star.can_use_fury_heavy,
                priority=45,
            ),
            self._handoff("chiyo.as_abby_to_core", abby.DONE_EVENT, abby, core),
            self._handoff(
                "chiyo.as_core_to_star",
                done,
                core,
                star,
                unbroken=True,
                when=refresh_star,
                priority=45,
                extra_consume=(core.DONE_EVENT,),
            ),
            self._handoff(
                "chiyo.as_core_to_abby",
                done,
                core,
                abby,
                unbroken=True,
                when=refresh_abby,
                priority=35,
                extra_consume=(core.DONE_EVENT,),
            ),
            AxisRule(
                name="chiyo.as_stay",
                event=done,
                source_index=core.index,
                switch=False,
                stay=True,
                condition=stay,
                consume_events=(done, core.DONE_EVENT),
                priority=45,
            ),
        )

    def get_axis_rules(self) -> tuple[AxisRule, ...]:
        if self._mode in _CATH_TEAMS:
            rotation = self._cath_rules()
        elif self._mode == "abby_starborn":
            rotation = self._abby_starborn_rules()
        else:
            rotation = self._build_generic_role_rules(
                prefix="chiyo",
                core_event=self._chiyo.ROTATION_DONE,
                dual_dps_mode="alternate",
                include_break_rules=False,
            )
        return (*self._disabled_ally_rules(), *self._break_rules(), *rotation)
