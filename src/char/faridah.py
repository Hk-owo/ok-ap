"""法兰塔专属行为：按 0.5s 节奏追击三连，依风/雷印记动态协调 E 与 R 超限，并响应 QTE 与弹反起手。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

from src.char.base_char import BaseChar
from src.char.roles import RoleBreak
from src.combat.combat_events import InterruptKind
from src.combat.default_scheduler.actions import (
    ActionStep,
    PerformResult,
    act_char,
    act_custom,
    act_normal,
    act_skill_once,
    act_sleep,
)
from src.combat.default_scheduler.rules import AxisRule
from src.combat.default_scheduler.tags import TAG_ACTION_PARRY_COUNTER

from ._break import MarkedBreakBehavior

if TYPE_CHECKING:
    from src.combat.combat import Combat
    from src.combat.combat_events import CombatEvent
    from src.combat.combat_state import SlotState
    from src.combat.default_scheduler.scheduler import DefaultScheduler


class FaridahBehavior(MarkedBreakBehavior):
    MARK_ELEMENTS = ("wind", "lightning")
    ROTATION_DONE_EVENT = "faridah.rotation_done"

    PURSUIT_RHYTHM_INTERVAL: float = 0.5
    PURSUIT_CHAIN_COUNT: int = 3
    QTE_FOLLOWUP_CHAINS: int = 2
    QTE_SETTLE_TIME: float = 0.25
    PARRY_SETTLE_TIME: float = 0.12
    Q_SETTLE_TIME: float = 0.35
    QTE_ENTRY_WINDOW: float = 2.0

    BURST_MARK_COST: int = 2
    WING_MAX_STACKS: int = 6
    WING_DURATION: float = 24.0
    WING_TIMER_KEY: tuple[str, str] = ("team", "faridah_wing_buff")
    BRAND_DURATION: float = 12.0
    BRAND_TIMER_KEY: tuple[str, str] = ("team", "faridah_brand")

    MARKS_WITHOUT_TRACKING = BURST_MARK_COST
    BUFF_DURATION: float = 24.0

    def __init__(self, char: BaseChar) -> None:
        super().__init__(char)
        self._last_qte_switch_time: float = -1.0
        self._wing_stacks: int = 0
        self._wing_fallback_started_at: float = -1.0
        self._wing_fallback_combat_started_at: float = -1.0
        self._wing_fallback_slot: SlotState | None = None
        self._qte_followup_active: bool = False
        self._e_followup_active: bool = False
        self._did_skill_this_turn: bool = False

    def _pursuit_interval(self) -> float:
        raw = self.combat.meta.get("faridah_pursuit_interval", self.PURSUIT_RHYTHM_INTERVAL)
        if not isinstance(raw, (str, int, float)):
            raise TypeError("Expected a numeric combat setting")
        return max(0.0, float(raw))

    def _is_wing_active(self) -> bool:
        if self.state.policy.track_timers:
            return self.timers.is_active(self.WING_TIMER_KEY)
        if (
            self._wing_fallback_started_at < 0
            or not self.state.active
            or self._wing_fallback_combat_started_at != self.state.started_at
            or not (0 <= self.index < len(self.state.slots))
            or self._wing_fallback_slot is not self.state.slots[self.index]
        ):
            return False
        return self.combat.time_elapsed_accounting_for_freeze(self._wing_fallback_started_at) < self.WING_DURATION

    def _record_pursuit(self, count: int = 1) -> None:
        if count <= 0:
            return
        if not self._is_wing_active():
            self._wing_stacks = 0
        self._wing_stacks = min(self.WING_MAX_STACKS, self._wing_stacks + count)
        if self.state.policy.track_timers:
            self.timers.set(self.WING_TIMER_KEY, self.WING_DURATION)
            return
        self._wing_fallback_started_at = self.task.active_time()
        self._wing_fallback_combat_started_at = self.state.started_at
        self._wing_fallback_slot = self.combat.slot_state(self.char)

    def _mark_brand(self) -> None:
        if self.state.policy.track_timers:
            self.timers.set(self.BRAND_TIMER_KEY, self.BRAND_DURATION)

    def _should_qte_pursuit(self) -> bool:
        switch_in = self.last_switch_in_time
        return (
            switch_in > self.state.started_at + 0.05
            and switch_in > self.last_perform_end
            and switch_in != self._last_qte_switch_time
            and self.turn_elapsed() <= self.QTE_ENTRY_WINDOW
        )

    def _wind_marks(self) -> int:
        if not self.state.policy.collect_element_marks:
            return self.BURST_MARK_COST
        return int(self.state.element_marks.get("wind", 0))

    def _lightning_marks(self) -> int:
        if not self.state.policy.collect_element_marks:
            return 0
        return int(self.state.element_marks.get("lightning", 0))

    def _preserve_lightning_for_ruby(self) -> bool:
        """队友声明雷印记预留（如红宝石）且雷印记紧缺（≤2）无风印记时，优先留雷。"""
        if not self.state.policy.collect_element_marks:
            return False
        mech = self.mechanics
        has_reserve = (
            mech is not None and mech.mark_reserves.reserved_minimum("lightning", exclude_owner=self.index) > 0
        )
        if not has_reserve and self.combat.has_char("Ruby") is None:
            return False
        return self._wind_marks() == 0 and 0 < self._lightning_marks() <= 2

    def _should_cast_r_before_e(self) -> bool:
        if not self.skill_ready("r"):
            return False
        # 风印记已够 2 枚时先 R 消耗风印记，再 E 补 2 枚风给追击，全程不抢雷印记。
        if self._wind_marks() >= self.BURST_MARK_COST:
            return True
        # 风印记不足且 E 可用时，先 E 产 2 枚风印记再 R（避免 R 抢消耗雷印记）。
        if self.skill_ready("e") and self._lightning_marks() > 0:
            return False
        return self._usable_marks() >= self.BURST_MARK_COST and not self._preserve_lightning_for_ruby()

    def _can_spend_pursuit_mark(self, hit_index: int) -> bool:
        # 第 1 段追击不消耗印记，第 2、3 段会消耗风/雷印记。
        if hit_index <= 1:
            return True
        return not self._preserve_lightning_for_ruby()

    def _should_reserve_marks_for_burst(self, *, pre_e_marks: int | None = None) -> bool:
        if not self.skill_ready("r"):
            return False
        if self.combat.has_char("Ruby") is not None and self.state.policy.collect_element_marks:
            # 刚用 E 补出风印记时，若 R 就绪则留风印记给 R，防止追击先吃光风印记导致 R 吃雷。
            return self._wind_marks() <= self.BURST_MARK_COST
        if pre_e_marks is not None:
            return pre_e_marks < self.BURST_MARK_COST
        return not self.skill_ready("e") and self.BURST_MARK_COST <= self._usable_marks() < self.BURST_MARK_COST * 2

    def op_pursuit_hit(self, *, interval: float | None = None) -> PerformResult:
        """执行单次追击并累加「星赐 · 扬翼」层数。"""
        if not self._can_continue():
            return PerformResult.RETRY
        rhythm = self._pursuit_interval() if interval is None else max(0.0, interval)
        if not self.normal_attack(1, interval=rhythm):
            return PerformResult.RETRY
        self._record_pursuit(1)
        return PerformResult.COMPLETE

    def _emit_pursuit_done(self, combat=None, behavior=None) -> PerformResult:
        if self._can_continue():
            self.emit(
                "faridah.pursuit_done",
                _ttl=self.WING_DURATION,
                stacks=self._wing_stacks,
            )
        return PerformResult.COMPLETE

    def op_qte_entry(self) -> PerformResult:
        """入场星携技「追猎之翼」触发第 1 次追击，并判定是否继续续接追击。"""
        self._qte_followup_active = False
        if not self._should_qte_pursuit():
            return PerformResult.COMPLETE
        self._last_qte_switch_time = self.last_switch_in_time
        self._record_pursuit(1)
        if self._should_reserve_marks_for_burst() or self._preserve_lightning_for_ruby():
            if self._can_continue():
                self.emit("faridah.qte_done", _ttl=self.WING_DURATION)
            return PerformResult.COMPLETE
        self._qte_followup_active = True
        return PerformResult.COMPLETE

    def op_skill_e_brand(self, *, preserve_marks_for_burst: bool = True) -> PerformResult:
        """施放 E「斩彻裂空」产风印记并挂「烙印」，同时判定是否留印记给 R。"""
        self._e_followup_active = False
        if not self.skill_ready("e"):
            return PerformResult.COMPLETE
        pre_e_marks = self._usable_marks()
        with self.uninterruptible(InterruptKind.PREEMPT | InterruptKind.FRAME_ACTION):
            if not self.cast_skill("e"):
                return PerformResult.COMPLETE if self._can_continue() else PerformResult.RETRY
        self._mark_brand()
        self._did_skill_this_turn = True
        if self._can_continue():
            self.emit("faridah.brand_applied", _ttl=self.BRAND_DURATION)
        if preserve_marks_for_burst and self._should_reserve_marks_for_burst(pre_e_marks=pre_e_marks):
            return PerformResult.COMPLETE
        self._e_followup_active = True
        return PerformResult.COMPLETE

    def op_cast_burst(self) -> PerformResult:
        """施放 R「风暴再临」，风/雷印记足够时触发超限。"""
        if not self.skill_ready("r"):
            return PerformResult.COMPLETE
        overlimit = self._usable_marks() >= self.BURST_MARK_COST
        if not self.cast_skill("r"):
            return PerformResult.COMPLETE if self._can_continue() else PerformResult.RETRY
        self._did_skill_this_turn = True
        if self._can_continue():
            self.emit("faridah.burst_done", _ttl=self.BRAND_DURATION, overlimit=overlimit)
        return PerformResult.COMPLETE

    def _should_parry_pursuit(self, combat: Combat, event: CombatEvent) -> bool:
        if not self._can_follow_parry(combat, event):
            return False
        return not cast("DefaultScheduler", combat.scheduler).next_action_has_tag(TAG_ACTION_PARRY_COUNTER)

    def _pursuit_chain_steps(
        self,
        name_prefix: str,
        *,
        chains: int,
        condition=None,
        on_fail: str = "retry",
        tags: tuple[str, ...] = (),
    ) -> tuple[ActionStep, ...]:
        def _cond(combat, behavior) -> bool:
            return condition is None or bool(condition(combat, behavior))

        hits = tuple(
            act_char(
                "pursuit_hit",
                condition=lambda c, b, _i=idx: _cond(c, b) and b._can_spend_pursuit_mark(_i),
                on_fail=on_fail,
                name=f"{name_prefix}_hit{idx}",
                tags=tags,
            )
            for idx in range(1, chains + 1)
        )
        return (
            *hits,
            act_custom(
                self._emit_pursuit_done,
                condition=_cond,
                on_fail="skip",
                name=f"{name_prefix}_done",
                tags=tags,
            ),
        )

    def get_axis_rules(self) -> Sequence[AxisRule]:
        return (
            AxisRule(
                name="faridah.parry_pursuit",
                event="combat.flash_yellow",
                switch=False,
                condition=self._should_parry_pursuit,
                steps=(
                    act_sleep(
                        self.PARRY_SETTLE_TIME,
                        condition=lambda c, b: b.PARRY_SETTLE_TIME > 0,
                        name="faridah_parry_pursuit_settle",
                        tags=(TAG_ACTION_PARRY_COUNTER,),
                    ),
                    *self._pursuit_chain_steps(
                        "faridah_parry_pursuit",
                        chains=self.PURSUIT_CHAIN_COUNT,
                        on_fail="skip",
                        tags=(TAG_ACTION_PARRY_COUNTER,),
                    ),
                ),
                step_mode="prepend",
                priority=35,
            ),
        )

    def _qte_pursuit_steps(self) -> tuple[ActionStep, ...]:
        return (
            act_char(
                "qte_entry",
                condition=lambda c, b: b._should_qte_pursuit(),
                on_fail="retry",
                name="faridah_qte_entry",
            ),
            act_sleep(
                self.QTE_SETTLE_TIME,
                condition=lambda c, b: b._qte_followup_active and b.QTE_SETTLE_TIME > 0,
                name="faridah_qte_settle",
            ),
            *self._pursuit_chain_steps(
                "faridah_qte_pursuit",
                chains=self.QTE_FOLLOWUP_CHAINS,
                condition=lambda c, b: b._qte_followup_active,
            ),
        )

    def _e_pursuit_steps(self, name_prefix: str, *, condition) -> tuple[ActionStep, ...]:
        # 每组只跟随本组 E；队伍轴仍可读取本轮是否已执行追击。
        followup = False

        def cast_e(_combat, behavior) -> PerformResult:
            nonlocal followup
            result = behavior.op_skill_e_brand()
            followup = behavior._e_followup_active
            return result

        return (
            act_custom(
                cast_e,
                condition=condition,
                on_fail="skip",
                name=f"{name_prefix}_e",
            ),
            *self._pursuit_chain_steps(
                name_prefix,
                chains=self.PURSUIT_CHAIN_COUNT,
                condition=lambda c, b: followup,
                on_fail="skip",
            ),
        )

    def _normal_pursuit_steps(self, *, quick_swap: bool = False) -> tuple[ActionStep, ...]:
        def should_follow(c, b):
            return not b.turn_timed_out() and not (quick_swap and (b._did_skill_this_turn or c.state.boss.broken))

        normal_steps = tuple(
            act_normal(
                1,
                interval=self.char.ATTACK_INTERVAL,
                condition=should_follow,
                on_fail="retry",
                name=f"faridah_normal_a{idx}",
            )
            for idx in range(1, 5)
        )
        return (
            *normal_steps,
            *self._pursuit_chain_steps(
                "faridah_normal_pursuit",
                chains=self.PURSUIT_CHAIN_COUNT,
                condition=should_follow,
            ),
        )

    def plan_actions(self, *, quick_swap: bool = False) -> Sequence[ActionStep]:
        self._did_skill_this_turn = False
        self._qte_followup_active = False
        self._e_followup_active = False
        return (
            *(() if quick_swap else self._qte_pursuit_steps()),
            act_skill_once(
                "q",
                settle=self.Q_SETTLE_TIME,
                interrupt_block=InterruptKind.ALL,
                condition=lambda c, b: b.skill_ready("q"),
                on_fail="skip",
                name="faridah_q",
            ),
            act_char(
                "cast_burst",
                interrupt_block=InterruptKind.ALL,
                condition=lambda c, b: b._should_cast_r_before_e(),
                on_fail="skip",
                name="faridah_pre_r",
            ),
            *self._e_pursuit_steps(
                "faridah_e_pursuit",
                condition=lambda c, b: b.skill_ready("e"),
            ),
            act_char(
                "cast_burst",
                interrupt_block=InterruptKind.ALL,
                condition=lambda c, b: b.skill_ready("r"),
                on_fail="skip",
                name="faridah_post_r",
            ),
            *self._normal_pursuit_steps(quick_swap=quick_swap),
            *self._e_pursuit_steps(
                "faridah_refresh_e_pursuit",
                condition=lambda c, b: not quick_swap and b.skill_ready("e") and not b.turn_timed_out(),
            ),
            act_custom(self._finish_rotation, on_fail="skip", name="finish_faridah_rotation"),
        )


class Faridah(RoleBreak):
    behavior_cls = FaridahBehavior
    display_name = "法兰塔"
    ATTACK_STEP_INTERVALS = (0.63, 0.22, 0.63, 0.63, 0.4)
    preempt_on_parry = True
    defer_opening = True
