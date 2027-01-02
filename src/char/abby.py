"""阿比专属行为：QTE/弹反特殊三型重击、E 接聚怪重击、3A/4A 三段蓄力重击、R 易伤超限与 24s 灵龙之息管理。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

from src.char.base_char import BaseChar
from src.char.roles import RoleBreak
from src.combat.combat_events import InterruptKind
from src.combat.default_scheduler.actions import ActionStep, PerformResult, act_char, act_custom, act_skill_once

from ._break import HeavyBreakBehavior


class AbbyBehavior(HeavyBreakBehavior):
    MARK_ELEMENTS = ("water", "wood")
    MARKS_WITHOUT_TRACKING = 2
    ROTATION_DONE_EVENT = "abby.rotation_done"
    PARRY_PREFIX = "abby"
    PARRY_HEAVY_OP = "parry_heavy3_hold"

    GATHER_HEAVY_HOLD_TIME: float = 0.85
    SPECIAL_HEAVY3_HOLD_TIME: float = 0.85
    CHARGE3_HEAVY_HOLD_TIME: float = 1.35
    HEAVY_SETTLE_TIME: float = 0.25
    # 解包 10700312 (E) 动作打断-重击在 1.85s 开放，留 0.05s 余量避免聚怪重击被 E 演出吞掉。
    E_CANCEL_SETTLE: float = 1.90
    Q_SETTLE_TIME: float = 0.35
    PARRY_SETTLE_TIME: float = 0.08
    QTE_ENTRY_WINDOW: float = 2.0
    DEFAULT_COMBO_HITS: int = 3

    DRAGON_BREATH_TIMER_KEY: tuple[str, str] = ("team", "abby_dragon_breath")
    DRAGON_BREATH_DURATION: float = 24.0
    ENTRY_SKILL_CD: float = 24.0
    BUFF_DURATION: float = 24.0

    def __init__(self, char: BaseChar) -> None:
        super().__init__(char)
        self._last_qte_switch_time: float = -1.0
        self._pursuit_stacks: int = 0
        self._e_casted_for_heavy: bool = False

    def _hold_duration(self, meta_key: str, default: float) -> float:
        raw = self.combat.meta.get(meta_key, default)
        if not isinstance(raw, (str, int, float)):
            raise TypeError("Expected a numeric combat setting")
        return max(0.0, float(raw))

    def _combo_hits(self) -> int:
        raw = self.combat.meta.get("abby_combo_hits", self.DEFAULT_COMBO_HITS)
        if not isinstance(raw, (str, int, float)):
            raise TypeError("Expected a numeric combat setting")
        hits = int(raw)
        if hits not in (3, 4):
            raise ValueError(f"Invalid abby_combo_hits: {raw!r}; expected 3 or 4")
        return hits

    def _mark_dragon_breath(self) -> None:
        self._timers.set(self.DRAGON_BREATH_TIMER_KEY, self.DRAGON_BREATH_DURATION)

    def _has_dragon_breath_active(self) -> bool:
        return self._timers.active(self.DRAGON_BREATH_TIMER_KEY)

    def _should_qte_heavy3(self) -> bool:
        switch_in = self.last_switch_in_time
        return (
            switch_in > self.state.started_at + 0.05
            and switch_in > self.last_perform_end
            and switch_in != self._last_qte_switch_time
            and self.turn_elapsed() <= self.QTE_ENTRY_WINDOW
            and self.entry_triggered_this_turn()
        )

    def _complete_heavy(
        self,
        heavy_kind: str,
        *,
        stacks_gain: int = 0,
        overlimit: bool = False,
    ) -> None:
        self._mark_dragon_breath()
        if stacks_gain > 0:
            self._pursuit_stacks += stacks_gain
        if self._can_continue():
            self.emit(
                f"abby.{heavy_kind}_done",
                _ttl=self.DRAGON_BREATH_DURATION,
                stacks=self._pursuit_stacks,
                overlimit=overlimit,
            )

    def op_qte_heavy3(
        self,
        *,
        duration: float | None = None,
        settle: float | None = None,
    ) -> PerformResult:
        """星携技「阿比咆哮」入场后长按接特殊第三型重击，刷新 24 秒灵龙之息并叠趁胜追击。"""
        if not self._should_qte_heavy3():
            return PerformResult.COMPLETE
        self._last_qte_switch_time = self.last_switch_in_time
        overlimit = self._usable_marks() > 0
        hold_time = (
            self._hold_duration("abby_special_heavy3_hold", self.SPECIAL_HEAVY3_HOLD_TIME)
            if duration is None
            else duration
        )
        wait = self.HEAVY_SETTLE_TIME if settle is None else settle
        if not self.hold_attack(hold_time, settle=wait):
            return PerformResult.RETRY
        self._complete_heavy("qte_heavy3", stacks_gain=1, overlimit=overlimit)
        return PerformResult.COMPLETE

    def op_cast_e_for_heavy(self) -> PerformResult:
        """施放 E 并从实际发键起等到 E 重击打断帧（1.85s）开放，避免后续聚怪重击被吞。"""
        self._e_casted_for_heavy = False
        if not self.skill_ready("e"):
            return PerformResult.COMPLETE
        started = self.task.active_time()
        if not self.cast_skill("e"):
            return PerformResult.COMPLETE if self._can_continue() else PerformResult.RETRY
        self._e_casted_for_heavy = True
        cast_at = getattr(self.char, "_last_cast_press_time", -1.0)
        if cast_at < started:
            cast_at = started
        remaining = max(0.0, self.E_CANCEL_SETTLE - (self.task.active_time() - cast_at))
        if remaining > 0 and not self.char.wait_action(remaining):
            return PerformResult.RETRY
        return PerformResult.COMPLETE

    def op_gather_heavy_hold(
        self,
        *,
        duration: float | None = None,
        settle: float | None = None,
        require_e_casted: bool = False,
    ) -> PerformResult:
        """单步长按接聚怪重击，回能并刷新灵龙之息。"""
        if require_e_casted and not self._e_casted_for_heavy:
            return PerformResult.COMPLETE
        hold_time = (
            self._hold_duration("abby_gather_hold", self.GATHER_HEAVY_HOLD_TIME) if duration is None else duration
        )
        wait = self.HEAVY_SETTLE_TIME if settle is None else settle
        if not self.hold_attack(hold_time, settle=wait):
            return PerformResult.RETRY
        if require_e_casted:
            self._e_casted_for_heavy = False
        self._complete_heavy("gather_heavy")
        return PerformResult.COMPLETE

    def op_charge3_heavy_hold(
        self,
        *,
        duration: float | None = None,
        settle: float | None = None,
    ) -> PerformResult:
        """单步长按接三段蓄力重击，触发超限与灵龙之息刷新。"""
        hold_time = (
            self._hold_duration("abby_charge3_hold", self.CHARGE3_HEAVY_HOLD_TIME) if duration is None else duration
        )
        wait = self.HEAVY_SETTLE_TIME if settle is None else settle
        overlimit = self._usable_marks() > 0
        if not self.hold_attack(hold_time, settle=wait):
            return PerformResult.RETRY
        self._complete_heavy("charge3_heavy", stacks_gain=1, overlimit=overlimit)
        return PerformResult.COMPLETE

    def op_parry_heavy3_hold(
        self,
        *,
        duration: float | None = None,
        settle: float | None = None,
    ) -> PerformResult:
        """完美招架反击后单步长按接特殊第三型重击。"""
        overlimit = self._usable_marks() > 0
        hold_time = (
            self._hold_duration("abby_special_heavy3_hold", self.SPECIAL_HEAVY3_HOLD_TIME)
            if duration is None
            else duration
        )
        wait = self.HEAVY_SETTLE_TIME if settle is None else settle
        if not self.hold_attack(hold_time, settle=wait):
            return PerformResult.RETRY
        self._complete_heavy("parry_heavy3", stacks_gain=1, overlimit=overlimit)
        return PerformResult.COMPLETE

    def op_cast_burst(self) -> PerformResult:
        """施放 R「饿龙吐息」，水/木印记足够时触发超限、易伤与削架势，并叠趁胜追击。"""
        if not self.skill_ready("r"):
            return PerformResult.COMPLETE
        overlimit = self._usable_marks() > 0
        if not self.cast_skill("r"):
            return PerformResult.COMPLETE if self._can_continue() else PerformResult.RETRY
        self._pursuit_stacks += 1
        if self._can_continue():
            self.emit(
                "abby.burst_done",
                _ttl=self.BUFF_DURATION,
                overlimit=overlimit,
                stacks=self._pursuit_stacks,
            )
        return PerformResult.COMPLETE

    def _e_gather_steps(
        self,
        name_prefix: str,
        *,
        condition,
    ) -> tuple[ActionStep, ...]:
        def _reset_e_casted(_combat, behavior) -> PerformResult:
            behavior._e_casted_for_heavy = False
            return PerformResult.COMPLETE

        return (
            act_custom(_reset_e_casted, on_fail="skip", name=f"{name_prefix}_reset"),
            act_char(
                "cast_e_for_heavy",
                interrupt_block=InterruptKind.PREEMPT | InterruptKind.FRAME_ACTION,
                condition=condition,
                on_fail="skip",
                name=f"{name_prefix}_e",
            ),
            act_char(
                "gather_heavy_hold",
                require_e_casted=True,
                interrupt_block=InterruptKind.PREEMPT | InterruptKind.FRAME_ACTION,
                condition=lambda c, b: b._e_casted_for_heavy,
                on_fail="retry",
                name=f"{name_prefix}_heavy",
            ),
        )

    def _combo_steps(
        self,
        name_prefix: str,
        *,
        hits: int,
        heavy_kind: str,
        condition=None,
    ) -> tuple[ActionStep, ...]:
        run_combo: bool | None = None

        def _cond(combat, behavior) -> bool:
            nonlocal run_combo
            if run_combo is None:
                run_combo = condition is None or bool(condition(combat, behavior))
            return run_combo

        normal_steps = self._normal_combo_steps(name_prefix, hits, _cond)
        heavy_op = "gather_heavy_hold" if heavy_kind == "gather" else "charge3_heavy_hold"
        heavy_step = act_char(
            heavy_op,
            interrupt_block=InterruptKind.PREEMPT | InterruptKind.FRAME_ACTION,
            condition=_cond,
            on_fail="retry",
            name=f"{name_prefix}_heavy",
        )
        return (*normal_steps, heavy_step)

    def plan_actions(self, *, quick_swap: bool = False, reserve_r_for_boss: bool = False) -> Sequence[ActionStep]:
        self._e_casted_for_heavy = False

        def burst_ready(c, b) -> bool:
            # 入场重击期间首领血条可能刚出现，在实际施放时判断。
            return (not reserve_r_for_boss or c.state.boss.present) and b.skill_ready("r")

        setup = (
            act_char(
                "qte_heavy3",
                interrupt_block=InterruptKind.PREEMPT | InterruptKind.FRAME_ACTION,
                condition=lambda c, b: b._should_qte_heavy3(),
                on_fail="retry",
                name="abby_qte_heavy3",
            ),
            act_skill_once(
                "q",
                settle=0.23 if quick_swap else self.Q_SETTLE_TIME,
                interrupt_block=InterruptKind.ALL,
                condition=lambda c, b: b.skill_ready("q"),
                on_fail="skip",
                name="abby_q",
            ),
            act_char(
                "cast_burst",
                interrupt_block=InterruptKind.ALL,
                condition=lambda c, b: burst_ready(c, b) and b._usable_marks() > 0 and b._has_dragon_breath_active(),
                on_fail="skip",
                name="abby_pre_r",
            ),
            *self._e_gather_steps(
                "abby_e_gather",
                condition=lambda c, b: b.skill_ready("e"),
            ),
            act_char(
                "cast_burst",
                interrupt_block=InterruptKind.ALL,
                condition=burst_ready,
                on_fail="skip",
                name="abby_post_r",
            ),
            *self._combo_steps(
                "abby_breath_n2_gather",
                hits=2,
                heavy_kind="gather",
                condition=lambda c, b: not b._has_dragon_breath_active() and not b.turn_timed_out(),
            ),
        )
        finish = act_custom(self._finish_rotation, on_fail="skip", name="finish_abby_rotation")
        if quick_swap:
            return (*setup, finish)
        return (
            *setup,
            *self._combo_steps(
                "abby_combo_charge3",
                hits=self._combo_hits(),
                heavy_kind="charge3",
                condition=lambda c, b: not b.turn_timed_out(),
            ),
            *self._e_gather_steps(
                "abby_refresh_e_gather",
                condition=lambda c, b: b.skill_ready("e") and not b.turn_timed_out(),
            ),
            finish,
        )


class Abby(RoleBreak):
    behavior_cls = AbbyBehavior
    display_name = "阿比"
    ATTACK_STEP_INTERVALS = (0.46, 0.3, 0.3, 0.5, 0.68)
    preempt_on_parry = True
    defer_opening = True
    QTE_ENTRY_WINDOW = AbbyBehavior.QTE_ENTRY_WINDOW
    SPECIAL_HEAVY3_HOLD_TIME = AbbyBehavior.SPECIAL_HEAVY3_HOLD_TIME
    HEAVY_SETTLE_TIME = AbbyBehavior.HEAVY_SETTLE_TIME

    @property
    def _pursuit_stacks(self) -> int:
        return cast(AbbyBehavior, self.behavior)._pursuit_stacks

    @_pursuit_stacks.setter
    def _pursuit_stacks(self, value: int) -> None:
        cast(AbbyBehavior, self.behavior)._pursuit_stacks = value

    def _hold_duration(self, meta_key: str, default: float) -> float:
        """保留给旧工坊角色子类读取长按时长配置。"""
        return cast(AbbyBehavior, self.behavior)._hold_duration(meta_key, default)

    def _mark_dragon_breath(self) -> None:
        """保留给旧工坊角色子类刷新灵龙之息计时。"""
        cast(AbbyBehavior, self.behavior)._mark_dragon_breath()

    def _switch_in_elapsed(self) -> float:
        """保留给旧工坊角色子类计算切入后经过的战斗时间。"""
        if self.last_switch_in_time < 0:
            return 0.0
        return self.time_elapsed_accounting_for_freeze(self.last_switch_in_time)

    def _perform_e_gather_heavy(self) -> bool:
        """保留给旧工坊角色子类复用 E 接聚怪重击流程。"""
        if not self.skill_ready("e"):
            return self.behavior._can_continue()
        with self.combat.uninterruptible(InterruptKind.ALL):
            if not self.cast_skill("e"):
                return self.behavior._can_continue()
            return self.behavior.execute_char_op("gather_heavy_hold", {}) is PerformResult.COMPLETE

    def should_stay_on_field(self) -> bool:
        """Boss 破防且无其他主输出、先手队友均已完成铺场时，行动后继续留场输出。"""
        if not self.state.boss.broken:
            return False
        has_other_carry = any(ally is not self and ally.defer_opening for ally in self.combat.chars)
        if has_other_carry:
            return False
        return all(
            ally.last_perform_end >= 0 for ally in self.combat.chars if ally is not self and not ally.defer_opening
        )
