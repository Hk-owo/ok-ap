"""姬瑟贝露专属行为：QTE/E 派生重击二叠霸体易伤，N4/R 落地/完美格挡派生重击三消耗雷暗印记破架势。"""

from __future__ import annotations

from collections.abc import Sequence

from src.char.base_char import BaseChar
from src.char.roles import RoleBreak
from src.combat.combat_events import InterruptKind
from src.combat.default_scheduler.actions import (
    ActionStep,
    PerformResult,
    act_char,
    act_custom,
    act_skill_once,
    act_sleep,
)

from ._break import HeavyBreakBehavior


class CathbelleBehavior(HeavyBreakBehavior):
    MARK_ELEMENTS = ("lightning", "dark")
    MARKS_WITHOUT_TRACKING = 2
    ROTATION_DONE_EVENT = "cathbelle.rotation_done"
    PARRY_PREFIX = "cathbelle"
    PARRY_HEAVY_OP = "heavy_hold"
    PARRY_HEAVY_PARAMS = {"heavy_kind": 3}

    HEAVY2_HOLD_TIME: float = 0.85
    HEAVY3_HOLD_TIME: float = 0.90
    HEAVY_SETTLE_TIME: float = 0.25
    Q_SETTLE_TIME: float = 0.35
    ULT_AXE_LAND_DELAY: float = 0.35
    PARRY_SETTLE_TIME: float = 0.08
    QTE_ENTRY_WINDOW: float = 2.0

    POISE_TIMER_PREFIX: str = "cathbelle_poise"
    POISE_DURATION: float = 12.0
    BUFF_DURATION: float = 12.0
    PURSUIT_CAP: int = 6

    def __init__(self, char: BaseChar) -> None:
        super().__init__(char)
        self._last_qte_switch_time: float = -1.0
        self._e_casted_for_heavy: bool = False
        self._r_casted_for_heavy: bool = False
        self._pursuit_stacks: int = 0
        self._pursuit_cycle: int = 0

    def pursuit_stacks(self) -> int:
        """当前破防周期内已估算叠加的趁胜追击层数（Boss 恢复后自动归零，纯读取无副作用）。"""
        cycle = getattr(self.combat.scheduler, "_break_cycle", 0)
        return self._pursuit_stacks if self._pursuit_cycle == cycle else 0

    def _estimated_mark_spend(self, cost: int) -> int:
        if cost <= 0:
            return 0
        if not self.state.policy.collect_element_marks:
            return cost
        available = max(int(self.state.element_marks.get(el, 0)) for el in self.MARK_ELEMENTS)
        return min(available, cost)

    def _record_pursuit(self, amount: int) -> None:
        cycle = getattr(self.combat.scheduler, "_break_cycle", 0)
        if self._pursuit_cycle != cycle:
            self._pursuit_cycle = cycle
            self._pursuit_stacks = 0
        if amount > 0:
            self._pursuit_stacks = min(self.PURSUIT_CAP, self._pursuit_stacks + amount)

    def _would_spend_dark_below_2(self, *, cost: int = 1) -> bool:
        """优先读取调度器印记预留协议（如源千代声明保留暗印记 ≥ 2）；无调度器时回退直查。"""
        if not self.state.policy.collect_element_marks:
            return False
        mech = self.mechanics
        if mech is not None and mech.mark_reserves.reserved_minimum("dark", exclude_owner=self.index) > 0:
            return mech.mark_reserves.would_spend_one_type_violate(
                "lightning", "dark", cost, marks=self.state.element_marks, exclude_owner=self.index
            )
        if self.combat.has_char("MinamotoChiyo") is None:
            return False
        dark = int(self.state.element_marks.get("dark", 0))
        lightning = int(self.state.element_marks.get("lightning", 0))
        return dark > lightning and dark - cost < 2

    def _should_preserve_dark_for_chiyo_heavy3(self) -> bool:
        """源千代队中，若重击三型会直接把暗印记消耗到 < 2（且雷印记不足替代），则改用重击二型保留暗印记。"""
        return self._would_spend_dark_below_2(cost=2)

    def _should_skip_break_heavy_for_chiyo(self) -> bool:
        """源千代队中已持有怪力增益且本次重击会把暗印记压到 < 2 时，跳过重击保留暗印记供鬼手增伤。"""
        return self._would_spend_dark_below_2(cost=1) and self._has_poise_active()

    def _is_c1(self) -> bool:
        return bool(self.combat.meta.get("cathbelle_c1", False))

    def _ult_axe_delay(self) -> float:
        raw = self.combat.meta.get("cathbelle_ult_axe_delay", self.ULT_AXE_LAND_DELAY)
        if not isinstance(raw, (str, int, float)):
            raise TypeError("Expected a numeric combat setting")
        return max(0.0, float(raw))

    def _poise_timer_key(self) -> tuple[str, int, str]:
        return ("char", self.index, self.POISE_TIMER_PREFIX)

    def _mark_poise(self) -> None:
        self._timers.set(self._poise_timer_key(), self.POISE_DURATION)

    def _has_poise_active(self) -> bool:
        return self._timers.active(self._poise_timer_key())

    def _should_qte_heavy2(self) -> bool:
        switch_in = self.last_switch_in_time
        return (
            switch_in > self.state.started_at + 0.05
            and switch_in > self.last_perform_end
            and switch_in != self._last_qte_switch_time
            and self.turn_elapsed() <= self.QTE_ENTRY_WINDOW
        )

    def _complete_heavy(self, heavy_kind: int, *, from_e: bool = False) -> None:
        if heavy_kind == 2 or from_e:
            self._mark_poise()
        if self._can_continue():
            ttl = self.POISE_DURATION if heavy_kind == 2 else self.BUFF_DURATION
            self.emit(f"cathbelle.heavy{heavy_kind}_done", _ttl=ttl)

    def op_qte_heavy2(
        self,
        *,
        duration: float | None = None,
        settle: float | None = None,
    ) -> PerformResult:
        """入场 QTE 后直接长按普攻衔接二型重击，获得 12 秒韧性提高并挂易伤。"""
        if not self._should_qte_heavy2():
            return PerformResult.COMPLETE
        self._last_qte_switch_time = self.last_switch_in_time
        hold_time = self.HEAVY2_HOLD_TIME if duration is None else duration
        wait = self.HEAVY_SETTLE_TIME if settle is None else settle
        spent = self._estimated_mark_spend(1)
        if not self.hold_attack(hold_time, settle=0.0):
            return PerformResult.RETRY
        self._record_pursuit(spent)
        self._complete_heavy(2)
        if wait > 0 and not self.char.wait_action(wait):
            return PerformResult.RETRY
        return PerformResult.COMPLETE

    def op_cast_r_for_heavy(self) -> PerformResult:
        """施放 R 并记录状态，供后续落地等待与三型重击步衔接。"""
        self._r_casted_for_heavy = False
        if not self.skill_ready("r"):
            return PerformResult.COMPLETE
        spent = self._estimated_mark_spend(2)
        if not self.cast_skill("r"):
            return PerformResult.COMPLETE if self._can_continue() else PerformResult.RETRY
        self._record_pursuit(spent)
        self._r_casted_for_heavy = True
        return PerformResult.COMPLETE

    def op_heavy_hold(
        self,
        *,
        heavy_kind: int | None = None,
        duration: float | None = None,
        settle: float | None = None,
        consume_e_casted: bool = False,
        switch_cancel: bool = False,
        preserve_dark: bool = True,
    ) -> PerformResult:
        """单步长按接二型或三型重击（heavy_kind=None 时一命自动选三型；switch_cancel=True 触发后直接切人合轴）。"""
        kind = (3 if self._is_c1() else 2) if heavy_kind is None else heavy_kind
        if kind not in (2, 3):
            raise ValueError(f"Invalid cathbelle heavy_kind: {kind!r}; expected 2 or 3")
        from_e = consume_e_casted and self._e_casted_for_heavy
        if preserve_dark and self._has_poise_active() and self._would_spend_dark_below_2(cost=kind - 1):
            if consume_e_casted:
                self._e_casted_for_heavy = False
            return PerformResult.COMPLETE
        default_hold = self.HEAVY2_HOLD_TIME if kind == 2 else self.HEAVY3_HOLD_TIME
        hold_time = default_hold if duration is None else duration
        wait = 0.0 if switch_cancel and settle is None else (self.HEAVY_SETTLE_TIME if settle is None else settle)
        spent = self._estimated_mark_spend(kind - 1)
        if not self.hold_attack(hold_time, settle=0.0):
            return PerformResult.RETRY
        self._record_pursuit(spent)
        if consume_e_casted:
            self._e_casted_for_heavy = False
        self._complete_heavy(kind, from_e=from_e)
        if wait > 0 and not self.char.wait_action(wait):
            return PerformResult.RETRY
        return PerformResult.COMPLETE

    def _e_heavy_steps(self, name_prefix: str, *, condition, switch_cancel: bool = False) -> tuple[ActionStep, ...]:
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
                "heavy_hold",
                heavy_kind=None,
                consume_e_casted=True,
                switch_cancel=switch_cancel,
                interrupt_block=InterruptKind.PREEMPT | InterruptKind.FRAME_ACTION,
                condition=lambda c, b: b._e_casted_for_heavy,
                on_fail="retry",
                name=f"{name_prefix}_heavy",
            ),
        )

    def _burst_heavy3_steps(self, delay: float) -> tuple[ActionStep, ...]:
        return (
            act_char(
                "cast_r_for_heavy",
                interrupt_block=InterruptKind.ALL,
                condition=lambda c, b: b.skill_ready("r"),
                on_fail="skip",
                name="cathbelle_r",
            ),
            act_sleep(
                delay,
                condition=lambda c, b: b._r_casted_for_heavy and delay > 0,
                name="cathbelle_r_axe_delay",
            ),
            act_char(
                "heavy_hold",
                heavy_kind=3,
                interrupt_block=InterruptKind.PREEMPT | InterruptKind.FRAME_ACTION,
                condition=lambda c, b: b._r_casted_for_heavy,
                on_fail="retry",
                name="cathbelle_r_heavy3",
            ),
        )

    def _combo_steps(
        self,
        name_prefix: str,
        *,
        hits: int,
        heavy_kind: int,
        condition=None,
    ) -> tuple[ActionStep, ...]:
        run_combo: bool | None = None

        def _cond(combat, behavior) -> bool:
            nonlocal run_combo
            if run_combo is None:
                run_combo = condition is None or bool(condition(combat, behavior))
            return run_combo

        normal_steps = self._normal_combo_steps(name_prefix, hits, _cond)
        return (
            *normal_steps,
            act_char(
                "heavy_hold",
                heavy_kind=heavy_kind,
                interrupt_block=InterruptKind.PREEMPT | InterruptKind.FRAME_ACTION,
                condition=_cond,
                on_fail="retry",
                name=f"{name_prefix}_heavy",
            ),
        )

    def plan_actions(self) -> Sequence[ActionStep]:
        self._e_casted_for_heavy = False
        self._r_casted_for_heavy = False
        axe_delay = self._ult_axe_delay()
        return (
            act_char(
                "qte_heavy2",
                interrupt_block=InterruptKind.PREEMPT | InterruptKind.FRAME_ACTION,
                condition=lambda c, b: b._should_qte_heavy2(),
                on_fail="retry",
                name="cathbelle_qte_heavy2",
            ),
            act_skill_once(
                "q",
                settle=self.Q_SETTLE_TIME,
                interrupt_block=InterruptKind.ALL,
                condition=lambda c, b: b.skill_ready("q"),
                on_fail="skip",
                name="cathbelle_q",
            ),
            *self._e_heavy_steps(
                "cathbelle_e_heavy",
                condition=lambda c, b: b.skill_ready("e"),
            ),
            *self._combo_steps(
                "cathbelle_poise_n2_heavy2",
                hits=2,
                heavy_kind=2,
                condition=lambda c, b: not b._has_poise_active(),
            ),
            *self._burst_heavy3_steps(axe_delay),
            *self._combo_steps(
                "cathbelle_n4_heavy3",
                hits=4,
                heavy_kind=3,
                condition=lambda c, b: not b.turn_timed_out(),
            ),
            *self._e_heavy_steps(
                "cathbelle_refresh_e_heavy",
                condition=lambda c, b: b.skill_ready("e"),
                switch_cancel=True,
            ),
            act_custom(self._finish_rotation, on_fail="skip", name="finish_cathbelle_rotation"),
        )


class Cathbelle(RoleBreak):
    behavior_cls = CathbelleBehavior
    display_name = "姬瑟贝露"
    ATTACK_STEP_INTERVALS = (0.22, 0.76, 0.78, 0.48, 0.78)
    preempt_on_parry = True
    defer_opening = True
