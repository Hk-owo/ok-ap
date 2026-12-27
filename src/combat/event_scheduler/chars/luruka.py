"""璐璐卡专属行为：提供智慧之灵充能管理、E 后加速半/全重击与减防复用。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from src.char.luruka import Luruka
from src.combat.combat_events import InterruptKind

from ..actions import ActionStep, PerformResult, act_char, act_custom, act_skill_once
from .roles import RoleEndow

if TYPE_CHECKING:
    from src.char.base_char import BaseChar
    from src.combat.combat import Combat


class LurukaBehavior(RoleEndow):
    char: Luruka
    HALF_HEAVY_DURATION = 1.0
    FULL_HEAVY_DURATION = 1.7
    HEAVY_SETTLE = 0.25
    E_CD = 24.0
    E_MAX_CHARGES = 2
    WISDOM_SPIRIT_DURATION = 10.0
    WISDOM_BUFF_DURATION = 24.0
    R_MISS_BACKOFF = 8.0
    E_ACCEL_WINDOW = 3.0

    def __init__(self, char: BaseChar) -> None:
        super().__init__(char)
        self._last_e_cast_at: float = -1.0
        self._e_recharges: list[float] = []

    def _prune_e_recharges(self) -> None:
        now = self.clock.now
        while self._e_recharges and self._e_recharges[0] <= now + 1e-9:
            self._e_recharges.pop(0)

    def estimated_e_charges(self) -> int:
        self._prune_e_recharges()
        charges = max(0, self.E_MAX_CHARGES - len(self._e_recharges))
        if self.is_current_char:
            ready = self.skill_ready("e")
            if ready and charges == 0:
                if self._e_recharges:
                    self._e_recharges.pop(0)
                charges = max(1, self.E_MAX_CHARGES - len(self._e_recharges))
            elif not ready:
                charges = 0
        return charges

    def _record_e_spent(self) -> None:
        self._prune_e_recharges()
        now = self.clock.now
        base = self._e_recharges[-1] if self._e_recharges else now
        if len(self._e_recharges) < self.E_MAX_CHARGES:
            self._e_recharges.append(base + self.E_CD)

    def _wisdom_buff_key(self) -> tuple[str, str]:
        return ("team", "luruka_wisdom_buff")

    def _r_used_key(self) -> tuple[str, int, str]:
        return ("char", self.index, "luruka_r_used")

    def _has_wisdom_buff_active(self) -> bool:
        return self.state.policy.track_timers and self.timers.is_active(self._wisdom_buff_key())

    def _mark_wisdom_spirit(self) -> None:
        self._last_e_cast_at = self.clock.now
        self._record_e_spent()
        if self.state.policy.track_timers:
            self.timers.set(self._wisdom_buff_key(), self.WISDOM_BUFF_DURATION)

    def _mark_r_used(self, duration: float | None = None) -> None:
        ttl = self.WISDOM_BUFF_DURATION if duration is None else duration
        self._timers.set(self._r_used_key(), ttl)

    def mark_r_checked_unavailable(self) -> None:
        if not self._has_r_used_recently() and not self.skill_ready("r"):
            self._mark_r_used(self.R_MISS_BACKOFF)

    def _has_r_used_recently(self) -> bool:
        return self._timers.active(self._r_used_key())

    @staticmethod
    def needs_def_shred(combat: Combat) -> bool:
        state = combat.state
        return state.policy.track_timers and not state.timers.is_active(("team", "luruka_def_shred"))

    def has_useful_turn(self) -> bool:
        return (
            self.estimated_e_charges() > 0
            or self.needs_def_shred(self.combat)
            or self.combat.slot_state(self.char).burst_ready
            or not self._has_r_used_recently()
        )

    def op_luruka_r(self) -> PerformResult:
        if not self.skill_ready("r"):
            self.mark_r_checked_unavailable()
            return PerformResult.COMPLETE
        if self.cast_skill_once("r").sent:
            self._mark_r_used()
        return PerformResult.COMPLETE if self._can_continue() else PerformResult.RETRY

    def _has_e_accel(self) -> bool:
        return self._last_e_cast_at >= 0 and 0.0 <= self.clock.now - self._last_e_cast_at <= self.E_ACCEL_WINDOW

    @staticmethod
    def spirit_step(name: str, *, interrupt_block: InterruptKind | None = None) -> ActionStep:
        return act_char(
            "cast_wisdom_spirits",
            max_casts=1,
            uninterruptible=True,
            interrupt_block=interrupt_block,
            condition=lambda c, b: b.skill_ready("e"),
            on_fail="skip",
            name=name,
        )

    @staticmethod
    def half_heavy_step(name: str) -> ActionStep:
        return act_char(
            "half_heavy",
            uninterruptible=True,
            condition=lambda c, b: not b._should_skip_heavy(),
            on_fail="skip",
            name=name,
        )

    def _endow_heavy_step(self) -> ActionStep:
        return self.half_heavy_step("luruka_half_heavy")

    @classmethod
    def support_steps(cls, prefix: str) -> tuple[ActionStep, ...]:
        """队伍短轴的召唤、减防、爆发。Q 的时机和交接事件由队伍决定。"""
        return (
            cls.spirit_step(f"{prefix}_e"),
            cls.half_heavy_step(f"{prefix}_heavy"),
            act_char(
                "luruka_r",
                uninterruptible=True,
                condition=lambda c, b: b.skill_ready("r"),
                on_fail="skip",
                name=f"{prefix}_r",
            ),
        )

    def op_cast_wisdom_spirits(self, *, max_casts: int | None = None, settle: float | None = None) -> bool:
        # 默认每轮释放 1 层 E 维持智慧之灵增益，保留第二层充能供下轮循环衔接。
        casts = 1 if max_casts is None else max_casts
        wait = self.char.WISDOM_CAST_SETTLE if settle is None else settle
        cast_any = False
        for _ in range(casts):
            if not self._can_continue():
                return False
            if not self.skill_ready("e"):
                break
            if not self.cast_skill_once("e", settle=wait).sent:
                break
            cast_any = True
            self._mark_wisdom_spirit()
        return self._can_continue() if cast_any or self._can_continue() else False

    def _should_skip_heavy(self) -> bool:
        return self.char._should_skip_heavy()

    def _heavy(self, duration: float, settle: float | None) -> PerformResult:
        wait = self.HEAVY_SETTLE if settle is None else settle
        if not self.hold_attack(duration, settle=wait):
            return PerformResult.RETRY
        self.char._mark_def_shred()
        return PerformResult.COMPLETE

    def op_half_heavy(self, *, settle: float | None = None) -> PerformResult:
        duration = self.HALF_HEAVY_DURATION
        if self._has_e_accel():
            raw = self.combat.meta.get("luruka_accel_half_heavy_duration")
            if raw is not None and not isinstance(raw, (str, int, float)):
                raise TypeError("Expected a numeric combat setting")
            if raw is not None:
                duration = max(0.0, float(raw))
        return self._heavy(duration, settle)

    def op_full_heavy(self, *, settle: float | None = None) -> PerformResult:
        return self._heavy(self.FULL_HEAVY_DURATION, settle)

    def plan_actions(self) -> Sequence[ActionStep] | None:
        return (
            act_skill_once(
                "q",
                uninterruptible=True,
                interrupt_block=InterruptKind.PREEMPT,
                condition=lambda c, b: b.skill_ready("q"),
                on_fail="skip",
                name="luruka_q",
            ),
            self.spirit_step("luruka_e", interrupt_block=InterruptKind.PREEMPT),
            self._endow_heavy_step(),
            act_skill_once(
                "r",
                uninterruptible=True,
                interrupt_block=InterruptKind.PREEMPT,
                condition=lambda c, b: b.skill_ready("r"),
                on_fail="skip",
                name="luruka_r",
            ),
            act_custom(self._mark_buff, on_fail="skip", name="mark_endow_buff"),
            act_custom(self._emit_done, on_fail="skip", name="emit_endow_ready"),
        )
