"""璐璐卡专属行为：提供智慧之灵充能管理、E 后加速半/全重击与减防复用。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from src.char.base_char import BaseChar, SkillCastResult
from src.combat.combat_events import InterruptKind
from src.combat.default_scheduler.actions import ActionStep, PerformResult, act_char, act_custom, act_skill_once

from .roles import RoleEndowBehavior

if TYPE_CHECKING:
    from src.combat.combat import Combat


class LurukaBehavior(RoleEndowBehavior):
    char: Luruka
    # 解包 10800210（含 0.25s 长按触发）：E 加速 1/2 阶段为 1.03s/1.85s，无加速为 1.73s/2.97s。
    ACCEL_HALF_HEAVY_DURATION = 1.2
    ACCEL_FULL_HEAVY_DURATION = 2.0
    HALF_HEAVY_DURATION = 1.85
    FULL_HEAVY_DURATION = 3.1
    HEAVY_SETTLE = 0.25
    FULL_HEAVY_SETTLE = 0.40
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
        now = self._now()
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
        now = self._now()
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
        self._last_e_cast_at = self._now()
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
        ready = self.read_skill_state("r")
        if ready is not True:
            if ready is False:
                self.mark_r_checked_unavailable()
            return PerformResult.COMPLETE
        result = self.cast_skill_once("r")
        if result is SkillCastResult.CONFIRMED:
            self._mark_r_used()
        elif result is SkillCastResult.SENT:
            self._mark_r_used(self.R_MISS_BACKOFF)
        else:
            return PerformResult.RETRY
        return PerformResult.COMPLETE if self._can_continue() else PerformResult.RETRY

    def _has_e_accel(self) -> bool:
        return self._last_e_cast_at >= 0 and 0.0 <= self._now() - self._last_e_cast_at <= self.E_ACCEL_WINDOW

    @staticmethod
    def spirit_step(
        name: str, *, interrupt_block: InterruptKind = InterruptKind.PREEMPT | InterruptKind.FRAME_ACTION
    ) -> ActionStep:
        return act_char(
            "cast_wisdom_spirits",
            max_casts=1,
            interrupt_block=interrupt_block,
            condition=lambda c, b: b.skill_ready("e"),
            on_fail="skip",
            name=name,
        )

    @staticmethod
    def half_heavy_step(name: str) -> ActionStep:
        return act_char(
            "half_heavy",
            interrupt_block=InterruptKind.ALL,
            condition=lambda c, b: not b._should_skip_heavy(),
            on_fail="skip",
            name=name,
        )

    def _endow_heavy_step(self) -> ActionStep:
        meta = getattr(self.combat, "meta", None) or {}
        heavy_mode = meta.get("luruka_heavy_mode", "half")
        if heavy_mode is not None and heavy_mode not in ("half", "full"):
            raise ValueError(f"Invalid luruka_heavy_mode: {heavy_mode!r}; expected 'half', 'full', or None")
        if heavy_mode is None:
            return act_custom(
                lambda c, b: PerformResult.COMPLETE,
                condition=lambda c, b: False,
                on_fail="skip",
                name="luruka_heavy_disabled",
            )
        skip_if_active = bool(meta.get("luruka_skip_active_shred", "luruka_heavy_mode" not in meta))
        return act_char(
            f"{heavy_mode}_heavy",
            interrupt_block=InterruptKind.ALL,
            condition=(lambda c, b: not b._should_skip_heavy()) if skip_if_active else None,
            on_fail="skip",
            name=f"luruka_{heavy_mode}_heavy",
        )

    @classmethod
    def support_steps(cls, prefix: str) -> tuple[ActionStep, ...]:
        """队伍短轴的召唤、减防、爆发。Q 的时机和交接事件由队伍决定。"""
        return (
            cls.spirit_step(f"{prefix}_e"),
            cls.half_heavy_step(f"{prefix}_heavy"),
            act_char(
                "luruka_r",
                interrupt_block=InterruptKind.ALL,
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
            result = self.cast_skill_once("e", settle=wait)
            if not result.sent:
                break
            cast_any = True
            if result is SkillCastResult.CONFIRMED:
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
        if self._has_e_accel():
            duration = self.ACCEL_HALF_HEAVY_DURATION
            raw = self.combat.meta.get("luruka_accel_half_heavy_duration")
            if raw is not None and not isinstance(raw, (str, int, float)):
                raise TypeError("Expected a numeric combat setting")
            if raw is not None:
                duration = max(0.0, float(raw))
        else:
            duration = self.HALF_HEAVY_DURATION
        return self._heavy(duration, settle)

    def op_full_heavy(self, *, settle: float | None = None) -> PerformResult:
        duration = self.ACCEL_FULL_HEAVY_DURATION if self._has_e_accel() else self.FULL_HEAVY_DURATION
        wait = self.FULL_HEAVY_SETTLE if settle is None else settle
        return self._heavy(duration, wait)

    def plan_actions(self) -> Sequence[ActionStep] | None:
        return (
            act_skill_once(
                "q",
                interrupt_block=InterruptKind.PREEMPT,
                condition=lambda c, b: b.skill_ready("q"),
                on_fail="skip",
                name="luruka_q",
            ),
            self.spirit_step("luruka_e", interrupt_block=InterruptKind.PREEMPT),
            self._endow_heavy_step(),
            act_char(
                "luruka_r",
                interrupt_block=InterruptKind.PREEMPT,
                on_fail="skip",
                name="luruka_r",
            ),
            self._endow_buff_step(("e",)),
            act_custom(self._emit_done, on_fail="skip", name="emit_endow_ready"),
        )


class Luruka(BaseChar):
    behavior_cls = LurukaBehavior
    display_name = "璐璐卡"
    ATTACK_STEP_INTERVALS = (0.43, 0.22, 0.66)
    HALF_HEAVY_DURATION = LurukaBehavior.HALF_HEAVY_DURATION
    FULL_HEAVY_DURATION = LurukaBehavior.FULL_HEAVY_DURATION
    HEAVY_SETTLE = LurukaBehavior.HEAVY_SETTLE
    MAX_WISDOM_CASTS = 2
    WISDOM_CAST_SETTLE = 0.35
    PRE_HEAVY_ATTACKS = 0
    DEF_SHRED_TIMER_KEY = ("team", "luruka_def_shred")
    DEF_SHRED_DURATION = 24.0

    def _can_continue(self) -> bool:
        """保留给旧工坊角色子类判定本轮是否仍可继续行动。"""
        return self.behavior._can_continue()

    def _mark_def_shred(self) -> None:
        if self.state.policy.track_timers:
            self.state.timers.set(self.DEF_SHRED_TIMER_KEY, self.DEF_SHRED_DURATION)

    def _has_def_shred_active(self) -> bool:
        return self.state.policy.track_timers and self.state.timers.is_active(self.DEF_SHRED_TIMER_KEY)

    def _has_burst_mark(self) -> bool:
        if not self.state.policy.collect_element_marks:
            return True
        marks = self.state.element_marks
        return marks.get("water", 0) > 0 or marks.get("ice", 0) > 0

    def _should_skip_heavy(self) -> bool:
        if not self._has_def_shred_active():
            return False
        r_ready = self.skill_ready("r")
        if not self._has_def_shred_active():
            return False
        return not r_ready or self._has_burst_mark()

    def cast_heavy_debuff(
        self,
        *,
        mode: str,
        pre_attacks: int | None = None,
        settle: float | None = None,
        skip_if_active: bool = False,
    ) -> bool:
        """显式指定重击档位（'half' 或 'full'）以挂上 21% 减防与水印记。"""
        if mode not in ("half", "full"):
            raise ValueError(f"Invalid luruka heavy mode: {mode!r}; expected 'half' or 'full'")
        if skip_if_active and self._should_skip_heavy():
            return True
        attacks = self.PRE_HEAVY_ATTACKS if pre_attacks is None else pre_attacks
        if attacks > 0 and not self.normal_attack(attacks):
            return False
        return self.behavior.execute_char_op(f"{mode}_heavy", {"settle": settle}) is PerformResult.COMPLETE

    def cast_wisdom_spirits(
        self,
        *,
        max_casts: int | None = None,
        settle: float | None = None,
    ) -> bool:
        """连续释放最多两层充能的 E（浮流之源）召唤智慧之灵。"""
        casts = self.MAX_WISDOM_CASTS if max_casts is None else max_casts
        return (
            self.behavior.execute_char_op("cast_wisdom_spirits", {"max_casts": casts, "settle": settle})
            is PerformResult.COMPLETE
        )
