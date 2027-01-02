"""Shalle 的角色动作和连招。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from src.char.base_char import BaseChar, SkillCastResult
from src.char.roles import RoleBurst
from src.combat.combat_events import InterruptKind
from src.combat.default_scheduler.actions import (
    ActionStep,
    PerformResult,
    act_char,
    act_custom,
    act_normal,
    act_skill_once,
)
from src.combat.default_scheduler.tags import TAG_ACTION_WARMUP_REPLACEABLE

from .roles import RoleBurstBehavior

if TYPE_CHECKING:
    from src.combat.combat import Combat


class ShalleBehavior(RoleBurstBehavior):
    SPEAR_HOLD_DURATION = 0.85
    SPEAR_SETTLE = 0.25
    FOLLOWUP_ATTACKS = 2
    POST_SKILL_DELAY = 0.35
    POST_BURST_DELAY = 0.45
    # 解包 10900212 (E) 重击打断在 1.18s 开放；10900213 (R) InputIgnoreData 持续 3.82s。
    E_CANCEL_SETTLE = 1.20
    R_CANCEL_SETTLE = 3.90
    COURAGE_DURATION = 8.0
    SPEAR_WINDOW_DURATION = 8.0
    ENTRY_SKILL_CD = 24.0
    MAX_FIELD_DURATION = 10.0

    def __init__(self, char: BaseChar) -> None:
        super().__init__(char)
        self._last_entry_switch_time: float = -1.0
        self._can_chain_5a: bool = False

    def _courage_timer_key(self) -> tuple[str, int, str]:
        return ("char", self.index, "shalle_courage")

    def _spear_window_timer_key(self) -> tuple[str, int, str]:
        return ("char", self.index, "shalle_spear_window")

    @staticmethod
    def water_light_marks(combat: Combat) -> int:
        marks = combat.state.element_marks
        return max(int(marks.get("water", 0)), int(marks.get("light", 0)))

    @classmethod
    def has_boost_marks(cls, combat: Combat, minimum: int = 2) -> bool:
        if not combat.state.policy.collect_element_marks:
            return True
        return cls.water_light_marks(combat) >= minimum

    def _sync_entry_state(self) -> None:
        switch_in = self.last_switch_in_time
        if switch_in >= 0 and switch_in != self._last_entry_switch_time:
            self._last_entry_switch_time = switch_in
            # 入场星携技「踏波」冷却由调度器统一维护，触发后普攻才可直接派生第五段。
            self._can_chain_5a = self.entry_triggered_this_turn()

    def has_courage(self) -> bool:
        return self._timers.active(self._courage_timer_key())

    def has_spear_window(self) -> bool:
        return self._timers.active(self._spear_window_timer_key())

    def can_land_boosted_spear(self, hold_duration: float | None = None) -> bool:
        """检查投枪强化窗口剩余时间是否足够覆盖本次蓄力命中（预留技能后摇计时偏差）。"""
        if not self.has_spear_window():
            return False
        need = (self.SPEAR_HOLD_DURATION if hold_duration is None else hold_duration) + self.POST_SKILL_DELAY
        return self._timers.remaining(self._spear_window_timer_key()) > need

    def can_chain_5a(self) -> bool:
        self._sync_entry_state()
        return self._can_chain_5a

    def _grant_courage(self, *, duration: float | None = None) -> None:
        ttl = self.COURAGE_DURATION if duration is None else max(0.0, duration)
        if ttl <= 0:
            self._clear_courage()
            return
        self._timers.set(self._courage_timer_key(), ttl)

    def _clear_courage(self) -> None:
        self._timers.cancel(self._courage_timer_key())

    def _grant_spear_window(self) -> None:
        self._timers.set(self._spear_window_timer_key(), self.SPEAR_WINDOW_DURATION)

    def can_refill(self) -> bool:
        """检查当前暖机轴能否出手。入场派生仅在没有勇毅时可用。"""
        if self.skill_ready("q") or self.skill_ready("e"):
            return True
        return self.can_land_boosted_spear() if self.has_courage() else self.can_chain_5a()

    def should_defer_skill_turn(self) -> bool:
        return False

    def op_cast_e(self) -> PerformResult:
        self._sync_entry_state()
        if not self.skill_ready("e"):
            return PerformResult.COMPLETE
        started = self.task.active_time()
        result = self.cast_skill_once("e", settle=self.POST_SKILL_DELAY)
        if result is SkillCastResult.CONFIRMED:
            self._grant_courage()
            self._grant_spear_window()
            self._can_chain_5a = False
            remaining = max(0.0, self.E_CANCEL_SETTLE - (self.task.active_time() - started))
            if remaining > 0 and not self.char.wait_action(remaining):
                return PerformResult.RETRY
        return PerformResult.COMPLETE if self._can_continue() else PerformResult.RETRY

    def op_cast_r(self) -> PerformResult:
        self._sync_entry_state()
        if not self.skill_ready("r"):
            return PerformResult.COMPLETE
        started = self.task.active_time()
        result = self.cast_skill_once("r", settle=self.POST_SKILL_DELAY)
        if result is SkillCastResult.CONFIRMED:
            self._grant_courage()
            self._grant_spear_window()
            self._can_chain_5a = False
            # 核实 R 输入屏蔽（3.82s）与投枪衔接，避免重击蓄力被大招演出吞掉。
            remaining = max(self.POST_BURST_DELAY, self.R_CANCEL_SETTLE - (self.task.active_time() - started))
            if remaining > 0 and not self.char.wait_action(remaining):
                return PerformResult.RETRY
        return PerformResult.COMPLETE if self._can_continue() else PerformResult.RETRY

    def op_throw_spear(
        self,
        *,
        duration: float | None = None,
        settle: float | None = None,
        require_courage: bool = False,
    ) -> PerformResult:
        self._sync_entry_state()
        if require_courage and not self.has_courage():
            return PerformResult.COMPLETE
        had_courage = self.has_courage()
        hold_time = self.SPEAR_HOLD_DURATION if duration is None else duration
        wait = self.SPEAR_SETTLE if settle is None else settle
        if not self.hold_attack(hold_time, settle=wait):
            return PerformResult.RETRY
        if had_courage:
            self._clear_courage()
            # 勇毅投枪结束后施放普攻，可直接派生普攻第五段。
            self._can_chain_5a = True
        else:
            self._can_chain_5a = False
        return PerformResult.COMPLETE

    def op_followup_2a(self, *, count: int | None = None) -> PerformResult:
        self._sync_entry_state()
        attacks = self.FOLLOWUP_ATTACKS if count is None else count
        chained = self._can_chain_5a
        if not self.normal_attack(attacks, start_segment=4 if chained else 0):
            return PerformResult.RETRY
        if chained and attacks >= self.FOLLOWUP_ATTACKS:
            # 第五、六段普攻命中后获得 1 枚水印记与 8 秒「勇毅」；扣除末击后摇近似对齐命中时刻。
            interval = max(0.0, float(getattr(self.char, "ATTACK_INTERVAL", 0.22)))
            self._grant_courage(duration=self.COURAGE_DURATION - interval)
            self._can_chain_5a = False
        return PerformResult.COMPLETE

    def _finish_rotation(self, combat: Combat, behavior: ShalleBehavior) -> PerformResult:
        if not self._can_continue():
            return PerformResult.COMPLETE
        self.emit("shalle.rotation_ended", _ttl=10.0)
        self.emit("role.dps_done", _ttl=10.0)
        return PerformResult.COMPLETE

    def plan_actions(self) -> Sequence[ActionStep] | None:
        self._sync_entry_state()
        if (
            not self.has_courage()
            and not self.can_chain_5a()
            and not self.skill_ready("q")
            and not self.skill_ready("e")
            and not self.skill_ready("r")
        ):
            return (
                act_normal(1, on_fail="skip", name="shalle_idle_fill"),
                act_custom(self._finish_rotation, on_fail="skip", name="finish_shalle_rotation"),
            )
        return (
            *_burst_core_steps("shalle"),
            act_custom(self._finish_rotation, on_fail="skip", name="finish_shalle_rotation"),
        )


def _burst_core_steps(prefix: str) -> tuple[ActionStep, ...]:
    """动态勇毅爆发轴：先消耗已有勇毅防覆盖，再按 E → 投枪 → R → 后摇 → 投枪 → 5A6A → 投枪 推进。"""
    return (
        act_skill_once(
            "q",
            interrupt_block=InterruptKind.PREEMPT,
            condition=lambda c, b: b.skill_ready("q"),
            on_fail="skip",
            name=f"{prefix}_q",
        ),
        act_char(
            "throw_spear",
            require_courage=True,
            interrupt_block=InterruptKind.PREEMPT,
            condition=lambda c, b: (
                b.has_courage() and b.can_land_boosted_spear() and (b.skill_ready("e") or b.skill_ready("r"))
            ),
            on_fail="skip",
            name=f"{prefix}_pre_spear",
        ),
        act_char(
            "cast_e",
            interrupt_block=InterruptKind.PREEMPT,
            condition=lambda c, b: b.skill_ready("e") and (not b.has_courage() or not b.can_land_boosted_spear()),
            on_fail="skip",
            name=f"{prefix}_e",
        ),
        act_char(
            "throw_spear",
            require_courage=True,
            interrupt_block=InterruptKind.PREEMPT,
            condition=lambda c, b: b.has_courage() and b.can_land_boosted_spear(),
            on_fail="skip",
            name=f"{prefix}_spear_1",
        ),
        act_char(
            "cast_r",
            interrupt_block=InterruptKind.PREEMPT,
            condition=lambda c, b: b.skill_ready("r") and (not b.has_courage() or not b.can_land_boosted_spear()),
            on_fail="skip",
            name=f"{prefix}_r",
        ),
        act_char(
            "throw_spear",
            require_courage=True,
            interrupt_block=InterruptKind.PREEMPT,
            condition=lambda c, b: b.has_courage(),
            on_fail="skip",
            name=f"{prefix}_spear_2",
        ),
        act_char(
            "followup_2a",
            count=ShalleBehavior.FOLLOWUP_ATTACKS,
            condition=lambda c, b: not b.has_courage() and b.can_chain_5a(),
            on_fail="skip",
            name=f"{prefix}_followup_5a6a",
        ),
        act_char(
            "throw_spear",
            require_courage=True,
            interrupt_block=InterruptKind.PREEMPT,
            condition=lambda c, b: b.has_courage(),
            on_fail="skip",
            name=f"{prefix}_spear_3",
        ),
    )


def refill_steps() -> tuple[ActionStep, ...]:
    warmup_tags = (TAG_ACTION_WARMUP_REPLACEABLE,)
    return (
        act_skill_once(
            "q",
            interrupt_block=InterruptKind.PREEMPT,
            condition=lambda c, b: b.skill_ready("q"),
            on_fail="skip",
            name="shalle_al_warmup_q",
            tags=warmup_tags,
        ),
        act_char(
            "throw_spear",
            require_courage=True,
            interrupt_block=InterruptKind.PREEMPT,
            condition=lambda c, b: b.has_courage() and b.can_land_boosted_spear(),
            on_fail="skip",
            name="shalle_al_warmup_pre_spear",
            tags=warmup_tags,
        ),
        act_char(
            "cast_e",
            interrupt_block=InterruptKind.PREEMPT,
            condition=lambda c, b: b.skill_ready("e") and (not b.has_courage() or not b.can_land_boosted_spear()),
            on_fail="skip",
            name="shalle_al_warmup_e",
            tags=warmup_tags,
        ),
        act_char(
            "throw_spear",
            require_courage=True,
            interrupt_block=InterruptKind.PREEMPT,
            condition=lambda c, b: b.has_courage() and b.can_land_boosted_spear(),
            on_fail="skip",
            name="shalle_al_warmup_spear",
            tags=warmup_tags,
        ),
        act_char(
            "followup_2a",
            count=ShalleBehavior.FOLLOWUP_ATTACKS,
            condition=lambda c, b: not b.has_courage() and b.can_chain_5a(),
            on_fail="skip",
            name="shalle_al_warmup_2a",
            tags=warmup_tags,
        ),
    )


def team_burst_steps() -> tuple[ActionStep, ...]:
    return _burst_core_steps("shalle_al_burst")


def break_extend_steps() -> tuple[ActionStep, ...]:
    """破防期续打短轴：优先投枪消耗勇毅，无勇毅时经 5A6A 恢复勇毅与水印记并接投枪。"""
    return _burst_core_steps("shalle_al_ext")


class Shalle(RoleBurst):
    behavior_cls = ShalleBehavior
    display_name = "夏儿"
    # 解包 10900201~10900205 五段普攻；投枪后派生 5A/6A 从索引 4 起步，第六段沿用第五段重击打断窗口 0.38s。
    ATTACK_STEP_INTERVALS = (0.22, 0.33, 0.56, 0.41, 0.38, 0.38)
    defer_opening = True
