"""TushanXiaoyu 的角色动作和连招。"""

from __future__ import annotations

from collections.abc import Sequence
from math import inf
from typing import TYPE_CHECKING, cast

from src.char.base_char import BaseChar
from src.char.roles import RoleAssault
from src.combat.combat_events import InterruptKind
from src.combat.default_scheduler.actions import (
    ActionStep,
    PerformResult,
    act_char,
    act_custom,
    act_hold,
    act_normal,
    act_skill,
)
from src.combat.default_scheduler.vision import AsyncSnapshot
from src.combat.default_scheduler.vision.xiaoyu_fan import XIAOYU_FAN_SNAPSHOT_KEY

from .roles import RoleAssaultBehavior

if TYPE_CHECKING:
    from src.combat.default_scheduler.scheduler import DefaultScheduler


class TushanXiaoyuBehavior(RoleAssaultBehavior):
    BOND_DURATION: float = 10.0
    MAX_FIELD_DURATION: float = 15.0
    SKIP_STEAL_HEAVY: bool = True
    DONE_EVENT: str = "tushan.bond_done"
    BUFF_DURATION: float = 12.0

    def __init__(self, char: BaseChar) -> None:
        super().__init__(char)
        self._burst_until: float = -inf
        self._bonded_angle: float = 60.0

    def _has_recent_burst(self) -> bool:
        return self._now() < self._burst_until

    def _read_fan_snapshot(self) -> AsyncSnapshot | None:
        if self._rotation is not None and self._step_frame is not None:
            from src.image.xiaoyu_fan import read_xiaoyu_fan

            return AsyncSnapshot(read_xiaoyu_fan(self._step_frame), 0, self._now())
        scheduler = cast("DefaultScheduler | None", self.combat.scheduler)
        if scheduler is None or not hasattr(scheduler, "get_snapshot"):
            return None
        return scheduler.get_snapshot(XIAOYU_FAN_SNAPSHOT_KEY, require_current_epoch=True)

    def _should_steal_heavy(self) -> bool:
        if self.SKIP_STEAL_HEAVY or self.combat.meta.get("tushan_skip_steal_heavy", False):
            return False
        # 破防窗口内且 R 已就绪时优先立刻开 R 进结缘，避免起手偷重击消耗破防时间；
        # 非破防起手保留偷重击以触发「玉未央」攻击力被动叠层。
        return not self.state.boss.broken

    def _charge_steps(self) -> tuple[ActionStep, ...]:
        return (
            act_skill(
                "e",
                uninterruptible=True,
                interrupt_block=InterruptKind.PREEMPT,
                condition=lambda c, b: b.skill_ready("e"),
                on_fail="skip",
                name="xiaoyu_charge_e",
            ),
            act_hold(
                0.65,
                settle=0.15,
                uninterruptible=True,
                interrupt_block=InterruptKind.PREEMPT,
                condition=lambda c, b: not b._has_recent_burst() and b.state.element_marks.get("wind", 0) > 0,
                on_fail="skip",
                name="xiaoyu_e_special_heavy",
            ),
            act_char("xiaoyu_charge_tick", on_fail="retry", name="xiaoyu_charge_tick"),
        )

    def plan_actions(self) -> Sequence[ActionStep]:
        self._burst_until = -inf
        self._bonded_angle = 60.0
        if self.skill_ready("r"):
            return (
                act_hold(
                    0.65,
                    settle=0.15,
                    uninterruptible=True,
                    interrupt_block=InterruptKind.PREEMPT,
                    condition=lambda c, b: b._should_steal_heavy(),
                    on_fail="skip",
                    name="xiaoyu_steal_heavy",
                ),
                act_skill(
                    "q",
                    uninterruptible=True,
                    interrupt_block=InterruptKind.PREEMPT,
                    condition=lambda c, b: b.skill_ready("q"),
                    on_fail="skip",
                    name="xiaoyu_qibo",
                ),
                act_char(
                    "xiaoyu_burst",
                    uninterruptible=True,
                    interrupt_block=InterruptKind.PREEMPT,
                    on_fail="skip",
                    name="xiaoyu_burst",
                ),
                act_normal(
                    1,
                    on_fail="skip",
                    condition=lambda c, b: b._has_recent_burst(),
                    name="xiaoyu_burst_tornado",
                ),
                act_skill(
                    "e",
                    uninterruptible=True,
                    interrupt_block=InterruptKind.PREEMPT,
                    condition=lambda c, b: b.skill_ready("e"),
                    on_fail="skip",
                    name="xiaoyu_e",
                ),
                act_char("xiaoyu_bond_tick", on_fail="retry", name="xiaoyu_bond_tick"),
                act_custom(self._emit_xiaoyu_done, on_fail="skip", name="emit_tushan_done"),
            )
        # 无 R 时先利用 E 派生特殊重击加速充能（+40 缘结值），再由 charge_tick 经末段普攻派生特殊重击补满结缘。
        return (
            act_skill(
                "q",
                uninterruptible=True,
                interrupt_block=InterruptKind.PREEMPT,
                condition=lambda c, b: b.skill_ready("q"),
                on_fail="skip",
                name="xiaoyu_qibo",
            ),
            *self._charge_steps(),
            act_skill(
                "e",
                uninterruptible=True,
                interrupt_block=InterruptKind.PREEMPT,
                condition=lambda c, b: b.skill_ready("e"),
                on_fail="skip",
                name="xiaoyu_e",
            ),
            act_char("xiaoyu_bond_tick", on_fail="retry", name="xiaoyu_bond_tick"),
            act_custom(self._emit_xiaoyu_done, on_fail="skip", name="emit_tushan_done"),
        )

    def op_xiaoyu_burst(self) -> PerformResult:
        if self.cast_skill("r"):
            self._burst_until = self._now() + 6.0
            return PerformResult.COMPLETE
        if not self._can_continue():
            return PerformResult.RETRY
        self.prepend_actions(self._charge_steps())
        return PerformResult.COMPLETE

    def op_xiaoyu_charge_tick(
        self,
        *,
        started: float | None = None,
        next_heavy: float | None = None,
        next_attack: float | None = None,
        next_burst: float | None = None,
        saw_bond: bool = False,
        last_snap_ts: float = -1.0,
    ) -> PerformResult:
        """无状态参数递归充能：先挂下一拍再输入，闪光打断时仍可续打。"""
        if not self._can_continue():
            return PerformResult.RETRY

        frame = self._step_frame
        now = self._now()
        started = now if started is None else started
        next_heavy = (now + 0.45) if next_heavy is None else next_heavy
        next_attack = now if next_attack is None else next_attack
        next_burst = now if next_burst is None else next_burst

        if now - started >= 10.0:
            return PerformResult.COMPLETE

        snapshot = self._read_fan_snapshot()
        fan = snapshot.value if snapshot is not None else None
        bonded = fan is not None and (fan.bonded or (now < self._burst_until and fan.lit))
        if snapshot is not None and snapshot.timestamp != last_snap_ts:
            if bonded and saw_bond:
                self._bonded_angle = fan.angle
                return PerformResult.COMPLETE
            saw_bond = bonded
            last_snap_ts = snapshot.timestamp

        charging = not bonded and now >= self._burst_until

        if frame is not None and charging and now >= next_burst and self.skill_ready("r", frame=frame):
            self.prepend_actions(
                (
                    act_char(
                        "xiaoyu_charge_tick",
                        started=started,
                        next_heavy=next_heavy,
                        next_attack=next_attack,
                        next_burst=now + 2.0,
                        saw_bond=saw_bond,
                        last_snap_ts=last_snap_ts,
                        on_fail="retry",
                        name="xiaoyu_charge_tick",
                    ),
                ),
            )
            if self.cast_skill("r"):
                self._burst_until = self._now() + 6.0
            return PerformResult.COMPLETE

        do_heavy = now >= next_attack and charging and now >= next_heavy
        do_normal = now >= next_attack and not do_heavy
        next_heavy_at = (now + 1.6) if do_heavy else next_heavy
        next_attack_at = (now + 0.15) if (do_heavy or do_normal) else next_attack

        self.prepend_actions(
            (
                act_char(
                    "xiaoyu_charge_tick",
                    started=started,
                    next_heavy=next_heavy_at,
                    next_attack=next_attack_at,
                    next_burst=next_burst,
                    saw_bond=saw_bond,
                    last_snap_ts=last_snap_ts,
                    on_fail="retry",
                    name="xiaoyu_charge_tick",
                ),
            ),
        )

        if now < next_attack:
            self._wait_attack_tick(next_attack)
        if do_heavy and not self.hold_attack(0.65):
            return PerformResult.RETRY
        if do_normal and not self.normal_attack(interval=0):
            return PerformResult.RETRY
        return PerformResult.COMPLETE

    def op_xiaoyu_bond_tick(
        self,
        *,
        obscured_until: float | None = None,
        expected_end: float | None = None,
        next_attack: float | None = None,
        empty_frames: int = 0,
        last_snap_ts: float = -1.0,
    ) -> PerformResult:
        """无状态参数递归结缘：先挂下一拍再输入，结缘将尽时补一次普攻收尾。"""
        if not self._can_continue():
            return PerformResult.RETRY

        now = self._now()
        obscured_until = (now + self.BOND_DURATION) if obscured_until is None else obscured_until
        expected_end = (now + self.BOND_DURATION * self._bonded_angle / 60) if expected_end is None else expected_end
        next_attack = now if next_attack is None else next_attack

        snapshot = self._read_fan_snapshot()
        fan = snapshot.value if snapshot is not None else None
        bonded = fan is not None and (fan.bonded or (now < self._burst_until and fan.lit))
        if snapshot is not None and snapshot.timestamp != last_snap_ts:
            if bonded:
                expected_end = now + self.BOND_DURATION * fan.angle / 60
            empty = fan is not None and not bonded and not fan.lit and fan.angle >= 58
            empty_frames = empty_frames + 1 if empty else 0
            last_snap_ts = snapshot.timestamp

        if not bonded and now >= expected_end and (empty_frames >= 2 or now >= obscured_until):
            # 结缘将尽时补一次普攻，确保末尾派生攻击完整打完。
            if not self.normal_attack(interval=0):
                return PerformResult.RETRY
            return PerformResult.COMPLETE

        do_attack = now >= next_attack
        next_attack_at = (now + 0.15) if do_attack else next_attack

        self.prepend_actions(
            (
                act_char(
                    "xiaoyu_bond_tick",
                    obscured_until=obscured_until,
                    expected_end=expected_end,
                    next_attack=next_attack_at,
                    empty_frames=empty_frames,
                    last_snap_ts=last_snap_ts,
                    on_fail="retry",
                    name="xiaoyu_bond_tick",
                ),
            ),
        )

        if now < next_attack:
            self._wait_attack_tick(next_attack)
        if do_attack and not self.normal_attack(interval=0):
            return PerformResult.RETRY
        return PerformResult.COMPLETE

    def _emit_xiaoyu_done(self, combat=None, behavior=None) -> PerformResult:
        if self._can_continue():
            self.emit("tushan.bond_done", _ttl=self.BUFF_DURATION)
            self.emit("role.dps_done", _ttl=self.BUFF_DURATION)
        return PerformResult.COMPLETE


class TushanXiaoyu(RoleAssault):
    behavior_cls = TushanXiaoyuBehavior
    display_name = "涂山小玉"
    defer_opening = True
    BOND_DURATION = TushanXiaoyuBehavior.BOND_DURATION
