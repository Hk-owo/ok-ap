"""Ruby 的角色动作和连招。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

from src.char.base_char import BaseChar, SwitchPriority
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
from src.combat.default_scheduler.vision import AsyncSnapshot
from src.combat.default_scheduler.vision.ruby_ammo import RUBY_AMMO_SNAPSHOT_KEY

from .roles import RoleAssault, RoleAssaultBehavior, RoleBreakBehavior

if TYPE_CHECKING:
    from src.combat.default_scheduler.scheduler import DefaultScheduler


class RubyBehavior(RoleAssaultBehavior):
    # 解包 10300210：长按触发 0.25s + 取消点 18f(0.30s) = 0.55s，保留适度余量。
    HEAVY_DOWN_TIME = 0.55
    HEAVY_SETTLE = 0.15
    HEAVY_FIRE_MARK_CD = 10.0
    MAGAZINE_FIRE_TIME = 4.0
    MAX_MAGAZINE_FIRE_TIME = 12.0
    AMMO_READ_GRACE = 0.65
    FIRE_CLICK_INTERVAL = 0.2
    BURST_FIRE_TIME_PER_MARK = 5.0
    MAX_FIELD_DURATION = 20.0
    DONE_EVENT = "ruby.rotation_ended"
    BUFF_DURATION = 10.0
    MARK_RESERVATIONS = (("lightning", 1),)

    def __init__(self, char: BaseChar) -> None:
        super().__init__(char)
        self._burst_cast: bool = False
        self._burst_fire_time: float = 0.0
        self._mag_allow_heavy: bool = False
        self._mag_prioritize_burst: bool = False
        self._mag_e_casted: bool = False
        self._mag_skip_rest: bool = False

    def _heavy_fire_cd_key(self) -> tuple[str, int, str]:
        return ("char", self.index, "ruby_heavy_fire_cd")

    def can_heavy_generate_fire(self) -> bool:
        return not self._timers.active(self._heavy_fire_cd_key())

    def _mark_heavy_fire_cd(self) -> None:
        self._timers.set(self._heavy_fire_cd_key(), self.HEAVY_FIRE_MARK_CD)

    def _should_prepare_fire_for_r(self) -> bool:
        return (
            self.skill_ready("r")
            and self.state.policy.collect_element_marks
            and int(self.state.element_marks.get("fire", 0)) == 0
            and self.can_heavy_generate_fire()
        )

    def _should_reserve_fire_for_r(self) -> bool:
        if not self.state.policy.collect_element_marks or not self.skill_ready("r"):
            return False
        if int(self.state.element_marks.get("fire", 0)) > 1:
            return False
        # R 即将施放或破防窗口/重击产火冷却中，保留最后一枚火印记给 R。
        return self._should_burst_after_magazine() or self.state.boss.broken or not self.can_heavy_generate_fire()

    def op_ruby_heavy(self) -> PerformResult:
        """重击补 1 发弹药与 1 层红温，10 秒冷却外额外生成 1 枚火印记。"""
        can_gen = self.can_heavy_generate_fire()
        if not self.hold_attack(self.HEAVY_DOWN_TIME, settle=self.HEAVY_SETTLE):
            return PerformResult.RETRY
        if can_gen:
            self._mark_heavy_fire_cd()
        return PerformResult.COMPLETE

    def _read_ammo_snapshot(self, frame=None) -> AsyncSnapshot | None:
        if self._rotation is not None:
            from src.combat.default_scheduler.vision.ruby_ammo import sample_ammo

            frame = self._step_frame if frame is None else frame
            return AsyncSnapshot(sample_ammo(self.combat, frame), 0, self._now()) if frame is not None else None
        scheduler = cast("DefaultScheduler | None", self.combat.scheduler)
        if scheduler is None or not hasattr(scheduler, "get_snapshot"):
            return None
        return scheduler.get_snapshot(RUBY_AMMO_SNAPSHOT_KEY, require_current_epoch=True)

    def _should_burst_after_magazine(self) -> bool:
        break_team = self._has_ally(lambda ally: isinstance(ally, RoleBreakBehavior))
        return self.state.boss.broken or not (break_team and self.state.boss.present)

    def _magazine_steps(
        self,
        name_prefix: str,
        *,
        allow_heavy: bool,
        prioritize_burst: bool,
        condition=None,
    ) -> tuple[ActionStep, ...]:
        def _cond(combat, behavior) -> bool:
            return condition is None or bool(condition(combat, behavior))

        return (
            act_char(
                "ruby_mag_prepare",
                allow_heavy=allow_heavy,
                prioritize_burst=prioritize_burst,
                condition=_cond,
                on_fail="retry",
                name=f"{name_prefix}_prepare",
            ),
            act_char(
                "ruby_heavy",
                uninterruptible=True,
                interrupt_block=InterruptKind.PREEMPT,
                condition=lambda c, b: (
                    _cond(c, b)
                    and b._mag_allow_heavy
                    and not b.state.element_marks["fire"]
                    and not b.state.boss.broken
                    and b.can_heavy_generate_fire()
                ),
                on_fail="retry",
                name=f"{name_prefix}_heavy",
            ),
            act_normal(
                3,
                condition=lambda c, b: _cond(c, b) and b._mag_allow_heavy and not b.state.element_marks["fire"],
                on_fail="retry",
                name=f"{name_prefix}_3a_pre",
            ),
            act_char(
                "ruby_mag_cast_e",
                condition=_cond,
                on_fail="retry",
                name=f"{name_prefix}_e",
            ),
            act_normal(
                3,
                condition=lambda c, b: (
                    _cond(c, b) and not b._mag_skip_rest and not b._mag_e_casted and b._mag_allow_heavy
                ),
                on_fail="retry",
                name=f"{name_prefix}_3a_fallback",
            ),
            act_char(
                "ruby_fire_tick",
                duration=self.MAGAZINE_FIRE_TIME,
                stop_on_empty=True,
                prioritize_burst=prioritize_burst,
                condition=lambda c, b: _cond(c, b) and not b._mag_skip_rest and b._mag_e_casted,
                on_fail="retry",
                name=f"{name_prefix}_new_fire",
            ),
        )

    def _burst_fire_steps(self) -> tuple[ActionStep, ...]:
        return (
            act_sleep(
                0.45,
                condition=lambda c, b: b._burst_fire_time > 0,
                name="ruby_burst_fire_settle",
            ),
            act_char(
                "ruby_fire_tick",
                use_burst_duration=True,
                stop_on_empty=False,
                prioritize_burst=False,
                condition=lambda c, b: b._burst_fire_time > 0,
                on_fail="retry",
                name="ruby_burst_fire_tick",
            ),
        )

    def plan_actions(self) -> Sequence[ActionStep]:
        self._burst_cast = False
        self._burst_fire_time = 0.0
        if self.state.boss.broken:
            return (
                act_skill_once(
                    "q",
                    uninterruptible=True,
                    interrupt_block=InterruptKind.PREEMPT,
                    condition=lambda c, b: b.skill_ready("q"),
                    on_fail="skip",
                    name="ruby_q_broken",
                ),
                act_char(
                    "ruby_heavy",
                    uninterruptible=True,
                    interrupt_block=InterruptKind.PREEMPT,
                    condition=lambda c, b: b._should_prepare_fire_for_r(),
                    on_fail="skip",
                    name="ruby_pre_r_heavy_broken",
                ),
                act_char(
                    "ruby_burst",
                    uninterruptible=True,
                    interrupt_block=InterruptKind.PREEMPT,
                    on_fail="skip",
                    name="ruby_burst_broken",
                ),
                *self._burst_fire_steps(),
                *self._magazine_steps("ruby_post_burst_mag", allow_heavy=False, prioritize_burst=False),
                act_normal(
                    3,
                    condition=lambda c, b: not b._burst_cast and not b._mag_e_casted,
                    on_fail="skip",
                    name="ruby_broken_fallback_3a",
                ),
                act_custom(self._emit_ruby_done, on_fail="skip", name="emit_ruby_done"),
            )
        return (
            act_skill_once(
                "q",
                uninterruptible=True,
                interrupt_block=InterruptKind.PREEMPT,
                condition=lambda c, b: b.skill_ready("q"),
                on_fail="skip",
                name="ruby_q",
            ),
            *self._magazine_steps("ruby_pre_mag", allow_heavy=True, prioritize_burst=True),
            act_char(
                "ruby_heavy",
                uninterruptible=True,
                interrupt_block=InterruptKind.PREEMPT,
                condition=lambda c, b: b._should_burst_after_magazine() and b._should_prepare_fire_for_r(),
                on_fail="skip",
                name="ruby_pre_r_heavy",
            ),
            act_char(
                "ruby_burst",
                uninterruptible=True,
                interrupt_block=InterruptKind.PREEMPT,
                condition=lambda c, b: b._should_burst_after_magazine(),
                on_fail="skip",
                name="ruby_burst",
            ),
            *self._burst_fire_steps(),
            *self._magazine_steps(
                "ruby_post_burst_mag",
                allow_heavy=False,
                prioritize_burst=False,
                condition=lambda c, b: b._burst_cast,
            ),
            act_custom(self._emit_ruby_done, on_fail="skip", name="emit_ruby_done"),
        )

    def op_ruby_burst(self) -> PerformResult:
        marks = self.state.element_marks
        mark_count = int(bool(marks["fire"])) + int(bool(marks["lightning"]))
        if (mark_count or self.state.boss.broken) and self.skill_ready("r") and self.cast_skill("r"):
            self._burst_cast = True
            self._burst_fire_time = self.BURST_FIRE_TIME_PER_MARK * mark_count
        else:
            self._burst_cast = False
            self._burst_fire_time = 0.0
        return PerformResult.COMPLETE

    def op_ruby_mag_prepare(
        self,
        *,
        allow_heavy: bool = False,
        prioritize_burst: bool = False,
    ) -> PerformResult:
        if not self.char.wait_action():
            return PerformResult.RETRY
        self._mag_allow_heavy = allow_heavy
        self._mag_prioritize_burst = prioritize_burst
        self._mag_e_casted = False
        self._mag_skip_rest = False

        last_ts = -1.0
        observed_ammo: int | None = None
        for frame in self.char.action_frames(self.AMMO_READ_GRACE):
            snap = self._read_ammo_snapshot(frame)
            if snap is None or snap.timestamp == last_ts or snap.value is None:
                continue
            last_ts = snap.timestamp
            observed_ammo = snap.value
            break
        else:
            if not self.char.wait_action():
                return PerformResult.RETRY

        if observed_ammo is None or observed_ammo > 0:
            # 现有弹打完或未读到弹量兜底射击后，仅在 E 能补弹时再开下一段。
            self._mag_allow_heavy = False
            self.prepend_actions(
                (
                    act_char(
                        "ruby_fire_tick",
                        duration=self.MAGAZINE_FIRE_TIME,
                        stop_on_empty=True,
                        prioritize_burst=prioritize_burst,
                        on_fail="retry",
                        name="ruby_existing_fire",
                    ),
                ),
            )
        return PerformResult.COMPLETE

    def op_ruby_mag_cast_e(self) -> PerformResult:
        self._mag_e_casted = False
        self._mag_skip_rest = False
        if self._mag_prioritize_burst and self.state.boss.broken and self.skill_ready("r"):
            self._mag_skip_rest = True
            return PerformResult.COMPLETE
        if self._should_reserve_fire_for_r():
            if self._should_burst_after_magazine() or self.state.boss.broken:
                self._mag_skip_rest = True
            return PerformResult.COMPLETE
        if self.skill_ready("e") and self.state.element_marks["fire"]:
            with self.uninterruptible(InterruptKind.PREEMPT):
                self._mag_e_casted = self.cast_skill_once("e").sent
        return PerformResult.COMPLETE if self._can_continue() else PerformResult.RETRY

    def op_ruby_fire_tick(
        self,
        *,
        duration: float = 0.0,
        use_burst_duration: bool = False,
        stop_on_empty: bool = False,
        prioritize_burst: bool = False,
        started: float | None = None,
        next_click: float | None = None,
        last_decrease: float | None = None,
        last_snap_ts: float = -1.0,
        previous_ammo: int | None = None,
    ) -> PerformResult:
        """无状态参数递归连射：先挂下一拍再输入，闪光打断本次点击时仍能续射。"""
        if not self._can_continue():
            return PerformResult.RETRY

        fire_duration = self._burst_fire_time if use_burst_duration else duration
        if fire_duration <= 0:
            return PerformResult.COMPLETE

        frame = self._step_frame
        now = self._now()
        started = now if started is None else started
        next_click = now if next_click is None else next_click
        last_decrease = now if last_decrease is None else last_decrease
        timeout = self.MAX_MAGAZINE_FIRE_TIME if stop_on_empty else fire_duration

        if now - started >= timeout:
            return PerformResult.COMPLETE if self.char.wait_action() else PerformResult.RETRY

        if frame is not None and prioritize_burst and self.state.boss.broken and self.skill_ready("r", frame=frame):
            return PerformResult.COMPLETE

        if stop_on_empty:
            snap = self._read_ammo_snapshot()
            if self._rotation is not None:
                if not self.char.wait_action():
                    return PerformResult.RETRY
                now = self._now()
                if now - started >= timeout:
                    return PerformResult.COMPLETE
            if snap is not None and snap.timestamp != last_snap_ts:
                last_snap_ts = snap.timestamp
                ammo = snap.value
                if ammo == 0 and (previous_ammo or now - started >= self.AMMO_READ_GRACE):
                    return PerformResult.COMPLETE
                if ammo is not None:
                    if ammo > 0 and (not previous_ammo or ammo < previous_ammo):
                        last_decrease = now
                    previous_ammo = ammo
                elif previous_ammo == 0:
                    previous_ammo = None
            if now - last_decrease >= fire_duration:
                return PerformResult.COMPLETE

        can_click = (not stop_on_empty or previous_ammo != 0) and now >= next_click
        next_click_at = (now + self.FIRE_CLICK_INTERVAL) if can_click else next_click

        # 先入队再点击，闪光防御打断本次点击后仍可按新快照续拍。
        self.prepend_actions(
            (
                act_char(
                    "ruby_fire_tick",
                    duration=fire_duration,
                    use_burst_duration=False,
                    stop_on_empty=stop_on_empty,
                    prioritize_burst=prioritize_burst,
                    started=started,
                    next_click=next_click_at,
                    last_decrease=last_decrease,
                    last_snap_ts=last_snap_ts,
                    previous_ammo=previous_ammo,
                    on_fail="retry",
                    name="ruby_fire_tick",
                ),
            ),
        )

        if not can_click:
            self._wait_attack_tick(next_click if now < next_click else now + 0.05)
            return PerformResult.COMPLETE

        down_time = getattr(self.char, "ATTACK_DOWN_TIME", 0.05)
        with self.uninterruptible(InterruptKind.PREEMPT):
            if self.task.click(down_time=down_time) is False and self._rotation is None:
                return PerformResult.RETRY
        return PerformResult.COMPLETE

    def _emit_ruby_done(self, combat=None, behavior=None) -> PerformResult:
        if self._can_continue():
            self.emit("ruby.rotation_ended", _ttl=self.BUFF_DURATION)
            self.emit("role.dps_done", _ttl=self.BUFF_DURATION)
        return PerformResult.COMPLETE


class Ruby(RoleAssault):
    behavior_cls = RubyBehavior
    display_name = "红宝石"
    defer_opening = True

    def get_switch_priority(self, current_char: BaseChar | None = None) -> int:
        if self.state.boss.broken:
            return SwitchPriority.HIGH + 10
        return super().get_switch_priority(current_char)
