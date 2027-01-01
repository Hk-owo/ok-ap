"""源千代：按零星专武的暗印记门槛补业火，分步连点召唤鬼手。"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from src.char.base_char import SkillCastResult
from src.char.roles import RoleBurst
from src.combat.combat_events import InterruptKind
from src.combat.default_scheduler.actions import (
    ActionStep,
    PerformResult,
    act_char,
    act_custom,
    act_dodge,
    act_hold,
    act_normal,
    act_skill_once,
)
from src.combat.default_scheduler.rules import AxisRule
from src.combat.default_scheduler.tags import TAG_ACTION_NO_BREAK_INSERT, TAG_ACTION_OPEN_SPEND, TAG_ACTION_REFILL_E
from src.combat.default_scheduler.vision.minamoto_chiyo_fire import CHIYO_FIRE_SNAPSHOT_KEY

from .roles import RoleBurstBehavior

if TYPE_CHECKING:
    from src.combat.combat import Combat
    from src.combat.default_scheduler.scheduler import DefaultScheduler

    from .behavior import BaseBehavior


class MinamotoChiyoBehavior(RoleBurstBehavior):
    MAX_FIELD_DURATION = 20.0
    BURST_SETTLE = 5.7
    BURST_CONFIRM_SETTLE = 0.45
    HEAVY_DURATION = 1.4
    HEAVY_SETTLE = 0.20
    MAX_FIRE = 6
    FIRE_READ_GRACE = 0.45
    INITIAL_STALL_TIMEOUT = 3.8
    STALL_TIMEOUT = 2.8
    UNKNOWN_LIMIT = 8
    FOLLOWUP_INTERVAL = 0.22
    SUSTAIN_INTERVAL = 0.10
    ROTATION_DONE = "minamoto_chiyo.rotation_ended"
    MARK_RESERVATIONS = (("dark", 2),)

    def __init__(self, char) -> None:
        super().__init__(char)
        self._e_was_ready_at_extend: bool = False
        self._broken_stays: int = 0
        self.break_extension = 0.0

    def turn_timed_out(self) -> bool:
        # 按本次驻场的起点计时，重复破防不会叠加延长，恢复架势立即回到常规上限。
        if self.break_extension and self.state.boss.broken and self.MAX_FIELD_DURATION > 0:
            return self.turn_elapsed() >= self.MAX_FIELD_DURATION + self.break_extension
        return super().turn_timed_out()

    def on_switch_out(self) -> None:
        self._broken_stays = 0

    def should_defer_skill_turn(self) -> bool:
        # 无 R、E 时仍能靠满蓄和普攻输出。
        return False

    def _fire(self) -> int | None:
        if not self.state.hud_visible or not self.is_current_char:
            return None
        if self._rotation is not None:
            from src.image.minamoto_chiyo_fire import read_minamoto_chiyo_fire

            return read_minamoto_chiyo_fire(self._step_frame) if self._step_frame is not None else None
        scheduler = cast("DefaultScheduler | None", self.combat.scheduler)
        if scheduler is None or not hasattr(scheduler, "get_snapshot"):
            return None
        snapshot = scheduler.get_snapshot(CHIYO_FIRE_SNAPSHOT_KEY, require_current_epoch=True)
        if snapshot is None or not 0 <= self._now() - snapshot.timestamp <= 0.3:
            return None
        return snapshot.value

    def _needs_e(self) -> bool:
        # 已满业火但暗印记不足时，仍用 E 补印记并争取触发专武。
        return self._fire() != self.MAX_FIRE or (
            self.state.policy.collect_element_marks and self.state.element_marks.get("dark", 0) < 2
        )

    def op_cast_r(self, *, quick_swap: bool = False) -> PerformResult:
        if not self.skill_ready("r"):
            return PerformResult.COMPLETE
        with self.uninterruptible(InterruptKind.PREEMPT):
            started = self.task.active_time()
            result = (
                self._cast_single_charge("r")
                if quick_swap
                else self.cast_skill_once("r", settle=self.BURST_CONFIRM_SETTLE)
            )
            if result is SkillCastResult.CONFIRMED:
                # 短轴从可衔接窗口开始尝试 E，后续仍需核对技能是否真的进入冷却。
                duration = 4.15 if quick_swap else self.BURST_SETTLE
                remaining = max(0.0, duration - (self.task.active_time() - started))
                if remaining > 0 and not self.char.wait_action(remaining):
                    return PerformResult.RETRY
                return PerformResult.COMPLETE
            return PerformResult.COMPLETE if result.sent else PerformResult.RETRY

    def op_fire_attack(
        self,
        *,
        prefix: str,
        previous: int | None = None,
        progress_at: float | None = None,
        started_at: float | None = None,
        attempts: int = 0,
        unknown: int = 0,
        consumed: bool = False,
    ) -> None:
        """一拍只点一次。第三段可以多次消耗业火，点击次数不能代表段数。"""
        if not self._can_continue() or self.turn_timed_out():
            return
        now = self.turn_elapsed()
        if started_at is None:
            started_at = now
        fire = self._fire()
        if fire is None and unknown >= self.UNKNOWN_LIMIT:
            return
        # 持续普攻已经打过起手六拍，无需在空槽上再等一次业火显示。
        sustain = prefix == "sustain"
        if fire == 0 and (
            sustain or (previous is not None and previous > 0) or now - started_at >= self.FIRE_READ_GRACE
        ):
            return
        changed = fire is not None and previous is not None and fire != previous
        if fire is not None and previous is not None and fire < previous:
            consumed = True
        stall_timeout = self.STALL_TIMEOUT if consumed else self.INITIAL_STALL_TIMEOUT
        if progress_at is None or changed:
            progress_at = now
        elif now - progress_at >= stall_timeout:
            return

        # 先挂下一拍再输入，闪光打断本次点击时仍能按新快照继续。切人会清空整条队列。
        self.prepend_actions(
            (
                act_char(
                    "fire_attack",
                    prefix=prefix,
                    previous=previous if fire is None else fire,
                    progress_at=progress_at,
                    started_at=started_at,
                    attempts=attempts + 1,
                    unknown=unknown + 1 if fire is None else 0,
                    consumed=consumed,
                    on_fail="skip",
                    name=f"chiyo_{prefix}_a{attempts + 2}",
                    tags=(TAG_ACTION_OPEN_SPEND,) if prefix == "open" else (),
                ),
            ),
        )
        if fire == 0:
            return
        interval = self.FOLLOWUP_INTERVAL if consumed else None
        self.normal_attack(interval=self.SUSTAIN_INTERVAL if sustain else interval)

    def _burst_active(self) -> bool:
        return self.state.boss.broken and not self.turn_timed_out()

    def dodge_skip_a12_steps(self, prefix: str) -> tuple[ActionStep, ...]:
        def can_skip(combat: Combat, behavior: BaseBehavior) -> bool:
            return self._burst_active() and self._fire() != 0

        return (
            act_normal(condition=can_skip, on_fail="skip", name=f"chiyo_{prefix}_skip_a1"),
            act_dodge(condition=can_skip, on_fail="skip", name=f"chiyo_{prefix}_dodge1"),
            act_normal(condition=can_skip, on_fail="skip", name=f"chiyo_{prefix}_skip_a2"),
            act_dodge(condition=can_skip, on_fail="skip", name=f"chiyo_{prefix}_dodge2"),
        )

    def warmup_e_steps(
        self,
        *,
        follow_normals: int = 0,
        dodge_cancel: bool = False,
        finish_event: str,
        ttl: float = 8.0,
        wait_switch_target: str | None = None,
    ) -> tuple[ActionStep, ...]:
        def finish(combat: Combat, behavior: BaseBehavior) -> None:
            if not self._can_continue():
                return
            target = combat.has_char(wait_switch_target) if wait_switch_target else None
            if target is not None and not combat.state.boss.broken and combat.on_switch_cooldown(target):
                # 先等刚退场的队友可切，再发事件，避免备选交接抢走回合。
                for frame in combat.task.loop(time_out=max(0.0, combat.switch_cd + 0.15), raise_if_time_out=False):
                    combat.update_state(frame)
                    if not self._can_continue() or combat.state.boss.broken or not combat.on_switch_cooldown(target):
                        break
            if self._can_continue():
                self.emit(finish_event, _ttl=ttl)

        e_confirmed = False

        def warmup_e(combat: Combat, behavior: BaseBehavior) -> bool:
            nonlocal e_confirmed
            if not self.skill_ready("e") or not self._needs_e():
                return True
            # 源千代 E 仅 1 层充能，用 cast_skill 持续重试直到确认进入冷却，避免入场星携技 2.35s 后摇吞键。
            e_confirmed = self.cast_skill("e")
            return e_confirmed

        steps = [
            act_custom(
                warmup_e,
                interrupt_block=InterruptKind.PREEMPT,
                on_fail="skip",
                name="chiyo_warmup_e",
            )
        ]
        if dodge_cancel:
            steps.append(act_dodge(condition=lambda c, b: e_confirmed, on_fail="skip", name="chiyo_warmup_cancel"))
        if follow_normals:
            steps.append(act_normal(follow_normals, on_fail="skip", name="chiyo_warmup_normals"))
        elif not dodge_cancel and (not self.skill_ready("e") or not self._needs_e()):
            steps.append(
                act_normal(
                    1,
                    condition=lambda c, b: not e_confirmed and not c.state.boss.broken,
                    on_fail="skip",
                    name="chiyo_warmup_fill",
                )
            )
        steps.append(act_custom(finish, on_fail="skip", name="finish_chiyo_warmup"))
        return tuple(steps)

    def _heavy(self, prefix: str, *, spend_first: bool = False, quick_swap: bool = False) -> ActionStep:
        # 重击固定提供 3 层业火；续打补火时若已有 ≥4 层再蓄力会溢出业火，直接泄火更优。
        max_before_heavy = 4 if prefix == "refill" else (5 if spend_first else self.MAX_FIRE)
        return act_hold(
            1.25 if quick_swap else self.HEAVY_DURATION,
            settle=0.1 if quick_swap else self.HEAVY_SETTLE,
            condition=lambda c, b: (
                not self.turn_timed_out()
                and (self._fire() or 0) < max_before_heavy
                and (prefix == "open" or c.state.boss.broken)
            ),
            interrupt_block=InterruptKind.PREEMPT,
            on_fail="skip",
            name=f"chiyo_{prefix}_heavy",
            tags=(TAG_ACTION_OPEN_SPEND,) if prefix == "open" else (),
        )

    def op_extend_burst(self, *, double_ghost_hand_on_break: bool = True, quick_swap: bool = False) -> None:
        self._e_was_ready_at_extend = False
        if not self._can_continue() or not self._burst_active():
            return
        steps = [act_dodge(condition=lambda c, b: self._burst_active(), on_fail="skip", name="chiyo_cancel_a5")]
        ready = self.skill_ready("r", frame=self._step_frame)
        self._e_was_ready_at_extend = self.skill_ready("e", frame=self._step_frame)
        if not ready:
            steps.append(self._heavy("refill", quick_swap=quick_swap))
        # 只在本次续打中共享结果。技能键已发送但未确认生效时，不花体力取消。
        e_confirmed = False

        def refill_e(combat: Combat, behavior: BaseBehavior) -> None:
            nonlocal e_confirmed
            if not self.skill_ready("e"):
                return
            e_confirmed = self.cast_skill_once("e") is SkillCastResult.CONFIRMED

        if not ready and not double_ghost_hand_on_break:
            steps.append(
                act_custom(
                    refill_e,
                    condition=lambda c, b: self._burst_active() and self._needs_e() and b.skill_ready("e"),
                    on_fail="skip",
                    name="chiyo_refill_e",
                )
            )
            steps.append(
                act_dodge(
                    condition=lambda c, b: e_confirmed and self._burst_active(), on_fail="skip", name="chiyo_cancel_e"
                )
            )
        else:
            steps.append(
                self._burst_skill(
                    "e",
                    quick_swap=quick_swap,
                    condition=lambda c, b: self._burst_active() and self._needs_e() and b.skill_ready("e"),
                    on_fail="skip",
                    name="chiyo_refill_e",
                )
            )
        if ready:
            steps.append(
                act_char(
                    "cast_r",
                    quick_swap=quick_swap,
                    condition=lambda c, b: self._burst_active() and b.skill_ready("r"),
                    interrupt_block=InterruptKind.PREEMPT,
                    on_fail="skip",
                    name="chiyo_refill_r",
                    tags=(TAG_ACTION_NO_BREAK_INSERT,),
                )
            )
        if double_ghost_hand_on_break:
            steps.extend(self.dodge_skip_a12_steps("refill"))
        steps.append(
            act_char(
                "fire_attack",
                prefix="refill",
                condition=lambda c, b: not self.turn_timed_out(),
                on_fail="skip",
                name="chiyo_refill_a1",
            )
        )
        if self._can_continue():
            self.prepend_actions(steps)

    def op_finish_rotation(self) -> PerformResult:
        if self._can_continue():
            self.emit(self.ROTATION_DONE, _ttl=4.0)
            self.emit(self.DONE_EVENT, _ttl=4.0)
        return PerformResult.COMPLETE

    def _burst_skill(self, key: str, *, quick_swap: bool, **kwargs) -> ActionStep:
        if quick_swap:
            return act_custom(lambda c, b: self._cast_single_charge(key).sent, **kwargs)
        return act_skill_once(key, **kwargs)

    def _opening_skills(self, *, quick_swap: bool, use_r, use_e) -> tuple[ActionStep, ...]:
        return (
            self._burst_skill(
                "q",
                quick_swap=quick_swap,
                interrupt_block=InterruptKind.ALL,
                condition=lambda c, b: b.skill_ready("q"),
                on_fail="skip",
                name="chiyo_q",
                tags=(TAG_ACTION_NO_BREAK_INSERT,),
            ),
            act_char(
                "cast_r",
                quick_swap=quick_swap,
                condition=use_r,
                interrupt_block=InterruptKind.PREEMPT,
                on_fail="skip",
                name="chiyo_r",
                tags=(TAG_ACTION_NO_BREAK_INSERT,),
            ),
            self._burst_skill(
                "e",
                quick_swap=quick_swap,
                interrupt_block=InterruptKind.PREEMPT | InterruptKind.FRAME_ACTION,
                condition=use_e,
                on_fail="skip",
                name="chiyo_e",
                tags=(TAG_ACTION_REFILL_E,),
            ),
        )

    def sustained_rotation(self) -> tuple[ActionStep, ...]:
        """星临者、阿比队。群怪起手爆发，首领破防时接星决，其余时间连续普攻。"""
        return (
            act_normal(1, interval=0.12, condition=lambda c, b: self.turn_elapsed() < 0.25, name="chiyo_entry_a"),
            *self._opening_skills(
                quick_swap=True,
                use_r=lambda c, b: (c.state.boss.broken or not c.state.boss.present) and b.skill_ready("r"),
                use_e=lambda c, b: (not c.state.boss.present or self._needs_e()) and b.skill_ready("e"),
            ),
            act_hold(
                1.25,
                settle=0.1,
                condition=lambda c, b: (
                    c.state.boss.present and self._fire() in (0, 1, 2, 3) and not self.turn_timed_out()
                ),
                on_fail="skip",
                name="chiyo_sustain_heavy",
            ),
            act_normal(6, interval=self.SUSTAIN_INTERVAL, on_fail="skip", name="chiyo_normals"),
            act_char(
                "fire_attack",
                prefix="sustain",
                condition=lambda c, b: c.state.boss.present,
                on_fail="skip",
                name="chiyo_sustain_a1",
            ),
            act_char("finish_rotation", on_fail="skip", name="finish_chiyo_rotation"),
        )

    def burst_rotation(
        self,
        *,
        reserve_r: bool = False,
        double_ghost_hand_on_break: bool = True,
        spend_first: bool = False,
        quick_swap: bool = False,
    ) -> tuple[ActionStep, ...]:
        # 暖机替换规则在开战时就已构建，必须等 Q 后才读取本次入场业火。
        def spend() -> bool:
            return spend_first and (self._fire() or 0) >= 5

        return (
            *self._opening_skills(
                quick_swap=quick_swap,
                use_r=lambda c, b: (
                    not spend()
                    and b.skill_ready("r")
                    and (not reserve_r or c.state.boss.broken or not c.state.boss.present)
                ),
                use_e=lambda c, b: not spend() and self._needs_e() and b.skill_ready("e"),
            ),
            self._heavy("open", spend_first=spend_first, quick_swap=quick_swap),
            act_char("fire_attack", prefix="open", on_fail="skip", name="chiyo_open_a1", tags=(TAG_ACTION_OPEN_SPEND,)),
            act_char(
                "extend_burst",
                double_ghost_hand_on_break=double_ghost_hand_on_break,
                quick_swap=quick_swap,
                on_fail="skip",
                name="chiyo_extend_burst",
            ),
            act_char("finish_rotation", on_fail="skip", name="finish_chiyo_rotation"),
        )

    def plan_actions(self) -> tuple[ActionStep, ...]:
        return self.burst_rotation()

    def get_axis_rules(self) -> tuple[AxisRule, ...]:
        return (
            AxisRule(
                name="minamoto_chiyo.parry_followup",
                event="combat.flash_yellow",
                source_index=self.index,
                condition=lambda c, e: self.is_current_char and not self.turn_timed_out(),
                switch=False,
                stay=True,
                steps=(act_normal(on_fail="skip", name="chiyo_parry_a3"),),
                step_mode="prepend",
                consume_events=("combat.flash_yellow",),
                priority=50,
            ),
        )


class MinamotoChiyo(RoleBurst):
    behavior_cls = MinamotoChiyoBehavior
    display_name = "源千代"
    ATTACK_STEP_INTERVALS = (0.22, 0.78, 0.41, 0.78, 0.78)
    defer_opening = True
    MAX_FIRE = MinamotoChiyoBehavior.MAX_FIRE
    FIRE_READ_GRACE = MinamotoChiyoBehavior.FIRE_READ_GRACE

    def _read_fire(self, frame) -> int | None:
        """保留给旧工坊角色子类直接读取当前帧业火层数。"""
        if not self.state.hud_visible:
            return None
        from src.image.minamoto_chiyo_fire import read_minamoto_chiyo_fire

        return read_minamoto_chiyo_fire(frame)
