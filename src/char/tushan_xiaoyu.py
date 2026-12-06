from math import inf

from src.char.base_char import BaseChar, PerformResult, SwitchPriority
from src.char.roles import RoleAssault
from src.image.xiaoyu_fan import FanReading, read_xiaoyu_fan


class TushanXiaoyu(RoleAssault):
    display_name = "涂山小玉"
    defer_opening = True
    BOND_DURATION = 10.0
    CHARGE_DURATION = 22.0
    BURST_WINDOW = 6.0

    def get_switch_priority(self, current_char: BaseChar | None = None) -> int:
        """队友各完成一次行动后轮到小玉，下一轮从她这次行动结束重新计起。"""
        return (SwitchPriority.HIGH if self.combat.allies_acted_since(self, self.last_perform_end)
                else SwitchPriority.LOW)

    def cast_rotation(self) -> bool:
        """紧急窗口可直接开大，其余开大时机由蓄缘循环决定。"""
        if self._burst_is_urgent() and not self.timers.is_active(("buff", self.index, "bond")):
            return self._confirm_burst()
        return False

    def do_perform(self) -> PerformResult | None:
        return self.run_solo_rotation()

    _DO_PERFORM = do_perform

    def run_solo_rotation(self, *, wait_handoff=None) -> PerformResult | None:
        burst_key = ("buff", self.index, "burst_window")
        if self.cast_rotation():
            self._start_burst_window(burst_key)
        heavy_at = self.clock.now + 0.45
        attack_at = self.clock.now
        check_burst_at = self.clock.now
        prepared_burst = False
        used_q = False

        saw_bond = False
        for frame in self.action_frames(self.CHARGE_DURATION):
            fan = read_xiaoyu_fan(frame)
            # 星决技触发后，扇面刚亮起时也可能完全展开。自然蓄满要看到扇面合拢。
            burst_active = self.timers.is_active(burst_key)
            bonded = fan is not None and (fan.bonded or (burst_active and fan.lit))
            if bonded and saw_bond:
                if not self.timers.is_active(("buff", self.index, "bond")):
                    self.emit("xiaoyu.bond_started", duration=self.BOND_DURATION * fan.angle / 60)
                return self._finish_bond(fan, burst_key, allow_refresh=not burst_active, wait_handoff=wait_handoff)
            saw_bond = bonded
            if bonded:
                continue

            r_ready = not burst_active and self.clock.now >= check_burst_at and self.skill_ready("r", frame=frame)
            urgent = self._burst_is_urgent()
            if (not burst_active and not used_q and not (r_ready and urgent)
                    and (not r_ready or not self._has_burst_marks()) and self.skill_ready("q", frame=frame)):
                used_q = True
                self.cast_skill("q")
                continue

            if r_ready and (urgent or prepared_burst or (fan is not None and fan.lit)):
                if self._confirm_burst():
                    self._start_burst_window(burst_key)
                check_burst_at = self.clock.now + 2.0
                continue

            if self.clock.now >= attack_at:
                if not burst_active and self.clock.now >= heavy_at:
                    prepared_burst = True
                    if self.hold_attack(0.65):
                        self.emit("xiaoyu.heavy_done")
                    heavy_at = self.clock.now + 1.6
                else:
                    self.normal_attack(interval=0)
                self.clock.advance(frozen=self.clock._frozen)
                attack_at = self.clock.now + 0.15

        if self.state.active and self.is_current_char and self.state.pending_preempt is None:
            if wait_handoff is not None and not wait_handoff():
                return PerformResult.RETRY
            if self.state.active and self.is_current_char and self.state.pending_preempt is None:
                self.emit("xiaoyu.charge_expired")

    def _has_burst_marks(self) -> bool:
        return all(self.state.element_marks.get(element, 0) >= 3 for element in ("wind", "light"))

    def _burst_is_urgent(self) -> bool:
        return self.state.boss.broken or any(
            0 < self.timers.remaining(("team", buff)) <= 2.0
            for buff in ("amplify_buff", "endow_buff")
        )

    def _confirm_burst(self) -> bool:
        with self.uninterruptible(frame_action=False):
            return self.cast_skill("r")

    def _start_burst_window(self, burst_key: tuple[str, int, str]) -> None:
        self.timers.set(burst_key, self.BURST_WINDOW)
        self.emit("xiaoyu.burst_started", duration=self.BURST_WINDOW)
        self.normal_attack(interval=0)

    def _finish_bond(
        self,
        fan: FanReading,
        burst_key: tuple[str, int, str],
        *,
        allow_refresh: bool,
        wait_handoff=None,
    ) -> PerformResult:
        """持续普攻至折扇复位，短暂遮挡时沿用最后一次可信的开度。"""
        bond_key = ("buff", self.index, "bond")
        obscured_key = ("buff", self.index, "bond_obscured")
        self.timers.set(obscured_key, self.BOND_DURATION)
        self.timers.set_until(bond_key, self.clock.now + self.BOND_DURATION * fan.angle / 60)
        last_active = self.task.active_time()
        unreadable_deadline = last_active + self.BOND_DURATION
        max_bond_deadline = last_active + self.BOND_DURATION * 1.5
        attack_at = self.clock.now
        used_e = False
        empty_frames = 0
        # 结缘按战斗时钟推进。HUD 隐藏期间不消耗结缘时间，硬上限也不计入冻结时长。
        for frame in self.action_frames(inf):
            now_active = self.task.active_time()
            if self.clock._frozen:
                max_bond_deadline += max(0.0, now_active - last_active)
            last_active = now_active
            if now_active >= max_bond_deadline:
                break
            fan = read_xiaoyu_fan(frame)
            if fan is not None and (fan.bonded or (self.timers.is_active(burst_key) and fan.lit)):
                remaining = self.BOND_DURATION * fan.angle / 60
                self.timers.set_until(bond_key, self.clock.now + remaining)
                unreadable_deadline = self.task.active_time() + self.BOND_DURATION
                empty_frames = 0
                if (allow_refresh and remaining <= 2.0 and self.state.boss.broken
                        and self._has_burst_marks() and self.skill_ready("r", frame=frame)):
                    allow_refresh = False
                    if self._confirm_burst():
                        self._start_burst_window(burst_key)
                        self.timers.set(bond_key, self.BOND_DURATION)
                        self.timers.set(obscured_key, self.BOND_DURATION)
                        unreadable_deadline = self.task.active_time() + self.BOND_DURATION
                        max_bond_deadline = self.task.active_time() + self.BOND_DURATION * 1.5
                    continue
                if not used_e and remaining > 2.0 and self.skill_ready("e", frame=frame):
                    used_e = True
                    if self.cast_skill_once("e").sent:
                        self.normal_attack(interval=0)
                        attack_at = self.clock.now + 0.15
                    continue
            else:
                empty = fan is not None and not fan.lit and fan.angle >= 58
                empty_frames = empty_frames + 1 if empty else 0
                if (self.task.active_time() >= unreadable_deadline
                        or empty_frames >= 2
                        or (not self.timers.is_active(bond_key) and not self.timers.is_active(obscured_key))):
                    break

            if self.clock.now >= attack_at:
                self.normal_attack(interval=0)
                self.clock.advance(frozen=self.clock._frozen)
                attack_at = self.clock.now + 0.15
        else:
            return PerformResult.RETRY

        self.timers.cancel(bond_key)
        self.timers.cancel(obscured_key)
        if wait_handoff is not None and not wait_handoff():
            return PerformResult.RETRY
        self.emit("xiaoyu.bond_ended")
        self.emit("role.dps_done")
        return PerformResult.COMPLETE
