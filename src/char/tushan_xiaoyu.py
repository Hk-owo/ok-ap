from math import inf

from src.char.base_char import BaseChar, SwitchPriority
from src.char.roles import RoleAssault
from src.combat.combat_events import AxisRule
from src.image.xiaoyu_fan import read_xiaoyu_fan


class TushanXiaoyu(RoleAssault):
    display_name = "涂山小玉"
    defer_opening = True
    BOND_DURATION = 10.0

    def get_switch_priority(self, current_char: BaseChar | None = None) -> int:
        """队友各完成一次行动后轮到小玉，下一轮从她这次行动结束重新计起。"""
        return (SwitchPriority.HIGH if self.combat.allies_acted_since(self, self.last_perform_end)
                else SwitchPriority.LOW)

    def get_axis_rules(self) -> tuple[AxisRule, ...]:
        """提供默认结缘结束换人轴；外部可通过 META['axis_rules'] 订阅事件或覆写。"""
        return (
            AxisRule(
                name="xiaoyu.default_bond_end",
                event="xiaoyu.bond_ended",
                source_index=self.index,
                target=None,
                switch=True,
                priority=0,
            ),
        )

    def do_perform(self) -> None:
        with self.uninterruptible():
            burst_cast = self.cast_rotation()
        burst_key = ("buff", self.index, "burst_window")
        heavy_key = ("action", self.index, "heavy_cd")
        attack_key = ("action", self.index, "attack_cd")
        burst_check_key = ("action", self.index, "burst_check_cd")

        if burst_cast:
            self.timers.set(burst_key, 6.0)
            self.emit("xiaoyu.burst_started", duration=6.0)
        else:
            self.timers.cancel(burst_key)
        self.timers.set(heavy_key, 0.45)
        self.timers.cancel(attack_key)
        self.timers.cancel(burst_check_key)

        saw_bond = False
        frames = self.action_frames(inf)
        for frame in frames:
            fan = read_xiaoyu_fan(frame)
            # 星决技触发后，扇面刚亮起时也可能完全展开。自然蓄满要看到扇面合拢。
            bonded = fan is not None and (fan.bonded or (self.timers.is_active(burst_key) and fan.lit))
            if bonded and saw_bond:
                self.emit("xiaoyu.bond_started", duration=self.BOND_DURATION * fan.angle / 60)
                self._finish_bond(frames, fan, burst_key, attack_key)
                return
            saw_bond = bonded

            charging = not bonded and not self.timers.is_active(burst_key)
            if charging and not self.timers.is_active(burst_check_key) and self.skill_ready("r", frame=frame):
                with self.uninterruptible():
                    cast_r = self.cast_skill("r")
                if cast_r:
                    self.timers.set(burst_key, 6.0)
                    self.emit("xiaoyu.burst_started", duration=6.0)
                self.timers.set(burst_check_key, 2.0)
                continue
            if not self.timers.is_active(attack_key):
                if charging and not self.timers.is_active(heavy_key):
                    # 重击每次命中积攒缘结值，两次长按之间衔接普通攻击。
                    with self.uninterruptible():
                        self.hold_attack(0.65)
                    self.emit("xiaoyu.heavy_done")
                    self.timers.set(heavy_key, 1.6)
                else:
                    self.normal_attack(interval=0)
                self.timers.set(attack_key, 0.15)

    def _finish_bond(self, frames, fan, burst_key, attack_key) -> None:
        """持续普攻至折扇复位。扇面被遮挡时，从确认结缘起等满一次效果时长。"""
        bond_key = ("buff", self.index, "bond")
        obscured_key = ("buff", self.index, "bond_obscured")
        self.timers.set(obscured_key, self.BOND_DURATION)
        self.timers.set_until(bond_key, self.clock.now + self.BOND_DURATION * fan.angle / 60)
        empty_frames = 0
        for frame in frames:
            fan = read_xiaoyu_fan(frame)
            if fan is not None and (fan.bonded or (self.timers.is_active(burst_key) and fan.lit)):
                self.timers.set_until(bond_key, self.clock.now + self.BOND_DURATION * fan.angle / 60)
                empty_frames = 0
            else:
                empty = fan is not None and not fan.lit and fan.angle >= 58
                empty_frames = empty_frames + 1 if empty else 0
                if not self.timers.is_active(bond_key) and (empty_frames >= 2 or not self.timers.is_active(obscured_key)):
                    self.timers.cancel(bond_key)
                    self.timers.cancel(obscured_key)
                    self.emit("xiaoyu.bond_ended")
                    self.emit("role.dps_done")
                    return

            if not self.timers.is_active(attack_key):
                self.normal_attack(interval=0)
                self.timers.set(attack_key, 0.15)
