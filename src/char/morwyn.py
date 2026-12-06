from __future__ import annotations

from src.char.base_char import BaseChar, PerformResult, SwitchPriority
from src.char.roles import RoleAssault


class Morwyn(RoleAssault):
    display_name = "末音"
    defer_opening = True

    POST_SKILL_DELAY = 0.35
    POST_BURST_DELAY = 0.45
    _last_entry_attack = -1.0

    def get_switch_priority(self, current_char: BaseChar | None = None) -> int:
        return (SwitchPriority.HIGH if self.combat.allies_acted_since(self, self.last_perform_end)
                else SwitchPriority.LOW)

    def do_perform(self) -> PerformResult | None:
        return self.run_solo_rotation()

    _DO_PERFORM = do_perform

    def run_solo_rotation(self, *, emit_done: bool = True) -> PerformResult | None:
        """每个动作段结束后按新帧判断，R 前后各最多打两套 E。"""
        if self.last_switch_in_time != self._last_entry_attack:
            self._last_entry_attack = self.last_switch_in_time
            if not self.normal_attack():
                return PerformResult.RETRY

        used_e = 0
        tried_r = False
        confirmed_r = False
        used_q = False
        for frame in self.action_frames(8):
            marks = self.state.element_marks
            thunder = marks["lightning"]
            r_ready = not tried_r and self.skill_ready("r", frame=frame)
            e_ready = used_e < 2 and thunder and self.skill_ready("e", frame=frame)
            if r_ready and (self.state.boss.broken or (not e_ready and (thunder or marks["wind"]))):
                tried_r = True
                if self.cast_skill("r"):
                    confirmed_r = True
                    used_e = 0
                    self.emit("morwyn.burst_started")
                    if not self.wait_action(self.POST_BURST_DELAY):
                        return PerformResult.RETRY
            elif e_ready:
                with self.uninterruptible(frame_action=False):
                    result = self.cast_skill_once("e", settle=self.POST_SKILL_DELAY)
                    if not result.sent:
                        return PerformResult.RETRY
                    if not self.normal_attack(3):
                        return PerformResult.RETRY
                used_e += 1
            elif not used_q and thunder < 2 and self.skill_ready("q", frame=frame):
                used_q = True
                self.cast_skill_once("q")
            else:
                if not (used_e or confirmed_r):
                    if not self.normal_attack(5 if not thunder else 1):
                        return PerformResult.RETRY
                    marks = self.state.element_marks
                    if marks["lightning"] or marks["wind"] >= 2:
                        # 有印记可打超限，留场普攻等技能，避免再次切回供印位。
                        return PerformResult.RETRY
                break

        if emit_done and self.state.active and self.is_current_char and self.state.pending_preempt is None:
            self.emit("morwyn.rotation_ended")
            self.emit("role.dps_done")
