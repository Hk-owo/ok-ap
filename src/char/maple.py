from src.char.roles import RoleAmplify


class Maple(RoleAmplify):
    display_name = "枫糖"
    HEAVY_DOWN_TIME = 0.75

    def do_perform(self) -> None:
        # 释放 E/Q 并通过普攻重击快速铺垫光/木印记后开大，为风光队主 C 提供输出窗口
        skill_cast = self._cast_skills("e", "q")
        if not self.normal_attack(3):
            return
        with self.uninterruptible():
            ok = self.hold_attack(self.HEAVY_DOWN_TIME, settle=self.HEAVY_SETTLE_TIME) if hasattr(self, "HEAVY_SETTLE_TIME") else self.hold_attack(self.HEAVY_DOWN_TIME, settle=0.25)
        if not ok:
            return
        with self.uninterruptible():
            burst_cast = self.cast_skill("r")
        if not self.state.active or not self.is_current_char:
            return
        if skill_cast or burst_cast:
            self.timers.set(("team", "amplify_buff"), self.BUFF_DURATION)
        self.emit("maple.marks_ready")
        self.emit("role.amplify_ready")
