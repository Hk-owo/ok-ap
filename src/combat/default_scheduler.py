from __future__ import annotations

from typing import TYPE_CHECKING

from src.char.base_char import SwitchPriority
from src.combat.base_scheduler import BaseScheduler
from src.combat.combat_events import FlashDefensePreempted
from src.combat.combat_policy import CombatPolicy

if TYPE_CHECKING:
    from src.char.base_char import BaseChar
    from src.combat.combat import Combat


class DefaultScheduler(BaseScheduler):
    """逐帧执行角色动作与轮换，优先响应首领破盾提示。"""

    policy = CombatPolicy(auto_break_shield=True)
    # 每剩 1 秒切人冷却扣除的优先级分数（处于 [40, 100] 平坦最优区间，既避免白等冷却又保留高优破防抢占）。
    SWITCH_COOLDOWN_PENALTY = 60.0

    def __init__(self, combat: Combat) -> None:
        super().__init__(combat)
        self._opening = True

    def run(self) -> None:
        previous = self.combat.frame_action
        if self.combat.scheduler is not self and self.policy.auto_break_shield:
            self.combat.frame_action = self.try_break_shield
        try:
            for _ in self.combat.frames():
                self.step()
        finally:
            self.combat.frame_action = previous

    def step(self) -> None:
        combat = self.combat
        current = combat.get_current_char()
        if current is None:
            combat.raise_not_in_combat("cannot find current char")
        if self._opening:
            self._opening = False
            opener = self.choose_opener(current)
            if opener is not current:
                combat.switch_to(opener)
                return
        if combat.flash_monitor is None or not current.preempt_on_parry:
            current.perform()
        else:
            try:
                with combat.preempt_perform_on_flash(dodge=False, parry=True):
                    current.perform()
            except FlashDefensePreempted:
                return
        if not combat.state.active or combat.get_current_char() is not current:
            return
        target = self.choose_switch_target(current)
        if target is None:
            if not current.should_stay_on_field():
                combat.sleep(0.1)
        else:
            combat.switch_to(target)

    def choose_opener(self, current: BaseChar) -> BaseChar:
        """只在本场第一次行动前选首发；固定配队可直接返回 require_char() 的结果。"""
        if current.defer_opening:
            target = self._pick_switch_target(current, skip_deferred=True)
            if target is not None:
                return target
        return current

    def choose_switch_target(self, current: BaseChar) -> BaseChar | None:
        """优先级最高的一组中优先选冷却已结束、最久未上场的角色，平局按槽位。"""
        if current.should_stay_on_field():
            return None
        return self._pick_switch_target(current, skip_deferred=False)

    def _cooldown_remaining(self, char: BaseChar) -> float:
        if not self.combat.on_switch_cooldown(char):
            return 0.0
        switch_cd = getattr(self.combat, "switch_cd", 0.0)
        if switch_cd <= 0:
            return 0.0
        last = self.combat.slot_state(char).last_switch_time
        if last < 0:
            return 0.0
        return max(0.0, switch_cd - (self.combat.task.active_time() - last))

    def _pick_switch_target(self, current: BaseChar, *, skip_deferred: bool) -> BaseChar | None:
        candidates = []
        for char in self.combat.chars:
            if char is current or (skip_deferred and char.defer_opening):
                continue
            priority = char.get_switch_priority(current_char=current)
            if priority > SwitchPriority.NO:
                remaining = self._cooldown_remaining(char)
                score = priority - self.SWITCH_COOLDOWN_PENALTY * remaining
                rank = (-score, remaining > 0, char.last_switch_in_time, char.index)
                candidates.append((rank, char))
        return min(candidates, key=lambda candidate: candidate[0])[1] if candidates else None
