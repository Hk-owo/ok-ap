"""传统工坊角色接口与动作队列之间的适配。"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.char.base_char import BaseChar, SwitchPriority
from src.char.behavior import BaseBehavior
from src.combat.default_scheduler.actions import ActionStep, act_rotation

if TYPE_CHECKING:
    from src.combat.combat import Combat


class WorkshopBehavior(BaseBehavior):
    def plan_actions(self) -> tuple[ActionStep, ...]:
        char = self.char
        # 类和实例上的自定义入口都必须原样调用，包括先后调用 super() 的包装器。
        if (
            self.combat.flash_monitor is not None
            and char.behavior_cls is not None
            and getattr(char.perform, "__func__", None) is BaseChar.perform
            and getattr(char.do_perform, "__func__", None) is BaseChar.do_perform
            and any(spec.cls.behavior_cls is char.behavior_cls for spec in self.combat.team_manager.factory.characters)
            and type(char.behavior) is char.behavior_cls
        ):
            return (act_rotation(char.behavior.perform_with_step_preemption, step_preempt=True),)
        return (act_rotation(char.perform),)


def has_custom_chars(combat: Combat) -> bool:
    """只指定内置角色作为配队条件时仍可使用官方队伍轴。"""
    for name, cls in combat.char_overrides.items():
        spec = combat.team_manager.factory.get_spec(name)
        if spec is None or spec.cls is not cls:
            return True
    return False


def pick_teammate(current: BaseChar, *, opening: bool = False) -> BaseChar | None:
    combat = current.combat
    candidates = []
    for char in combat.chars:
        if char is current or combat.slot_state(char).knocked_out or (opening and char.defer_opening):
            continue
        priority = char.get_switch_priority(current_char=current)
        if priority > SwitchPriority.NO:
            score = priority - 60 * combat.switch_cooldown_remaining(char)
            rank = (-score, combat.on_switch_cooldown(char), char.last_switch_in_time, char.index)
            candidates.append((rank, char))
    return min(candidates, key=lambda item: item[0])[1] if candidates else None
