"""从已绑定的角色实例取得行为，角色类是唯一的注册入口。"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.combat.combat import Combat

    from .behavior import BaseBehavior


def resolve_behaviors(combat: Combat) -> dict[int, BaseBehavior]:
    return {char.index: char.behavior for char in combat.chars}
