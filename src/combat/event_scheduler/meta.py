"""内置事件战斗方案入口。"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.combat.combat import Combat

    from .scheduler import EventScheduler


def create_scheduler(combat: Combat) -> EventScheduler:
    from .scheduler import EventScheduler

    return EventScheduler(combat)


META = {
    "name": "事件调度器（内置）",
    "scheduler": create_scheduler,
    "chars": (None, None, None),
    "axis_rules": (),
}
