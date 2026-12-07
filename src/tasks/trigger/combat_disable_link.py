"""自动冲刺与自动战斗之间的轻量联动，避免两个任务互相 import。"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.tasks.trigger.auto_combat_task import AutoCombatTask

_disable_callback: Callable[[], None] | None = None
_suppress_callback: Callable[[bool], None] | None = None


def register_combat_task(task: AutoCombatTask | None) -> None:
    """自动战斗任务在创建/销毁时登记自己，供联动关闭使用。"""
    global _disable_callback, _suppress_callback
    _disable_callback = task.force_disable if task is not None else None
    _suppress_callback = task.set_sprint_suppression if task is not None else None


def disable_combat_on_sprint() -> None:
    """长按 Shift 开始连续闪避时调用，彻底关闭自动战斗。"""
    if _disable_callback is not None:
        _disable_callback()


def set_sprint_suppression(suppressed: bool) -> None:
    """长按 Shift 开始/松开时调用：抑制或恢复自动战斗的 E/R 强制启动。"""
    if _suppress_callback is not None:
        _suppress_callback(suppressed)
