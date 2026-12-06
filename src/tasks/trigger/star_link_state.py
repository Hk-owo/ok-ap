"""星结界面的常驻识别状态，供其他触发任务做按键场景隔离。

星结任务的常驻轮询更新此状态；自动战斗的 E/R 强制键在星结界面期间不响应，
避免同一次物理 E 同时触发“星结开关”和“强制战斗”。
"""

from __future__ import annotations

_star_link_visible = False


def set_star_link_visible(visible: bool) -> None:
    global _star_link_visible
    _star_link_visible = bool(visible)


def is_star_link_visible() -> bool:
    return _star_link_visible
