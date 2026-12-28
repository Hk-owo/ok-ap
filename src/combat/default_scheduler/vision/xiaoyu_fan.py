"""采样角色 HUD 并保存当前轮次的感知快照。"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.image.xiaoyu_fan import FanReading, read_xiaoyu_fan

if TYPE_CHECKING:
    import numpy as np

    from ..scheduler import DefaultScheduler


XIAOYU_FAN_SNAPSHOT_KEY = "xiaoyu.fan"


def update_xiaoyu_fan_vision(scheduler: DefaultScheduler, frame: np.ndarray | None = None) -> FanReading | None:
    """当涂山小玉在场时，基于当前帧更新折扇快照（按帧对象与代际号去重，不拷贝图片）。"""
    combat = scheduler.combat
    if not combat.state.active or not combat.state.hud_visible:
        return None
    current = combat.get_current_char()
    if current is None or current.char_name != "TushanXiaoyu":
        return None
    if frame is None:
        return None

    epoch = scheduler.epoch
    marks = getattr(scheduler, "_vision_frame_marks", None)
    previous_mark = marks.get(XIAOYU_FAN_SNAPSHOT_KEY) if marks is not None else None
    if previous_mark is not None and previous_mark[0] is frame and previous_mark[1] == epoch:
        existing = scheduler.get_snapshot(XIAOYU_FAN_SNAPSHOT_KEY, require_current_epoch=True)
        return None if existing is None else existing.value

    reading = read_xiaoyu_fan(frame)
    scheduler.update_snapshot(XIAOYU_FAN_SNAPSHOT_KEY, reading, epoch=epoch)
    if marks is not None:
        marks[XIAOYU_FAN_SNAPSHOT_KEY] = (frame, epoch)
    return reading
