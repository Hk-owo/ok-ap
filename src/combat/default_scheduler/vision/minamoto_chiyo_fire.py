"""源千代在场时按帧采样业火，未知读数也覆盖旧快照。"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

    from ..scheduler import DefaultScheduler

CHIYO_FIRE_SNAPSHOT_KEY = "minamoto_chiyo.fire"


def update_minamoto_chiyo_fire_vision(scheduler: DefaultScheduler, frame: np.ndarray) -> None:
    combat = scheduler.combat
    if not combat.state.active or not combat.state.hud_visible:
        return
    current = combat.get_current_char()
    if current is None or current.char_name != "MinamotoChiyo":
        return

    from src.image.minamoto_chiyo_fire import read_minamoto_chiyo_fire

    epoch = scheduler.epoch
    previous = scheduler._vision_frame_marks.get(CHIYO_FIRE_SNAPSHOT_KEY)
    if previous is not None and previous[0] is frame and previous[1] == epoch:
        return
    reading = read_minamoto_chiyo_fire(frame)
    scheduler.update_snapshot(CHIYO_FIRE_SNAPSHOT_KEY, reading, epoch=epoch)
    scheduler._vision_frame_marks[CHIYO_FIRE_SNAPSHOT_KEY] = (frame, epoch)
