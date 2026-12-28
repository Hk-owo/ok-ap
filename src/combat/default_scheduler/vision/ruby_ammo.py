"""采样角色 HUD 并保存当前轮次的感知快照。"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.image.ruby_ammo import read_ruby_ammo

if TYPE_CHECKING:
    import numpy as np

    from ..scheduler import DefaultScheduler


RUBY_AMMO_SNAPSHOT_KEY = "ruby.ammo"
RUBY_AMMO_SAMPLE_INTERVAL = 0.25


def update_ruby_ammo_vision(scheduler: DefaultScheduler, frame: np.ndarray | None = None) -> int | None:
    """当红宝石在场时，基于当前帧更新弹药快照（按帧对象、代际号去重并按采样间隔节流）。"""
    combat = scheduler.combat
    if not combat.state.active or not combat.state.hud_visible:
        return None
    current = combat.get_current_char()
    if current is None or current.char_name != "Ruby":
        return None
    if frame is None:
        return None

    epoch = scheduler.epoch
    marks = getattr(scheduler, "_vision_frame_marks", None)
    previous_mark = marks.get(RUBY_AMMO_SNAPSHOT_KEY) if marks is not None else None
    existing = scheduler.get_snapshot(RUBY_AMMO_SNAPSHOT_KEY, require_current_epoch=True)
    if previous_mark is not None and previous_mark[0] is frame and previous_mark[1] == epoch:
        return None if existing is None else existing.value

    # 保留引用，避免旧帧释放后新帧复用同一个 id。
    frame_mark = (frame, epoch)
    now = combat.state.clock.now if combat.state.policy.track_timers else combat.task.active_time()
    if existing is not None and 0.0 <= now - existing.timestamp < RUBY_AMMO_SAMPLE_INTERVAL:
        if marks is not None:
            marks[RUBY_AMMO_SNAPSHOT_KEY] = frame_mark
        return existing.value

    reading = sample_ammo(combat, frame)
    scheduler.update_snapshot(RUBY_AMMO_SNAPSHOT_KEY, reading, epoch=epoch)
    if marks is not None:
        marks[RUBY_AMMO_SNAPSHOT_KEY] = frame_mark
    return reading


def sample_ammo(combat, frame):
    def recognize(image):
        try:
            ocr = combat.task.executor.ocr_lib()
            result = ocr.ocr(image, det=False, cls=False) if ocr is not None else None
            if result and result[0]:
                text, confidence = result[0][0]
                return str(text), float(confidence)
        except Exception:
            # OCR 无法读取时，由红宝石行为按未知弹量处理。
            pass
        return "", 0.0

    return read_ruby_ammo(frame, recognize)
