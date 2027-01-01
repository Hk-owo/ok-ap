"""通过主界面的 H 键进出家园。"""

from typing import Literal

from ok import WaitFailedException

from src.core.base_game_task import BaseGameTask
from src.core.detector.ocr_detector import OcrPoll

type Destination = Literal["home", "world"]


def switch_home(task: BaseGameTask, *, target: Destination | None = None) -> Destination | None:
    """默认切换场景。指定目标时若已在该场景，取消弹窗并返回 None。"""
    prompt = (0.27, 0.43, 0.73, 0.56)
    submitted: Destination | None = None
    cancelling = False
    next_h = next_dialog = 0.0
    poll = OcrPoll()
    start = task.active_time()
    for frame in task.loop(time_out=40, raise_if_time_out=False):
        now = task.active_time()
        if submitted is None and now - start > 10:
            break
        if frame is None:
            continue
        if task.is_loading_screen(frame):
            # 确认后旧主界面可能持续数秒，必须经过加载并看到稳定的新主界面。
            if submitted is not None:
                task._arrival_hud()
                return submitted
            continue
        action = task.confirm_dialog_action(frame)
        if action is None:
            if submitted is None and task._map_hud(frame):
                if cancelling:
                    return None
                if now >= next_h:
                    task.send_key("h", down_time=0.09)
                    next_h = task.active_time() + 1
            continue
        if action == "ambiguous" or now < next_dialog or not poll.due(now):
            continue
        entering, leaving = task._map_labels(frame, prompt, "enter_home", "leave_home")
        if bool(entering) == bool(leaving):
            continue
        direction: Destination = "home" if entering else "world"
        if submitted is not None and submitted != direction:
            continue
        if target is not None and direction != target:
            cancelling = True
            task.send_key("esc", down_time=0.09)
        elif not cancelling and task.handle_confirm(frame) and action == "confirm":
            submitted = direction
        next_dialog = task.active_time() + 1
    if submitted is None:
        raise WaitFailedException(task.tr("无法确认进出家园的提示。"))
    raise WaitFailedException(task.tr("进出家园后未检测到加载画面，已停止移动。"))
