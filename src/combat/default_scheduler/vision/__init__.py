"""角色视觉采样共用的快照类型。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .updaters import VISION_UPDATERS

if TYPE_CHECKING:
    import numpy as np

    from ..scheduler import DefaultScheduler


@dataclass(frozen=True)
class AsyncSnapshot:
    """后台异步感知产出的最新快照，附带代际号与逻辑时间戳。"""

    value: Any
    epoch: int
    timestamp: float


def update_vision(scheduler: DefaultScheduler, frame: np.ndarray | None) -> None:
    if frame is None:
        return
    for updater in VISION_UPDATERS:
        updater(scheduler, frame)
