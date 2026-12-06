"""One traversal with optional point actions and recovery from blocked movement."""

import math
from enum import Enum, auto

from ok.task.exceptions import FinishedException, TaskDisabledException

from src.route.base_scheduler import BaseScheduler
from src.route.navigation import RoutePathBlocked


class PointResult(Enum):
    NEXT = auto()
    REJOIN = auto()
    STOP = auto()


class DefaultScheduler(BaseScheduler):
    """Walk once. Opt into retries only if earlier actions can safely repeat."""

    retry_blocked = False

    def begin_lap(self, lap: int):
        self.go_to_start()

    def on_point(self, index: int, lap: int) -> PointResult:
        return PointResult.NEXT

    def _retry_route(self, exc: Exception, moving_segment: int | None, retried: set[int]) -> bool:
        if not self.retry_blocked or not isinstance(exc, RoutePathBlocked):
            return False
        if moving_segment is None or moving_segment in retried or not self.task._can_drive():
            return False
        self.task.logger.warning(f"Restarting route after blocked movement on segment {moving_segment + 1}: {exc}")
        retried.add(moving_segment)
        return True

    def run(self):
        if self.route is None:
            return
        retried = set()
        for _ in self.task.loop(time_out=math.inf, yield_frame=False):
            moving_segment = None
            try:
                # Existing user meta.py hooks take a lap argument. Each dispatch now walks once.
                self.begin_lap(1)
                action = PointResult.NEXT
                for index in range(len(self.route.points)):
                    moving_segment = index
                    self.go_to_point(index, rejoin=action is PointResult.REJOIN)
                    moving_segment = None
                    action = self.on_point(index, 1)
                    if action is PointResult.STOP:
                        return
            except (TaskDisabledException, FinishedException):
                # RoutePause is also a request to hand control back to the player.
                raise
            except Exception as exc:
                if not self._retry_route(exc, moving_segment, retried):
                    raise
                continue
            return
