"""One traversal with optional point actions and recovery from blocked movement."""

import math
from enum import Enum, auto

from ok.task.exceptions import FinishedException, TaskDisabledException

from src.interaction.key import InputReleaseError
from src.interaction.mouse import InputFocusError
from src.route.base_scheduler import BaseScheduler, _route_subroutes, report_blocked_subroute
from src.route.navigation import RouteFocusError, RoutePathBlocked
from src.route.settings import try_max_world_level_for_shiny
from src.route.shiny_alert import ShinyAlert


class PointResult(Enum):
    NEXT = auto()
    REJOIN = auto()
    STOP = auto()


class DefaultScheduler(BaseScheduler):
    """Walk once. Opt into retries only if earlier actions can safely repeat."""

    retry_blocked = False

    def begin_lap(self, lap: int):
        self.go_to_start()

    def begin_subroute(self, subroute: int, lap: int = 1):
        if subroute == 0:
            self.begin_lap(lap)
        else:
            self.go_to_start(subroute)

    def on_point(self, index: int, lap: int) -> PointResult:
        return PointResult.NEXT

    def _handle_shiny(self, alert: ShinyAlert) -> bool:
        return False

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
        ctx = vars(self.task).get("queue_context") if type(self).run is DefaultScheduler.run else None
        subroutes = _route_subroutes(self.route)
        cached = getattr(self, "_subroute_enabled", None)
        states = cached if cached is not None and len(cached) == len(subroutes) else self._enabled_subroutes(subroutes)
        last_enabled = max((i for i, on in enumerate(states) if on), default=-1)
        retried = set()
        offset = 0
        for sub_index, (sub, enabled) in enumerate(zip(subroutes, states, strict=True)):
            count = len(sub.points)
            if not enabled:
                offset += count
                continue
            if ctx and sub_index < ctx.checkpoint.get("next_subroute", 0):
                offset += count
                continue
            if ctx and self.retry_blocked:
                ctx.replay_checkpoint = ctx.subroute_checkpoint(sub_index)
            for _ in self.task.loop(time_out=math.inf, yield_frame=False):
                moving_segment = None
                try:
                    # Existing user meta.py hooks take a lap argument. Each dispatch now walks once.
                    self.begin_subroute(sub_index, 1)
                    action = PointResult.NEXT
                    for local_index in range(count):
                        index = offset + local_index
                        moving_segment = index
                        self.go_to_point(index, rejoin=action is PointResult.REJOIN)
                        moving_segment = None
                        action = self.on_point(index, 1)
                        if ctx:
                            ctx.progress()
                        if action is PointResult.STOP:
                            return
                except ShinyAlert as alert:
                    # All held inputs have unwound. Only an agent report permits a
                    # fresh departure from this subroute's known origin.
                    from src.super_queue.shiny_agent.encounter import EncounterSkipped

                    try:
                        try_max_world_level_for_shiny(self.task)
                        handled = self._handle_shiny(alert)
                    except EncounterSkipped:
                        return
                    if not handled:
                        raise
                    continue
                except (
                    TaskDisabledException,
                    FinishedException,
                    RouteFocusError,
                    InputReleaseError,
                    InputFocusError,
                ):
                    # 失焦和松键失败不能由普通路线重试直接传送。RoutePause 也必须交回宿主。
                    raise
                except Exception as exc:
                    # The queue owns the retry budget and delay, the route decides safety.
                    blocked_segment = moving_segment if isinstance(exc, RoutePathBlocked) else None
                    budget_exhausted = blocked_segment is not None and ctx and not ctx.can_retry_subroute
                    if not budget_exhausted and self._retry_route(exc, moving_segment, retried):
                        if ctx:
                            raise
                        continue
                    if ctx:
                        ctx.replay_checkpoint = None
                    if blocked_segment is None or not self.task._can_drive():
                        raise
                    message = report_blocked_subroute(
                        self.task, self.route.name, sub_index, blocked_segment - offset, exc
                    )
                    if ctx:
                        ctx.blocked_segments[blocked_segment] = message
                break
            offset += count
            if ctx and ctx.boundary(ctx.subroute_checkpoint(sub_index + 1), final=sub_index == last_enabled):
                return
