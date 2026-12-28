"""One scheduler instance per run or editor operation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from ok import TaskDisabledException

from src.core.base_mixin.map_mixin import MapLocalizationError
from src.core.subroute_settings import subroute_settings
from src.data.game_map import map_catalog
from src.route.navigation import RouteNavigationError
from src.route.settings import subroute_teleport_world_level
from src.route.store import Route

if TYPE_CHECKING:
    from src.route.task import BaseRouteTask


def _route_subroutes(route):
    return route.subroutes if isinstance(route, Route) else (route,)


def report_blocked_subroute(task, name, subroute, local_index, error):
    message = task.tr("「{name}」子路线 {subroute} 的第 {segment} 段受阻，已跳过该子路线的剩余路段。{reason}").format(
        name=name, subroute=subroute + 1, segment=local_index + 1, reason=error
    )
    task.log_warning(message, notify=True)
    return message


class RoutePause(TaskDisabledException):
    """Return control to the player after held inputs have been released."""

    def __init__(self, message, frame, *, notification_frame=None):
        super().__init__(message)
        self.frame = frame
        self.notification_frame = frame if notification_frame is None else notification_frame


class BaseScheduler(ABC):
    """Override run() for full control. Only new-route capture has no route yet."""

    inspection_interval: float | None = None

    def __init__(self, task: BaseRouteTask, route: Route | None):
        self.task = task
        self.route = route
        self._segments = ()
        self._subroute_enabled: tuple[bool, ...] | None = None
        self._dispatched = False

    def _enabled_subroutes(self, subroutes=None) -> tuple[bool, ...]:
        if subroutes is None:
            subroutes = _route_subroutes(self.route)
        if isinstance(self.route, Route):
            return subroute_settings.enabled_states("route", self.route)
        return (True,) * len(subroutes)

    def is_subroute_enabled(self, index: int) -> bool:
        """Use the same selection throughout a run, including custom run() implementations."""
        states = self._subroute_enabled
        return (states if states is not None else self._enabled_subroutes())[index]

    def _require_enabled(self, subroute: int):
        if not self.is_subroute_enabled(subroute):
            raise RouteNavigationError(self.task.tr("子路线 {index} 已禁用。").format(index=subroute + 1))

    def execute(self):
        # Validate before moving. Editor operations skip this so broken segments can be repaired.
        if self.route is None:
            raise RouteNavigationError(self.task.tr("请先录制至少一个途径点。"))
        subroutes = _route_subroutes(self.route)
        states = self._enabled_subroutes(subroutes)
        enabled = [sub for sub, on in zip(subroutes, states, strict=True) if on]
        if not enabled:
            raise RouteNavigationError(self.task.tr("请先启用至少一条子路线。"))
        if any(not sub.points for sub in enabled):
            raise RouteNavigationError(
                self.task.tr("请先为每条子路线录制至少一个途径点。")
                if len(subroutes) > 1
                else self.task.tr("请先录制至少一个途径点。")
            )
        self._subroute_enabled = states
        if isinstance(self.route, Route):
            self._segments = tuple(
                sub.segment(i) if on else None
                for sub, on in zip(subroutes, states, strict=True)
                for i in range(len(sub.points))
            )
        else:
            self._segments = tuple(self.route.segment(i) for i in range(len(self.route.points)))
        if not any(seg is not None for seg in self._segments):
            raise RouteNavigationError(self.task.tr("请先录制至少一个途径点。"))
        self.run()

    @abstractmethod
    def run(self) -> None:
        """Choose every move, action and stopping condition for this run."""

    def go_to_start(self, subroute: int = 0):
        if self.route is None:
            raise RouteNavigationError(self.task.tr("请先录制至少一个途径点。"))
        self._require_enabled(subroute)
        subroutes = _route_subroutes(self.route)
        sub = subroutes[subroute]
        if len(subroutes) > 1:
            label = sub.name or self.task.tr(map_catalog()[sub.area_id].waypoint(sub.waypoint_id).name)
            self.task.info_set(self.task.tr("子路线"), f"{subroute + 1}/{len(subroutes)} · {label}")
        try:
            with subroute_teleport_world_level(self.task):
                self.task.teleport_to(sub.area_id, sub.waypoint_id)
        except MapLocalizationError as exc:
            # Stacked icons can hide the map arrow. The first segment verifies the origin.
            self.task.logger.info(f"Verifying route teleport on the minimap: {exc}")
            self.task._return_map_hud()

    def go_to_point(self, index: int, *, rejoin=False):
        """Follow one recorded leg. Use rejoin when a previous action displaced the player."""
        if not 0 <= index < len(self._segments):
            raise IndexError(index)
        if self._segments[index] is None and isinstance(self.route, Route):
            self._require_enabled(self.route.subroute_of(index)[0])
        self.task.info_set(self.task.tr("途径点"), f"{index + 1}/{len(self._segments)}")
        replay = self.task.rejoin_segment if rejoin else self.task.replay_segment
        replay(self.route, index, self._segments[index])

    def on_frame(self, frame):
        """Observe frames during recording, preview and execution."""

    def before_input(self):
        """Optional check before a task click or key press."""

    def has_target_lock(self, frame) -> bool:
        return False
