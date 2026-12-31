"""Map navigation and verified fast travel, shared by game tasks."""

import math
import unicodedata
from contextlib import contextmanager, suppress
from difflib import SequenceMatcher
from itertools import chain
from typing import Literal

from ok import Box, find_boxes_by_name
from opencc import OpenCC

from src.core.base_mixin._typing import TaskMixinBase
from src.core.detector.ocr_detector import OcrPoll
from src.data.game_map import map_catalog
from src.data.page import page_main, page_menu
from src.image.button_detector import ButtonThresholds
from src.image.map_location import MapView, PlayerPosition, locate_map_view, locate_player, player_arrow
from src.image.stability import hamming_distance, perceptual_hash
from src.image.world_level import (
    AREA_MIN_WORLD_LEVEL,
    MAX_WORLD_LEVEL,
    MIN_WORLD_LEVEL,
    PILL_CLICK,
    PILL_ROMAN_REGION,
    PILL_TEXT_REGION,
    REGION_NAME_TITLE,
    SELECTOR_ENABLE_CLICK,
    SELECTOR_LEFT_ARROW,
    SELECTOR_RIGHT_ARROW,
    WORLD_LEVEL_RANGE,
    SelectorState,
    detect_selector_state,
    isolate_roman_badge,
    parse_roman_level,
    parse_world_level_range,
    world_level_pill_visible,
    world_level_selector_visible,
)
from src.interaction.child_session import is_child_session_interaction, is_child_session_window
from src.interaction.game_interaction import GameInteraction
from src.interaction.key import InputReleaseError, release_held_input
from src.interaction.mouse import (
    InputFocusError,
    active_and_send_mouse_delta,
    click_down,
    click_up,
    require_foreground,
    smooth_drag,
)


class MapUnavailableError(RuntimeError):
    """The requested map action could not be verified on screen."""


class MapLockedError(MapUnavailableError):
    """The game explicitly reported that the requested region is locked."""


class WaypointLockedError(MapUnavailableError):
    """The selected waypoint is locked or offers tracking only."""


class MapLocalizationError(MapUnavailableError):
    """Too little terrain or player-marker evidence for a reliable position."""


class MapArrivalTimeout(MapUnavailableError):
    """Travel was requested, but the HUD did not stabilize within the wait."""


class WorldLevelUnavailableError(MapUnavailableError):
    """The requested world level is locked or unavailable on this map."""


_SIMPLIFY = OpenCC("t2s")
TITLE = (0.015, 0.009, 0.24, 0.079)
WORLD_BUTTON = (0.86, 0.915, 0.995, 0.985)
PANEL_TITLE = (0.782, 0.028, 0.992, 0.097)
PANEL_ACTIONS = (0.754, 0.835, 0.991, 0.976)
MARKER_LIST = (0.595, 0.475, 0.805, 0.765)
SWITCH_NOTICES = (0.16, 0.18, 0.84, 0.82)
# Keep both ends clear of map controls even at the maximum pan of ±33% width and ±30% height.
PAN_STARTS = ((0.405, 0.42), (0.555, 0.56), (0.565, 0.41))
PAN_MIN_MOTION = 8 / 1080  # Fraction of the frame height.
PAN_IDLE_SECONDS = 18
PAN_TOTAL_SECONDS = 90
MAX_MAP_FOCUS_RECOVERIES = 2
HOME_SIGNS = {70103: "ranch", 70104: "house", 70105: "garden", 70106: "square"}
# World-map badges in the supported client. Prefer the actual label; always verify the resulting atlas.
WORLD_BADGES = {100000: (0.47, 0.47), 101000: (0.585, 0.67), 200000: (0.418, 0.70)}
TRAVEL_STYLE = ButtonThresholds.for_button(
    name="map_travel",
    text_hsv=((0, 0, 170), (180, 100, 255)),
    backdrop_hsv=((0, 0, 24), (180, 100, 110)),
    min_backdrop_ratio=0.65,
    center_x_range=(0.12, 0.88),
)


def _label(text):
    # OCR can mix traditional and simplified characters in the same map label.
    text = _SIMPLIFY.convert(unicodedata.normalize("NFKC", text))
    return "".join(c for c in text.casefold() if c.isalnum())


def _named_box(boxes, names, other_names=()):
    targets = {_label(name) for name in names if name}
    alternatives = {_label(name) for name in other_names if name}
    scores = []
    for box in boxes:
        label = _label(box.name)
        if not label or not targets or label in alternatives:
            continue
        score = max(SequenceMatcher(None, label, target).ratio() for target in targets)
        if score >= 0.83 and (
            label in targets
            or all(score - SequenceMatcher(None, label, other).ratio() >= 0.10 for other in alternatives)
        ):
            scores.append((score, box))
    scores.sort(key=lambda item: item[0], reverse=True)
    if scores and (len(scores) == 1 or scores[0][0] - scores[1][0] >= 0.10):
        return scores[0][1]
    return None


class MapMixin(TaskMixinBase):
    def _map_names(self, kind, entry):
        return [entry.name, *self.lang.map_names.matchers_for_all_locales(f"{kind}_{entry.id}")]

    def _map_text(self, frame, key, region):
        matches = self.lang.map_ui.matchers_for_all_locales(key)
        return self.ocr(*region, frame=frame, match=matches) if matches else []

    def _map_labels(self, frame, region, *keys):
        """同一区域只识别一次，各个标签分别匹配，保留同时命中的情况。"""
        boxes = self.ocr(*region, frame=frame)
        return tuple(find_boxes_by_name(boxes, self.lang.map_ui.matchers_for_all_locales(key)) for key in keys)

    def _map_hud(self, frame):
        return bool(self.find_feature(page_main.check_feature, frame=frame, **page_main.check_kwargs))

    def map_panel_visible(self, frame) -> bool:
        """地图标题、世界等级切换页、进出家园弹窗或可配准的地图地形允许按 Esc 返回。"""
        return bool(
            world_level_selector_visible(frame)
            or any(self._map_labels(frame, TITLE, "region_title", "world_title"))
            or any(self._map_labels(frame, (0.31, 0.44, 0.69, 0.55), "leave_home", "enter_home"))
            or locate_map_view(frame) is not None
        )

    def _return_map_hud(self):
        """Unwind only recognized map screens and their overlays, one Esc per observed transition."""
        for frame in self.loop(time_out=9, raise_if_time_out=False):
            if frame is None:
                continue
            if self.is_loading_screen(frame):
                # A previous travel request can still be loading when the route retries.
                return self._arrival_hud()
            if self._map_hud(frame):
                return
            if self.map_panel_visible(frame) or self._ui_page_appear_in_frame(page_menu, frame):
                self.send_key("esc", down_time=0.08, after_sleep=0.45)
            else:
                self.sleep(0.12)
        raise MapUnavailableError("Could not return from the map to the game HUD")

    def _region_view(self, area, *, switching=False, prior_locks=None):
        """地图入口、世界地图和区域地形逐帧核实。切换后不再点击旧地图的坐标。"""
        poll = OcrPoll()
        for frame in self.loop(time_out=16 if switching else 7, raise_if_time_out=False):
            if frame is None or self.is_loading_screen(frame):
                continue
            if view := locate_map_view(frame, area):
                return view
            if not switching or not poll.due(self.active_time()):
                continue
            locks = None
            if prior_locks is not None:
                locks = self._map_text(frame, "locked", SWITCH_NOTICES)
                for notice in locks:
                    if not any(
                        old.name == notice.name and math.dist(old.center(), notice.center()) < notice.height
                        for old in prior_locks
                    ):
                        raise MapLockedError(f"Map {area.id} is locked")
            if self._map_text(frame, "world_title", TITLE):
                labels = self.ocr(0.10, 0.16, 0.90, 0.84, frame=frame)
                h, w = frame.shape[:2]
                if label := _named_box(labels, self._map_names("area", area)):
                    x, y = label.center()
                elif area.id in WORLD_BADGES:
                    bx, by = WORLD_BADGES[area.id]
                    x, y = round(w * bx), round(h * by)
                else:
                    raise MapUnavailableError(f"No world-map entry for {area.name}")
                if locks is None:
                    locks = self._map_text(frame, "locked", SWITCH_NOTICES)
                for lock in locks:
                    lx, ly = lock.center()
                    if abs(lx - x) < 0.065 * w and -0.09 * h < ly - y < 0.055 * h:
                        raise MapLockedError(f"Map {area.id} is locked")
                if prior_locks is None:
                    prior_locks = locks
                self.click(x, y, after_sleep=0.6)
            elif prior_locks is None and (button := self._map_text(frame, "world_title", WORLD_BUTTON)):
                self.click(button[0], after_sleep=0.45)
        raise MapLocalizationError(f"Could not register terrain for map {area.id}")

    def _open_player_map(self):
        self._return_map_hud()
        next_press = 0
        poll = OcrPoll()
        for frame in self.loop(time_out=9, raise_if_time_out=False):
            if frame is None or not poll.due(self.active_time()):
                continue
            if self._map_text(frame, "region_title", TITLE) or self._map_text(frame, "world_title", WORLD_BUTTON):
                # 按 M 可能直接打开上次的详情，遮住世界地图入口。
                if any(self._map_labels(frame, PANEL_ACTIONS, "track", "travel")):
                    self.send_key("esc", down_time=0.08, after_sleep=0.4)
                    continue
                return
            if self._map_hud(frame) and self.active_time() >= next_press:
                self.send_key("m", down_time=0.09)
                next_press = self.active_time() + 1.7
            self.sleep(0.12)
        raise MapUnavailableError("M did not open the player's map")

    def _read_map_position(self, area=None):
        previous = None
        started = self.active_time()
        pan_count = 0
        recoveries = 0
        before_pan = None
        zoomed = None
        poll = OcrPoll()
        for frame in self.loop(time_out=12, raise_if_time_out=False):
            if frame is None or self.is_loading_screen(frame):
                previous = None
                continue
            view = locate_map_view(frame, area)
            pose = locate_player(frame, view, recentered=not (pan_count or recoveries)) if view else None
            if (
                pose
                and previous
                and previous.area_id == pose.area_id
                and math.hypot(previous.x - pose.x, previous.z - pose.z) < 0.60
                and abs((previous.heading_deg - pose.heading_deg + 180) % 360 - 180) < 8
            ):
                return pose
            previous = pose
            if view and not pose and (button := player_arrow(frame, offscreen=True)):
                h, w = frame.shape[:2]
                self.click_relative(button[0] / w, button[1] / h, after_sleep=0.45)
                continue
            if (
                not pose
                and (zoomed is None or hamming_distance(zoomed, perceptual_hash(frame)) <= 5)
                and (now := self.active_time()) - started > (7 if pan_count else 3.5)
                and poll.due(now)
                and self._map_text(frame, "region_title", TITLE)
            ):
                # Terrain registration can itself be missing here. Compare the map image before retrying.
                current = perceptual_hash(frame)
                unchanged = before_pan is not None and hamming_distance(before_pan, current) <= 5
                if pan_count == 0 or (unchanged and pan_count < len(PAN_STARTS)):
                    h, w = frame.shape[:2]
                    try:
                        self._pan_map(w, h, 0.16 * w, -0.12 * h, origin=PAN_STARTS[pan_count])
                    except InputFocusError as exc:
                        if recoveries >= MAX_MAP_FOCUS_RECOVERIES:
                            raise
                        self.recover_input_focus(exc, lambda fresh: locate_map_view(fresh, area) is not None)
                        recoveries += 1
                        # 半次拖动也可能改变地图中心，旧位置与图像指纹都已失效。
                        previous = before_pan = zoomed = None
                        pan_count = 0
                        continue
                    before_pan = current
                    pan_count += 1
                else:
                    # Separate nearby markers that continued to obscure the arrow after panning.
                    self.click_relative(0.607, 0.933, after_sleep=0.45)
                    zoomed = current
        raise MapLocalizationError("Player arrow and terrain did not yield two consistent observations")

    def get_player_position(self) -> PlayerPosition:
        """Read the player's actual area, X/Z and world yaw. Finish on the game HUD."""
        try:
            self._open_player_map()
            position = self._read_map_position()
        except MapArrivalTimeout:
            raise
        except MapUnavailableError:
            with suppress(MapUnavailableError):
                self._return_map_hud()
            raise
        else:
            self._return_map_hud()
            return position

    def _arrival_hud(self, *, first_frame=None, area=None, point=None):
        """加载前只重试同一目标。进入加载或到达新场景后只核实 HUD。"""
        check_after = 0.0
        since = None
        loading = False
        sign = HOME_SIGNS.get(point.id) if point else None
        initial = () if first_frame is None else (first_frame,)
        for frame in chain(initial, self.loop(time_out=65, raise_if_time_out=False)):
            now = self.active_time()
            if frame is None:
                since = None
            elif self.is_loading_screen(frame):
                loading = True
                since = None
            elif now >= check_after:
                hud = self._map_hud(frame)
                if point and not loading and sign and hud and (choice := self._map_text(frame, sign, MARKER_LIST)):
                    self.click_with_alt(choice[0])
                    check_after = self.active_time() + 1
                    since = None
                elif hud:
                    if since is None:
                        since = now
                    if now - since >= 1.0:
                        return
                else:
                    since = None
                    if point and not sign and not loading and (button := self._travel_button(frame, area, point)):
                        self.click(button)
                        check_after = self.active_time() + 1
            self.sleep(0.12)
        raise MapArrivalTimeout("The game HUD did not appear after travel")

    def _enter_map_home(self, home):
        self._return_map_hud()
        submitted = False
        poll = OcrPoll()
        for frame in self.loop(time_out=30, raise_if_time_out=False):
            if frame is None:
                continue
            if self.is_loading_screen(frame):
                if submitted:
                    self._arrival_hud()
                    break
                continue
            if not poll.due(self.active_time()):
                continue
            leaving, entering = self._map_labels(frame, (0.31, 0.44, 0.69, 0.55), "leave_home", "enter_home")
            if leaving:
                break
            if self._map_text(frame, "locked", (0.20, 0.2, 0.80, 0.66)):
                raise MapLockedError(f"Home {home.id} is locked")
            if entering:
                if (
                    (action := self.confirm_dialog_action(frame)) is not None
                    and action != "ambiguous"
                    and self.handle_confirm(frame, after_sleep=0.35)
                    and action == "confirm"
                ):
                    submitted = True
            elif not submitted and self._map_hud(frame):
                self.send_key("h", down_time=0.09, after_sleep=0.5)
        else:
            raise MapUnavailableError("Could not confirm home entry")
        self._open_player_map()
        return self._region_view(home)

    def open_region_map(self, area_id: int) -> MapView:
        """Open the requested area. Entering home changes the actual scene."""
        area = map_catalog()[area_id]
        self._open_player_map()
        # Give the terrain time to fade in. The world button remains usable in full fog.
        for frame in self.loop(time_out=3, raise_if_time_out=False):
            if frame is None:
                continue
            if view := locate_map_view(frame):
                if view.area.id == area.id:
                    return view
                break
        if area.is_home:
            return self._enter_map_home(area)

        return self._region_view(area, switching=True)

    def _pan_map(self, w, h, dx, dy, *, origin=PAN_STARTS[0]):
        start = round(origin[0] * w), round(origin[1] * h)
        end = start[0] + round(dx), start[1] + round(dy)
        interaction = getattr(getattr(self, "executor", None), "interaction", None)
        if interaction is not None and (
            is_child_session_window(self.hwnd) or is_child_session_interaction(interaction)
        ):
            if self.hwnd is None or not self.hwnd.bring_to_front():
                raise MapUnavailableError("Could not focus the game to pan its map")
            self.move(*start)
            self.sleep(0.15)
            try:
                if interaction.mouse_down(*start, key="left") is False:
                    return
                self.sleep(0.15)
                if hasattr(interaction, "smooth_drag"):
                    interaction.smooth_drag(start, end, duration=0.45)
                else:
                    interaction.move(*end)
                self.sleep(0.15)
            finally:
                release_held_input(interaction, "left", mouse=True)
            self.sleep(0.5)
            return
        hwnd = self.hwnd.hwnd
        if isinstance(interaction, GameInteraction):
            require_foreground(hwnd, activate=True)
        elif not active_and_send_mouse_delta(hwnd, only_activate=True):
            raise MapUnavailableError("Could not focus the game to pan its map")
        self.move(*start)
        self.sleep(0.15)
        click_down(hwnd, *start)
        try:
            self.sleep(0.15)
            smooth_drag(hwnd, start, end, duration=0.45)
            self.sleep(0.15)
        finally:
            # 原生拖动绕过 GameInteraction 的持键表，无法由宿主事后补松。
            try:
                released = click_up(hwnd)
            except Exception as exc:
                raise InputReleaseError("Could not release map drag") from exc
            if released is False:
                raise InputReleaseError("Map drag release was refused")
        self.sleep(0.5)

    def _reveal_waypoint(self, area, point):
        previous = None
        recoveries = 0
        pan_index = 0
        zoom_attempts = 0
        best_gap = math.inf
        last_progress = self.active_time()
        reason = f"no progress for {PAN_IDLE_SECONDS}s"
        for frame in self.loop(time_out=PAN_TOTAL_SECONDS, raise_if_time_out=False):
            now = self.active_time()
            idle = now - last_progress >= PAN_IDLE_SECONDS
            if frame is None or self.is_loading_screen(frame) or (view := locate_map_view(frame, area)) is None:
                if idle:
                    break
                continue
            h, w = frame.shape[:2]
            x, y = view.map_to_screen(*point.pixel)
            left, right = 0.12 * w, 0.84 * w
            top, bottom = 0.14 * h, 0.85 * h
            if left < x < right and top < y < bottom:
                return round(x), round(y)
            # Only a new best distance to the clickable region buys time. Ignore jitter and backtracking.
            gap = math.hypot(max(left - x, x - right, 0), max(top - y, y - bottom, 0)) / h
            if best_gap - gap >= PAN_MIN_MOTION:
                best_gap = gap
                last_progress = now
            elif idle:
                break
            # Pressing an icon can swallow the drag. Try other origins before treating the map as clamped.
            if (
                previous
                and math.dist(previous.map_to_screen(*point.pixel), (x, y)) < PAN_MIN_MOTION * h
                and math.isclose(previous.scale, view.scale, rel_tol=0.002)
            ):
                if zoom_attempts >= 3:
                    reason = "neither panning nor zooming changed the view"
                    break
                pan_index = min(len(PAN_STARTS), pan_index + 1)
            else:
                pan_index = zoom_attempts = 0
            previous = view
            try:
                if pan_index == len(PAN_STARTS):
                    zoom_attempts += 1
                    self.click_relative(0.393, 0.933, after_sleep=0.45)
                else:
                    dx = max(-0.33 * w, min(0.33 * w, w / 2 - x))
                    dy = max(-0.30 * h, min(0.30 * h, h / 2 - y))
                    self._pan_map(w, h, dx, dy, origin=PAN_STARTS[pan_index])
            except InputFocusError as exc:
                # _pan_map 已松开左键。保留总时限和进展要求，下一帧重新投影目标。
                if recoveries >= MAX_MAP_FOCUS_RECOVERIES:
                    raise
                self.recover_input_focus(exc, lambda fresh: locate_map_view(fresh, area) is not None)
                recoveries += 1
                previous = None
        else:
            reason = f"reached the {PAN_TOTAL_SECONDS}s pan limit"
        raise MapUnavailableError(f"Waypoint {point.id} could not be brought into the visible map ({reason})")

    def _travel_button(self, frame, area, point):
        names = self._map_names("waypoint", point)
        others = [
            name for other in area.waypoints if other.id != point.id for name in self._map_names("waypoint", other)
        ]
        if not _named_box(self.ocr(*PANEL_TITLE, frame=frame), names, others):
            return None
        locked, travel = self._map_labels(frame, PANEL_ACTIONS, "locked", "travel")
        return self._travel_action(frame, point, locked, travel)

    def _travel_action(self, frame, point, locked, travel):
        if locked:
            raise WaypointLockedError(f"Waypoint {point.id} ({point.name}) is locked")
        if travel:
            label = travel[0]
            cx, cy = label.center()
            h, w = frame.shape[:2]
            bw, bh = max(round(0.09 * w), round(1.6 * label.width)), round(0.043 * h)
            box = Box(cx - bw // 2, cy - bh // 2, bw, bh)
            if self.find_button(box, frame=frame, thresholds=TRAVEL_STYLE):
                return label
        return None

    def _select_waypoint(self, area, point):
        names = self._map_names("waypoint", point)
        other_names = [
            name for other in area.waypoints if other.id != point.id for name in self._map_names("waypoint", other)
        ]
        for attempt in range(2):
            self._reveal_waypoint(area, point)
            track_only = False
            poll = OcrPoll()
            for frame in self.loop(time_out=7, raise_if_time_out=False):
                if frame is None or self.is_loading_screen(frame):
                    track_only = False
                    continue
                if not poll.due(self.active_time()):
                    continue
                titles = self.ocr(*PANEL_TITLE, frame=frame)
                if _named_box(titles, names, other_names):
                    locked, travel, track = self._map_labels(frame, PANEL_ACTIONS, "locked", "travel", "track")
                    if self._travel_action(frame, point, locked, travel):
                        return frame
                    tracking = not travel and bool(track)
                    if tracking and track_only:
                        raise WaypointLockedError(f"Waypoint {point.id} ({point.name}) does not offer travel")
                    track_only = tracking
                    self.sleep(0.1)
                    continue
                track_only = False
                if item := _named_box(self.ocr(*MARKER_LIST, frame=frame), names, other_names):
                    self.click(item, after_sleep=0.4)
                    continue
                # 吞掉点位输入时地图仍可拖动。每次都从当前地形重新投影，避免点旧坐标。
                if any(self._map_labels(frame, PANEL_ACTIONS, "travel", "track")):
                    continue
                if view := locate_map_view(frame, area):
                    h, w = frame.shape[:2]
                    x, y = view.map_to_screen(*point.pixel)
                    if 0.12 * w < x < 0.84 * w and 0.14 * h < y < 0.85 * h:
                        self.click(round(x), round(y), after_sleep=0.45)
            if attempt == 0:
                self._return_map_hud()
                view = self.open_region_map(area.id)
                for current in self.loop(time_out=3, raise_if_time_out=False):
                    if current is None or (fresh := locate_map_view(current, area)) is None:
                        continue
                    if not math.isclose(fresh.scale, view.scale, rel_tol=0.002):
                        break
                    self.click_relative(0.607, 0.933, after_sleep=0.45)
        raise MapUnavailableError(f"Could not verify the selected waypoint {point.id} ({point.name})")

    def _use_home_roadsign(self, area, point):
        """Home signs expose local HUD actions when standing beside the physical sign."""
        key = HOME_SIGNS.get(point.id)
        if key is None:
            raise MapUnavailableError(f"No home roadsign action is known for {point.id}")
        position = self._read_map_position(area)
        self._return_map_hud()
        camera_yaw = None
        speed = 4.0
        stalls = 0
        for frame in self.loop(time_out=90, raise_if_time_out=False):
            if math.dist((position.x, position.z), point.spawn_xz) < 1:
                return position
            if frame is None:
                continue
            if not self._map_hud(frame):
                raise MapUnavailableError("Home interaction HUD is not visible")
            if self._map_text(frame, key, MARKER_LIST):
                self._arrival_hud(first_frame=frame, area=area, point=point)
                return None
            sign = min(
                (p for p in area.waypoints if p.category == "home_roadsign"),
                key=lambda p: math.dist(p.pixel, position.pixel),
            )
            target = point.spawn_xz if sign.id == point.id else area.projection.pixel_to_world(*sign.pixel)
            if camera_yaw is None:
                direction, duration = "w", 0.55
            else:
                dx, dz = target[0] - position.x, target[1] - position.z
                forward = dx * math.sin(camera_yaw) + dz * math.cos(camera_yaw)
                right = dx * math.cos(camera_yaw) - dz * math.sin(camera_yaw)
                delta, positive, negative = (forward, "w", "s") if abs(forward) > abs(right) else (right, "d", "a")
                direction, duration = (positive if delta > 0 else negative), min(2.8, max(0.12, abs(delta) / speed))
            self.send_key(direction, down_time=duration, after_sleep=0.25)
            self._open_player_map()
            new = self._read_map_position(area)
            self._return_map_hud()
            dx, dz = new.x - position.x, new.z - position.z
            distance = math.hypot(dx, dz)
            if distance > 0.45:
                yaw_offset = {"w": 0, "d": 90, "s": 180, "a": -90}[direction]
                camera_yaw = math.atan2(dx, dz) - math.radians(yaw_offset)
                speed = max(2.0, min(8.0, distance / duration))
                stalls = 0
            else:
                stalls += 1
                if stalls >= 3:
                    break
            position = new
        raise MapUnavailableError(f"Could not reach an available home roadsign for {point.name}")

    @contextmanager
    def teleport_world_level(self, level: int | Literal["min", "max"] | None, *, best_effort: bool = False):
        """Scope a world-level target to teleport_to() calls without changing their signature."""
        previous = vars(self).get("_teleport_world_level")
        self._teleport_world_level = (level, best_effort)
        try:
            yield
        finally:
            if previous is None:
                vars(self).pop("_teleport_world_level", None)
            else:
                self._teleport_world_level = previous

    def _on_region_map(self, frame) -> bool:
        return bool(
            frame is not None
            and not self.is_loading_screen(frame)
            and (
                world_level_pill_visible(frame)
                or self._map_text(frame, "region_title", TITLE)
                or self._map_text(frame, "world_title", WORLD_BUTTON)
            )
        )

    def _world_level_from_ocr(self, boxes, *, area_id: int | None = None) -> int | None:
        if not boxes:
            return None
        all_matchers = {
            level: self.lang.map_ui.matchers_for_all_locales(f"world_level_{level}") for level in WORLD_LEVEL_RANGE
        }
        hits: set[int] = set()
        for box in boxes:
            text = box.name or ""
            for level, matchers in all_matchers.items():
                if any((m in text if isinstance(m, str) else m.search(text)) for m in matchers):
                    hits.add(level)
        if len(hits) == 1:
            return next(iter(hits))

        string_names = {level: [m for m in matchers if isinstance(m, str)] for level, matchers in all_matchers.items()}
        all_strings = [name for names in string_names.values() for name in names]
        for level, names in string_names.items():
            others = [name for name in all_strings if name not in names]
            if _named_box(boxes, names, others):
                return level

        for box in boxes:
            if (level := parse_world_level_range(box.name or "", area_id=area_id)) is not None:
                return level
        for box in boxes:
            if (level := parse_roman_level(box.name or "")) is not None:
                return level
        return None

    def read_world_level(self, frame, *, area_id: int | None = None) -> int | None:
        """Read the active world level (1..7) from the top-left pill of an open region map frame."""
        if not world_level_pill_visible(frame):
            return None
        level = self._world_level_from_ocr(self.ocr(*PILL_TEXT_REGION, frame=frame), area_id=area_id)
        if level is not None:
            return level
        roman_boxes = self.ocr(*PILL_ROMAN_REGION, frame=frame, frame_processor=isolate_roman_badge)
        for box in roman_boxes:
            if (level := parse_roman_level(box.name or "")) is not None:
                return level
        return None

    def _read_selector_level(self, frame, state: SelectorState, *, area_id: int | None = None) -> int | None:
        boxes = self.ocr(*state.title_region, frame=frame)
        return self._world_level_from_ocr(boxes, area_id=area_id)

    def _close_world_level_selector(self) -> None:
        next_press = 0.0
        gone_since: float | None = None
        poll = OcrPoll()
        for frame in self.loop(time_out=5, raise_if_time_out=False):
            if frame is None or self.is_loading_screen(frame):
                continue
            now = self.active_time()
            if not world_level_selector_visible(frame):
                if self._map_hud(frame) or (poll.due(now) and self._on_region_map(frame)):
                    return
                if gone_since is None:
                    gone_since = now
                elif now - gone_since >= 0.5:
                    return
                continue
            gone_since = None
            if now >= next_press:
                self.send_key("esc", down_time=0.06, after_sleep=0)
                next_press = self.active_time() + 0.45

    def _region_area_id(self, frame) -> int | None:
        """Identify the open region map from its top-center area title in ~15 ms."""
        boxes = self.ocr(*REGION_NAME_TITLE, frame=frame)
        if not boxes:
            return None
        areas = list(map_catalog().values())
        names_by_id = {area.id: self._map_names("area", area) for area in areas}
        all_names = [name for names in names_by_id.values() for name in names]
        for area in areas:
            names = names_by_id[area.id]
            others = [name for name in all_names if name not in names]
            if _named_box(boxes, names, others):
                return area.id
        return None

    def _ensure_map_for_world_level(self, area_id: int | None) -> tuple[object | None, int | None, bool]:
        """Ensure a region map is open; reuse the current map when already open."""
        first_frame = None
        for frame in self.loop(time_out=2.0, raise_if_time_out=False):
            if frame is None or self.is_loading_screen(frame):
                continue
            first_frame = frame
            break

        if area_id is not None:
            area = map_catalog()[area_id]
            if not area.is_home and first_frame is not None and self._on_region_map(first_frame):
                if self._region_area_id(first_frame) == area_id or locate_map_view(first_frame, area) is not None:
                    return first_frame, area_id, False
                self._region_view(area, switching=True)
                return None, area_id, False
            self.open_region_map(area_id)
            return None, area_id, True

        if first_frame is not None:
            if world_level_selector_visible(first_frame):
                self._close_world_level_selector()
                return None, None, False
            if self._on_region_map(first_frame):
                return first_frame, None, False

        self._open_player_map()
        return None, None, True

    def _read_map_world_level(
        self,
        *,
        area_id: int | None = None,
        first_frame=None,
    ) -> tuple[int | None, object | None]:
        """Wait briefly for the map pill to settle and read the active level, or None if the map has no pill."""
        no_pill_since: float | None = None
        no_pill_frames = 0
        no_pill_wait = 0.15 if area_id is not None and area_id not in AREA_MIN_WORLD_LEVEL else 0.35
        initial = () if first_frame is None else (first_frame,)
        poll = OcrPoll(0.15)
        for frame in chain(initial, self.loop(time_out=3.5, raise_if_time_out=False)):
            if frame is None or self.is_loading_screen(frame):
                continue
            now = self.active_time()
            if world_level_pill_visible(frame):
                no_pill_since = None
                no_pill_frames = 0
                if poll.due(now) and (level := self.read_world_level(frame, area_id=area_id)) is not None:
                    return level, frame
                continue
            if poll.due(now) and self._on_region_map(frame):
                if no_pill_since is None:
                    no_pill_since = now
                no_pill_frames += 1
                if no_pill_frames >= 2 and now - no_pill_since >= no_pill_wait:
                    return None, frame
        raise MapUnavailableError("Could not read the current world level from the map")

    def _switch_world_level_in_map(
        self,
        mode: Literal["target", "max", "min"],
        *,
        current: int,
        target: int | None = None,
        area_id: int | None = None,
    ) -> int:
        """Open the selector from the map pill and switch as quickly as frame feedback allows."""
        submitted_level: int | None = None
        submitted_at = 0.0
        closing_without_change = False
        last_centered: int | None = None
        next_click = 0.0
        settled_since: float | None = None
        selector_first_seen: float | None = None
        locked_confirm_frames = 0
        known_locked_above: int | None = None
        pill_poll = OcrPoll(0.15)
        level_poll = OcrPoll(0.1)

        for frame in self.loop(time_out=16, raise_if_time_out=False):
            if frame is None or self.is_loading_screen(frame):
                continue
            now = self.active_time()

            if world_level_pill_visible(frame):
                if not pill_poll.due(now):
                    continue
                if submitted_level is not None:
                    if self.read_world_level(frame, area_id=area_id) == submitted_level:
                        return submitted_level
                    if now - submitted_at >= 2.0:
                        # Switch animation ended without updating the level; retry from the pill.
                        submitted_level = None
                        next_click = 0.0
                    continue
                if closing_without_change:
                    pill_level = self.read_world_level(frame, area_id=area_id)
                    return current if pill_level is None else pill_level
                if mode == "target" and target is not None and self.read_world_level(frame, area_id=area_id) == target:
                    return target
                if now >= next_click:
                    self.click_relative(*PILL_CLICK, after_sleep=0)
                    next_click = self.active_time() + 0.25
                continue

            state = detect_selector_state(frame)
            if state is None:
                continue

            if closing_without_change:
                if now >= next_click:
                    self.send_key("esc", down_time=0.06, after_sleep=0)
                    next_click = self.active_time() + 0.45
                continue

            if submitted_level is not None:
                if state.enable_button and now >= next_click:
                    self.click_relative(*SELECTOR_ENABLE_CLICK, after_sleep=0)
                    submitted_at = self.active_time()
                    next_click = submitted_at + 0.65
                continue

            if not level_poll.due(now):
                continue
            centered = self._read_selector_level(frame, state, area_id=area_id)
            if centered is None:
                continue

            if selector_first_seen is None:
                selector_first_seen = now

            if centered != last_centered:
                # Previous orb click already shifted the centered level; act on the new orb immediately.
                last_centered = centered
                next_click = 0.0
                settled_since = now if state.settled else None
                locked_confirm_frames = 0
            elif state.settled:
                if settled_since is None:
                    settled_since = now
            else:
                settled_since = None

            if now < next_click:
                continue

            # Orbs sit stationary at mid-screen on open (y >= 0.44) and at the upper band once risen (y <= 0.26).
            # Skip clicking while they are flying upward between those bands so we do not shoot at a moving orb.
            orb_click_ready = state.band_y <= 0.26 or state.band_y >= 0.44
            waiting_initial_outer_orb = not state.settled and centered == current and now - selector_first_seen < 0.09

            if mode == "target":
                assert target is not None
                delta = target - centered
                if delta == 0:
                    if state.enable_button:
                        self.click_relative(*SELECTOR_ENABLE_CLICK, after_sleep=0)
                        submitted_level = centered
                        submitted_at = self.active_time()
                        next_click = submitted_at + 0.65
                    elif centered == current and settled_since is not None and now - settled_since >= 0.20:
                        closing_without_change = True
                        self.send_key("esc", down_time=0.06, after_sleep=0)
                        next_click = self.active_time() + 0.45
                    elif state.center_locked or (settled_since is not None and now - settled_since >= 0.85):
                        locked_confirm_frames += 1
                        if locked_confirm_frames >= 2:
                            self._close_world_level_selector()
                            raise WorldLevelUnavailableError(f"World level {target} is locked")
                elif delta > 0:
                    if not orb_click_ready:
                        continue
                    if delta >= 2 and 2 in state.orbs:
                        orb = state.orbs[2]
                        self.click_relative(orb.x, orb.y, after_sleep=0)
                        next_click = self.active_time() + 0.20
                    elif delta >= 2 and waiting_initial_outer_orb:
                        continue
                    elif 1 in state.orbs:
                        orb = state.orbs[1]
                        self.click_relative(orb.x, orb.y, after_sleep=0)
                        next_click = self.active_time() + 0.20
                    elif settled_since is not None and now - settled_since >= 0.30:
                        self._close_world_level_selector()
                        raise WorldLevelUnavailableError(f"World level {target} is unavailable on this map")
                else:
                    if not orb_click_ready:
                        continue
                    if delta <= -2 and -2 in state.orbs:
                        orb = state.orbs[-2]
                        self.click_relative(orb.x, orb.y, after_sleep=0)
                        next_click = self.active_time() + 0.20
                    elif delta <= -2 and waiting_initial_outer_orb:
                        continue
                    elif -1 in state.orbs:
                        orb = state.orbs[-1]
                        self.click_relative(orb.x, orb.y, after_sleep=0)
                        next_click = self.active_time() + 0.20
                    elif settled_since is not None and now - settled_since >= 0.30:
                        self._close_world_level_selector()
                        raise WorldLevelUnavailableError(
                            f"World level {target} is unavailable on this map (minimum is {centered})"
                        )
            elif mode == "max":
                center_is_locked = state.center_locked or (
                    settled_since is not None
                    and now - settled_since >= 0.85
                    and not state.enable_button
                    and centered != current
                )
                if center_is_locked:
                    known_locked_above = centered if known_locked_above is None else min(known_locked_above, centered)
                    if not orb_click_ready:
                        continue
                    if (left1 := state.orbs.get(-1)) is not None:
                        self.click_relative(left1.x, left1.y, after_sleep=0)
                    else:
                        self.click_relative(*SELECTOR_LEFT_ARROW, after_sleep=0)
                    next_click = self.active_time() + 0.20
                    continue

                right2 = state.orbs.get(2)
                right1 = state.orbs.get(1)
                if (
                    right2 is not None
                    and not right2.locked
                    and (known_locked_above is None or centered + 2 < known_locked_above)
                ):
                    if orb_click_ready:
                        self.click_relative(right2.x, right2.y, after_sleep=0)
                        next_click = self.active_time() + 0.20
                elif (
                    waiting_initial_outer_orb
                    and right2 is None
                    and right1 is not None
                    and not right1.locked
                    and centered + 2 <= MAX_WORLD_LEVEL
                ):
                    continue
                elif (
                    right1 is not None
                    and not right1.locked
                    and (known_locked_above is None or centered + 1 < known_locked_above)
                ):
                    if orb_click_ready:
                        self.click_relative(right1.x, right1.y, after_sleep=0)
                        next_click = self.active_time() + 0.20
                else:
                    blocked_right = (
                        (right1 is not None and right1.locked)
                        or (known_locked_above is not None and centered + 1 >= known_locked_above)
                        or (settled_since is not None and now - settled_since >= 0.20)
                    )
                    if not blocked_right:
                        continue
                    if centered == current:
                        closing_without_change = True
                        self.send_key("esc", down_time=0.06, after_sleep=0)
                        next_click = self.active_time() + 0.45
                    elif state.enable_button:
                        self.click_relative(*SELECTOR_ENABLE_CLICK, after_sleep=0)
                        submitted_level = centered
                        submitted_at = self.active_time()
                        next_click = submitted_at + 0.65
            else:  # mode == "min"
                left2 = state.orbs.get(-2)
                left1 = state.orbs.get(-1)
                if left2 is not None and not left2.locked:
                    if orb_click_ready:
                        self.click_relative(left2.x, left2.y, after_sleep=0)
                        next_click = self.active_time() + 0.20
                elif waiting_initial_outer_orb and left2 is None and centered >= MIN_WORLD_LEVEL + 2:
                    continue
                elif left1 is not None and not left1.locked:
                    if orb_click_ready:
                        self.click_relative(left1.x, left1.y, after_sleep=0)
                        next_click = self.active_time() + 0.20
                elif centered <= MIN_WORLD_LEVEL or (settled_since is not None and now - settled_since >= 0.15):
                    if centered == current:
                        closing_without_change = True
                        self.send_key("esc", down_time=0.06, after_sleep=0)
                        next_click = self.active_time() + 0.45
                    elif state.enable_button:
                        self.click_relative(*SELECTOR_ENABLE_CLICK, after_sleep=0)
                        submitted_level = centered
                        submitted_at = self.active_time()
                        next_click = submitted_at + 0.65
                    elif left1 is not None and orb_click_ready:
                        self.click_relative(*SELECTOR_RIGHT_ARROW, after_sleep=0)
                        next_click = self.active_time() + 0.20

        with suppress(MapUnavailableError):
            self._close_world_level_selector()
        raise MapUnavailableError(f"Timed out adjusting world level (mode={mode}, target={target})")

    def _apply_world_level_on_open_map(
        self,
        desired: int | Literal["min", "max"],
        *,
        area_id: int | None = None,
        first_frame=None,
    ) -> int | None:
        current, frame = self._read_map_world_level(area_id=area_id, first_frame=first_frame)
        if current is None:
            if isinstance(desired, int):
                raise WorldLevelUnavailableError("Current map does not support world levels")
            return None
        if desired == "min":
            if current <= MIN_WORLD_LEVEL:
                return current
            resolved_area = area_id
            if resolved_area is None and frame is not None:
                resolved_area = self._region_area_id(frame)
                if resolved_area is None:
                    for candidate_id, min_level in AREA_MIN_WORLD_LEVEL.items():
                        if current <= min_level and locate_map_view(frame, map_catalog()[candidate_id]) is not None:
                            resolved_area = candidate_id
                            break
            known_min = AREA_MIN_WORLD_LEVEL.get(resolved_area) if resolved_area is not None else None
            if known_min is not None and current <= known_min:
                return current
            return self._switch_world_level_in_map("min", current=current, area_id=resolved_area)
        if desired == "max":
            if current >= MAX_WORLD_LEVEL:
                return current
            return self._switch_world_level_in_map("max", current=current, area_id=area_id)
        if current == desired:
            return current
        return self._switch_world_level_in_map("target", current=current, target=desired, area_id=area_id)

    def get_world_level(
        self,
        area_id: int | None = None,
        *,
        frame=None,
        close_map: bool | None = None,
    ) -> int | None:
        """Read the current world level (1..7) on the map screen, or None if the region has none."""
        if frame is not None:
            return self.read_world_level(frame, area_id=area_id)
        opened_map = False
        try:
            first_frame, resolved_area, opened_map = self._ensure_map_for_world_level(area_id)
            level, _ = self._read_map_world_level(area_id=resolved_area, first_frame=first_frame)
        except MapArrivalTimeout:
            raise
        except MapUnavailableError:
            if opened_map:
                with suppress(MapUnavailableError):
                    self._return_map_hud()
            raise
        else:
            if opened_map if close_map is None else close_map:
                self._return_map_hud()
            return level

    def set_world_level(
        self,
        level: int,
        *,
        area_id: int | None = None,
        close_map: bool | None = None,
    ) -> int:
        """Adjust the current (or specified) region map to an exact world level (1..7)."""
        if isinstance(level, bool) or not isinstance(level, int) or not MIN_WORLD_LEVEL <= level <= MAX_WORLD_LEVEL:
            raise ValueError(f"World level must be an integer between {MIN_WORLD_LEVEL} and {MAX_WORLD_LEVEL}")
        opened_map = False
        try:
            first_frame, resolved_area, opened_map = self._ensure_map_for_world_level(area_id)
            result = self._apply_world_level_on_open_map(level, area_id=resolved_area, first_frame=first_frame)
            assert result is not None
        except MapArrivalTimeout:
            raise
        except MapUnavailableError:
            if opened_map:
                with suppress(MapUnavailableError):
                    self._return_map_hud()
            raise
        else:
            if opened_map if close_map is None else close_map:
                self._return_map_hud()
            return result

    def set_max_world_level(
        self,
        *,
        area_id: int | None = None,
        close_map: bool | None = None,
    ) -> int | None:
        """Adjust the current (or specified) region map to its highest unlocked world level."""
        opened_map = False
        try:
            first_frame, resolved_area, opened_map = self._ensure_map_for_world_level(area_id)
            result = self._apply_world_level_on_open_map("max", area_id=resolved_area, first_frame=first_frame)
        except MapArrivalTimeout:
            raise
        except MapUnavailableError:
            if opened_map:
                with suppress(MapUnavailableError):
                    self._return_map_hud()
            raise
        else:
            if opened_map if close_map is None else close_map:
                self._return_map_hud()
            return result

    def set_min_world_level(
        self,
        *,
        area_id: int | None = None,
        close_map: bool | None = None,
    ) -> int | None:
        """Adjust the current (or specified) region map to its lowest available world level."""
        opened_map = False
        try:
            first_frame, resolved_area, opened_map = self._ensure_map_for_world_level(area_id)
            result = self._apply_world_level_on_open_map("min", area_id=resolved_area, first_frame=first_frame)
        except MapArrivalTimeout:
            raise
        except MapUnavailableError:
            if opened_map:
                with suppress(MapUnavailableError):
                    self._return_map_hud()
            raise
        else:
            if opened_map if close_map is None else close_map:
                self._return_map_hud()
            return result

    def teleport_to(
        self,
        area_id: int,
        waypoint: int | str,
        *,
        world_level: int | Literal["min", "max"] | None = None,
    ) -> PlayerPosition:
        """Travel by point ID or exact catalogue name. Return a measured arrival on the game HUD."""
        area = map_catalog()[area_id]
        point = area.waypoint(waypoint)
        if point.spawn_xz is None:
            raise MapUnavailableError(f"No arrival coordinates available for waypoint {point.id}")
        desired_level, best_effort = vars(self).get("_teleport_world_level", (None, False))
        if world_level is not None:
            desired_level, best_effort = world_level, False
        try:
            self.open_region_map(area.id)
            if desired_level is not None and not area.is_home and point.category != "home_roadsign":
                try:
                    self._apply_world_level_on_open_map(desired_level, area_id=area.id)
                except MapArrivalTimeout:
                    raise
                except MapUnavailableError as exc:
                    if not best_effort:
                        raise
                    self.logger.warning(f"Skipping automatic world level adjustment for map {area.id}: {exc}")
                    # The selector may still be open. Reconfirm the destination before selecting a waypoint.
                    self.open_region_map(area.id)
            if point.category == "home_roadsign":
                if already_there := self._use_home_roadsign(area, point):
                    return already_there
            else:
                selected = self._select_waypoint(area, point)
                self._arrival_hud(first_frame=selected, area=area, point=point)
            position = self.get_player_position()
            arrived = map_catalog()[position.area_id]
            if arrived.scene_id != point.target_scene_id or math.dist((position.x, position.z), point.spawn_xz) > 3:
                raise MapUnavailableError(f"Arrival at waypoint {point.id} did not match its spawn")
            return position
        except MapArrivalTimeout:
            # Cleanup must not start another loading wait or mask the timeout with a capture failure.
            raise
        except MapUnavailableError:
            # Keep the original diagnosis even if a transient overlay also prevents cleanup.
            with suppress(MapUnavailableError):
                self._return_map_hud()
            raise
