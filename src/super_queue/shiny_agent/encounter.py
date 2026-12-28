"""Serve a single autonomous agent on the live queue executor until it reports a special catch."""

import json
import math
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from time import monotonic

import numpy as np
from ok.task.exceptions import FinishedException, TaskDisabledException

from src.config import config as app_config
from src.core.base_mixin.runtime_mixin import FocusRecoveryFailed
from src.core.user_data import SHINY_AGENT_DIR
from src.data.feature_list import FeatureList
from src.image.bond_level_up import bond_level_up_visible
from src.image.combat_hud import battle_visible, on_foot_attack_visible
from src.image.glow_target_detector import STAR_LINK_ROI, GlowDetection, GlowTargetDetector
from src.image.kibo_hunt import AimPatch, capture_notice_visible, hunt_view
from src.image.route_navigation import minimap_heading
from src.image.team_portraits import SLOT_COUNT, read_switch_hud
from src.interaction.key import InputReleaseError, allow_inputs, restrict_inputs
from src.route.navigation import RouteKeys, _drive_control_state, party_and_minimap_visible
from src.super_queue.shiny_agent.images import preview, preview_scale, reference_icon
from src.super_queue.shiny_agent.process import AgentConfig, launch
from src.super_queue.shiny_agent.protocol import Session, arguments
from src.super_queue.shiny_agent.python_tools import PythonTools
from src.super_queue.shiny_agent.skill import ICON_PATHS, REFERENCE_ORDER, SKILL

ENCOUNTER_SECONDS = 30 * 60
MAX_SHOW_IMAGES = 4
CLICK_COOLDOWN = 0.35  # StarLinkAssistTask default, shared across all tools and model waits.
APPROACH_TOLERANCE = 42
STAR_LINK_INPUTS = frozenset({"w", "a", "s", "d", "ctrl", "space", "shift", "t", "g", "esc", "enter"})


class EncounterSkipped(RuntimeError):
    """The user requested skipping this queue member while the agent was active."""


def _turn_gain(gain, command, displacement):
    """Dampen overshoot using observed motion. A swallowed input cannot calibrate sensitivity."""
    if abs(displacement) < 12 or command * displacement <= 0:
        return gain
    return min(gain * 1.25, max(gain * 0.5, 0.8 * command / displacement))


def configured(task, kind):
    ctx = vars(task).get("queue_context")
    member = getattr(ctx, "member", None)
    if member is not None and getattr(member, "kind", None) == kind and member.options.get("auto_catch") is True:
        config = AgentConfig.load()
        if config.enabled and config.path and config.model:
            return config
    return None


@dataclass
class View:
    frame: np.ndarray
    link: bool
    mounted: bool | None
    ring: GlowDetection | None
    camera: float | None

    def description(self):
        return {
            "link": self.link,
            "mounted": self.mounted,
            "ring": self.ring.color if self.ring else None,
            "camera": self.camera,
            "capture_notice": not self.link and capture_notice_visible(self.frame),
        }


@dataclass
class _AimTarget:
    """Only the model's selected detail and body, never a detector or a cached HUD box."""

    anchor: AimPatch
    offset: tuple[int, int]
    body: AimPatch | None

    def locate(self, frame, *, panning=True):
        point = self.anchor.locate(frame, panning=panning)
        if point is not None:
            return point
        # At close range the overhead marker can disappear entirely.
        if self.body is not None and (body := self.body.locate(frame, panning=panning)) is not None:
            return body[0] - self.offset[0], body[1] - self.offset[1]
        return None

    def near_reticle(self, frame):
        point = self.locate(frame)
        return (
            point is not None
            and max(abs(point[0] + self.offset[0] - 480), abs(point[1] + self.offset[1] - 270)) <= APPROACH_TOLERANCE
        )


class Encounter:
    def __init__(self, task):
        self.task = task
        self.device = task.executor.interaction
        self.previews: list[tuple[str, str]] = []
        self.deadline = monotonic() + ENCOUNTER_SECONDS
        self.report = ""
        self.notification_frame = None
        self.detector = None
        self.scale = None
        self.last_view = None
        self.last_image = None
        self._held = None
        self._next_click = 0.0
        self._shots = 0
        self._current = None
        self._loading = False
        self._link = False
        self._lock = None

    @property
    def preview(self):
        return self.previews[-1] if self.previews else None

    def remaining_seconds(self):
        return max(0.0, self.deadline - monotonic())

    def check(self, *, need_focus: bool = True):
        task = self.task
        cancelled, paused = _drive_control_state(task)
        if cancelled:
            raise TaskDisabledException()
        if not self.remaining_seconds():
            raise TimeoutError("Shiny agent deadline expired")
        if paused or task.executor.interaction is not self.device:
            raise RuntimeError("Encounter interrupted")
        ctx = task.queue_context
        if task.skip_id == ctx.run.id:
            raise EncounterSkipped("Member skipped")
        ctx.check_target()
        if need_focus and not task._can_drive():
            raise RuntimeError("Game window lost focus")

    def _ring(self, frame):
        scale = self.task.resolution_scale()
        if self.detector is None or self.scale != scale:
            self.scale = scale
            self.detector = GlowTargetDetector.for_star_link(scale)
        return self.detector.analyze(frame, self.task.box_of_screen(*STAR_LINK_ROI))

    def _read_link(self, frame):
        if not self.task.find_one(FeatureList.star_link_icon, frame=frame):
            return False, None
        ring = self._ring(frame)
        return True, ring if ring and ring.box is not None else None

    def on_frame(self, frame):
        """One executor-thread decision per fresh capture, even between model turns."""
        self._current = frame
        self._link, self._lock = False, None
        self._loading = frame is not None and self.task.is_loading_screen(frame)
        if frame is None or self._loading or self.report:
            return
        self._link, self._lock = self._read_link(frame)
        if self._lock is None:
            return
        if self._held is not None:
            self._held.set()
        now = self.task.active_time()
        if now < self._next_click or not self.task._can_drive():
            return
        self.check()
        self._next_click = now + CLICK_COOLDOWN
        # Never move the locked camera or permit a field attack.
        with restrict_inputs(frozenset({"mouse:left"})):
            if self.task.click(down_time=0.01, after_sleep=0) is not False:
                self._shots += 1

    def _frames(self, *, need_focus=True, **options):
        # SuperQueueTask inspects captures before yielding, including raw Python reads.
        # Standalone Encounter scripts also work without a queue frame callback.
        watched = getattr(self.task.queue_context, "agent_on_frame", None) == self.on_frame
        for frame in self.task.loop(**options):
            self.check(need_focus=need_focus)
            if frame is None or not watched:
                self.on_frame(frame)
            yield frame

    @contextmanager
    def _movement(self):
        with RouteKeys(self.device, self.task._can_drive) as held:
            self._held = held
            try:
                yield held
            finally:
                self._held = None

    def _observe(self, frame):
        task = self.task
        if frame is None:
            return None
        if frame is self._current:
            if self._loading:
                return None
            link, ring = self._link, self._lock
        else:
            if task.is_loading_screen(frame):
                return None
            link, ring = self._read_link(frame)
        if not link and not (task._map_hud(frame) or party_and_minimap_visible(frame)):
            return None
        return View(
            frame,
            link,
            task._riding(frame),
            ring,
            None if link else minimap_heading(frame, camera=True),
        )

    @staticmethod
    def _on_foot(view: View) -> bool:
        if view.mounted is False:
            return True
        if view.mounted is True:
            return False
        frame = view.frame
        return isinstance(frame, np.ndarray) and on_foot_attack_visible(frame) and battle_visible(frame)

    def _fresh(self, delay=0.0):
        ready = self.task.active_time() + delay
        for frame in self._frames(time_out=3):
            if self.task.active_time() >= ready and (view := self._observe(frame)):
                return view
        raise TimeoutError

    def _look(self, ms=400, *, sample=None):
        if type(ms) is not int or not 0 <= ms <= 3000:
            raise ValueError("Invalid wait duration")
        ready = self.task.active_time() + ms / 1000 if sample is None else None
        for frame in self._frames(time_out=ms / 1000 + 3, need_focus=False):
            if frame is None or self._loading:
                continue
            if ready is None:
                ready = self.task.active_time() + ms / 1000
            if self.task.active_time() >= ready:
                return frame, self._observe(frame)
            if sample is not None:
                sample(frame)
        raise TimeoutError

    def _dismiss(self, *, keep=False):
        """Safely close a non-field popup. Never permits left-click on field or Star Link HUD."""
        task = self.task
        ctx = vars(task).get("queue_context")
        tried_esc = False
        next_input = 0.0
        for frame in self._frames(time_out=4, raise_if_time_out=False):
            if frame is None or self._loading:
                continue
            view = self._observe(frame)
            if view is not None:
                return frame, view
            if task.active_time() < next_input:
                continue
            self.check()
            if keep:
                self.keep_screenshot(frame)
                keep = False
            panel_exit = getattr(ctx, "panel_exit", None) if ctx is not None else None
            if bond_level_up_visible(frame):
                with allow_inputs("mouse:left"):
                    task.click(task.safe_box)
            elif callable(panel_exit) and (action := panel_exit(task, frame)) is not None:
                with allow_inputs("mouse:left"):
                    action()
            elif not tried_esc:
                task.send_key("esc", down_time=0.07)
                tried_esc = True
            else:
                with allow_inputs("mouse:left"):
                    task.click(task.safe_box)
                return self._look(350)
            next_input = task.active_time() + 1.0
        return self._look(0)

    def _toggle(self, action):
        task = self.task
        next_press = 0.0
        last_key = None
        zoom_since = None
        for frame in self._frames(time_out=5):
            view = self._observe(frame)
            if view is None:
                zoom_since = None
                continue
            if action == "land":
                # Altitude hints can linger on foot after dismounting and are hidden
                # behind Star Link's removal of the Mount prompt. Always exit aim first.
                if view.link:
                    key = "g"
                elif self._on_foot(view):
                    return view
                elif view.mounted is True:
                    key = "t"
                else:
                    continue
            elif action == "mount":
                if view.link:
                    key = "g"
                elif view.mounted is True:
                    return view
                elif self._on_foot(view):
                    key = "t"
                else:
                    continue
            else:
                if view.link == (action == "aim"):
                    # The G icon precedes zoom. Keep checking for locks throughout.
                    if action == "aim" and last_key:
                        if zoom_since is None:
                            zoom_since = task.active_time()
                        if task.active_time() - zoom_since < 0.35:
                            continue
                    return view
                zoom_since = None
                key = "g"
            if key != last_key or task.active_time() >= next_press:
                self.check()
                task.send_key(key, down_time=0.07)
                last_key = key
                next_press = task.active_time() + 1.2
        raise TimeoutError

    def _switch(self, slot=None):
        """Refresh field markers or replace a fallen character without ever selecting a card."""
        if type(slot) is not int or not 1 <= slot <= SLOT_COUNT:
            raise ValueError("Select a living party member with slot=1, 2 or 3")
        source = None
        if self.last_view and not self.last_view[1] and self.last_image is not None:
            source, _ = read_switch_hud(self.last_image)
        self._remember(None)
        stable = None
        next_press = 0.0
        for frame in self._frames(time_out=4, raise_if_time_out=False):
            if frame is None or self._loading:
                stable = None
                continue
            if self._link:
                return {"status": "exit_star_link_first"}
            if not (self.task._map_hud(frame) or party_and_minimap_visible(frame)):
                return {"status": "source_changed"}
            active, live = read_switch_hud(frame)
            if active is None:
                stable = None
                continue
            if source is None:
                source = active
            if active != source and active != slot:
                # The game may already have replaced a fallen character during inference.
                return {"status": "party_changed", "active_slot": active}
            if slot not in live:
                return {"status": "slot_unavailable", "active_slot": active}
            now = self.task.active_time()
            state = active, active in live
            if stable is None or stable[0] != state:
                stable = state, now
                continue
            if active == slot:
                if now - stable[1] >= 0.25:
                    return {"status": "already_active" if source == slot else "switched", "active_slot": active}
                continue
            # Give automatic replacement time to finish when the active bar is empty.
            if now < next_press or (active not in live and now - stable[1] < 0.8):
                continue
            self.check()
            key = str(slot)
            with allow_inputs(key):
                self.task.send_key(key, down_time=0.07)
            next_press = self.task.active_time() + 0.9
        return {"status": "unconfirmed"}

    def _face(self, bearing):
        if type(bearing) is not int or not 0 <= bearing < 360:
            raise ValueError("Invalid bearing")
        task = self.task
        next_turn = 0.0
        for frame in self._frames(time_out=4, raise_if_time_out=False):
            if frame is None or self._loading or task.active_time() < next_turn:
                continue
            view = self._observe(frame)
            if view is None:
                continue
            if view.link:
                return view
            if view.camera is None:
                continue
            error = math.remainder(bearing - view.camera, 360)
            if abs(error) <= 6:
                return view
            self.check()
            task._route_turn(max(-1000, min(1000, round(error * 10))), 0)
            next_turn = task.active_time() + 0.5
        return self._fresh()

    def release(self):
        release = getattr(self.device, "release_inputs", None)
        if release:
            try:
                release()
            except Exception as exc:
                raise InputReleaseError("Agent could not release game inputs") from exc

    def keep_screenshot(self, frame):
        """Optional notification attachment selected by the agent, never a success condition."""
        self.notification_frame = app_config["screenshot_processor"](frame.copy())

    @staticmethod
    def _pixel_position(frame, x, y, image_size):
        h, w = frame.shape[:2]
        if image_size is None:
            scale = preview_scale(w, h)
            image_size = round(w * scale), round(h * scale)
        if (
            not isinstance(image_size, (list, tuple))
            or len(image_size) != 2
            or any(type(n) is not int or not 0 < n <= 65536 for n in image_size)
        ):
            raise ValueError("Expected image_size=[width,height] for the full image")
        iw, ih = image_size
        if abs(iw * h - ih * w) > max(w, h):
            raise ValueError("Image aspect ratio changed. Use a fresh full screenshot")
        if type(x) is not int or type(y) is not int or not (0 <= x < iw and 0 <= y < ih):
            raise ValueError(f"Expected integer pixels within {iw}x{ih}, origin at top left")
        return min(959, round(960 * x / iw)), min(539, round(540 * y / ih))

    def _pixel_action(
        self,
        action,
        *,
        x=None,
        y=None,
        image_size=None,
        track=None,
        move_ms=None,
    ):
        """Correct residual error on new frames. Never carry pixels across the Star Link zoom."""
        approach = action == "approach_and_catch"
        aiming = action in ("aim_at", "approach_and_catch")
        if approach:
            move_ms = 800 if move_ms is None else move_ms
            if type(move_ms) is not int or not 60 <= move_ms <= 3000:
                raise ValueError("Expected move_ms between 60 and 3000")
        task = self.task
        source = self.last_view
        if track is not None and (not isinstance(track, (list, tuple)) or len(track) != 2):
            raise ValueError("Use track=[x,y] in the same full image as the aim point")
        reference, self.last_image = self.last_image, None
        if approach and (reference is None or not source or not source[1]):
            raise ValueError("Choose a point on a fresh Star Link image first")
        patch = None
        target = None
        turns = 0
        next_turn = task.active_time()
        missing_since = None
        centered_since = None
        before = self._shots
        previous_turn = None
        for frame in self._frames(time_out=4, raise_if_time_out=False):
            if frame is None:
                centered_since = None
                continue
            if self._loading:
                break
            if self._lock:
                return {"turns": turns, **self._lock_result(before)}
            link = self._link
            if source is not None and source != (frame.shape[:2], link):
                break
            if aiming and not link:
                raise ValueError("Use aim first, then choose pixels on the new Star Link image")
            if not link and not (task._map_hud(frame) or party_and_minimap_visible(frame)):
                break
            source = frame.shape[:2], link
            now = task.active_time()
            if patch is None:
                px, py = self._pixel_position(frame, x, y, image_size)
                ax, ay = self._pixel_position(frame, *track, image_size) if track is not None else (px, py)
                offset_x, offset_y = px - ax, py - ay
                # Sample the model's image, not whatever is under its old coordinates
                # after a long inference. Never replace this patch with intermediate HUD.
                patch = AimPatch(reference if reference is not None else frame, ax, ay)
                if approach:
                    target = _AimTarget(
                        patch,
                        (offset_x, offset_y),
                        AimPatch(reference, px, py) if track is not None else None,
                    )
                aspect = frame.shape[1] / frame.shape[0] * 9 / 16
                gain_x, gain_y = (1.76 * aspect, 0.99) if link else (0.88 * aspect, 0.5)
            tracker = target if target is not None else patch
            found = patch.origin if not turns and reference is None else tracker.locate(frame, panning=turns > 0)
            if found is None:
                centered_since = None
                if missing_since is None:
                    missing_since = now
                if now - missing_since >= 0.65:
                    return {"status": "target_lost", "turns": turns, "inputs_sent": 0}
                continue
            missing_since = None
            px, py = found[0] + offset_x, found[1] + offset_y
            rx, ry = px - 480, py - 270
            near = max(abs(rx), abs(ry))
            if near <= 8:
                if not aiming:
                    return {"status": "aligned", "turns": turns}
                if approach:
                    return {"turns": turns, **self._approach(target, move_ms)}
                # Keep tracking a moving body while waiting for the ring.
                if centered_since is None:
                    centered_since = now
                if now - centered_since >= 0.65:
                    return {"status": "no_ring", "turns": turns, "inputs_sent": 0}
                continue
            centered_since = None
            if now < next_turn or turns >= 6:
                continue
            if previous_turn:
                old_x, old_y, dx, dy = previous_turn
                gain_x = _turn_gain(gain_x, dx, old_x - px)
                gain_y = _turn_gain(gain_y, dy, old_y - py)
            dx = max(-1100, min(1100, round(rx * gain_x)))
            dy = max(-350, min(350, round(ry * gain_y)))
            self.check()
            task._route_turn(dx, dy)
            previous_turn = px, py, dx, dy
            turns += 1
            next_turn = task.active_time() + 0.32
        else:
            return {"status": "unconfirmed", "turns": turns, "inputs_sent": 0}
        return {"status": "source_changed", "turns": turns, "inputs_sent": 0}

    def _lock_result(self, before):
        sent = self._shots - before
        return {"status": "fired" if sent else "locked", "inputs_sent": sent}

    def observe(self):
        return self._snapshot(attach=False)[0]

    def show_image(self, image):
        """Attach a Python-generated crop or diagnostic overlay to this tool result (up to 4 per call)."""
        _, encoded = preview(image, crop=True)
        self.previews = [*self.previews[-(MAX_SHOW_IMAGES - 1) :], encoded]

    def _remember(self, view):
        self.last_view = (view.frame.shape[:2], view.link) if view else None
        self.last_image = hunt_view(view.frame) if view else None

    def _render(self, frame, view, *, keep=False, attach=True, guides=False):
        self._remember(view)
        if keep:
            self.keep_screenshot(frame)
        state: dict = view.description() if view else {"field_hud": False}
        state["auto_inputs_total"] = self._shots
        state["frame_size"] = frame.shape[1::-1]
        if not attach:
            return state, None
        if guides and view is not None:
            state["guides"] = "x,y in image_size"
        state["image_size"], payload = preview(
            app_config["screenshot_processor"](frame.copy()), guides="guides" in state
        )
        return state, payload

    def _snapshot(self, *, keep=False, attach=True, time_out=3.0, guides=False):
        for frame in self._frames(time_out=time_out, need_focus=False):
            if frame is None or self._loading:
                continue
            return self._render(frame, self._observe(frame), keep=keep, attach=attach, guides=guides)
        raise TimeoutError

    def _action_snapshot(self, result):
        if result.get("inputs_sent"):
            return self._after_throw()
        return self._snapshot(guides=result.get("status") in ("target_lost", "unconfirmed", "no_ring"))

    def _after_throw(self):
        """Return the next decision frame instead of handing off the launch animation."""
        panel_since = None
        for frame in self._frames(time_out=4, raise_if_time_out=False, need_focus=False):
            if frame is None or self._loading:
                panel_since = None
                continue
            view = self._observe(frame)
            now = self.task.active_time()
            if view is None:
                # A transition can briefly hide both HUDs. Never dismiss or
                # interpret a panel here: the agent must inspect the image.
                if panel_since is None:
                    panel_since = now
                if now - panel_since >= 0.45:
                    return self._render(frame, None)
            else:
                panel_since = None
                if view.ring or (not view.link and capture_notice_visible(frame)):
                    return self._render(frame, view)
        return self._snapshot()

    @staticmethod
    def _validate_options(action, options):
        if action in ("throw", "burst") or {"auto_throw", "burst_ms"} & options.keys():
            raise ValueError("Star Link fires automatically on every lock. Use aim, aim_at or look.")
        if "move_ms" in options and action != "approach_and_catch":
            raise ValueError("move_ms requires approach_and_catch")

    def play(self, action, **options):
        self._validate_options(action, options)
        if "frames" in options:
            result, images = self._sequence(action, **options)
            self.previews = [*self.previews, *images][-MAX_SHOW_IMAGES:]
            return result
        if action in ("turn_to", "aim_at", "approach_and_catch"):
            return self._pixel_action(action, **options)
        if action == "switch":
            return self._switch(**options)
        if action == "look":
            _, view = self._look(options.get("ms", 400))
        elif action == "dismiss":
            _, view = self._dismiss(keep=options.get("keep") is True)
        else:
            view = self.act({**options, "action": action})
        self._remember(view)
        return view.description() if view else {"field_hud": False}

    def act(self, choice):
        action = choice["action"]
        if action == "look":
            _, view = self._look(choice.get("ms", 400))
            if view is None:
                raise TimeoutError
            return view
        if action == "face":
            return self._face(choice["bearing"])
        if action in ("aim", "exit", "land", "mount"):
            return self._toggle(action)
        if action == "move":
            self._move(choice.get("keys"), choice.get("ms", 300))
        elif action == "turn":
            view = self._fresh()
            if view.ring:
                return view
            self.check()
            dx, dy = choice.get("dx", 0), choice.get("dy", 0)
            self._validate_turn(dx, dy)
            self.task._route_turn(dx, dy)
        else:
            raise ValueError("Agent declined or returned invalid action")
        return self._fresh(0.22)

    @staticmethod
    def _validate_turn(dx, dy):
        if type(dx) is not int or type(dy) is not int or abs(dx) > 1100 or abs(dy) > 350:
            raise ValueError("Invalid turn")

    @staticmethod
    def _validate_move(keys, ms, mounted):
        if (
            not isinstance(keys, list)
            or not 1 <= len(keys) <= 4
            or type(ms) is not int
            or not 60 <= ms <= 3000
            or not set(keys) <= {"w", "a", "s", "d", "ctrl", "space", "shift"}
            or len(set(keys)) != len(keys)
            or any(set(pair) <= set(keys) for pair in (("a", "d"), ("s", "w"), ("ctrl", "space")))
            or ("ctrl" in keys and mounted is not True)
        ):
            raise ValueError("Invalid movement")

    def _approach(self, target, ms):
        """Only forward motion depends on tracking. Any live lock takes priority."""
        task = self.task
        before = self._shots
        end = None
        with self._movement() as held:
            for frame in self._frames(time_out=ms / 1000 + 1, raise_if_time_out=False):
                if self._lock:
                    return self._lock_result(before)
                if frame is None or not self._link or self.last_view != (frame.shape[:2], True):
                    return {"status": "source_changed", "inputs_sent": 0}
                if not target.near_reticle(frame):
                    return {"status": "target_lost", "inputs_sent": 0}
                now = task.active_time()
                if end is None:
                    end = now + ms / 1000
                if now >= end:
                    held.set()
                    if now >= end + 0.22:
                        return {"status": "no_ring", "inputs_sent": 0}
                else:
                    held.set("w", max_hold=end - now)
        return {"status": "unconfirmed", "inputs_sent": 0}

    def _move(self, keys, ms, *, sample=None):
        view = self._fresh()
        self.check()
        self._validate_move(keys, ms, view.mounted)
        if view.ring:
            return False
        if sample is not None:
            sample(view.frame)
        duration = ms / 1000
        task = self.task
        with self._movement() as held:
            end = task.active_time() + duration
            held.set(*keys, max_hold=duration)
            for frame in self._frames(time_out=duration, raise_if_time_out=False):
                if frame is None or self._loading:
                    return False
                if self._lock:
                    return False
                link = self._link
                if link != view.link or not (link or task._map_hud(frame) or party_and_minimap_visible(frame)):
                    return False
                if sample is not None:
                    sample(frame)
                remaining = end - task.active_time()
                if remaining <= 0:
                    break
                held.set(*keys, max_hold=remaining)
        return True

    def _sequence(self, action, *, frames, ms=None, keys=None):
        """Sample the existing look/move loop. Encode only after releasing movement keys."""
        if action not in ("look", "move") or type(frames) is not int or not 2 <= frames <= MAX_SHOW_IMAGES:
            raise ValueError("Use frames=2..4 only with look or move")
        if ms is None:
            ms = 400 if action == "look" else 300
        if type(ms) is not int or not 60 <= ms <= 3000:
            raise ValueError("Expected 60..3000 ms for a sequence")
        times = []
        history = []
        interval = ms / 1000 / (frames - 1)

        def sample(frame):
            now = self.task.active_time()
            if times and (len(times) >= frames - 1 or now - times[0] < len(times) * interval):
                return
            times.append(now)
            # Capture backends can reuse the same buffer for the next frame.
            history.append(frame.copy())

        # If observation times out after moving, never keep the previous aim reference.
        self._remember(None)
        result = {}
        if action == "move":
            before = self._shots
            result["movement_interrupted"] = not self._move(keys, ms, sample=sample)
            if self._shots != before:
                result["result"] = self._lock_result(before)
                result["now"], latest = self._after_throw()
            else:
                result["now"], latest = self._render(*self._look(220))
        else:
            result["now"], latest = self._render(*self._look(ms, sample=sample))
        times.append(self.task.active_time())
        result["frame_times_ms"] = [round((t - times[0]) * 1000) for t in times]
        images = [preview(app_config["screenshot_processor"](old), max_edge=960)[1] for old in history]
        return result, [*images, latest]

    def _dispatch(self, request):
        tool = request["tool"]
        self.check(need_focus=tool == "play" and request.get("action") != "look")
        if tool == "get_skill":
            return {"text": self.skill}
        if tool == "reference_icons":
            original = request.get("original") is True
            label = "Transparent originals" if original else "Enlarged previews on a dark background"
            return {
                "text": f"{label} show {REFERENCE_ORDER}, in that order. "
                "Use original=true or Python's icon_paths for the originals.",
                "images": [reference_icon(path, original=original) for path in ICON_PATHS.values()],
            }
        if tool == "list_tasks":
            return {"text": json.dumps(list(self.python.list_tasks()))}
        if tool in ("run_code", "run_file"):
            try:
                if tool == "run_file":
                    output = self.python.run_file(request["path"])
                else:
                    output = self.python.run_code(request["source"])
                return {"text": output, "images": list(self.previews)}
            finally:
                self.previews.clear()
        if tool == "report_capture":
            report = request.get("report")
            if not isinstance(report, str) or not report.strip():
                raise ValueError("Provide your capture report")
            # The agent is the sole judge. Neither OCR nor HUD state can veto its report.
            self.report = report.strip()
            return {"text": self.report}
        if tool == "screenshot":
            state, image = self._snapshot(keep=request.get("keep") is True)
            return {
                "text": json.dumps({"now": state}, ensure_ascii=False),
                "images": [image],
            }
        if tool == "play":
            options = {k: v for k, v in request.items() if k != "tool"}
            action = options.get("action")
            self._validate_options(action, options)
            if "frames" in options:
                sequence, images = self._sequence(**options)
                return {"text": json.dumps(sequence, ensure_ascii=False), "images": images}
            if action in ("switch", "turn_to", "aim_at", "approach_and_catch"):
                result = self.play(**options)
                state, image = self._action_snapshot(result)
                return {
                    "text": json.dumps({"result": result, "now": state}, ensure_ascii=False),
                    "images": [image],
                }
            if action == "look":
                frame, view = self._look(options.get("ms", 400))
            elif action == "dismiss":
                frame, view = self._dismiss(keep=options.get("keep") is True)
            else:
                view = self.act(options)
                frame = view.frame
            state, image = self._render(frame, view, guides=action == "aim")
            return {
                "text": json.dumps({"now": state}, ensure_ascii=False),
                "images": [image],
            }
        return None

    def _call(self, request):
        try:
            result = self._dispatch(request)
        except (TaskDisabledException, FinishedException, InputReleaseError, FocusRecoveryFailed, EncounterSkipped):
            raise
        except Exception as exc:
            self.check(need_focus=False)
            images = []
            if request.get("tool") == "play":
                with suppress(Exception):
                    _, image = self._snapshot(time_out=0.6)
                    if image is not None:
                        images = [image]
            result = {"text": f"{type(exc).__name__}: {exc}", "is_error": True, "images": images}
        self.check(need_focus=False)
        if result is None:
            raise ValueError("Unknown agent tool")
        return result

    def _serve(self, io):
        for path in sorted((io.directory / "calls").glob("*.request")):
            self.check(need_focus=False)
            if path.is_symlink() or path.stat().st_size > 2_000_000:
                raise ValueError("Invalid tool message")
            request = json.loads(path.read_bytes())
            path.unlink()
            result = self._call(request)
            if self.report:
                return
            data = path.with_suffix(".out")
            data.write_text(json.dumps(result), encoding="utf8")
            data.replace(path.with_suffix(".reply"))

    def _request(self, pool, io, fn, *args):
        self.check(need_focus=False)
        done = Event()
        future = pool.submit(fn, *args)
        future.add_done_callback(lambda _: done.set())
        for _ in self._frames(time_out=self.remaining_seconds(), need_focus=False):
            self._serve(io)
            if self.report:
                return None
            if done.wait(0.06):
                return future.result()
        raise TimeoutError

    def run(self, config):
        self.check()
        workspace = SHINY_AGENT_DIR.resolve()
        for name in ("scripts", "memory", "tests"):
            (workspace / name).mkdir(parents=True, exist_ok=True)
        self.skill = (
            SKILL
            + "\n\n## Current encounter\n"
            + f"- Project directory `{Path.cwd()}`\n"
            + f"- Persistent workspace `{workspace}`\n"
            + f"- Queue member type `{self.task.queue_context.member.kind}`\n"
        )
        self.python = PythonTools(self, workspace)
        try:
            with (
                ThreadPoolExecutor(max_workers=1) as pool,
                launch(config, arguments(config), deadline=self.deadline, skill=self.skill) as io,
            ):
                try:
                    session = Session(io, config)
                    self._request(pool, io, session.initialize)
                    prompt = self.skill
                    images = []
                    if session.images is True:
                        # Use a fresh post-handoff frame, never the route's pre-map trigger.
                        with suppress(TimeoutError):
                            state, image = self._snapshot(time_out=1, guides=True)
                            prompt += f"\nImages 1 and 2 show {REFERENCE_ORDER}, in that order. "
                            prompt += "Only image 3 is the live game frame.\n" + json.dumps(state, ensure_ascii=False)
                            images = [reference_icon(path, original=False) for path in ICON_PATHS.values()]
                            images.append(image)
                    for _ in self.task.loop(time_out=self.remaining_seconds(), yield_frame=False):
                        reply = self._request(pool, io, session.prompt, prompt, images)
                        if self.report:
                            break
                        # Headless CLIs can restrict workspace MCP. Their ordinary
                        # replies can request exactly the same live tools.
                        try:
                            request = json.loads(reply)
                        except ValueError:
                            summary = " ".join(str(reply).split())[:300]
                            if summary:
                                self.task.logger.info(f"Shiny agent ended without capture: {summary}")
                            return False
                        if not isinstance(request, dict) or "tool" not in request:
                            return False
                        result = self._call(request)
                        if self.report:
                            break
                        prompt = result["text"]
                        images = result.get("images", [])
                except Exception:
                    tail = getattr(io, "stderr_tail", lambda: "")()
                    if tail:
                        self.task.logger.warning(f"Shiny agent stderr: {tail}")
                    raise
        finally:
            self.python.close()
            del self.python
            self.release()
        return bool(self.report)


def catch_shiny(task, config):
    """Called only after the scheduler's movement/combat contexts have unwound."""
    scheduler = task.scheduler
    try:
        task.scheduler = None
        task.log_info(task.tr("发现闪光奇波，外部 AI Agent 正在接管。"))
        encounter = Encounter(task)
        with (
            task.queue_context.agent_control(encounter.deadline, on_frame=encounter.on_frame),
            restrict_inputs(STAR_LINK_INPUTS),
        ):
            if not encounter.run(config):
                return False
        task.queue_context.progress()
        task.log_info(
            task.tr("外部 AI Agent 报告已捕获特殊奇波，继续执行超级队列。{report}").format(report=encounter.report),
            notify=True,
            images=encounter.notification_frame,
        )
        return True
    except (TaskDisabledException, FinishedException, InputReleaseError, FocusRecoveryFailed, EncounterSkipped):
        raise
    except Exception as exc:
        detail = " ".join(str(exc).split())[:300]
        suffix = f": {detail}" if detail else ""
        task.logger.warning(f"Shiny agent unavailable ({type(exc).__name__}{suffix})")
    finally:
        task.scheduler = scheduler
    return False
