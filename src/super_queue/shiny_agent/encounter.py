"""Serve a single autonomous agent on the live queue executor until it reports a special catch."""

import json
import math
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from itertools import chain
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
from src.image.kibo_hunt import AimPatch, capture_notice_visible, draw_shiny_badges, special_kibo_badges
from src.image.route_navigation import minimap_heading
from src.interaction.key import InputReleaseError, allow_inputs, restrict_inputs
from src.patrol.progress import marker_bearing
from src.route.navigation import RouteKeys, _drive_control_state, party_and_minimap_visible
from src.super_queue.shiny_agent.images import preview, preview_scale, reference_icon
from src.super_queue.shiny_agent.process import AgentConfig, launch
from src.super_queue.shiny_agent.protocol import Session, arguments
from src.super_queue.shiny_agent.python_tools import PythonTools
from src.super_queue.shiny_agent.skill import ICON_PATHS, SKILL

ENCOUNTER_SECONDS = 30 * 60
MAX_SHOW_IMAGES = 4
STAR_LINK_INPUTS = frozenset({"w", "a", "s", "d", "ctrl", "space", "shift", "t", "g", "esc", "enter"})


class EncounterSkipped(RuntimeError):
    """The user requested skipping this queue member while the agent was active."""


def _markers(badges):
    return {
        "map": [
            {"position": b.right_ear(), "bearing": round(marker_bearing(*b.right_ear())) % 360}
            for b in badges
            if b.minimap
        ],
        "field": [b.right_ear() for b in badges if not b.minimap],
    }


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
    badges: tuple
    link: bool
    mounted: bool | None
    ring: GlowDetection | None
    camera: float | None

    def description(self):
        return {
            **_markers(self.badges),
            "link": self.link,
            "mounted": self.mounted,
            "ring": self.ring.color if self.ring else None,
            "camera": self.camera,
            "capture_notice": not self.link and capture_notice_visible(self.frame),
        }


class Encounter:
    def __init__(self, task, badges=()):
        self.task = task
        self.trigger = _markers(badges)
        self.device = task.executor.interaction
        self.previews: list[tuple[str, str]] = []
        self.deadline = monotonic() + ENCOUNTER_SECONDS
        self.report = ""
        self.notification_frame = None
        self.detector = None
        self.scale = None
        self.last_view = None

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

    def _observe(self, frame):
        task = self.task
        if frame is None or task.is_loading_screen(frame):
            return None
        link = bool(task.find_one(FeatureList.star_link_icon, frame=frame))
        if not link and not (task._map_hud(frame) or party_and_minimap_visible(frame)):
            return None
        ring = self._ring(frame) if link else None
        # The minimap is hidden in Star Link mode; never emit minimap badges or camera cones from card/scenery UI.
        badges = tuple(b for b in special_kibo_badges(frame) if not (link and b.minimap))
        return View(
            frame,
            badges,
            link,
            task._riding(frame),
            ring if ring and ring.box is not None else None,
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
        for frame in self.task.loop(time_out=3):
            self.check()
            if self.task.active_time() >= ready and (view := self._observe(frame)):
                return view
        raise TimeoutError

    def _look(self, ms=400):
        if type(ms) is not int or not 0 <= ms <= 3000:
            raise ValueError("Invalid wait duration")
        ready = self.task.active_time() + ms / 1000
        for frame in self.task.loop(time_out=ms / 1000 + 3):
            self.check(need_focus=False)
            if frame is None or self.task.is_loading_screen(frame):
                continue
            if self.task.active_time() >= ready:
                return frame, self._observe(frame)
        raise TimeoutError

    def _dismiss(self):
        """Safely close a non-field popup. Never permits left-click on field or Star Link HUD."""
        task = self.task
        ctx = vars(task).get("queue_context")
        tried_esc = False
        next_input = 0.0
        for frame in task.loop(time_out=4, raise_if_time_out=False):
            self.check()
            if frame is None or task.is_loading_screen(frame):
                continue
            view = self._observe(frame)
            if view is not None:
                return frame, view
            if task.active_time() < next_input:
                continue
            self.check()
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
        for frame in task.loop(time_out=5):
            self.check()
            view = self._observe(frame)
            if view is None:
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
                    return view
                key = "g"
            if key != last_key or task.active_time() >= next_press:
                self.check()
                task.send_key(key, down_time=0.07)
                last_key = key
                next_press = task.active_time() + 1.2
        raise TimeoutError

    def _face(self, bearing):
        if type(bearing) is not int or not 0 <= bearing < 360:
            raise ValueError("Invalid bearing")
        task = self.task
        next_turn = 0.0
        for frame in task.loop(time_out=4, raise_if_time_out=False):
            self.check()
            if frame is None or task.is_loading_screen(frame) or task.active_time() < next_turn:
                continue
            view = self._observe(frame)
            if view is None:
                continue
            if view.link:
                return view
            if view.camera is None:
                continue
            bearings = [marker_bearing(*b.right_ear()) for b in view.badges if b.minimap]
            candidates = [b for b in bearings if abs(math.remainder(b - bearing, 360)) <= 15]
            if len(candidates) != 1:
                return view
            error = math.remainder(candidates[0] - view.camera, 360)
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

    def _pixel_action(self, action, *, x=None, y=None, image_size=None, burst_ms=None, ms=None):
        """Correct residual error on new frames. Never carry pixels across the Star Link zoom."""
        shoot = action == "aim_at"
        if burst_ms is not None and ms is not None:
            raise ValueError("Use either burst_ms or ms")
        duration = burst_ms if burst_ms is not None else ms
        if duration is None:
            duration = 3000
        if type(duration) is not int or not 1 <= duration <= 3000:
            raise ValueError("Expected burst_ms between 1 and 3000")
        task = self.task
        patch = None
        turns = 0
        next_turn = 0.0
        source = self.last_view
        ring_was_clear = False
        for frame in task.loop(time_out=2.5, raise_if_time_out=False):
            self.check()
            if frame is None:
                continue
            if task.is_loading_screen(frame):
                break
            link = bool(task.find_one(FeatureList.star_link_icon, frame=frame))
            if source is not None and source != (frame.shape[:2], link):
                break
            if shoot and not link:
                raise ValueError("Use aim first, then choose pixels on the new Star Link image")
            if not link and not (task._map_hud(frame) or party_and_minimap_visible(frame)):
                break
            source = frame.shape[:2], link
            now = task.active_time()
            ring = self._ring(frame) if shoot else None
            can_throw = ring is not None and ring.box is not None
            # The new percentage and glow obscure the patch. Respond on this very frame,
            # but never fire at an unrelated ring already present before a large turn.
            acquired = can_throw and ring_was_clear and turns > 0
            ring_was_clear = not can_throw
            if acquired:
                # The reticle now provides the aiming point directly.
                px, py = 480, 270
            elif patch is None:
                px, py = self._pixel_position(frame, x, y, image_size)
            else:
                found = patch.locate(frame)
                if found is None:
                    if now >= next_turn + 0.25:
                        return {"status": "target_lost", "turns": turns, "inputs_sent": 0}
                    continue
                px, py = found
            rx, ry = px - 480, py - 270
            near = max(abs(rx), abs(ry))
            if shoot and (near <= 8 or (near <= 42 and can_throw)):
                result = self._throw(duration, first_frame=frame)
                return {"status": "fired" if result["inputs_sent"] else "no_ring", "turns": turns, **result}
            if not shoot and near <= 8:
                return {"status": "aligned", "turns": turns}
            if now < next_turn or turns >= 3:
                continue
            # Counts per 1080p pixel. Bound each correction like a manual turn.
            gain_x, gain_y = (1.6, 0.9) if link else (0.8, 0.45)
            dx = max(-1100, min(1100, round(rx * 2 * gain_x * frame.shape[1] / frame.shape[0] * 9 / 16)))
            dy = max(-350, min(350, round(ry * 2 * gain_y)))
            patch = AimPatch(frame, px, py)
            self.check()
            task._route_turn(dx, dy)
            turns += 1
            next_turn = task.active_time() + 0.32
        else:
            return {"status": "unconfirmed", "turns": turns, "inputs_sent": 0}
        return {"status": "source_changed", "turns": turns, "inputs_sent": 0}

    def _throw(self, ms=None, *, first_frame=None):
        """Track the current reticle locally, without a model round trip between cards."""
        if ms is not None and (type(ms) is not int or ms <= 0):
            raise ValueError("Expected a positive duration in milliseconds")
        task = self.task
        duration = 3 if ms is None else ms / 1000
        sent = 0
        next_click = 0.0
        frames = task.loop(time_out=min(duration, self.remaining_seconds()), raise_if_time_out=False)
        for frame in chain(() if first_frame is None else (first_frame,), frames):
            self.check()
            if frame is None:
                continue
            if task.is_loading_screen(frame) or not task.find_one(FeatureList.star_link_icon, frame=frame):
                break
            if task.active_time() < next_click:
                continue
            ring = self._ring(frame)
            if ring and ring.box is not None:
                self.check()
                # A field left-click attacks. Only permit it for the verified Star Link reticle.
                # Click without coordinates so locked-camera desktop and cloud streams do not jerk the aim.
                with restrict_inputs(frozenset({"mouse:left"})):
                    accepted = task.click(down_time=0.01, after_sleep=0)
                if accepted is not False:
                    sent += 1
                next_click = task.active_time() + 0.15
            if ms is None:
                break
        return {"inputs_sent": sent} if ms is not None else {"input_sent": bool(sent)}

    def observe(self):
        return self._snapshot(attach=False)[0]

    def show_image(self, image):
        """Attach a Python-generated crop or diagnostic overlay to this tool result (up to 4 per call)."""
        _, encoded = preview(image, crop=True)
        self.previews = [*self.previews[-(MAX_SHOW_IMAGES - 1) :], encoded]

    def _render(self, frame, view, *, keep=False, attach=True):
        self.last_view = (frame.shape[:2], view.link) if view else None
        if keep:
            self.keep_screenshot(frame)
        state = view.description() if view else {"field_hud": False}
        state["frame_size"] = frame.shape[1::-1]
        if not attach:
            return state, None
        image = draw_shiny_badges(frame, view.badges) if view else frame.copy()
        state["image_size"], payload = preview(app_config["screenshot_processor"](image))
        return state, payload

    def _snapshot(self, *, keep=False, attach=True, time_out=3.0):
        for frame in self.task.loop(time_out=time_out):
            self.check(need_focus=False)
            if frame is None or self.task.is_loading_screen(frame):
                continue
            return self._render(frame, self._observe(frame), keep=keep, attach=attach)
        raise TimeoutError

    def play(self, action, **options):
        if action in ("turn_to", "aim_at"):
            return self._pixel_action(action, **options)
        if action == "throw":
            return self._throw()
        if action == "burst":
            return self._throw(options.get("ms", 3000))
        if action == "look":
            _, view = self._look(options.get("ms", 400))
        elif action == "dismiss":
            _, view = self._dismiss()
        else:
            view = self.act({**options, "action": action})
        self.last_view = (view.frame.shape[:2], view.link) if view else None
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
        if action not in ("turn", "move"):
            raise ValueError("Agent declined or returned invalid action")
        view = self._fresh()
        self.check()
        if action == "turn":
            dx, dy = choice.get("dx", 0), choice.get("dy", 0)
            if type(dx) is not int or type(dy) is not int or abs(dx) > 1100 or abs(dy) > 350:
                raise ValueError("Invalid turn")
            self.task._route_turn(dx, dy)
        else:
            keys, ms = choice.get("keys"), choice.get("ms", 300)
            if (
                not isinstance(keys, list)
                or not 1 <= len(keys) <= 4
                or type(ms) is not int
                or not 60 <= ms <= 3000
                or not set(keys) <= {"w", "a", "s", "d", "ctrl", "space", "shift"}
                or len(set(keys)) != len(keys)
                or any(set(pair) <= set(keys) for pair in (("a", "d"), ("s", "w"), ("ctrl", "space")))
                or ("ctrl" in keys and view.mounted is not True)
            ):
                raise ValueError("Invalid movement")
            duration = ms / 1000
            task = self.task
            with RouteKeys(self.device, task._can_drive) as held:
                end = task.active_time() + duration
                held.set(*keys, max_hold=duration)
                for frame in task.loop(time_out=duration, raise_if_time_out=False):
                    self.check()
                    if frame is None or task.is_loading_screen(frame):
                        break
                    link = bool(task.find_one(FeatureList.star_link_icon, frame=frame))
                    if link != view.link or not (link or task._map_hud(frame) or party_and_minimap_visible(frame)):
                        break
                    remaining = end - task.active_time()
                    if remaining <= 0:
                        break
                    held.set(*keys, max_hold=remaining)
        return self._fresh(0.22)

    def _dispatch(self, request):
        tool = request["tool"]
        self.check(need_focus=tool == "play" and request.get("action") != "look")
        if tool == "get_skill":
            return {"text": self.skill}
        if tool == "reference_icons":
            original = request.get("original") is True
            label = "透明原图" if original else "深色底放大预览"
            return {
                "text": f"{label}，依次为 "
                + "、".join(ICON_PATHS)
                + "。用 original=true 或 Python 的 icon_paths 获取原图。",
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
            if action in ("throw", "burst", "turn_to", "aim_at"):
                result = self.play(**options)
                state, image = self._snapshot()
                return {
                    "text": json.dumps({"result": result, "now": state}, ensure_ascii=False),
                    "images": [image],
                }
            if action == "look":
                frame, view = self._look(options.get("ms", 400))
            elif action == "dismiss":
                frame, view = self._dismiss()
            else:
                view = self.act(options)
                frame = view.frame
            state, image = self._render(frame, view)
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
        for _ in self.task.loop(time_out=self.remaining_seconds(), yield_frame=False):
            self.check(need_focus=False)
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
            + "\n\n## 本次会话上下文\n"
            + f"- 项目目录：{Path.cwd()}\n"
            + f"- 持久工作区：{workspace}\n"
            + f"- 本次任务：{self.task.queue_context.member.kind}\n"
            + f"- trigger：{json.dumps(self.trigger)}"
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


def catch_shiny(task, config, badges=()):
    """Called only after the scheduler's movement/combat contexts have unwound."""
    scheduler = task.scheduler
    try:
        task.scheduler = None
        task.log_info(task.tr("发现闪光奇波，外部 AI Agent 正在接管。"))
        encounter = Encounter(task, badges)
        with task.queue_context.agent_control(encounter.deadline), restrict_inputs(STAR_LINK_INPUTS):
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
