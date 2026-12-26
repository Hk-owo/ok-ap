"""Coordinate desktop and child-session starts and manage offline revisits on all backends."""

from __future__ import annotations

import ctypes
import os
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, wait
from contextlib import contextmanager, suppress
from datetime import datetime
from enum import Enum
from typing import Protocol, cast

import psutil
import pywintypes
import win32gui
import win32process
from ok import FinishedException, Logger, TaskDisabledException, og
from ok.child_session.protocol import AgentError
from ok.child_session.win_api import current_session_id, process_session_id
from ok.core import start_controller as framework
from ok.core.events import EventSignal, communicate
from ok.core.start_controller import StartController
from ok.util.process import execute, is_admin

from src.config import config as app_config
from src.core.game_process import PROCESS_START_GRACE, LaunchState, SessionGame
from src.interaction.child_session import (
    child_session_launch_arguments,
    device_uses_child_session,
    is_child_session_window,
)
from src.interaction.cloud_game import CloudCapture

logger = Logger.get_logger(__name__)

_PROCESS_TERMINATE = 0x0001
_CLOSE_CONFIRM_TIMEOUT = 10.0
_CLOUD_EXIT_WAIT_TIMEOUT = 5.0
_RELAUNCH_ENSURE_MAIN_MIN_TIMEOUT = 120.0
_CANCEL_POLL_INTERVAL = 0.1


class GameBackend(Enum):
    WINDOWS = "windows"
    CHILD_SESSION = "child_session"
    CLOUD = "cloud"
    UNSUPPORTED = "unsupported"


def _tr(task, message: str) -> str:
    tr = getattr(task, "tr", None)
    if callable(tr):
        with suppress(Exception):
            return str(tr(message))
    return message


def detect_backend(device_manager) -> GameBackend:
    """Identify which game runtime backend ``device_manager`` currently targets."""
    if device_manager is None:
        return GameBackend.UNSUPPORTED
    preferred = device_manager.get_preferred_device()
    capture = getattr(device_manager, "capture_method", None)
    if (
        getattr(device_manager, "cloud_selected", False) is True
        or (preferred is not None and preferred.get("device") == "browser")
        or isinstance(capture, CloudCapture)
    ):
        return GameBackend.CLOUD
    if device_uses_child_session(device_manager, preferred):
        return GameBackend.CHILD_SESSION
    if preferred is not None and preferred.get("device") == "windows":
        return GameBackend.WINDOWS
    return GameBackend.UNSUPPORTED


def _resolve_windows_exe(device_manager, device) -> str | None:
    hwnd_window = getattr(device_manager, "hwnd_window", None)
    candidates = [
        getattr(hwnd_window, "exe_full_path", None),
        device_manager.get_exe_path(device) if device is not None else None,
        (getattr(device_manager, "config", None) or {}).get("pc_full_path"),
    ]
    for path in candidates:
        if not isinstance(path, str) or not path:
            continue
        if "://" in path or os.path.exists(path):
            return path
    return None


def _sync_pc_full_path(device_manager, exe_path: str) -> None:
    if not exe_path or "://" in exe_path:
        return
    cfg = getattr(device_manager, "config", None)
    if cfg is not None and hasattr(cfg, "__setitem__"):
        with suppress(Exception):
            if cfg.get("pc_full_path") != exe_path:
                cfg["pc_full_path"] = exe_path


def _process_session_id(pid: int) -> int | None:
    try:
        sid = process_session_id(int(pid))
        return int(sid) if sid is not None else None
    except Exception:
        return None


def _matching_local_processes(exe_path: str, hwnd: int = 0, *, require_path: bool = False) -> list[psutil.Process]:
    """Find running processes for ``exe_path`` or ``hwnd`` inside the current Windows session only."""
    current_pid = os.getpid()
    parent_pid = os.getppid()
    current_session = current_session_id()
    target = os.path.normcase(os.path.abspath(exe_path)) if exe_path and "://" not in exe_path else ""
    found: dict[int, psutil.Process] = {}

    if hwnd:
        with suppress(pywintypes.error, psutil.Error, OSError):
            if win32gui.IsWindow(hwnd):
                _, pid = win32process.GetWindowThreadProcessId(hwnd)
                if pid and pid not in (current_pid, parent_pid) and _process_session_id(pid) == current_session:
                    found[pid] = psutil.Process(pid)

    if target:
        target_name = os.path.basename(target)
        for proc in psutil.process_iter(["pid", "name", "exe"]):
            try:
                pid = proc.info["pid"]
                if pid in (current_pid, parent_pid) or pid in found:
                    continue
                proc_exe = proc.info.get("exe")
                if proc_exe:
                    if os.path.normcase(os.path.abspath(proc_exe)) != target:
                        continue
                else:
                    # Elevated processes hide their exe path from non-elevated callers; match by
                    # image name so the caller can detect missing terminate permissions cleanly.
                    proc_name = (proc.info.get("name") or "").lower()
                    if require_path or not target_name or proc_name != target_name:
                        continue
                if _process_session_id(pid) == current_session:
                    found[pid] = proc
            except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
                continue

    return list(found.values())


def _stop_processes(procs: list[psutil.Process]) -> None:
    for proc in procs:
        with suppress(psutil.NoSuchProcess, psutil.AccessDenied, OSError):
            proc.kill()


def _can_terminate_pid(pid: int) -> bool:
    if is_admin():
        return True
    try:
        handle = ctypes.windll.kernel32.OpenProcess(_PROCESS_TERMINATE, False, int(pid))
    except Exception:
        return False
    if handle:
        ctypes.windll.kernel32.CloseHandle(handle)
        return True
    return not psutil.pid_exists(pid)


def _is_task_paused(task, executor) -> bool:
    blocked = getattr(executor, "blocked_by_pause", None)
    if callable(blocked):
        if blocked():
            return True
    elif getattr(executor, "paused", False):
        return True
    active = getattr(executor, "current_task", None) or task
    return bool(getattr(active, "paused", False))


def _is_aborted(task, executor) -> bool:
    exit_event = getattr(executor, "exit_event", None)
    if exit_event is not None and exit_event.is_set():
        return True
    job = getattr(executor, "current_job", None)
    if job is not None and getattr(job, "cancel_requested", False):
        return True
    current = getattr(executor, "current_task", None)
    active = current if current is not None else task
    return getattr(active, "_enabled", True) is False


def _raise_if_aborted(task, executor) -> None:
    exit_event = getattr(executor, "exit_event", None)
    if exit_event is not None and exit_event.is_set():
        raise FinishedException()
    check_enabled = getattr(executor, "check_enabled", None)
    if callable(check_enabled):
        try:
            check_enabled(check_pause=False)
        except TypeError:
            check_enabled()
    if _is_aborted(task, executor):
        raise TaskDisabledException()


def _wait_activity(executor, timeout: float) -> None:
    if timeout <= 0:
        return
    waiter = getattr(executor, "_wait_for_activity", None)
    if callable(waiter):
        waiter(timeout)
    else:
        time.sleep(timeout)


def _clear_executor_frames(executor) -> None:
    reset_scene = getattr(executor, "reset_scene", None)
    if callable(reset_scene):
        with suppress(Exception):
            reset_scene(check_enabled=False)
    with suppress(Exception):
        executor._frame = None
        executor._last_frame = None


def _release_interaction(device_manager, *, clear: bool) -> None:
    interaction = getattr(device_manager, "interaction", None)
    if interaction is None:
        return
    release_inputs = getattr(interaction, "release_inputs", None)
    if callable(release_inputs):
        with suppress(Exception):
            release_inputs()
    on_destroy = getattr(interaction, "on_destroy", None)
    if callable(on_destroy):
        with suppress(Exception):
            on_destroy()
    if clear:
        device_manager.interaction = None


def _refresh_device_sync(device_manager) -> None:
    device_manager.do_refresh(True)
    preferred = device_manager.get_preferred_device()
    needs_start = (preferred is None and bool(getattr(device_manager, "device_dict", None))) or (
        preferred is not None
        and preferred.get("device") == "windows"
        and (
            getattr(device_manager, "hwnd_window", None) is None
            or getattr(device_manager, "capture_method", None) is None
        )
    )
    if needs_start:
        with suppress(Exception):
            device_manager.do_start(notify=False)


def _close_cloud(task, dm) -> bool:
    if not callable(getattr(dm, "ensure_cloud_connected", None)):
        task.log_warning(_tr(task, "当前运行环境不支持重新连接云游戏，保持游戏运行等待。"))
        return False
    browser_exe_fn = getattr(dm, "_browser_executable", None)
    if callable(browser_exe_fn):
        browser_exe = browser_exe_fn()
        if isinstance(browser_exe, str) and browser_exe and not os.path.isfile(browser_exe):
            task.log_warning(_tr(task, "云游戏浏览器路径不存在，保持游戏运行等待。"))
            return False

    browser_pid = 0
    session = getattr(dm, "_session", None)
    hwnd = getattr(session, "hwnd", 0) if session is not None else 0
    if hwnd:
        with suppress(pywintypes.error, OSError):
            if win32gui.IsWindow(hwnd):
                _, browser_pid = win32process.GetWindowThreadProcessId(hwnd)

    _clear_executor_frames(task.executor)
    dm.stop_hwnd()

    if browser_pid:
        with suppress(psutil.NoSuchProcess, psutil.AccessDenied, OSError):
            proc = psutil.Process(browser_pid)
            psutil.wait_procs([proc], timeout=_CLOUD_EXIT_WAIT_TIMEOUT)

    capture = getattr(dm, "capture_method", None)
    if getattr(dm, "_session", None) is not None or (capture is not None and capture.connected()):
        task.log_warning(_tr(task, "未能确认云游戏窗口已关闭，保持运行等待。"))
        return False
    return True


def _close_child_session(task, dm, preferred) -> bool:
    exe_path = _resolve_windows_exe(dm, preferred)
    if not exe_path:
        task.log_warning(_tr(task, "未找到游戏程序路径，无法在回访时重新启动，保持游戏运行等待。"))
        return False
    window = getattr(dm, "hwnd_window", None)
    ping = dm.child_session_client().try_call("ping")
    session = ping.get("session") if ping else None
    if (
        session is None
        or window is None
        or not is_child_session_window(window)
        or window.info(refresh=True).get("session") != session
    ):
        task.log_warning(_tr(task, "子会话代理未连接，保持游戏运行等待。"))
        return False

    _sync_pc_full_path(dm, exe_path)
    _release_interaction(dm, clear=False)
    _clear_executor_frames(task.executor)
    lifecycle = lifecycle_for(dm)
    # Pin retries to the original session. An empty window_info means the agent was lost.
    stopped = lifecycle.stop_child(session)
    deadline = time.monotonic() + _CLOSE_CONFIRM_TIMEOUT
    retried = False
    confirmed = False
    while time.monotonic() < deadline:
        _raise_if_aborted(task, task.executor)
        if dm.hwnd_window is not window or detect_backend(dm) is not GameBackend.CHILD_SESSION:
            break
        info = window.info(refresh=True)
        if info.get("session") != session:
            break
        if stopped and info.get("exists") is False:
            confirmed = True
            break
        if not retried and deadline - time.monotonic() <= _CLOSE_CONFIRM_TIMEOUT - 3.0:
            retried = True
            stopped = lifecycle.stop_child(session)
        _wait_activity(task.executor, 0.25)

    _refresh_device_sync(dm)
    if not confirmed:
        task.log_warning(_tr(task, "未能确认子会话内的游戏已关闭，保持运行等待。"))
        return False
    return True


def _close_windows(task, dm, preferred) -> bool:
    exe_path = _resolve_windows_exe(dm, preferred)
    if not exe_path:
        task.log_warning(_tr(task, "未找到游戏程序路径，无法在回访时重新启动，保持游戏运行等待。"))
        return False

    hwnd_window = getattr(dm, "hwnd_window", None)
    hwnd = getattr(hwnd_window, "hwnd", 0) if hwnd_window is not None else 0
    procs = _matching_local_processes(exe_path, hwnd=hwnd)
    if procs and not all(_can_terminate_pid(proc.pid) for proc in procs):
        task.log_warning(_tr(task, "当前权限不足以关闭游戏，请以管理员权限运行后再开启此选项。"))
        return False

    _sync_pc_full_path(dm, exe_path)
    _release_interaction(dm, clear=True)
    _clear_executor_frames(task.executor)

    # Tear down capture and HwndWindow before killing the game so HwndWindow's
    # background thread cannot treat our planned shutdown as an unexpected game exit
    # (which would trigger "Exit App when Game Exits" or error notifications).
    capture = getattr(dm, "capture_method", None)
    dm.capture_method = None
    if capture is not None:
        with suppress(Exception):
            capture.close()

    if hwnd_window is not None:
        dm.hwnd_window = None
        with suppress(Exception):
            hwnd_window.stop()
        with suppress(Exception):
            communicate.overlay_source_changed.emit()  # ty: ignore[missing-attribute]

    cfg = getattr(dm, "config", None)
    if cfg is not None and hasattr(cfg, "__setitem__"):
        with suppress(Exception):
            cfg["selected_hwnd"] = 0

    _stop_processes(procs)

    deadline = time.monotonic() + _CLOSE_CONFIRM_TIMEOUT
    while time.monotonic() < deadline:
        _raise_if_aborted(task, task.executor)
        remaining = _matching_local_processes(exe_path)
        if not remaining:
            break
        _, alive = psutil.wait_procs(remaining, timeout=0.25)
        if not alive:
            break

    still_running = _matching_local_processes(exe_path)
    _refresh_device_sync(dm)
    if still_running:
        task.log_warning(_tr(task, "未能确认游戏进程已退出，保持运行等待。"))
        return False
    return True


def close_game(task) -> GameBackend | None:
    """Close the current game cleanly if the active backend can relaunch it later."""
    dm = getattr(task.executor, "device_manager", None)
    backend = detect_backend(dm)
    if dm is None or backend is GameBackend.UNSUPPORTED:
        return None
    preferred = dm.get_preferred_device()
    if backend is GameBackend.CLOUD:
        return backend if _close_cloud(task, dm) else None
    if backend is GameBackend.CHILD_SESSION:
        return backend if _close_child_session(task, dm, preferred) else None
    closed = lifecycle_for(dm).local.close(lambda: _close_windows(task, dm, preferred))
    return backend if closed else None


def wait_until_wake(task, wake_at: float, *, should_wake: Callable[[], bool] | None = None) -> None:
    """Wait until ``wake_at`` without requiring a live game capture or interaction backend."""
    executor = task.executor
    while True:
        _raise_if_aborted(task, executor)
        if _is_task_paused(task, executor):
            _wait_activity(executor, 0.2)
            continue
        if should_wake is not None and should_wake():
            return
        remaining = wake_at - time.time()
        if remaining <= 0:
            return
        _wait_activity(executor, min(remaining, 1.0))


def _resolve_start_controller(task, executor) -> StartController:
    for owner in (getattr(og, "app", None), getattr(task, "_app", None)):
        controller = getattr(owner, "start_controller", None)
        if controller is not None:
            return controller
    controller = StartController(app_config, executor.exit_event)
    min_size = (app_config.get("supported_resolution") or {}).get("min_size")
    if min_size is not None:
        controller.STARTED_WINDOW_MIN_SIZE = min_size
    return controller


class _StartupEvents(Protocol):
    starting_emulator: EventSignal
    restart_admin: EventSignal
    child_session_connect: EventSignal


def _startup_events() -> _StartupEvents:
    return cast(_StartupEvents, framework.communicate)


def _cancelled(controller) -> bool:
    return controller.exit_event.is_set() or controller._cancelled()


def _fail(controller, message: str) -> bool:
    _startup_events().starting_emulator.emit(True, controller.tr(message), 0)
    return False


_NO_PATH = "Game path does not exist, Please open game manually!"
_START_FAILED = "Start game failed, please start game first"


class GameLifecycle:
    """One coordinator per device manager. Only the owner touches the controller's login gate."""

    def __init__(self, dm):
        self.dm = dm
        self.local = SessionGame(current_session_id())
        self._lock = threading.Lock()
        self._flight: Future[tuple[bool, bool]] | None = None
        self._backend: GameBackend | None = None
        self._offline_owner: int | None = None
        self._child_session: int | None = None
        self._auto_session: int | None = None
        self._auto_until = 0.0

    @property
    def offline(self):
        return self._offline_owner is not None

    @contextmanager
    def offline_wait(self):
        # Reserve the device before closing. Only the wake-up on this thread may start it.
        with self._lock:
            reserved = not self.offline and self._flight is None
            if reserved:
                self._offline_owner = threading.get_ident()
                self._auto_session = None
        try:
            yield reserved
        finally:
            if reserved:
                with self._lock:
                    self._offline_owner = None

    def start(self, controller, *, initial_refresh_done=False, revisit=False) -> tuple[bool, bool]:
        """Return (ready, launched by this start). Concurrent callers share failures too."""
        backend = detect_backend(self.dm)
        if backend not in (GameBackend.WINDOWS, GameBackend.CHILD_SESSION):
            return _fail(controller, _START_FAILED), False
        with self._lock:
            flight = self._flight
            blocked = (self.offline and self._offline_owner != threading.get_ident()) or (
                flight is not None and self._backend != backend
            )
            owner = flight is None
            if not blocked and flight is None:
                self._flight = flight = Future()
                self._backend = backend
        if blocked or flight is None:
            return _fail(controller, _START_FAILED), False
        if not owner:
            while not _cancelled(controller):
                if flight.done():
                    return flight.result()
                wait([flight], timeout=_CANCEL_POLL_INTERVAL)
            return False, False
        try:
            result = self._start(controller, backend, initial_refresh_done, revisit)
            flight.set_result(result)
            return result
        except BaseException as exc:
            flight.set_exception(exc)
            raise
        finally:
            with self._lock:
                self._flight = self._backend = None

    def _start(self, controller, backend, initial_refresh_done, revisit):
        if not self._can_continue(controller, backend):
            return False, False
        child = backend is GameBackend.CHILD_SESSION
        if child:
            state, wait_window = self._start_child(controller)
        else:
            device = self.dm.get_preferred_device()
            if not device or device.get("device") != "windows":
                return _fail(controller, _START_FAILED), False
            wait_window = not device.get("connected")
            state = self._start_local(controller, device, revisit) if wait_window else LaunchState.RUNNING
        if state is LaunchState.FAILED:
            return False, False
        launched = state is LaunchState.STARTED
        logger.info(f"game startup {backend.value}: {state.name}")
        if wait_window and not controller._wait_until_started_window_stable():
            return False, launched
        if not self._can_continue(controller, backend, check_session=child):
            return False, launched

        previous = getattr(controller, "_wait_login_page_after_ready", False)
        allow_main = getattr(controller, "_wait_allow_main", False)
        controller._wait_login_page_after_ready = launched or state is LaunchState.PENDING
        controller._wait_allow_main = state is LaunchState.PENDING
        try:
            if not controller._wait_until_device_ready(refresh_first=wait_window or not initial_refresh_done):
                return False, launched
        finally:
            controller._wait_login_page_after_ready = previous
            controller._wait_allow_main = allow_main
        if not self._can_continue(controller, backend, check_session=child):
            return False, launched
        if child:
            window = self.dm.hwnd_window
            if is_child_session_window(window) and not window.bring_to_front():
                logger.warning("could not bring the game window in front in the child session")
        else:
            controller.resize_to_requested_size()
        if _cancelled(controller):
            return False, launched
        _startup_events().starting_emulator.emit(True, None, 0)
        return True, launched

    def _can_continue(self, controller, backend, *, check_session=False):
        if _cancelled(controller):
            return False
        if detect_backend(self.dm) != backend:
            return _fail(controller, _START_FAILED)
        if check_session:
            window = self.dm.hwnd_window
            if not is_child_session_window(window) or window.info().get("session") != self._child_session:
                return _fail(controller, _START_FAILED)
        return True

    def _start_local(self, controller, device, revisit):
        window = getattr(self.dm, "hwnd_window", None)
        if window is not None and not is_child_session_window(window) and getattr(window, "exists", False) is True:
            return LaunchState.RUNNING
        path = _resolve_windows_exe(self.dm, device) if revisit else self.dm.get_exe_path(device)
        names = app_config["windows"]["exe"]

        def launch():
            if not self._can_continue(controller, GameBackend.WINDOWS):
                return False
            if not revisit and not framework.is_admin():
                _fail(
                    controller, "PC version requires admin privileges, Please restart this app with admin privileges!"
                )
                _startup_events().restart_admin.emit()
                return False
            if not path:
                return _fail(controller, _NO_PATH)
            args = controller._launch_arguments(device)
            if not self._can_continue(controller, GameBackend.WINDOWS):
                return False
            logger.info(f"starting game {path} {args or ''}")
            if not execute(path, arguments=args, start_method=controller.start_method):
                return _fail(controller, _START_FAILED)
            return True

        return self.local.ensure_started(names, path, launch)

    def _start_child(self, controller):
        client = self.dm.child_session_client()
        ping = client.try_call("ping")
        if ping is None:
            _startup_events().child_session_connect.emit()
            _startup_events().starting_emulator.emit(False, None, int(controller.start_timeout))
            if client.wait_until_reachable(controller.start_timeout, controller.exit_event, controller._cancelled):
                ping = client.try_call("ping")
            if ping is None:
                if not _cancelled(controller):
                    _fail(controller, "Child session is not ready. Open the Child Session tab and connect.")
                return LaunchState.FAILED, False
        self.dm.do_refresh(True)
        if not self._can_continue(controller, GameBackend.CHILD_SESSION):
            return LaunchState.FAILED, False
        window = self.dm.hwnd_window
        session = ping.get("session")
        info = window.info(refresh=True) if is_child_session_window(window) else {}
        if session is None or info.get("session") != session:
            _fail(controller, _START_FAILED)
            return LaunchState.FAILED, False
        self._child_session = session
        if self._auto_session == session and time.monotonic() < self._auto_until:
            return LaunchState.PENDING, True
        if info.get("exists"):
            return LaunchState.RUNNING, False
        device = self.dm.get_preferred_device()
        path = self.dm.get_exe_path(device) if device and device.get("device") == "windows" else None
        if not path:
            _fail(controller, _NO_PATH)
            return LaunchState.FAILED, False
        args = controller._launch_arguments(device)
        if not self._can_continue(controller, GameBackend.CHILD_SESSION, check_session=True):
            return LaunchState.FAILED, False
        try:
            state = self._launch_child(client, session, path, args)
        except AgentError as exc:
            logger.error(f"child session launch failed: {exc}")
            state = LaunchState.FAILED
        if state is LaunchState.FAILED:
            _fail(controller, _START_FAILED)
        return state, True

    @staticmethod
    def _launch_child(client, session, path, args):
        reply = client.call("launch", session=session, path=path, args=args or "", cwd=os.path.dirname(path))
        if not reply or not reply.get("ok"):
            return LaunchState.FAILED
        if reply.get("already_running"):
            return LaunchState.RUNNING
        if reply.get("pending"):
            return LaunchState.PENDING
        return LaunchState.STARTED

    def stop_window(self, window):
        """Handle framework Exit After Task without terminating the same EXE in another session."""
        if is_child_session_window(window):
            session = window.info().get("session")
            if session is None:
                logger.warning("cannot stop game without a child session id")
                return
            self.stop_child(session)
        elif path := getattr(window, "exe_full_path", None):
            self.local.close(lambda: _stop_processes(_matching_local_processes(path, require_path=True)))

    def stop_child(self, session: int) -> bool:
        with self._lock:
            self._auto_session = None
            reply = self.dm.child_session_client().try_call("kill_game", session=session)
            return bool(reply and reply.get("ok") and not reply.get("running"))

    def auto_start_child(self, session, window_spec, config, current):
        """The tab only dispatches. A later task still needs its own window and login checks."""
        with self._lock:
            if self.offline or self._flight is not None or not current():
                return
            device = self.dm.get_preferred_device()
            path = self.dm.get_exe_path(device) if device and device.get("device") == "windows" else None
            path = path or self.dm.config.get("pc_full_path")
            if not path or not os.path.isfile(path):
                logger.info(f"child session {session}: no game path configured")
                return
            client = self.dm.child_session_client()
            if not client.try_call("configure", session=session, window=window_spec) or not current():
                return
            args = child_session_launch_arguments(config, include_dx11=True)
            state = self._launch_child(client, session, path, args)
            logger.info(f"child session {session} auto-launch: {state.name}")
            if state in (LaunchState.STARTED, LaunchState.PENDING):
                self._auto_session = session
                self._auto_until = time.monotonic() + PROCESS_START_GRACE


def lifecycle_for(dm) -> GameLifecycle:
    """The tab, framework and revisit task can enter on different threads."""
    state = vars(dm)
    if "_game_lifecycle" not in state:
        state.setdefault("_game_lifecycle", GameLifecycle(dm))
    return state["_game_lifecycle"]


def relaunch_game(task, backend: GameBackend) -> None:
    """Relaunch the game for ``backend``, wait for the login screen, and return to page_main."""
    executor = task.executor
    dm = getattr(executor, "device_manager", None)
    if dm is None:
        raise RuntimeError(_tr(task, "设备管理器不可用，无法重新启动游戏。"))

    while _is_task_paused(task, executor):
        _raise_if_aborted(task, executor)
        _wait_activity(executor, 0.2)
    _raise_if_aborted(task, executor)

    controller = _resolve_start_controller(task, executor)
    stop_watch = threading.Event()
    previous_starting = getattr(controller, "starting", False)
    controller._cancel_requested.clear()
    controller.starting = True

    def _watch_cancel() -> None:
        while not stop_watch.wait(_CANCEL_POLL_INTERVAL):
            if _is_aborted(task, executor):
                controller._cancel_requested.set()
                return

    watcher = threading.Thread(target=_watch_cancel, name="RelaunchCancelWatch", daemon=True)
    watcher.start()
    try:
        _refresh_device_sync(dm)
        if detect_backend(dm) != backend:
            raise RuntimeError(_tr(task, "重新启动游戏失败，请检查游戏窗口后重试。"))
        if backend is GameBackend.CLOUD:
            started = bool(controller.start_device(initial_refresh_done=True))
        else:
            started, _ = lifecycle_for(dm).start(controller, initial_refresh_done=True, revisit=True)
    finally:
        stop_watch.set()
        watcher.join(timeout=1.0)
        controller.starting = previous_starting

    _raise_if_aborted(task, executor)
    if not started:
        raise RuntimeError(_tr(task, "重新启动游戏失败，请检查游戏窗口后重试。"))

    # Base DeviceManager.set_preferred_device posts do_start asynchronously; make sure
    # capture and interaction are bound synchronously before entering ensure_main().
    if backend is GameBackend.WINDOWS and (
        getattr(dm, "capture_method", None) is None or not dm.capture_method.connected()
    ):
        _refresh_device_sync(dm)

    interaction = getattr(executor, "interaction", None)
    if interaction is not None:
        on_run = getattr(interaction, "on_run", None)
        if callable(on_run):
            on_run()

    _clear_executor_frames(executor)
    task._logged_in = False
    timeout = max(float(getattr(task, "start_ensure_main_timeout", 90.0)), _RELAUNCH_ENSURE_MAIN_MIN_TIMEOUT)
    task.ensure_main(time_out=timeout)


def wait_with_game_closed(
    task,
    wake_at: float,
    *,
    should_wake: Callable[[], bool] | None = None,
    should_relaunch: Callable[[], bool] | None = None,
    on_closed: Callable[[float], None] | None = None,
    on_relaunching: Callable[[], None] | None = None,
) -> bool | None:
    """Close the game, wait until ``wake_at``, and relaunch into the main screen.

    Returns:
        - ``False`` if closing the game was skipped or failed (caller should keep normal wait).
        - ``None`` if woken early and ``should_relaunch()`` returned ``False`` (no relaunch done).
        - ``True`` if the game was closed, waited, relaunched, and returned to ``page_main``.
    """
    dm = task.executor.device_manager
    if dm is None:
        return False
    with lifecycle_for(dm).offline_wait() as reserved:
        if not reserved:
            return False
        backend = close_game(task)
        if backend is None:
            return False

        stamp = datetime.fromtimestamp(wake_at).strftime("%m-%d %H:%M:%S")
        task.log_info(_tr(task, "已关闭游戏等待回访，预计 {time} 重新启动。").format(time=stamp))
        if on_closed is not None:
            on_closed(wake_at)

        wait_until_wake(task, wake_at, should_wake=should_wake)
        _raise_if_aborted(task, task.executor)

        if should_relaunch is not None and not should_relaunch():
            return None

        task.log_info(_tr(task, "回访时间已到，正在重新启动游戏…"))
        if on_relaunching is not None:
            on_relaunching()
        relaunch_game(task, backend)
    task.log_info(_tr(task, "游戏已重新启动并回到主界面，继续执行回访。"))
    return True
