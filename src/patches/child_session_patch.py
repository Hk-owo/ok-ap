"""ok-script 3.0.36 child-session host integration patch.

Wires OK-AzurPromilia's enhanced child-session interaction and agent wrapper
into ok-script without modifying the locked framework package:
- Redirects ``ok.child_session.host.agent_script`` to ``src/interaction/child_session_agent.py``
- Replaces ``DeviceManager``'s ``ChildSessionInteraction`` with ``GameChildSessionInteraction``
  (including migrating an already-initialized ``og.device_manager``)
- Propagates child-session WGC QPC timestamps onto ``ChildSessionCaptureMethod.frame_timestamp``
- Syncs ``full_path`` reported by the child-session agent back to ``pc_full_path``
- Supports stopping the game inside the child session on ``DeviceManager.stop_hwnd``
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from functools import wraps
from threading import local
from typing import Protocol, cast

import numpy as np
from ok import Logger, og
from PySide6.QtCore import QCoreApplication, QThread

from src.core.game_lifecycle import lifecycle_for
from src.interaction import child_session_agent
from src.interaction.child_session import (
    ChildSessionLogonGuard,
    GameChildSessionInteraction,
    child_agent_info,
    is_child_session_window,
    recover_stale_logon_guard,
)

logger = Logger.get_logger(__name__)

_PATCH_INSTALLED = False


def child_session_agent_script() -> str:
    return os.path.realpath(child_session_agent.__file__)


class _PatchableHost(Protocol):
    agent_script: Callable[[], str]
    StartupAppsLogonGuard: type
    sign_out_child_session: Callable[..., bool]


class _PatchableChildSessionTab(Protocol):
    _on_login_complete: Callable[..., object]
    _apply_status: Callable[..., object]
    _on_disconnected: Callable[..., object]
    stop_session: Callable[..., object]


class _PatchableClient(Protocol):
    agent_info: Callable[..., object]
    frame: Callable[..., object]


class _PatchableChildCapture(Protocol):
    do_get_frame: Callable[..., object]
    get_frame: Callable[..., object]
    frame_timestamp: property


class _PatchableChildWindow(Protocol):
    info: Callable[..., dict]
    bring_to_front: Callable[..., bool]


class _PatchableDeviceManagerModule(Protocol):
    ChildSessionInteraction: type


class _PatchableDeviceManager(Protocol):
    stop_hwnd: Callable[..., object]
    _report_child_session_window: Callable[..., object]


def _in_gui_loop() -> bool:
    app = QCoreApplication.instance()
    return app is not None and QThread.currentThread() is app.thread() and app.thread().loopLevel() > 0


def _reset_child_connection(tab) -> None:
    """Do not wait for a running frame or window_info RPC on the Qt thread."""
    dm = tab.device_manager
    client = getattr(dm, "_child_session_client", None)
    window = getattr(dm, "hwnd_window", None)
    generation = tab._launch_generation
    if not is_child_session_window(window):
        window = None
    # Hide old snapshots and skip new GUI refreshes until both locks are released.
    # A superseded worker must only signal its own reset.
    reset_done = threading.Event()

    def reset():
        try:
            if window is not None:
                with window._lock:
                    if tab._launch_generation != generation:
                        return
                    window._info = {}
                    window._info_time = 0
            if client is not None:
                with client._lock:
                    if tab._launch_generation == generation:
                        client.close()
        finally:
            reset_done.set()

    threading.Thread(target=reset, name="ChildSessionReset", daemon=True).start()
    if window is not None:
        window._ap_reset_done = reset_done


def install_child_session_patch() -> None:
    global _PATCH_INSTALLED
    if _PATCH_INSTALLED:
        return

    from ok.child_session import host
    from ok.child_session.client import AgentClient
    from ok.device import DeviceManager as device_manager_module
    from ok.device.capture_methods.child_session import INFO_TTL, ChildSessionCaptureMethod, ChildSessionWindow
    from ok.device.DeviceManager import DeviceManager
    from ok.device.interaction_methods.child_session import ChildSessionInteraction as BaseChildSessionInteraction

    # 1. Launch our project wrapper script in child sessions & install enhanced logon guard.
    recover_stale_logon_guard()
    host_target = cast(_PatchableHost, host)
    host_target.agent_script = child_session_agent_script
    host_target.StartupAppsLogonGuard = ChildSessionLogonGuard
    original_sign_out = host.sign_out_child_session

    @wraps(original_sign_out)
    def sign_out_child_session(client=None):
        # WTS may already be gone. Its fallback must not queue behind a dying
        # connection's 15s read timeout before it can even check the Agent file.
        if not isinstance(client, AgentClient) or not _in_gui_loop():
            return original_sign_out(client)
        fallback = AgentClient(client.project_dir)
        try:
            return original_sign_out(fallback)
        finally:
            fallback.close()

    host_target.sign_out_child_session = sign_out_child_session

    try:
        from ok.ui.qt.child_session.child_session_tab import ChildSessionTab
    except Exception:
        ChildSessionTab = None
    if ChildSessionTab is not None:
        original_on_login_complete = ChildSessionTab._on_login_complete
        original_apply_status = ChildSessionTab._apply_status
        original_on_disconnected = ChildSessionTab._on_disconnected
        original_stop_session = ChildSessionTab.stop_session

        def _controller_starting():
            return getattr(getattr(og.app, "start_controller", None), "starting", False)

        def _launch_game_in_child_session(tab, session_id: int) -> None:
            window_spec = host.window_spec(tab.windows_config or {})
            lifecycle = lifecycle_for(tab.device_manager)
            generation = tab._launch_generation

            def current():
                # Only read Python state here. Qt view access stays on the GUI thread.
                return (
                    not tab._disposed
                    and not tab._stopping
                    and tab._launch_generation == generation
                    and tab._auto_launched_session == session_id
                    and not _controller_starting()
                )

            def _worker() -> None:
                try:
                    lifecycle.auto_start_child(session_id, window_spec, tab.app_config, current)
                except Exception as exc:
                    logger.warning(f"auto-launch game in child session {session_id} failed: {exc}")

            threading.Thread(
                target=_worker,
                name=f"ChildSessionAutoLaunch-{session_id}",
                daemon=True,
            ).start()

        @wraps(original_on_login_complete)
        def on_login_complete_with_guard(self):
            if self._disposed or self._stopping or not self.view.is_connected:
                return
            guard = getattr(self, "_startup_guard", None)
            notify = getattr(guard, "on_login_complete", None)
            if callable(notify):
                notify()
            return original_on_login_complete(self)

        @wraps(original_apply_status)
        def apply_status_with_auto_launch(self, status):
            result = original_apply_status(self, status)
            # 3.0.36 只把当前连接接受的响应写入 _status。重连前排队的旧响应不能启动游戏。
            if self._disposed or self._stopping or self._status is not status:
                return result
            info = status.get("agent") if isinstance(status, dict) else None
            session = status.get("session") if isinstance(status, dict) else None
            if (
                getattr(self.view, "is_connected", False)
                and getattr(self, "_agent_ready", False)
                and session is not None
                and isinstance(info, dict)
            ):
                if info.get("exists") or lifecycle_for(self.device_manager).offline:
                    self._auto_launched_session = session
                elif getattr(self, "_auto_launched_session", None) != session:
                    self._auto_launched_session = session
                    if _controller_starting():
                        logger.info(
                            f"child session {session} ready while StartController is starting; deferring launch"
                        )
                    else:
                        _launch_game_in_child_session(self, session)
            return result

        @wraps(original_on_disconnected)
        def on_disconnected_reset_auto_launch(self, reason):
            self._auto_launched_session = None
            result = original_on_disconnected(self, reason)
            _reset_child_connection(self)
            return result

        @wraps(original_stop_session)
        def stop_session_reset_auto_launch(self):
            generation = self._launch_generation
            result = original_stop_session(self)
            if self._stopping and self._launch_generation != generation:
                self._auto_launched_session = None
                _reset_child_connection(self)
            return result

        tab_target = cast(_PatchableChildSessionTab, ChildSessionTab)
        tab_target._on_login_complete = on_login_complete_with_guard
        tab_target._apply_status = apply_status_with_auto_launch
        tab_target._on_disconnected = on_disconnected_reset_auto_launch
        tab_target.stop_session = stop_session_reset_auto_launch

    # 2. All callers (including the tab's independent status poll) discover the same Agent.
    def agent_info(self):
        sock = self._sock
        info = child_agent_info(self.project_dir)
        # _connect holds this RLock. Direct callers such as flash defense must not
        # queue behind a frame RPC, or close a socket established in the meantime.
        if info is None and sock is not None and self._lock.acquire(blocking=False):
            try:
                if self._sock is sock:
                    self.close()
            finally:
                self._lock.release()
        return info

    cast(_PatchableClient, AgentClient).agent_info = agent_info

    # Preserve child-session WGC QPC timestamps across TCP frame fetches.
    original_client_frame = AgentClient.frame

    @wraps(original_client_frame)
    def client_frame_with_timestamp(self):
        reply, payload = self.request("frame")
        if not hasattr(self, "_frame_timestamps"):
            self._frame_timestamps = local()
        if not payload:
            self._frame_timestamps.value = None
            return None
        self._frame_timestamps.value = reply.get("ts")
        return np.frombuffer(payload, np.uint8).reshape(reply["h"], reply["w"], 3)

    original_capture_do_get_frame = ChildSessionCaptureMethod.do_get_frame
    original_capture_get_frame = ChildSessionCaptureMethod.get_frame

    @wraps(original_capture_do_get_frame)
    def capture_do_get_frame(self):
        frame = original_capture_do_get_frame(self)
        if not hasattr(self, "_capture_timestamps"):
            self._capture_timestamps = local()
        if frame is None:
            self._capture_timestamps.value = None
        else:
            client_ts = getattr(getattr(self.client, "_frame_timestamps", None), "value", None)
            self._capture_timestamps.value = client_ts
        return frame

    @wraps(original_capture_get_frame)
    def capture_get_frame(self, busy_wait=0):
        timestamps = getattr(self, "_capture_timestamps", None)
        if timestamps is not None:
            timestamps.value = None
        frame = original_capture_get_frame(self, busy_wait=busy_wait)
        if frame is None and hasattr(self, "_capture_timestamps"):
            self._capture_timestamps.value = None
        return frame

    def capture_frame_timestamp(self):
        return getattr(getattr(self, "_capture_timestamps", None), "value", None)

    cast(_PatchableClient, AgentClient).frame = client_frame_with_timestamp
    capture_target = cast(_PatchableChildCapture, ChildSessionCaptureMethod)
    capture_target.do_get_frame = capture_do_get_frame
    capture_target.get_frame = capture_get_frame
    capture_target.frame_timestamp = property(capture_frame_timestamp)

    # 2b. RunBar and other Qt status readers must not wait for either RPC lock.
    # Explicit refreshes (e.g. manual capture identity checks) stay synchronous.
    original_info = ChildSessionWindow.info

    def refresh_window(window):
        try:
            if not window.app_exit_event.is_set():
                original_info(window)
        finally:
            with window._lock:
                window._ap_refreshing = False

    @wraps(original_info)
    def window_info(self, refresh=False):
        if refresh or not _in_gui_loop():
            return original_info(self, refresh=refresh)
        reset_done = getattr(self, "_ap_reset_done", None)
        if reset_done is not None and not reset_done.is_set():
            return {}
        if not self._lock.acquire(blocking=False):
            return self._info
        try:
            if (
                time.monotonic() - self._info_time > INFO_TTL
                and not getattr(self, "_ap_refreshing", False)
                and not self.app_exit_event.is_set()
            ):
                self._ap_refreshing = True
                threading.Thread(
                    target=refresh_window, args=(self,), name="ChildSessionWindowInfo", daemon=True
                ).start()
            return self._info
        finally:
            self._lock.release()

    cast(_PatchableChildWindow, ChildSessionWindow).info = window_info

    # Invalidate the 1s window_info cache whenever bring_to_front succeeds.
    original_bring_to_front = ChildSessionWindow.bring_to_front

    @wraps(original_bring_to_front)
    def bring_to_front_refresh(self):
        ok = original_bring_to_front(self)
        if ok:
            with self._lock:
                self._info_time = 0
        return ok

    cast(_PatchableChildWindow, ChildSessionWindow).bring_to_front = bring_to_front_refresh

    # 3. Use GameChildSessionInteraction whenever DeviceManager selects ChildSession.
    cast(_PatchableDeviceManagerModule, device_manager_module).ChildSessionInteraction = GameChildSessionInteraction

    # 4. Extend DeviceManager.stop_hwnd and _report_child_session_window.
    original_stop_hwnd = DeviceManager.stop_hwnd
    original_report_window = DeviceManager._report_child_session_window

    @wraps(original_stop_hwnd)
    def stop_hwnd(self):
        lifecycle_for(self).stop_window(self.hwnd_window)

    @wraps(original_report_window)
    def report_child_session_window(self, pc_device):
        original_report_window(self, pc_device)
        if self._active_capture() != device_manager_module.CHILD_SESSION:
            return
        capture = self.capture_method
        if not isinstance(capture, ChildSessionCaptureMethod):
            return
        info = capture.hwnd_window.info()
        full_path = info.get("full_path") if isinstance(info, dict) else None
        if full_path:
            capture.hwnd_window.exe_full_path = full_path
            pc_device["full_path"] = full_path
            if full_path != self.config.get("pc_full_path"):
                self.config["pc_full_path"] = full_path

    dm_target = cast(_PatchableDeviceManager, DeviceManager)
    dm_target.stop_hwnd = stop_hwnd
    dm_target._report_child_session_window = report_child_session_window

    # 5. Migrate already-constructed DeviceManager if ChildSession was saved in devices.json.
    dm = getattr(og, "device_manager", None)
    if dm is not None:
        if getattr(dm, "win_interaction_class", None) is BaseChildSessionInteraction:
            dm.win_interaction_class = GameChildSessionInteraction
        interaction = getattr(dm, "interaction", None)
        if isinstance(interaction, BaseChildSessionInteraction) and not isinstance(
            interaction, GameChildSessionInteraction
        ):
            dm.interaction = GameChildSessionInteraction(
                interaction.capture,
                hwnd_window=getattr(interaction, "hwnd_window", None),
                client=getattr(interaction, "_client", None),
            )

    _PATCH_INSTALLED = True
    logger.info("child_session_patch installed")
