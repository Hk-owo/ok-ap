from __future__ import annotations

import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

import win32gui
from ok.task.exceptions import HotkeyConfigException

from src.combat.combat_events import CombatEvent, InterruptKind
from src.combat.flash_response import FlashDefenseMonitor, FlashResponse
from src.image.combat_flash import read_combat_flash
from src.interaction.child_session import is_child_session_window
from src.interaction.mouse import InputFocusError

if TYPE_CHECKING:
    from src.combat.combat import Combat
    from src.combat.combat_policy import CombatPolicy

FLASH_SAMPLE_HZ = "闪光采样频率（Hz）"
FLASH_DEFENSE = "自动闪避与弹反"
FLASH_DODGE_ENABLED = "启用红光闪避"
FLASH_PARRY_ENABLED = "启用黄光弹反"
FLASH_DODGE_KEY = "红光闪避键"
FLASH_PARRY_KEY = "黄光弹反键"
FLASH_KEY_DEFAULTS = {FLASH_DODGE_KEY: "lshift", FLASH_PARRY_KEY: "mouse_right"}
MOUSE_BUTTONS = {"mouse_left": "left", "mouse_right": "right", "mouse_middle": "middle"}
DEFAULT_FLASH_SAMPLE_HZ = 60
MAX_FLASH_SAMPLE_HZ = 120


@dataclass(frozen=True)
class FlashDefenseSettings:
    enabled: bool = False
    dodge_enabled: bool = True
    parry_enabled: bool = True
    sample_hz: int = DEFAULT_FLASH_SAMPLE_HZ
    dodge_key: str = FLASH_KEY_DEFAULTS[FLASH_DODGE_KEY]
    parry_key: str = FLASH_KEY_DEFAULTS[FLASH_PARRY_KEY]


_provider_lock = threading.Lock()
_standalone_handoff_lock = threading.Lock()
_flash_settings_provider: Callable[[], FlashDefenseSettings] | None = None
_active_combat_defenses: dict[object, CombatPolicy | None] = {}


def register_flash_settings_provider(provider: Callable[[], FlashDefenseSettings] | None) -> None:
    """登记全局闪光防御配置提供方（由独立触发任务注册）。"""
    global _flash_settings_provider
    with _provider_lock:
        _flash_settings_provider = provider


def get_flash_defense_settings() -> FlashDefenseSettings:
    """读取当前闪光防御配置；未注册提供方时返回关闭状态的默认配置。"""
    with _provider_lock:
        provider = _flash_settings_provider
    if provider is None:
        return FlashDefenseSettings()
    return provider()


def is_combat_flash_defense_active() -> bool:
    """当前是否有战斗内 Combat 调度器或 CombatFlashDefense 正在接管闪光防御。"""
    with _provider_lock:
        return bool(_active_combat_defenses)


def get_active_flash_policy() -> CombatPolicy | None:
    with _provider_lock:
        return next((policy for policy in reversed(_active_combat_defenses.values()) if policy is not None), None)


@contextmanager
def suppress_standalone_flash_defense(policy: CombatPolicy | None = None):
    """在战斗调度器运行期间抑制独立后台闪避与弹反监控。"""
    token = object()
    with _standalone_handoff_lock, _provider_lock:
        _active_combat_defenses[token] = policy
    try:
        yield
    finally:
        with _provider_lock:
            del _active_combat_defenses[token]


class _BaseFlashDefense:
    """闪光防御共用取帧、前台校验与按键发送能力。"""

    def __init__(self, task, settings: FlashDefenseSettings) -> None:
        self.task = task
        self.settings = settings

    def _flash_key(self, color: str) -> str:
        option = FLASH_DODGE_KEY if color == "red" else FLASH_PARRY_KEY
        configured = self.settings.dodge_key if color == "red" else self.settings.parry_key
        key = configured.strip().lower() or FLASH_KEY_DEFAULTS[option]
        if key in MOUSE_BUTTONS:
            return key
        if key in ("mouse4", "mouse5", "xbutton1", "xbutton2"):
            raise HotkeyConfigException(key)
        return self.task.validate_key(key)

    def _is_game_foreground(self) -> bool:
        interaction = self.task.executor.interaction
        window = getattr(interaction, "hwnd_window", None)
        if window is not None and is_child_session_window(window):
            return bool(window.exists and window.is_foreground())
        foreground = win32gui.GetForegroundWindow()
        return bool(window and foreground and foreground in (window.hwnd, getattr(window, "top_hwnd", None)))

    def _is_executor_ready(self) -> bool:
        executor = self.task.executor
        if getattr(self.task, "paused", False) or getattr(executor, "paused", False):
            return False
        exit_event = getattr(executor, "exit_event", None)
        if exit_event is not None and exit_event.is_set():
            return False
        return self._is_game_foreground()

    def _capture_raw_frame(self):
        executor = self.task.executor
        can_capture = getattr(executor, "can_capture", None)
        method = getattr(executor, "method", None)
        if callable(can_capture) and can_capture() and method is not None:
            frame = method.get_frame(busy_wait=0)
            if frame is not None:
                return frame, True
        return getattr(executor, "_frame", None), False

    def _send_flash_key(self, key: str) -> bool:
        if "send_key" in self.task.__dict__:
            return self.task.send_key(key, down_time=0.08, after_sleep=0) is not False
        interaction = getattr(self.task.executor, "interaction", None)
        if interaction is not None and hasattr(interaction, "send_key_down") and hasattr(interaction, "send_key_up"):
            if interaction.send_key_down(key) is False:
                return False
            try:
                time.sleep(0.08)
            finally:
                interaction.send_key_up(key)
            return True
        return self.task.send_key(key, down_time=0.08, after_sleep=0) is not False

    def _send_flash_input(self, key: str) -> bool:
        try:
            if key in MOUSE_BUTTONS:
                return self.task.executor.interaction.click(key=MOUSE_BUTTONS[key], down_time=0.08) is not False
            return self._send_flash_key(key)
        except InputFocusError:
            return False


class CombatFlashDefense(_BaseFlashDefense):
    """用当前战斗宿主的截图和输入执行调度器选中的闪光防御。"""

    def __init__(self, combat: Combat, settings: FlashDefenseSettings) -> None:
        super().__init__(combat.task, settings)
        self.combat = combat
        self._follow_live_settings = False

    def _live_allowed(self) -> tuple[bool, bool]:
        if not self._follow_live_settings:
            return True, True
        self.settings = self.combat._flash_settings()
        policy = self.combat.state.policy
        dodge = (
            (self.settings.enabled and self.settings.dodge_enabled) if policy.auto_dodge is None else policy.auto_dodge
        )
        parry = (
            (self.settings.enabled and self.settings.parry_enabled) if policy.auto_parry is None else policy.auto_parry
        )
        return bool(dodge), bool(parry)

    def _capture_flash_frame(self, monitor: FlashDefenseMonitor | None = None):
        from src.combat.combat import CombatScene

        frame, captured = self._capture_raw_frame()
        if captured:
            if monitor is not None and (monitor.is_stopped or self.combat.flash_monitor is not monitor):
                return None
            executor = self.task.executor
            executor._frame = frame
            scene = getattr(executor, "scene", None)
            if isinstance(scene, CombatScene):
                scene.checked.discard(self.combat)
        return frame

    def _can_run_flash_monitor(self) -> bool:
        if not self.combat.state.active:
            return False
        dodge, parry = self._live_allowed()
        if not dodge and not parry:
            return False
        executor = self.task.executor
        if getattr(executor, "current_task", None) is self.task and not getattr(self.task, "enabled", True):
            return False
        if self.combat.is_interrupt_blocked(InterruptKind.FRAME_ACTION):
            return False
        return self._is_executor_ready()

    def _execute_flash_defense(self, color: str, *, monitor: FlashDefenseMonitor | None = None) -> bool:
        dodge, parry = self._live_allowed()
        if (color == "red" and not dodge) or (color == "yellow" and not parry):
            return False
        try:
            key = self._flash_key(color)
        except HotkeyConfigException as error:
            self.task.log_warning(str(error))
            return False
        with self.combat.input_lock:
            if monitor is not None and (monitor.is_stopped or self.combat.flash_monitor is not monitor):
                return False
            if not self._can_run_flash_monitor():
                return False
            dodge, parry = self._live_allowed()
            if (color == "red" and not dodge) or (color == "yellow" and not parry):
                return False
            source_index = self.combat.state.current_index
            if not self._send_flash_input(key):
                return False
            self.combat.on_flash_defense_sent()
            try:
                event_timestamp = (
                    self.combat.state.clock.now
                    if self.combat.state.policy.track_timers
                    else self.combat.task.active_time()
                )
                self.combat.state.events.emit(
                    CombatEvent(
                        name=f"combat.flash_{color}",
                        source_index=source_index,
                        timestamp=event_timestamp,
                        payload={"color": color, "key": key},
                    )
                )
                self.task.log_info(f"Combat flash: {color}, input: {key}")
            except Exception as exc:
                self.task.log_warning(f"Flash defense post-send logging error: {exc}")
        return True

    def _make_monitor(self) -> FlashDefenseMonitor:
        sample_hz = max(1, min(MAX_FLASH_SAMPLE_HZ, self.settings.sample_hz))
        monitor = FlashDefenseMonitor(
            FlashResponse(sample_hz),
            get_frame=lambda: self._capture_flash_frame(monitor),
            get_time=self.task.active_time,
            detect=read_combat_flash,
            on_flash=lambda color: self._execute_flash_defense(color, monitor=monitor),
            can_run=self._can_run_flash_monitor,
            on_error=lambda error: self.task.log_warning(f"Flash defense monitor error: {error}"),
        )
        return monitor

    @contextmanager
    def running(self, *, dodge: bool, parry: bool):
        monitor = self._make_monitor()
        monitor.set_mode(allow_red=dodge, allow_yellow=parry)
        self.combat.flash_monitor = monitor
        with suppress_standalone_flash_defense():
            try:
                monitor.start()
                yield
            finally:
                try:
                    monitor.stop()
                finally:
                    self.combat.flash_monitor = None


class StandaloneFlashDefense(_BaseFlashDefense):
    """未在战斗调度器接管时，由独立触发任务驱动的闪光防御。"""

    def __init__(self, task, settings: FlashDefenseSettings | Callable[[], FlashDefenseSettings]) -> None:
        self._settings_getter: Callable[[], FlashDefenseSettings] = (
            (lambda: settings) if isinstance(settings, FlashDefenseSettings) else settings
        )
        super().__init__(task, self._settings_getter())
        self.monitor: FlashDefenseMonitor | None = None
        self._settings_sync_lock = threading.Lock()
        self._last_mode: tuple[bool, bool] | None = None
        self._last_hz: int | None = None

    def current_settings(self) -> FlashDefenseSettings:
        self.settings = self._settings_getter()
        return self.settings

    def _sync_monitor_settings(self) -> FlashDefenseSettings:
        with self._settings_sync_lock:
            settings = self.current_settings()
            monitor = self.monitor
            if monitor is not None:
                mode = (settings.dodge_enabled, settings.parry_enabled)
                hz = max(1, min(MAX_FLASH_SAMPLE_HZ, settings.sample_hz))
                if mode != self._last_mode or hz != self._last_hz:
                    monitor.update_settings(allow_red=mode[0], allow_yellow=mode[1], hz=hz)
                    self._last_mode = mode
                    self._last_hz = hz
            return settings

    def _capture_flash_frame(self, monitor: FlashDefenseMonitor | None = None):
        frame, captured = self._capture_raw_frame()
        if captured and monitor is not None and (monitor.is_stopped or self.monitor is not monitor):
            return None
        return frame

    def _can_run_flash_monitor(self) -> bool:
        if not getattr(self.task, "enabled", False):
            return False
        settings = self._sync_monitor_settings()
        if not settings.enabled or (not settings.dodge_enabled and not settings.parry_enabled):
            return False
        if is_combat_flash_defense_active():
            return False
        return self._is_executor_ready()

    def _execute_flash_defense(self, color: str, *, monitor: FlashDefenseMonitor | None = None) -> bool:
        with _standalone_handoff_lock:
            if monitor is not None and (monitor.is_stopped or self.monitor is not monitor):
                return False
            if not self._can_run_flash_monitor():
                return False
            settings = self.settings
            if (color == "red" and not settings.dodge_enabled) or (color == "yellow" and not settings.parry_enabled):
                return False
            try:
                key = self._flash_key(color)
            except HotkeyConfigException as error:
                self.task.log_warning(str(error))
                return False
            if not self._send_flash_input(key):
                return False
        self.task.log_info(f"Standalone flash: {color}, input: {key}")
        return True

    def make_monitor(self) -> FlashDefenseMonitor:
        settings = self.current_settings()
        sample_hz = max(1, min(MAX_FLASH_SAMPLE_HZ, settings.sample_hz))
        monitor = FlashDefenseMonitor(
            FlashResponse(sample_hz),
            get_frame=lambda: self._capture_flash_frame(monitor),
            get_time=self.task.active_time,
            detect=read_combat_flash,
            on_flash=lambda color: self._execute_flash_defense(color, monitor=monitor),
            can_run=self._can_run_flash_monitor,
            on_error=lambda error: self.task.log_warning(f"Flash defense monitor error: {error}"),
        )
        with self._settings_sync_lock:
            monitor.update_settings(allow_red=settings.dodge_enabled, allow_yellow=settings.parry_enabled)
            self.monitor = monitor
            self._last_mode = (settings.dodge_enabled, settings.parry_enabled)
            self._last_hz = sample_hz
        return monitor
