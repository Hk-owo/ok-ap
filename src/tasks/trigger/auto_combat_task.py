import time
from types import MappingProxyType

import win32gui
from ok import TriggerTask
from ok.task.exceptions import HotkeyConfigException

from src.combat import Combat, CombatEvent, CombatScene, InterruptKind
from src.combat.flash_response import FlashDefenseMonitor, FlashResponse, FlashSignal
from src.core.base_game_task import BaseGameTask
from src.icons import Icons
from src.image.combat_flash import read_combat_flash
from src.image.kibo_hunt import has_kibo_target_lock

FLASH_SAMPLE_HZ = "闪光采样频率（Hz）"
FLASH_DEFENSE = "自动闪避与弹反"
FLASH_DODGE_KEY = "红光闪避键"
FLASH_PARRY_KEY = "黄光弹反键"
FLASH_KEY_DEFAULTS = {FLASH_DODGE_KEY: "lshift", FLASH_PARRY_KEY: "mouse_right"}
MOUSE_BUTTONS = {"mouse_left": "left", "mouse_right": "right", "mouse_middle": "middle"}
DEFAULT_FLASH_SAMPLE_HZ = 60
MAX_FLASH_SAMPLE_HZ = 120


class AutoCombatTask(BaseGameTask, TriggerTask):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = self.tr("自动战斗")
        self.description = self.tr("检测到进入战斗时自动战斗。")
        self.icon = Icons.Trigger
        self.default_config[FLASH_SAMPLE_HZ] = DEFAULT_FLASH_SAMPLE_HZ
        self.config_type[FLASH_SAMPLE_HZ] = {"min": 1, "max": MAX_FLASH_SAMPLE_HZ, "step": 1}
        self.config_description[FLASH_SAMPLE_HZ] = self.tr(
            "闪光采样的目标帧率，实际帧率取决于游戏和截图方式。"
        )
        self.default_config.update({FLASH_DEFENSE: False, **FLASH_KEY_DEFAULTS})
        for key in FLASH_KEY_DEFAULTS:
            self.config_description[key] = self.tr(
                "游戏改键时填写对应键名。鼠标键用 mouse_left、mouse_right 或 mouse_middle。"
            )
        self._flash_response = None
        self._flash_monitor: FlashDefenseMonitor | None = None
        self.combat = Combat(self, interrupt_action=self._respond_to_flash, on_enter=self._lock_target_on_entry)

    def _lock_target_on_entry(self) -> None:
        if not has_kibo_target_lock(self.frame):
            self.combat.acquire_target()

    def flash_sample_hz(self):
        options = self.config or self.default_config
        return max(1, min(MAX_FLASH_SAMPLE_HZ, int(options.get(FLASH_SAMPLE_HZ, DEFAULT_FLASH_SAMPLE_HZ))))

    def _flash_key(self, option):
        options = self.config or self.default_config
        key = options.get(option, FLASH_KEY_DEFAULTS[option]).strip().lower() or FLASH_KEY_DEFAULTS[option]
        if key in MOUSE_BUTTONS:
            return key
        if key in ("mouse4", "mouse5", "xbutton1", "xbutton2"):
            raise HotkeyConfigException(key)
        return self.validate_key(key)

    def _is_game_foreground(self) -> bool:
        interaction = self.executor.interaction
        window = getattr(interaction, "hwnd_window", None)
        foreground = win32gui.GetForegroundWindow()
        return bool(window and foreground and foreground in (window.hwnd, window.top_hwnd))

    def send_flash_signal(self, signal: FlashSignal) -> bool:
        return self.combat.send_flash_signal(signal)

    def _capture_flash_frame(self, monitor: FlashDefenseMonitor | None = None):
        executor = self.executor
        can_capture = getattr(executor, "can_capture", None)
        method = getattr(executor, "method", None)
        if callable(can_capture) and can_capture() and method is not None:
            frame = method.get_frame(busy_wait=0)
            if frame is not None:
                if monitor is not None and (monitor.is_stopped or self._flash_monitor is not monitor):
                    return None
                executor._frame = frame
                scene = getattr(executor, "scene", None)
                if isinstance(scene, CombatScene):
                    scene.checked.discard(self.combat)
                return frame
        return getattr(executor, "_frame", None)

    def _can_run_flash_monitor(self) -> bool:
        if not self.combat.state.active:
            return False
        executor = self.executor
        if getattr(executor, "current_task", None) is self and not getattr(self, "enabled", True):
            return False
        if getattr(self, "paused", False) or getattr(executor, "paused", False):
            return False
        exit_event = getattr(executor, "exit_event", None)
        if exit_event is not None and exit_event.is_set():
            return False
        current = self.combat.get_current_char()
        if current is not None and current.is_interrupt_blocked(InterruptKind.FRAME_ACTION):
            return False
        return self._is_game_foreground()

    def _send_flash_key(self, key: str) -> bool:
        if "send_key" in self.__dict__:
            return self.send_key(key, down_time=0.08, after_sleep=0) is not False
        interaction = getattr(self.executor, "interaction", None)
        if interaction is not None and hasattr(interaction, "send_key_down") and hasattr(interaction, "send_key_up"):
            if interaction.send_key_down(key) is False:
                return False
            try:
                time.sleep(0.08)
            finally:
                interaction.send_key_up(key)
            return True
        return self.send_key(key, down_time=0.08, after_sleep=0) is not False

    def _execute_flash_defense(self, color: str, *, monitor: FlashDefenseMonitor | None = None) -> bool:
        try:
            key = self._flash_key(FLASH_DODGE_KEY if color == "red" else FLASH_PARRY_KEY)
        except HotkeyConfigException as error:
            self.log_warning(str(error))
            return False
        with self.combat.input_lock:
            if monitor is not None and (monitor.is_stopped or self._flash_monitor is not monitor):
                return False
            if not self._can_run_flash_monitor():
                return False
            source_index = self.combat.state.current_index
            if key in MOUSE_BUTTONS:
                sent = self.click(key=MOUSE_BUTTONS[key], down_time=0.08, after_sleep=0) is not False
            else:
                sent = self._send_flash_key(key)
            if not sent:
                return False
            try:
                self.combat.state.events.emit(
                    CombatEvent(
                        name=f"combat.flash_{color}",
                        source_index=source_index,
                        timestamp=self.combat.state.clock.now,
                        payload=MappingProxyType({"color": color, "key": key}),
                    )
                )
                self.log_info(f"Combat flash: {color}, input: {key}")
            except Exception as exc:
                self.log_warning(f"Flash defense post-send logging error: {exc}")
        return True

    def _respond_to_flash(self):
        if self._flash_monitor is not None and self._flash_monitor.is_running:
            return False
        if self._flash_response is None or not self._is_game_foreground():
            return False
        color = self._flash_response.observe(self.frame, self.active_time(), read_combat_flash)
        if color is None:
            return False
        if not self._execute_flash_defense(color):
            self._flash_response.reset_confirmation()
            return False
        return True

    def run(self):
        options = self.config or self.default_config
        if options.get(FLASH_DEFENSE, False):
            self._flash_response = FlashResponse(self.flash_sample_hz())
            monitor = FlashDefenseMonitor(
                self._flash_response,
                get_frame=lambda: self._capture_flash_frame(monitor),
                get_time=self.active_time,
                detect=read_combat_flash,
                on_flash=lambda color: self._execute_flash_defense(color, monitor=monitor),
                can_run=self._can_run_flash_monitor,
                on_error=lambda exc: self.log_warning(f"Flash defense monitor error: {exc}"),
            )
            self._flash_monitor = monitor
            self.combat.flash_monitor = monitor
            monitor.start()
        try:
            self.combat.combat_once(raise_if_not_found=False)
        finally:
            if self._flash_monitor is not None:
                self._flash_monitor.stop()
                self._flash_monitor = None
            self.combat.flash_monitor = None
            self._flash_response = None
