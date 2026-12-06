"""检测进入战斗后自动战斗，并按物理技能键强制启动/维持战斗状态。"""

from __future__ import annotations

import threading
import time
from types import MappingProxyType

import win32con
import win32gui
from ok import Handler, Logger, TriggerTask
from ok.task.exceptions import HotkeyConfigException
from pynput import keyboard

from src.combat import Combat, CombatEvent, CombatScene, InterruptKind
from src.combat.flash_response import FlashDefenseMonitor, FlashResponse, FlashSignal
from src.core.base_game_task import BaseGameTask
from src.icons import Icons
from src.image.combat_flash import read_combat_flash
from src.image.kibo_hunt import has_kibo_target_lock
from src.tasks.trigger.combat_disable_link import register_combat_task
from src.tasks.trigger.star_link_state import is_star_link_visible

logger = Logger.get_logger(__name__)

RED_THRESHOLD = "红条灵敏度 (%)"
BAR_FILL = "红条填充要求 (%)"
DETECT_TIMER = "启用倒计时检测"
FORCE_ON_KEY = "按 E/R 强制进入战斗"
EXIT_RED_THRESHOLD = "脱战红条灵敏度 (%)"
EXIT_BAR_FILL = "脱战红条填充要求 (%)"

# 各证据配置项缺省值：入战从严，脱战从宽。
_EVIDENCE_DEFAULTS = {RED_THRESHOLD: 100, BAR_FILL: 55, EXIT_RED_THRESHOLD: 70, EXIT_BAR_FILL: 55}

# 按下技能键后维持战斗判定的时长。技能演出常遮住 HUD，超过它仍无 HUD 才认为脱战。
FORCE_SECONDS = 3.0

# 物理按键：E / R。
SKILL_VKS = (ord("E"), ord("R"))
INJECTED = win32con.LLKHF_INJECTED | win32con.LLKHF_LOWER_IL_INJECTED
KEY_DOWN = (win32con.WM_KEYDOWN, win32con.WM_SYSKEYDOWN)
FORCE_POLL_INTERVAL = 0.05  # 秒：禁用态需要常驻泵消费按键，run() 此时不会执行


FLASH_SAMPLE_HZ = "闪光采样频率（Hz）"
FLASH_DEFENSE = "自动闪避与弹反"
FLASH_DODGE_KEY = "红光闪避键"
FLASH_PARRY_KEY = "黄光弹反键"
FLASH_KEY_DEFAULTS = {FLASH_DODGE_KEY: "lshift", FLASH_PARRY_KEY: "mouse_right"}
MOUSE_BUTTONS = {"mouse_left": "left", "mouse_right": "right", "mouse_middle": "middle"}
DEFAULT_FLASH_SAMPLE_HZ = 60
MAX_FLASH_SAMPLE_HZ = 120


class _SkillKeyListener:
    """监听物理 E/R 按下，通知任务强制进入战斗状态（必要时先启用任务）。不拦截按键。

    同时持有一个常驻 Handler 泵：任务禁用时 run() 不执行，靠它消费按键并以
    enable() 启动自动战斗；启用后 run()/Combat.poll_force_request 也会消费。
    """

    def __init__(self, task: AutoCombatTask):
        self.task = task
        self.listener = keyboard.Listener(win32_event_filter=self._filter)
        self._handler = Handler(task.executor.exit_event, name="auto-combat-force-key", daemon=True)
        self._closed = False

    def start(self) -> None:
        self.listener.start()
        self.listener.wait()
        self._handler.post(self._pump, delay=FORCE_POLL_INTERVAL)

    def stop(self) -> None:
        self._closed = True
        try:
            self.listener.stop()
        except Exception:
            logger.exception("停止自动战斗技能键监听失败")
        finally:
            # 不 join：_sync_listener 持锁调用 stop()，而泵线程可能在 enable() 里等这把锁。
            self._handler.stop()

    def _filter(self, msg: int, data) -> bool:
        """始终返回 False 让按键照常透传给游戏，只读取事件。"""
        try:
            if data.flags & INJECTED or msg not in KEY_DOWN or data.vkCode not in SKILL_VKS:
                return False
            if not self.task.can_force_combat():
                return False
            self.task.mark_skill_key()
        except Exception:
            logger.exception("处理自动战斗技能键失败")
        return False

    def _pump(self) -> None:
        """常驻泵：把挂起的按键请求交给任务线程侧逻辑处理。"""
        if self._closed:
            return
        try:
            self.task._consume_skill_key()
        except Exception:
            logger.exception("处理自动战斗强制按键失败")
        finally:
            if not self._closed:
                self._handler.post(self._pump, delay=FORCE_POLL_INTERVAL)


class AutoCombatTask(BaseGameTask, TriggerTask):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = self.tr("自动战斗")
        self.description = self.tr("检测到进入战斗时自动战斗。")
        self.icon = Icons.Trigger
        self.default_config.update({
            RED_THRESHOLD: 100,
            BAR_FILL: 55,
            DETECT_TIMER: True,
            FORCE_ON_KEY: True,
            EXIT_RED_THRESHOLD: 70,
            EXIT_BAR_FILL: 55,
        })
        self.config_description.update({
            RED_THRESHOLD: self.tr(
                "红条检测灵敏度百分比。数值越高，要求红色越纯，可减少场景红色特效造成的误触发；100 为原设定。"
            ),
            BAR_FILL: self.tr(
                "入战判定时血条色带需要横贯的比例百分比。数值越高，越能排除零散红色像素；55 为原设定。"
            ),
            DETECT_TIMER: self.tr(
                "关闭后不再通过战斗倒计时数字进入战斗，可减少倒计时残留画面导致的误触发。"
            ),
            FORCE_ON_KEY: self.tr(
                "按下 E/R 任一技能键时强制进入自动战斗：任务未启用会先自动启用，"
                "并在技能演出遮挡 HUD 期间保持战斗状态，避免因为看不清血条而过早退出战斗。"
            ),
            EXIT_RED_THRESHOLD: self.tr(
                "脱战判定时红条检测灵敏度。数值越低越宽松，血条更暗淡也算仍在战斗；70 为默认，调到 100 与入战同样严格。"
            ),
            EXIT_BAR_FILL: self.tr(
                "脱战判定时血条色带需要横贯的比例百分比。低于 55 可能把角色特效误判成血条，不建议调低；55 为默认。"
            ),
        })
        self.config_type.update({
            RED_THRESHOLD: {"min": 50, "max": 200, "step": 5},
            BAR_FILL: {"min": 10, "max": 100, "step": 1},
            EXIT_RED_THRESHOLD: {"min": 30, "max": 200, "step": 5},
            EXIT_BAR_FILL: {"min": 30, "max": 100, "step": 1},
        })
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
        self.combat = Combat(
            self,
            battle_visible=self._battle_evidence,
            keep_battle_visible=self._keep_evidence,
            interrupt_action=self._respond_to_flash,
            on_enter=self._lock_target_on_entry,
        )
        # 战斗中按下的 E/R 由此轮询消费，直接刷新当前这场战斗的强制窗口。
        self.combat.poll_force_request = self._consume_skill_key
        self.trigger_interval = 1
        self._lifecycle_lock = threading.Lock()
        self._listener: _SkillKeyListener | None = None
        self._destroyed = False
        # 键盘线程只置标志；强制窗口由任务线程消费，避免跨线程调用 active_time()。
        self._skill_key_lock = threading.Lock()
        self._skill_key_pressed = False
        # 长按 Shift 闪避期间抑制 E/R：战斗自己发的技能键不得把刚关掉的自动战斗拉回来。
        self._suppressed_by_sprint = False

    def mark_skill_key(self):
        """键盘监听线程调用：记录一次 E/R 按下，等待任务线程处理。"""
        with self._skill_key_lock:
            self._skill_key_pressed = True

    def set_sprint_suppression(self, suppressed: bool):
        """长按 Shift 开始/结束时调用：抑制或恢复 E/R 强制启动。"""
        self._suppressed_by_sprint = bool(suppressed)

    def _consume_skill_key(self):
        """任务线程调用：未启用时先启用自动战斗，再开强制战斗窗口。

        enable() 会触发 _sync_listener()，因此必须在释放 _skill_key_lock 后调用；
        且 enable() 本身不消费按键，无需担心重入时丢失标志。
        """
        with self._skill_key_lock:
            if not self._skill_key_pressed:
                return
            self._skill_key_pressed = False
        if self._suppressed_by_sprint:
            return  # Shift 闪避期间完全忽略 E/R，避免刚关闭就被战斗自己的技能键复活
        if not self.enabled and not self._destroyed and not self.executor.exit_event.is_set():
            self.enable()
        self.combat.request_combat(FORCE_SECONDS)

    def _battle_evidence(self):
        """入战证据：按入战阈值判断画面上是否出现战斗信号。"""
        return self._evidence(RED_THRESHOLD, BAR_FILL)

    def _keep_evidence(self):
        """脱战证据：按更宽松的脱战阈值判断血条是否仍存在。"""
        return self._evidence(EXIT_RED_THRESHOLD, EXIT_BAR_FILL)

    def _evidence(self, red_key: str, fill_key: str):
        from src.image.combat_hud import battle_visible

        config = self.config or self.default_config
        return battle_visible(
            self.frame,
            bar_threshold=max(0.0, min(1.0, config.get(fill_key, _EVIDENCE_DEFAULTS[fill_key]) / 100)),
            red_threshold=max(0.1, config.get(red_key, _EVIDENCE_DEFAULTS[red_key]) / 100),
            detect_timer=bool(config.get(DETECT_TIMER, True)),
        )

    def force_disable(self):
        """彻底关闭自动战斗：等效 UI 禁用，并清掉所有挂起/强制状态。

        供其他任务（如长按 Shift 连续闪避）联动调用。先清本项目自有的状态，
        再走框架 disable()，后者会让正在跑的 combat_once() 触发 TaskDisabledException
        并在 Combat 内 reset_combat_state()。

        同时置位 Shift 抑制：否则正在打的那场战斗自己发的 E/R 技能键，
        会在下一次取帧前把刚关闭的自动战斗重新 enable()。
        """
        self._suppressed_by_sprint = True
        with self._skill_key_lock:
            self._skill_key_pressed = False
        self.combat.clear_force_combat()
        self.disable()

    def force_on_key_enabled(self) -> bool:
        return bool((self.config or self.default_config).get(FORCE_ON_KEY, True))

    def can_force_combat(self) -> bool:
        """只要快捷键开关开启、未暂停且游戏窗口在前台就响应技能键。

        任务未启用时也响应：按 E/R 会由任务线程执行 enable() 强制启动自动战斗。
        """
        executor = self.executor
        window = getattr(executor.device_manager, "hwnd_window", None)
        hwnd = getattr(window, "hwnd", None)
        return bool(
            self.force_on_key_enabled()
            and not self._suppressed_by_sprint  # Shift 闪避期间不记录按键
            and not is_star_link_visible()  # 星结界面时 E 交给星结开关，避免同一次按键触发两套逻辑
            and not self._destroyed
            and not self.paused
            and not executor.paused
            and not executor.exit_event.is_set()
            and hwnd
            and win32gui.GetForegroundWindow() == hwnd
        )

    def _sync_listener(self) -> None:
        # 测试用的假 executor 可能给普通 threading.Event，无法绑定 Handler，
        # 此时跳过常驻监听（真实运行用的是 ok 的 ExitEvent）。
        exit_event = getattr(getattr(self, "executor", None), "exit_event", None)
        if exit_event is None or not hasattr(exit_event, "bind_stop"):
            return
        with self._lifecycle_lock:
            # 不把 self.enabled 当前提：任务禁用时同样要能收到 E/R 来强制启动。
            enabled = (
                self.force_on_key_enabled()
                and not self._destroyed
                and not exit_event.is_set()
            )
            if self._listener:
                if enabled and self._listener.listener.is_alive():
                    return
                try:
                    self._listener.stop()
                finally:
                    self._listener = None
            if enabled:
                listener = _SkillKeyListener(self)
                try:
                    listener.start()
                except Exception:
                    # 可选快捷键启动失败时降级为纯 HUD 检测，不能阻断核心自动战斗。
                    listener.stop()
                    logger.exception("自动战斗 E/R 监听启动失败，已降级为纯 HUD 检测")
                    self._listener = None
                else:
                    self._listener = listener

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
        self._sync_listener()
        self._consume_skill_key()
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

    def on_create(self):
        super().on_create()
        register_combat_task(self)
        self._sync_listener()

    def enable(self):
        super().enable()
        self._sync_listener()

    def disable(self):
        super().disable()
        self._sync_listener()

    def on_destroy(self):
        self._destroyed = True
        register_combat_task(None)
        self._sync_listener()
        super().on_destroy()
