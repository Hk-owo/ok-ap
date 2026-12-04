import win32gui
from ok import TriggerTask
from ok.task.exceptions import HotkeyConfigException

from src.combat import META, Combat
from src.combat.flash_response import FlashResponse
from src.combat.frame_state_cache import FrameStateCache
from src.combat.target_input_gate import TargetInputGate
from src.core.base_game_task import BaseGameTask
from src.icons import Icons
from src.image.combat_flash import read_combat_flash
from src.image.combat_hud import enemy_health_bar_visible
from src.image.kibo_hunt import has_kibo_target_lock

COMBAT_LIMIT = "单场战斗限时（秒）"
FLASH_SAMPLE_HZ = "闪光采样频率（Hz）"
FLASH_DEFENSE = "自动闪避与弹反"
FLASH_DODGE_KEY = "红光闪避键"
FLASH_PARRY_KEY = "黄光弹反键"
FLASH_KEY_DEFAULTS = {FLASH_DODGE_KEY: "lshift", FLASH_PARRY_KEY: "mouse_right"}
MOUSE_BUTTONS = {"mouse_left": "left", "mouse_right": "right", "mouse_middle": "middle"}
DEFAULT_FLASH_SAMPLE_HZ = 60
MAX_FLASH_SAMPLE_HZ = 120
REARM_CLEAR_TIME = 0.8
PAUSE_AFTER_MISSING_MS = 250
RESUME_AFTER_VISIBLE_FRAMES = 2
SLOT_REFRESH_FRAMES = 3
SKILL_REFRESH_FRAMES = 4


class AutoCombatTask(BaseGameTask, TriggerTask):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = self.tr("自动战斗")
        self.description = self.tr("检测到进入战斗时自动战斗。")
        self.icon = Icons.Trigger
        self.default_config[COMBAT_LIMIT] = -1
        self.config_type[COMBAT_LIMIT] = {"min": -1, "max": 3600, "step": 1}
        self.config_description[COMBAT_LIMIT] = self.tr(
            "-1 沿用正常脱战判定。超时后等待战斗信号消失，再接管下一场。"
        )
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
        self.use_lock_marker = True
        self.input_gate = TargetInputGate(
            pause_after_missing_ms=PAUSE_AFTER_MISSING_MS,
            resume_after_visible_frames=RESUME_AFTER_VISIBLE_FRAMES,
        )
        self._lock_frame = None
        self._lock_visible = False
        self._waiting_for_new_battle = False
        self._clear_since = None
        self._flash_response = None
        state_cache = FrameStateCache(
            slot_refresh_frames=SLOT_REFRESH_FRAMES,
            skill_refresh_frames=SKILL_REFRESH_FRAMES,
        )
        self.combat = Combat(
            self,
            META,
            extra_battle_signal=self._lock_marker_visible,
            interrupt_action=self._respond_to_flash,
            allow_input=self._allow_combat_input,
            state_cache=state_cache,
        )

    def _lock_marker_visible(self, frame):
        if frame is not self._lock_frame:
            self._lock_frame = frame
            self._lock_visible = self.use_lock_marker and has_kibo_target_lock(frame)
        return self._lock_visible

    def _target_visible(self, frame):
        return enemy_health_bar_visible(frame) or self._lock_marker_visible(frame)

    def _allow_combat_input(self):
        return self.input_gate.allows(self.frame, self.active_time(), self._target_visible)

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

    def _respond_to_flash(self):
        if self._flash_response is None:
            return False
        interaction = self.executor.interaction
        window = getattr(interaction, "hwnd_window", None)
        foreground = win32gui.GetForegroundWindow()
        if not window or not foreground or foreground not in (window.hwnd, window.top_hwnd):
            return False
        color = self._flash_response.observe(self.frame, self.active_time(), read_combat_flash)
        if color is None:
            return False
        try:
            key = self._flash_key(FLASH_DODGE_KEY if color == "red" else FLASH_PARRY_KEY)
        except HotkeyConfigException as error:
            self.log_warning(str(error))
            return False
        if key in MOUSE_BUTTONS:
            sent = self.click(key=MOUSE_BUTTONS[key], down_time=0.08, after_sleep=0)
        else:
            sent = self.send_key(key, down_time=0.08, after_sleep=0)
        if sent is False:
            return False
        self.log_info(f"Combat flash: {color}, input: {key}")
        return True

    def _wait_for_new_battle(self):
        frame = self.frame
        if self.combat.detect_enter_combat() or not self.combat.team_state(frame)[0]:
            self._clear_since = None
            return
        now = self.active_time()
        if self._clear_since is None:
            self._clear_since = now
        elif now - self._clear_since >= REARM_CLEAR_TIME:
            self._waiting_for_new_battle = False
            self._clear_since = None

    def _combat_limit_reached(self, limit):
        if self.active_time() - self.combat.state.started_at < limit:
            return False
        self._waiting_for_new_battle = True
        self._clear_since = None
        self.log_info(f"Auto combat reached the configured limit: {limit}s")
        return True

    def run(self):
        options = self.config or self.default_config
        limit = options.get(COMBAT_LIMIT, -1)
        if limit < 0:
            self._waiting_for_new_battle = False
            self._clear_since = None
            self.combat.combat_end_condition = None
        elif self._waiting_for_new_battle:
            self._wait_for_new_battle()
            return
        else:
            self.combat.combat_end_condition = lambda: self._combat_limit_reached(limit)
        self.input_gate.reset()
        previous_interval = self.combat.sleep_check_interval
        if options.get(FLASH_DEFENSE, False):
            self._flash_response = FlashResponse(self.flash_sample_hz())
            self.combat.sleep_check_interval = self._flash_response.interval
        try:
            self.combat.combat_once(raise_if_not_found=False)
        finally:
            self._flash_response = None
            self.combat.sleep_check_interval = previous_interval
