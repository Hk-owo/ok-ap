"""自动闪避与弹反设置，以及手打时的入战入口。"""

from __future__ import annotations

from ok import TriggerTask, communicate

from src.combat.combat import Combat
from src.combat.flash_defense import (
    DEFAULT_FLASH_SAMPLE_HZ,
    FLASH_DODGE_ENABLED,
    FLASH_DODGE_KEY,
    FLASH_KEY_DEFAULTS,
    FLASH_PARRY_ENABLED,
    FLASH_PARRY_KEY,
    FLASH_SAMPLE_HZ,
    MAX_FLASH_SAMPLE_HZ,
    FlashDefenseSettings,
    register_flash_settings_provider,
)
from src.core.base_game_task import BaseGameTask
from src.core.config_migration import migrate_flash_defense_config
from src.icons import Icons


class AutoFlashDefenseTask(BaseGameTask, TriggerTask):
    """周期性更新手打防御，监控由战斗底座管理。"""

    view_config_while_running = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = self.tr("自动闪避与弹反")
        self.icon = Icons.Trigger
        self.trigger_interval = 0.1
        self.combat = Combat(self)
        self.default_config.update(
            {
                FLASH_DODGE_ENABLED: True,
                FLASH_PARRY_ENABLED: True,
                FLASH_SAMPLE_HZ: DEFAULT_FLASH_SAMPLE_HZ,
                **FLASH_KEY_DEFAULTS,
            }
        )
        self.config_type[FLASH_SAMPLE_HZ] = {"min": 1, "max": MAX_FLASH_SAMPLE_HZ, "step": 1}
        self.config_description.update(
            {
                FLASH_DODGE_ENABLED: self.tr("检测到红光招式提示时自动按下闪避键。"),
                FLASH_PARRY_ENABLED: self.tr("检测到黄光招式提示时自动按下弹反键。"),
                FLASH_SAMPLE_HZ: self.tr("闪光采样的目标帧率，实际帧率取决于游戏和截图方式。"),
            }
        )
        for key in FLASH_KEY_DEFAULTS:
            self.config_description[key] = self.tr(
                "游戏改键时填写对应键名。鼠标键用 mouse_left、mouse_right 或 mouse_middle。"
            )

    def load_config(self):
        migrate_flash_defense_config()
        super().load_config()

    def flash_settings(self) -> FlashDefenseSettings:
        options = self.config or self.default_config
        sample_hz = options.get(FLASH_SAMPLE_HZ)
        dodge_key = options.get(FLASH_DODGE_KEY)
        parry_key = options.get(FLASH_PARRY_KEY)
        try:
            hz_val = int(sample_hz) if isinstance(sample_hz, (int, float, str)) else DEFAULT_FLASH_SAMPLE_HZ
        except (TypeError, ValueError):
            hz_val = DEFAULT_FLASH_SAMPLE_HZ
        return FlashDefenseSettings(
            enabled=bool(self.enabled),
            dodge_enabled=bool(options.get(FLASH_DODGE_ENABLED, True)),
            parry_enabled=bool(options.get(FLASH_PARRY_ENABLED, True)),
            sample_hz=max(1, min(MAX_FLASH_SAMPLE_HZ, hz_val)),
            dodge_key=dodge_key if isinstance(dodge_key, str) else FLASH_KEY_DEFAULTS[FLASH_DODGE_KEY],
            parry_key=parry_key if isinstance(parry_key, str) else FLASH_KEY_DEFAULTS[FLASH_PARRY_KEY],
        )

    def run(self) -> None:
        self.combat.update_manual_flash_defense(self.flash_settings())

    def _set_enabled(self, enabled: bool) -> None:
        self.config["_enabled"] = enabled
        self._enabled = enabled
        # ok-script registers task signals dynamically on the event bus.
        communicate.task.emit(self)  # ty: ignore[missing-attribute]
        wake_executor = getattr(self.executor, "_wake_executor", None)
        if callable(wake_executor):
            wake_executor()

    def enable(self) -> None:
        self._set_enabled(True)

    def disable(self) -> None:
        self._set_enabled(False)
        self.combat.stop_manual_flash_defense()

    def on_create(self):
        super().on_create()
        register_flash_settings_provider(self.flash_settings)

    def on_destroy(self):
        self.combat.stop_manual_flash_defense()
        register_flash_settings_provider(None)
        super().on_destroy()
