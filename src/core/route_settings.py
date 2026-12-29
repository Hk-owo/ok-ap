"""Global route settings option registered in src.config without importing route schedulers."""

from __future__ import annotations

from typing import Literal

from ok import ConfigOption, og

ROUTE_SETTINGS_NAME = "路线设置"
AUTO_WORLD_LEVEL_KEY = "自动调整世界等级"
TARGET_WORLD_LEVEL_KEY = "目标世界等级"
_TARGET_LEVELS: dict[str, int | Literal["min", "max"]] = {
    "最低": "min",
    "最高": "max",
    **{f"{level} 级": level for level in range(1, 8)},
}


def _validate_route_setting(key: str, value: object) -> tuple[bool, str]:
    # Reset unknown choices on load so the dropdown never displays a blank selection.
    if key == TARGET_WORLD_LEVEL_KEY and (not isinstance(value, str) or value not in _TARGET_LEVELS):
        message = "目标世界等级无效，已恢复为最低。"
        app = getattr(og, "app", None)
        return False, app.tr(message) if app is not None else message
    return True, ""


ROUTE_SETTINGS_OPTION = ConfigOption(
    ROUTE_SETTINGS_NAME,
    default={AUTO_WORLD_LEVEL_KEY: True, TARGET_WORLD_LEVEL_KEY: "最低"},
    validator=_validate_route_setting,
    config_type={
        TARGET_WORLD_LEVEL_KEY: {"type": "drop_down", "options": list(_TARGET_LEVELS)},
    },
    config_description={
        AUTO_WORLD_LEVEL_KEY: "开启后，子路线开始传送时调整至目标世界等级；发现闪光奇波时调至最高可用等级。",
        TARGET_WORLD_LEVEL_KEY: "最低和最高按当前区域可用等级选择。指定等级不可用时跳过调整。",
    },
)


def auto_world_level_enabled() -> bool:
    config = getattr(og, "global_config", None)
    if config is None:
        return True
    return config.get_config(ROUTE_SETTINGS_OPTION).get(AUTO_WORLD_LEVEL_KEY, True) is True


def target_world_level() -> int | Literal["min", "max"]:
    config = getattr(og, "global_config", None)
    if config is None:
        return "min"
    value = config.get_config(ROUTE_SETTINGS_OPTION).get(TARGET_WORLD_LEVEL_KEY)
    if isinstance(value, str) and value in _TARGET_LEVELS:
        return _TARGET_LEVELS[value]
    return "min"
