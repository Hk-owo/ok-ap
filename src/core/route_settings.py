"""Global route settings option registered in src.config without importing route schedulers."""

from __future__ import annotations

from ok import ConfigOption, og

ROUTE_SETTINGS_NAME = "路线设置"
AUTO_WORLD_LEVEL_KEY = "自动调整世界等级"
ROUTE_SETTINGS_OPTION = ConfigOption(
    ROUTE_SETTINGS_NAME,
    default={AUTO_WORLD_LEVEL_KEY: True},
    config_description={
        AUTO_WORLD_LEVEL_KEY: "开启后，子路线开始传送时自动调至最低世界等级；发现闪光奇波时自动调至最高可用世界等级。",
    },
)


def auto_world_level_enabled() -> bool:
    config = getattr(og, "global_config", None)
    if config is None:
        return True
    return config.get_config(ROUTE_SETTINGS_OPTION).get(AUTO_WORLD_LEVEL_KEY, True) is True
