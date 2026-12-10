"""Extend the native config editor factory for grouped choices, route queues and collapsible text."""

from collections.abc import Callable
from functools import wraps
from typing import Protocol, cast

from ok import og
from ok.ui.qt.kit.buttons import Button
from ok.ui.qt.tasks import config_form
from ok.ui.qt.tasks.config_editors import ConfigEditor, SwitchEditor
from PySide6.QtCore import QSignalBlocker, QTimer
from PySide6.QtWidgets import QMenu

from src.gui.collapsible_text_editor import CollapsibleTextEditor
from src.gui.route_queue_editor import RouteQueueEditor

_PATCH_INSTALLED = False


def _app_tr(text: str) -> str:
    return og.app.tr(text) if og.app is not None else text


class GroupedDropDownEditor(ConfigEditor):
    def __init__(self, description, config, key, groups, labels=None):
        self.labels = labels or {}
        self.button = Button()
        super().__init__(description, config, key, self.button)
        menu = QMenu(self.button)
        for label, values in groups.items():
            submenu = menu.addMenu(_app_tr(label))
            for value in values:
                action = submenu.addAction(_app_tr(self.labels.get(value, value)))
                action.setData(value)
        menu.triggered.connect(self._select)
        self.button.setMenu(menu)
        self.update_value()

    def _select(self, action):
        value = action.data()
        if value is not None:
            self.update_config(value)
            self.update_value()

    def update_value(self):
        value = self.config[self.key]
        self.button.setText(_app_tr(self.labels.get(value, value)))


class _PatchableConfigForm(Protocol):
    config_editor: Callable[..., object]


class CombatFlashSwitchEditor(SwitchEditor):
    """Show the effective switch without writing it over the saved preference."""

    def __init__(self, description, config, key, task):
        self.task = task
        super().__init__(description, config, key)
        self._refresh_timer = QTimer(self, interval=100)
        self._refresh_timer.timeout.connect(self.update_value)

    def showEvent(self, event):
        super().showEvent(event)
        self.update_value()
        self._refresh_timer.start()

    def hideEvent(self, event):
        self._refresh_timer.stop()
        super().hideEvent(event)

    def update_value(self):
        checked, editable = self.task.flash_switch_state(self.key)
        with QSignalBlocker(self.switch_button):
            self.switch_button.setChecked(checked)
            self.switch_button.setEnabled(editable)

    def on_toggled(self, checked):
        if self.task.flash_switch_state(self.key)[1]:
            super().on_toggled(checked)
        self.update_value()


def install_cascade_dropdown_patch():
    global _PATCH_INSTALLED
    if _PATCH_INSTALLED:
        return

    original = config_form.config_editor

    @wraps(original)
    def config_editor(config_type, config_desc, config, key, value, task):
        spec = (config_type or {}).get(key)
        if isinstance(spec, dict) and spec.get("type") == "combat_flash_switch" and hasattr(task, "flash_switch_state"):
            return CombatFlashSwitchEditor(config_desc, config, key, task)
        if isinstance(spec, dict) and spec.get("type") in ("route_queue", "patrol_queue"):
            return RouteQueueEditor(
                config_desc,
                config,
                key,
                spec["options_provider"],
                spec.get("repeat_key"),
                patrol=spec["type"] == "patrol_queue",
            )
        if isinstance(spec, dict) and spec.get("type") == "drop_down" and spec.get("option_groups"):
            return GroupedDropDownEditor(config_desc, config, key, spec["option_groups"], spec.get("option_labels"))
        if isinstance(spec, dict) and spec.get("type") == "text_edit" and spec.get("collapsible"):
            return CollapsibleTextEditor(config_desc, config, key)
        return original(config_type, config_desc, config, key, value, task)

    cast(_PatchableConfigForm, config_form).config_editor = config_editor
    _PATCH_INSTALLED = True
