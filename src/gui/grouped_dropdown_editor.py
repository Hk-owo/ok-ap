"""按分组展示选项，使用原始值写入当前表单。"""

from collections.abc import Mapping, Sequence

from ok import og
from ok.ui.qt.kit.buttons import Button
from ok.ui.qt.tasks.config_editors import ConfigEditor
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QMenu

type OptionGroupTree = Mapping[str, OptionGroupTree | Sequence[str]]


def _app_tr(text: str) -> str:
    return og.app.tr(text) if og.app is not None else text


class GroupedDropDownEditor(ConfigEditor):
    @classmethod
    def from_form(cls, form, key, value):
        spec = form.config_type[key]
        return cls(form.config_description, form.config, key, spec["option_groups"], spec.get("option_labels"))

    def __init__(
        self,
        description: dict[str, str] | None,
        config: dict[str, object],
        key: str,
        groups: OptionGroupTree,
        labels: Mapping[str, str] | None = None,
    ) -> None:
        self.labels: Mapping[str, str] = labels or {}
        self.button = Button()
        super().__init__(description, config, key, self.button)
        menu = QMenu(self.button)
        self._populate_menu(menu, groups)
        menu.triggered.connect(self._select)
        self.button.setMenu(menu)
        self.update_value()

    def _populate_menu(self, parent_menu: QMenu, node: OptionGroupTree | Sequence[str]) -> None:
        if isinstance(node, Mapping):
            for label, child in node.items():
                submenu = parent_menu.addMenu(_app_tr(label))
                self._populate_menu(submenu, child)
            return
        if isinstance(node, str):
            action = parent_menu.addAction(_app_tr(self.labels.get(node, node)))
            action.setData(node)
            return
        for value in node:
            action = parent_menu.addAction(_app_tr(self.labels.get(value, value)))
            action.setData(value)

    def _select(self, action: QAction) -> None:
        value = action.data()
        if value is not None:
            self.update_config(value)
            self.update_value()

    def update_value(self) -> None:
        value = self.config[self.key]
        label_key = value if isinstance(value, str) else str(value)
        self.button.setText(_app_tr(self.labels.get(label_key, label_key)))
