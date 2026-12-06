"""Ordered route selections in the one-time task settings."""

from ok import og
from ok.ui.qt.kit.buttons import Button
from ok.ui.qt.kit.dialogs import Dialog
from ok.ui.qt.kit.inputs import ComboBox
from ok.ui.qt.kit.labels import Label
from ok.ui.qt.tasks.config_editors import ConfigEditor
from ok.util.config import Config
from PySide6.QtCore import QSignalBlocker, Qt, QTimer
from PySide6.QtWidgets import QHBoxLayout, QSizePolicy, QVBoxLayout, QWidget

from src.route import store


class _RouteChoice(ComboBox):
    def __init__(self, provider):
        super().__init__()
        self.provider = provider
        self.setPlaceholderText(og.app.tr("选择路线"))
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setMinimumWidth(80)

    def showPopup(self):
        self.refresh(self.provider(), self.currentData())
        super().showPopup()

    def refresh(self, choices, selected):
        # Opening the menu or returning from route management must never silently
        # substitute the first available route for a missing one.
        with QSignalBlocker(self):
            self.clear()
            for key, label in choices.items():
                self.addItem(label, key)
            if selected and selected not in choices:
                self.addItem(og.app.tr("不可用 · {route}").format(route=selected), selected)
                self.model().item(self.count() - 1).setEnabled(False)
            if not choices:
                self.addItem(og.app.tr("请先在路线管理中录制路线，再选择路线。"))
                self.model().item(self.count() - 1).setEnabled(False)
            self.setCurrentIndex(self.findData(selected) if selected else -1)
            self.setToolTip(self.currentText() or (self.placeholderText() if choices else self.itemText(0)))


class _QueueRow(QWidget):
    def __init__(self, editor, index):
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(Label(str(index + 1), "secondary"))
        self.combo = _RouteChoice(editor.provider)
        self.combo.setAccessibleName(f"{og.app.tr('路线')} {index + 1}")
        self.combo.currentIndexChanged.connect(lambda: editor._select(index, self))
        layout.addWidget(self.combo, 1)

        def action(symbol, label, offset):
            button = Button(symbol, size="small")
            button.setToolTip(og.app.tr(label))
            button.setAccessibleName(f"{og.app.tr(label)} {index + 1}")
            button.clicked.connect(lambda: editor._edit(index, offset))
            layout.addWidget(button)
            return button

        self.up = action("↑", "上移", -1)
        self.down = action("↓", "下移", 1)
        self.remove = action("×", "移除", 0)


class RouteQueueEditor(ConfigEditor):
    def __init__(self, description, config, key, provider, repeat_key):
        super().__init__(description, config, key)
        self.provider = provider
        self.repeat_key = repeat_key
        # Use the full width below the title so long route names can be elided.
        column = self.layout().itemAt(0).layout()
        self.layout().removeItem(self._control_box)
        self.rows = QVBoxLayout()
        self.rows.setSpacing(6)
        column.addLayout(self.rows)
        actions = QHBoxLayout()
        column.addLayout(actions)
        self.add_button = Button(og.app.tr("新增"))
        self.add_button.clicked.connect(self._append)
        actions.addWidget(self.add_button)
        self.save_button = Button(og.app.tr("保存方案"))
        self.save_button.clicked.connect(lambda: self._choose_plan(saving=True))
        actions.addWidget(self.save_button)
        self.load_button = Button(og.app.tr("读取方案"))
        self.load_button.clicked.connect(lambda: self._choose_plan(saving=False))
        actions.addWidget(self.load_button)
        actions.addStretch()
        self.message = Label("", "secondary", word_wrap=True)
        self.message.setTextFormat(Qt.TextFormat.PlainText)
        column.addWidget(self.message)
        self.message.hide()
        self.update_value()

    def _show_message(self, text):
        self.message.setText(text)
        self.message.show()

    def _plan_name(self, names, saving):
        title = self.save_button.text() if saving else self.load_button.text()
        prompt = (og.app.tr("输入新方案名称，或选择要覆盖的方案。") if saving
                  else og.app.tr("读取后将替换当前路线队列和循环设置。"))
        dialog = Dialog(self, title, prompt, ok_text=title, cancel_text=og.app.tr("取消"))
        choice = ComboBox(names)
        choice.setAccessibleName(og.app.tr("方案名称"))
        if saving:
            choice.setEditable(True)
            choice.setInsertPolicy(ComboBox.InsertPolicy.NoInsert)
            choice.setCurrentIndex(-1)
            dialog.ok_button.setEnabled(False)
            choice.currentTextChanged.connect(lambda text: dialog.ok_button.setEnabled(bool(text.strip())))
        dialog.body.addWidget(choice)
        QTimer.singleShot(0, choice.setFocus)
        try:
            return choice.currentText().strip() if dialog.exec() else ""
        finally:
            dialog.deleteLater()

    def _choose_plan(self, *, saving):
        self.message.hide()
        if saving:
            for position, key in enumerate(self._values(), 1):
                if not key:
                    self._show_message(og.app.tr("请为队列第 {number} 项选择路线。").format(number=position))
                    return
        try:
            names = store.route_plan_names()
            if not saving and not names:
                self._show_message(og.app.tr("尚未保存路线方案。"))
                return
            name = self._plan_name(names, saving)
            if not name:
                return
            if saving:
                self._save_plan(name)
            else:
                self._load_plan(name)
        except ValueError:
            self._show_message(og.app.tr("路线方案格式有误，请检查 {path}。").format(path=store.ROUTE_PLANS_FILE))
        except (OSError, KeyError) as exc:
            self._show_message(og.app.tr("无法访问路线方案。{error}").format(error=exc))

    def _save_plan(self, name):
        queue = self._values()
        repeat = self.config.get(self.repeat_key, False)
        if not store.save_route_plan(name, queue, repeat):
            dialog = Dialog(self, og.app.tr("保存方案"), og.app.tr("覆盖已有方案「{name}」？").format(name=name),
                            ok_text=og.app.tr("覆盖"), cancel_text=og.app.tr("取消"), danger=True)
            dialog.message_label.setTextFormat(Qt.TextFormat.PlainText)
            try:
                if not dialog.exec():
                    return
            finally:
                dialog.deleteLater()
            store.save_route_plan(name, queue, repeat, overwrite=True)
        self._show_message(og.app.tr("已保存方案「{name}」。").format(name=name))

    def _load_plan(self, name):
        queue, repeat = store.load_route_plan(name)
        # Persist both fields together before notifying the form's editors.
        self.config.update({self.key: queue, self.repeat_key: repeat})
        if isinstance(self.config, Config):
            self.config.save_file()
        self.update_value()
        for editor in self.parentWidget().findChildren(ConfigEditor):
            if editor.config is self.config and editor.key == self.repeat_key:
                editor.update_value()
                editor.value_changed.emit(repeat)
        self.value_changed.emit(queue)
        self._show_message(og.app.tr("已读取方案「{name}」。").format(name=name))

    def showEvent(self, event):
        super().showEvent(event)
        self.update_value()

    def _values(self):
        # Leave a blank selector for the first entry, including after a reset.
        return [key if isinstance(key, str) else "" for key in self.config.get(self.key, [])] or [""]

    def _save(self, values):
        self.message.hide()
        self.update_config([] if values == [""] else values)

    def _append(self):
        self._save([*self._values(), ""])
        self.update_value()
        self.rows.itemAt(self.rows.count() - 1).widget().combo.setFocus()

    def _select(self, index, row):
        values = self._values()
        values[index] = row.combo.currentData() or ""
        row.combo.setToolTip(row.combo.currentText())
        row.remove.setEnabled(bool(values[index]) or len(values) > 1)
        self._save(values)

    def _edit(self, index, offset):
        values = self._values()
        value = values.pop(index)
        if offset:
            values.insert(index + offset, value)
        self._save(values)
        self.update_value()

    def update_value(self):
        self.message.hide()
        values = self._values()
        choices = self.provider()
        while self.rows.count() > len(values):
            row = self.rows.takeAt(self.rows.count() - 1).widget()
            row.hide()
            row.deleteLater()
        for index, value in enumerate(values):
            if index == self.rows.count():
                self.rows.addWidget(_QueueRow(self, index))
            row = self.rows.itemAt(index).widget()
            row.combo.refresh(choices, value)
            row.up.setEnabled(index > 0)
            row.down.setEnabled(index + 1 < len(values))
            row.remove.setEnabled(bool(value) or len(values) > 1)
