"""任务表单和账号配置共用的赠礼名单。"""

from dataclasses import asdict, replace
from functools import partial

from ok import og
from ok.ui.qt.kit.buttons import Button
from ok.ui.qt.kit.inputs import ComboBox, NumberBox
from ok.ui.qt.kit.labels import Label
from ok.ui.qt.tasks.config_editors import ConfigEditor
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QBoxLayout, QCheckBox, QGridLayout, QHBoxLayout

from src.combat.team_manager import team_manager
from src.data.char_templates import load_builtin_char_portraits
from src.data.gifts import Recipient, recipients
from src.gui.character_tab import portrait_pixmap


class GiftEditor(ConfigEditor):
    def tr(self, sourceText, disambiguation=None, n=-1):
        return og.app.tr(sourceText) if og.app is not None else sourceText

    @classmethod
    def from_form(cls, form, key, value):
        return cls(form.config_description, form.config, key)

    def __init__(self, description, config, key):
        super().__init__(description, config, key)
        self.portraits = {
            name: portrait_pixmap(image).scaled(
                40, 40, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            for name, image in load_builtin_char_portraits().items()
            if name != "Starborn"
        }
        self._row_layout.setDirection(QBoxLayout.Direction.TopToBottom)
        self._row_layout.setSpacing(10)
        toolbar = QHBoxLayout()
        self.choice = ComboBox()
        self.choice.setIconSize(QSize(24, 24))
        self.add_button = Button(self.tr("添加角色"), icon="plus", variant="primary")
        self.add_button.clicked.connect(self._add)
        toolbar.addWidget(self.choice, 1)
        toolbar.addWidget(self.add_button)
        self._row_layout.addLayout(toolbar)
        self.grid = QGridLayout()
        self.grid.setColumnStretch(1, 1)
        self.grid.setHorizontalSpacing(8)
        self.grid.setVerticalSpacing(6)
        self._row_layout.addLayout(self.grid)
        self.update_value()

    def _name(self, name):
        return self.tr(team_manager.factory.display_msgid(name))

    def _save(self, rows, *, rebuild=True):
        self.update_config([asdict(row) for row in rows])
        self.rows = rows
        if rebuild:
            self.update_value()

    def _add(self):
        if name := self.choice.currentData():
            self._save([*self.rows, Recipient(name)])

    def _change(self, index, key, value):
        rows = self.rows.copy()
        rows[index] = replace(rows[index], **{key: value})
        self._save(rows, rebuild=False)

    def _move(self, index, offset):
        rows = self.rows.copy()
        row = rows.pop(index)
        if offset:
            rows.insert(index + offset, row)
        self._save(rows)

    def update_value(self):
        self.rows = recipients(self.config.get(self.key))
        used = {row.character for row in self.rows}
        self.choice.clear()
        for name, portrait in self.portraits.items():
            if name not in used:
                self.choice.addItem(QIcon(portrait), self._name(name), name)
        self.add_button.setEnabled(self.choice.count() > 0)
        while item := self.grid.takeAt(0):
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        if not self.rows:
            return
        center = Qt.AlignmentFlag.AlignCenter
        limit_label = self.tr("最大送礼次数")
        ignore_label = self.tr("无视喜好送礼")
        self.grid.addWidget(Label(self.tr("角色名"), "secondary"), 0, 1)
        for col, text in ((2, limit_label), (3, ignore_label)):
            label = Label(text, "secondary", word_wrap=True)
            label.setAlignment(center)
            label.setFixedWidth(112)
            self.grid.addWidget(label, 0, col, center)
        for i, entry in enumerate(self.rows):
            name = self._name(entry.character)
            portrait = Label("")
            if entry.character in self.portraits:
                portrait.setPixmap(self.portraits[entry.character])
            self.grid.addWidget(portrait, i + 1, 0)
            self.grid.addWidget(Label(name, "strong", word_wrap=True), i + 1, 1)
            limit = NumberBox(entry.limit, 1, 10)
            limit.setFixedWidth(128)
            limit.spin_box.setAccessibleName(f"{name} {limit_label}")
            limit.valueChanged.connect(partial(self._change, i, "limit"))
            self.grid.addWidget(limit, i + 1, 2, center)
            ignore = QCheckBox()
            ignore.setAccessibleName(f"{name} {ignore_label}")
            ignore.setChecked(entry.ignore_preference)
            ignore.toggled.connect(partial(self._change, i, "ignore_preference"))
            self.grid.addWidget(ignore, i + 1, 3, center)
            for col, (icon, title, offset, enabled) in enumerate(
                (
                    ("chevron-up", self.tr("上移"), -1, i > 0),
                    ("chevron-down", self.tr("下移"), 1, i + 1 < len(self.rows)),
                    ("trash", self.tr("删除"), 0, True),
                ),
                start=4,
            ):
                button = Button(icon=icon, size="small", variant="subtle")
                button.setToolTip(title)
                button.setAccessibleName(f"{title} {name}")
                button.setEnabled(enabled)
                button.clicked.connect(partial(self._move, i, offset))
                self.grid.addWidget(button, i + 1, col)
