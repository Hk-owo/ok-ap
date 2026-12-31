"""往厄残影队列。任务和编辑器都一次写入完整队列及下次挑战的位置。"""

from dataclasses import replace
from functools import partial

from ok import og
from ok.ui.qt.kit.buttons import Button
from ok.ui.qt.kit.inputs import ComboBox
from ok.ui.qt.kit.labels import Label
from ok.ui.qt.tasks.config_editors import ConfigEditor
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QBoxLayout, QGridLayout, QHBoxLayout, QRadioButton

from src.data.weekly import BOSSES, WeeklyQueue


class WeeklyQueueEditor(ConfigEditor):
    def tr(self, sourceText, disambiguation=None, n=-1):
        return og.app.tr(sourceText) if og.app is not None else sourceText

    @classmethod
    def from_form(cls, form, key, value):
        return cls(form, key)

    def __init__(self, form, key):
        super().__init__(form.config_description, form.config, key)
        self.task = form.task
        self._row_layout.setDirection(QBoxLayout.Direction.TopToBottom)
        self._row_layout.setSpacing(10)
        toolbar = QHBoxLayout()
        self.choice = ComboBox()
        for boss in BOSSES.values():
            self.choice.addItem(self.tr(boss.name), boss.group)
        self.add_button = Button(self.tr("添加周本"), icon="plus", variant="primary")
        self.add_button.clicked.connect(self._add)
        toolbar.addWidget(self.choice, 1)
        toolbar.addWidget(self.add_button)
        self._row_layout.addLayout(toolbar)
        self.grid = QGridLayout()
        self.grid.setColumnStretch(1, 1)
        self.grid.setVerticalSpacing(6)
        self._row_layout.addLayout(self.grid)
        self.update_value()

    def changeEvent(self, event):
        super().changeEvent(event)
        # task_config_lock_patch 在运行结束后解锁表单，此时刷新执行器已保存的位置。
        if event.type() == QEvent.Type.EnabledChange and self.isEnabled() and hasattr(self, "queue"):
            self.update_value()

    def _save(self, queue):
        if not self.task.running and self.queue == WeeklyQueue.load(self.config.get(self.key)):
            self.update_config(queue.dump())
        self.update_value()

    def _add(self):
        self._save(replace(self.queue, groups=(*self.queue.groups, self.choice.currentData())))

    def _move(self, index, step):
        self._save(self.queue.move(index, step))

    def _select(self, index):
        self._save(replace(self.queue, cursor=index, pending=0))

    def update_value(self):
        self.queue = WeeklyQueue.load(self.config.get(self.key))
        while item := self.grid.takeAt(0):
            if widget := item.widget():
                widget.hide()
                widget.deleteLater()
        if self.queue.pending:
            self.grid.addWidget(
                Label(self.tr("请核对上次领奖结果，再点选下次挑战的周本。"), word_wrap=True), 0, 0, 1, 5
            )
        if not self.queue.groups:
            return
        title = self.tr("下次挑战")
        self.grid.addWidget(Label(title, "secondary"), 1, 0)
        for i, group in enumerate(self.queue.groups):
            name = f"{i + 1}. {self.tr(BOSSES[group].name)}"
            select = QRadioButton()
            select.setAccessibleName(f"{title} {name}")
            select.setChecked(i == self.queue.cursor)
            select.clicked.connect(partial(self._select, i))
            self.grid.addWidget(select, i + 2, 0)
            self.grid.addWidget(Label(name, "strong", word_wrap=True), i + 2, 1)
            for col, (icon, action, step, enabled) in enumerate(
                (
                    ("chevron-up", self.tr("上移"), -1, i > 0),
                    ("chevron-down", self.tr("下移"), 1, i + 1 < len(self.queue.groups)),
                    ("trash", self.tr("删除"), 0, True),
                ),
                start=2,
            ):
                button = Button(icon=icon, size="small", variant="subtle")
                button.setToolTip(action)
                button.setAccessibleName(f"{action} {name}")
                button.setEnabled(enabled and not self.queue.pending)
                button.clicked.connect(partial(self._move, i, step))
                self.grid.addWidget(button, i + 2, col)
