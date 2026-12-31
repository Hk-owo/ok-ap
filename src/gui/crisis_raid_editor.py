"""单次保存危机讨伐的等级和两个副本，切换时不暴露跨等级的中间值。"""

from dataclasses import replace

from ok import og
from ok.ui.qt.kit.inputs import ComboBox
from ok.ui.qt.kit.labels import Label
from ok.ui.qt.tasks.config_editors import ConfigEditor
from PySide6.QtCore import QEvent, QSignalBlocker
from PySide6.QtWidgets import QBoxLayout, QGridLayout

from src.data.crisis_raid import LEVELS, ROMAN, RaidPlan, choices


class CrisisRaidEditor(ConfigEditor):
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
        grid = QGridLayout()
        grid.setColumnStretch(1, 1)
        grid.setVerticalSpacing(8)
        self._row_layout.addLayout(grid)
        self.difficulty, self.surprise, self.regular = ComboBox(), ComboBox(), ComboBox()
        for index, (label, combo) in enumerate(
            (
                (self.tr("危机讨伐等级"), self.difficulty),
                (self.tr("惊喜副本"), self.surprise),
                (self.tr("常驻副本"), self.regular),
            )
        ):
            combo.setAccessibleName(label)
            grid.addWidget(Label(label), index, 0)
            grid.addWidget(combo, index, 1)
        for difficulty, level in LEVELS.items():
            self.difficulty.addItem(f"{ROMAN[difficulty]}   Lv.{level}", difficulty)
        self.warning = Label("", word_wrap=True)
        self._row_layout.addWidget(self.warning)
        self.update_value()
        self.difficulty.currentIndexChanged.connect(self._change_level)
        self.surprise.currentIndexChanged.connect(self._change_stage)
        self.regular.currentIndexChanged.connect(self._change_stage)

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.EnabledChange and self.isEnabled() and hasattr(self, "plan"):
            self.update_value()

    def _save(self, plan):
        if not getattr(self.task, "running", False) and self.config.get(self.key) == self.loaded:
            self.update_config(plan.dump())
        self.update_value()

    def _change_level(self):
        self._save(RaidPlan.default(self.difficulty.currentData()))

    def _change_stage(self):
        self._save(replace(self.plan, surprise=self.surprise.currentData(), regular=self.regular.currentData()))

    def update_value(self):
        self.loaded = self.config.get(self.key)
        try:
            plan = RaidPlan.load(self.loaded)
        except ValueError:
            plan = RaidPlan.default(max(LEVELS))
            message = self.tr("副本配置已失效，请重新选择讨伐目标。")
        else:
            message = ""
        self.plan = plan
        with QSignalBlocker(self.difficulty):
            self.difficulty.setCurrentIndex(self.difficulty.findData(plan.difficulty))
        for combo, surprise in ((self.surprise, True), (self.regular, False)):
            with QSignalBlocker(combo):
                combo.clear()
                for raid in choices(plan.difficulty, surprise):
                    combo.addItem(self.tr(raid.name), raid.id)
                combo.setCurrentIndex(combo.findData(plan.surprise if surprise else plan.regular))
        self.warning.setText(message)
        self.warning.setVisible(bool(message))
