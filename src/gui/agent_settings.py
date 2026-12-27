"""Optional queue agent. Never start a CLI merely because Settings was opened."""

import json
from contextlib import suppress
from threading import Thread

from ok import Logger, og
from ok.ui.qt.kit.buttons import Button
from ok.ui.qt.kit.cards import Card
from ok.ui.qt.kit.inputs import ComboBox
from ok.ui.qt.kit.labels import Label
from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import QCheckBox, QFileDialog, QFormLayout, QHBoxLayout, QLineEdit, QVBoxLayout, QWidget

from src.super_queue.shiny_agent.process import HARNESS_LABELS, HARNESSES, AgentConfig, discover
from src.super_queue.shiny_agent.protocol import catalog

logger = Logger.get_logger(__name__)


class AgentSettings(QWidget):
    loaded = Signal(object, object, object)

    def tr(self, sourceText, disambiguation=None, n=-1):
        return og.app.tr(sourceText) if og.app is not None else sourceText

    def __init__(self):
        super().__init__()
        self.title = self.tr("外部 AI Agent")
        config = AgentConfig.load()
        self.models = {}
        self._probe_seq = 0
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(Label(self.title, "subtitle"))
        card = Card(look="inset")
        layout.addWidget(card)
        form = QFormLayout(card)
        form.setSpacing(12)
        self.enabled = QCheckBox(self.tr("启用外部 AI Agent"))
        self.enabled.setChecked(config.enabled)
        form.addRow(self.enabled)
        form.addRow(
            Label(
                self.tr(
                    "仅在勾选自动抓闪的成员发现特殊奇波后调用。Agent 可用本机权限执行任意 Python、操作游戏、读写文件、联网并保存记忆。游戏画面可能发送给模型，抓捕会消耗星结卡和模型额度。请只启用可信程序和模型。"
                ),
                "secondary",
                word_wrap=True,
            )
        )
        self.harness = ComboBox()
        for key, label in HARNESS_LABELS.items():
            self.harness.addItem(label, key)
        index = self.harness.findData(config.harness)
        if index >= 0:
            self.harness.setCurrentIndex(index)
        form.addRow(self.tr("代理程序"), self.harness)
        row = QHBoxLayout()
        self.path = QLineEdit(config.path or discover(config.harness))
        row.addWidget(self.path, 1)
        browse = Button(self.tr("浏览"))
        browse.clicked.connect(self._browse)
        row.addWidget(browse)
        self.refresh = Button(self.tr("读取模型"))
        self.refresh.clicked.connect(self._probe)
        row.addWidget(self.refresh)
        form.addRow(self.tr("程序路径"), row)
        self.model = ComboBox()
        self.effort = ComboBox()
        form.addRow(self.tr("模型"), self.model)
        form.addRow(self.tr("思考档位"), self.effort)
        if config.model:
            self._add_model(config.model)
        self.effort.addItem(self.tr("默认"), "")
        if config.effort:
            self.effort.addItem(config.effort, config.effort)
            self.effort.setCurrentIndex(1)
        self.status = Label("", "secondary", word_wrap=True)
        self.save = Button(self.tr("保存"), variant="primary")
        self.save.clicked.connect(self._save)
        form.addRow(self.save, self.status)
        self.harness.currentIndexChanged.connect(self._change)
        self.path.textChanged.connect(self._reset)
        self.model.currentIndexChanged.connect(self._levels)
        self.enabled.toggled.connect(self.status.clear)
        self.effort.currentIndexChanged.connect(self.status.clear)
        self.loaded.connect(self._populate)

    def _harness(self):
        return self.harness.currentData() or HARNESSES[0]

    def _add_model(self, key):
        label = key
        if self._harness() == "dsh":
            # The ACP value is an opaque ID, even when it encodes a provider/model pair.
            with suppress(ValueError):
                parts = json.loads(key)
                if isinstance(parts, list) and len(parts) == 2 and all(isinstance(p, str) for p in parts):
                    label = " / ".join(parts)
        self.model.addItem(label, key)

    def _config(self):
        return AgentConfig(
            self.enabled.isChecked(),
            self._harness(),
            self.path.text().strip(),
            self.model.currentData() or "",
            self.effort.currentData() or "",
        )

    def _change(self):
        self._reset()
        self.path.setText(discover(self._harness()))

    def _reset(self):
        self._probe_seq += 1
        self.refresh.setEnabled(True)
        self.models = {}
        self.model.clear()
        self.effort.clear()
        self.status.clear()

    def _browse(self):
        path, _ = QFileDialog.getOpenFileName(self, self.tr("程序路径"), self.path.text(), "*.exe *.cmd *.bat")
        if path:
            self.path.setText(path)

    def _probe(self):
        config = self._config()
        self._probe_seq += 1
        seq = self._probe_seq
        self.refresh.setEnabled(False)
        self.status.setText(self.tr("正在读取模型…"))

        def worker():
            try:
                values = catalog(config)
            except Exception as exc:
                logger.warning(f"Agent model probe failed ({config.harness}): {type(exc).__name__}: {exc}")
                values = {}
            with suppress(RuntimeError):  # Settings closed.
                self.loaded.emit(config, values, seq)

        Thread(target=worker, daemon=True).start()

    def _populate(self, config, values, seq=None):
        if seq is not None and seq != self._probe_seq:
            return
        self.refresh.setEnabled(True)
        current = self._config()
        if (config.harness, config.path) != (current.harness, current.path):
            return
        if not values:
            self.status.setText(self.tr("读取失败，请检查程序路径、版本和登录状态。"))
            return
        self.status.clear()
        # Some ACP servers only resolve the effort options of one model at a time.
        self.models = {k: self.models.get(k) if v is None else v for k, v in values.items()}
        with QSignalBlocker(self.model):
            self.model.clear()
            for key in values:
                self._add_model(key)
            selected = (
                current.model
                if current.model in values
                else next((k for k, v in values.items() if v is not None), None)
            )
            if selected:
                self.model.setCurrentIndex(self.model.findData(selected))
        self._levels()
        if config.model == self.model.currentData() and config.effort:
            index = self.effort.findData(config.effort)
            if index >= 0:
                self.effort.setCurrentIndex(index)

    def _levels(self):
        name = self.model.currentData()
        self.effort.clear()
        if not name:
            return
        levels = self.models.get(name)
        if levels is None:
            # ACP advertises variants only for the selected model.
            if self.refresh.isEnabled():
                self._probe()
            return
        self.effort.addItem(self.tr("默认"), "")
        for level in levels:
            if level != "default":
                self.effort.addItem(level, level)

    def _save(self):
        config = self._config()
        if config.enabled and (
            not config.path or not config.model or not self.effort.count() or not self.refresh.isEnabled()
        ):
            self.status.setText(self.tr("请先读取并选择模型。"))
            return
        try:
            config.save()
        except OSError:
            self.status.setText(self.tr("保存失败"))
        else:
            self.status.setText(self.tr("已保存"))
