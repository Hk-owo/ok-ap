"""Name selection and confirmation dialogs for task queue plans."""

from ok import og
from ok.ui.qt.kit.dialogs import Dialog
from ok.ui.qt.kit.inputs import ComboBox
from PySide6.QtCore import Qt, QTimer


def _tr(text):
    return og.app.tr(text) if og.app is not None else text


def choose_plan_name(parent, names, *, saving, load_prompt):
    title = _tr("保存方案") if saving else _tr("读取方案")
    prompt = _tr("输入新方案名称，或选择要覆盖的方案。") if saving else load_prompt
    dialog = Dialog(parent, title, prompt, ok_text=title, cancel_text=_tr("取消"))
    choice = ComboBox(names)
    choice.setAccessibleName(_tr("方案名称"))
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


def choose_plan_to_delete(parent, names):
    dialog = Dialog(
        parent,
        _tr("删除方案"),
        _tr("请选择要删除的方案。删除后无法撤销。"),
        ok_text=_tr("删除"),
        cancel_text=_tr("取消"),
        danger=True,
    )
    choice = ComboBox(names)
    choice.setAccessibleName(_tr("方案名称"))
    choice.setPlaceholderText(_tr("方案名称"))
    choice.setCurrentIndex(-1)
    dialog.ok_button.setEnabled(False)
    choice.currentIndexChanged.connect(lambda index: dialog.ok_button.setEnabled(index >= 0))
    dialog.body.addWidget(choice)
    try:
        return choice.currentText() if dialog.exec() else ""
    finally:
        dialog.deleteLater()


def confirm_overwrite(parent, name):
    dialog = Dialog(
        parent,
        _tr("保存方案"),
        _tr("覆盖已有方案「{name}」？").format(name=name),
        ok_text=_tr("覆盖"),
        cancel_text=_tr("取消"),
        danger=True,
    )
    dialog.message_label.setTextFormat(Qt.TextFormat.PlainText)
    try:
        return bool(dialog.exec())
    finally:
        dialog.deleteLater()
