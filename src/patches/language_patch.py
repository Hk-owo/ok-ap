"""同步 ok-script 的语言选项，并让诊断页使用项目的 JSON 翻译源。"""

from collections.abc import Callable
from enum import Enum
from typing import Protocol, cast

from src.core import i18n

_PATCH_INSTALLED = False


class _PatchableDiagnosisPage(Protocol):
    gen_tr: Callable[[], None]
    convert_tr: Callable[[], None]


def _compile_translations(*, reveal: bool = False) -> None:
    from ok.ui.qt.debug.diagnosis_page import reveal_in_explorer
    from ok.ui.qt.util.Alert import alert_error

    try:
        i18n.compile_all(i18n.I18N_SRC_DIR, i18n.I18N_OUT_DIR)
        if reveal:
            reveal_in_explorer(i18n.I18N_OUT_DIR)
    except (OSError, ValueError) as exc:
        alert_error(str(exc))


def install_language_patch():
    global _PATCH_INSTALLED
    if _PATCH_INSTALLED:
        return

    from ok.ui.qt.common import config
    from ok.ui.qt.debug.diagnosis_page import DiagnosisPage
    from ok.ui.qt.settings import settings_page
    from PySide6.QtCore import QLocale

    # 3.0.36 的原生语言名和枚举同序，末尾的 AUTO 由设置页单独翻译，也可能是别名。
    choices = [
        (language, label)
        for language, label in zip(config.Language, settings_page.LANGUAGE_NAMES, strict=False)
        if language.value.name() in i18n.SUPPORTED_LOCALES
    ]
    members = {language.name: language.value for language, _ in choices}
    system = config.Language.AUTO.value
    # 系统可能使用同一语言的其他地区变体，不能只比较完整地区码。
    excluded = {lang.value.language() for lang in config.Language if lang.name != "AUTO" and lang.name not in members}
    if system.language() in excluded:
        system = QLocale(i18n.DEFAULT_LOCALE)
    members["AUTO"] = system
    languages = cast("type[config.Language]", Enum("Language", members))

    # cfg 在框架模块导入时已经读过磁盘。只转换内存中的选项，保留用户的其他设置。
    config.cfg.language = languages.__members__.get(config.cfg.language.name, languages["AUTO"])
    config.Language = languages
    settings_page.Language = languages
    settings_page.LANGUAGE_NAMES = [label for _, label in choices]

    # 3.0.36 在创建菜单时绑定这两个静态方法。原实现会从空白或过期的 PO 覆盖 ok.mo。
    page = cast(_PatchableDiagnosisPage, DiagnosisPage)
    page.gen_tr = staticmethod(lambda: _compile_translations(reveal=True))
    page.convert_tr = staticmethod(_compile_translations)
    _PATCH_INSTALLED = True
