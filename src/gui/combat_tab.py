from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from threading import Event

import numpy as np
from ok.ui.qt.kit.buttons import Button
from ok.ui.qt.kit.cards import Card
from ok.ui.qt.kit.icons import icon as kit_icon
from ok.ui.qt.kit.inputs import ComboBox
from ok.ui.qt.kit.labels import Label
from ok.ui.qt.kit.theme import set_style_property, theme
from ok.ui.qt.widget.CustomTab import CustomTab
from PySide6.QtCore import QEvent, QObject, QRectF, QSignalBlocker, QSize, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QFont, QMouseEvent, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import isValid

from src.combat import registry
from src.combat.meta import META
from src.combat.team_manager import team_manager
from src.data.char_templates import load_builtin_char_portrait, load_builtin_char_portrait_index
from src.gui.character_tab import portrait_pixmap
from src.image.team_portraits import SLOT_COUNT

_AVATAR_SIZE = 42
_DETAIL_AVATAR_SIZE = 40
_AVATAR_RADIUS = 8
_AVATAR_GAP = 8
_ROW_MIN_HEIGHT = 64
_CARD_INNER_RADIUS = 11
_RANK_WIDTH = 42
_RANK_HEIGHT = 24
_ACTION_GAP = 6


@dataclass(eq=False)
class _PreviewRequest:
    fingerprint: tuple[tuple[str, int, int], ...]
    display_name: str
    cancelled: Event = field(default_factory=Event)
    future: Future[None] | None = None

    def cancel(self) -> None:
        self.cancelled.set()
        if self.future is not None:
            self.future.cancel()


class _PreviewLoadEvents(QObject):
    """Independent signal carrier so destroyed tabs disconnect cleanly from worker threads."""

    entry_loaded = Signal(str, object, object)


class _AvatarSlot(QWidget):
    """Rounded portrait tile shared by priority rows and the detail card."""

    def __init__(
        self,
        *,
        slot_kind: str,
        size: int = _AVATAR_SIZE,
        label: str = "",
        tooltip: str = "",
        char_name: str | None = None,
        pixmap: QPixmap | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.slot_kind = slot_kind
        self.char_name = char_name
        self._label = label
        self._pixmap = pixmap if pixmap is not None and not pixmap.isNull() else None
        self.has_pixmap = self._pixmap is not None
        self.setFixedSize(size, size)
        if tooltip:
            self.setToolTip(tooltip)
        if label or tooltip:
            self.setAccessibleName(tooltip or label)
        theme.changed.connect(self._on_theme_changed)

    def _on_theme_changed(self, *_args: object) -> None:
        if isValid(self):
            self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        path = QPainterPath()
        path.addRoundedRect(rect, _AVATAR_RADIUS, _AVATAR_RADIUS)

        if self.slot_kind == "portrait" and self._pixmap is not None:
            painter.fillPath(path, theme.color("control"))
            painter.save()
            painter.setClipPath(path)
            dpr = self.devicePixelRatioF()
            target = QSize(max(1, round(self.width() * dpr)), max(1, round(self.height() * dpr)))
            scaled = self._pixmap.scaled(
                target,
                Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                Qt.TransformationMode.SmoothTransformation,
            )
            scaled.setDevicePixelRatio(dpr)
            sw = scaled.width() / dpr
            sh = scaled.height() / dpr
            x = (self.width() - sw) / 2
            y = (self.height() - sh) / 2
            painter.drawPixmap(QRectF(x, y, sw, sh), scaled, QRectF(scaled.rect()))
            painter.restore()
            painter.setPen(QPen(theme.color("border"), 1))
            painter.drawPath(path)
            return

        if self.slot_kind == "missing":
            tint = QColor(theme.color("warning"))
            tint.setAlphaF(0.10)
            painter.fillPath(path, tint)
            painter.setPen(QPen(theme.color("warning"), 1))
            painter.drawPath(path)
            icon_pixmap = kit_icon("alert", "warning").pixmap(QSize(18, 18), self.devicePixelRatioF())
            dpr = icon_pixmap.devicePixelRatio()
            x = (self.width() - icon_pixmap.width() / dpr) / 2
            y = (self.height() - icon_pixmap.height() / dpr) / 2
            painter.drawPixmap(round(x), round(y), icon_pixmap)
            return

        if self.slot_kind == "error":
            tint = QColor(theme.color("danger"))
            tint.setAlphaF(0.10)
            painter.fillPath(path, tint)
            painter.setPen(QPen(theme.color("danger"), 1, Qt.PenStyle.DashLine))
            painter.drawPath(path)
            font = QFont(self.font())
            font.setPixelSize(11)
            painter.setFont(font)
            painter.setPen(theme.color("danger"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._label)
            return

        painter.fillPath(path, theme.color("surface_alt"))
        painter.setPen(QPen(theme.color("border"), 1, Qt.PenStyle.DashLine))
        painter.drawPath(path)
        font = QFont(self.font())
        font.setPixelSize(11)
        painter.setFont(font)
        painter.setPen(theme.color("text_tertiary"))
        painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._label)


class _TeamAvatarsWidget(QWidget):
    """Fixed 3-slot avatar strip with zero outer margins so spacing stays exact."""

    def __init__(self, slots: list[_AvatarSlot], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.slots = tuple(slots)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(_AVATAR_GAP)
        for slot in self.slots:
            layout.addWidget(slot)
        total_width = len(self.slots) * _AVATAR_SIZE + max(0, len(self.slots) - 1) * _AVATAR_GAP
        self.setFixedSize(total_width, _AVATAR_SIZE)


class _RankBadge(QWidget):
    """Fixed-width capsule displaying a plan's priority index or fallback marker."""

    def __init__(self, text: str, *, fallback: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.text = text
        self._fallback = fallback
        self._selected = False
        self.setFixedSize(_RANK_WIDTH, _RANK_HEIGHT)
        theme.changed.connect(self._on_theme_changed)

    def _on_theme_changed(self, *_args: object) -> None:
        if isValid(self):
            self.update()

    def set_selected(self, selected: bool) -> None:
        if self._selected != selected:
            self._selected = selected
            self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        path = QPainterPath()
        path.addRoundedRect(rect, 6, 6)

        if self._fallback:
            painter.fillPath(path, theme.color("control_hover" if not theme.is_dark() else "control"))
            text_color = theme.color("text_secondary")
            pixel_size = 11
            weight = QFont.Weight.Medium
        elif self._selected:
            tint = QColor(theme.accent())
            tint.setAlphaF(0.22)
            painter.fillPath(path, tint)
            text_color = theme.color("text")
            pixel_size = 12
            weight = QFont.Weight.DemiBold
        else:
            painter.fillPath(path, theme.color("surface_alt"))
            painter.setPen(QPen(theme.color("border"), 1))
            painter.drawPath(path)
            text_color = theme.color("text_secondary")
            pixel_size = 12
            weight = QFont.Weight.DemiBold

        font = QFont(self.font())
        font.setPixelSize(pixel_size)
        font.setWeight(weight)
        painter.setFont(font)
        painter.setPen(text_color)
        painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.text)


def _rounded_clip(rect: QRectF, *, round_top: bool, round_bottom: bool, radius: float = _CARD_INNER_RADIUS):
    path = QPainterPath()
    path.addRect(rect)
    diameter = radius * 2
    corners = (
        (
            round_top,
            QRectF(rect.left(), rect.top(), radius, radius),
            QRectF(rect.left(), rect.top(), diameter, diameter),
        ),
        (
            round_top,
            QRectF(rect.right() - radius, rect.top(), radius, radius),
            QRectF(rect.right() - diameter, rect.top(), diameter, diameter),
        ),
        (
            round_bottom,
            QRectF(rect.left(), rect.bottom() - radius, radius, radius),
            QRectF(rect.left(), rect.bottom() - diameter, diameter, diameter),
        ),
        (
            round_bottom,
            QRectF(rect.right() - radius, rect.bottom() - radius, radius, radius),
            QRectF(rect.right() - diameter, rect.bottom() - diameter, diameter, diameter),
        ),
    )
    for rounded, square, circle in corners:
        if rounded:
            outside = QPainterPath()
            outside.addRect(square)
            arc = QPainterPath()
            arc.addEllipse(circle)
            path = path.subtracted(outside.subtracted(arc))
    return path


class _PlanRow(QWidget):
    """Single priority list item rendered inside a rounded Card without table cell padding."""

    def __init__(
        self,
        *,
        key: str,
        rank_text: str,
        title_text: str,
        subtitle_text: str,
        avatars: _TeamAvatarsWidget,
        is_first: bool,
        is_last: bool,
        is_fallback: bool,
        is_error: bool,
        on_select: Callable[[str], None],
        up_button: Button | None = None,
        down_button: Button | None = None,
        delete_button: Button | None = None,
        fallback_label: Label | None = None,
        tooltip: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.key = key
        self.rank_text = rank_text
        self.title_text = title_text
        self.avatars = avatars
        self.up_button = up_button
        self.down_button = down_button
        self.delete_button = delete_button
        self.selected = False
        self._hovered = False
        self._is_first = is_first
        self._is_last = is_last
        self._is_fallback = is_fallback
        self._on_select = on_select

        self.setMinimumHeight(_ROW_MIN_HEIGHT)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        if tooltip:
            self.setToolTip(tooltip)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 10, 16, 10)
        layout.setSpacing(14)

        self._rank_badge = _RankBadge(rank_text, fallback=is_fallback)
        layout.addWidget(self._rank_badge, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(avatars, 0, Qt.AlignmentFlag.AlignVCenter)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(2)
        title_label = Label(title_text, "strong", parent=self)
        title_label.setTextFormat(Qt.TextFormat.PlainText)
        title_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        if is_error:
            title_label.setProperty("tone", "danger")
        text_col.addWidget(title_label)

        subtitle_label = Label(subtitle_text, "caption", parent=self)
        subtitle_label.setTextFormat(Qt.TextFormat.PlainText)
        subtitle_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        if is_error:
            subtitle_label.setProperty("tone", "danger")
        if not subtitle_text:
            subtitle_label.hide()
        text_col.addWidget(subtitle_label)
        layout.addLayout(text_col, 1)

        if up_button is not None and down_button is not None and delete_button is not None:
            actions = QHBoxLayout()
            actions.setContentsMargins(0, 0, 0, 0)
            actions.setSpacing(_ACTION_GAP)
            actions.addWidget(up_button)
            actions.addWidget(down_button)
            actions.addWidget(delete_button)
            layout.addLayout(actions)
        elif fallback_label is not None:
            layout.addWidget(fallback_label, 0, Qt.AlignmentFlag.AlignVCenter)

        theme.changed.connect(self._on_theme_changed)

    def _on_theme_changed(self, *_args: object) -> None:
        if isValid(self):
            self.update()

    def set_selected(self, selected: bool) -> None:
        if self.selected != selected:
            self.selected = selected
            self._rank_badge.set_selected(selected)
            self.update()

    def event(self, event: QEvent) -> bool:
        if event.type() == QEvent.Type.HoverEnter:
            self._hovered = True
            self.update()
        elif event.type() == QEvent.Type.HoverLeave:
            self._hovered = False
            self.update()
        return super().event(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._on_select(self.key)
            event.accept()
            return
        super().mousePressEvent(event)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect())
        # Keep row fills strictly inside the rounded Card border (1px inset on outer edges).
        paint_rect = QRectF(
            rect.left() + 1,
            rect.top() + (1 if self._is_first else 0),
            max(0.0, rect.width() - 2),
            max(0.0, rect.height() - (1 if self._is_first else 0) - (1 if self._is_last else 0)),
        )
        clip = _rounded_clip(paint_rect, round_top=self._is_first, round_bottom=self._is_last)
        painter.setClipPath(clip)

        if self.selected:
            bg = QColor(theme.accent())
            bg.setAlphaF(0.12)
            painter.fillRect(paint_rect, bg)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(theme.accent()))
            bar = QRectF(paint_rect.left() + 1, paint_rect.top() + 8, 3, max(0.0, paint_rect.height() - 16))
            painter.drawRoundedRect(bar, 1.5, 1.5)
        elif self._hovered:
            painter.fillRect(paint_rect, theme.color("control_hover"))

        if not self._is_first:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            painter.setPen(theme.color("separator"))
            painter.drawLine(
                round(paint_rect.left()), round(paint_rect.top()), round(paint_rect.right()), round(paint_rect.top())
            )


class CombatTab(CustomTab):
    name = "战斗方案"
    icon = "gear"
    add_after_default_tabs = False

    def __init__(self, manager=team_manager):
        super().__init__()
        self.manager = manager
        self.active_key: str | None = None
        self.rows: list[_PlanRow] = []
        self._entries: dict[str, registry.PlanPreview] = {}
        self._plan_order: list[str] = []
        self._entry_cache: dict[str, tuple[tuple[tuple[str, int, int], ...], registry.PlanPreview]] = {}
        self._in_flight: dict[str, _PreviewRequest] = {}
        self._pool: ThreadPoolExecutor | None = None
        self._render_signature: object = None
        self._preview_events = _PreviewLoadEvents()
        self._preview_events.entry_loaded.connect(self._on_entry_loaded)
        self._store_fp: tuple[tuple[str, int, int], ...] | None = None
        self._local_portraits: dict[str, list[np.ndarray]] = defaultdict(list)
        self._builtin_portrait_index: dict[str, Path] | None = None
        self._builtin_pixmap_cache: dict[str, QPixmap | None] = {}
        self._local_pixmap_cache: dict[str, QPixmap] = {}

        self.vBoxLayout.setSpacing(14)

        header = QHBoxLayout()
        header.setSpacing(8)
        header.addWidget(Label(self.tr("战斗方案"), "subtitle"))
        header.addStretch()
        refresh = Button(self.tr("刷新"), icon="refresh")
        refresh.clicked.connect(lambda: self.refresh(force=True))
        header.addWidget(refresh)
        self.share = Button(self.tr("分享"), icon="share")
        self.share.setEnabled(False)
        self.share.clicked.connect(self._share)
        header.addWidget(self.share)
        folder = Button(self.tr("打开方案目录"), icon="folder")
        folder.clicked.connect(self._open_folder)
        header.addWidget(folder)

        settings = QVBoxLayout()
        settings.setSpacing(6)
        settings.addLayout(header)
        settings.addWidget(
            Label(
                self.tr(
                    "入战时从上到下依次匹配当前队伍，应用首个匹配的方案并跳过后续方案；均不匹配时由内置调度器兜底。修改后从下一场战斗生效。"
                ),
                "secondary",
                word_wrap=True,
            )
        )
        settings.addWidget(
            Label(
                self.tr("添加、查看列表中的方案及入战时会执行其 meta.py，请只添加可信方案。"),
                "caption",
                word_wrap=True,
            )
        )
        self.addLayout(settings)

        add_bar = QHBoxLayout()
        add_bar.setSpacing(8)
        self.available = ComboBox()
        self.available.setAccessibleName(self.tr("可添加的战斗方案"))
        add_bar.addWidget(self.available, 1)
        self.add_button = Button(self.tr("添加方案"), icon="plus", variant="primary")
        self.add_button.clicked.connect(self._add_selected)
        add_bar.addWidget(self.add_button)
        self.addLayout(add_bar)

        self.error = Label(word_wrap=True)
        self.error.setProperty("tone", "danger")
        self.error.setTextFormat(Qt.TextFormat.PlainText)
        self.error.hide()
        self.add_widget(self.error)

        self.list_card = Card()
        self._rows_layout = QVBoxLayout(self.list_card)
        self._rows_layout.setContentsMargins(0, 0, 0, 0)
        self._rows_layout.setSpacing(0)
        self.add_widget(self.list_card)

        self.plan_info = Card()
        details = QVBoxLayout(self.plan_info)
        details.setContentsMargins(16, 14, 16, 14)
        details.setSpacing(10)

        meta_header = QVBoxLayout()
        meta_header.setContentsMargins(0, 0, 0, 0)
        meta_header.setSpacing(4)
        title_line = QHBoxLayout()
        title_line.setContentsMargins(0, 0, 0, 0)
        title_line.setSpacing(10)
        self.plan_name = Label(role="strong", word_wrap=True)
        self.plan_source = Label(role="caption", word_wrap=True)
        self.plan_description = Label(role="secondary", word_wrap=True)
        for label in (self.plan_name, self.plan_source, self.plan_description):
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        title_line.addWidget(self.plan_name)
        title_line.addWidget(self.plan_source, 1)
        meta_header.addLayout(title_line)
        meta_header.addWidget(self.plan_description)
        details.addLayout(meta_header)

        divider = QFrame()
        divider.setFixedHeight(1)
        divider.setObjectName("detailDivider")
        self._divider = divider
        self._sync_divider()
        theme.changed.connect(self._on_theme_changed)
        details.addWidget(divider)

        details.addWidget(Label(self.tr("所需角色"), "section"))
        self.characters = QHBoxLayout()
        self.characters.setContentsMargins(0, 0, 0, 0)
        self.characters.setSpacing(10)
        details.addLayout(self.characters)

        self.warning = Label(
            self.tr("缺少可用的头像模板。请在「角色管理」中截图并绑定对应角色。"), "caption", word_wrap=True
        )
        self.warning.setProperty("tone", "warning")
        self.warning.hide()
        details.addWidget(self.warning)

        self.plan_info.hide()
        self.add_widget(self.plan_info)
        self.vBoxLayout.addStretch()

    def _on_theme_changed(self, *_args: object) -> None:
        if isValid(self):
            self._sync_divider()

    def _sync_divider(self) -> None:
        color = theme.color("separator").name()
        self._divider.setStyleSheet(f"QFrame#detailDivider {{ background: {color}; border: 0; }}")

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh(force=False)

    def closeEvent(self, event):
        self._shutdown_loader()
        super().closeEvent(event)

    def _cancel_previews(self) -> None:
        for request in self._in_flight.values():
            request.cancel()
        self._in_flight.clear()

    def _shutdown_loader(self) -> None:
        self._cancel_previews()
        pool = self._pool
        self._pool = None
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)

    def wait_pending_loads(self, timeout: float = 5.0) -> None:
        """Wait for queued background preview validations and deliver Qt signals (used by tests)."""
        from concurrent.futures import wait

        pending = [request.future for request in self._in_flight.values() if request.future is not None]
        if pending:
            wait(pending, timeout=timeout)
        app = QApplication.instance()
        if app is not None:
            app.processEvents()

    def _ensure_pool(self) -> ThreadPoolExecutor:
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="combat-preview")
        return self._pool

    def _error(self, text: str) -> None:
        self.error.setText(text)
        self.error.show()

    def _share(self) -> None:
        from src.gui.workshop_tab import share_work

        if not self.active_key or self.active_key in registry.BUILTIN_PLANS:
            return
        entry = self._entries.get(self.active_key)
        if entry is None or entry.error:
            return
        share_work(self, registry.COMBAT_DIR / self.active_key, "combat")

    def _open_folder(self) -> None:
        try:
            registry.COMBAT_DIR.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self._error(f"{self.tr('无法打开方案目录。')} {exc}")
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(registry.COMBAT_DIR.resolve()))):
            self._error(self.tr("无法打开方案目录。"))

    def _store_fingerprint(self) -> tuple[tuple[str, int, int], ...]:
        directory = self.manager.store.directory
        if not directory.is_dir():
            return ()
        items: list[tuple[str, int, int]] = []
        with suppress(OSError):
            import os

            with os.scandir(directory) as scanner:
                for entry in scanner:
                    if entry.name == "bindings.json" or entry.name.endswith(".png"):
                        stat = entry.stat(follow_symlinks=False)
                        items.append((entry.name, stat.st_mtime_ns, stat.st_size))
        items.sort()
        return tuple(items)

    def _load_portrait_caches(self, *, force: bool = False) -> str:
        if self._builtin_portrait_index is None:
            builtin_dir = self.manager.builtin_dir
            self._builtin_portrait_index = (
                load_builtin_char_portrait_index(builtin_dir) if builtin_dir is not None else {}
            )
        store_fp = self._store_fingerprint()
        if not force and self._store_fp == store_fp:
            return ""
        self._store_fp = store_fp
        self._local_portraits = defaultdict(list)
        self._local_pixmap_cache.clear()
        try:
            for template in self.manager.store.templates():
                if template.image is not None:
                    self._local_portraits[template.char_name].append(template.image)
        except (OSError, ValueError) as exc:
            self._store_fp = None
            return self.tr("读写角色模板失败。{error}").format(error=exc)
        return ""

    def _builtin_pixmap(self, name: str) -> QPixmap | None:
        if name in self._builtin_pixmap_cache:
            return self._builtin_pixmap_cache[name]
        if self._builtin_portrait_index is None:
            return None
        path = self._builtin_portrait_index.get(name)
        if path is None:
            self._builtin_pixmap_cache[name] = None
            return None
        image = load_builtin_char_portrait(path)
        pixmap = portrait_pixmap(image) if image is not None else None
        self._builtin_pixmap_cache[name] = pixmap
        return pixmap

    def _local_pixmap(self, name: str) -> QPixmap | None:
        if name in self._local_pixmap_cache:
            return self._local_pixmap_cache[name]
        images = self._local_portraits.get(name)
        if not images:
            return None
        pixmap = portrait_pixmap(images[0])
        self._local_pixmap_cache[name] = pixmap
        return pixmap

    def _avatar_pixmap(self, name: str) -> QPixmap | None:
        return self._builtin_pixmap(name) or self._local_pixmap(name)

    def _display_label(self, key: str, labels: dict[str, str], counts: Counter[str]) -> str:
        name = labels.get(key, key)
        return f"{name} ({key})" if key and counts[name] > 1 else name

    def _source_parts(self, key: str, entry: registry.PlanPreview) -> list[str]:
        if not key:
            return [self.tr("内置兜底调度器")]
        if key in registry.BUILTIN_PLANS:
            return [self.tr("内置方案")]
        source = [self.tr("创意工坊")] if entry.is_workshop else [key]
        if entry.version:
            source.append(f"{self.tr('版本')} {entry.version}")
        return source

    def _row_subtitle(self, key: str, entry: registry.PlanPreview) -> str:
        if entry.error:
            return entry.error.splitlines()[0]
        if not key:
            return self.tr("内置兜底调度器")
        if entry.required:
            names = [self.tr(self.manager.factory.display_msgid(name)) for name in entry.required]
            names.extend(self.tr("任意") for _ in range(max(0, SLOT_COUNT - len(names))))
            return " · ".join(names)
        return " · ".join(self._source_parts(key, entry))

    def _schedule_validation(self, key: str, fp: tuple[tuple[str, int, int], ...], display_name: str) -> None:
        previous = self._in_flight.get(key)
        if previous is not None:
            if previous.fingerprint == fp and previous.display_name == display_name:
                return
            previous.cancel()
        request = _PreviewRequest(fp, display_name)
        self._in_flight[key] = request
        factory = self.manager.factory
        events = self._preview_events

        def task() -> None:
            try:
                # A queued plan may have been removed by another tab or the workshop.
                if key not in registry.selected_plans() or request.cancelled.is_set():
                    events.entry_loaded.emit(key, request, None)
                    return
                with registry.load_plan_preview(key) as (meta, manifest):
                    validated, required = registry.validate_meta(meta, factory)
                preview = registry.plan_preview_from_meta(key, validated, required, manifest, factory, display_name)
            except Exception as exc:
                preview = registry.PlanPreview(display_name=display_name or key, error=str(exc) or type(exc).__name__)
            events.entry_loaded.emit(key, request, preview)

        request.future = self._ensure_pool().submit(task)

    def _on_entry_loaded(
        self,
        key: str,
        request: _PreviewRequest,
        preview: registry.PlanPreview | None,
    ) -> None:
        if not isValid(self) or self._in_flight.get(key) is not request:
            return
        del self._in_flight[key]
        if preview is None:
            return
        self._entry_cache[key] = (request.fingerprint, preview)
        if self._entries.get(key) == preview:
            return
        self._entries[key] = preview
        self._render_signature = None
        self._render_rows(self._plan_order)
        target_key = (
            self.active_key if self.active_key in self._entries else (self._plan_order[0] if self._plan_order else "")
        )
        self._select_row(target_key)
        self._show_selected_details(target_key)

    def refresh(self, select_key: str | None = None, *, force: bool = False) -> None:
        if force:
            self._cancel_previews()
            self._entry_cache.clear()
            self._render_signature = None

        target_key = self.active_key if select_key is None else select_key
        portrait_error = self._load_portrait_caches(force=force)
        errors: list[str] = []
        if portrait_error:
            errors.append(portrait_error)

        labels: dict[str, str] = {"": str(META["name"])}
        order: list[str] = []
        try:
            labels = registry.plan_labels()
            for key in ("", *registry.BUILTIN_PLANS):
                labels[key] = self.tr(labels[key])
        except Exception as exc:
            errors.append(self.tr("加载战斗方案失败。{error}").format(error=exc))
        try:
            order = list(registry.selected_plans())
        except Exception as exc:
            labels = {"": labels[""]}
            errors.append(self.tr("加载战斗方案失败。{error}").format(error=exc))

        counts = Counter(labels.values())
        fallback_name = labels.get("", self.tr(str(META["name"])))
        entries: dict[str, registry.PlanPreview] = {
            "": registry.static_plan_preview("", self.manager.factory, fallback_name)
        }
        to_validate: list[tuple[str, tuple[tuple[str, int, int], ...], str]] = []
        for key in order:
            display_name = self._display_label(key, labels, counts)
            fp = registry.plan_fingerprint(key)
            if fp is None:
                self._entry_cache.pop(key, None)
                entries[key] = registry.static_plan_preview(key, self.manager.factory, display_name)
                continue
            cached = None if force else self._entry_cache.get(key)
            if cached is not None and cached[0] == fp and cached[1].display_name == display_name:
                entries[key] = cached[1]
            else:
                entries[key] = registry.static_plan_preview(key, self.manager.factory, display_name)
                to_validate.append((key, fp, display_name))

        # Drop cache entries for removed plans so stale fingerprints don't linger indefinitely.
        active_set = set(order)
        for stale_key in [k for k in self._entry_cache if k not in active_set]:
            del self._entry_cache[stale_key]
        for stale_key in self._in_flight.keys() - {key for key, _, _ in to_validate}:
            self._in_flight.pop(stale_key).cancel()

        self._plan_order = order
        self._entries = entries

        if target_key is None or target_key not in self._entries:
            target_key = order[0] if order else ""

        signature = (
            tuple(order),
            tuple(sorted(labels.items())),
            tuple((key, entries[key]) for key in ("", *order)),
            self._store_fp,
            target_key,
            tuple(errors),
        )
        if not force and signature == self._render_signature:
            for key, fp, display_name in to_validate:
                self._schedule_validation(key, fp, display_name)
            return

        self._render_signature = signature
        self._populate_available(labels, counts, order)
        self._render_rows(order)
        self._select_row(target_key)
        self._show_selected_details(target_key, base_errors=errors)
        for key, fp, display_name in to_validate:
            self._schedule_validation(key, fp, display_name)

    def _populate_available(self, labels: dict[str, str], counts: Counter[str], order: list[str]) -> None:
        existing = {key.casefold() for key in order}
        candidates = [
            (key, self._display_label(key, labels, counts)) for key in labels if key and key.casefold() not in existing
        ]
        with QSignalBlocker(self.available):
            self.available.clear()
            if candidates:
                for key, label in candidates:
                    self.available.addItem(label, key)
                self.available.setEnabled(True)
                self.add_button.setEnabled(True)
            else:
                self.available.addItem(self.tr("暂无可添加的自定义方案"), None)
                self.available.setEnabled(False)
                self.add_button.setEnabled(False)

    def _build_team_widget(self, entry: registry.PlanPreview) -> _TeamAvatarsWidget:
        slots: list[_AvatarSlot] = []
        if entry.error:
            for _ in range(SLOT_COUNT):
                slots.append(_AvatarSlot(slot_kind="error", label="—", tooltip=entry.error))
            return _TeamAvatarsWidget(slots)

        for index in range(SLOT_COUNT):
            if index < len(entry.required):
                name = entry.required[index]
                display_name = self.tr(self.manager.factory.display_msgid(name))
                pixmap = self._avatar_pixmap(name)
                if pixmap is not None:
                    slots.append(_AvatarSlot(slot_kind="portrait", tooltip=display_name, char_name=name, pixmap=pixmap))
                else:
                    slots.append(
                        _AvatarSlot(
                            slot_kind="missing",
                            tooltip=f"{display_name} · {self.tr('缺少头像模板')}",
                            char_name=name,
                        )
                    )
            else:
                slots.append(
                    _AvatarSlot(slot_kind="any", label=self.tr("任意"), tooltip=self.tr("任意角色"), char_name=None)
                )
        return _TeamAvatarsWidget(slots)

    def _clear_rows(self) -> None:
        self.rows.clear()
        while self._rows_layout.count():
            item = self._rows_layout.takeAt(0)
            widget = item.widget() if item is not None else None
            if widget is not None:
                widget.hide()
                widget.deleteLater()

    def _render_rows(self, order: list[str]) -> None:
        self._clear_rows()
        total_custom = len(order)
        total_rows = total_custom + 1

        for row_index, key in enumerate(order):
            entry = self._entries[key]
            up = Button(icon="chevron-up", variant="secondary", size="small")
            up.setToolTip(self.tr("上移"))
            up.setAccessibleName(self.tr("上移"))
            up.setEnabled(row_index > 0)
            up.clicked.connect(partial(self._move, key, -1))

            down = Button(icon="chevron-down", variant="secondary", size="small")
            down.setToolTip(self.tr("下移"))
            down.setAccessibleName(self.tr("下移"))
            down.setEnabled(row_index < total_custom - 1)
            down.clicked.connect(partial(self._move, key, 1))

            delete = Button(icon="trash", variant="secondary", size="small")
            delete.setToolTip(self.tr("删除"))
            delete.setAccessibleName(self.tr("删除"))
            delete.clicked.connect(partial(self._remove, key))

            row_widget = _PlanRow(
                key=key,
                rank_text=str(row_index + 1),
                title_text=f"⚠ {entry.display_name}" if entry.error else entry.display_name,
                subtitle_text=self._row_subtitle(key, entry),
                avatars=self._build_team_widget(entry),
                is_first=row_index == 0,
                is_last=row_index == total_rows - 1,
                is_fallback=False,
                is_error=bool(entry.error),
                on_select=self._activate_row,
                up_button=up,
                down_button=down,
                delete_button=delete,
                tooltip=entry.error or f"{entry.display_name} ({key})",
            )
            self._rows_layout.addWidget(row_widget)
            self.rows.append(row_widget)

        fallback_entry = self._entries[""]
        fallback_label = Label(self.tr("内置兜底"), "caption")
        fallback_row = _PlanRow(
            key="",
            rank_text=self.tr("兜底"),
            title_text=fallback_entry.display_name,
            subtitle_text=self._row_subtitle("", fallback_entry),
            avatars=self._build_team_widget(fallback_entry),
            is_first=total_custom == 0,
            is_last=True,
            is_fallback=True,
            is_error=False,
            on_select=self._activate_row,
            fallback_label=fallback_label,
            tooltip=fallback_entry.display_name,
        )
        self._rows_layout.addWidget(fallback_row)
        self.rows.append(fallback_row)

    def _select_row(self, key: str) -> None:
        self.active_key = key
        for row in self.rows:
            row.set_selected(row.key == key)

    def _activate_row(self, key: str) -> None:
        if key not in self._entries:
            return
        self._select_row(key)
        self._show_selected_details(key)

    def _add_selected(self) -> None:
        key = self.available.currentData()
        if not isinstance(key, str) or not key:
            return
        display_name = self.available.currentText()
        try:
            fp = registry.plan_fingerprint(key)
            with registry.load_plan_preview(key) as (meta, manifest):
                validated, required = registry.validate_meta(meta, self.manager.factory)
            preview = registry.plan_preview_from_meta(
                key, validated, required, manifest, self.manager.factory, display_name
            )
            if fp is not None:
                self._entry_cache[key] = (fp, preview)
            registry.append_selected_plan(key)
        except Exception as exc:
            self._error(self.tr("添加战斗方案失败。{error}").format(error=str(exc) or type(exc).__name__))
            return
        self.refresh(select_key=key)

    def _move(self, key: str, delta: int) -> None:
        if not key or key not in self._plan_order:
            return
        try:
            registry.move_selected_plan(key, delta)
        except Exception as exc:
            self._error(self.tr("切换战斗方案失败。{error}").format(error=exc))
            return
        self.refresh(select_key=key)

    def _remove(self, key: str) -> None:
        if not key or key not in self._plan_order:
            return
        index = self._plan_order.index(key)
        updated = [entry for entry in self._plan_order if entry != key]
        next_key = updated[min(index, len(updated) - 1)] if updated else ""
        try:
            registry.remove_selected_plan(key)
        except Exception as exc:
            self._error(self.tr("切换战斗方案失败。{error}").format(error=exc))
            return
        self.refresh(select_key=next_key)

    def _show_selected_details(self, key: str, *, base_errors: list[str] | None = None) -> None:
        self.plan_info.hide()
        self._clear_characters()
        entry = self._entries.get(key)
        errors = list(base_errors) if base_errors else []
        if entry is None:
            self.share.setEnabled(False)
            if errors:
                self._error("\n".join(errors))
            else:
                self.error.hide()
            return
        if entry.error:
            self.share.setEnabled(False)
            errors.append(self.tr("加载战斗方案失败。{error}").format(error=entry.error))
            self._error("\n".join(errors))
            return

        if errors:
            self._error("\n".join(errors))
        else:
            self.error.hide()
        self.share.setEnabled(bool(key) and key not in registry.BUILTIN_PLANS)
        self._show_plan_info(key, entry)
        if not entry.required:
            text = (
                self.tr("此方案不限固定角色，入战时按方案自定义条件匹配队伍。")
                if entry.has_matches_team
                else self.tr("此方案不限角色。")
            )
            self.characters.addWidget(Label(text, "secondary", word_wrap=True))
            return

        missing_any = False
        for name in entry.required:
            local_images = self._local_portraits.get(name, [])
            builtin_pixmap = self._builtin_pixmap(name) if not local_images else None
            if not local_images and builtin_pixmap is None:
                missing_any = True
            self._add_character(name, local_images, builtin_pixmap)
        self.warning.setVisible(missing_any)

    def _show_plan_info(self, key: str, entry: registry.PlanPreview) -> None:
        self.plan_name.setText(entry.display_name)
        source = self._source_parts(key, entry)
        self.plan_source.setText(" · ".join(source))
        self.plan_source.setVisible(bool(source))
        self.plan_description.setText(entry.description)
        self.plan_description.setVisible(bool(entry.description))
        self.plan_info.show()

    def _clear_characters(self) -> None:
        self.warning.hide()
        while self.characters.count():
            item = self.characters.takeAt(0)
            widget = item.widget() if item is not None else None
            if widget is not None:
                widget.hide()
                widget.deleteLater()

    def _add_character(self, name: str, local_images: list[np.ndarray], builtin_pixmap: QPixmap | None) -> None:
        card = Card(look="inset")
        row = QHBoxLayout(card)
        row.setContentsMargins(12, 10, 14, 10)
        row.setSpacing(10)
        display_name = self.tr(self.manager.factory.display_msgid(name))
        if local_images:
            if len(local_images) == 1:
                row.addWidget(
                    _AvatarSlot(
                        slot_kind="portrait",
                        size=_DETAIL_AVATAR_SIZE,
                        tooltip=display_name,
                        char_name=name,
                        pixmap=portrait_pixmap(local_images[0]),
                    )
                )
            else:
                previews = QGridLayout()
                previews.setContentsMargins(0, 0, 0, 0)
                previews.setSpacing(4)
                for index, image in enumerate(local_images):
                    previews.addWidget(
                        _AvatarSlot(
                            slot_kind="portrait",
                            size=32,
                            tooltip=display_name,
                            char_name=name,
                            pixmap=portrait_pixmap(image),
                        ),
                        index // 2,
                        index % 2,
                    )
                row.addLayout(previews)
            status = self.tr("已绑定头像模板")
            tone = None
        elif builtin_pixmap is not None:
            row.addWidget(
                _AvatarSlot(
                    slot_kind="portrait",
                    size=_DETAIL_AVATAR_SIZE,
                    tooltip=display_name,
                    char_name=name,
                    pixmap=builtin_pixmap,
                )
            )
            status = self.tr("使用内置头像")
            tone = None
        else:
            row.addWidget(
                _AvatarSlot(
                    slot_kind="missing",
                    size=_DETAIL_AVATAR_SIZE,
                    tooltip=f"{display_name} · {self.tr('缺少头像模板')}",
                    char_name=name,
                )
            )
            status = self.tr("缺少头像模板")
            tone = "warning"

        info = QVBoxLayout()
        info.setContentsMargins(0, 0, 0, 0)
        info.setSpacing(2)
        title = Label(display_name, "strong")
        title.setTextFormat(Qt.TextFormat.PlainText)
        info.addWidget(title)
        status_label = Label(status, "caption")
        if tone is not None:
            set_style_property(status_label, "tone", tone)
        info.addWidget(status_label)
        row.addLayout(info, 1)
        self.characters.addWidget(card, 1)
