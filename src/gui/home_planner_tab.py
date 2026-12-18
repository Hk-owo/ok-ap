"""Native planning page. The terminal retains its own launch and inventory handlers."""

from datetime import datetime

from ok import og
from ok.ui.qt.kit import Button, Card, ComboBox, Dialog, Label, NumberBox, Table, TabStrip
from ok.ui.qt.tasks.config_editors import config_editor
from ok.ui.qt.tasks.tasks_page import start_pending, start_task, stop_task
from PySide6.QtCore import QItemSelectionModel, Qt, QTimer
from PySide6.QtGui import QStandardItemModel
from PySide6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.data.home_buildings import HomeBuilding
from src.data.home_orders import BACKPACK_ITEMS, ITEM_RECIPES
from src.gui.home_item_grid import KEY, item_icon
from src.home.planning.default_planner.planner import DefaultPlanner, PlanInput
from src.home.planning.execution.buildings import catalog
from src.home.planning.execution.context_builder import build_plan_context, plan_sources
from src.home.planning.execution.terminal import queue_owned, resolve_home_account
from src.home.planning.runtime.demand import Ledger, cycle
from src.home.planning.runtime.plan_store import PLAN_DAILY, PLAN_ONCE, PLAN_WEEKLY, PlanStore
from src.home.planning.runtime.progress import RunProgress, RunView, Step
from src.home.planning.runtime.requests import MANUAL_ACTIONS, ActionRequests
from src.home.terminal import MAX_QUANTITY

TAB_KEY = "home_planner"
LIST_KEY = "plans"
STEPS_KEY = "steps"
PRODUCTION_KEYS = ("账号标识", "单槽上限", "计划列表")
DAILY_KEYS = ("自动交付订单", "收牧场", "自动孵化", "自动孵蛋", "自动添加种子")

_TYPE_LABELS = {
    PLAN_ONCE: "一次性",
    PLAN_DAILY: "每日",
    PLAN_WEEKLY: "每周",
}
_WEEKDAYS = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")


def tr(text):
    return og.app.tr(text) if og.app is not None else text


def _format_reset(reset: dict | None) -> str:
    if not reset:
        return "—"
    period = reset.get("period")
    at = reset.get("time", "04:00")
    if period == "daily":
        return f"{tr('每日')} {at}"
    if period == "weekly":
        day = int(reset.get("weekday", 1))
        label = _WEEKDAYS[max(0, min(6, day - 1))]
        return f"{tr('每周')} {tr(label)} {at}"
    return str(reset)


def _display_progress(entry, rec, now: datetime) -> tuple[int, int]:
    """Return current-cycle progress, resetting stale recurring records for display."""
    if not rec:
        return 0, entry.quantity
    if entry.scope == "long_term" and entry.reset:
        try:
            current_cycle = cycle(entry.reset, now)
        except (KeyError, TypeError, ValueError):
            current_cycle = None
        if current_cycle is not None and rec.get("cycle_id") != current_cycle:
            return 0, entry.quantity
    return rec["completed"], rec["remaining"]


def _item_display(item_id: str) -> str:
    if item_id.isdecimal():
        key = int(item_id)
        if key in BACKPACK_ITEMS:
            item = BACKPACK_ITEMS[key]
            recipe = ITEM_RECIPES.get(key)
            if recipe and len(recipe.products) > 1:
                return f"{item.name} ★{item.grade}"
            return item.name
    return item_id


class AddPlanDialog(Dialog):
    """Review the terminal selection before writing a single plan type."""

    def __init__(self, parent, items, kind=0):
        super().__init__(parent, tr("批量添加计划"), ok_text=tr("保存"), cancel_text=tr("取消"), width=760)
        # Match the filter's plan indices while reserving its legacy slot for a group heading.
        self.kind = ComboBox([tr("周期计划"), tr("每日"), tr("每周")])
        model = self.kind.model()
        if isinstance(model, QStandardItemModel) and (item := model.item(0)) is not None:
            item.setEnabled(False)
        self.kind.setCurrentIndex(2 if kind == 2 else 1)
        self.weekday = ComboBox(list(map(tr, _WEEKDAYS)))
        self.time_combo = ComboBox([f"{h:02d}:00" for h in range(24)])
        self.time_combo.setCurrentIndex(4)
        self.priority = NumberBox(0, -99999, 99999)
        self.weight = NumberBox(1, 0.01, 99999, decimals=2)
        self.quantity = NumberBox(1, 1, MAX_QUANTITY)
        for fields in [
            (("计划类型", self.kind), ("重置时间", self.time_combo), ("重置星期", self.weekday)),
            (("优先级", self.priority), ("权重", self.weight)),
        ]:
            line = QHBoxLayout()
            for title, editor in fields:
                line.addWidget(Label(tr(title)))
                line.addWidget(editor, 1)
            self.body.addLayout(line)
        line = QHBoxLayout()
        line.addWidget(Label(tr("已选物品") + f"  {len(items)}"))
        line.addStretch()
        line.addWidget(self.quantity)
        apply_all = Button(tr("统一数量"))
        apply_all.clicked.connect(self.apply_quantity)
        line.addWidget(apply_all)
        self.body.addLayout(line)
        self.table = Table(len(items), 2)
        self.table.setEditTriggers(Table.EditTrigger.NoEditTriggers)
        self.table.setHorizontalHeaderLabels([tr("物品"), tr("生产数量")])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(1, 150)
        self.table.verticalHeader().setDefaultSectionSize(42)
        self.table.setFixedHeight(max(130, min(320, parent.window().height() - 350, 50 + 42 * len(items))))
        self.quantities = {}
        for row, (key, name) in enumerate(items.items()):
            cell = QTableWidgetItem(item_icon(key), name)
            cell.setToolTip(name)
            self.table.setItem(row, 0, cell)
            box = QSpinBox()
            box.setRange(1, MAX_QUANTITY)
            box.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.table.setCellWidget(row, 1, box)
            self.quantities[str(key)] = box
        self.body.addWidget(self.table)
        self.kind.currentIndexChanged.connect(self._sync_reset_fields)
        self._sync_reset_fields()

    def apply_quantity(self):
        for box in self.quantities.values():
            box.setValue(int(self.quantity.value()))

    def _sync_reset_fields(self):
        self.weekday.setEnabled(self.kind.currentIndex() == 2)

    def save(self, store):
        plan = PLAN_WEEKLY if self.kind.currentIndex() == 2 else PLAN_DAILY
        reset = {"period": plan, "time": self.time_combo.currentText()}
        if plan == PLAN_WEEKLY:
            reset["weekday"] = self.weekday.currentIndex() + 1
        return store.add_batch(
            plan,
            {item: box.value() for item, box in self.quantities.items()},
            scope="long_term",
            reset=reset,
            priority=int(self.priority.value()),
            weight=self.weight.value(),
        )


class PlanSelection(QWidget):
    """Select directly on the host inventory grid and keep keys across searches and repopulation."""

    def __init__(self, tab, planner):
        super().__init__(tab.view)
        self.tab = tab
        self.planner = planner
        self.active = False
        self.selected = {}
        self.products = {int(key) for key in catalog().products}
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.label = Label("")
        self.all_visible = Button(tr("全选搜索结果"))
        self.all_visible.clicked.connect(self.select_visible)
        self.clear = Button(tr("清空选择"))
        self.clear.clicked.connect(self.clear_selection)
        self.cancel = Button(tr("取消"))
        self.cancel.clicked.connect(self.finish)
        self.next = Button(tr("设置计划"), variant="primary")
        self.next.clicked.connect(self.review)
        layout.addWidget(self.label, 1)
        for control in (self.all_visible, self.clear, self.cancel, self.next):
            layout.addWidget(control)
        tab.vBoxLayout.insertWidget(tab.vBoxLayout.indexOf(tab.pages), self)
        tab.grid.model().modelReset.connect(self.restore)
        tab.grid.model().rowsInserted.connect(self.restore)
        self.setVisible(False)
        self.update_count()

    def _grid(self):
        return self.tab.grid

    def _allowed(self):
        return self.products

    def update_count(self):
        self.next.setEnabled(bool(self.selected))
        self.label.setText(tr("已选物品") + f"  {len(self.selected)}")

    def start(self):
        if self.active:
            return
        tab = self.tab
        grid = self._grid()
        self.previous = tab.search.text()
        self.previous_mode = grid.selectionMode()
        self.active = True
        tab.tabs.set_current("inventory")
        grid.clearSelection()
        grid.setSelectionMode(grid.SelectionMode.MultiSelection)
        tab.search.clear()
        tab.search.setFocus()
        self.update_count()

    def restore(self, *_):
        if not self.active:
            return
        grid = self._grid()
        selection = grid.selectionModel()
        selection.clearSelection()
        for key in self.selected:
            index = grid.index_for_key(key)
            if index.isValid():
                selection.select(index, QItemSelectionModel.SelectionFlag.Select)

    def toggle(self, key):
        if key in self.selected:
            del self.selected[key]
        elif key in self._allowed():
            self.selected[key] = self.tab.names[key]
        self.restore()
        self.update_count()

    def select_visible(self):
        allowed = self._allowed()
        for key in self._grid().visible_keys():
            if key in allowed:
                self.selected[key] = self.tab.names[key]
        self.restore()
        self.update_count()

    def clear_selection(self):
        self.selected.clear()
        self._grid().clearSelection()
        self.update_count()

    def finish(self):
        if not self.active:
            return
        self.active = False
        self.clear_selection()
        self._grid().setSelectionMode(self.previous_mode)
        self.hide()
        self.tab.search.setText(self.previous)
        self.tab.tabs.set_current(TAB_KEY)

    def review(self):
        if not self.selected:
            return
        planner = self.planner
        dialog = AddPlanDialog(
            self,
            self.selected,
            planner.kind_filter.currentIndex() - 1 if 1 <= planner.kind_filter.currentIndex() <= 3 else 0,
        )
        try:
            if not dialog.exec():
                return
            entries = dialog.save(planner.plan_store)
            self.finish()
            planner.kind_filter.setCurrentIndex(dialog.kind.currentIndex() + 1)
            planner.table.scrollToBottom()
            planner.status.setText(f"{tr(_TYPE_LABELS[entries[0].plan_id])} · {len(entries)}")
        except (OSError, ValueError) as exc:
            self.tab.message.setText(str(exc))
        finally:
            dialog.deleteLater()


class SlotLimitDialog(Dialog):
    def __init__(self, parent, limits):
        super().__init__(parent, tr("物品单槽上限"), ok_text=tr("保存"), cancel_text=tr("取消"), width=540)
        self.limits = limits
        search = QLineEdit()
        search.setPlaceholderText(tr("搜索物品"))
        self.body.addWidget(search)
        self.items = QListWidget()
        self.items.setFixedHeight(220)
        for key in sorted(catalog().products, key=_item_display):
            cell = QListWidgetItem(item_icon(int(key)), _item_display(key))
            cell.setData(KEY, key)
            self.items.addItem(cell)
        self.body.addWidget(self.items)
        self.summary = Label("")
        self.body.addWidget(self.summary)
        self.amount = QSpinBox()
        self.amount.setRange(0, 99999)
        self.amount.setSpecialValueText(tr("自动"))
        self.body.addWidget(self.amount)
        self.body.addWidget(Label(tr("填 0 清除该物品的记录，重新学习。")))
        search.textChanged.connect(self.filter_items)
        self.items.currentItemChanged.connect(self.load_item)
        self.items.setCurrentRow(0)

    def filter_items(self, text):
        first = None
        for i in range(self.items.count()):
            cell = self.items.item(i)
            cell.setHidden(text.strip().casefold() not in cell.text().casefold())
            if not cell.isHidden() and first is None:
                first = cell
        if first is not None:
            self.items.setCurrentItem(first)

    def load_item(self, cell):
        self.amount.setEnabled(cell is not None)
        self.summary.setText("")
        if cell is None:
            return
        key = cell.data(KEY)
        self.amount.setValue(self.limits.data["manual"].get(key, 0))
        observed = [
            f"{HomeBuilding(k.split(':')[0]).display_name}  {value} ({hits}/2)"
            for k, (value, hits) in self.limits.data["observed"].items()
            if k.endswith(":" + key)
        ]
        self.summary.setText(cell.text() + "   " + " · ".join(observed))

    def save(self):
        cell = self.items.currentItem()
        if cell is not None and not cell.isHidden():
            self.limits.set_manual(cell.data(KEY), self.amount.value())


class SettingsSection(QWidget):
    """Render a subset of the framework's controls against the original task config."""

    def __init__(self, keys, parent):
        super().__init__(parent)
        self.keys = keys
        self.config = None
        self.editors = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        header = QHBoxLayout()
        header.addWidget(Label(tr("排产设置") if keys == PRODUCTION_KEYS else tr("等待间隙穿插"), "strong"))
        header.addStretch()
        self.reset = Button(tr("重置本组设置"), variant="subtle")
        self.reset.clicked.connect(self._reset)
        header.addWidget(self.reset)
        layout.addLayout(header)

    def bind(self, task):
        config = getattr(task, "config", None)
        if config is None or not callable(getattr(config, "get_default", None)):
            return
        if config is self.config:
            for editor in self.editors.values():
                editor.update_value()
            return
        body = QWidget()
        body.setObjectName("scrollContents")
        rows = QVBoxLayout(body)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.setSpacing(0)
        self.editors = {}
        for key in self.keys:
            editor = config_editor(task.config_type, task.config_description, config, key, config.get(key), task)
            editor.title_label.setText(tr({"自动孵化": "收蛋", "单槽上限": "默认单槽上限"}.get(key, key)))
            editor.set_first(not self.editors)
            rows.addWidget(editor)
            self.editors[key] = editor
        rows.addStretch(1)
        if (layout := self.layout()) is not None:
            layout.addWidget(body)
        self.config = config

    def _reset(self):
        if self.config is None:
            return
        for key, editor in self.editors.items():
            self.config[key] = self.config.get_default(key)
            editor.update_value()


class StepsPage(QWidget):
    """The GUI polls one immutable snapshot. It never reads a live engine queue."""

    def __init__(self, parent):
        super().__init__(parent)
        self.preview = None
        self.last = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.headline = Label(tr("尚未启动"), "strong", word_wrap=True)
        layout.addWidget(self.headline)
        self.table = Table(0, 4)
        self.table.setEditTriggers(self.table.EditTrigger.NoEditTriggers)
        self.table.setHorizontalHeaderLabels([tr(t) for t in ("状态", "执行步骤", "最终目标", "时间 / 说明")])
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.verticalHeader().hide()
        layout.addWidget(self.table, 1)

    @staticmethod
    def production(building, item, count, instance=None):
        try:
            name = HomeBuilding(building).display_name
        except ValueError:
            name = building
        if instance is not None:
            name += f" #{instance + 1}"
        return f"{name} · {_item_display(item)} ×{count}"

    def describe(self, step):
        a = step.action
        p = a.params
        if a.behavior == "produce":
            return self.production(a.module, p["item"], p["quantity"], p.get("instance"))
        if a.behavior == "submit":
            return f"{tr('交付订单')} · {_item_display(p['item'])} ×{p['quantity']}"
        if a.module == "forge":
            return f"{HomeBuilding.FORGE.display_name} · {tr('装备制作')}"
        label = {
            ("production", "collect"): "收取生产成品",
            ("home", "collect"): "收菜",
            ("hatch", "collect"): "收蛋",
            ("hatch", "incubate"): "自动孵蛋",
            ("ranch", "collect"): "收牧场",
            ("shop", "buy_seeds"): "自动买种子",
            ("farm", "add_seeds"): "自动添加种子",
        }.get((a.module, a.behavior), a.behavior)
        return tr(label)

    def render_task(self, task):
        progress = getattr(task, "progress", None)
        paused = getattr(task, "paused", False) is True
        if paused or getattr(task, "enabled", False) is True:
            self.preview = None
        if self.preview is not None:
            view = self.preview
        elif isinstance(progress, RunProgress):
            view = progress.view
        else:
            if self.last:
                self.last = None
                self.table.setRowCount(0)
                self.headline.setText(tr("尚未启动"))
            return
        if self.last and self.last[0] is view and self.last[1] == paused:
            return
        self.last = view, paused
        phases = {
            "preview": "预览排程",
            "starting": "正在启动",
            "inventory": "正在扫描背包",
            "orders": "正在读取订单",
            "collecting": "正在收取家园产物",
            "scanning": "正在核对库存和建筑空位",
            "planning": "正在计算生产计划",
            "scheduled": "正在调度",
            "executing": "正在执行",
            "waiting": "等待生产完成" if view.running else "等待原料或空位",
            "empty": "没有待执行的请求",
            "extra": "正在加产绿箭头商品",
            "finished": "本轮已结束",
            "interrupted": "运行中断",
            "unverified": "有批次尚未核实入包，请检查游戏后更新库存。",
        }
        title = tr("暂停" if paused else phases[view.phase])
        if view is self.preview:
            title += " · " + tr("基于上次库存与建筑记录的模拟排程，不含实时订单与绿箭头价格。")
        if view.current:
            title += " · " + self.describe(view.current)
        if view.reason and view.reason != "all demands settled":
            title += " · " + tr({"waiting for confirmed supply": "等待原料或空位"}.get(view.reason, view.reason))
        self.headline.setText(title)
        rows = []

        def add(step, status, note=""):
            target = "、".join(_item_display(k) for k in step.targets)
            rows.append((tr(status), self.describe(step), target or "—", note or "—"))

        if view.current:
            add(view.current, "暂停" if paused else "正在执行")
        measured = dict(view.measured)
        for due, key, item, count, building, slot in view.running:
            prefix = slot.split(":")[0] if slot else ""
            instance = int(prefix.rsplit("#", 1)[1]) if "#" in prefix else None
            rows.append(
                (
                    tr("制作中") + (f" · {measured[key]}" if key in measured else ""),
                    self.production(building, item, count, instance),
                    "—",
                    tr("预计完成") + due.strftime(" %H:%M:%S"),
                )
            )
        for item, count, building, _slot in view.ready:
            rows.append((tr("预计可收取"), self.production(building, item, count), "—", tr("待核对")))
        if view.phase != "finished":
            times = {
                s.action.id: f"{start:%m-%d %H:%M:%S} → {end:%m-%d %H:%M:%S}"
                if start.date() != end.date()
                else f"{start:%m-%d %H:%M:%S} → {end:%H:%M:%S}"
                for s, start, end in view.timeline
            }
            if view.timeline and not view.incomplete:
                finish = max([end for _, _, end in view.timeline] + [batch[0] for batch in view.running])
                self.headline.setText(title + " · " + tr("预计完成") + finish.strftime(" %m-%d %H:%M:%S"))
            queued_ids = {s.action.id for s in view.planned}
            if view.current:
                queued_ids.add(view.current.action.id)
            for n, step in enumerate(view.planned, 1):
                note = times.get(step.action.id, "、".join(step.action.params.get("seeds", ())))
                add(step, f"#{n}", note)
            for step, _, _ in view.timeline:
                if step.action.id not in queued_ids:
                    add(step, "预计排程", times[step.action.id])
            if view.incomplete:
                self.headline.setText(title + " · " + tr("仅显示可推演的排程"))
            for item, count, target in (
                view.deferred if view is self.preview or not view.timeline or view.incomplete else ()
            ):
                rows.append(
                    (
                        tr("待条件满足"),
                        f"{_item_display(item)} ×{count}",
                        _item_display(target),
                        tr("等待原料或空位"),
                    )
                )
            for step in view.daily:
                add(step, "等待空档", "、".join(step.action.params.get("seeds", ())))
        for item, count, target in view.shortages:
            rows.append((tr("原材料不足"), f"{_item_display(item)} ×{count}", _item_display(target), tr("待条件满足")))
        for item, count in view.remaining:
            rows.append(
                (
                    tr("未下发"),
                    "—",
                    f"{_item_display(item)} ×{count}",
                    tr("本轮未完成" if view.phase == "finished" else "含排队中的数量"),
                )
            )
        for key, count in view.received:
            rows.append((tr("已收取"), f"{_item_display(str(key))} ×{count}", "—", "—"))
        for step in view.history:
            result = step.result
            label = {
                "SUCCESS": "已投产" if step.action.behavior == "produce" else "已完成",
                "FAILED": "失败",
                "UNKNOWN": "待核对",
                "PARTIAL": "部分投产",
            }[result.status]
            note = step.at.strftime("%H:%M:%S")
            if result.status == "PARTIAL":
                note += f" · {tr('已投产')} ×{result.confirmed}"
            if result.reason:
                note += " · " + result.reason
            add(step, label, note)
        self.table.setRowCount(len(rows))
        for row, values in enumerate(rows):
            for col, text in enumerate(values):
                cell = QTableWidgetItem(text)
                cell.setToolTip(text)
                self.table.setItem(row, col, cell)


class PlansPage(QWidget):
    """Saved plans and controls for the active run."""

    def __init__(self, task_getter, parent=None, *, plan_store: PlanStore | None = None):
        super().__init__(parent)
        self.host = None
        self.steps = StepsPage(self)
        self.step_pause = Button(tr("暂停"))
        self.step_pause.clicked.connect(self._pause_or_resume)
        self.step_stop = Button(tr("停止"), variant="danger")
        self.step_stop.clicked.connect(lambda: stop_task(self._task_getter()))
        self._task_getter = task_getter
        self.plan_store = plan_store or PlanStore()
        self.selection: PlanSelection | None = None
        self._row_refs: list[tuple[str, str]] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        header = QHBoxLayout()
        self.views = TabStrip("pill")
        self.views.add_tab(LIST_KEY, tr("计划列表"))
        self.views.add_tab(STEPS_KEY, tr("执行进度"))
        header.addWidget(self.views)
        header.addStretch(1)
        self.settings_button = Button(tr("设置"), icon="gear")
        self.settings_button.clicked.connect(self._settings)
        header.addWidget(self.settings_button)
        self.preview_button = Button(tr("预览排程"))
        self.preview_button.clicked.connect(self._preview)
        header.addWidget(self.preview_button)
        self.start_button = Button(tr("启动规划"), icon="play", variant="primary")
        self.start_button.clicked.connect(lambda: self._start())
        header.addWidget(self.start_button)
        self.pause_button = Button(tr("暂停"))
        self.pause_button.clicked.connect(lambda: self._task_getter().pause())
        header.addWidget(self.pause_button)
        self.stop_button = Button(tr("停止"), variant="danger")
        self.stop_button.clicked.connect(lambda: stop_task(self._task_getter()))
        header.addWidget(self.stop_button)
        layout.addLayout(header)

        self.extra_card = Card(look="inset")
        extra = QHBoxLayout(self.extra_card)
        extra.setContentsMargins(12, 7, 12, 7)
        self.extra_toggle = QCheckBox(tr("绿箭头商品加产"))
        emphasis = self.extra_toggle.font()
        emphasis.setBold(True)
        self.extra_toggle.setFont(emphasis)
        self.extra_limit = QSpinBox()
        self.extra_limit.setRange(1, 2_000_000_000)
        self.extra_limit.setGroupSeparatorShown(True)
        self.extra_limit.setValue(10000)
        self.extra_limit.setMinimumWidth(145)
        self.extra_limit.setKeyboardTracking(False)
        self.extra_status = Label("", "strong")
        extra.addWidget(self.extra_toggle)
        extra.addWidget(Label(tr("预计售价上限")))
        extra.addWidget(self.extra_limit)
        extra.addSpacing(12)
        extra.addWidget(self.extra_status)
        extra.addStretch(1)
        hint = tr("可单独启动，也可用计划预留后的剩余材料和空槽并行加产。优先选择稀缺材料收益高的商品，不自动出售。")
        self.extra_card.setToolTip(hint)
        self.extra_toggle.setToolTip(hint)
        layout.addWidget(self.extra_card)
        self.extra_toggle.toggled.connect(self._save_extra)
        self.extra_limit.valueChanged.connect(self._save_extra)
        self._extra_config = None

        self.stack = QStackedWidget()
        layout.addWidget(self.stack, 1)
        plans = QWidget()
        self.stack.addWidget(plans)
        self.stack.addWidget(self.steps)
        self.views.current_changed.connect(self._switch_view)
        listing = QVBoxLayout(plans)
        listing.setContentsMargins(0, 0, 0, 0)
        toolbar = QHBoxLayout()
        self.add_button = Button(tr("添加计划"), icon="plus")
        self.delete_button = Button(tr("删除"))
        self.delete_button.clicked.connect(self._delete_selected)
        self.kind_filter = ComboBox([tr("全部类型"), *map(tr, _TYPE_LABELS.values()), tr("终端")])
        self.kind_filter.currentIndexChanged.connect(self._filter_rows)
        toolbar.addWidget(self.add_button)
        toolbar.addWidget(self.delete_button)
        toolbar.addWidget(self.kind_filter)
        toolbar.addStretch()
        self.summary = Label("", "secondary", word_wrap=True)
        toolbar.addWidget(self.summary)
        listing.addLayout(toolbar)

        self.table = Table(0, 9)
        self.table.verticalHeader().hide()
        self.table.setWordWrap(True)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.setEditTriggers(self.table.EditTrigger.NoEditTriggers)
        self.table.cellDoubleClicked.connect(self._edit_plan)
        self.table.setHorizontalHeaderLabels(
            [
                tr(t)
                for t in ("类型", "物品", "已完成 / 目标", "剩余未完成", "重置规则", "状态", "优先级", "权重", "启用")
            ]
        )
        listing.addWidget(self.table, 1)

        self.status = Label("", "secondary", word_wrap=True)
        listing.addWidget(self.status)

        self.manual_bar = QWidget(self)
        controls = QHBoxLayout(self.manual_bar)
        controls.setContentsMargins(0, 0, 0, 0)
        self.manual_kind = ComboBox([tr("收取生产成品"), tr("收牧场"), tr("收蛋")])
        controls.addWidget(self.manual_kind)
        self.manual_button = Button(tr("插入动作"))
        self.manual_button.clicked.connect(self._request_action)
        controls.addWidget(self.manual_button)
        footer = QHBoxLayout()
        footer.addWidget(self.manual_bar)
        self.step_status = Label("", "secondary", word_wrap=True)
        footer.addWidget(self.step_status, 1)
        footer.addWidget(self.step_pause)
        footer.addWidget(self.step_stop)
        if isinstance(steps_layout := self.steps.layout(), QVBoxLayout):
            steps_layout.addLayout(footer)
        self._tickets = {}
        self._poll = QTimer(self)
        self._poll.timeout.connect(self._sync_requests)
        self._poll.start(300)
        self._sync_requests()
        self.refresh()

    def _switch_view(self, key):
        if key == STEPS_KEY:
            self.stack.setCurrentWidget(self.steps)
            self.steps.render_task(self._task_getter())
        else:
            self.stack.setCurrentIndex(0)
            self.refresh()

    def show_steps(self):
        if self.host:
            self.host.tabs.set_current(TAB_KEY)
        self.views.set_current(STEPS_KEY)
        self.steps.render_task(self._task_getter())

    def _request_action(self):
        requests = getattr(self._task_getter(), "action_requests", None)
        if not isinstance(requests, ActionRequests):
            return
        try:
            ticket = requests.submit(*MANUAL_ACTIONS[self.manual_kind.currentIndex()])
        except RuntimeError:
            self._sync_requests()
            return
        name = self.manual_kind.currentText()
        self._tickets[ticket] = name
        self.step_status.setText(f"{name} · {tr('已排队')}")

    def _save_extra(self):
        if self._extra_config is not None:
            self._extra_config["额外售价上限"] = self.extra_limit.value() if self.extra_toggle.isChecked() else 0
        self._sync_requests()

    def _pause_or_resume(self):
        task = self._task_getter()
        if task is not None:
            if task.paused:
                self._start()
            else:
                task.pause()

    def _sync_requests(self):
        task = self._task_getter()
        running = isinstance(getattr(task, "action_requests", None), ActionRequests)
        paused = task is not None and task.paused is True
        pending = task is not None and start_pending(task)
        active = running or (task is not None and task.enabled is True)
        self.preview_button.setEnabled(not (active or pending or paused))
        if active or pending or paused:
            self.steps.preview = None
        if self.steps.isVisible():
            self.steps.render_task(task)
        config = getattr(task, "config", None)
        if config is not None and config is not self._extra_config:
            self._extra_config = config
            amount = int(config.get("额外售价上限") or 0)
            self.extra_toggle.blockSignals(True)
            self.extra_limit.blockSignals(True)
            self.extra_toggle.setChecked(amount > 0)
            self.extra_limit.setValue(amount if amount > 0 else 10000)
            self.extra_toggle.blockSignals(False)
            self.extra_limit.blockSignals(False)
        editable = config is not None and not active and not pending
        self.extra_toggle.setEnabled(editable)
        self.extra_limit.setEnabled(editable and self.extra_toggle.isChecked())
        self.extra_status.setText(
            tr("加产预计售价 {amount}/{limit}").format(
                amount=f"{getattr(task, 'extra_total', 0):,}", limit=f"{self.extra_limit.value():,}"
            )
            if self.extra_toggle.isChecked()
            else tr("已关闭")
        )
        if getattr(self, "was_active", False) and not active and not pending:
            self.refresh()
        self.was_active = active or pending
        self.manual_bar.setVisible(running)
        self.start_button.setText(tr("继续运行") if paused else tr("启动规划"))
        self.start_button.setVisible(not active or paused)
        blocked = self.host is not None and self.host._orders_locked()
        self.start_button.setEnabled(not pending and (paused or (not active and not blocked)))
        self.pause_button.setVisible(active and not paused)
        self.stop_button.setVisible(active or pending)
        self.step_pause.setVisible(active and not pending)
        self.step_pause.setText(tr("继续运行") if paused else tr("暂停"))
        self.step_stop.setVisible(active or pending)
        for ticket, name in tuple(self._tickets.items()):
            if not ticket.done():
                continue
            del self._tickets[ticket]
            if ticket.cancelled():
                text = tr("已取消")
            elif error := ticket.exception():
                text = str(error)
            else:
                result = ticket.result()
                text = tr("已完成") if result.status == "SUCCESS" else result.reason or result.status
            self.step_status.setText(f"{name} · {text}")

    def _account(self) -> str:
        task = self._task_getter()
        config = getattr(task, "config", None) if task is not None else None
        if self.host is not None and hasattr(self.host, "state"):
            try:
                return resolve_home_account(self.host.state, config)
            except ValueError:
                pass
        if config is not None:
            return str(config.get("账号标识") or "default").strip() or "default"
        return "default"

    def refresh(self) -> None:
        self.table.setRowCount(0)
        self._row_refs.clear()
        account = self._account()
        progress_doc = self.plan_store.read_progress(account)
        progress = progress_doc.get("demands", {})
        entries = self.plan_store.all_entries()
        now = datetime.now()
        for entry in entries:
            completed, remaining = _display_progress(entry, progress.get(entry.demand_id), now)
            if remaining == 0:
                state_text = "已完成"
            elif completed > 0:
                state_text = "进行中"
            else:
                state_text = "未开始"
            row = self.table.rowCount()
            self.table.insertRow(row)
            kind_label = _TYPE_LABELS.get(entry.plan_id, entry.plan_id)
            self.table.setItem(row, 0, QTableWidgetItem(tr(kind_label)))
            self.table.setItem(row, 1, QTableWidgetItem(_item_display(entry.item)))
            self.table.setItem(row, 2, QTableWidgetItem(f"{completed} / {entry.quantity}"))
            self.table.setItem(row, 3, QTableWidgetItem(str(remaining)))
            self.table.setItem(row, 4, QTableWidgetItem(_format_reset(entry.reset)))
            self.table.setItem(row, 5, QTableWidgetItem(tr(state_text)))
            self.table.setItem(row, 6, QTableWidgetItem(str(entry.priority)))
            self.table.setItem(row, 7, QTableWidgetItem(str(entry.weight)))
            enabled = QCheckBox()
            enabled.setChecked(entry.enabled)
            enabled.toggled.connect(lambda checked, e=entry: self._set_enabled(e.plan_id, e.demand_id, checked))
            self.table.setCellWidget(row, 8, enabled)
            self._row_refs.append((entry.plan_id, entry.demand_id))

        if self.host and self.selection is not None:
            for req in self.host.state.pending:
                if queue_owned(req) or req.item not in self.selection.products:
                    continue
                row = self.table.rowCount()
                self.table.insertRow(row)
                values = (
                    tr("终端"),
                    _item_display(str(req.item)),
                    f"{req.done} / {req.quantity}",
                    str(req.remaining),
                    "—",
                    tr("进行中") if req.done else tr("未开始"),
                    "—",
                    "—",
                )
                self.table.setItem(row, 8, QTableWidgetItem("—"))
                for column, text in enumerate(values):
                    self.table.setItem(row, column, QTableWidgetItem(text))
                self._row_refs.append(("terminal", str(req.item)))
        width = 230
        metrics = self.table.fontMetrics()
        for row in range(self.table.rowCount()):
            if (cell := self.table.item(row, 1)) is not None:
                cell.setToolTip(cell.text())
                width = max(width, metrics.horizontalAdvance(cell.text()) + 48)
            if (duration_cell := self.table.item(row, 4)) is not None:
                duration_cell.setToolTip(duration_cell.text())
        self.table.setColumnWidth(1, min(width, 410))
        self._filter_rows()
        updated_at = progress_doc.get("updated_at") or tr("尚未运行")
        self.summary.setText(tr("已保存 {count} 项 · 更新于 {time}").format(count=len(entries), time=updated_at))

    def _set_enabled(self, plan_id, demand_id, checked):
        try:
            if self.plan_store.set_enabled(plan_id, demand_id, checked):
                self.status.setText(tr("已启用") if checked else tr("已停用"))
                return
            self.status.setText(tr("计划不存在"))
        except (ValueError, OSError) as exc:
            self.status.setText(str(exc))
        self.refresh()

    def _preview(self):
        task = self._task_getter()
        try:
            self.steps.preview = self._simulate(getattr(task, "config", None) or {})
        except (ValueError, OSError) as exc:
            self.status.setText(str(exc))
            return
        self.steps.render_task(task)
        self.show_steps()

    def _simulate(self, config):
        if self.host is None:
            raise ValueError("Host not initialized")
        state = self.host.state
        account = resolve_home_account(state, config)
        limits = self.plan_store.slot_limits(account)
        limit = int(config.get("单槽上限") or 99999)
        index = catalog()
        now = datetime.now()
        saved = self.plan_store.read_progress(account)
        plans, rules = plan_sources(state, index, self.plan_store, config)
        ledger = Ledger(account, plans, now, self.plan_store.progress_root, preview=True)
        ctx, _ = build_plan_context(
            state, index, ledger, state.stock, limits, limit, now, rules=rules, buildings=saved.get("buildings", {})
        )
        output = DefaultPlanner().plan(
            PlanInput(ctx, slot_limits=limits, rates=saved.get("rates", {}), timings=saved.get("visit_seconds", {}))
        )
        demands = {d.id: d for d in ctx.demands}

        def step(action):
            return Step(action, tuple(dict.fromkeys(demands[s.demand].item for s in action.shares)))

        return RunView(
            "preview",
            timeline=tuple((step(r.action), r.start, r.end) for r in output.timeline_rows),
            incomplete=output.timeline_incomplete,
            shortages=output.shortages,
            deferred=output.deferred,
        )

    def _filter_rows(self):
        self.table.setCurrentCell(-1, -1)
        for row in range(self.table.rowCount()):
            kind_cell = self.table.item(row, 0)
            self.table.setRowHidden(
                row,
                self.kind_filter.currentIndex() > 0
                and kind_cell is not None
                and kind_cell.text() != self.kind_filter.currentText(),
            )

    def _edit_plan(self, row, column):
        plan_id, key = self._row_refs[row]
        if column == 8 or plan_id not in _TYPE_LABELS:
            return
        entry = next((e for e in self.plan_store.load_entries(plan_id) if e.demand_id == key), None)
        if not entry:
            self.refresh()
            return
        dialog = Dialog(self, _item_display(entry.item), ok_text=tr("保存"), cancel_text=tr("取消"))
        form = QFormLayout()
        quantity = NumberBox(entry.quantity, 1, MAX_QUANTITY)
        quantity.setEnabled(plan_id == PLAN_ONCE)
        priority = NumberBox(entry.priority, -99999, 99999)
        weight = NumberBox(entry.weight, 0.01, 99999, decimals=2)
        form.addRow(tr("生产数量"), quantity)
        form.addRow(tr("优先级"), priority)
        form.addRow(tr("权重"), weight)
        dialog.body.addLayout(form)
        try:
            if dialog.exec():
                self.plan_store.update_settings(entry, int(quantity.value()), int(priority.value()), weight.value())
                self.refresh()
        except (OSError, ValueError) as exc:
            self.status.setText(str(exc))
        finally:
            dialog.deleteLater()

    def _delete_selected(self) -> None:
        row = self.table.currentRow()
        if row < 0 or row >= len(self._row_refs):
            self.status.setText(tr("请先选中一条计划。"))
            return
        plan_id, demand_id = self._row_refs[row]
        if plan_id == "terminal":
            if self.host is not None:
                self.host.tabs.set_current("details")
            return
        if self.plan_store.remove_demand(plan_id, demand_id):
            self.status.setText(tr("已删除计划：{id}").format(id=demand_id))
            self.refresh()

    def _settings(self):
        dialog = Dialog(self, tr("智能规划设置"), ok_text=tr("关闭"), width=620)
        dialog.set_cancel_visible(False)
        scroll = QScrollArea()
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setFixedHeight(max(120, min(580, self.window().height() - 180)))
        body = QWidget()
        body.setObjectName("scrollContents")
        sections = QVBoxLayout(body)
        sections.setContentsMargins(0, 0, 8, 0)
        task = self._task_getter()
        production = SettingsSection(PRODUCTION_KEYS, body)
        production.bind(task)
        sections.addWidget(production)
        limits = Button(tr("物品单槽上限"))

        def edit_limits():
            editor = SlotLimitDialog(dialog, self.plan_store.slot_limits(self._account()))
            try:
                if editor.exec():
                    editor.save()
            finally:
                editor.deleteLater()

        limits.clicked.connect(edit_limits)
        sections.addWidget(limits)
        sections.addSpacing(8)
        daily = SettingsSection(DAILY_KEYS, body)
        daily.bind(task)
        sections.addWidget(daily)
        sections.addStretch()
        scroll.setWidget(body)
        dialog.body.addWidget(scroll)
        try:
            dialog.exec()
            self.refresh()
        finally:
            dialog.deleteLater()

    def _start(self, *, terminal_only=False) -> None:
        task = self._task_getter()
        if task is None:
            self.status.setText(tr("未找到家园智能规划任务实例。"))
            return
        try:
            if task.paused is not True:
                if task.enabled is True or start_pending(task):
                    self.show_steps()
                    return
                if self.host and not self.host._ready():
                    return
                task.pending_plan = "terminal" if terminal_only else True
            self.steps.preview = None
            start_task(task, self)
            self.show_steps()
            self.status.setText(tr("已提交并行规划任务（完成后自动刷新进度）。"))
        except Exception as exc:
            task.pending_plan = None
            self.status.setText(tr("启动失败：{error}").format(error=exc))
            if self.host:
                self.host.message.setText(self.status.text())


def install_planner(tab, task_getter, plan_store):
    page = PlansPage(task_getter, tab.pages, plan_store=plan_store)
    page.host = tab
    tab.tabs.add_tab(TAB_KEY, tab.tr("智能规划"))
    tab.pages.addWidget(page)
    page.selection = PlanSelection(tab, page)
    page.add_button.clicked.connect(page.selection.start)
    return page
