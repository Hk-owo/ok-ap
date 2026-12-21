"""Backpack browser, crafting monitor and replenishment rules."""

from collections import defaultdict
from collections.abc import Callable
from datetime import datetime

from ok import Icon
from ok.ui.qt.kit.buttons import Button
from ok.ui.qt.kit.dialogs import Dialog
from ok.ui.qt.kit.icons import icon
from ok.ui.qt.kit.inputs import ComboBox, NumberBox
from ok.ui.qt.kit.labels import Label
from ok.ui.qt.kit.table import Table
from ok.ui.qt.kit.tabs import TabItem, TabStrip
from ok.ui.qt.kit.theme import theme
from ok.ui.qt.tasks.tasks_page import start_pending, start_task, stop_task, task_status
from ok.ui.qt.widget.CustomTab import CustomTab
from PySide6.QtCore import QEvent, QSize, Qt, QTimer
from PySide6.QtWidgets import (
    QAbstractItemView,
    QBoxLayout,
    QCheckBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QSizePolicy,
    QStackedWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.data.home_forging import (
    EQUIPMENT_OPTION_GROUPS,
    EQUIPMENT_RARITIES,
    EQUIPMENT_SLOTS,
    EQUIPMENT_TARGETS_BY_ID,
    forging_recipe_label,
)
from src.data.home_orders import (
    BACKPACK_ITEMS,
    FOOD_PRIORITIES,
    ITEM_BAG_CATEGORIES,
    ITEM_RARITIES,
    TERMINAL_BUILDINGS,
    TERMINAL_RECIPES,
    stock_count,
)
from src.data.home_tabs import PARTICLES
from src.data.lang import get_lang_accessor
from src.gui.home_item_grid import (
    KEY,
    EquipmentGrid,
    ItemGrid,
    SearchableChoiceBox,
    backpack_item_names,
    build_recipe_choices,
    equipment_item_names,
    forging_recipe_icon,
    format_graded_name,
    item_grade,
    item_icon,
    priority_names,
    warm_pinyin_async,
)
from src.home.home_terminal import HomeTerminal, StateSnapshot, home_terminal
from src.home.planner import Plan
from src.home.terminal import (
    MAX_EQUIP_QUANTITY,
    MAX_QUANTITY,
    MIN_EQUIP_QUANTITY,
    STATUS_CRAFTING,
    STATUS_INSUFFICIENT_MATERIALS,
    STATUS_RECIPE_LOCKED,
    STATUS_RECIPE_NOT_FOUND,
    STATUS_UNCERTAIN,
    CraftRequest,
    Rule,
    TerminalState,
)
from src.tasks.onetime.home_inventory_task import HomeInventoryTask, HomeProductionTask

_DANGER_EQUIP_STATUSES = frozenset({STATUS_INSUFFICIENT_MATERIALS, STATUS_RECIPE_LOCKED, STATUS_RECIPE_NOT_FOUND})
_WARNING_EQUIP_STATUSES = frozenset({STATUS_UNCERTAIN})


def _restore_default_cursors(parent):
    # Keep the UI kit's hand cursor on navigation tabs.
    for widget in parent.findChildren(QWidget):
        if not isinstance(widget, TabItem) and widget.cursor().shape() == Qt.CursorShape.PointingHandCursor:
            widget.unsetCursor()


def _table(*headers):
    table = Table(0, len(headers))
    table.setHorizontalHeaderLabels(list(headers))
    table.verticalHeader().hide()
    table.verticalHeader().setDefaultSectionSize(46)
    table.setIconSize(QSize(32, 32))
    table.setWordWrap(False)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    header = table.horizontalHeader()
    header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
    header.setMinimumSectionSize(96)
    return table


def _row(table, key, name, *values, role=None, role_column: int | None = None):
    row = table.rowCount()
    table.insertRow(row)
    target_role_col = len(values) if role_column is None else role_column
    for column, value in enumerate((name, *values)):
        item = QTableWidgetItem(str(value))
        item.setData(KEY, key)
        item.setToolTip(str(value))
        if not column and (
            key == PARTICLES or key in BACKPACK_ITEMS or key in FOOD_PRIORITIES or key in EQUIPMENT_TARGETS_BY_ID
        ):
            item.setIcon(item_icon(key))
        if column:
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        if role and column == target_role_col:
            item.setForeground(theme.color(role))
        table.setItem(row, column, item)


def _cell_button(button: Button) -> QWidget:
    cell = QWidget()
    layout = QHBoxLayout(cell)
    layout.setContentsMargins(6, 0, 6, 0)
    layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
    layout.addWidget(button)
    return cell


class _BoundNumberBox(NumberBox):
    """NumberBox whose side buttons jump to MIN and the currently craftable MAX."""

    def __init__(
        self,
        value: int,
        minimum: int,
        maximum: int,
        max_value: Callable[[], int],
        *,
        before_max: Callable[[], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        self._max_value = max_value
        self._before_max = before_max
        self._target_max = 0
        super().__init__(value, minimum, maximum, parent=parent)
        self._spin.setKeyboardTracking(True)
        self.minus_button.clicked.disconnect(self._spin.stepDown)
        self.plus_button.clicked.disconnect(self._spin.stepUp)
        for button, label, handler in (
            (self.minus_button, "MIN", self._set_min),
            (self.plus_button, "MAX", self._set_max),
        ):
            button.set_icon(None)
            button.setText(label)
            button.setAutoRepeat(False)
            button.clicked.connect(handler)
        self._sync_button_widths()
        self.refresh_bounds()

    def _sync_button_widths(self) -> None:
        if not hasattr(self, "minus_button") or not hasattr(self, "plus_button"):
            return
        side_width = max(64, self.minus_button.sizeHint().width(), self.plus_button.sizeHint().width())
        for button in (self.minus_button, self.plus_button):
            button.setFixedHeight(34)
            button.setMinimumWidth(side_width)

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() in (
            QEvent.Type.FontChange,
            QEvent.Type.StyleChange,
            QEvent.Type.Polish,
            QEvent.Type.ParentChange,
        ):
            self._sync_button_widths()

    def _set_min(self) -> None:
        self.setValue(int(self._spin.minimum()))

    def _set_max(self) -> None:
        if self._before_max is not None:
            self._before_max()
        self.refresh_bounds()
        if self._target_max >= int(self._spin.minimum()):
            self.setValue(self._target_max)

    def refresh_bounds(self) -> None:
        self._target_max = max(0, min(int(self._spin.maximum()), int(self._max_value())))
        self._sync_buttons()

    def _sync_buttons(self) -> None:
        value = int(self._spin.value())
        minimum = int(self._spin.minimum())
        self.minus_button.setEnabled(self.isEnabled() and value > minimum)
        self.plus_button.setEnabled(self.isEnabled() and self._target_max >= minimum and value != self._target_max)


class HomeTerminalTab(CustomTab):
    name = "家园终端"
    icon = Icon.GAME
    add_after_default_tabs = False

    def __init__(self, store=None, *, terminal: HomeTerminal | None = None):
        super().__init__()
        if terminal is not None:
            self.terminal = terminal
        elif store is None:
            self.terminal = home_terminal
        elif isinstance(store, HomeTerminal):
            self.terminal = store
        else:
            self.terminal = HomeTerminal(store)
        self.state = TerminalState()
        self._state_version: int | None = None
        self._updating = None
        self._was_owned = False
        self._was_task_active = False
        self._production_started = False
        self._completed_before_update = 0
        self._refresh_open_dialog: Callable[[], None] | None = None
        self._initialized = False
        self._pinyin_warmed = False
        self._dirty = {"inventory": True, "equipment": True, "details": True, "rules": True}
        self.names = backpack_item_names(self)
        self.names.update(priority_names(self))
        self.equip_names = equipment_item_names(self)
        self.vBoxLayout.setSpacing(12)
        self.tabs = TabStrip("underline")
        self.tabs.add_tab("inventory", self.tr("道具"))
        self.tabs.add_tab("equipment", self.tr("装备"))
        self.tabs.add_tab("details", self.tr("制作详情"))
        self.tabs.add_tab("rules", self.tr("请求管理"))
        self.refresh = Button(self.tr("更新背包库存"), icon="refresh")
        self.refresh.clicked.connect(lambda: self._launch(True))
        self.stop = Button(self.tr("停止"), variant="danger")
        self.stop.clicked.connect(self._stop)
        self.continue_button = Button(self.tr("制作"), variant="primary")
        self.continue_button.clicked.connect(lambda: self._launch(False))
        tabs_layout = self.tabs.layout()
        assert isinstance(tabs_layout, QBoxLayout)
        for action_button in (self.refresh, self.stop, self.continue_button):
            tabs_layout.addWidget(action_button, 0, Qt.AlignmentFlag.AlignTop)
        self.add_widget(self.tabs)

        self.toolbar = QWidget()
        toolbar = QHBoxLayout(self.toolbar)
        toolbar.setContentsMargins(0, 0, 0, 0)
        self.search = QLineEdit()
        self.search.setClearButtonEnabled(True)
        self.search.addAction(icon("search"), QLineEdit.ActionPosition.LeadingPosition)
        toolbar.addWidget(self.search, 1)
        self.item_category = ComboBox()
        self.item_category.addItem(self.tr("全部分类"), ())
        for category_name, category_tabs in ITEM_BAG_CATEGORIES:
            self.item_category.addItem(self.tr(category_name), category_tabs)
        toolbar.addWidget(self.item_category)
        self.item_building = ComboBox()
        self.item_building.addItem(self.tr("全部建筑"), "")
        for building in TERMINAL_BUILDINGS:
            self.item_building.addItem(self.tr(building.display_name), building.value)
        toolbar.addWidget(self.item_building)
        self.item_rarity = ComboBox()
        self.item_rarity.addItem(self.tr("全部稀有度"), None)
        for rarity_id, rarity_name in ITEM_RARITIES.items():
            self.item_rarity.addItem(self.tr(rarity_name), rarity_id)
        toolbar.addWidget(self.item_rarity)
        self.equip_group = ComboBox()
        self.equip_group.addItem(self.tr("全部套装"), "")
        for group_name in dict.fromkeys(g for sub in EQUIPMENT_OPTION_GROUPS.values() for g in sub):
            self.equip_group.addItem(self.tr(group_name), group_name)
        toolbar.addWidget(self.equip_group)
        self.equip_slot = ComboBox()
        self.equip_slot.addItem(self.tr("全部部位"), 0)
        for slot_id, slot_name in EQUIPMENT_SLOTS.items():
            self.equip_slot.addItem(self.tr(slot_name), slot_id)
        toolbar.addWidget(self.equip_slot)
        self.equip_rarity = ComboBox()
        self.equip_rarity.addItem(self.tr("全部稀有度"), 0)
        for rarity_id, rarity_name in EQUIPMENT_RARITIES.items():
            self.equip_rarity.addItem(self.tr(rarity_name), rarity_id)
        toolbar.addWidget(self.equip_rarity)
        self.add_rule = Button(self.tr("新增请求"), icon="plus")
        self.add_rule.clicked.connect(lambda: self._rule_dialog())
        toolbar.addWidget(self.add_rule)
        self.cancel_button = Button(self.tr("全部取消"), icon="x")
        self.cancel_button.clicked.connect(self._cancel)
        toolbar.addWidget(self.cancel_button)
        toolbar.addStretch(0)
        self.add_widget(self.toolbar)
        self.caption = Label("", "secondary", word_wrap=True)
        self.add_widget(self.caption)
        self.pages = QStackedWidget()
        self.add_widget(self.pages, 1)
        self.grid = ItemGrid()
        self.grid.item_activated.connect(self._choose)
        self.pages.addWidget(self.grid)
        self.equip_grid = EquipmentGrid()
        self.equip_grid.item_activated.connect(self._equip_dialog)
        self.pages.addWidget(self.equip_grid)
        self.search.textChanged.connect(self._on_search_changed)
        self.item_category.currentIndexChanged.connect(self._filter)
        self.item_building.currentIndexChanged.connect(self._filter)
        self.item_rarity.currentIndexChanged.connect(self._filter)
        self.equip_group.currentIndexChanged.connect(lambda _: self._filter_equip())
        self.equip_slot.currentIndexChanged.connect(lambda _: self._filter_equip())
        self.equip_rarity.currentIndexChanged.connect(lambda _: self._filter_equip())

        details = QWidget()
        layout = QVBoxLayout(details)
        layout.setContentsMargins(0, 0, 0, 0)
        self.details = _table(self.tr("物品"), self.tr("库存"), self.tr("制作中"), self.tr("排队中"), self.tr("状态"))
        layout.addWidget(self.details, 3)
        layout.addWidget(Label(self.tr("制作请求"), "strong"))
        self.history = _table(
            self.tr("物品"),
            self.tr("来源"),
            self.tr("请求"),
            self.tr("已入队"),
            self.tr("已入包"),
            "",
        )
        layout.addWidget(self.history, 2)
        self.pages.addWidget(details)
        self.rules = _table(self.tr("物品"), self.tr("库存"), self.tr("低于"), self.tr("下单数量"), self.tr("状态"), "")
        self.rules.cellDoubleClicked.connect(lambda row, _: self._rule_dialog(self.rules.item(row, 0).data(KEY)))
        self.pages.addWidget(self.rules)

        self.message = Label("", "secondary", word_wrap=True)
        self.add_widget(self.message)
        self.tabs.current_changed.connect(self._page)
        self.timer = QTimer(self)
        self.timer.setInterval(500)
        self.timer.timeout.connect(self._tick)
        _restore_default_cursors(self)

    @property
    def chinese(self):
        return get_lang_accessor(self).locale.startswith("zh")

    def _search_placeholder(self, key=None):
        if key == "equipment":
            return self.tr("搜索装备、套装、全拼或首字母") if self.chinese else self.tr("搜索装备或套装")
        return self.tr("搜索物品、全拼或首字母") if self.chinese else self.tr("搜索物品")

    def _warm_pinyin(self):
        if self._pinyin_warmed or not self.chinese:
            return
        self._pinyin_warmed = True
        warm_pinyin_async(
            (
                *self.names.values(),
                *(item.name for item in BACKPACK_ITEMS.values()),
                *self.equip_names.values(),
                *(target.item.name for target in EQUIPMENT_TARGETS_BY_ID.values()),
                *(target.group_name for target in EQUIPMENT_TARGETS_BY_ID.values()),
            )
        )

    def showEvent(self, event):
        super().showEvent(event)
        self.search.setPlaceholderText(self._search_placeholder(self.tabs.current_key()))
        self._tick(force=not self._initialized)
        if not self._pinyin_warmed and self.chinese:
            QTimer.singleShot(150, self, self._warm_pinyin)
        self.timer.start()

    def hideEvent(self, event):
        super().hideEvent(event)
        if not self._busy:
            self.timer.stop()

    @property
    def _busy(self):
        return self._updating is not None

    @property
    def _owned(self) -> bool:
        return bool(
            self.executor
            and any(getattr(t, "owns_game", False) is True and self._active(t) for t in self.executor.onetime_tasks)
        )

    @staticmethod
    def _active(task):
        return task.enabled or task.running or start_pending(task)

    def _track_update(self, task):
        self._updating = task
        self._production_started = isinstance(task, HomeProductionTask)
        self._completed_before_update = task.completed_runs
        self.message.setText(self.tr("排队中"))

    def _task_active(self) -> bool:
        return self._busy or bool(
            self.executor
            and (
                self.executor.current_job
                or self.executor.current_task
                or any(self._active(t) for t in self.executor.onetime_tasks)
            )
        )

    def _on_search_changed(self):
        current = self.tabs.current_key()
        if current == "equipment":
            self._filter_equip()
        elif current == "inventory":
            self._filter()

    def _sync_tab(self, key):
        if not self._dirty.get(key):
            return
        if key == "inventory":
            self.grid.populate(self.names, self.state, self.tr("可制作"), self.tr("库存"))
        elif key == "equipment":
            self.equip_grid.populate(self.equip_names, self.state, self.tr)
        elif key == "details":
            self._update_details()
        elif key == "rules":
            self._update_rules()
        self._dirty[key] = False

    def _tick(self, force=False):
        if not self._initialized:
            force = True
        completed = False
        was_production = False
        stopped_error = None
        was_stopped = False
        if not self._busy and self.executor:
            # Also follow updates launched from the one-time tasks page.
            for task in self.executor.onetime_tasks:
                if (
                    isinstance(task, (HomeInventoryTask, HomeProductionTask))
                    and self._active(task)
                    and not vars(task).get("queue_context")
                ):
                    self._track_update(task)
                    force = True
                    break
        if isinstance(self._updating, HomeInventoryTask) and self._updating.crafting:
            self._production_started = True
        if self._updating and not self._active(self._updating):
            task = self._updating
            self._updating = None
            was_production = self._production_started
            task.requested_terminal = None
            completed = task.completed_runs != self._completed_before_update
            if not completed:
                was_stopped = True
                stopped_error = task.info_get(task.tr("Error"))
                if stopped_error:
                    self.message.setText(stopped_error)
                else:
                    self.message.setText(self.tr("已停止。再次生产前请更新库存。"))
            force = True
        if not self._busy and not self.isVisible():
            self.timer.stop()
        try:
            version, state = self.terminal.read_snapshot()
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            self.message.setText(self.tr("无法读取家园终端数据。{error}").format(error=error))
            self.pages.setEnabled(False)
            self.refresh.setEnabled(False)
            return
        if was_production and was_stopped and state.uncertain:
            if all(u.kind == "equip" for u in state.uncertain):
                self.message.setText(self.tr("请先在游戏中核对锻造队列，再点击「制作」确认。"))
            else:
                self.message.setText(self.tr("请先在游戏中核对生产槽，再点击「制作」确认。"))
        elif was_stopped and not stopped_error:
            if was_production and not state.has_item_work and state.equip_requests:
                self.message.setText(self.tr("已停止。未完成的装备请求已保留。"))
            elif state.running and not state.uncertain:
                self.message.setText(self.tr("已停止。下次运行时会继续处理已开工的批次。"))
            else:
                self.message.setText(self.tr("已停止。再次生产前请更新库存。"))
        if self._updating:
            task = self._updating
            if task.running and not task.paused:
                forge_running = any(b.kind == "equip" for b in state.running)
                equip_only = (
                    self._production_started
                    and bool(state.equip_requests)
                    and not (state.has_item_work or state.deliver_after)
                )
                if self._production_started and (forge_running or equip_only):
                    if forge_running:
                        self.message.setText(self.tr("正在锻造目标装备…"))
                    else:
                        self.message.setText(self.tr("正在盘点并锻造目标装备…"))
                else:
                    self.message.setText(
                        self.tr("正在执行生产计划…") if state.running else self.tr("正在收集并扫描背包…")
                    )
            elif status := task_status(task, self.executor):
                self.message.setText(status[0])
        elif completed:
            if was_production and state.equip_requests:
                if state.item_requests:
                    self.message.setText(self.tr("部分请求原料不足或未解锁，已保留请求。"))
                elif len(state.equip_requests) == 1 and state.equip_requests[0].status:
                    self.message.setText(
                        self.tr("{status}，已保留装备请求。").format(status=self.tr(state.equip_requests[0].status))
                    )
                else:
                    self.message.setText(self.tr("部分装备未能完成，已保留请求。"))
            else:
                self.message.setText(
                    self.tr("原料不足，已保留请求。") if was_production and state.pending else self.tr("已完成")
                )
        owned = self._owned
        if owned != self._was_owned:
            self._was_owned = owned
            force = True
        task_active = self._task_active()
        if task_active != self._was_task_active:
            self._was_task_active = task_active
            force = True
        self._apply_state(state, version=version, force=force)
        self.continue_button.setEnabled(
            bool((state.pending or state.running or state.uncertain) and not (self._busy or owned))
        )
        self.refresh.setEnabled(not owned)
        if owned and not self._busy:
            self.continue_button.setText(self.tr("队列运行中"))
        else:
            self.continue_button.setText(self.tr("继续生产") if state.running and not self._busy else self.tr("制作"))

    def _page(self, key):
        self.pages.setCurrentIndex(self.tabs.keys().index(key))
        self._sync_tab(key)
        self.search.setVisible(key in ("inventory", "equipment"))
        if key in ("inventory", "equipment"):
            self.search.setPlaceholderText(self._search_placeholder(key))
        self.item_category.setVisible(key == "inventory")
        self.item_building.setVisible(key == "inventory")
        self.item_rarity.setVisible(key == "inventory")
        self.equip_group.setVisible(key == "equipment")
        self.equip_slot.setVisible(key == "equipment")
        self.equip_rarity.setVisible(key == "equipment")
        self.add_rule.setVisible(key == "rules")
        self.cancel_button.setVisible(key == "details")
        cancel_blocked = self._task_active()
        self.cancel_button.setEnabled(bool(self.state.unsettled) and not cancel_blocked)
        if key == "details":
            for row in range(self.history.rowCount()):
                cell = self.history.cellWidget(row, 5)
                button = cell.findChild(Button) if cell is not None else None
                if button is not None:
                    button.setEnabled(not cancel_blocked)
        self.refresh.setVisible(not self._busy)
        self.stop.setVisible(self._busy)
        if key == "inventory":
            self._filter()
        elif key == "equipment":
            self._filter_equip()
        elif key == "rules":
            self.caption.setText(self.tr("更新库存时，低于阈值就按设定数量下单。同一物品有待办时不重复下单。"))
        elif self.state.running and self.state.next_check and not self.state.uncertain:
            self.caption.setText(
                self.tr("预计核对背包时间 {time}").format(
                    time=datetime.fromtimestamp(self.state.next_check).strftime("%m-%d %H:%M:%S")
                )
            )
        elif self.state.delivery_orders and not self.state.deliver_after:
            self.caption.setText(self.tr("订单未全部确认交付，请核对看板和终端预留。"))
        elif (
            self.state.delivery and not self.state.deliver_after and not self.state.running and not self.state.uncertain
        ):
            self.caption.setText(self.tr("已下单，待制作后再次交付。"))
        elif self.state.uncertain:
            self.caption.setText(self.tr("上次开工结果不明，请核对生产槽后更新背包库存。"))
        elif self.state.running or self.state.item_requests:
            self.caption.setText(self.tr("背包相对开工前的净增量达到请求数量时，制作即完成。"))
        elif self.state.equip_requests:
            self.caption.setText(self.tr("装备在开工盘点的起始件数基础上按新增入包件数核销。"))
        else:
            self.caption.setText(self.tr("还没有制作请求。请在道具或装备页选择目标。"))

    def _filter(self):
        category_tabs = self.item_category.currentData() or ()
        building = self.item_building.currentData() or ""
        rarity = self.item_rarity.currentData()
        count = self.grid.filter_items(self.search.text(), self.chinese, 0, category_tabs, building, rarity)
        status = self.tr("共 {count} 种物品").format(count=count) if count else self.tr("没有匹配的物品")
        if not self.state.updated or self.state.stale:
            stamp = self.tr("请先更新背包库存。")
        else:
            stamp = self.tr("上次更新 {time}").format(
                time=datetime.fromtimestamp(self.state.updated).strftime("%m-%d %H:%M")
            )
        self.caption.setText("   ·   ".join((status, stamp, "+ " + self.tr("可制作"))))

    def _filter_equip(self, *, update_caption=True):
        slot_id = self.equip_slot.currentData() or 0
        group_name = self.equip_group.currentData() or ""
        rarity_id = self.equip_rarity.currentData() or 0
        count = self.equip_grid.filter_items(self.search.text(), self.chinese, slot_id, group_name, rarity_id)
        if not update_caption:
            return
        status = self.tr("共 {count} 件装备").format(count=count) if count else self.tr("没有匹配的装备")
        self.caption.setText("   ·   ".join((status, self.tr("制作时按目标部位自动盘点"), "+ " + self.tr("可制作"))))

    def _item_name(self, key):
        if key == PARTICLES:
            return self.tr("元素微粒")
        if key in self.equip_names:
            return self.equip_names[key]
        return format_graded_name(self.names[key], item_grade(key))

    def _equip_group_status(self, equip_id: int, reqs: list[CraftRequest]) -> tuple[str, str]:
        if self.state.uncertain_count("equip", equip_id) > 0 or any(r.status == STATUS_UNCERTAIN for r in reqs):
            return self.tr("批次待核对"), "warning"
        if self.state.running_count("equip", equip_id) > 0 or any(r.status == STATUS_CRAFTING for r in reqs):
            return self.tr("制作中"), "accent"
        if not reqs or any(not r.status for r in reqs):
            return self.tr("排队中"), "text_secondary"
        for req in reqs:
            if req.status in _DANGER_EQUIP_STATUSES:
                return self.tr(req.status), "danger"
        for req in reqs:
            if req.status in _WARNING_EQUIP_STATUSES:
                return self.tr(req.status), "warning"
        return self.tr(reqs[0].status), "text_secondary"

    def _update_details(self):
        self.details.setUpdatesEnabled(False)
        self.history.setUpdatesEnabled(False)
        try:
            self.details.setRowCount(0)
            self.history.setRowCount(0)
            state = self.state
            full_plan = self.terminal.plan_execution(
                snapshot=self._current_snapshot(),
                include_equipment=True,
                check_freshness=False,
                forge_wave_limit=None,
            )
            production = full_plan.item_production
            uncertain_items = [u.target for u in state.uncertain if u.kind == "item"]
            running_items = [b.target for b in state.running if b.kind == "item"]
            item_reqs_by_target: defaultdict[int, list[CraftRequest]] = defaultdict(list)
            for req in state.item_requests:
                item_reqs_by_target[req.target].append(req)
            for key in dict.fromkeys(
                [
                    *uncertain_items,
                    *running_items,
                    *full_plan.targets,
                    *production,
                    *full_plan.missing,
                    *full_plan.used,
                    *state.delivery,
                ]
            ):
                if key in EQUIPMENT_TARGETS_BY_ID:
                    continue
                busy = state.running_count("item", key)
                busy_verified = state.running_count("item", key, verified_only=True)
                unc = state.uncertain_count("item", key)
                queued = max(0, max(production[key], full_plan.targets[key]) - busy_verified - unc)
                reqs_for_key = item_reqs_by_target.get(key, ())
                direct_short = bool(reqs_for_key) and all(
                    r.status == STATUS_INSUFFICIENT_MATERIALS for r in reqs_for_key
                )
                if unc:
                    status, role = self.tr("批次待核对"), "warning"
                elif busy:
                    status, role = self.tr("制作中"), "accent"
                elif full_plan.missing[key]:
                    status, role = self.tr("缺少 {count}").format(count=full_plan.missing[key]), "danger"
                elif direct_short:
                    status, role = self.tr("原材料不足"), "danger"
                elif queued:
                    status, role = self.tr("排队中"), "text_secondary"
                elif key == PARTICLES:
                    status, role = self.tr("开工前核对"), "text_secondary"
                else:
                    status, role = self.tr("已备齐"), "success"
                if reserved := state.delivery[key]:
                    reservation = self.tr("订单预留 {count}").format(count=reserved)
                    if busy or unc or queued or full_plan.missing[key]:
                        status += " · " + reservation
                    else:
                        status, role = reservation, "warning" if not state.deliver_after else "text_secondary"
                _row(
                    self.details,
                    key,
                    self._item_name(key),
                    stock_count(state.stock, key) if key != PARTICLES else "—",
                    busy or "—",
                    queued or "—",
                    status,
                    role=role,
                )
            equip_reqs_by_target: dict[int, list[CraftRequest]] = {}
            for req in state.equip_requests:
                equip_reqs_by_target.setdefault(req.target, []).append(req)
            equip_keys = dict.fromkeys(
                [
                    *(u.target for u in state.uncertain if u.kind == "equip"),
                    *(b.target for b in state.running if b.kind == "equip"),
                    *equip_reqs_by_target,
                ]
            )
            for equip_id in equip_keys:
                reqs = equip_reqs_by_target.get(equip_id, [])
                known = state.equip_stock.get(equip_id)
                known_text = known if known is not None else "—"
                in_flight = state.running_count("equip", equip_id)
                in_flight_verified = state.running_count("equip", equip_id, verified_only=True)
                unc_equip = state.uncertain_count("equip", equip_id)
                total_remaining = sum(r.remaining for r in reqs)
                queued = max(0, total_remaining - in_flight_verified - unc_equip) or "—"
                status, role = self._equip_group_status(equip_id, reqs)
                _row(
                    self.details,
                    equip_id,
                    self.equip_names[equip_id],
                    known_text,
                    in_flight or "—",
                    queued,
                    status,
                    role=role,
                )
            sources = {
                "manual": self.tr("手动"),
                "queue": self.tr("超级队列"),
                "board": self.tr("家园订单"),
                "rule": self.tr("自动补货"),
            }
            for req in reversed(state.requests):
                _row(
                    self.history,
                    req.target,
                    self.equip_names[req.target] if req.kind == "equip" else self._item_name(req.target),
                    sources[req.source],
                    req.quantity,
                    req.queued,
                    req.done if req.verify_output else "—",
                    "",
                )
                cancel = Button(self.tr("取消"), variant="subtle", size="small")
                cancel.unsetCursor()
                cancel.setEnabled(not self._task_active())
                cancel.clicked.connect(lambda _, rid=req.id: self._cancel_request(rid))
                self.history.setCellWidget(self.history.rowCount() - 1, 5, _cell_button(cancel))
        finally:
            self.details.setUpdatesEnabled(True)
            self.history.setUpdatesEnabled(True)

    def _current_snapshot(self) -> StateSnapshot:
        return (self._state_version, self.state) if self._state_version is not None else self.state

    def _apply_state(self, state: TerminalState, *, version: int | None = None, force: bool = False) -> None:
        if not (force or self.state != state or not self.pages.isEnabled()):
            if version is not None:
                self._state_version = version
            return
        prev = self.state
        first_init = not self._initialized
        self._initialized = True
        if (
            first_init
            or prev.updated != state.updated
            or prev.tab_updated != state.tab_updated
            or prev.stock != state.stock
            or prev.delta != state.delta
        ):
            self._dirty["inventory"] = True
        if first_init or prev.equip_stock != state.equip_stock or prev.equip_requests != state.equip_requests:
            self._dirty["equipment"] = True
        if first_init or prev != state:
            self._dirty["details"] = True
        rules_stock_changed = any(stock_count(prev.stock, k) != stock_count(state.stock, k) for k in state.rules)
        if first_init or prev.rules != state.rules or prev.updated != state.updated or rules_stock_changed:
            self._dirty["rules"] = True
        self.state = state
        self._state_version = version
        self.pages.setEnabled(True)
        self.refresh.setEnabled(True)
        self.tabs.set_count("details", len(state.pending) or None)
        self.tabs.set_count("rules", len(state.rules) or None)
        self._page(self.tabs.current_key())
        if self._refresh_open_dialog is not None:
            self._refresh_open_dialog()

    def _sync_dialog_state(self, account: str) -> None:
        try:
            version, state = self.terminal.read_snapshot()
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            return
        if state.account == account and state != self.state:
            self._apply_state(state, version=version)

    def _populate_plan_table(self, table: Table, plan: Plan, primary_key: int | None = None) -> None:
        production = plan.production
        keys = (
            [*plan.missing, primary_key, *production, *plan.used]
            if primary_key is not None
            else [*plan.missing, *production, *plan.used]
        )
        table.setUpdatesEnabled(False)
        try:
            table.setRowCount(0)
            for k in dict.fromkeys(keys):
                _row(
                    table,
                    k,
                    self._item_name(k),
                    plan.used[k] or "—",
                    production[k] or "—",
                    plan.missing[k] or "—",
                    role="danger" if plan.missing[k] else "text_tertiary",
                )
        finally:
            table.setUpdatesEnabled(True)

    def _build_order_dialog(
        self,
        *,
        title: str,
        key: int,
        name: str,
        subtitle: str = "",
        initial_qty: int,
        minimum: int,
        maximum: int,
        steps: tuple[int, ...],
        account: str,
        max_value: Callable[[bool], int],
        build_plan: Callable[[int, bool], Plan],
        verify_default: bool = True,
        primary_key: int | None = None,
        before_table: Callable[[Dialog, _BoundNumberBox, QCheckBox, Callable[[], None]], None] | None = None,
        after_table: Callable[[Dialog], None] | None = None,
    ) -> tuple[Dialog, _BoundNumberBox, QCheckBox, Callable[[], None]]:
        dialog = Dialog(
            self,
            title,
            ok_text=self.tr("确认"),
            cancel_text=self.tr("取消"),
            width=640,
        )
        heading = QHBoxLayout()
        art = Label()
        art.setPixmap(item_icon(key).pixmap(48, 48))
        heading.addWidget(art)
        meta_col = QVBoxLayout()
        meta_col.setSpacing(2)
        meta_col.addWidget(Label(name, "strong"))
        if subtitle:
            meta_col.addWidget(Label(subtitle, "secondary", word_wrap=True))
        heading.addLayout(meta_col, 1)
        dialog.body.addLayout(heading)

        verify_box = QCheckBox(self.tr("核对产物"))
        verify_box.setChecked(verify_default)
        qty_label = Label(self.tr("制作数量") if verify_default else self.tr("制作次数"), "strong")
        dialog.body.addWidget(qty_label)
        table = _table(self.tr("物品"), self.tr("使用库存"), self.tr("需制作"), self.tr("缺少"))
        number: _BoundNumberBox

        def refresh_plan() -> None:
            verify = verify_box.isChecked()
            self._populate_plan_table(
                table,
                build_plan(int(number.value()), verify),
                primary_key=primary_key,
            )
            table.setFixedHeight(min(240, max(120, table.rowCount() * 46 + 44)))

        def refresh_dialog() -> None:
            verify = verify_box.isChecked()
            label_text = self.tr("制作数量") if verify else self.tr("制作次数")
            qty_label.setText(label_text)
            number.spin_box.setAccessibleName(label_text)
            number.refresh_bounds()
            refresh_plan()

        def sync_before_max() -> None:
            prev = self.state
            self._sync_dialog_state(account)
            if self.state != prev and self._refresh_open_dialog is None:
                refresh_dialog()

        number = _BoundNumberBox(
            initial_qty,
            minimum,
            maximum,
            lambda: max_value(verify_box.isChecked()),
            before_max=sync_before_max,
        )
        number.spin_box.setAccessibleName(qty_label.text())
        for sign in (1, -1):
            row = QHBoxLayout()
            for step in steps:
                button = Button(f"{step * sign:+}", size="small")
                button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
                button.clicked.connect(lambda _, n=step * sign, box=number: box.setValue(int(box.value()) + n))
                row.addWidget(button, 1)
            dialog.body.addLayout(row)
            if sign == 1:
                dialog.body.addWidget(number)

        dialog.body.addWidget(verify_box)
        if before_table is not None:
            before_table(dialog, number, verify_box, refresh_dialog)

        dialog.body.addWidget(table)
        verify_box.stateChanged.connect(lambda _=None: refresh_dialog())
        number.valueChanged.connect(lambda _=None: refresh_plan())
        refresh_plan()

        if after_table is not None:
            after_table(dialog)

        def focus(box: _BoundNumberBox = number) -> None:
            box.spin_box.setFocus()
            box.spin_box.selectAll()

        QTimer.singleShot(0, dialog, focus)
        _restore_default_cursors(dialog)
        return dialog, number, verify_box, refresh_dialog

    def _equip_dialog(self, key):
        account = self.state.account
        target = EQUIPMENT_TARGETS_BY_ID[key]
        known = self.state.equip_stock.get(key)
        stock_hint = (
            self.tr("上次盘点 {count}").format(count=known)
            if known is not None
            else self.tr("制作时按目标部位自动盘点")
        )
        subtitle_parts = [self.tr(target.slot_name), self.tr(target.group_name), stock_hint]
        best = target.candidates[0]
        rate = f"{best.weight_bps / 100:.2f}".rstrip("0").rstrip(".") + "%"

        def add_recipe_header(
            dialog: Dialog, _box: _BoundNumberBox, _verify: QCheckBox, _refresh: Callable[[], None]
        ) -> None:
            row = QHBoxLayout()
            recipe_art = Label()
            recipe_art.setPixmap(forging_recipe_icon(best.recipe.icon).pixmap(24, 24))
            row.addWidget(recipe_art)
            row.addWidget(
                Label(
                    f"{self.tr('首选配方')} · {self.tr(forging_recipe_label(best.recipe))} · {rate}",
                    "secondary",
                    word_wrap=True,
                ),
                1,
            )
            dialog.body.addLayout(row)

        dialog, number, verify_box, refresh_dialog = self._build_order_dialog(
            title=self.tr("装备制作"),
            key=key,
            name=self.equip_names[key],
            subtitle="  ·  ".join(subtitle_parts),
            initial_qty=MIN_EQUIP_QUANTITY,
            minimum=MIN_EQUIP_QUANTITY,
            maximum=MAX_EQUIP_QUANTITY,
            steps=(1, 5, 10, 50),
            account=account,
            max_value=lambda verify, k=key: self.terminal.max_craftable(
                k,
                snapshot=self._current_snapshot(),
                kind="equip",
                verify_output=verify,
            ),
            build_plan=lambda qty, verify, k=key: self.terminal.preview(
                k,
                qty,
                snapshot=self._current_snapshot(),
                kind="equip",
                verify_output=verify,
            ),
            verify_default=True,
            before_table=add_recipe_header,
        )
        self._refresh_open_dialog = refresh_dialog
        try:
            if dialog.exec():
                self._submit(
                    key,
                    int(number.value()),
                    kind="equip",
                    verify_output=verify_box.isChecked(),
                    account=account,
                )
        finally:
            self._refresh_open_dialog = None
            dialog.deleteLater()

    def _update_rules(self):
        self.rules.setUpdatesEnabled(False)
        try:
            self.rules.setRowCount(0)
            for key, rule in self.state.rules.items():
                count = stock_count(self.state.stock, key) if self.state.updated else "—"
                _row(
                    self.rules,
                    key,
                    self._item_name(key),
                    count,
                    rule.threshold,
                    rule.quantity,
                    self.tr("启用") if rule.enabled else self.tr("停用"),
                    "",
                    role=None,
                )
                edit = Button(self.tr("编辑"), variant="subtle", size="small")
                edit.unsetCursor()
                edit.clicked.connect(lambda _, k=key: self._rule_dialog(k))
                self.rules.setCellWidget(self.rules.rowCount() - 1, 5, _cell_button(edit))
        finally:
            self.rules.setUpdatesEnabled(True)

    def _rule_dialog(self, key=None):
        account = self.state.account
        rule = self.state.rules.get(key, Rule(10, 10))
        dialog = Dialog(
            self,
            self.tr("编辑请求") if key else self.tr("新增请求"),
            ok_text=self.tr("保存"),
            cancel_text=self.tr("取消"),
            width=460,
        )
        choices: SearchableChoiceBox | None = None
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        if key is None:
            available = [k for k in TERMINAL_RECIPES if k not in self.state.rules]
            choices = SearchableChoiceBox(
                searchable=True,
                chinese=self.chinese,
                placeholder=self._search_placeholder("inventory"),
                empty_text=self.tr("没有匹配的物品"),
            )
            choices.set_choices(build_recipe_choices(self.names, available), with_icons=True)
            if choices.count():
                choices.setCurrentIndex(0)
            choices.selection_changed.connect(
                lambda box=choices: dialog.ok_button.setEnabled(box.currentData() is not None)
            )
            dialog.ok_button.setEnabled(choices.currentData() is not None)
            choices.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            form.addRow(self.tr("物品"), choices)
        else:
            dialog.body.addWidget(Label(self._item_name(key), "strong"))
            dialog.add_button("delete", self.tr("删除"), variant="danger")
        threshold = NumberBox(rule.threshold, 1, MAX_QUANTITY)
        quantity = NumberBox(rule.quantity, 1, MAX_QUANTITY)
        verify_output = QCheckBox(self.tr("核对产物"))
        verify_output.setChecked(True)
        verify_output.setEnabled(False)
        kiln = QCheckBox(self.tr("使用元素石炉转换"))
        kiln.setChecked(rule.kiln)
        enabled = QCheckBox(self.tr("启用"))
        enabled.setChecked(rule.enabled)
        form.addRow(self.tr("库存低于"), threshold)
        form.addRow(self.tr("下单数量"), quantity)
        form.addRow("", verify_output)
        form.addRow("", kiln)
        form.addRow("", enabled)
        dialog.body.addLayout(form)
        _restore_default_cursors(dialog)
        try:
            if dialog.exec():
                selected_key = key if key is not None else (choices.currentData() if choices is not None else None)
                if selected_key is not None:
                    self.terminal.set_rule(
                        selected_key,
                        Rule(int(threshold.value()), int(quantity.value()), enabled.isChecked(), kiln.isChecked()),
                        account=account,
                    )
            elif dialog.choice == "delete" and key is not None:
                self.terminal.delete_rule(key, account=account)
            self._tick()
        except (OSError, ValueError) as error:
            self.message.setText(str(error))
        finally:
            dialog.deleteLater()

    def _choose(self, key):
        if not isinstance(key, int):
            key = key.data(KEY)
        if key not in TERMINAL_RECIPES:
            self.message.setText(self._item_name(key) + "  ·  " + self.tr("此物品没有家园制作配方。"))
            return
        self._choose_quantity(key, 1, False)

    def _choose_quantity(self, key, quantity, allow_kiln):
        account = self.state.account
        kiln = QCheckBox(self.tr("使用元素石炉转换"))
        kiln.setChecked(allow_kiln)

        def add_kiln(dialog: Dialog, _box: _BoundNumberBox, verify_box: QCheckBox, refresh: Callable[[], None]) -> None:
            dialog.body.addWidget(kiln)
            kiln.stateChanged.connect(lambda _: refresh())
            verify_box.stateChanged.connect(lambda _=None: kiln.setVisible(verify_box.isChecked()))
            kiln.setVisible(verify_box.isChecked())

        def add_food_hint(dialog: Dialog) -> None:
            if key in FOOD_PRIORITIES:
                dialog.body.addWidget(
                    Label(self.tr("由游戏按优先级选料，成品不限星级，各星级合计入包。"), "secondary", word_wrap=True)
                )
            elif len(TERMINAL_RECIPES[key].products) > 1:
                dialog.body.addWidget(
                    Label(
                        self.tr("优先使用同星食材，必要时精确混星。仅在预览星级符合要求时开工。"),
                        "secondary",
                        word_wrap=True,
                    )
                )

        dialog, number, verify_box, refresh_dialog = self._build_order_dialog(
            title=self.tr("道具制作"),
            key=key,
            name=self._item_name(key),
            initial_qty=quantity,
            minimum=1,
            maximum=MAX_QUANTITY,
            steps=(1, 10, 100, 1000),
            account=account,
            max_value=lambda verify, k=key, box=kiln: self.terminal.max_craftable(
                k,
                snapshot=self._current_snapshot(),
                kind="item",
                verify_output=verify,
                kiln=box.isChecked() if verify else False,
            ),
            build_plan=lambda qty, verify, k=key, box=kiln: self.terminal.preview(
                k,
                qty,
                snapshot=self._current_snapshot(),
                kind="item",
                verify_output=verify,
                kiln=box.isChecked() if verify else False,
            ),
            verify_default=True,
            primary_key=key,
            before_table=add_kiln,
            after_table=add_food_hint,
        )
        self._refresh_open_dialog = refresh_dialog
        try:
            accepted = dialog.exec()
            if accepted:
                verify = verify_box.isChecked()
                self._submit(
                    key,
                    int(number.value()),
                    kiln=kiln.isChecked() if verify else False,
                    verify_output=verify,
                    account=account,
                )
        finally:
            self._refresh_open_dialog = None
            dialog.deleteLater()

    def _submit(self, key, quantity, kiln=False, *, kind=None, verify_output=True, account=None):
        try:
            self.terminal.add_request(
                key,
                quantity,
                account=self.state.account if account is None else account,
                kind=kind,
                kiln=kiln,
                verify_output=verify_output,
            )
        except BlockingIOError:
            self.message.setText(self.tr("请先停止正在运行的任务。"))
            return
        except (OSError, ValueError) as error:
            self.message.setText(str(error))
            return
        self._tick(force=True)

    def _cancel_request(self, request_id: str):
        account = self.state.account
        if self._task_active():
            self.message.setText(self.tr("请先停止正在运行的任务。"))
            return
        req = next((r for r in self.terminal.read().requests if r.id == request_id), None)
        if req is None:
            self._tick(force=True)
            return
        name = self.equip_names[req.target] if req.kind == "equip" else self._item_name(req.target)
        prompt = (
            self.tr("取消「{name}」？对应的家园订单预留也会一并清除，游戏内已开工的批次会继续生产。")
            if req.source == "board"
            else self.tr("取消「{name}」？游戏内已开工的批次会继续生产。")
        ).format(name=name)
        dialog = Dialog(
            self,
            self.tr("取消请求"),
            prompt,
            ok_text=self.tr("确认"),
            cancel_text=self.tr("取消"),
            danger=True,
        )
        _restore_default_cursors(dialog)
        try:
            if dialog.exec():
                if self._task_active():
                    self.message.setText(self.tr("请先停止正在运行的任务。"))
                    return
                self.terminal.cancel_request(request_id, account=account)
                self._tick(force=True)
        except BlockingIOError:
            self.message.setText(self.tr("请先停止正在运行的任务。"))
        except (ValueError, OSError) as error:
            self.message.setText(str(error))
        finally:
            dialog.deleteLater()

    def _cancel(self):
        account = self.state.account
        if self._task_active():
            self.message.setText(self.tr("请先停止正在运行的任务。"))
            return
        dialog = Dialog(
            self,
            self.tr("全部取消"),
            self.tr("清除所有未完成请求和待核对记录？游戏内已开工的批次会继续生产。"),
            ok_text=self.tr("确认"),
            cancel_text=self.tr("取消"),
            danger=True,
        )
        _restore_default_cursors(dialog)
        try:
            if dialog.exec():
                if self._task_active():
                    self.message.setText(self.tr("请先停止正在运行的任务。"))
                    return
                self.terminal.cancel_pending(account=account)
                self._tick(force=True)
        except BlockingIOError:
            self.message.setText(self.tr("请先停止正在运行的任务。"))
        except (ValueError, OSError) as error:
            self.message.setText(str(error))
        finally:
            dialog.deleteLater()

    def _ready(self):
        executor = self.executor
        if executor is None or getattr(executor.device_manager, "capture_method", None) is None:
            self.message.setText(self.tr("请先连接游戏窗口。"))
            return False
        if (
            self._busy
            or executor.current_task
            or executor.current_job
            or executor.exclusive_owner
            or any(self._active(t) for t in executor.onetime_tasks)
        ):
            self.message.setText(self.tr("请先停止正在运行的任务。"))
            return False
        return True

    def _review_uncertain(self):
        account = self.state.account
        pending = list(self.terminal.read().uncertain)
        if not pending:
            return True
        names = [self.equip_names[u.target] if u.kind == "equip" else self._item_name(u.target) for u in pending]
        has_unverified = any(not u.verify_output for u in pending)
        all_forge = all(u.kind == "equip" for u in pending)
        if has_unverified:
            prompt = self.tr(
                "上次开工未能确认入队。未勾选「核对产物」的请求确认后会直接继续下单，若游戏内已入队请先取消待办。"
            )
        elif all_forge:
            prompt = self.tr("上次锻造未能确认开工。请核对游戏中的锻造队列，确认后将收取并重新盘点装备。")
        else:
            prompt = self.tr("上次开工未能确认入队。请核对游戏中的生产槽，确认后将收取并重新核对背包。")
        dialog = Dialog(
            self,
            self.tr("批次待核对"),
            prompt + "\n" + "、".join(dict.fromkeys(names)),
            ok_text=self.tr("已核对"),
            cancel_text=self.tr("取消"),
        )
        try:
            if not dialog.exec() or not self._ready():
                return False
            if not self.terminal.clear_uncertain(account=account, expected=pending):
                self.message.setText(self.tr("运行记录已变化，请重新核对。"))
                return False
            return True
        finally:
            dialog.deleteLater()

    def _launch(self, refresh):
        if self.executor is None:
            self.message.setText(self.tr("请先连接游戏窗口。"))
            return
        if self._busy:
            return
        task = self.get_task(HomeInventoryTask if refresh else HomeProductionTask)
        try:
            if refresh:
                if (
                    self.executor.current_job
                    or self.executor.exclusive_owner
                    or any(
                        getattr(t, "owns_game", False) is True and self._active(t) for t in self.executor.onetime_tasks
                    )
                ):
                    self.message.setText(self.tr("请先停止正在运行的任务。"))
                    return
            elif not (self._ready() and self._review_uncertain()):
                return
            self._track_update(task)
            if not self._active(task):
                task.requested_terminal = self.terminal
                start_task(task, self)
            self._page(self.tabs.current_key())
            self.timer.start()
        except Exception as error:
            task.requested_terminal = None
            self._updating = None
            self.message.setText(str(error))

    def _stop(self):
        if self._updating:
            stop_task(self._updating)
