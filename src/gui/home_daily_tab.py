"""编辑家园每日四步配置。全局值写回框架任务，账号值保存在账号覆盖中。"""

from copy import deepcopy
from functools import partial

from ok import Icon
from ok.ui.qt.kit.buttons import Button
from ok.ui.qt.kit.cards import Card, SettingGroup, SettingRow
from ok.ui.qt.kit.inputs import ComboBox, NumberBox
from ok.ui.qt.kit.labels import Label
from ok.ui.qt.kit.switch import Switch
from ok.ui.qt.kit.tabs import TabStrip
from ok.ui.qt.tasks.tasks_page import start_task, stop_task, task_active
from ok.ui.qt.widget.CustomTab import CustomTab
from PySide6.QtCore import QSignalBlocker, QSize, QTimer
from PySide6.QtWidgets import QCheckBox, QGridLayout, QHBoxLayout, QSizePolicy, QVBoxLayout, QWidget

from src.account.context import AccountScope
from src.account.store import load_overrides, remove_account_task_overrides, set_account_task_overrides
from src.data.home_orders import BACKPACK_ITEMS, FOOD_PRIORITIES, SELLABLE_RECIPES
from src.data.home_seeds import SHOP_SEEDS
from src.data.lang import get_lang_accessor
from src.gui.home_item_grid import (
    SearchableChoiceBox,
    backpack_item_names,
    build_recipe_choices,
    format_graded_name,
    item_grade,
    item_icon,
    priority_names,
)
from src.home.market import MINUTES_PER_DAY
from src.home.terminal import MAX_QUANTITY
from src.tasks.daily.home_config import HOME_DEFAULTS
from src.tasks.onetime.home_daily_task import HomeDailyTask


def _column(parent):
    layout = QVBoxLayout(parent)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(12)
    return layout


def _picture(key):
    label = Label()
    label.setPixmap(item_icon(key).pixmap(36, 36))
    return label


class HomeDailyTab(CustomTab):
    name = "家园每日"
    icon = Icon.SYNC
    add_after_default_tabs = False

    def __init__(self):
        super().__init__()
        self.vBoxLayout.setSpacing(12)
        self._loading = True
        self._config: dict = deepcopy(HOME_DEFAULTS)
        self._grids = []
        self._pages = {}
        self.switches = {}
        self.limits = {}
        self.groups = {}
        self.names = backpack_item_names(self, (k for k in SELLABLE_RECIPES if k in BACKPACK_ITEMS))
        for key, label in priority_names(self).items():
            self.names[key] = label + ("  ★↓" if FOOD_PRIORITIES[key] == "high" else "  ★↑")

        header = QHBoxLayout()
        header.addWidget(Label(self.tr("家园每日"), "title"))
        header.addStretch()
        self.account = ComboBox()
        self.account.setMaximumWidth(200)
        self.account.currentIndexChanged.connect(self._load)
        self.inherit = Button(self.tr("使用全局配置"), size="small")
        self.inherit.clicked.connect(self._inherit)
        self.run_button = Button(self.tr("运行家园每日"), icon="play", variant="primary")
        self.run_button.clicked.connect(self._run)
        for widget in (self.account, self.inherit, self.run_button):
            header.addWidget(widget)
        self.addLayout(header)
        self.add_widget(
            Label(self.tr("每次开始先收菜，随后依次执行已启用的步骤。更改自动保存。"), "secondary", word_wrap=True)
        )
        self.tabs = TabStrip("underline")
        self.add_widget(self.tabs)
        self._seeds()
        self._farm()
        self._orders()
        self._crafts()
        self.tabs.current_changed.connect(self._show_page)
        self._show_page(self.tabs.current_key())
        self.timer = QTimer(self, interval=500)
        self.timer.timeout.connect(self._sync_run)
        self._loading = False

    def _switch(self, group, key, title, description=""):
        toggle = Switch()
        toggle.setAccessibleName(title)
        self.switches[key] = toggle
        toggle.toggled.connect(partial(self._save, key))
        group.add_row(SettingRow(title, description, toggle))

    def _page(self, key, title, description):
        self.tabs.add_tab(key, f"{len(self._pages) + 1}  {title}").setToolTip(title)
        page = QWidget()
        self.add_widget(page)
        self._pages[key] = page
        layout = _column(page)
        group = SettingGroup()
        self._switch(group, key, title, description)
        self.switches[key].toggled.connect(self._sync_steps)
        layout.addWidget(group)
        return layout

    def _sync_steps(self):
        # 窄窗口优先保留步骤全名。
        wide = self.viewport().width() >= 640
        for key in self._pages:
            self.tabs.set_count(key, "✓" if wide and self.switches[key].isChecked() else None)

    def _show_page(self, key):
        for name, page in self._pages.items():
            page.setVisible(key == name)
        self.verticalScrollBar().setValue(0)

    def _grid(self, layout, widgets, width, maximum):
        grid = QGridLayout()
        grid.setSpacing(10)
        layout.addLayout(grid)
        self._grids.append((grid, widgets, width, maximum))
        self._reflow()

    def _reflow(self):
        for grid, widgets, width, maximum in self._grids:
            columns = max(1, min(maximum, (self.viewport().width() - 88) // width))
            if grid.property("columns") == columns:
                continue
            grid.setProperty("columns", columns)
            for i, widget in enumerate(widgets):
                grid.addWidget(widget, i // columns, i % columns)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._reflow()
        self._sync_steps()

    def _seeds(self):
        layout = self._page(
            "自动买种子",
            self.tr("买种子"),
            self.tr("只统计一星或无星种子。低于上限就按 MAX 买满当天余量，买后可能超过上限。"),
        )
        layout.addWidget(Label(self.tr("背包上限"), "strong"))
        cards = []
        for name, kind in SHOP_SEEDS.items():
            card = Card(look="inset")
            row = QHBoxLayout(card)
            row.setContentsMargins(14, 9, 14, 9)
            row.addWidget(_picture(kind.value))
            row.addWidget(Label(self.tr(name), word_wrap=True), 1)
            limit = NumberBox(HOME_DEFAULTS[name], 0, MAX_QUANTITY)
            limit.setFixedWidth(150)
            limit.spin_box.setAccessibleName(self.tr(name))
            limit.valueChanged.connect(partial(self._save, name))
            self.limits[name] = limit
            row.addWidget(limit)
            cards.append(card)
        self._grid(layout, cards, 294, 3)

    def _farm(self):
        layout = self._page(
            "调整耕作小屋", self.tr("调整耕作小屋"), self.tr("按当前库存重新安排 12 个格子，移出未入选的种子。")
        )
        for key, title, description in (
            ("固定全种", self.tr("固定全种"), self.tr("最多选两种，每种存入所有星级。")),
            (
                "填充空位",
                self.tr("填充空位"),
                self.tr("按产物库存从少到多，每种先放种子最多的一档。还有空位时，再依次放第二多的一档。"),
            ),
        ):
            card = Card(look="inset")
            body = QVBoxLayout(card)
            body.setContentsMargins(18, 14, 18, 16)
            body.setSpacing(8)
            body.addWidget(Label(title, "strong"))
            body.addWidget(Label(description, "secondary", word_wrap=True))
            checks = self.groups[key] = {}
            for name, kind in SHOP_SEEDS.items():
                check = QCheckBox(self.tr(name))
                check.setIcon(item_icon(kind.value))
                check.setIconSize(QSize(30, 30))
                check.toggled.connect(partial(self._selection, key))
                checks[name] = check
            self._grid(body, list(checks.values()), 166, 4)
            layout.addWidget(card)

    def _selection(self, key, _checked):
        if not self._loading:
            self._save(key, [name for name, box in self.groups[key].items() if box.isChecked()])
            self._sync_groups()

    def _sync_groups(self):
        fixed, fillers = self.groups["固定全种"], self.groups["填充空位"]
        full = sum(box.isChecked() for box in fixed.values()) >= 2
        for name in SHOP_SEEDS:
            fixed[name].setEnabled(fixed[name].isChecked() or (not full and not fillers[name].isChecked()))
            fillers[name].setEnabled(not fixed[name].isChecked())

    def _orders(self):
        layout = self._page(
            "家园订单",
            self.tr("家园订单"),
            self.tr("每次按当前看板重选能完成的中高级订单，替换账本中的旧订单。材料备齐后由终端交单。"),
        )
        group = SettingGroup()
        self._switch(
            group, "提交普通订单", self.tr("提交普通订单"), self.tr("只提交材料齐备的普通订单，不为普通订单补产。")
        )
        self._switch(
            group,
            "使用元素石炉转换",
            self.tr("使用元素石炉转换"),
            self.tr("允许转换低阶材料，可能消耗元素微粒或星质原液。"),
        )
        layout.addWidget(group)

    def _crafts(self):
        layout = self._page(
            "制作与出售",
            self.tr("制作与出售"),
            self.tr(
                "依次按 MAX 减去预留份数下单。完工后整堆出售，按星级排序的配方包含所有星级。临近周上限时自动减量，卖满后本周停止出售。"
            ),
        )
        toolbar = QHBoxLayout()
        toolbar.addWidget(Label(self.tr("制作清单"), "strong"))
        self.choice = SearchableChoiceBox(
            chinese=get_lang_accessor(self).locale.startswith("zh"),
            placeholder=self.tr("搜索物品"),
            empty_text=self.tr("没有匹配的物品"),
        )
        self.choice.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        toolbar.addWidget(self.choice, 1)
        self.add_button = Button(self.tr("添加物品"), icon="plus")
        self.add_button.clicked.connect(self._add)
        self.choice.selection_changed.connect(lambda: self.add_button.setEnabled(self.choice.currentData() is not None))
        toolbar.addWidget(self.add_button)
        layout.addLayout(toolbar)
        self.rows = QVBoxLayout()
        layout.addLayout(self.rows)
        group = SettingGroup()
        self._switch(group, "仅涨价时出售", self.tr("仅涨价时出售"), self.tr("价格固定的物品随时出售。"))
        self.sale_minutes = NumberBox(HOME_DEFAULTS["提前出售分钟数"], 1, MINUTES_PER_DAY)
        self.sale_minutes.spin_box.setAccessibleName(self.tr("提前出售分钟数"))
        self.sale_minutes.valueChanged.connect(partial(self._save, "提前出售分钟数"))
        self._switch(
            group,
            "定时收菜出售",
            self.tr("定时收菜出售"),
            self.tr("行情刷新前，即使制作未完成，也会在运行中额外收菜并尝试出售一次。"),
        )
        self.switches["定时收菜出售"].toggled.connect(self.sale_minutes.setEnabled)
        group.add_row(
            SettingRow(
                self.tr("提前出售分钟数"),
                self.tr("行情按当地时间在国服 00:00、日服 01:00 刷新。"),
                self.sale_minutes,
                control_width=144,
            )
        )
        layout.addWidget(group)

    def _render_items(self):
        while child := self.rows.takeAt(0):
            widget = child.widget()
            assert widget is not None
            widget.hide()
            widget.deleteLater()
        rows = self._config["制作清单"]
        for i, entry in enumerate(rows):
            item = entry["item"]
            card = Card(look="inset")
            row = QHBoxLayout(card)
            row.addWidget(_picture(item))
            row.addWidget(Label(format_graded_name(self.names[item], item_grade(item)), "strong", word_wrap=True), 1)
            row.addWidget(Label(self.tr("预留份数"), "secondary"))
            reserve = NumberBox(entry["reserve"], 0, MAX_QUANTITY)
            reserve.setFixedWidth(144)
            reserve.valueChanged.connect(partial(self._reserve, i))
            row.addWidget(reserve)
            for icon, title, offset, enabled in (
                ("chevron-up", self.tr("上移"), -1, i > 0),
                ("chevron-down", self.tr("下移"), 1, i + 1 < len(rows)),
                ("trash", self.tr("删除"), 0, True),
            ):
                button = Button(icon=icon, size="small", variant="subtle")
                button.setToolTip(title)
                button.setAccessibleName(title)
                button.setEnabled(enabled)
                button.clicked.connect(partial(self._move, i, offset))
                row.addWidget(button)
            self.rows.addWidget(card)
        used = {row["item"] for row in rows}
        available = (key for key in SELLABLE_RECIPES if key not in used)
        self.choice.set_choices(build_recipe_choices(self.names, available), with_icons=True)
        self.choice.setCurrentIndex(-1)
        self.add_button.setEnabled(False)

    def _reserve(self, index, count):
        rows = list(self._config["制作清单"])
        rows[index] = {**rows[index], "reserve": count}
        self._save("制作清单", rows)

    def _move(self, index, offset):
        rows = list(self._config["制作清单"])
        entry = rows.pop(index)
        if offset:
            rows.insert(index + offset, entry)
        self._save("制作清单", rows)
        self._render_items()

    def _add(self):
        key = self.choice.currentData()
        if key is not None:
            self._save("制作清单", [*self._config["制作清单"], {"item": key, "reserve": 0}])
            self._render_items()

    def showEvent(self, event):
        super().showEvent(event)
        selected = self.account.currentData()
        with QSignalBlocker(self.account):
            self.account.clear()
            self.account.addItem(self.tr("全局配置"), "")
            data = load_overrides()
            for key, entry in data["account_registry"].items():
                self.account.addItem(entry["username"], key)
            self.account.setCurrentIndex(max(0, self.account.findData(selected)))
        self._load()
        self.timer.start()

    def hideEvent(self, event):
        self.timer.stop()
        super().hideEvent(event)

    def _load(self):
        account = self.account.currentData()
        self.inherit.setVisible(bool(account))
        self._loading = True
        try:
            if self.executor:
                task = self.get_task(HomeDailyTask)
                self._config = AccountScope.load(account).config_for(task)
            values = self._config
            for key, switch in self.switches.items():
                switch.setChecked(values[key])
            for name, box in self.limits.items():
                box.setValue(values[name])
            for key, boxes in self.groups.items():
                for name, check in boxes.items():
                    check.setChecked(name in values[key])
            self._sync_groups()
            self.sale_minutes.setValue(values["提前出售分钟数"])
            self.sale_minutes.setEnabled(values["定时收菜出售"])
            self._render_items()
            self._sync_run()
        finally:
            self._loading = False

    def _save(self, key, value):
        if self._loading:
            return
        self._config[key] = value
        if account := self.account.currentData():
            set_account_task_overrides(account, HomeDailyTask.__name__, {k: self._config[k] for k in HOME_DEFAULTS})
        elif self.executor:
            self.get_task(HomeDailyTask).config[key] = value

    def _inherit(self):
        remove_account_task_overrides(self.account.currentData(), HomeDailyTask.__name__)
        self._load()

    def _sync_run(self):
        task = self.get_task(HomeDailyTask) if self.executor else None
        active = task is not None and task_active(task) and not vars(task).get("queue_context")
        self.run_button.setVisible(not self.account.currentData())
        self.run_button.setText(self.tr("停止") if active else self.tr("运行家园每日"))
        self.run_button.set_variant("danger" if active else "primary")
        self.run_button.set_icon("stop" if active else "play")
        idle = (
            self.executor
            and not self.executor.current_task
            and not self.executor.current_job
            and not self.executor.exclusive_owner
        )
        self.run_button.setEnabled(bool(task and (active or idle)))

    def _run(self):
        task = self.get_task(HomeDailyTask)
        if task_active(task):
            stop_task(task)
        else:
            start_task(task, self)
        self._sync_run()
