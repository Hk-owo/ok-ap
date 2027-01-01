"""编辑家园每日配置。全局值写回框架任务，账号值保存在账号覆盖中。"""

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
from PySide6.QtCore import QSignalBlocker, QTimer
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QSizePolicy, QVBoxLayout, QWidget

from src.account.context import AccountScope
from src.account.store import load_overrides, remove_account_task_overrides, set_account_task_overrides
from src.data.home_orders import FOOD_PRIORITIES, ORDER_CATALOG, SALE_PRICES, TERMINAL_RECIPES
from src.data.home_seeds import DEFAULT_CROP_RATIOS, SEED_PRODUCTS, SHOP_SEEDS
from src.data.lang import get_lang_accessor
from src.gui.home_item_grid import (
    SearchableChoiceBox,
    backpack_item_names,
    build_order_choices,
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
        self.names = backpack_item_names(self)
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
            Label(
                self.tr(
                    "家园每日先收菜，再按设置买种子、调整小屋和下单。运行「等待制作出售」处理终端待办。更改自动保存。"
                ),
                "secondary",
                word_wrap=True,
            )
        )
        self.tabs = TabStrip("underline")
        self.add_widget(self.tabs)
        self._seeds()
        self._farm()
        self._orders()
        self._crafts()
        self._sales()
        self.tabs.current_changed.connect(self._show_page)
        self._show_page(self.tabs.current_key())
        self.timer = QTimer(self, interval=500)
        self.timer.timeout.connect(self._sync_run)
        self._loading = False

    def _switch(self, group, key, title, description="", *, indent=False):
        toggle = Switch()
        toggle.setAccessibleName(title)
        self.switches[key] = toggle
        toggle.toggled.connect(partial(self._save, key))
        return group.add_row(SettingRow(title, description, toggle, indent=indent))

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
            self.tr("合计背包和耕作小屋的一星或无星种子。低于上限就按 MAX 买满当天余量，买后可能超过上限。"),
        )
        layout.addWidget(Label(self.tr("库存上限"), "strong"))
        items = {name: kind.value for name, kind in SHOP_SEEDS.items()}
        self.limits = self._quantity_grid(layout, items, HOME_DEFAULTS, self._save)

    def _quantity_grid(self, layout, items, defaults, save):
        boxes = {}
        cards = []
        for name, item in items.items():
            card = Card(look="inset")
            row = QHBoxLayout(card)
            row.setContentsMargins(14, 9, 14, 9)
            row.addWidget(_picture(item))
            row.addWidget(Label(self.tr(name), word_wrap=True), 1)
            box = NumberBox(defaults[name], 0, MAX_QUANTITY)
            box.setFixedWidth(150)
            box.spin_box.setAccessibleName(self.tr(name))
            box.valueChanged.connect(partial(save, name))
            boxes[name] = box
            row.addWidget(box)
            cards.append(card)
        self._grid(layout, cards, 294, 3)
        return boxes

    def _farm(self):
        layout = self._page(
            "调整耕作小屋",
            self.tr("调整耕作小屋"),
            self.tr(
                "汇总背包中各星级的产物，按「库存 ÷ 比例」由缺到足轮选最多 12 格种子（更缺且数量不少于当前项的优先入选），再按更缺、同种数量多、同量高星排序配置。"
            ),
        )
        layout.addWidget(Label(self.tr("产物比例"), "strong"))
        layout.addWidget(Label(self.tr("填 0 不参与种植。全部为 0 时不调整小屋。"), "secondary", word_wrap=True))
        items = {name: SEED_PRODUCTS[SHOP_SEEDS[f"{name}种子"].value] for name in DEFAULT_CROP_RATIOS}
        self.ratios = self._quantity_grid(layout, items, DEFAULT_CROP_RATIOS, self._save_ratio)

    def _save_ratio(self, name, value):
        self._save("产物比例", {**self._config["产物比例"], name: value})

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
        refresh_row = self._switch(
            group,
            "刷新材料不足订单",
            self.tr("刷新材料不足订单"),
            self.tr("普通订单缺料时反复刷新，材料齐备就提交。刷新次数用完后跳过缺料订单。"),
            indent=True,
        )
        refresh_row.setVisible(False)
        self.switches["提交普通订单"].toggled.connect(refresh_row.setVisible)
        self._switch(
            group,
            "使用元素石炉转换",
            self.tr("使用元素石炉转换"),
            self.tr("允许转换低阶材料，可能消耗元素微粒或星质原液。"),
        )
        self._switch(
            group,
            "刷新黑名单订单",
            self.tr("刷新黑名单订单"),
            self.tr("黑名单订单不提交、不补产。开启后消耗看板刷新次数换单，次数用完后跳过。"),
        )
        layout.addWidget(group)
        self.order_tiers = {1: self.tr("普通"), 2: self.tr("中级"), 3: self.tr("高级")}
        self.order_choice, self.order_add_button, self.order_rows = self._item_list(
            layout, "订单黑名单", self.tr("订单黑名单")
        )

    def _order_card(self, index, key):
        order = ORDER_CATALOG[key]
        card = Card(look="inset")
        row = QHBoxLayout(card)
        row.addWidget(Label(self.order_tiers[order.tier], "secondary"))
        row.addSpacing(6)
        row.addWidget(Label(self.tr(order.name), "strong", word_wrap=True), 1)
        for item, quantity in order.materials:
            icon = _picture(item)
            icon.setToolTip(self.names[item])
            icon.setAccessibleName(self.names[item])
            row.addWidget(icon)
            row.addWidget(Label(f"×{quantity}"))
        row.addSpacing(16)
        row.addWidget(Label(self.tr("{count} 家园币").format(count=f"{order.coins:,}")))
        remove = Button(icon="trash", size="small", variant="subtle")
        remove.setToolTip(self.tr("删除"))
        remove.setAccessibleName(self.tr("删除"))
        remove.clicked.connect(partial(self._move, index, 0, "订单黑名单"))
        row.addWidget(remove)
        return card

    def _crafts(self):
        layout = self._page(
            "制作",
            self.tr("制作"),
            self.tr("依次按 MAX 减去预留份数下单。运行「等待制作出售」或点击终端的「制作」开始生产。"),
        )
        self.choice, self.add_button, self.rows = self._item_list(layout, "制作清单", self.tr("制作清单"))

    def _item_list(self, layout, key, title):
        toolbar = QHBoxLayout()
        toolbar.addWidget(Label(title, "strong"))
        orders = key == "订单黑名单"
        choice = SearchableChoiceBox(
            chinese=get_lang_accessor(self).locale.startswith("zh"),
            fit_popup_width=orders,
            placeholder=self.tr("搜索订单名或所需材料") if orders else self.tr("搜索物品"),
            empty_text=self.tr("没有匹配的订单") if orders else self.tr("没有匹配的物品"),
        )
        choice.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        toolbar.addWidget(choice, 1)
        add = Button(self.tr("添加订单") if orders else self.tr("添加物品"), icon="plus")
        add.clicked.connect(lambda: self._add(key, choice.currentData()))
        choice.selection_changed.connect(lambda: add.setEnabled(choice.currentData() is not None))
        toolbar.addWidget(add)
        layout.addLayout(toolbar)
        rows = QVBoxLayout()
        layout.addLayout(rows)
        return choice, add, rows

    def _sales(self):
        layout = self._page(
            "出售",
            self.tr("出售"),
            self.tr(
                "完工时只卖清单中选定星级的整堆物品。定时出售还会检查其他清单库存。临近周上限时自动减量，卖满后本周停止出售。"
            ),
        )
        group = SettingGroup()
        self._switch(group, "仅涨价时出售", self.tr("仅涨价时出售"), self.tr("价格固定的物品随时出售。"))
        self.sale_minutes = NumberBox(HOME_DEFAULTS["提前出售分钟数"], 1, MINUTES_PER_DAY)
        self.sale_minutes.spin_box.setAccessibleName(self.tr("提前出售分钟数"))
        self.sale_minutes.valueChanged.connect(partial(self._save, "提前出售分钟数"))
        self._switch(
            group,
            "定时收菜出售",
            self.tr("定时收菜出售"),
            self.tr("行情刷新前收菜并尝试出售一次。当天完工后已卖出过物品，就跳过本次定时收菜和出售。"),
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

        self.sale_choice, self.sale_add_button, self.sale_rows = self._item_list(
            layout, "出售清单", self.tr("出售清单")
        )

    def _render_items(self, key):
        crafting = key == "制作清单"
        if crafting:
            choice, add, container = self.choice, self.add_button, self.rows
        elif key == "订单黑名单":
            choice, add, container = self.order_choice, self.order_add_button, self.order_rows
        else:
            choice, add, container = self.sale_choice, self.sale_add_button, self.sale_rows
        while child := container.takeAt(0):
            widget = child.widget()
            assert widget is not None
            widget.hide()
            widget.deleteLater()
        rows = self._config[key]
        if key == "订单黑名单":
            for i, order_id in enumerate(rows):
                container.addWidget(self._order_card(i, order_id))
            available = (k for k in ORDER_CATALOG if k not in rows)
            choice.set_choices(build_order_choices(self, self.order_tiers, self.names, available), with_icons=True)
            add.setEnabled(False)
            return
        for i, entry in enumerate(rows):
            item = entry["item"]
            card = Card(look="inset")
            row = QHBoxLayout(card)
            row.addWidget(_picture(item))
            row.addWidget(Label(format_graded_name(self.names[item], item_grade(item)), "strong", word_wrap=True), 1)
            if crafting:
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
                button.clicked.connect(partial(self._move, i, offset, key))
                row.addWidget(button)
            container.addWidget(card)
        used = {row["item"] for row in rows}
        candidates = TERMINAL_RECIPES if crafting else SALE_PRICES
        available = (item for item in candidates if item not in used)
        choice.set_choices(build_recipe_choices(self.names, available), with_icons=True)
        choice.setCurrentIndex(-1)
        add.setEnabled(False)

    def _reserve(self, index, count):
        rows = list(self._config["制作清单"])
        rows[index] = {**rows[index], "reserve": count}
        self._save("制作清单", rows)

    def _move(self, index, offset, key="制作清单"):
        rows = list(self._config[key])
        entry = rows.pop(index)
        if offset:
            rows.insert(index + offset, entry)
        self._save(key, rows)
        self._render_items(key)

    def _add(self, key, item):
        if item is not None:
            if key == "订单黑名单":
                entry = item
            else:
                entry = {"item": item, "reserve": 0} if key == "制作清单" else {"item": item}
            self._save(key, [*self._config[key], entry])
            self._render_items(key)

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
            for name, box in self.ratios.items():
                box.setValue(values["产物比例"].get(name, 0))
            self.sale_minutes.setValue(values["提前出售分钟数"])
            self.sale_minutes.setEnabled(values["定时收菜出售"])
            self._render_items("订单黑名单")
            self._render_items("制作清单")
            self._render_items("出售清单")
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
