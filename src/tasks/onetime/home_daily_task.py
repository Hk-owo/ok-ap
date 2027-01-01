"""家园每日。收菜后按配置顺序执行，所有制作共用同一账号的终端。"""

import time
from collections.abc import Callable
from copy import deepcopy

from ok import WaitFailedException

from src.core.base_game_task import BaseGameTask
from src.core.config_migration import HOME_WAIT_KEYS, legacy_sale_minutes, migrate_home_daily, migrate_home_options
from src.data.home_orders import output_ids
from src.data.page import PageNotFoundError
from src.home.farm_hut import FarmHut
from src.home.harvest import claim_home
from src.home.orders.board import OrderBoard
from src.home.reading import HomeReadError
from src.home.scheduler import (
    OrderSelectionTimeout,
    craftable_bound,
    refresh_inventory,
    select_orders,
)
from src.home.seed_shop import SeedShop
from src.icons import Icons
from src.tasks.account_session import task_terminal
from src.tasks.daily.home_config import HOME_DEFAULTS, HomeSettings
from src.tasks.home_production import ProductionJob
from src.tasks.onetime.home_inventory_task import HomeProductionTask, update_inventory


class HomeDailyTask(BaseGameTask):
    uses_home = True
    custom_account_editor = True
    scroll_cursor_delay = 0.06
    once_sleep_time = 0.45
    config_key_migrations = {"自动添加种子": "调整耕作小屋", "出售时间": "提前出售分钟数", "制作与出售": "制作"}
    config_value_migrations = {"提前出售分钟数": legacy_sale_minutes}
    sub_task_config_name = "HomeDailyTask"
    sub_task_default_config = HOME_DEFAULTS

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "家园每日"
        self.icon = Icons.Task
        self.description = "先收菜，再按「家园每日」页的设置执行。"
        self.default_config.update(deepcopy(HOME_DEFAULTS))
        self.config_type.update({key: {"hidden": True} for key in HOME_DEFAULTS})

    @staticmethod
    def migrate_queue_options(options):
        # 旧队列可带已删除的选种字段，忽略它们，按当前产物比例运行。
        migrated = migrate_home_options(options, partial=True)
        return {k: v for k, v in migrated.items() if k not in ("固定全种", "填充空位", *HOME_WAIT_KEYS)}

    def load_config(self):
        migrate_home_daily()
        super().load_config()

    def _orders(self, settings, terminal, issued, scanned, collected_at):
        self.info_set(self.tr("已提交订单"), 0)
        board = OrderBoard(self, blacklist=settings.order_blacklist, refresh_blacklist=settings.refresh_blacklist)
        if settings.ordinary:
            board.scan(
                ordinary=True,
                refresh_ordinary=settings.refresh_ordinary,
                on_submit=lambda n: self.info_set(self.tr("已提交订单"), n),
            )
        # 普通单先交，再盘点一次，确保虚拟配方与后面的 MAX 没有重复占用原料。
        snapshot = update_inventory(self, terminal, issued, scanned, collected_at=collected_at)
        # 旧订单不参与本轮原料分配。看板读取和选单都成功后才替换，空看板也会撤销旧请求。
        owner = "home.orders"
        other = [r for r in snapshot["requests"] if r.get("owner") != owner]
        scan = board.scan()
        if len(other) != len(snapshot["requests"]) and scan.skipped:
            self.log_info(f"家园每日: 有 {scan.skipped} 张订单未识别，保留旧订单并继续后续步骤")
            return
        try:
            recipe = select_orders({**snapshot, "requests": other}, scan.orders, settings.kiln)
        except OrderSelectionTimeout as exc:
            self.log_info(f"家园每日: 看板选单超时，保留旧订单并继续后续步骤: {exc}")
            return
        terminal.replace_virtual_request(snapshot["revision"], owner, recipe, kiln=settings.kiln)

    def _crafts(self, settings, terminal, scanned, collected_at):
        if not scanned:
            refresh_inventory(self, terminal, scanned=scanned, collected_at=collected_at)
        for item, reserve in settings.crafts:
            self.executor.check_enabled()
            snapshot = terminal.read()
            owner = f"home.daily/{item}"
            if any(row.get("owner") == owner for row in snapshot["requests"]):
                continue
            # 每次重新读取，先前的订单和清单项已经预留了材料。
            bound = craftable_bound(snapshot, item)
            if not bound.proven:
                self.log_info(f"家园每日: {item} 可制作量未完全判定，按已证下界 {bound.quantity} 处理")
            quantity = bound.quantity - reserve
            if quantity > 0:
                sale = settings.policy if any(k in settings.sale_items for k in output_ids(item)) else None
                terminal.add_request(item, quantity, owner=owner, sale=sale, revision=snapshot["revision"])

    def prepare(
        self, *, issued=None, settings=None, terminal=None, recover_farm: Callable[[Exception], None] | None = None
    ):
        """只登记请求。独立运行和一键日常都不在这里启动制作。"""
        settings = settings or HomeSettings.read(self.config)
        terminal = task_terminal(self, terminal) if settings.orders or settings.crafts else None
        collected_at = time.time()
        claim_home(self)
        if settings.limits:
            SeedShop(self).buy(settings.limits)
        completed = True
        if settings.ratios:
            try:
                FarmHut(self).adjust_daily(settings.ratios)
            except (HomeReadError, PageNotFoundError, WaitFailedException, TimeoutError) as exc:
                # 仅一键日常提供归位策略。归位失败继续抛出，成功则保留失败记录并从订单接着执行。
                if recover_farm is None:
                    raise
                recover_farm(exc)
                completed = False
        if terminal is not None:
            scanned = set()
            if settings.orders:
                self._orders(settings, terminal, issued if issued is not None else set(), scanned, collected_at)
            if settings.crafts:
                self._crafts(settings, terminal, scanned, collected_at)
        return completed

    def run(self):
        settings = HomeSettings.read(self.config)
        ctx = vars(self).get("queue_context")
        close_after = None
        if ctx:
            # 旧队列行的等待参数只覆盖本次运行，保留原方案。
            production = next((t for t in self.executor.onetime_tasks if isinstance(t, HomeProductionTask)), None)
            config = self.account_scope.config_for(production) if production else {}
            options = getattr(getattr(ctx, "member", None), "options", {})
            if isinstance(options, dict):
                config.update({key: options[key] for key in HOME_WAIT_KEYS if key in options})
            close_after = HomeProductionTask.close_game_after(config)
        self.prepare(settings=settings)
        if ctx:
            ProductionJob.from_settings(self, task_terminal(self), settings, close_game_after=close_after)
        return True
