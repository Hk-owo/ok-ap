"""Dispatch a product-priority queue and report confirmed production quantities."""

import math

from src.core.base_game_task import BaseGameTask
from src.data.home_products import (
    BUILDINGS,
    HOME_PRODUCTS,
    MAX_REQUESTED_QUANTITY,
    QUEUE_KEY,
    migrate_production_rows,
    production_row_building,
)
from src.icons import Icons
from src.tasks.home_orders.interface import OrderReadError
from src.tasks.home_production.buildings import ProductionBuildingTask, ProductionEntry, ProductionStatus


class HomeProductionTask(BaseGameTask):
    repeat_config_key = "循环运行"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = self.tr("生产队列")
        self.description = self.tr("在家园建筑中为指定产品安排生产。")
        self.icon = Icons.Task
        self.default_config = {QUEUE_KEY: [], self.repeat_config_key: False}
        self.config_description = {self.repeat_config_key: "等待空位并继续排产，已排产数量跨轮累计。"}
        self.config_type = {QUEUE_KEY: {"type": "home_production_queue"}}
        self.production_progress: tuple[tuple[tuple[str, str, int], str, str, str], ...] = ()

    def load_config(self):
        super().load_config()
        self.config[QUEUE_KEY] = migrate_production_rows(self.config[QUEUE_KEY])

    def info_clear(self):
        super().info_clear()
        self.production_progress = ()

    def _configured_entries(self):
        return self.production_entries(self.config.get(QUEUE_KEY, []))

    def production_entries(self, rows):
        if not isinstance(rows, list) or not rows:
            raise OrderReadError(self.tr("请先添加家园产品和数量。"))
        entries = []
        for position, row in enumerate(rows, 1):
            if not isinstance(row, dict):
                raise OrderReadError(self.tr("生产队列含有无效的产品或数量。"))
            building = production_row_building(row)
            if building not in BUILDINGS:
                raise OrderReadError(self.tr("请为队列第 {number} 项选择建筑。").format(number=position))
            product = row.get("product")
            if (
                not isinstance(product, str)
                or product not in HOME_PRODUCTS
                or building not in HOME_PRODUCTS[product].buildings
            ):
                raise OrderReadError(self.tr("请为队列第 {number} 项选择产品。").format(number=position))
            quantity = row.get("quantity", 1)
            if type(quantity) is not int or not 1 <= quantity <= MAX_REQUESTED_QUANTITY:
                raise OrderReadError(self.tr("生产队列含有无效的产品或数量。"))
            entries.append(ProductionEntry(building, product, quantity))
        return entries

    def _publish_progress(self, entries):
        progress = []
        for index, entry in enumerate(entries, 1):
            count = f"{entry.scheduled} / {entry.quantity}"
            if entry.scheduled == entry.quantity:
                status = f"✓ {self.tr('已排产')}"
            elif entry.status is ProductionStatus.UNCONFIRMED:
                status = self.tr("批次待核对")
            elif entry.scheduled:
                status = self.tr("已排产")
            else:
                status = self.tr("待生产")
            reason = self.tr(entry.status.value) if entry.status not in (None, ProductionStatus.UNCONFIRMED) else ""
            progress.append((entry.selection, count, status, reason))
            if self.production_progress[index - 1 : index] != (progress[-1],):
                name = self.tr(HOME_PRODUCTS[entry.product].name)
                self.info_set(f"{index}. {name}", " · ".join(filter(None, (count, status, reason))))
        self.production_progress = tuple(progress)

    def run(self):
        entries = self._configured_entries()
        repeat = self.config.get(self.repeat_config_key, False)
        buildings = {
            kind: ProductionBuildingTask(self, kind) for kind in dict.fromkeys(entry.building for entry in entries)
        }
        self.production_progress = ()
        self._publish_progress(entries)

        pending = entries
        for _ in self.loop(math.inf, yield_frame=False):
            next_round = []
            for entry in pending:
                self.executor.check_enabled()
                if self.paused:
                    self.executor.sleep(0.1)
                buildings[entry.building].produce(entry)
                if entry.needs_batch:
                    next_round.append(entry)
                self._publish_progress(entries)
            if not repeat or not next_round:
                return
            pending = next_round
            self.sleep(8)
