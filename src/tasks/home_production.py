"""同一账号的一次制作回访。等待、让位和结束由调用方决定。"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING

from src.core.game_lifecycle import wait_with_game_closed
from src.home.market import SaleWindow
from src.home.sales import HomeSales
from src.home.scheduler import CommitConflictError, due_for_collection, process_sales, run_once
from src.home.terminal import HomeTerminal

if TYPE_CHECKING:
    from src.tasks.daily.home_config import HomeSettings


def has_production_work(snapshot) -> bool:
    """账本中有需要制作、收取或完工出售的工作。未来的定时出售单独处理。"""
    return bool(snapshot["requests"] or snapshot["batches"] or snapshot.get("sales"))


@dataclass
class ProductionJob:
    terminal: HomeTerminal
    scanned: set[int] = field(default_factory=set)
    sale_window: SaleWindow | None = None
    close_game_after: float | None = None
    sale_plan: dict[int, str] | None = None

    @classmethod
    def from_settings(cls, task, terminal, settings: HomeSettings, *, close_game_after, scanned=None):
        ctx = vars(task).get("queue_context")
        job = cls(terminal, scanned if scanned is not None else set())
        if not (ctx and ctx.host.trial):
            job.sale_plan = settings.sale_plan
            if settings.minutes_before_reset is not None and settings.policy:
                job.sale_window = SaleWindow(
                    HomeSales(task).account(), settings.sale_items, settings.policy, settings.minutes_before_reset
                )
            job.close_game_after = close_game_after
        if ctx and terminal is ctx.host.home_terminal:
            ctx.host.sale_plan = job.sale_plan
            ctx.host.sale_window = job.sale_window
            ctx.host.close_game_after = job.close_game_after
        return job

    def has_work(self):
        now = time.time()
        return has_production_work(self.terminal.read()) or (
            self.sale_window is not None and self.sale_window.next_at(now) <= now
        )

    def deadline(self, eta: float) -> float:
        if self.sale_window:
            return min(eta, self.sale_window.next_at(time.time()))
        return eta

    def advance(self, task, *, produce=True, include_equipment=True):
        """执行到需要等待或已结束为止。一次访问内合并到点收菜和完工出售。"""
        now = time.time()
        sale_at = self.sale_window.next_at(now) if self.sale_window else None
        if sale_at is not None and sale_at <= now:
            process_sales(task, self.terminal, self.scanned, window=self.sale_window, sale_plan=self.sale_plan)
        if not produce:
            return "done", None
        status, detail = run_once(
            task, self.terminal, scanned=self.scanned, include_equipment=include_equipment, sale_plan=self.sale_plan
        )
        if status == "waiting":
            detail = self.deadline(detail)
        elif sale_at is not None and now < sale_at <= time.time():
            process_sales(task, self.terminal, self.scanned, window=self.sale_window, sale_plan=self.sale_plan)
        return status, detail


def run_production(
    task,
    terminal,
    scanned,
    *,
    request_id=None,
    include_equipment=True,
    sale_window=None,
    close_game_after=None,
    sale_plan=None,
):
    """独立制作没有其他成员可让位，等待期间仍检查到期批次和定时出售。"""
    job = ProductionJob(terminal, scanned, sale_window, close_game_after, sale_plan)
    cooldowns = {}
    wake_at = 0
    hibernation_failed_for = None
    for _ in task.loop(time_out=float("inf"), yield_frame=False):
        task.executor.check_enabled()
        if request_id is not None and not any(r["id"] == request_id for r in terminal.read()["requests"]):
            return False
        now = time.time()
        delay = wake_at - now
        if delay > 0 and not due_for_collection(
            terminal.read()["batches"], now, cooldowns, include_equipment=include_equipment
        ):
            if close_game_after is not None and delay > close_game_after and hibernation_failed_for != wake_at:

                def should_wake():
                    if request_id is not None and not any(r["id"] == request_id for r in terminal.read()["requests"]):
                        return True
                    return due_for_collection(
                        terminal.read()["batches"], time.time(), cooldowns, include_equipment=include_equipment
                    )

                def should_relaunch():
                    if request_id is None:
                        return True
                    return any(r["id"] == request_id for r in terminal.read()["requests"])

                restarted = wait_with_game_closed(
                    task,
                    wake_at,
                    should_wake=should_wake,
                    should_relaunch=should_relaunch,
                    on_closed=lambda due: task.info_set(
                        task.tr("预计回访"),
                        f"{datetime.fromtimestamp(due).strftime('%m-%d %H:%M:%S')} ({task.tr('已关闭游戏')})",
                    ),
                    on_relaunching=lambda: task.info_set(task.tr("预计回访"), task.tr("正在重新启动游戏…")),
                )
                if restarted is True:
                    job.scanned.clear()
                    task.info_set(task.tr("预计回访"), "—")
                    continue
                if restarted is None:
                    return False
                hibernation_failed_for = wake_at
            task.sleep(min(delay, 1.0))
            continue
        try:
            status, detail = job.advance(task, include_equipment=include_equipment)
        except CommitConflictError as exc:
            task.log_warning(str(exc))
            task.info_set(task.tr("待核对"), str(exc))
            return False
        if request_id is not None and not any(r["id"] == request_id for r in terminal.read()["requests"]):
            return True
        if status == "waiting":
            wake_at = detail
        elif status == "blocked":
            task.log_warning(detail[1])
            task.info_set(task.tr("Error"), detail[1])
            return False
        elif status == "done":
            return True
        else:
            raise ValueError(status)
