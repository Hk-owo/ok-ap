"""Update the home terminal from a fresh collection and backpack scan."""

import json

from PySide6.QtCore import QLockFile

from src.core.base_game_task import BaseGameTask
from src.core.config_migration import migrate_home_daily
from src.core.user_data import HOME_RULES_FILE
from src.data.home_orders import TERMINAL_RECIPES, output_ids
from src.home.market import MINUTES_PER_DAY
from src.home.scheduler import refresh_inventory
from src.home.terminal import MAX_QUANTITY, HomeTerminal, available_stock, validate_request
from src.icons import Icons
from src.tasks.account_session import task_terminal
from src.tasks.daily.home_config import HomeSettings
from src.tasks.home_production import ProductionJob, run_production
from src.workshop.store import atomic_write


def _rules_file():
    try:
        rules = json.loads(HOME_RULES_FILE.read_bytes())
    except FileNotFoundError:
        return {}
    if not isinstance(rules, dict):
        raise ValueError("Invalid replenishment rules")
    return rules


def _check_rule(item, rule):
    validate_request(item, rule["quantity"], rule["kiln"])
    if (
        item not in TERMINAL_RECIPES
        or type(rule["enabled"]) is not bool
        or type(rule["threshold"]) is not int
        or not 1 <= rule["threshold"] <= MAX_QUANTITY
    ):
        raise ValueError("Invalid replenishment rule")


def read_rules(account):
    rules = {int(k): v for k, v in _rules_file().get(account, {}).items()}
    for item, rule in rules.items():
        _check_rule(item, rule)
    return rules


def save_rule(account, item, rule):
    if rule is not None:
        _check_rule(item, rule)
    HOME_RULES_FILE.parent.mkdir(parents=True, exist_ok=True)
    lock = QLockFile(str(HOME_RULES_FILE) + ".lock")
    if not lock.tryLock(1000):
        raise BlockingIOError(str(HOME_RULES_FILE))
    try:
        accounts = _rules_file()
        rules = accounts.setdefault(account, {})
        if rule is None:
            rules.pop(str(item), None)
        else:
            rules[str(item)] = rule
        atomic_write(HOME_RULES_FILE, json.dumps(accounts, ensure_ascii=False).encode())
    finally:
        lock.unlock()


def update_inventory(task, terminal, issued, scanned, *, collected_at=None):
    snapshot = refresh_inventory(task, terminal, scanned=scanned, collected_at=collected_at)
    stock = available_stock(snapshot)
    busy = {row["item"] for row in snapshot["requests"] + snapshot["batches"]}
    for item, rule in read_rules(terminal.account).items():
        if not rule["enabled"] or item in issued or item in busy:
            continue
        ids = output_ids(item)
        if scanned.issuperset(ids) and sum(stock[k] for k in ids) < rule["threshold"]:
            terminal.add_request(item, rule["quantity"], owner=f"rule/{item}", kiln=rule["kiln"])
            issued.add(item)
    return terminal.read()


class HomeInventoryTask(BaseGameTask):
    uses_home = True
    scroll_cursor_delay = 0.06
    once_sleep_time = 0.45
    queue_replay_safe = True
    sub_task_config_name = "HomeInventoryTask"

    @staticmethod
    def migrate_queue_options(options):
        return {key: value for key, value in options.items() if key != "自动开始制作"}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "更新背包库存"
        self.description = "一键收集家园并扫描背包，按补货规则下单。"
        self.icon = Icons.Task
        self.requested_terminal: HomeTerminal | None = None
        self.completed_runs = 0

    def disable(self):
        self.requested_terminal = None
        super().disable()

    def run(self):
        terminal = None
        if not self.has_account_binding and not vars(self).get("queue_context"):
            terminal, self.requested_terminal = self.requested_terminal, None
        completed = self.prepare(terminal=terminal)
        if completed and not self.has_account_binding:
            self.completed_runs += 1
        return completed

    def prepare(self, *, issued=None, terminal=None, scanned=None):
        terminal = task_terminal(self, terminal)
        update_inventory(
            self, terminal, issued if issued is not None else set(), scanned if scanned is not None else set()
        )
        return True


class HomeProductionTask(BaseGameTask):
    """一次性任务、家园终端和一键日常共用的制作与出售入口。"""

    scroll_cursor_delay = 0.06
    once_sleep_time = 0.45
    ensure_main_on_start = False
    owns_game = True
    uses_home = True
    standalone_start = True
    sub_task_config_name = "HomeProductionTask"
    sub_task_default_config = {"等待回访时关闭游戏": False, "关闭游戏等待分钟数": 30}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "等待制作出售"
        self.default_config.update(self.sub_task_default_config)
        self.config_description.update(
            {
                "等待回访时关闭游戏": self.tr("距离下次回访超过设定时间时关闭游戏，到点后重新拉起游戏继续执行。"),
                "关闭游戏等待分钟数": self.tr("下次回访剩余时间超过该分钟数时关闭游戏，支持普通窗口、子会话和云游戏。"),
            }
        )
        self.config_type.update(
            {
                "等待回访时关闭游戏": {"sub_configs": {True: ["关闭游戏等待分钟数"]}},
                "关闭游戏等待分钟数": {"min": 1, "max": MINUTES_PER_DAY, "step": 1},
            }
        )
        self.description = self.tr("处理当前账号的终端待办，等待制作完成并按家园每日设置出售。")
        self.icon = Icons.Task
        self.requested_terminal: HomeTerminal | None = None
        self.completed_runs = 0

    def disable(self):
        self.requested_terminal = None
        super().disable()

    def load_config(self):
        migrate_home_daily()
        super().load_config()

    @classmethod
    def close_game_after(cls, config):
        values = {**cls.sub_task_default_config, **(config or {})}
        enabled = values["等待回访时关闭游戏"]
        minutes = values["关闭游戏等待分钟数"]
        if type(enabled) is not bool or type(minutes) is not int or not 1 <= minutes <= MINUTES_PER_DAY:
            raise ValueError("Invalid close game wait time")
        return minutes * 60 if enabled else None

    def prepare(self, *, terminal=None, scanned=None) -> ProductionJob | None:
        from src.tasks.onetime.home_daily_task import HomeDailyTask

        terminal = task_terminal(self, terminal)
        home = next((t for t in self.executor.onetime_tasks if isinstance(t, HomeDailyTask)), None)
        settings = HomeSettings.read(self.account_scope.config_for(home) if home else {})
        config = self.config if self.has_account_binding else self.account_scope.config_for(self)
        job = ProductionJob.from_settings(
            self, terminal, settings, close_game_after=self.close_game_after(config), scanned=scanned
        )
        return job if job.has_work() else None

    def run(self):
        terminal, self.requested_terminal = self.requested_terminal, None
        job = self.prepare(terminal=terminal)
        if job is not None:
            self._logged_in = False
            self.ensure_main()
            if not run_production(
                self,
                job.terminal,
                job.scanned,
                sale_window=job.sale_window,
                close_game_after=job.close_game_after,
                sale_plan=job.sale_plan,
            ):
                return False
        self.completed_runs += 1
        return True
