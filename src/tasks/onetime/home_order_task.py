from src.core.base_game_task import BaseGameTask
from src.home.harvest import claim_home
from src.home.orders.board import OrderBoard
from src.home.scheduler import TerminalRunner
from src.home.terminal import terminal_store
from src.icons import Icons
from src.tasks.account_session import home_session


class HomeOrderTask(BaseGameTask):
    uses_home = True
    submits_home_orders = True
    scroll_cursor_delay = 0.06
    once_sleep_time = 0.45

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "一键家园订单"
        self.description = "提交可交付的家园订单，缺少的物品加入家园终端。"
        self.icon = Icons.Task
        self.default_config = {"提交普通订单": False, "使用元素石炉转换": False}

    def run(self):
        ctx = vars(self).get("queue_context")
        store = ctx.host.home_store if ctx else terminal_store
        with home_session(self, store) as ledger:
            if ledger.running or ledger.uncertain:
                raise RuntimeError(self.tr("有批次尚未核实入包，请检查游戏后更新库存。"))
            _process_orders(self, store)


def _process_orders(task, store):
    counter = task.tr("已提交订单")
    task.info_set(counter, 0)
    claim_home(task)
    board = OrderBoard(task)
    scan = board.scan(
        ordinary=task.config.get("提交普通订单", False),
        on_submit=lambda n: task.info_set(counter, n),
    )
    state = store.read()
    if not scan.orders and not state.pending and not any(r.enabled for r in state.rules.values()):
        if state.updated:
            with store.edit() as state:
                state.stale = True
                state.order({}, kiln=False)
        return
    TerminalRunner(task, store).fulfil_orders(
        scan.orders,
        kiln=task.config.get("使用元素石炉转换", False),
        followup=vars(task).get("queue_production", False),
    )
    task.log_info("Home order processing finished")
