from ok import WaitFailedException
from ok.task.exceptions import CaptureBusyException, CaptureException

from src.core.base_game_task import BaseGameTask
from src.data.page import PageNotFoundError
from src.home.harvest import claim_home
from src.home.home_terminal import home_terminal
from src.home.orders.board import OrderBoard
from src.home.reading import HomeReadError
from src.icons import Icons
from src.interaction.mouse import InputFocusError
from src.tasks.account_session import check_terminal_account
from src.tasks.queue_members import ReviewRequired


class HomeOrderTask(BaseGameTask):
    uses_home = True
    submits_home_orders = True
    scroll_cursor_delay = 0.06
    once_sleep_time = 0.45
    sub_task_config_name = "HomeOrderTask"
    sub_task_default_config = {"提交普通订单": False, "使用元素石炉转换": False, "自动开始制作并提交": True}
    queue_config_overrides = {"自动开始制作并提交": False}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "一键家园订单"
        self.description = "提交可交付的家园订单，缺少的物品加入家园终端。"
        self.icon = Icons.Task
        self.default_config.update(self.sub_task_default_config)
        self.config_description.update(
            {"自动开始制作并提交": self.tr("制作缺少的物品，确认入包后返回看板交单。超级队列调用时由随队制作接管。")}
        )

    def run(self):
        ctx = vars(self).get("queue_context")
        terminal = ctx.host.home_terminal if ctx else home_terminal
        ledger = terminal.read()
        check_terminal_account(self, ledger)
        if ledger.uncertain and not any(b.kind == "item" for b in ledger.running):
            raise ReviewRequired(self.tr("上次开工结果不明，请核对生产槽后更新背包库存。"))
        return _process_orders(self, terminal, ledger)


def _process_orders(task, terminal, ledger):
    config = task.config if task.config is not None else task.default_config
    auto = config.get("自动开始制作并提交", True) is True
    counter = task.tr("已提交订单")
    task.info_set(counter, 0)
    board = OrderBoard(task)
    issued: set[int] = set()

    def complete_plan(submitted, *, refresh=False):
        if (
            not terminal.run(task, issued=issued, refresh=refresh, include_equipment=False)
            or not terminal.read().ready_to_deliver
        ):
            return False
        submit_reserved_orders(task, board, terminal, submitted=submitted)
        return True

    # A restart between waves can leave a valid-looking snapshot from the previous run.
    # Only a newly scanned board can share fulfil_orders' inventory check.
    if auto and ledger.deliver_after:
        return complete_plan(0, refresh=True)
    if any(b.kind == "item" for b in ledger.running):
        current = terminal.refresh(task, issued=issued, replenish=False)
        if current.uncertain:
            raise ReviewRequired(task.tr("上次开工结果不明，请核对生产槽后更新背包库存。"))
        if any(b.kind == "item" for b in current.running):
            return not auto
    else:
        claim_home(task)
    scan = board.scan(
        ordinary=config.get("提交普通订单", False),
        on_submit=lambda n: task.info_set(counter, n),
    )
    state = terminal.read()
    if not scan.orders and not state.item_requests and not any(r.enabled for r in state.rules.values()):
        if state.updated or state.tab_updated:
            with terminal.edit() as state:
                state.mark_stale()
                state.order({}, kiln=False)
        return True
    accepted = terminal.fulfil_orders(
        task,
        scan.orders,
        issued=issued,
        kiln=config.get("使用元素石炉转换", False),
        followup=auto or vars(task).get("queue_production", False),
    )
    if auto and accepted and not complete_plan(scan.submitted):
        return False
    task.log_info("Home order processing finished")
    return True


def submit_reserved_orders(task, board, terminal, *, submitted=None):
    """Disarm before clicking and release only reservations confirmed by the board counter."""
    with terminal.edit() as state:
        if not state.ready_to_deliver:
            raise ReviewRequired(task.tr("运行记录已变化，请重新核对。"))
        expected = state.deliver_after
        kiln = state.delivery_kiln
        state.deliver_after = 0
        state.delivery_kiln = None
        state.mark_stale()

    ctx = vars(task).get("queue_context")
    if ctx:
        ctx.pending_review = task.tr("订单未全部确认交付，请核对看板和终端预留。")

    def acknowledge(order):
        with terminal.edit() as current:
            current.confirm_delivery(order)
        if ctx and not current.delivery:
            ctx.pending_review = ""
        if submitted is not None:
            task.info_set(task.tr("已提交订单"), submitted + expected - len(current.delivery_orders))

    try:
        scan = board.scan(planned=state.delivery_orders, on_delivery=acknowledge)
    except (
        InputFocusError,
        CaptureBusyException,
        CaptureException,
        PageNotFoundError,
        WaitFailedException,
        HomeReadError,
        TimeoutError,
    ) as exc:
        # 开看板、识别首行时中断，且从未尝试交单。只恢复完全相同的预留，下次先重新查包。
        if ctx and board.submission_started is False:
            with terminal.edit() as current:
                if current != state:
                    raise ReviewRequired(task.tr("运行记录已变化，请重新核对。")) from exc
                current.deliver_after = expected
                current.delivery_kiln = kiln
            ctx.pending_review = ""
            ctx.replay_checkpoint = ctx.checkpoint
        raise
    if scan.submitted != expected or terminal.read().delivery:
        raise ReviewRequired(task.tr("订单未全部确认交付，请核对看板和终端预留。"))
