"""Coordinate real login changes with queue recovery and the home terminal."""

from contextlib import contextmanager, nullcontext

from src.account.store import account_key, load_overrides
from src.home.terminal import terminal_store
from src.super_queue.store import RuntimeStore


def resolve_ledger_accounts(ledger):
    """Normalize local labels registered after a rule was saved, without merging owners."""
    data = load_overrides()
    active = account_key(ledger.account, data)
    saved = {account_key(owner, data): rules for owner, rules in ledger.saved_rules.items()}
    if active in saved or len(saved) != len(ledger.saved_rules):
        raise ValueError("Ambiguous home account ownership")
    ledger.account = active
    ledger.saved_rules = saved


@contextmanager
def switching_accounts(task, ctx):
    """Own the executor lease until the last round, including login and cleanup."""
    runtime = ctx.host.runtime if ctx else RuntimeStore()
    store = ctx.host.home_store if ctx else terminal_store
    with nullcontext() if ctx else runtime.claim():
        previous = runtime.read() if ctx else runtime.latest()
        allowed = {ctx.member.id} if ctx and not ctx.host.trial else set()
        if previous and previous.runs.keys() - allowed:
            raise RuntimeError(task.tr("请先恢复或结束上次运行的待办。"))
        # Persist the barrier *before* logout. Even a killed process can leave
        # the game on a different account. Only the confirmation UI clears it.
        with store.edit(allow_review=True) as ledger:
            try:
                ledger.begin_switch()
            except ValueError as exc:
                raise RuntimeError(task.tr("请先完成或取消家园待办再重新绑定。")) from exc
        runtime.hold.touch()
        yield


@contextmanager
def home_session(task, store):
    """Standalone tasks share the queue's lease. Queued tasks already own it."""
    ctx = vars(task).get("queue_context")
    with nullcontext() if ctx else RuntimeStore().claim():
        ledger = store.read()
        expected = ctx.queue.state.plan.account if ctx else vars(task).pop("requested_account", None)
        if ledger.account_review or (expected is not None and ledger.account != expected):
            raise RuntimeError(task.tr("请核对账号与家园终端的归属。"))
        yield ledger
