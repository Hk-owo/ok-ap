"""Account ownership of the shared home inventory."""

from src.account.store import account_key, load_overrides
from src.home.home_terminal import home_terminal


def resolve_ledger_accounts(ledger):
    """Normalize local labels registered after a rule was saved, without merging owners."""
    data = load_overrides()
    active = account_key(ledger.account, data)
    saved = {account_key(owner, data): rules for owner, rules in ledger.saved_rules.items()}
    if active in saved or len(saved) != len(ledger.saved_rules):
        raise ValueError("Ambiguous home account ownership")
    ledger.account = active
    ledger.saved_rules = saved


def check_terminal_account(task, ledger):
    """A daily login must not apply another account's restock rules or replace its inventory."""
    if ledger.account and task.current_account_id and account_key(ledger.account) != task.current_account_id:
        raise RuntimeError(task.tr("请核对账号与家园终端的归属。"))


def prepare_account_switch(task, ctx):
    """A scripted login invalidates the current backpack counts."""
    terminal = ctx.host.home_terminal if ctx else home_terminal
    ledger = terminal.read()
    if ledger.unsettled:
        raise RuntimeError(task.tr("请先完成或取消家园待办再重新绑定。"))
    if ledger.updated or ledger.tab_updated:
        terminal.mark_stale()
