"""Settle terminal targets on confirmed enqueue and track ingredients until collection."""

from collections import Counter
from contextlib import contextmanager

from src.home.inventory import HomeInventory

from ..runtime.models import Demand


def resolve_home_account(term_state, config: dict | None = None) -> str:
    """Resolve the active home account, preferring the bound terminal account."""
    cfg = str((config or {}).get("账号标识") or "default").strip() or "default"
    bound = str(getattr(term_state, "account", "") or "").strip()
    if bound:
        if cfg != "default" and cfg != bound:
            raise ValueError("请核对账号与家园终端的归属。")
        return bound
    return cfg


def queue_owned(req):
    return bool(req.owner or req.source == "queue")


def eligible(req, index):
    return not queue_owned(req) and str(req.item) in index.products


def terminal_demands(state, index):
    return tuple(
        Demand(f"term_{i}_{req.item}", str(req.item), req.remaining, "short_term", allow_kiln=req.kiln)
        for i, req in enumerate(state.pending)
        if eligible(req, index)
    )


class TerminalSession:
    def __init__(self, task, store, state, index):
        self.task = task
        self.store = store
        self.state = state
        self.index = index
        self.inventory = HomeInventory(task)
        self.received = Counter()
        positions = {id(req): i for i, req in enumerate(state.requests)}
        self.targets = {
            f"term_{i}_{req.item}": positions[id(req)] for i, req in enumerate(state.pending) if eligible(req, index)
        }
        self.ingredients = state.ingredients.copy()

    @contextmanager
    def edit(self):
        with self.store.edit() as current:
            if current != self.state:
                raise RuntimeError(self.task.tr("运行记录已变化，请重新核对。"))
            # Keep launch IDs stable across store reloads and completed row removal.
            original = current.requests
            yield current
        if original is not current.requests:
            positions = {id(req): i for i, req in enumerate(current.requests)}
            self.targets = {key: positions[id(original[i])] for key, i in self.targets.items() if original[i].remaining}
        self.state = current

    def scan(self):
        counts = self.inventory.scan()
        with self.edit() as state:
            before = state.running.copy()
            # Restrict attribution even when a queue member ordered the same item first.
            requests = state.requests
            state.requests = []
            state.snapshot(counts)
            # Manual targets settle at enqueue. Legacy running rows have no
            # request identity, so inventory gains cannot settle them either.
            self.received.update(before - state.running)
            state.requests = [r for r in requests if r.remaining]
        return counts

    def collected(self, ids, outputs):
        """Credit collected inventory without settling requests a second time."""
        with self.edit() as state:
            credits = Counter({int(k): n for k, n in outputs.items()})
            for key in ids:
                if key not in self.ingredients:
                    continue
                item, original = self.ingredients[key]
                _, outstanding = state.ingredients.pop(key, (item, 0))
                # A scan may already have received part or all of this batch.
                credits[item] = max(0, credits[item] - (original - outstanding))
                state.running -= Counter({item: outstanding})
                if outstanding:
                    state.slots.clear()
                    state.next_check = 0
            self.received.update(credits)
            state.stock.update(+credits)
            state.stale = True
        for key in ids:
            self.ingredients.pop(key, None)

    def invalidate(self, _quantity=None):
        with self.edit() as state:
            state.stale = True

    def reserve(self, item, amount):
        with self.edit() as state:
            state.stale = True
            state.uncertain[item] += amount

    def started(self, item, amount, costs=None, action=None):
        targets = Counter()
        tracked = amount if action is None else 0
        if action is not None:
            left = amount
            for share in action.shares:
                quantity = min(left, share.quantity)
                if share.path:  # Includes the production leg of board orders.
                    tracked += quantity
                elif share.demand in self.targets:
                    targets[share.demand] += quantity
                left -= quantity
        with self.edit() as state:
            state.uncertain -= Counter({item: amount})
            state.stock -= Counter({int(k): n for k, n in (costs or {}).items() if int(k) > 0})
            state.stale = True
            if tracked:
                state.slots.clear()
                state.next_check = 0
                state.running[item] += tracked
                if action is not None:
                    state.ingredients[action.id] = (item, tracked)
            for demand, quantity in targets.items():
                request = state.requests[self.targets[demand]]
                if request.item == item:
                    request.done += min(request.remaining, quantity)
            state.requests = state.pending
        if tracked and action is not None:
            self.ingredients[action.id] = (item, tracked)
