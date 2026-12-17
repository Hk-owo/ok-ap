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
        self.ingredients = {}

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
            credits = before - state.running
            self.received.update(credits)
            for request in requests:
                if queue_owned(request):
                    credits.pop(request.item, None)
            # Stock gains on tracked ingredients never settle manual requests.
            for item, quantity in self.ingredients.values():
                credits[item] = max(0, credits[item] - quantity)
            for request in requests:
                if eligible(request, self.index):
                    amount = min(request.remaining, credits[request.item])
                    request.done += amount
                    credits[request.item] -= amount
            state.requests = [r for r in requests if r.remaining]
        return counts

    def collected(self, ids, outputs):
        """Credit collected inventory without settling requests a second time."""
        tracked = Counter()
        for key in ids:
            if key in self.ingredients:
                item, amount = self.ingredients.pop(key)
                tracked[item] += amount
        with self.edit() as state:
            credits = Counter({int(k): n for k, n in outputs.items()})
            # A mixed batch may also contain final goods already settled at start.
            # Do not add an ingredient twice if a bag scan already found it.
            received = tracked & state.running & credits
            state.running -= received
            credits -= tracked - received
            self.received.update(credits)
            state.stock.update(credits)
            state.stale = True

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
                state.running[item] += tracked
            for demand, quantity in targets.items():
                request = state.requests[self.targets[demand]]
                if request.item == item:
                    request.done += min(request.remaining, quantity)
            state.requests = state.pending
        if tracked and action is not None:
            self.ingredients[action.id] = (item, tracked)
