"""Order domain executor: read planned board cards and submit verified deliveries."""

from ok import TaskDisabledException, WaitFailedException

from src.data.page import PageNotFoundError
from src.home.reading import HomeReadError

from ..runtime.models import Action, ActionResult, Demand
from ..runtime.registry import ActionRegistry
from .host_bridge import planning_order_cards, submit_planned_order


class OrderExecutor:
    """Register orders.submit onto ActionRegistry."""

    def __init__(self, task, *, board=None):
        self.task = task
        self.board = board
        self.cards: dict[str, tuple[int, object]] = {}

    def read_orders(self):
        if self.board is None:
            from src.home.orders.board import OrderBoard

            self.board = OrderBoard(self.task)
        for i, (_, card, order) in enumerate(planning_order_cards(self.board)):
            key = f"order_{i}"
            self.cards[key] = (card.tier, order)
            yield key, Demand(key, str(order.item), order.quantity, "order")

    def submit(self, action: Action) -> ActionResult:
        if action.blocked:
            raise ValueError("deferred action cannot execute")
        p = action.params
        tier, order = self.cards[action.shares[0].demand]
        if str(order.item) != p["item"] or order.quantity != p["quantity"]:
            raise ValueError("order changed")
        if self.board is None:
            raise ValueError("order board not initialized")
        try:
            if submit_planned_order(self.board, tier, order):
                return ActionResult(action.id, "SUCCESS", order.quantity)
        except TaskDisabledException:
            raise
        except (HomeReadError, WaitFailedException, PageNotFoundError) as exc:
            return ActionResult(action.id, "UNKNOWN", reason=str(exc))
        return ActionResult(action.id, "FAILED", reason="card not ready")

    def register(self, registry: ActionRegistry) -> ActionRegistry:
        registry.register("orders", "submit", self.submit)
        return registry
