"""Single-purpose actions on the shared home controls."""

from ok import TaskDisabledException, WaitFailedException

from src.data.feature_list import FeatureList
from src.data.page import PageNotFoundError, page_home, page_home_order
from src.home.harvest import claim_home
from src.home.hatch import HatchClaimFailed
from src.home.planner import Order
from src.home.production import QUEUE_CLAIM_BOX
from src.home.reading import HomeReadError, ratio, recognize
from src.image.home_items import reference_frame
from src.image.home_order_board import board_row

from ..runtime.models import Action, ActionResult, Demand
from ..runtime.registry import FARM_ADD_SEEDS, HATCH_COLLECT, HATCH_INCUBATE, RANCH_COLLECT


def ensure_building_list(nav):
    # Menu and inventory icons can resemble building detail sprites.
    frame = nav.task.next_frame()
    if not nav.list_visible(frame) and not nav.queue_visible(frame) and not nav.task.ui_ensure(page_home):
        raise WaitFailedException("Could not reach home")
    nav.ensure_list()


def claim_production_buildings(task) -> bool:
    """Claim only production-building outputs on page_home without touching the ranch."""
    claimed = claim_home(task, features=(FeatureList.home_building_claim,))
    if claimed is None:
        raise HomeReadError("production collection not confirmed")
    return claimed


def claim_ranch(task) -> bool | None:
    """Claim only ranch outputs on page_home without touching production buildings."""
    return claim_home(task, features=(FeatureList.home_ranch_claim,))


def claim_building_finished(panel):
    """Click any available completed production slot in the currently open building."""
    box = panel.task.box_of_screen(*QUEUE_CLAIM_BOX)
    claimed = None
    for frame in panel.task.loop(1.0, raise_if_time_out=False):
        if frame is None:
            continue
        if target := panel.task.find_one(FeatureList.home_hatch_collect, box=box, frame=frame):
            panel.task.click(target, after_sleep=0)
            claimed = target
        elif claimed is not None:
            return claimed
    return claimed


def planning_order_cards(board):
    """Read advanced orders without triggering automatic submissions."""
    if not board.task.ui_ensure(page_home_order):
        raise HomeReadError("Could not open the order board")
    total = board._read_count()
    if total > 4:
        board.task.scroll_relative(0.665, 0.5, 100, after_sleep=0.25)
    previous = None
    for offset in range(0, total, 4):
        if offset:
            board.task.scroll_relative(0.665, 0.5, -15, after_sleep=0.22)
        image, cards = board._row(offset // 4, min(4, total - offset), previous)
        previous = cards[0].y
        targets = [card for card in cards if card.tier > 1]
        labels = recognize(board.task, [card.quantity(image) for card in targets]) if targets else []
        for card, label in zip(targets, labels, strict=True):
            amount = ratio(label)
            if not amount or not (item := card.identify(image, amount[1])):
                raise HomeReadError("Cannot verify order identity")
            yield total, card, Order(item, amount[1])


def submit_planned_order(board, tier, order) -> bool:
    """Recheck identity and quantity immediately before the single delivery click."""
    for total, card, observed in planning_order_cards(board):
        if not card.ready or card.tier != tier or observed != order:
            continue
        submitted = False
        retry_at = 0.0
        for current_frame in board.task.loop(6, raise_if_time_out=False):
            if current_frame is None or not board.task._ui_page_appear_in_frame(page_home_order, current_frame):
                continue
            image = reference_frame(current_frame)
            if submitted and board._count(image) == total - 1:
                return True
            now = board.task.active_time()
            if now < retry_at:
                continue
            for current in board_row(image):
                if current.x != card.x or abs(current.y - card.y) > 3 or current.tier != tier or not current.ready:
                    continue
                amount = ratio(recognize(board.task, [current.quantity(image)])[0])
                if not amount or amount[1] != order.quantity or current.identify(image, order.quantity) != order.item:
                    if submitted:
                        break
                    return False
                board.task.click(*current.button, after_sleep=0)
                submitted = True
                retry_at = now + 0.8
                break
            else:
                if not submitted:
                    return False
        if submitted:
            raise HomeReadError("Could not confirm order delivery")
        return False
    return False


class DailyExecutor:
    def __init__(self, task, *, add_seeds=None):
        self.task = task
        self._add_seeds = add_seeds

    def add_seeds(self, action: Action) -> ActionResult:
        if action.blocked:
            raise ValueError("deferred action cannot execute")
        if (action.module, action.behavior) != FARM_ADD_SEEDS:
            raise ValueError(f"unsupported daily action: {action.module}.{action.behavior}")
        try:
            if self._add_seeds is None:
                return ActionResult(action.id, "FAILED", reason="farm unavailable")
            self._add_seeds(self.task, action.params)
        except TaskDisabledException:
            raise
        except (HomeReadError, WaitFailedException, PageNotFoundError, TimeoutError) as exc:
            return ActionResult(action.id, "UNKNOWN", reason=str(exc))
        return ActionResult(action.id, "SUCCESS", 1)


class HatchExecutor:
    def __init__(self, task, *, collector=None, incubator=None):
        self.task = task
        self.collector = collector
        self.incubator = incubator

    def collect(self, action: Action) -> ActionResult:
        if action.blocked:
            raise ValueError("deferred action cannot execute")
        if (action.module, action.behavior) != HATCH_COLLECT:
            raise ValueError(f"unsupported hatch action: {action.module}.{action.behavior}")
        try:
            if self.collector is None:
                from src.home.hatch import HatchCollector

                self.collector = HatchCollector(self.task)
            self.collector.run()
        except TaskDisabledException:
            raise
        except (HatchClaimFailed, WaitFailedException, HomeReadError) as exc:
            return ActionResult(action.id, "UNKNOWN", reason=str(exc))
        return ActionResult(action.id, "SUCCESS", 1)

    def incubate(self, action: Action) -> ActionResult:
        if action.blocked:
            raise ValueError("deferred action cannot execute")
        if (action.module, action.behavior) != HATCH_INCUBATE:
            raise ValueError(f"unsupported hatch action: {action.module}.{action.behavior}")
        include_special = bool(action.params.get("include_special", False))
        try:
            if self.incubator is None:
                from src.home.incubate import HatchIncubator

                self.incubator = HatchIncubator(self.task, include_special=include_special)
            else:
                self.incubator.include_special = include_special
            self.incubator.run()
        except TaskDisabledException:
            raise
        except (HatchClaimFailed, WaitFailedException, HomeReadError) as exc:
            return ActionResult(action.id, "UNKNOWN", reason=str(exc))
        return ActionResult(action.id, "SUCCESS", 1)


class RanchExecutor:
    def __init__(self, task, *, claim=None):
        self.task = task
        self.claim = claim

    def collect(self, action: Action) -> ActionResult:
        if action.blocked:
            raise ValueError("deferred action cannot execute")
        if (action.module, action.behavior) != RANCH_COLLECT:
            raise ValueError(f"unsupported ranch action: {action.module}.{action.behavior}")
        try:
            if (self.claim or claim_ranch)(self.task) is None:
                return ActionResult(action.id, "UNKNOWN", reason="ranch collection not confirmed")
        except TaskDisabledException:
            raise
        except (HomeReadError, WaitFailedException, PageNotFoundError, TimeoutError) as exc:
            return ActionResult(action.id, "UNKNOWN", reason=str(exc))
        return ActionResult(action.id, "SUCCESS", 1)


class OrderExecutor:
    def __init__(self, task, *, board=None):
        self.task = task
        self.board = board
        self.cards: dict[str, tuple[int, Order]] = {}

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
