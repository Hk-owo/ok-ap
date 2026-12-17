"""Single-purpose actions on the shared home controls."""

from ok import WaitFailedException

from src.data.feature_list import FeatureList
from src.data.page import page_home, page_home_order
from src.home.harvest import claim_home
from src.home.planner import Order
from src.home.production import QUEUE_CLAIM_BOX
from src.home.reading import HomeReadError, ratio, recognize
from src.image.home_items import reference_frame
from src.image.home_order_board import board_row


def ensure_building_list(nav):
    # Menu and inventory icons can resemble building detail sprites.
    frame = nav.task.next_frame()
    if not nav.list_visible(frame) and not nav.queue_visible(frame) and not nav.task.ui_ensure(page_home):
        raise WaitFailedException("Could not reach home")
    nav.ensure_list()


def claim_production_buildings(task) -> bool:
    """Claim only production-building outputs on page_home without touching the ranch."""
    return claim_home(task, features=(FeatureList.home_building_claim,))


def claim_ranch(task) -> None:
    """Claim only ranch outputs on page_home without touching production buildings."""
    claim_home(task, features=(FeatureList.home_ranch_claim,))


def claim_building_finished(panel):
    """Click any available completed production slot in the currently open building."""
    return panel.task.wait_click_feature(
        FeatureList.home_hatch_collect,
        box=panel.task.box_of_screen(*QUEUE_CLAIM_BOX),
        time_out=0.25,
        raise_if_not_found=False,
        after_sleep=0,
    )


def planning_order_cards(board):
    """Read advanced orders without triggering automatic submissions."""
    if not board.task.ui_ensure(page_home_order):
        raise HomeReadError("Could not open the order board")
    total = board._wait_count()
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
        frame = board.task.next_frame()
        if frame is None or not board.task._ui_page_appear_in_frame(page_home_order, frame):
            raise HomeReadError("Order board changed")
        image = reference_frame(frame)
        for current in board_row(image):
            if current.x != card.x or abs(current.y - card.y) > 3 or current.tier != tier or not current.ready:
                continue
            amount = ratio(recognize(board.task, [current.quantity(image)])[0])
            if not amount or amount[1] != order.quantity or current.identify(image, order.quantity) != order.item:
                return False
            board.task.click(*current.button, after_sleep=0.8)
            board._wait_count(total - 1)
            return True
        return False
    return False
