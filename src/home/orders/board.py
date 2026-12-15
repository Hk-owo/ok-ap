"""Read each board row once. Submitted cards leave holes until the board is reopened."""

import re
from collections.abc import Callable
from dataclasses import dataclass

import cv2

from src.data.page import page_home_order
from src.home.orders.planner import Order
from src.home.reading import HomeReadError, clean, ratio, recognize
from src.image.home_items import reference_frame
from src.image.home_order_board import board_row


@dataclass(slots=True)
class BoardScan:
    orders: list[Order]
    known_stock: dict[int, int]
    submitted: int


class OrderBoard:
    def __init__(self, task):
        self.task = task

    def _count(self, frame):
        (text,) = recognize(self.task, [frame[95:124, 1256:1330]])
        if not re.fullmatch(r"\d+/\d+", text):
            # Long translations can shift the counter relative to the centered title.
            words = self.task.ocr(0.55, 0.08, 0.76, 0.126, frame=frame, threshold=0.55)
            text = clean("".join(b.name for b in sorted(words, key=lambda b: b.center()[0])))
        if (match := re.search(r"(\d+)/(\d+)", text)) and 0 <= int(match[1]) <= int(match[2]) <= 15:
            return int(match[1])
        return None

    def _wait_count(self, expected=None):
        for frame in self.task.loop(6, raise_if_time_out=False):
            if frame is None or not self.task._ui_page_appear_in_frame(page_home_order, frame):
                continue
            image = reference_frame(frame)
            count = self._count(image)
            if count is not None and (expected is None or count == expected):
                return count
            self.task.sleep(0.12)
        raise HomeReadError(f"Could not confirm order count (expected {expected})")

    def _row(self, row, size, previous_y=None):
        previous = None
        for frame in self.task.loop(3, raise_if_time_out=False):
            if frame is None:
                continue
            image = reference_frame(frame)
            cards = board_row(image)
            # A partial scroll can still show four badges. Check the row's final position
            # and wait for the animation to stop before reading its quantity strips.
            if (
                len(cards) == size
                and len({c.x for c in cards}) == size
                and all(268 <= c.y <= 346 or (row and 565 <= c.y <= 622) for c in cards)
                and (previous_y is None or abs(cards[0].y - previous_y) > 3)
            ):
                sample = image[180:900:8, 635:1840:8]
                if previous is not None and cv2.absdiff(sample, previous).mean() < 1.2:
                    return image, cards
                previous = sample.copy()
            self.task.sleep(0.04)
        raise HomeReadError(f"Could not verify order row {row + 1} ({size} cards)")

    def _orders(self, frame, cards, known_stock):
        targets = [card for card in cards if card.tier > 1 and not card.ready]
        labels = recognize(self.task, [card.quantity(frame) for card in targets])
        for card, text in zip(targets, labels, strict=True):
            amount = ratio(text)
            if (
                amount
                and amount[0].isdecimal()
                and int(amount[0]) < amount[1]
                and (item := card.identify(frame, amount[1]))
            ):
                # A shortage is uncapped. Advanced products have no other uses in the
                # order graph, so their stock is already known without a second tab.
                if card.tier == 3:
                    known_stock[item] = int(amount[0])
                yield Order(item, amount[1])
                continue
            raise HomeReadError(f"Unknown tier {card.tier} order at {card.x}, {card.y}: {text!r}")

    def planning_cards(self):
        """Read advanced orders without triggering the legacy scan's automatic submissions."""
        if not self.task.ui_ensure(page_home_order):
            raise HomeReadError("Could not open the order board")
        total = self._wait_count()
        previous = None
        for offset in range(0, total, 4):
            if offset:
                self.task.scroll_relative(0.665, 0.5, -15, after_sleep=0.22)
            image, cards = self._row(offset // 4, min(4, total - offset), previous)
            previous = cards[0].y
            targets = [card for card in cards if card.tier > 1]
            labels = recognize(self.task, [card.quantity(image) for card in targets]) if targets else []
            for card, label in zip(targets, labels, strict=True):
                amount = ratio(label)
                if not amount or not (item := card.identify(image, amount[1])):
                    raise HomeReadError("Cannot verify order identity")
                yield total, card, Order(item, amount[1])

    def submit_planned(self, tier, order):
        """Recheck identity and quantity immediately before the single delivery click."""
        for total, card, observed in self.planning_cards():
            if not card.ready or card.tier != tier or observed != order:
                continue
            frame = self.task.next_frame()
            if frame is None or not self.task._ui_page_appear_in_frame(page_home_order, frame):
                raise HomeReadError("Order board changed")
            image = reference_frame(frame)
            for current in board_row(image):
                if current.x != card.x or abs(current.y - card.y) > 3 or current.tier != tier or not current.ready:
                    continue
                amount = ratio(recognize(self.task, [current.quantity(image)])[0])
                if not amount or amount[1] != order.quantity or current.identify(image, order.quantity) != order.item:
                    return False
                self.task.click(*current.button, after_sleep=0.8)
                self._wait_count(total - 1)
                return True
            return False
        return False

    def scan(
        self, *, ordinary=False, deliver_limit: int | None = None, on_submit: Callable[[int], None] | None = None
    ) -> BoardScan:
        """Directly submit enabled cards. After production only button states are needed."""
        if deliver_limit is not None and deliver_limit <= 0:
            return BoardScan([], {}, 0)
        if not self.task.ui_ensure(page_home_order):
            raise HomeReadError("Could not open the order board")
        initial = remaining = self._wait_count()
        orders = []
        previous_y = None
        known_stock = {}
        for offset in range(0, initial, 4):
            if offset:
                self.task.scroll_relative(0.665, 0.5, -15, after_sleep=0.22)
            image, cards = self._row(offset // 4, min(4, initial - offset), previous_y)
            previous_y = cards[0].y
            if deliver_limit is None:
                orders.extend(self._orders(image, cards, known_stock))
            for card in cards:
                if not card.ready or (card.tier == 1 and not ordinary):
                    continue
                # Another delivery in the row can spend the same stack.
                current = self.task.next_frame()
                if current is None or not self.task._ui_page_appear_in_frame(page_home_order, current):
                    raise HomeReadError("Left the order board before delivery")
                visible = board_row(reference_frame(current))
                if not any(
                    c.x == card.x and abs(c.y - card.y) <= 3 and c.tier == card.tier and c.ready for c in visible
                ):
                    if card.tier > 1 and deliver_limit is None:
                        updated = [c for c in visible if c.x == card.x and c.tier == card.tier and not c.ready]
                        orders.extend(self._orders(reference_frame(current), updated, known_stock))
                    continue
                self.task.click(*card.button, after_sleep=0.8)
                remaining = self._wait_count(remaining - 1)
                if on_submit is not None:
                    on_submit(initial - remaining)
                if deliver_limit is not None and initial - remaining >= deliver_limit:
                    return BoardScan([], {}, initial - remaining)

        # A delivery can spend material previously observed during this sweep.
        return BoardScan(orders, known_stock if remaining == initial else {}, initial - remaining)
