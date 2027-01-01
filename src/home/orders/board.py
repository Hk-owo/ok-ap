"""Read each board row once. Submitted cards leave holes until the board is reopened."""

import re
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass

import cv2

from src.core.detector.ocr_detector import OcrPoll
from src.data.home_orders import ORDER_CATALOG
from src.data.home_tabs import Order
from src.data.page import page_home_order
from src.home.reading import HomeReadError, clean, ratio, recognize, unmet_order_totals
from src.image.home_items import reference_frame
from src.image.home_order_board import OrderMatchError, board_row, next_row_at_original_position
from src.interaction.cloud_game import cloud_scroll_budget


@dataclass(slots=True)
class BoardScan:
    orders: list[Order]
    submitted: int
    skipped: int = 0


class OrderBoard:
    def __init__(self, task, *, blacklist=(), refresh_blacklist=True):
        self.task = task
        self.blacklist = defaultdict(set)
        self.production_blacklist = set()
        for key in blacklist:
            entry = ORDER_CATALOG[key]
            self.blacklist[entry.tier].add(entry.materials)
            if entry.tier > 1:
                self.production_blacklist.add(Order(*entry.materials[0]))
        self.refresh_blacklist = refresh_blacklist and bool(blacklist)
        self.refresh_exhausted = False

    def _blacklisted(self, frame, card):
        if not (blocked := self.blacklist.get(card.tier)):
            return False
        for materials in blocked:
            if len(materials) == 2 and (strips := card.pair_quantities(frame, materials)):
                labels = recognize(self.task, strips)
                if len(labels) == 2 and all(
                    (amount[1] == count if (amount := ratio(text)) else count in unmet_order_totals(text))
                    for text, (_, count) in zip(labels, materials, strict=True)
                ):
                    return True
        try:
            order = self._read_order(frame, card, self._read_strip(card.quantity(frame)))
        except OrderMatchError:
            return False
        return ((order.item, order.quantity),) in blocked

    def _read_strip(self, strip) -> str:
        labels = recognize(self.task, [strip])
        return labels[0] if len(labels) == 1 else ""

    def _count(self, frame):
        text = self._read_strip(frame[95:124, 1256:1330])
        if not re.fullmatch(r"\d+/\d+", text):
            # Long translations can shift the counter relative to the centered title.
            words = self.task.ocr(0.55, 0.08, 0.76, 0.126, frame=frame, threshold=0.55)
            text = clean("".join(b.name for b in sorted(words, key=lambda b: b.center()[0])))
        if (match := re.search(r"(\d+)/(\d+)", text)) and 0 <= int(match[1]) <= int(match[2]) <= 15:
            return int(match[1])
        return None

    def _read_count(self):
        poll = OcrPoll()
        for frame in self.task.loop(6, raise_if_time_out=False):
            if (
                frame is not None
                and self.task._ui_page_appear_in_frame(page_home_order, frame)
                and poll.due(self.task.active_time())
                and (count := self._count(reference_frame(frame))) is not None
            ):
                return count
        raise HomeReadError("Could not read order count")

    @staticmethod
    def _target(frame, card):
        return next(
            (c for c in board_row(frame) if c.x == card.x and abs(c.y - card.y) <= 3 and c.tier == card.tier), None
        )

    def _refresh_count(self, frame):
        text = self._read_strip(frame[1000:1040, 1824:1866])
        if re.fullmatch(r"\d{1,2}", text):
            return int(text)
        # 部分语言的冒号也会落在数字框内。
        if match := re.search(r":(\d{1,2})$", self._read_strip(frame[1000:1040, 1718:1866])):
            return int(match[1])
        return None

    def _refresh_card(self, card, remaining, *, refresh_ordinary=False):
        """按新卡重算刷新条件。黑名单优先于普通单缺料刷新，次数由所有卡片共用。"""
        spent_from = None
        original = None
        retry_at = 0.0
        previous = None
        poll = OcrPoll(0.2)
        for current in self.task.loop(30, raise_if_time_out=False):
            if current is None or not self.task._ui_page_appear_in_frame(page_home_order, current):
                previous = None
                continue
            frame = reference_frame(current)
            target = self._target(frame, card)
            if target is None:
                previous = None
                continue
            # 每帧观察原卡，图标或数量可能比计数器更早变化。
            materials = card.materials(frame)
            if original is not None and (target.ready != original[0] or cv2.absdiff(original[1], materials).mean() > 3):
                original = None
            if not poll.due(self.task.active_time()):
                continue
            if self._count(frame) != remaining:
                previous = None
                continue
            blocked = self._blacklisted(frame, target)
            refresh = self.refresh_blacklist if blocked else refresh_ordinary and not target.ready
            left = self._refresh_count(frame) if spent_from is not None or refresh else None
            if refresh and (left is None or (left and not target.can_refresh(frame, blacklisted=blocked))):
                previous = None
                continue
            now = self.task.active_time()
            if spent_from is not None:
                if left == spent_from:
                    if original is None:
                        previous = None
                        continue
                    if now < retry_at:
                        continue
                elif left != spent_from - 1:
                    previous = None
                    continue
            # 刷新特效和交单奖励可能短暂覆盖按钮，不能凭单帧黄色判定材料齐备。
            state = left, target.ready, refresh
            if previous is None or previous[0] != state or cv2.absdiff(previous[1], materials).mean() > 1.2:
                previous = state, materials.copy()
                stable_since = now
                continue
            if now - stable_since < 0.4:
                continue
            if not refresh or left == 0:
                self.refresh_exhausted = left == 0
                return frame, target
            spent_from = left
            original = target.ready, materials.copy()
            self.task.click(*target.refresh_button)
            poll.reset()
            retry_at = self.task.active_time() + 1.2
            previous = None
        raise HomeReadError("Could not verify order refresh")

    def _submit(self, card, remaining, pending):
        """重试前在新帧核对原卡、数量、图标和提交按钮。"""
        ctx = vars(self.task).get("queue_context")
        submitted = False
        changed = False
        retry_at = 0.0
        order = None
        original_materials = None
        poll = OcrPoll(0.2)
        for current in self.task.loop(8, raise_if_time_out=False):
            if current is None:
                continue
            if not self.task._ui_page_appear_in_frame(page_home_order, current):
                changed |= submitted
                continue
            read_count = poll.due(self.task.active_time())
            if not read_count and (not submitted or changed):
                continue
            frame = reference_frame(current)
            if read_count:
                count = self._count(frame)
                if submitted and count == remaining - 1:
                    return True, order
                if count is None:
                    continue
                if count != remaining:
                    raise HomeReadError("Order count changed unexpectedly")
            if changed:
                continue
            target = self._target(frame, card)
            if target is None or not target.ready:
                if not submitted:
                    return False, None
                changed = True
                continue
            # The next order can slide into the same column before its total
            # updates. A different product must never receive a retry.
            materials = card.materials(frame)
            if original_materials is not None and cv2.absdiff(original_materials, materials).mean() > 3:
                changed = True
                continue
            if not read_count or self.task.active_time() < retry_at:
                continue
            if pending is not None:
                amount = ratio(self._read_strip(target.quantity(frame)))
                if (
                    not amount
                    or (amount[0].isdecimal() and int(amount[0]) < amount[1])
                    or not (item := target.identify(frame, amount[1]))
                ):
                    if submitted:
                        continue
                    return False, None
                fresh = Order(item, amount[1])
                if fresh not in pending or (order is not None and fresh != order):
                    if submitted:
                        break
                    return False, None
                order = fresh
            elif self._blacklisted(frame, target):
                return False, None
            if original_materials is None:
                original_materials = materials.copy()
            # 在调用输入后端之前标记。异常可能发生在实际点击之后。
            if ctx:
                ctx.pending_review = self.task.tr("订单未全部确认交付，请核对看板和终端请求。")
            self.task.click(*target.button)
            poll.reset()
            submitted = True
            retry_at = self.task.active_time() + 1.4
        raise HomeReadError(f"Could not confirm order count (expected {remaining - 1})")

    def _row(self, row, size, previous_y=None):
        previous = None
        timeout = 5 + cloud_scroll_budget(self.task, 15, 3)
        for frame in self.task.loop(timeout, raise_if_time_out=False):
            if frame is None or not self.task._ui_page_appear_in_frame(page_home_order, frame):
                previous = None
                continue
            image = reference_frame(frame)
            cards = board_row(image)
            # 打开看板时可能仍停在底部。下排徽章完整可见时先回顶，不能当成第一排交单。
            if row == 0 and cards and all(565 <= c.y <= 622 for c in cards):
                self.task.scroll_relative(0.665, 0.5, 15, after_sleep=0.45)
                previous = None
                continue
            if previous_y is not None and (
                abs(cards[0].y - previous_y) <= 3 if cards else next_row_at_original_position(image, previous_y)
            ):
                self.task.scroll_relative(0.665, 0.5, -15, after_sleep=0.45)
                previous = None
                continue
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

    @staticmethod
    def _read_order(frame, card, text) -> Order:
        amount = ratio(text)
        if amount is None:
            totals = unmet_order_totals(text)
            if not totals:
                raise OrderMatchError("unreadable quantity")
            ready = False
        else:
            owned, total = amount
            if not owned.isdecimal():
                raise OrderMatchError("non-integer owned quantity")
            totals = (total,)
            ready = int(owned) >= total
        if ready != card.ready:
            raise OrderMatchError(f"quantity conflicts with ready={card.ready}")
        return card.match_order(frame, totals)

    def _orders(self, frame, cards, *, remaining=None):
        targets = [card for card in cards if card.tier > 1]
        strips = [card.quantity(frame) for card in targets]
        labels = recognize(self.task, strips)
        if len(labels) != len(targets):
            # A short batch cannot be aligned with cards. Read each strip separately.
            labels = [self._read_strip(strip) for strip in strips]
        for card, text in zip(targets, labels, strict=True):
            try:
                order = self._read_order(frame, card, text)
                if self.refresh_blacklist and not self.refresh_exhausted and order in self.production_blacklist:
                    fresh, card = self._refresh_card(card, remaining)
                    text = self._read_strip(card.quantity(fresh))
                    order = self._read_order(fresh, card, text)
            except OrderMatchError as exc:
                self.task.logger.warning(f"Skipping tier {card.tier} order at {card.x}, {card.y}: {text!r}: {exc}")
                continue
            yield order

    def scan(
        self,
        *,
        ordinary=False,
        refresh_ordinary=False,
        planned: list[Order] | None = None,
        on_delivery: Callable[[Order], None] | None = None,
        on_submit: Callable[[int], None] | None = None,
    ) -> BoardScan:
        """On a return visit, only submit freshly identified cards still in the plan."""
        pending = list(planned) if planned is not None else None
        if pending == []:
            return BoardScan([], 0)
        if not self.task.ui_ensure(page_home_order):
            raise HomeReadError("Could not open the order board")
        initial = remaining = self._read_count()
        orders = []
        skipped = 0
        previous_y = None
        for offset in range(0, initial, 4):
            image, cards = self._row(offset // 4, min(4, initial - offset), previous_y)
            previous_y = cards[0].y
            if pending is None and not ordinary:
                # 即使不开普通单提交，仍可刷新黑名单中的普通单。中高级随下方的批量读单一起处理。
                if self.refresh_blacklist and 1 in self.blacklist:
                    for card in cards:
                        if card.tier == 1 and not self.refresh_exhausted and self._blacklisted(image, card):
                            image, _ = self._refresh_card(card, remaining)
                row = list(self._orders(image, cards, remaining=remaining))
                skipped += sum(card.tier > 1 for card in cards) - len(row)
                orders.extend(order for order in row if order not in self.production_blacklist)
                continue
            for card in cards:
                if (card.tier == 1) != (pending is None):
                    continue
                if (
                    pending is None
                    and not self.refresh_exhausted
                    and (refresh_ordinary or (self.refresh_blacklist and self._blacklisted(image, card)))
                ):
                    image, card = self._refresh_card(card, remaining, refresh_ordinary=refresh_ordinary)
                if not card.ready:
                    continue
                delivered, order = self._submit(card, remaining, pending)
                if not delivered:
                    continue
                remaining -= 1
                if pending is not None and order is not None:
                    pending.remove(order)
                    if on_delivery is not None:
                        on_delivery(order)
                if ctx := vars(self.task).get("queue_context"):
                    ctx.pending_review = ""
                if on_submit is not None:
                    on_submit(initial - remaining)
                if pending == []:
                    return BoardScan([], initial - remaining)

        return BoardScan(orders, initial - remaining, skipped)


def consume_home_orders(task, inputs, confirm):
    """Each observed one-card decrement commits precisely one original ingredient row."""
    cards = {slot: Order(item, count) for slot, (item, count) in inputs.items()}

    def delivered(card):
        slot = next(key for key, value in cards.items() if value == card)
        confirm([slot])
        del cards[slot]
        task.info_set(task.tr("已提交订单"), len(inputs) - len(cards))

    OrderBoard(task).scan(planned=list(cards.values()), on_delivery=delivered)
