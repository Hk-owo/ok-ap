"""交易站货品出售。所有物品参数都使用背包中的实际物品 ID（含品质）。"""

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from src.account.store import account_key
from src.data.home_orders import BACKPACK_ITEMS, SALE_PRICES, MarketEvent
from src.data.page import page_claim_popup, page_home, page_home_order, page_main, page_menu
from src.home import market
from src.home.reading import HomeReadError, item_name, recognize
from src.image import home_sales as view
from src.image.home_items import reference_frame
from src.image.stability import RegionSettle


@dataclass(frozen=True, slots=True)
class _Offer:
    item: int
    name: str
    stock: int
    unit: int


def _label(text: str) -> str:
    # 数量徽标与名字同行，OCR 有时把边缘的小点读作句号。
    return item_name(text).rstrip("。、.,")


def _offer(task, image, card, item):
    name, stock, price = recognize(task, card.labels(image))
    name = _label(name)
    count = re.search(r"(\d+)$", stock)
    if not name or not count or not price.isdecimal() or int(price) < SALE_PRICES[item]:
        return None
    return _Offer(item, name, int(count[1]), int(price))


def _cart(task, image, items, amount) -> bool:
    numbers = view.cart_numbers(image, tuple(items))
    if numbers is None:
        return False
    # 右栏总价和逐格数量同时成立，不能仅凭“放入”按钮消失判定成功。
    total, *counts = recognize(task, [image[180:234, 1531:1782], *numbers])
    return total == str(amount) and counts == [str(n) for n in items.values()]


def _weekly(task, image):
    (text,) = recognize(task, [image[1005:1039, 1500:1843]])
    if match := re.search(r"(\d+)/(\d+)$", text):
        used, limit = map(int, match.groups())
        if 0 <= used <= limit and limit > 0:
            return used, limit
    return None


def _confirmation(task, image) -> str | None:
    """仅识别出售专用的确认框，不能点击其他对话框的通用确认。"""
    if image[456:496, 540:1350].mean() < 190:
        return None
    text, button = recognize(task, [image[491:539, 525:1395], image[638:687, 1164:1346]])
    labels = task.lang.home_sales.matchers_for_all_locales
    if not any(re.fullmatch(pattern, button) for pattern in labels("confirm_button")):
        return None
    for key in ("confirm_sale", "confirm_materials"):
        if any(re.search(pattern, text) for pattern in labels(key)):
            return key
    return None


class HomeSales:
    def __init__(self, task, *, expected_day=None):
        self.task = task
        self.expected_day = expected_day
        self.opened = False

    @staticmethod
    def requires_increase(policies: dict[int, str]) -> frozenset[int]:
        return frozenset(k for k, mode in policies.items() if mode == "increased" and k in market.VARIABLE_PRICES)

    def eligible(self, policies: dict[int, str], *, cached_only=False) -> list[int]:
        """本轮行情缓存命中就直接筛选。盘点前即使未命中，也不为查询行情进店。"""
        floating = self.requires_increase(policies)
        if not floating:
            return list(policies)
        event = market.cached_event(self.account()) if cached_only else self.market()
        if event is None:
            return list(policies)
        return [k for k in policies if k not in floating or k in event.increased]

    def leave(self):
        """出售页不在通用页面图中。仅在看见空箱时退出，下一帧重新核对。"""
        if not self.opened:
            return
        task = self.task
        next_input = 0.0
        for frame in task.loop(12, raise_if_time_out=HomeReadError("Could not exit sales")):
            if frame is None or task.is_loading_screen(frame):
                continue
            image = reference_frame(frame)
            if view.sale_mode(image) is None:
                if any(task._ui_page_appear_in_frame(p, frame) for p in (page_home, page_home_order, page_main)):
                    return
            elif task.active_time() >= next_input and _cart(task, image, {}, 0):
                task.send_key("esc")
                next_input = task.active_time() + 0.6

    def account(self) -> str:
        window = getattr(self.task.executor.device_manager, "hwnd_window", None)
        exe = str(getattr(window, "exe_full_path", "")).lower()
        server = "jp" if exe.endswith("azurpromiliajp.exe") else "cn"
        return f"{server}:{account_key(self.task.current_account_id)}"

    def market(self) -> MarketEvent:
        """读取当期全部涨价物品。同一账号命中当期缓存时不操作游戏。"""
        if event := market.cached_event(self.account()):
            return event
        event = self.open(need_market=True)
        if event is None:
            raise HomeReadError("No verified market event")
        return event

    def price_increases(self, items: Iterable[int]) -> dict[int, bool]:
        """按背包 ID 批量查询。读不到行情时抛出异常，避免误报未涨价。"""
        ids = tuple(items)
        if any(type(i) is not int or i not in BACKPACK_ITEMS for i in ids):
            raise ValueError("Expected backpack item IDs")
        increased = self.market().increased if ids else ()
        return {item: item in increased for item in ids}

    def is_price_increased(self, item: int) -> bool:
        return self.price_increases([item])[item]

    def sell(self, items: Mapping[int, int]) -> int:
        """按实际物品 ID 定量出售一单，返回核实到账的硬币数。"""
        requested = dict(items)
        if any(type(n) is not int or n <= 0 for n in requested.values()):
            raise ValueError("Expected positive integer quantities")
        return self._sell(requested)

    def sell_max(self, items: Iterable[int], *, require_increase: frozenset[int] = frozenset()) -> int:
        """使用最大模式整堆出售指定 ID 的货品。重复 ID 只处理一次，返回核实到账的硬币数。"""
        return self._sell(set(items), require_increase=require_increase)

    def _sell(self, requested: dict[int, int] | set[int], *, require_increase: frozenset[int] = frozenset()) -> int:
        if not requested:
            return 0
        if len(requested) > 16 or any(type(item) is not int or item not in SALE_PRICES for item in requested):
            raise ValueError("Expected up to 16 sellable item IDs")
        account, day = self.account(), market.market_day()
        if self.expected_day is not None and self.expected_day != day:
            raise HomeReadError("Market refreshed before sale")
        market.check_pending(account)
        self.open()
        placed, amount = self._prepare(requested, require_increase=require_increase)
        self._submit(account, day, placed, amount, custom=isinstance(requested, dict))
        return amount

    def open(self, *, need_market=False) -> MarketEvent | None:
        """优先处理自动弹出的手记。只在需要行情且缓存未命中时主动打开。"""
        task = self.task
        account = self.account()
        day = market.market_day()
        event = market.cached_event(account)
        observed = None
        settled = None
        next_input = 0.0
        entered = False
        for frame in task.loop(35, raise_if_time_out=HomeReadError("Could not verify the sales page or journal")):
            if frame is None or task.is_loading_screen(frame):
                observed = settled = None
                continue
            if day != market.market_day() or account != self.account():
                raise HomeReadError("Day or account changed while entering sales")
            image = reference_frame(frame)
            now = task.active_time()
            if current := view.journal_event(image):
                settled = None
                if observed != current:
                    observed = current
                    continue
                if event != current:
                    market.remember_event(account, day, current)
                    event = current
                if now >= next_input:
                    task.click(1814 / 1920, 186 / 1080)
                    next_input = task.active_time() + 0.6
                continue
            observed = None
            if view.sale_mode(image) is not None:
                entered = True
                if settled is None:
                    settled = now
                elif now - settled >= 0.65:
                    if event is not None or not need_market:
                        self.opened = True
                        return event
                    if now >= next_input:
                        task.click(93 / 1920, 814 / 1080)
                        next_input = task.active_time() + 1
                continue
            settled = None
            if entered or now < next_input:
                continue
            if task._ui_page_appear_in_frame(page_home_order, frame):
                task.click(91 / 1920, 950 / 1080)
            elif task._ui_page_appear_in_frame(page_home, frame):
                titles = task.lang.home_sales.matchers_for_all_locales("title")
                buttons = task.ocr(0.12, 0.75, 0.22, 0.82, frame=frame, match=titles)
                if not buttons:
                    # 客户端语言没有可用的入口文本时，走已有的看板路由。
                    if not task.ui_ensure(page_home_order):
                        raise HomeReadError("Could not enter the order board")
                    continue
                task.click(buttons[0])
            # 背包盘点后停在菜单。路由的 parent 指针仅在 ui_goto 内有效。
            elif any(task._ui_page_appear_in_frame(page, frame) for page in (page_menu, page_main)):
                if not task.ui_ensure(page_home):
                    raise HomeReadError("Could not enter home")
                continue
            else:
                continue
            next_input = task.active_time() + 1.5
        raise HomeReadError("Sales unavailable")

    def _prepare(
        self, requested: dict[int, int] | set[int], *, require_increase: frozenset[int] = frozenset()
    ) -> tuple[dict[int, int], int]:
        """在可见行中优先找仍欠缺的物品。整堆放入后左侧会重新排序。"""
        task = self.task
        quantities = requested if isinstance(requested, dict) else None
        custom = quantities is not None
        remaining = set(requested)
        placed = {}
        amount = 0
        offer = None
        adding = False
        next_input = 0.0
        settle = None
        direction = -1
        for frame in task.loop(90 + 12 * len(requested), raise_if_time_out=False):
            if frame is None or task.is_loading_screen(frame):
                settle = None
                continue
            image = reference_frame(frame)
            mode = view.sale_mode(image)
            if mode is None:
                settle = None
                if not placed and not offer and view.journal_event(image):
                    # 位于下层的出售页可能先于首次打开动画就绪。
                    self.open(need_market=True)
                continue
            now = task.active_time()
            if view.quantity_open(image):
                settle = None
                if not offer or not mode or quantities is None:
                    raise HomeReadError("Unexpected quantity panel")
                cards = [c for c in view.sale_cards(image) if c.selected(image)]
                if len(cards) != 1 or not cards[0].matches(image, offer.item):
                    continue
                if _offer(task, image, cards[0], offer.item) != offer or now < next_input:
                    continue
                name, value, income = recognize(
                    task, [image[366:404, 1354:1664], image[646:682, 1468:1565], image[447:489, 1498:1667]]
                )
                if _label(name) != offer.name or not value.isdecimal():
                    continue
                quantity = quantities[offer.item]
                if int(value) == quantity:
                    if income != str(quantity * offer.unit):
                        continue
                    task.click(1515 / 1920, 732 / 1080)
                    adding = True
                elif adding:
                    continue
                elif view.quantity_selected(image):
                    for digit in str(quantity):
                        task.send_key(digit, after_sleep=0.04)
                    task.send_key("enter")
                else:
                    task.click(1516 / 1920, 663 / 1080)
                next_input = task.active_time() + 0.45
                continue

            if offer and (adding or not custom):
                # 最大模式点击卡片就会放入整堆，必须先检查右栏，不能复用重排前的坐标。
                quantity = offer.stock if quantities is None else quantities[offer.item]
                target = {**placed, offer.item: quantity}
                updated = amount + quantity * offer.unit
                if _cart(task, image, target, updated):
                    placed, amount = target, updated
                    remaining.remove(offer.item)
                    offer = None
                    adding = False
                    settle = None
                    if not remaining:
                        return placed, amount
                    continue
                if adding:
                    continue

            # 最大模式下若点击被吞，只有原箱、原货品和原库存都未变才允许补点。
            sample = image[285:855:4, 660:1300:4]
            if settle is None:
                settle = RegionSettle(sample, now, settle_seconds=0.10, min_wait=0)
            if not settle.update(sample, now) or now < next_input:
                continue
            if not placed and not offer and view.cart_numbers(image, ()) is None:
                raise HomeReadError("The shipping box must be empty before a sale")
            if not _cart(task, image, placed, amount):
                continue
            if mode != custom:
                task.click((1197 if custom else 1067) / 1920, 220 / 1080)
                next_input = task.active_time() + 0.5
                continue
            cards = view.sale_cards(image)
            if not cards:
                continue
            candidates = (offer.item,) if offer else remaining
            found = next(((item, c) for c in cards for item in candidates if c.matches(image, item, verify=True)), None)
            if found:
                item, card = found
                current = _offer(task, image, card, item)
                if not current or (offer and current != offer):
                    continue
                if item in require_increase and current.unit <= SALE_PRICES[item]:
                    raise HomeReadError(f"Sale price did not increase for item {item}")
                if current.stock < (quantities[item] if quantities is not None else 1):
                    raise HomeReadError(f"Not enough stock for item {item}")
                offer = current
                task.click((card.right - 120) / 1920, (card.top + 60) / 1080)
            elif offer:
                continue
            else:
                if settle.bounced(sample):
                    if direction > 0:
                        break
                    direction = 1
                task.scroll_relative(0.46, 0.56, direction * 10)
            settle = RegionSettle(sample, task.active_time(), min_wait=0.55)
            next_input = task.active_time() + 0.25
        raise HomeReadError(f"Could not verify sale selection for {remaining}")

    def _submit(self, account: str, day: str, placed: dict[int, int], amount: int, *, custom: bool = True) -> None:
        """一次出售可能跳过确认框。任何结算迹象都会永久停止本单的提交输入。"""
        task = self.task
        baseline = None
        icons = []
        submitted = False
        confirming = False
        settling = False
        credited_at = None
        next_input = 0.0
        for frame in task.loop(25, raise_if_time_out=False):
            if frame is None or task.is_loading_screen(frame):
                credited_at = None
                if not submitted:
                    baseline = None
                continue
            if day != market.market_day() or account != self.account():
                raise HomeReadError("Day or account changed during sale")
            image = reference_frame(frame)
            now = task.active_time()
            mode = view.sale_mode(image)
            if mode is None:
                credited_at = None
                if not submitted:
                    baseline = None
                    continue
                if task._ui_page_appear_in_frame(page_claim_popup, frame):
                    settling = True
                    if now >= next_input:
                        task.handle_claim_popup(frame)
                        next_input = task.active_time() + 0.6
                elif not settling and _confirmation(task, image):
                    confirming = True
                    if now >= next_input:
                        task.click(1253 / 1920, 663 / 1080)
                        next_input = task.active_time() + 1
                continue

            weekly = _weekly(task, image)
            if submitted and baseline is not None:
                used, limit = baseline
                if weekly == (used + amount, limit) and _cart(task, image, {}, 0):
                    # 收入可能先更新，再显示「获得」。关闭后仍须重新验证空箱和周收入。
                    settling = True
                    if credited_at is None:
                        credited_at = now
                    elif now - credited_at >= 1.2:
                        market.finish_sale(account)
                        if ctx := vars(task).get("queue_context"):
                            ctx.pending_review = ""
                        return
                    continue
            credited_at = None
            if settling or confirming:
                # 弹窗已退场，原来的确认框或出售按钮再出现也不能重放。
                settling = True
                continue
            if mode != custom or view.quantity_open(image) or not weekly or not _cart(task, image, placed, amount):
                settling = submitted
                if not submitted:
                    baseline = None
                continue
            if baseline is None:
                if weekly[0] + amount > weekly[1]:
                    raise HomeReadError("Sale exceeds the remaining weekly limit")
                icons = view.cart_icons(image, len(placed))
                if not view.verify_icons(icons, placed):
                    raise HomeReadError("Ambiguous items in the shipping box")
                baseline = weekly
                continue
            if weekly != baseline or not view.unchanged_icons(image, icons):
                raise HomeReadError("Weekly income or goods changed during sale")
            if now >= next_input:
                if not submitted:
                    market.begin_sale(account, placed, amount, weekly_before=baseline[0])
                    if ctx := vars(task).get("queue_context"):
                        ctx.pending_review = task.tr("出售结果待核对")
                    submitted = True
                task.click(1582 / 1920, 875 / 1080)
                next_input = task.active_time() + 1
        raise HomeReadError(
            "Could not verify sale proceeds" if submitted else "Could not verify sale before submission"
        )
