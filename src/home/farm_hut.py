"""耕作小屋的仓库导航、盘点、存取与种植顺序调整。"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

from ok import TaskDisabledException, WaitFailedException

from src.core.base_game_task import BaseGameTask
from src.data.feature_list import FeatureList as F
from src.data.home_seeds import SEED_KINDS, SEED_PRODUCTS, SLOT_COUNT, SeedKind, SeedStack
from src.data.page import page_home_seed_storage
from src.home.inventory import HomeInventory
from src.home.reading import HomeReadError, recognize
from src.home.seed_plan import (
    AllGrades,
    LeastProduct,
    MostAbundant,
    SeedStock,
    SeedTarget,
    before_withdrawal,
    deposit_order,
    requested_products,
)
from src.image import home_farm_hut as hut
from src.image.home_items import reference_frame
from src.image.stability import RegionSettle


def _plant_tolerance(amount: int) -> int:
    """单次存取期间允许的实时种植消耗容差，既容忍少量播种，也拦截半堆或局部变动。"""
    return min(20, max(6, amount // 10))


def _harvest_tolerance(amount: int) -> int:
    """单次拖入后横栏允许因实时收获残留的少量种子上限。"""
    return min(20, max(6, amount // 10))


def _parse_count(text: str) -> int | None:
    if text.isdecimal():
        value = int(text)
        if value > 0:
            return value
    return None


def _compacted_items(slots: tuple[int | None, ...]) -> tuple[int, ...] | None:
    """仓库格子应左对齐；空位后又出现种子视为动画中间态。"""
    items: list[int] = []
    seen_empty = False
    for item in slots:
        if item is None:
            seen_empty = True
        elif seen_empty:
            return None
        else:
            items.append(item)
    return tuple(items)


def _is_subsequence(part: Sequence[int], whole: Sequence[int]) -> bool:
    it = iter(whole)
    return all(item in it for item in part)


def _locate_card(card: hut.SeedCard, image) -> tuple[hut.SeedCard | None, bool]:
    """定位当前视口内的目标卡，并区分「横栏可读且未出现」与「横栏暂不可读」。"""
    if card.matches(image):
        return card, True
    centers = hut.card_centers(image)
    if centers is None:
        return None, False
    for x in sorted(centers, key=lambda x: abs(x - (card.x - 156))):
        candidate = hut.SeedCard(card.item_id, x)
        if candidate.matches(image):
            return candidate, True
    return None, True


def _read_slots(task, image) -> tuple[SeedStack | None, ...] | None:
    items = hut.slot_items(image)
    if items is None:
        return None
    strips = [hut.slot_number(image, i) for i, item in enumerate(items) if item is not None]
    texts = recognize(task, strips)
    if len(texts) != len(strips) or not all(s.isdecimal() and int(s) > 0 for s in texts):
        return None
    numbers = iter(map(int, texts))
    return tuple(SeedStack(item, next(numbers)) if item is not None else None for item in items)


def _slot_counts(task, image, occupied: Sequence[int], keys: set[int]) -> dict[int, int] | None:
    """只补读指定种子的仓内数量，任一目标缺失或数量不明时不采信。"""
    if not keys:
        return {}
    entries = [(i, key) for i, key in enumerate(occupied) if key in keys]
    if len(entries) != len(keys):
        return None
    texts = recognize(task, [hut.slot_number(image, i) for i, _ in entries])
    if len(texts) != len(entries) or not all(_parse_count(text) for text in texts):
        return None
    return {key: int(text) for (_, key), text in zip(entries, texts, strict=True)}


class FarmHut:
    """先完成一次盘点和规划，再按计划操作，不在任务或账号间保留库存。"""

    def __init__(self, task: BaseGameTask):
        self.task = task

    def _open(self) -> None:
        if not self.task.ui_ensure(page_home_seed_storage):
            raise TaskDisabledException()

    def _frames(self, timeout: float, error: Exception) -> Iterator:
        task = self.task
        next_close = 0.0
        for frame in task.loop(timeout, raise_if_time_out=error):
            if frame is None or task.is_loading_screen(frame):
                yield None
                continue
            if task.find_one(F.home_seed_storage, frame=frame):
                yield frame
                continue
            # 移出种子时可能弹出「种子数量不足」，只关闭画面中部的弹窗，不点整页右上角的关闭叉。
            now = task.active_time()
            if now >= next_close and (close := task.find_panel_close_button(frame)) and close.y > task.height * 0.2:
                task.log_info(f"耕作小屋: 关闭挡住种子仓库的弹窗 ({error})")
                task.click(close)
                next_close = task.active_time() + 0.5
            yield None

    def add_all(self) -> None:
        """家园每日原有的一键添加，保持游戏默认的选种顺序。"""
        self._open()
        stable_since = None
        for frame in self._frames(25, WaitFailedException("Could not verify seed storage")):
            if frame is None:
                stable_since = None
                continue
            enabled, full, reserve = hut.storage_state(frame)
            if full or not reserve:
                now = self.task.active_time()
                if stable_since is None:
                    stable_since = now
                elif now - stable_since >= (3 if enabled else 1):
                    return
            else:
                stable_since = None
            if enabled:
                self.task.click(0.884, 0.896, after_sleep=0.6)

    def read_slots(self) -> tuple[SeedStack | None, ...]:
        """入仓时等画面停稳，再对十二格批量识别一次。"""
        self._open()
        settle = None
        for frame in self._frames(12, HomeReadError("Could not read seed slots")):
            if frame is None:
                settle = None
                continue
            image = reference_frame(frame)
            sample = image[380:690:5, 480:1440:5]
            now = self.task.active_time()
            if settle is None:
                settle = RegionSettle(sample, now, settle_seconds=0.08, min_wait=0)
            if settle.update(sample, now) and (slots := _read_slots(self.task, image)) is not None:
                return slots
        raise HomeReadError("Missing seed storage")

    def read(self, *, products: Iterable[int] = SEED_PRODUCTS.values()) -> SeedStock:
        """背包素材页只扫一遍，种子和待比较的产物一起读取。"""
        products = set(products)
        counts = HomeInventory(self.task).scan(SEED_KINDS.keys() | products)
        bag = tuple(SeedStack(k, n) for k, n in counts.items() if k in SEED_KINDS and n > 0)
        return SeedStock(self.read_slots(), bag, {k: counts.get(k, 0) for k in products})

    def ensure_all(self, kind: SeedKind) -> SeedStock:
        """存入这种种子现有的所有星级，包含已在仓库的同星余量。"""
        return self.ensure([AllGrades(kind)])

    def adjust_daily(self, ratios: Mapping[SeedKind, int]) -> None:
        candidates = {kind: ratio for kind, ratio in ratios.items() if ratio > 0}
        if not candidates:
            return
        products = requested_products([LeastProduct(candidates)])
        stock = self.read(products=products)
        if targets := stock.daily_targets(candidates):
            self.ensure(targets, exact=True, stock=stock)

    def ensure_most(self, kind: SeedKind) -> SeedStock:
        """按仓库和背包合计，存入这种种子数量最多的一档。"""
        return self.ensure([MostAbundant(kind)])

    def ensure_least_product(self, candidates: Iterable[SeedKind | int]) -> SeedStock:
        """按产物库存挑选一项，种类候选取该种子数量最多的星级。"""
        return self.ensure([LeastProduct(candidates)])

    def ensure(
        self, targets: Iterable[SeedTarget], *, exact: bool = False, stock: SeedStock | None = None
    ) -> SeedStock:
        """按传入顺序安排前几格，exact 模式清空其余格。传入刚读取的快照时不再打开背包。"""
        targets = tuple(targets)
        if stock is None:
            stock = self.read(products=requested_products(targets))
        plan = stock.plan(targets, exact=exact)
        if stock.slot_ids == plan.slots and not plan.deposit and not plan.refill:
            return stock
        slots = list(stock.slot_ids)
        stored = {s.item_id: s.count for s in stock.slots if s}
        bag = Counter({s.item_id: s.count for s in stock.bag})
        target_set = {k for k in plan.slots if k is not None}

        def sync(current: tuple[int | None, ...], counts: Mapping[int, int] | None = None) -> None:
            slots[:] = current
            present = {k for k in current if k is not None}
            for key in list(stored):
                if key not in present:
                    del stored[key]
            if counts:
                for key, value in counts.items():
                    if key in present and value > 0:
                        stored[key] = value

        def withdraw(key: int) -> None:
            if key not in slots:
                return
            previous_count = stored.get(key, 0)
            sync(self._withdraw(slots, key))
            if previous_count > 0:
                bag[key] += previous_count

        def refill(keys: tuple[int, ...]) -> bool:
            if not keys:
                return True
            require_full = not set(bag).issubset(keys)
            current, live_counts = self._refill(
                slots,
                stored,
                {k: bag[k] for k in keys},
                require_full=require_full,
            )
            sync(current, live_counts)
            if live_counts is None:
                return False
            for key in keys:
                bag.pop(key, None)
            return True

        def confirm_stored(image, pending: set[int]) -> bool | None:
            # 横栏扫完时，其他待存种子可能也已整堆入仓。逐堆核对增量，不能仅凭图标跳过。
            current = hut.slot_items(image)
            if current is None or (occupied := _compacted_items(current)) is None:
                return None
            if not pending.issubset(occupied):
                return False
            counts = _slot_counts(self.task, image, occupied, pending)
            if counts is None:
                return None
            if not all(
                value > stored.get(k, 0) and stored.get(k, 0) + bag[k] - value <= _plant_tolerance(bag[k])
                for k, value in counts.items()
            ):
                return False
            sync(current, counts)
            for key in pending:
                bag.pop(key, None)
            return True

        def deposit_items(
            keys: tuple[int, ...], deferred: tuple[int, ...] = (), *, allow_reverse: bool = False
        ) -> None:
            delayed = iter(deferred)
            keep = target_set.union(deferred)
            for card in self._find_cards(
                keys, slots, plan.slots, allow_reverse=allow_reverse, confirm_stored=confirm_stored
            ):
                key = card.item_id
                was_stored = key in slots
                current, live_count = self._deposit(card, slots, stored.get(key, 0), bag[key], keep=keep)
                sync(current, {key: live_count} if live_count is not None else None)
                bag.pop(key, None)
                if not was_stored and (old := next(delayed, None)) is not None and old in slots:
                    if key in slots:
                        swapped = slots.copy()
                        old_idx, key_idx = slots.index(old), slots.index(key)
                        swapped[old_idx], swapped[key_idx] = key, old
                        sync(self._order_slots(tuple(swapped)))
                    withdraw(old)

        pending_deposit = list(plan.deposit)
        if plan.refill_first and not refill(plan.refill):
            pending_deposit.extend(plan.refill)

        prepared, deferred = before_withdrawal(tuple(slots), plan.slots)
        if prepared != tuple(slots):
            sync(self._order_slots(prepared))

        # 含原计划下架项与非满仓一键添加期间因实时收获进入空槽的无关种子。
        for key in sorted(
            (k for k in slots if k is not None and k not in target_set and k not in deferred),
            key=slots.index,
            reverse=True,
        ):
            withdraw(key)

        if pending_deposit:
            deposit_items(tuple(dict.fromkeys(pending_deposit)), deferred)

        for old in sorted((k for k in deferred if k in slots), key=slots.index, reverse=True):
            withdraw(old)

        if plan.refill and not plan.refill_first and not refill(plan.refill):
            deposit_items(plan.refill, allow_reverse=bool(pending_deposit))

        # 横栏顺序和一键添加的落位都可能与种植顺序不同。
        ordered = self._order_slots(plan.slots, cleanup=tuple(slots), stored=stored)
        sync(ordered)
        return SeedStock(
            tuple(SeedStack(k, stored[k]) if k is not None else None for k in ordered),
            tuple(SeedStack(k, n) for k, n in bag.items() if n > 0),
            stock.products,
        )

    def _order_slots(
        self,
        target: tuple[int | None, ...],
        *,
        cleanup: tuple[int | None, ...] | None = None,
        stored: dict[int, int] | None = None,
    ) -> tuple[int | None, ...]:
        """每次互换将一颗种子归位，长度为 n 的置换环只需 n-1 次。允许实时耗尽的格子退出排序。"""
        allowed = {k for k in target if k is not None}
        previous = None
        stable_since = next_input = 0.0
        for frame in self._frames(40, HomeReadError(f"Could not verify seed order {target}")):
            image = reference_frame(frame) if frame is not None else None
            current = hut.slot_items(image) if image is not None else None
            if current is None or (occupied := _compacted_items(current)) is None:
                previous = None
                continue
            present = set(occupied)
            now = self.task.active_time()
            # 最终排序也可能单独执行。若同时缺少目标并出现新种，多等几帧排除交换中的误识别。
            if cleanup is not None and not present <= allowed:
                settle = 0.35 if allowed <= present else 0.6
                if now >= next_input and (current == cleanup or (current == previous and now - stable_since >= settle)):
                    index = max(i for i, key in enumerate(occupied) if key not in allowed)
                    self._click_withdraw(index)
                    next_input = self.task.active_time() + 0.5
                if current != previous:
                    previous, stable_since = current, now
                continue
            if current != previous:
                previous, stable_since = current, now
                continue
            # 若有种子因实时播种耗尽而消失，需更长时间停稳，排除拖动抬起瞬间的假空位。
            need_stable = 0.1 if present == allowed else 0.35
            if now - stable_since < need_stable:
                continue
            goal = tuple(k for k in target if k is not None and k in present)
            # 中间交换的目标只是临时布局，新出现的种子可能属于最终计划，先保留并返回给调用方。
            goal += tuple(k for k in occupied if k not in allowed)
            goal += (None,) * (SLOT_COUNT - len(goal))
            if current == goal:
                # 耗尽后又入仓的目标种子已没有缓存数量，只补读这些格子。
                if stored is not None and (missing := present - stored.keys()):
                    counts = _slot_counts(self.task, image, occupied, missing)
                    if counts is None:
                        continue
                    stored.update(counts)
                return current
            if now < next_input:
                continue
            dest = next(i for i, key in enumerate(goal) if key is not None and current[i] != key)
            source = current.index(goal[dest])
            x1, y1 = hut.SLOTS[source]
            x2, y2 = hut.SLOTS[dest]
            self.task.long_press_drag((x1 / 1920, y1 / 1080), (x2 / 1920, y2 / 1080))
            previous = None
            next_input = self.task.active_time() + 0.6
        raise HomeReadError("Missing seed order result")

    def _click_withdraw(self, index: int) -> None:
        x, y = hut.SLOTS[index]
        self.task.click((x - 47) / 1920, (y - 38) / 1080)

    def _withdraw(self, expected_slots: Sequence[int | None], item: int) -> tuple[int | None, ...]:
        """整仓定位并移出目标种子；前格耗尽前移时重新定位，后格同时耗尽时经连续帧核验。"""
        known = tuple(k for k in expected_slots if k is not None)
        remaining = tuple(k for k in known if k != item)
        next_click = 0.0
        previous = None
        stable_since = 0.0
        for frame in self._frames(6, HomeReadError(f"Could not withdraw seed {item}")):
            if frame is None:
                previous = None
                continue
            image = reference_frame(frame)
            current = hut.slot_items(image)
            if current is None or (occupied := _compacted_items(current)) is None:
                previous = None
                continue
            # 允许实时收获插入新种子，但原有种子的相对顺序仍应保持不变。
            retained = tuple(k for k in occupied if k in known)
            if not _is_subsequence(retained, known):
                previous = None
                continue
            if occupied == remaining:
                return current
            now = self.task.active_time()
            if current != previous:
                previous, stable_since = current, now
            if (occupied != retained or item not in occupied) and now - stable_since < 0.35:
                continue
            if item not in occupied:
                return current
            if now >= next_click:
                self._click_withdraw(occupied.index(item))
                next_click = self.task.active_time() + 0.5
        raise HomeReadError(f"Missing withdrawal result for seed {item}")

    def _find_cards(
        self,
        items: tuple[int, ...],
        slots: list[int | None],
        target: tuple[int | None, ...],
        *,
        allow_reverse: bool = False,
        confirm_stored: Callable[[object, set[int]], bool | None] | None = None,
    ) -> Iterator[hut.SeedCard]:
        """默认向右扫横栏；若此前已向右滚过且满仓一键添加回退到拖入，允许触右端后折返一次。"""
        pending = set(items)
        if not pending:
            return
        settle = None
        previous: tuple[hut.SeedCard, ...] = ()
        direction = -1
        reverse_stalls = 0
        error = HomeReadError(f"Could not locate seed cards {items}")
        for frame in self._frames(30 + 8 * len(pending), error):
            if frame is None:
                if settle:
                    settle.reset_baseline()
                continue
            image = reference_frame(frame)
            sample = image[898:1035:4, 280:1605:4]
            now = self.task.active_time()
            # 减号生效、拖入完成与横栏重新排版不在同一帧，等卡片停稳才匹配图标。
            if settle is None:
                settle = RegionSettle(sample, now, settle_seconds=0.08, min_wait=0)
            if not settle.update(sample, now):
                continue
            cards = hut.bag_cards(image)
            if cards is None or any(c.selected(image) for c in cards):
                settle.reset_baseline()
                continue
            matches = {c.item_id: c for c in cards if c.item_id in pending}
            if matches:
                current = hut.slot_items(image)
                live_slots = current if current is not None else tuple(slots)
                layout = tuple(k if k in target else None for k in live_slots)
                new = deposit_order(layout, target, (k for k in matches if k not in live_slots))
                key = new[0] if new else next(iter(matches))
                yield matches[key]
                pending.remove(key)
                if not pending:
                    return
                # 取下一张新帧核对滚动落点，不能在存入前的画面上滚动。
                settle = None
                previous = ()
                reverse_stalls = 0
                continue
            at_right = (
                direction < 0
                and bool(cards)
                and hut.bag_end(image, cards)
                and (cards[-1].x < hut.LAST_X - 1 or cards == previous)
            )
            if direction > 0:
                reverse_stalls = reverse_stalls + 1 if cards == previous else 0
            if at_right and allow_reverse:
                direction = 1
            elif not cards or at_right or reverse_stalls >= 3:
                confirmed = confirm_stored(image, pending) if confirm_stored else False
                if confirmed:
                    return
                if confirmed is None or not cards:
                    continue
                raise HomeReadError(f"Seeds missing from storage bar: {sorted(pending)}")
            previous = cards
            middle = cards[len(cards) // 2]
            if not middle.matches(image):
                continue
            # 实机每格滚轮约移动 34 像素。保留至少一张完整卡的重叠，吞滚轮时原方向补发。
            self.task.scroll_relative(middle.x / 1920, hut.CARD_Y / 1080, 30 * direction)
            settle = RegionSettle(sample, self.task.active_time(), settle_seconds=0.08, min_wait=0.35)

    def _deposit(
        self,
        card: hut.SeedCard,
        expected_slots: Sequence[int | None],
        before: int,
        count: int,
        *,
        keep: set[int] | None = None,
    ) -> tuple[tuple[int | None, ...], int | None]:
        """横栏长按拖入整堆。结合上方槽位增量与下方横栏变化核验，容忍实时种植收获波动。"""
        item = card.item_id
        known = {k for k in expected_slots if k is not None} | {item}
        layout = None
        retry_at = 0.0
        sent_drag = False
        changed = False
        base_slot = before
        base_bag = count
        top_peak = before
        top_only_since: float | None = None
        bag_only_since: float | None = None
        for frame in self._frames(8, HomeReadError(f"Could not deposit seed {item}")):
            previous, layout = layout, None
            if frame is None:
                top_only_since = bag_only_since = None
                continue
            image = reference_frame(frame)
            now = self.task.active_time()
            live_card, bar_readable = _locate_card(card, image)
            if live_card is not None:
                card = live_card
                if card.selected(image):
                    top_only_since = bag_only_since = None
                    # 拖动中途丢失时可能只打开了数量面板。关闭后重新取帧，绝不确认默认数量。
                    if now >= retry_at and card.deposit_panel(image):
                        self.task.click(0.5, 0.32)
                        retry_at = self.task.active_time() + 0.6
                    continue
            current = hut.slot_items(image)
            if current is None or (occupied := _compacted_items(current)) is None:
                top_only_since = bag_only_since = None
                continue

            slot_index = occupied.index(item) if item in occupied else None
            strips = []
            if slot_index is not None:
                strips.append(hut.slot_number(image, slot_index))
            if live_card is not None:
                strips.append(live_card.number(image))
            texts = recognize(self.task, strips) if strips else []
            if len(texts) != len(strips):
                top_only_since = bag_only_since = None
                continue
            parsed = iter(texts)
            if slot_index is not None:
                slot_count = _parse_count(next(parsed))
                if slot_count is None:
                    top_only_since = bag_only_since = None
                    continue
            else:
                slot_count = 0
            if live_card is not None:
                bag_count = _parse_count(next(parsed))
                if bag_count is None:
                    top_only_since = bag_only_since = None
                    continue
            else:
                bag_count = 0 if bar_readable else None

            if not sent_drag:
                plant_tol = _plant_tolerance(count)
                if (
                    bar_readable
                    and live_card is None
                    and slot_count > before
                    and before + count - slot_count <= plant_tol
                ):
                    return current, slot_count
            else:
                top_peak = max(top_peak, slot_count)
                plant_tol = _plant_tolerance(base_bag)
                harvest_tol = _harvest_tolerance(base_bag)
                top_grew = top_peak > base_slot
                within_plant = base_slot + base_bag - slot_count <= plant_tol
                bag_dropped = (
                    bar_readable and bag_count is not None and bag_count < base_bag and bag_count <= harvest_tol
                )
                bag_decreased = (
                    bar_readable and live_card is not None and bag_count is not None and bag_count < base_bag
                )
                if top_grew or bag_decreased:
                    changed = True

                # 上方确认入仓且在种植容差内，同时下方横栏消失或明显回落（容忍实时收获残余）。
                if top_grew and within_plant and bag_dropped:
                    return current, slot_count or None

                # 上方已确认入仓，但横栏暂未刷新或小堆存入后实时收获立即补回（大堆未回落视为未刷新）。
                if (
                    top_grew
                    and within_plant
                    and bar_readable
                    and not bag_dropped
                    and bag_count is not None
                    and bag_count <= harvest_tol
                ):
                    bag_only_since = None
                    if top_only_since is None:
                        top_only_since = now
                    elif now - top_only_since >= 1.15:
                        return current, slot_count or None
                    continue
                top_only_since = None

                # 下方横栏明显回落或消失，且上方差额在实时种植容差内（如小堆合并或入仓后立刻被种完）。
                if bag_dropped and within_plant:
                    if bag_only_since is None:
                        bag_only_since = now
                    elif now - bag_only_since >= 0.75:
                        return current, slot_count or None
                    continue
                bag_only_since = None

            if changed or live_card is None or bag_count is None:
                continue
            # 收获可能占用原空位。新增种子不影响上面的目标核验，但操作前须在连续帧上确认新布局。
            layout = current
            if current != previous and not known.issuperset(occupied):
                retry_at = max(retry_at, now + 0.1)
            if now < retry_at:
                continue
            target_index = slot_index if slot_index is not None else (current.index(None) if None in current else None)
            if target_index is None:
                # 最后一格被占用时，只移出计划外且无需延后交换的种子。横栏可能重排，下一帧重新找卡。
                if keep is not None:
                    extra = next((k for k in reversed(occupied) if k not in keep), None)
                    if extra is not None:
                        self._click_withdraw(occupied.index(extra))
                        retry_at = self.task.active_time() + 0.5
                continue
            base_slot = slot_count
            base_bag = bag_count
            top_peak = slot_count
            x, y = hut.SLOTS[target_index]
            self.task.long_press_drag((live_card.x / 1920, hut.CARD_Y / 1080), (x / 1920, y / 1080))
            sent_drag = True
            retry_at = self.task.active_time() + 0.6
        raise HomeReadError(f"Missing deposit result for seed {item}")

    def _refill(
        self,
        expected_slots: Sequence[int | None],
        stored: Mapping[int, int],
        amounts: Mapping[int, int],
        *,
        require_full: bool,
    ) -> tuple[tuple[int | None, ...], dict[int, int] | None]:
        """按实时基线核对一键添加，无法容纳所有目标或不能安全合并时回退逐堆拖入。"""
        retry_at = 0.0
        clicked = False
        known = {k for k in expected_slots if k is not None} | amounts.keys()
        layout = None
        stable_since = 0.0
        baseline_counts = {k: stored.get(k, 0) for k in amounts}
        top_peak = baseline_counts.copy()
        soft_done_since: float | None = None
        for frame in self._frames(8, HomeReadError("Could not verify automatic seed refill")):
            previous, layout = layout, None
            if frame is None:
                soft_done_since = None
                continue
            image = reference_frame(frame)
            current = hut.slot_items(image)
            if current is None or (occupied := _compacted_items(current)) is None:
                soft_done_since = None
                continue
            present = set(occupied)
            live_counts = _slot_counts(self.task, image, occupied, present & amounts.keys())
            if live_counts is None:
                soft_done_since = None
                continue

            now = self.task.active_time()
            enabled = hut.add_enabled(image)
            layout = current
            if current != previous:
                stable_since = now

            if not clicked:
                # 横栏有其他种子时，目标已入仓也会亮着一键添加。改由横栏逐堆核实，避免重复点击。
                if enabled and any(value > baseline_counts[k] for k, value in live_counts.items()):
                    return current, None
                if not enabled and all(
                    live_counts.get(k, 0) > stored.get(k, 0)
                    and stored.get(k, 0) + amt - live_counts.get(k, 0) <= _plant_tolerance(amt)
                    for k, amt in amounts.items()
                ):
                    return current, live_counts
            else:
                for key, value in live_counts.items():
                    top_peak[key] = max(top_peak[key], value)
                grew = {k for k in amounts if top_peak[k] > baseline_counts[k]}
                within_plant = all(
                    baseline_counts[k] + amt - live_counts.get(k, 0) <= _plant_tolerance(amt)
                    for k, amt in amounts.items()
                )
                if within_plant and len(grew) == len(amounts):
                    return current, live_counts
                # 其他目标已入仓或按钮置灰时，小堆增量可能被播种抵消。无关新种不能证明操作生效。
                if within_plant and (not enabled or grew):
                    if soft_done_since is None:
                        soft_done_since = now
                    elif now - soft_done_since >= (0.35 if not enabled else 0.75):
                        return current, live_counts
                    continue
                soft_done_since = None
                if grew:
                    continue

            # 空位不足时一键添加会只存入部分目标。背包有其他种子时仍然只允许满仓合并。
            if (require_full and None in current) or len(present | amounts.keys()) > SLOT_COUNT:
                if now - stable_since >= 0.35:
                    return current, None
                continue
            if not present <= known and now - stable_since < 0.35:
                continue
            if now >= retry_at and enabled:
                baseline_counts = {k: live_counts.get(k, 0) for k in amounts}
                top_peak = baseline_counts.copy()
                self.task.click(0.884, 0.896)
                clicked = True
                retry_at = self.task.active_time() + 0.6
        raise HomeReadError("Missing seed refill result")
