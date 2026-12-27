"""耕作小屋的仓库导航、盘点、存取与种植顺序调整。"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence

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


class FarmHut:
    """先完成一次盘点和规划，再按计划操作，不在任务或账号间保留库存。"""

    def __init__(self, task: BaseGameTask):
        self.task = task

    def _open(self) -> None:
        if not self.task.ui_ensure(page_home_seed_storage):
            raise TaskDisabledException()

    def _frames(self, timeout: float, error: Exception) -> Iterator:
        task = self.task
        for frame in task.loop(timeout, raise_if_time_out=error):
            if frame is None or task.is_loading_screen(frame):
                yield None
                continue
            if task.find_one(F.home_seed_storage, frame=frame):
                yield frame
                continue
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

        def deposit_items(keys: tuple[int, ...], deferred: Iterable[int] = (), *, allow_reverse: bool = False) -> None:
            delayed = iter(deferred)
            for card in self._find_cards(keys, slots, plan.slots, allow_reverse=allow_reverse):
                key = card.item_id
                was_stored = key in slots
                current, live_count = self._deposit(card, slots, stored.get(key, 0), bag[key])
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

        # 非满仓一键添加若将实时新收获的无关种子拉入空位，排序前统一移出。
        for key in sorted((k for k in slots if k is not None and k not in target_set), key=slots.index, reverse=True):
            withdraw(key)

        # 横栏顺序和一键添加的落位都可能与种植顺序不同。
        ordered = self._order_slots(plan.slots)
        sync(ordered)
        return SeedStock(
            tuple(SeedStack(k, stored[k]) if k is not None else None for k in ordered),
            tuple(SeedStack(k, n) for k, n in bag.items() if n > 0),
            stock.products,
        )

    def _order_slots(self, target: tuple[int | None, ...]) -> tuple[int | None, ...]:
        """每次互换将一颗种子归位，长度为 n 的置换环只需 n-1 次。允许实时耗尽的格子退出排序。"""
        allowed = {k for k in target if k is not None}
        previous = None
        stable_since = next_drag = 0.0
        for frame in self._frames(40, HomeReadError(f"Could not verify seed order {target}")):
            current = hut.slot_items(reference_frame(frame)) if frame is not None else None
            if current is None or (occupied := _compacted_items(current)) is None:
                previous = None
                continue
            present = set(occupied)
            if not present <= allowed:
                previous = None
                continue
            now = self.task.active_time()
            if current != previous:
                previous, stable_since = current, now
                continue
            # 若有种子因实时播种耗尽而消失，需更长时间停稳，排除拖动抬起瞬间的假空位。
            need_stable = 0.1 if present == allowed else 0.35
            if now - stable_since < need_stable:
                continue
            if present < allowed:
                allowed = present
            goal = tuple(k for k in target if k is not None and k in allowed)
            goal += (None,) * (SLOT_COUNT - len(goal))
            if current == goal:
                return current
            if now < next_drag:
                continue
            dest = next(i for i, key in enumerate(goal) if key is not None and current[i] != key)
            source = current.index(goal[dest])
            x1, y1 = hut.SLOTS[source]
            x2, y2 = hut.SLOTS[dest]
            self.task.long_press_drag((x1 / 1920, y1 / 1080), (x2 / 1920, y2 / 1080))
            previous = None
            next_drag = self.task.active_time() + 0.6
        raise HomeReadError("Missing seed order result")

    def _withdraw(self, expected_slots: Sequence[int | None], item: int) -> tuple[int | None, ...]:
        """整仓定位并移出目标种子；前格耗尽前移时重新定位，后格同时耗尽时经连续帧核验。"""
        known = tuple(k for k in expected_slots if k is not None)
        remaining = tuple(k for k in known if k != item)
        next_click = 0.0
        gone_state = None
        gone_since = 0.0
        for frame in self._frames(6, HomeReadError(f"Could not withdraw seed {item}")):
            if frame is None:
                gone_state = None
                continue
            image = reference_frame(frame)
            current = hut.slot_items(image)
            if current is None or (occupied := _compacted_items(current)) is None:
                gone_state = None
                continue
            if not _is_subsequence(occupied, known):
                gone_state = None
                continue
            if item not in occupied:
                if occupied == remaining:
                    return current
                now = self.task.active_time()
                if current != gone_state:
                    gone_state, gone_since = current, now
                    continue
                if now - gone_since >= 0.35:
                    return current
                continue
            gone_state = None
            now = self.task.active_time()
            if now >= next_click:
                x, y = hut.SLOTS[occupied.index(item)]
                self.task.click((x - 47) / 1920, (y - 38) / 1080)
                next_click = self.task.active_time() + 0.5
        raise HomeReadError(f"Missing withdrawal result for seed {item}")

    def _find_cards(
        self,
        items: tuple[int, ...],
        slots: list[int | None],
        target: tuple[int | None, ...],
        *,
        allow_reverse: bool = False,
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
            if not cards or any(c.selected(image) for c in cards):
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
            if direction < 0:
                if hut.bag_end(image, cards) and (cards[-1].x < hut.LAST_X - 1 or cards == previous):
                    if not allow_reverse:
                        raise HomeReadError(f"Seeds missing from storage bar: {sorted(pending)}")
                    direction = 1
                    previous = ()
                    reverse_stalls = 0
            elif cards == previous:
                reverse_stalls += 1
                if reverse_stalls >= 3:
                    raise HomeReadError(f"Seeds missing from storage bar: {sorted(pending)}")
            else:
                reverse_stalls = 0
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
    ) -> tuple[tuple[int | None, ...], int | None]:
        """横栏长按拖入整堆。结合上方槽位增量与下方横栏变化核验，容忍实时种植收获波动。"""
        item = card.item_id
        allowed = {k for k in expected_slots if k is not None} | {item}
        retry_at = 0.0
        sent_drag = False
        changed = False
        base_slot = before
        base_bag = count
        top_peak = before
        top_only_since: float | None = None
        bag_only_since: float | None = None
        for frame in self._frames(8, HomeReadError(f"Could not deposit seed {item}")):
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
            if current is None or (occupied := _compacted_items(current)) is None or not set(occupied) <= allowed:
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
                if live_card is None or bag_count is None or now < retry_at:
                    continue
                target_index = (
                    slot_index if slot_index is not None else (current.index(None) if None in current else None)
                )
                if target_index is None:
                    continue
                base_slot = slot_count
                base_bag = bag_count
                top_peak = slot_count
                x, y = hut.SLOTS[target_index]
                self.task.long_press_drag((live_card.x / 1920, hut.CARD_Y / 1080), (x / 1920, y / 1080))
                sent_drag = True
                retry_at = self.task.active_time() + 0.6
                continue

            if slot_count > top_peak:
                top_peak = slot_count
            plant_tol = _plant_tolerance(base_bag)
            harvest_tol = _harvest_tolerance(base_bag)
            top_grew = top_peak > base_slot
            within_plant = base_slot + base_bag - slot_count <= plant_tol
            bag_dropped = bar_readable and bag_count is not None and bag_count < base_bag and bag_count <= harvest_tol
            bag_decreased = bar_readable and live_card is not None and bag_count is not None and bag_count < base_bag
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

            if changed or now < retry_at or live_card is None or bag_count is None:
                continue
            target_index = slot_index if slot_index is not None else (current.index(None) if None in current else None)
            if target_index is None:
                continue
            base_slot = slot_count
            base_bag = bag_count
            top_peak = slot_count
            x, y = hut.SLOTS[target_index]
            self.task.long_press_drag((live_card.x / 1920, hut.CARD_Y / 1080), (x / 1920, y / 1080))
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
        """按实时基线核对一键添加，容忍种植收获引起的数量波动与意外新种；满仓合并若出现空位则回退拖入。"""
        retry_at = 0.0
        clicked = False
        changed = False
        baseline_slots: tuple[int | None, ...] = tuple(expected_slots)
        baseline_counts = {k: stored.get(k, 0) for k in amounts}
        top_peak = baseline_counts.copy()
        soft_done_since: float | None = None
        not_full_since: float | None = None
        for frame in self._frames(8, HomeReadError("Could not verify automatic seed refill")):
            if frame is None:
                soft_done_since = not_full_since = None
                continue
            image = reference_frame(frame)
            current = hut.slot_items(image)
            if current is None or (occupied := _compacted_items(current)) is None:
                soft_done_since = not_full_since = None
                continue
            if not clicked:
                allowed_before = {k for k in expected_slots if k is not None} | amounts.keys()
                if not set(occupied) <= allowed_before:
                    soft_done_since = not_full_since = None
                    continue
            elif require_full and not set(occupied) <= {k for k in baseline_slots if k is not None}:
                soft_done_since = not_full_since = None
                continue
            entries = [(i, k) for i, k in enumerate(occupied) if k in amounts]
            texts = recognize(self.task, [hut.slot_number(image, i) for i, _ in entries]) if entries else []
            if len(texts) != len(entries):
                soft_done_since = not_full_since = None
                continue
            live_counts: dict[int, int] = {}
            readable = True
            for (_, key), text in zip(entries, texts, strict=True):
                value = _parse_count(text)
                if value is None:
                    readable = False
                    break
                live_counts[key] = value
            if not readable:
                soft_done_since = not_full_since = None
                continue

            now = self.task.active_time()
            enabled = hut.add_enabled(image)

            if not clicked:
                if not enabled and all(
                    live_counts.get(k, 0) > stored.get(k, 0)
                    and stored.get(k, 0) + amt - live_counts.get(k, 0) <= _plant_tolerance(amt)
                    for k, amt in amounts.items()
                ):
                    return current, live_counts
                if require_full and None in current:
                    if not_full_since is None:
                        not_full_since = now
                    elif now - not_full_since >= 0.35:
                        return current, None
                    continue
                not_full_since = None
                if now >= retry_at and enabled:
                    baseline_slots = current
                    baseline_counts = {k: live_counts.get(k, 0) for k in amounts}
                    top_peak = baseline_counts.copy()
                    self.task.click(0.884, 0.896)
                    clicked = True
                    retry_at = self.task.active_time() + 0.6
                continue

            new_items = set(occupied) - {k for k in baseline_slots if k is not None}
            for key in amounts:
                value = live_counts.get(key, 0)
                if value > top_peak[key]:
                    top_peak[key] = value

            top_ok = {
                key: (
                    top_peak[key] > baseline_counts[key]
                    and baseline_counts[key] + amt - live_counts.get(key, 0) <= _plant_tolerance(amt)
                )
                for key, amt in amounts.items()
            }
            within_plant = {
                key: baseline_counts[key] + amt - live_counts.get(key, 0) <= _plant_tolerance(amt)
                for key, amt in amounts.items()
            }
            if new_items or any(top_peak[k] > baseline_counts[k] for k in amounts):
                changed = True

            if all(top_ok.values()):
                return current, live_counts

            # 小堆增量可能被同期种植抵消；全部在种植容差内且按钮置灰或其他堆已入仓时，停稳后放行。
            if all(within_plant.values()) and (not enabled or any(top_ok.values()) or bool(new_items)):
                if soft_done_since is None:
                    soft_done_since = now
                elif now - soft_done_since >= (0.35 if not enabled else 0.75):
                    return current, live_counts
                continue
            soft_done_since = None

            if changed:
                continue
            if require_full and None in current:
                if not_full_since is None:
                    not_full_since = now
                elif now - not_full_since >= 0.35:
                    return current, None
                continue
            not_full_since = None
            if now >= retry_at and enabled:
                baseline_slots = current
                baseline_counts = {k: live_counts.get(k, 0) for k in amounts}
                top_peak = baseline_counts.copy()
                self.task.click(0.884, 0.896)
                retry_at = self.task.active_time() + 0.6
        raise HomeReadError("Missing seed refill result")
