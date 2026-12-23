"""耕作小屋的仓库导航、盘点与按种子堆叠存取。"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator

from ok import TaskDisabledException, WaitFailedException

from src.core.base_game_task import BaseGameTask
from src.data.feature_list import FeatureList as F
from src.data.home_seeds import SEED_KINDS, SEED_PRODUCTS, SeedKind, SeedStack
from src.data.page import page_home
from src.home.inventory import HomeInventory
from src.home.reading import HomeReadError, recognize
from src.home.seed_plan import AllGrades, LeastProduct, MostAbundant, SeedStock, SeedTarget, requested_products
from src.image import home_farm_hut as hut
from src.image.home_items import reference_frame
from src.image.stability import RegionSettle, changed_pixel_ratio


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


def _matches(image, index: int, item: int | None) -> bool:
    return hut.empty_slot(image, index) if item is None else hut.slot_seed(image, index) == item


class FarmHut:
    """先完成一次盘点和规划，再按计划操作，不在任务或账号间保留库存。"""

    def __init__(self, task: BaseGameTask):
        self.task = task

    def _enter_home(self) -> None:
        if not self.task.ui_ensure(page_home):
            raise TaskDisabledException()

    def _frames(self, timeout: float, error: Exception, *, navigate: bool = False) -> Iterator:
        """家园中枢 → 耕作小屋 → 种子仓库。到达后失去来源时不再点击外层入口。"""
        task = self.task
        next_input = 0.0
        for frame in task.loop(timeout, raise_if_time_out=error):
            if frame is None or task.is_loading_screen(frame):
                yield None
                continue
            if task.find_one(F.home_seed_storage, frame=frame):
                navigate = False
                yield frame
                continue
            if navigate and task.active_time() >= next_input:
                button = task.find_one(F.home_seed_manage, frame=frame) or task.find_one(F.home_farm_hut, frame=frame)
                if button:
                    task.click_box(button, after_sleep=0)
                    next_input = task.active_time() + 0.5
            yield None

    def add_all(self) -> None:
        """家园每日原有的一键添加，保持游戏默认的选种顺序。"""
        self._enter_home()
        stable_since = None
        for frame in self._frames(25, WaitFailedException("Could not verify seed storage"), navigate=True):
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

    def _open(self) -> None:
        frame = self.task.next_frame()
        if (
            frame is not None
            and not self.task.is_loading_screen(frame)
            and (
                self.task.find_one(F.home_seed_storage, frame=frame)
                or self.task.find_one(F.home_seed_manage, frame=frame)
            )
        ):
            return
        self._enter_home()

    def read_slots(self) -> tuple[SeedStack | None, ...]:
        """入仓时等画面停稳，再对十二格批量识别一次。"""
        self._open()
        settle = None
        for frame in self._frames(12, HomeReadError("Could not read seed slots"), navigate=True):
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

    def adjust_daily(self, fixed: tuple[SeedKind, ...], fillers: tuple[SeedKind, ...]) -> None:
        if not fixed and not fillers:
            return
        products = requested_products([LeastProduct(fillers)]) if fillers else set()
        stock = self.read(products=products)
        if targets := stock.daily_targets(fixed, fillers):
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
        """同一批需求只规划一次。传入刚读取的快照时不再打开背包。"""
        targets = tuple(targets)
        if stock is None:
            stock = self.read(products=requested_products(targets))
        plan = stock.plan(targets, exact=exact)
        slots = [s.item_id if s else None for s in stock.slots]
        stored = {s.item_id: s.count for s in stock.slots if s}
        bag = Counter({s.item_id: s.count for s in stock.bag})

        # 从后往前下架。游戏自动前移后，未处理的减号索引保持不变。
        for key in plan.withdraw:
            index = slots.index(key)
            slots.pop(index)
            slots.append(None)
            self._withdraw(index, key, slots[index])
            bag[key] += stored.pop(key)

        for card in self._find_cards(plan.deposit):
            key = card.item_id
            index = slots.index(key) if key in stored else slots.index(None)
            count = 1 if key in plan.refill else bag[key]
            total = stored.get(key, 0) + count
            self._deposit(card, index, count, total)
            slots[index] = key
            stored[key] = total
            bag[key] -= count

        if plan.refill:
            positions = self._refill(slots, stored, {k: bag[k] for k in plan.refill})
            for index, key in positions.items():
                slots[index] = key
                stored[key] = stored.get(key, 0) + bag.pop(key)

        return SeedStock(
            tuple(SeedStack(k, stored[k]) if k is not None else None for k in slots),
            tuple(SeedStack(k, n) for k, n in bag.items() if n),
            stock.products,
        )

    def _withdraw(self, index: int, item: int, following: int | None) -> None:
        """只检查原格。移出后必须看到下一堆前移，或出现明确的空格。"""
        next_click = 0.0
        x, y = hut.SLOTS[index]
        for frame in self._frames(6, HomeReadError(f"Could not withdraw seed {item}")):
            if frame is None:
                continue
            image = reference_frame(frame)
            if _matches(image, index, following):
                return
            if self.task.active_time() >= next_click and hut.slot_seed(image, index) == item:
                self.task.click((x - 47) / 1920, (y - 38) / 1080)
                next_click = self.task.active_time() + 0.5

    def _find_cards(self, items: tuple[int, ...]) -> Iterator[hut.SeedCard]:
        """横栏只向右走。每次停稳后按当前图标找待存项，不读卡片数量。"""
        pending = set(items)
        if not pending:
            return
        settle = None
        previous: tuple[hut.SeedCard, ...] = ()
        last_icons = None
        error = HomeReadError(f"Could not locate seed cards {items}")
        for frame in self._frames(30 + 8 * len(pending), error):
            if frame is None:
                if settle:
                    settle.reset_baseline()
                continue
            image = reference_frame(frame)
            sample = image[898:1035:4, 280:1605:4]
            now = self.task.active_time()
            # 减号生效和横栏重新排版不在同一帧，等卡片停稳才匹配图标。
            if settle is None:
                settle = RegionSettle(sample, now, settle_seconds=0.08, min_wait=0)
            if not settle.update(sample, now):
                continue
            # 同一页已识别的卡片仍在原位时，只需复核滚轮落点。
            icons = sample[4:27]
            if previous and last_icons is not None and changed_pixel_ratio(last_icons, icons, pixel_threshold=2) < 0.01:
                cards = previous
            else:
                cards = hut.bag_cards(image)
            if not cards or any(c.selected(image) for c in cards):
                settle.reset_baseline()
                continue
            last_icons = icons.copy()
            matches = [c for c in cards if c.item_id in pending]
            if matches:
                for card in matches:
                    yield card
                    pending.remove(card.item_id)
                if not pending:
                    return
                # 取下一张新帧核对滚动落点，不能在存入前的画面上滚动。
                settle = None
                previous = cards
                continue
            if hut.bag_end(image, cards) and (cards[-1].x < hut.LAST_X - 1 or cards == previous):
                raise HomeReadError(f"Seeds missing from storage bar: {sorted(pending)}")
            previous = cards
            middle = cards[len(cards) // 2]
            if not middle.matches(image):
                last_icons = None
                continue
            # 实机每格滚轮约移动 34 像素。保留至少一张完整卡的重叠，吞滚轮时原方向补发。
            self.task.scroll_relative(middle.x / 1920, hut.CARD_Y / 1080, -30)
            settle = RegionSettle(sample, self.task.active_time(), settle_seconds=0.08, min_wait=0.35)

    def _deposit(self, card: hut.SeedCard, index: int, count: int, total: int) -> None:
        """只核对目标卡、数量弹窗和本次受影响的格子，操作生效立即进入下一步。"""
        last_action = None
        retry_at = 0.0
        item = card.item_id
        for frame in self._frames(8, HomeReadError(f"Could not deposit seed {item}")):
            if frame is None:
                continue
            image = reference_frame(frame)
            if not card.selected(image):
                if hut.slot_seed(image, index) == item and (
                    count == total or recognize(self.task, [hut.slot_number(image, index)]) == [str(total)]
                ):
                    return
                if last_action == "submit" or self.task.active_time() < retry_at:
                    continue
                if not _matches(image, index, None if total == count else item):
                    continue
                if not card.matches(image):
                    # 弹窗尚未打开时横栏仍可能前移，只在当前视口重新定位。
                    relocated = card.relocate(image)
                    if relocated is None:
                        retry_at = self.task.active_time() + 0.12
                        continue
                    card = relocated
                    if card.selected(image):
                        continue
                action, x, y = "select", card.x, hut.CARD_Y
            elif card.deposit_panel(image):
                (text,) = recognize(self.task, [card.deposit_number(image)])
                if not text.isdecimal() or not 0 < int(text) <= count:
                    continue
                if int(text) == count:
                    action, x, y = "submit", card.x, 838
                elif last_action != "submit":
                    action, x, y = "max", card.x + 150, 780
                else:
                    continue
            else:
                continue
            if action == last_action and self.task.active_time() < retry_at:
                continue
            if action == "select" or card.matches(image):
                self.task.click(x / 1920, y / 1080)
                last_action = action
                retry_at = self.task.active_time() + (0.7 if action == "submit" else 0.35)

    def _refill(self, slots: list[int | None], stored: dict[int, int], amounts: dict[int, int]) -> dict[int, int]:
        """一键补齐。只核对本次会变化的格子，空位由游戏决定插入顺序。"""
        existing = {i: k for i, k in enumerate(slots) if k is not None and k in amounts}
        empty = [i for i, k in enumerate(slots) if k is None]
        new = amounts.keys() - stored.keys()
        before = [str(stored[k]) for k in existing.values()]
        after = [str(stored[k] + amounts[k]) for k in existing.values()]
        next_click = 0.0
        for frame in self._frames(8, HomeReadError("Could not verify automatic seed refill")):
            if frame is None:
                continue
            image = reference_frame(frame)
            if not all(hut.slot_seed(image, i) == k for i, k in existing.items()):
                continue
            counts = recognize(self.task, [hut.slot_number(image, i) for i in existing])
            added = {i: k for i in empty if (k := hut.slot_seed(image, i)) is not None}
            if counts == after and set(added.values()) == new:
                return existing | added
            if counts != before or not all(hut.empty_slot(image, i) for i in empty):
                continue
            if self.task.active_time() >= next_click and hut.add_enabled(image):
                self.task.click(0.884, 0.896)
                next_click = self.task.active_time() + 0.6
        raise HomeReadError("Missing seed refill result")
