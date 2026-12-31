"""孵化桩补蛋。按右页的开始按钮开工，确认入队后再选下一颗。"""

import re

from ok import WaitFailedException

from src.core.detector.ocr_detector import OcrPoll
from src.home.hatch import HatchCollector
from src.home.production import IDLE_SLOT_BOX, QUEUE_CAPACITY, count_idle_slots
from src.home.reading import clean
from src.image.home_buildings import matches_building_detail
from src.image.home_hatch import Egg, queue_slot_occupied, scroll_position, special_egg_preview, visible_eggs
from src.image.home_items import crop
from src.image.stability import changed_pixel_ratio, stability_sample
from src.interaction.cloud_game import cloud_scroll_budget

_EGG_BOOK_BOX = (0.268, 0.156, 0.630, 0.870)


class HatchPlacementFailed(WaitFailedException):
    """本次补蛋无法继续，退出孵化界面后可执行其他任务。"""


class HatchIncubator(HatchCollector):
    MAX_EGG_SCROLLS = 18
    SETTLE_MAX_RATIO = 0.02

    def __init__(self, task, *, include_special: bool = False):
        super().__init__(task)
        self.include_special = include_special
        self.started = 0
        self._next_index = 0

    def _on_station(self, frame) -> bool:
        return self._queue_settled(frame) and matches_building_detail(frame, self.building)

    def _shelf_snapshot(self, frame, *, require_eggs: bool = False):
        # 刚开工或收蛋重排时会短暂出现空白书页，不能作为稳态画面。
        if not visible_eggs(frame) and (require_eggs or scroll_position(frame) is not None) and not self._ready(frame):
            return None
        book = stability_sample(crop(frame, *_EGG_BOOK_BOX))
        slots = stability_sample(crop(frame, *IDLE_SLOT_BOX))
        return book, slots

    def _shelf_settled(self, previous, current) -> bool:
        if previous is None or current is None:
            return False
        prev_book, prev_slots = previous
        book, slots = current
        return (
            changed_pixel_ratio(prev_book, book) < self.SETTLE_MAX_RATIO
            and changed_pixel_ratio(prev_slots, slots) < self.SETTLE_MAX_RATIO
        )

    def process_building(self) -> None:
        super().process_building()
        # 各桩共用蛋架。换桩领取后，已核实移出的蛋不再占用列表前面的格子。
        self._next_index = max(0, self._next_index - self.claimed)
        frame, free = self._queue(min_free=self.claimed)
        for _ in range(free):
            if not self._select_next(frame, free):
                break
            frame, free = self._queue(after_start=free)
            # 入队的蛋移到最前面，原来排在它之前的蛋都后移一格。
            self._next_index += 1
            self.started += 1
            self.task.logger.info(f"自动孵蛋：已放入 {self.started} 颗，本桩剩余 {free} 个空位")

    def _queue(
        self,
        *,
        after_start: int | None = None,
        min_free: int = 0,
        require_eggs: bool = False,
    ):
        """点击开始后优先确认消耗弹窗，弹窗消失后核实目标格入队。"""
        task = self.task
        ctx = vars(task).get("queue_context")
        previous = prev_shelf = None
        submitted_preview = None
        start_at = 0.0

        for frame, blocked in task.loop_with_raid_notice(10):
            if blocked or frame is None or task.is_loading_screen(frame):
                previous = prev_shelf = None
                continue

            if task.handle_confirm(frame, after_sleep=0.35):
                previous = prev_shelf = None
                start_at = task.active_time() + 1.5
                continue

            if not self._on_station(frame):
                previous = prev_shelf = None
                task.sleep(0.12)
                continue

            free = count_idle_slots(task, frame)
            if after_start is None:
                ready = free >= min_free
            else:
                # 空位图标暂时模糊也会少算一格，看到新蛋才算放入。
                ready = (
                    submitted_preview is not None
                    and free == after_start - 1
                    and queue_slot_occupied(frame, QUEUE_CAPACITY - after_start)
                )
            if ready:
                shelf = self._shelf_snapshot(frame, require_eggs=require_eggs) if free else None
                if free == previous and (not free or self._shelf_settled(prev_shelf, shelf)):
                    if submitted_preview is not None and ctx:
                        ctx.pending_review = ""
                    return frame, free
                previous, prev_shelf = free, shelf
                task.sleep(0.12)
                continue

            if free == previous == after_start and task.active_time() >= start_at and self._ready(frame):
                # 只约束重发。蛋名、预览图或消耗变化时不能把下一颗当成上次吞输入。
                preview = stability_sample(crop(frame, 0.655, 0.168, 0.875, 0.394)).copy()
                if submitted_preview is not None and (
                    queue_slot_occupied(frame, QUEUE_CAPACITY - after_start)
                    or changed_pixel_ratio(submitted_preview, preview) >= self.SETTLE_MAX_RATIO
                ):
                    task.sleep(0.12)
                    continue
                if submitted_preview is None:
                    submitted_preview = preview
                task.click(0.82, 0.838, after_sleep=0)
                if ctx:
                    ctx.pending_review = task.tr("未能确认孵化已开始，已停止放入奇波蛋。")
                start_at = task.active_time() + 1.5
                continue
            previous = free if free == after_start else None
            prev_shelf = None
            task.sleep(0.12)
        if after_start is not None:
            task.logger.warning(
                f"自动孵蛋：开工核验超时，原空位={after_start}，已发送开始={submitted_preview is not None}"
            )
            raise HatchPlacementFailed(task.tr("未能确认孵化已开始，已停止放入奇波蛋。"))
        raise HatchPlacementFailed(task.tr("无法确认孵化桩的空位。"))

    def _scroll_eggs(self, position, free, *, top=False):
        attempts = 0
        ticks = 100 if top else -12
        timeout = 5 + cloud_scroll_budget(self.task, ticks, 3)
        for frame, blocked in self.task.loop_with_raid_notice(timeout):
            if blocked or frame is None or self.task.is_loading_screen(frame) or not self._on_station(frame):
                continue
            if count_idle_slots(self.task, frame) != free:
                continue
            current = scroll_position(frame)
            if current is None:
                continue
            if current <= 3 if top else current > position + 3:
                return frame
            if not top and attempts >= 3:
                return None
            self.task.scroll_relative(0.44, 0.49, ticks, after_sleep=0.4)
            attempts += 1
        raise HatchPlacementFailed(self.task.tr("无法确认孵化桩的空位。"))

    def _select_next(self, frame, free: int) -> bool:
        if self._ready(frame):
            return True
        # 领完最后一颗或刚开工刷新时，左侧空位可能先于蛋架稳定。只在尚未提交时重新读一次列表。
        if not visible_eggs(frame) and free < QUEUE_CAPACITY:
            frame, current_free = self._queue(min_free=free, require_eggs=True)
            if current_free != free:
                raise HatchPlacementFailed(self.task.tr("未能确认选中的奇波蛋可以孵化。"))
            if self._ready(frame):
                return True
        if not self._next_index and (position := scroll_position(frame)) is not None and position > 3:
            frame = self._scroll_eggs(position, free, top=True)
        for page in range(self.MAX_EGG_SCROLLS + 1):
            position = scroll_position(frame)
            for egg in visible_eggs(frame):
                if egg.index < self._next_index:
                    continue
                if not egg.busy and (self.include_special or not egg.special) and self._preview(egg, free):
                    self._next_index = egg.index
                    return True
                self._next_index = egg.index + 1
            if position is None or page == self.MAX_EGG_SCROLLS:
                break
            frame = self._scroll_eggs(position, free)
            if frame is None:
                break
        return False

    def _hatchable(self, frame) -> bool | None:
        """右页按钮区分可孵、已占用和未识别。仅右侧的开始按钮允许提交。"""

        def label(left):
            boxes = self.task.ocr(left, 0.811, 0.875, 0.864, frame=frame, threshold=0.6)
            return clean("".join(b.name for b in boxes))

        lang = self.task.lang.home_production
        text = label(0.774)
        if any(re.fullmatch(p, text) for p in lang.matchers_for_all_locales("start_hatching")):
            return self.include_special or not special_egg_preview(frame)
        unavailable = lang.matchers_for_all_locales("hatch_unavailable")
        if any(re.fullmatch(p, text) for p in unavailable):
            return False
        # 只有一个按钮时文字居中，例如「完成孵化」。
        text = label(0.70)
        if any(re.fullmatch(p, text) for p in unavailable):
            return False
        return None

    def _ready(self, frame) -> bool:
        return self._hatchable(frame) is True

    def _preview_frames(self, free: int):
        """预览超时只重新核对一次空位和蛋架，保留当前格的点击进度。"""
        task = self.task
        for attempt in range(2):
            if attempt:
                task.logger.warning("自动孵蛋：选蛋预览超时，重新核对空位和蛋架一次")
                frame, current_free = self._queue()
                if current_free != free:
                    return
                yield frame
            for frame, blocked in task.loop_with_raid_notice(4):
                if blocked or frame is None or task.is_loading_screen(frame) or not self._on_station(frame):
                    continue
                if count_idle_slots(task, frame) == free:
                    yield frame

    def _preview(self, egg: Egg, free: int) -> bool:
        """每格只点一次。右页出现开始就开工，仍显示取消就换下一颗。"""
        task = self.task
        check_after = None
        poll = OcrPoll(0.2)
        for frame in self._preview_frames(free):
            if not poll.due(task.active_time()):
                continue
            hatchable = self._hatchable(frame)
            if hatchable:
                return True
            if hatchable is None:
                continue
            if check_after is not None:
                # 刚点完时可能仍显示上一颗的取消按钮，留出翻页时间，不补点。
                if task.active_time() >= check_after:
                    return False
                continue
            current = next((e for e in visible_eggs(frame) if e.index == egg.index), None)
            if current is None or current.special != egg.special:
                continue
            if current.busy or (current.special and not self.include_special):
                return False
            task.click(current.x / 1920, current.y / 1080, after_sleep=0)
            poll.reset()
            check_after = task.active_time() + 0.2
        task.logger.warning(f"自动孵蛋：预览超时，目标格 ({egg.x}, {egg.y})，特殊标志 {egg.special}，空位 {free}")
        raise HatchPlacementFailed(task.tr("未能确认选中的奇波蛋可以孵化。"))
