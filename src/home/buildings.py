"""Building management controls: list scanning, pagination, and panel open/close primitives."""

from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from typing import Final

from ok import WaitFailedException
from ok.feature.Box import Box

from src.core.base_game_task import BaseGameTask
from src.data.feature_list import FeatureList
from src.data.home_buildings import HomeBuilding
from src.data.home_orders import CRAFTS_BY_BUILDING
from src.data.page import page_home, page_home_buildings, page_main, page_menu
from src.home.reading import HomeReadError
from src.image.home_buildings import (
    BUILDING_GRID,
    building_grid_clear,
    building_scroll_distance,
    find_building_cards,
    matches_building_detail,
)
from src.image.raid_notice import raid_notice_visible
from src.image.stability import RegionSettle, changed_pixel_ratio, stability_sample
from src.interaction.cloud_game import CloudInteraction


@dataclass(frozen=True, slots=True)
class BuildingIndex:
    """Objective result of scanning the building management list."""

    locations: dict[HomeBuilding, list[tuple[int, Box]]]
    visible: Counter[HomeBuilding]
    page: int


class BuildingNavigator:
    MAX_SCROLLS: Final = 5
    NOTICE_GRACE_SECONDS: Final = 90
    QUEUE_THRESHOLD: Final = 0.94
    # 队列折角只出现在两处固定位置：普通生产/孵化桩（允许纵向上下滑入）与锻造铺倾斜队列。
    # 用大框叠加低阈值会在主界面 3D 场景、邮件、背包和弹窗边缘误匹配，导致误按 Esc 离开当前页。
    STANDARD_QUEUE_BOX: Final = (0.232, 0.650, 0.266, 0.810)
    FORGE_QUEUE_BOX: Final = (0.172, 0.748, 0.207, 0.812)
    _NON_DETAIL_PAGES: Final = (page_home, page_main, page_menu)
    SCROLL_AFTER_SLEEP: Final = 0.0
    SCROLL_SETTLE_SECONDS: Final = 0.18
    SCROLL_MIN_WAIT: Final = 0.36
    SCROLL_SETTLE_POLL: Final = 0.05
    SCROLL_SETTLE_MAX_RATIO: Final = 0.05
    SCROLL_MOVED_MIN_RATIO: Final = 0.08
    SCROLL_BOUNCE_MIN_RATIO: Final = 0.12

    def __init__(self, task: BaseGameTask):
        self.task = task

    def find_queue_corner(self, frame, building: HomeBuilding | None = None) -> Box | None:
        """定位生产队列右上折角。指定建筑时只查对应布局，避免跨布局扩大搜索区。"""
        if frame is None:
            return None
        if building is None:
            boxes = (self.STANDARD_QUEUE_BOX, self.FORGE_QUEUE_BOX)
        elif building.equipment_layout:
            boxes = (self.FORGE_QUEUE_BOX,)
        else:
            boxes = (self.STANDARD_QUEUE_BOX,)
        for bounds in boxes:
            if corner := self.task.find_one(
                FeatureList.home_production_queue,
                box=self.task.box_of_screen(*bounds),
                threshold=self.QUEUE_THRESHOLD,
                frame=frame,
            ):
                if building is None and (self.list_visible(frame) or self._on_non_detail_page(frame)):
                    return None
                return corner
        return None

    def queue_visible(self, frame, building: HomeBuilding | None = None) -> bool:
        """用队列折角确认当前帧仍是建筑详情页。"""
        return self.find_queue_corner(frame, building) is not None

    def on_building(self, frame, building: HomeBuilding) -> bool:
        # 列表滚动时也会经过同一坐标，队列和建筑必须在同一帧内出现。
        return self.queue_visible(frame, building) and matches_building_detail(frame, building)

    def open(self, building: HomeBuilding, target: Box) -> None:
        """目录位置可能来自之前的遍历。每次都在同一格重新找建筑。"""
        x, y = target.center()
        deadline = self.task.active_time() + 10
        for frame in self.task.loop(10 + self.NOTICE_GRACE_SECONDS, raise_if_time_out=False):
            if self.on_building(frame, building):
                return
            now = self.task.active_time()
            if now >= deadline:
                break
            # 通知也会遮住 list_ready 用于判断列表是否稳定的左侧纸面。
            if frame is not None and raid_notice_visible(frame):
                deadline = now + 10
                self.task.sleep(0.2)
                continue
            if self.list_ready(frame):
                for card in self.cards(building, frame).values():
                    cx, cy = card.center()
                    if abs(cx - x) < target.width / 2 and abs(cy - y) < target.height / 2:
                        self.task.click_box(card, after_sleep=0.6)
                        break
        raise WaitFailedException(f"Could not enter building {building}")

    def list_visible(self, frame) -> bool:
        return frame is not None and self.task.find_one(FeatureList.home_building_check, frame=frame) is not None

    def list_ready(self, frame) -> bool:
        return self.list_visible(frame) and building_grid_clear(frame)

    def list_frame(self):
        """返回时右侧页签先于详情面板淡出，等到卡片之间露出纸面再读列表。"""
        for frame in self.task.loop(5, raise_if_time_out=False):
            if self.list_ready(frame):
                return frame
        raise WaitFailedException("Building Management did not appear")

    def cards(self, building: HomeBuilding, frame=None) -> dict[tuple[int, int], Box]:
        """Read one ready list frame, even when the target is absent."""
        return find_building_cards(self.list_frame() if frame is None else frame, building)

    def _on_non_detail_page(self, frame) -> bool:
        return any(self.task._ui_page_appear_in_frame(page, frame) for page in self._NON_DETAIL_PAGES)

    def detail_visible(self, frame) -> bool:
        """确认当前帧为建筑详情页，排除建筑管理列表及主界面/菜单/家园主页等已知页面。"""
        if frame is None or self.list_visible(frame):
            return False
        return (
            self.queue_visible(frame)
            or matches_building_detail(frame, HomeBuilding.FORGE)
            or any(matches_building_detail(frame, b) for b in CRAFTS_BY_BUILDING)
        )

    def _detail_visible(self, frame) -> bool:
        return self.detail_visible(frame)

    def close(self) -> None:
        for frame in self.task.loop(5, raise_if_time_out=False):
            if self.list_ready(frame):
                return
            if self.detail_visible(frame):
                self.task.send_key("esc", after_sleep=0.6)
        raise WaitFailedException("Building Management did not appear")

    def leave_list(self) -> None:
        for frame in self.task.loop(6, raise_if_time_out=False):
            if frame is None:
                continue
            if self.task._ui_page_appear_in_frame(page_home, frame):
                return
            if self.list_ready(frame):
                self.task.send_key("esc", after_sleep=0.6)
        raise WaitFailedException("Could not leave Building Management")

    def ensure_list(self) -> None:
        """复用已打开的列表，从生产详情返回，或通过页面路由进入建筑管理。"""
        frame = self.task.next_frame()
        if frame is None:
            raise WaitFailedException("Missing frame while opening Building Management")
        if self.list_ready(frame):
            return
        if self.list_visible(frame):
            self.list_frame()
            return
        if self.detail_visible(frame):
            self.close()
            return
        if not self.task.ui_ensure(page_home_buildings):
            raise WaitFailedException("Building Management did not appear")

    def scroll(self, *, down: bool) -> bool:
        """滚动两行并等待列表停稳。观测到弹性回弹即确认边界，否则连续三次停回原页判定边界。"""
        before = None
        settle: RegionSettle | None = None
        attempts = 0
        box = self.task.box_of_screen(*BUILDING_GRID)
        for frame in self.task.loop(8, raise_if_time_out=False):
            if not self.list_ready(frame):
                if settle is not None:
                    settle.reset_baseline()
                continue
            sample = stability_sample(box.crop_frame(frame))
            bounced = False
            if settle is not None:
                if not settle.update(sample, self.task.active_time()):
                    self.task.sleep(self.SCROLL_SETTLE_POLL)
                    continue
                bounced = settle.bounced(sample)
                settle = None
            if before is not None:
                if changed_pixel_ratio(before, sample) >= self.SCROLL_MOVED_MIN_RATIO:
                    return False
                if bounced or attempts >= 3:
                    return True
            else:
                before = sample
            self.task.scroll_relative(0.5, 0.5, -18 if down else 18, after_sleep=self.SCROLL_AFTER_SLEEP)
            attempts += 1
            settle = RegionSettle(
                sample,
                self.task.active_time(),
                settle_seconds=self.SCROLL_SETTLE_SECONDS,
                min_wait=self.SCROLL_MIN_WAIT,
                max_settle_ratio=self.SCROLL_SETTLE_MAX_RATIO,
                min_bounce_ratio=self.SCROLL_BOUNCE_MIN_RATIO,
            )
        raise WaitFailedException("Missing building grid after scrolling")

    def seek(self, current: int, target: int) -> None:
        """逐页确认位移。末页滚动距离可能被截断，回退时先找页首。"""
        if target < current:
            for _ in range(self.MAX_SCROLLS):
                if self.scroll(down=False):
                    break
            else:
                raise WaitFailedException("Could not verify first building page")
            current = 0
        for _ in range(current, target):
            if self.scroll(down=True):
                raise WaitFailedException("Could not reach indexed building page")

    def index_buildings(
        self,
        buildings: Collection[HomeBuilding],
        *,
        exhaustive: bool = False,
        ready: Callable[[Mapping[HomeBuilding, list[tuple[int, Box]]]], bool] | None = None,
    ) -> BuildingIndex:
        """Scan building management pages for target cards, deduplicating overlapping cloud views."""
        targets = set(buildings)
        locations: dict[HomeBuilding, list[tuple[int, Box]]] = {}
        visible: Counter[HomeBuilding] = Counter()
        if not targets:
            return BuildingIndex(locations, visible, 0)
        self.ensure_list()
        cloud = isinstance(getattr(getattr(self.task, "executor", None), "interaction", None), CloudInteraction)
        previous = None
        seen: defaultdict[HomeBuilding, list[tuple[float, float]]] = defaultdict(list)
        offset = 0
        current_page = 0
        for page in range(self.MAX_SCROLLS):
            if page and self.scroll(down=True):
                break
            current_page = page
            frame = self.list_frame()
            if cloud:
                if previous is not None:
                    distance = building_scroll_distance(previous, frame)
                    if distance is None:
                        seen.clear()
                        offset = 0
                    else:
                        offset += distance
                previous = frame.copy()
            for building in targets:
                cards = self.cards(building, frame)
                visible[building] = max(visible[building], len(cards))
                for target in cards.values():
                    if cloud:
                        x, y = target.center()
                        y += offset
                        if any(abs(x - a) < 12 and abs(y - b) < 14 for a, b in seen[building]):
                            continue
                        seen[building].append((x, y))
                    locations.setdefault(building, []).append((page, target))
            if not exhaustive and (ready(locations) if ready is not None else all(b in locations for b in targets)):
                break
        self.task.log_info(f"Terminal building positions: { {b.value: len(v) for b, v in locations.items()} }")
        return BuildingIndex(locations, visible, current_page)

    def leave_to_home(self) -> None:
        """Leave Building Management and confirm the game has returned to the home page."""
        self.leave_list()
        if self.task.ui_ensure(page_home) is False:
            raise HomeReadError("Could not leave production")
