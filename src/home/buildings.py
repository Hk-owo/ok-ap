"""Building management controls. Callers own traversal order and the exit page."""

from itertools import chain
from typing import Final

import numpy as np
from ok import WaitFailedException
from ok.feature.Box import Box

from src.core.base_game_task import BaseGameTask
from src.data.feature_list import FeatureList
from src.data.home_buildings import HomeBuilding
from src.data.home_orders import CRAFTS_BY_BUILDING
from src.data.page import (
    Page,
    page_home,
    page_home_farm_hut,
    page_home_order,
    page_home_seed_storage,
    page_main,
    page_menu,
)
from src.image.home_buildings import BUILDING_GRID, building_grid_clear, find_building_cards, matches_building_detail
from src.image.stability import hamming_distance, perceptual_hash


class BuildingNavigator:
    MAX_SCROLLS: Final = 5

    def __init__(self, task: BaseGameTask):
        self.task = task

    def queue_visible(self, frame) -> bool:
        """用队列折角确认当前帧仍是建筑详情页。"""
        return (
            frame is not None
            and self.task.find_one(
                FeatureList.home_production_queue,
                box=self.task.box_of_screen(0.175, 0.65, 0.26, 0.81),
                threshold=0.8,
                frame=frame,
            )
            is not None
        )

    def on_building(self, frame, building: HomeBuilding) -> bool:
        # 列表滚动时也会经过同一坐标，队列和建筑必须在同一帧内出现。
        return self.queue_visible(frame) and matches_building_detail(frame, building)

    def open(self, building: HomeBuilding, target: Box) -> None:
        """目录位置可能来自之前的遍历。每次都在同一格重新找建筑。"""
        x, y = target.center()
        for frame in self.task.loop(10, raise_if_time_out=False):
            if self.on_building(frame, building):
                return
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

    def _outer_page(self, frame) -> Page | None:
        for page in (page_menu, page_main, page_home, page_home_order, page_home_farm_hut, page_home_seed_storage):
            if self.task._ui_page_appear_in_frame(page, frame):
                return page
        return None

    def _detail_marker(self, frame) -> bool:
        # 锻造页的队列可能被遮住。其他详情必须同时看到队列和建筑。
        if matches_building_detail(frame, HomeBuilding.FORGE):
            return True
        return self.queue_visible(frame) and any(
            matches_building_detail(frame, building) for building in (HomeBuilding.HATCH_STATION, *CRAFTS_BY_BUILDING)
        )

    def close(self) -> None:
        self._navigate(to_home=False, timeout=5)

    def leave_list(self) -> None:
        self._navigate(to_home=True, timeout=6)

    def ensure_list(self) -> None:
        self._navigate(to_home=False, timeout=20, enter=True)

    def _navigate(self, *, to_home: bool, timeout: int, enter: bool = False) -> None:
        """逐帧确认顶层页面、列表或详情。返回时列表页签会先于网格出现。"""
        retry_at = 0.0
        frames = self.task.loop(timeout, raise_if_time_out=False)
        # Inspect the entry snapshot before advancing the navigation loop.
        for frame in chain((self.task.next_frame(),) if enter else (), frames):
            if frame is None or self.task.is_loading_screen(frame):
                continue
            if isinstance(frame, np.ndarray) and not frame.any():
                continue
            # The forge can hide its queue. Recheck on a fresh frame before sending Escape.
            if enter and not self.list_visible(frame) and matches_building_detail(frame, HomeBuilding.FORGE):
                self.close()
                return
            page = self._outer_page(frame)
            now = self.task.active_time()
            if page is not None:
                if page is page_home and to_home:
                    return
                if enter:
                    if not self.task.ui_ensure(page_home):
                        raise WaitFailedException("Could not reach home")
                    enter = False
                elif page is page_home and not to_home and now >= retry_at:
                    if target := self.task.find_one(FeatureList.home_building_manage, frame=frame):
                        self.task.click_box(target, after_sleep=0)
                        retry_at = now + 1
                continue
            if self.list_visible(frame):
                if not building_grid_clear(frame):
                    continue
                if not to_home:
                    return
            elif not self._detail_marker(frame):
                continue
            if now >= retry_at:
                self.task.send_key("esc", after_sleep=0.6)
                retry_at = now + 0.6
        if to_home:
            raise WaitFailedException("Could not leave Building Management")
        raise WaitFailedException("Building Management did not appear")

    def scroll(self, *, down: bool) -> bool:
        """滚动两行。持续多次看到原页才判断到达边界。"""
        before = None
        attempts = 0
        box = self.task.box_of_screen(*BUILDING_GRID)
        for frame in self.task.loop(6, raise_if_time_out=False):
            if not self.list_ready(frame):
                continue
            current = perceptual_hash(box.crop_frame(frame))
            if before is not None:
                if hamming_distance(before, current) > 3:
                    return False
                if attempts >= 3:
                    return True
            before = current
            self.task.scroll_relative(0.5, 0.5, -18 if down else 18, after_sleep=0.35)
            attempts += 1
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
