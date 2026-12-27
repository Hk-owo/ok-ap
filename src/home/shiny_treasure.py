"""闪亮奇珍折扣采购。"""

from ok import TaskDisabledException

from src.core.base_game_task import BaseGameTask
from src.data.feature_list import FeatureList
from src.data.page import page_home, page_home_shiny_treasure, page_main


class ShinyTreasureShop:
    """在家园每日中购买折扣商品，星结卡只买幻彩。"""

    CHARACTER, CARDS, KIBO, TREASURE, GIFT = CATEGORIES = (222, 334, 446, 558, 670)
    PURCHASE = -1
    PURCHASE_MAX = -2
    MAX_PURCHASE_ATTEMPTS = 3

    def __init__(self, task: BaseGameTask):
        self.task = task

    def _get_page(self, frame) -> int | None:
        """优先识别购买弹窗，再按左栏光圈位置识别分类。未识别时返回 None。"""
        track = self.task.box_of_screen(0.57, 0.54, 0.715, 0.60)
        if slider := self.task.find_one(FeatureList.shiny_slider, box=track, frame=frame):
            x = slider.center()[0] * 1920 / self.task.width
            return self.PURCHASE_MAX if abs(x - 1338) <= 3 else self.PURCHASE
        area = self.task.box_of_screen(0.049, 232 / 1080, 0.092, 716 / 1080)
        if selected := self.task.find_one(FeatureList.shiny_selected, box=area, frame=frame):
            # 光圈模板中心在分类点击位置下方 28 像素（1080p）。
            y = selected.center()[1] * 1080 / self.task.height - 28
            for page in self.CATEGORIES:
                if abs(y - page) <= 18:
                    return page
        return None

    def _wait_page(self, target: int) -> None:
        """点击目标分类，直到对应光圈亮起。"""
        for frame in self.task.loop(10):
            if frame is None:
                continue
            current = self._get_page(frame)
            if current == target:
                return
            if current in self.CATEGORIES:
                self.task.click(0.07, target / 1080, after_sleep=1)

    def _find_item(self, frame, features: list[FeatureList]):
        """以折扣标记定位商品，仅在同一张商品卡内检查其余模板。"""
        area = self.task.box_of_screen(0.13, 0.09, 0.94, 0.80)
        badge, *required = features
        if not required:
            return self.task.find_one(badge, box=area, frame=frame)
        for item in self.task.find_feature(badge, box=area, frame=frame):
            x, y = item.center()
            left, top = x / self.task.width, y / self.task.height
            card = self.task.box_of_screen(left, top, left + 210 / 1920, top + 200 / 1080)
            if all(self.task.find_one(key, box=card, frame=frame) for key in required):
                return item
        return None

    def _buy_page(self, page: int, features: list[FeatureList]) -> bool:
        """购买当前分类的可见商品，连续 2 秒未找到目标时结束。

        Args:
            page: 允许点击商品的分类。
            features: 首项为折扣标记，其余为该商品必须匹配的模板。

        Returns:
            当前分类完成时返回 True，购买重试耗尽时返回 False，停止后续采购。
        """
        attempts = 0
        idle_since = None
        for frame in self.task.loop(120):
            if frame is None or self.task.is_loading_screen(frame):
                idle_since = None
                continue
            current = self._get_page(frame)
            if current in (self.PURCHASE, self.PURCHASE_MAX) and attempts >= self.MAX_PURCHASE_ATTEMPTS:
                self.task.log_info(f"闪亮奇珍：点击购买 {attempts} 次后弹窗仍在，可能余额不足，结束采购")
                return False
            if current == self.PURCHASE_MAX:
                idle_since = None
                attempts += 1
                self.task.click(0.665, 0.628, after_sleep=1)
            elif current == self.PURCHASE:
                idle_since = None
                self.task.click(0.762, 0.57)
            elif current == page and (item := self._find_item(frame, features)):
                idle_since = None
                attempts = 0
                self.task.click_box(item)
            elif self.task.handle_claim_popup(frame):
                attempts = 0
                idle_since = None
            elif idle_since is None:
                idle_since = self.task.active_time()
            elif self.task.active_time() - idle_since >= 2:
                break
            self.task.sleep(0.2)
        return True

    def run(self) -> None:
        """家园中枢 → 闪亮奇珍 → 角色养成 → 幻彩星结卡 → 奇波养成。"""
        if not self.task.ui_ensure(page_home_shiny_treasure):
            raise TaskDisabledException()

        for page, features in (
            (self.CHARACTER, [FeatureList.shiny_discount]),
            (self.CARDS, [FeatureList.shiny_discount, FeatureList.shiny_rainbow]),
            (self.KIBO, [FeatureList.shiny_discount]),
        ):
            self._wait_page(page)
            if not self._buy_page(page, features):
                break
        for frame in self.task.loop(10):
            if frame is None:
                continue
            current = self._get_page(frame)
            if current in (self.PURCHASE, self.PURCHASE_MAX):
                self.task.send_key("esc", after_sleep=1)
            elif current in self.CATEGORIES or self.task._ui_page_appear_in_frame(page_home, frame):
                break
        if not self.task.ui_ensure(page_main):
            raise TaskDisabledException()
