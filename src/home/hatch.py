"""Claim completed hatches and handle raid overlays."""

from ok import WaitFailedException

from src.core.base_game_task import BaseGameTask
from src.data.feature_list import FeatureList
from src.data.home_buildings import HomeBuilding
from src.data.page import page_home, page_main
from src.home.buildings import BuildingNavigator
from src.image.button_detector import ButtonThresholds
from src.image.raid_notice import raid_notice_visible

# 右侧纸页倾斜，分别取「多人挑战」「单人挑战」按钮内侧。
_CHALLENGE_BOXES = ((0.610, 0.780, 0.700, 0.808), (0.740, 0.805, 0.830, 0.833))
_CHALLENGE_BUTTON = ButtonThresholds.for_dark_button(
    require_backdrop=True, min_backdrop_ratio=0.75, center_x_range=(0.1, 0.9)
)


class HatchClaimFailed(WaitFailedException):
    """未能确认本次孵化领取，交给日常编排决定能否继续。"""


class _LeftHatchStation(HatchClaimFailed):
    """退出危机讨伐后回到了外层页面，原建筑列表的位置已经失效。"""


class HatchCollector:
    """Visit hatch stations in reverse grid order and claim completed eggs."""

    MAX_BUILDINGS = 3
    EMPTY_CONFIRM_SECONDS = 1.5
    QUEUE_CORNER_Y = 0.656
    QUEUE_CORNER_TOLERANCE = 0.01
    building = HomeBuilding.HATCH_STATION

    def __init__(self, task: BaseGameTask):
        self.task = task
        self.nav = BuildingNavigator(task)
        self.claimed = 0

    def run(self) -> None:
        try:
            self._scan()
        except _LeftHatchStation:
            self.task.logger.warning("孵化领取：退出危机讨伐后已离开孵化柱，重新扫描一次建筑列表")
            self._scan()

    def _scan(self):
        self.nav.ensure_list()
        matched = 0
        for _ in range(self.nav.MAX_SCROLLS):
            stations = self.nav.cards(self.building)
            # The last page can overlap a previous row. Visit the bottom row first.
            for cell in sorted(stations, reverse=True):
                self.nav.open(self.building, stations[cell])
                self.process_building()
                self.nav.close()
                matched += 1
                if matched >= self.MAX_BUILDINGS:
                    break
            if matched >= self.MAX_BUILDINGS or self.nav.scroll(down=True):
                break
        else:
            self.task.logger.warning(f"建筑扫描：达到 {self.nav.MAX_SCROLLS} 次滚动上限")
        self.nav.leave_list()
        self.task.ui_ensure(page_main)

    def _challenge_visible(self, frame) -> bool:
        return all(
            self.task.find_button(self.task.box_of_screen(*bounds), frame=frame, thresholds=_CHALLENGE_BUTTON)
            for bounds in _CHALLENGE_BOXES
        )

    def _notice_visible(self, frame) -> bool:
        return raid_notice_visible(frame)

    def _queue_settled(self, frame) -> bool:
        """队列折角到达稳态纵坐标后才视为就绪，避免滑入动画期间错判空位或锁偏篮子位置。"""
        corner = self.nav.find_queue_corner(frame, self.building)
        return (
            corner is not None and abs(corner.y / frame.shape[0] - self.QUEUE_CORNER_Y) <= self.QUEUE_CORNER_TOLERANCE
        )

    def process_building(self) -> None:
        """逐帧处理领取结果和整列篮子，直到队列稳定且没有可领取项。"""
        area = self.task.box_of_screen(0.21, 0.49, 0.25, 0.90)
        self.claimed = 0
        empty_since = None
        last_empty = 0.0
        closing_result = False
        returning = False
        retry_at = 0.0
        # 重复点击不延长超时。通知可以持续数十秒，仍受本桩总时限约束。
        phase_start = self.task.active_time()
        for frame in self.task.loop(90, raise_if_time_out=False):
            now = self.task.active_time()
            if now - phase_start > 20:
                break
            if frame is None or self.task.is_loading_screen(frame):
                empty_since = None
                continue

            if self.task.find_one(FeatureList.home_hatch_result, frame=frame):
                empty_since = None
                if not closing_result:
                    closing_result = True
                    phase_start = now
                    retry_at = now
                if now >= retry_at:
                    self.task.click(0.5, 0.93, after_sleep=0)
                    retry_at = now + 1
                continue

            if not self._queue_settled(frame):
                empty_since = None
                if self._challenge_visible(frame):
                    if not returning:
                        self.task.logger.warning("孵化领取：误入危机讨伐，返回孵化柱")
                        returning = True
                        phase_start = retry_at = now
                    if now >= retry_at:
                        self.task.send_key("esc", after_sleep=0)
                        retry_at = now + 1
                elif returning and (
                    self.nav.list_visible(frame)
                    or any(self.task._ui_page_appear_in_frame(page, frame) for page in (page_home, page_main))
                ):
                    raise _LeftHatchStation(self.task.tr("未能确认孵化领取结果。"))
                continue

            returning = False
            if closing_result:
                # 补蛋用已确认的结果数校验空位，同一弹窗重试只计一次。
                self.claimed += 1
                closing_result = False
                phase_start = now
            if self._notice_visible(frame):
                empty_since = None
                phase_start = now
                self.task.sleep(0.2)
                continue

            # 篮子摆动时底色和倾角会变化。只在队列右侧图标列匹配灰度轮廓，避开进度文字。
            if basket := self.task.find_one(
                FeatureList.home_hatch_collect, box=area, frame=frame, use_gray_scale=True, threshold=0.72
            ):
                empty_since = None
                if now >= retry_at:
                    self.task.click_box(basket, after_sleep=0)
                    retry_at = now + 1
                continue

            # 打开详情和领取返回时，队列折角会先于篮子出现。长时间丢帧后重新计时。
            if empty_since is None or now - last_empty >= self.EMPTY_CONFIRM_SECONDS:
                empty_since = now
            elif now - empty_since >= self.EMPTY_CONFIRM_SECONDS:
                self.task.logger.info(f"孵化领取：本桩已无可领取项，确认 {self.claimed} 次领取")
                return
            last_empty = now
            self.task.sleep(0.08)

        self.task.logger.warning(f"孵化领取：本桩领取超时，已确认 {self.claimed} 次领取")
        raise HatchClaimFailed(self.task.tr("未能确认孵化领取结果。"))
