"""逐行检查家园孵化柱并领取已孵化的奇波。"""

from src.data.feature_list import FeatureList
from src.icons import Icons
from src.tasks.onetime.home_building_task import HomeBuildingTask


class HomeHatchTask(HomeBuildingTask):
    """处理孵化柱中已完成的孵化。

    孵化柱处理流程：
    ├─ 确认已进入孵化柱页面
    └─ 领取已完成的孵化，最多 4 次
       ├─ 搜索并点击领取，等待结果
       │  └─ 结果未出现时，重新尝试领取
       └─ 关闭结果页面，等待返回孵化柱页面
    """

    MAX_CLAIMS = 4
    MAX_BUILDINGS = 3
    BUILDING_DETAIL_BOX = (0.63, 0.79, 0.69, 0.89)
    BUILDING_DETAIL_THRESHOLD = 0.8
    building_feature = FeatureList.home_hatch_station
    building_detail_feature = FeatureList.tutorial_close

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.visible = False
        self.name = "自动孵化"
        self.description = "目前仅支持收取"
        self.icon = Icons.Task

    def process_building(self) -> None:
        """领取当前孵化柱中已完成的奇波，最多领取四次。"""
        claim_area = self.box_of_screen(0.18, 0.49, 0.25, 0.90)
        claimed = 0
        for _ in range(self.MAX_CLAIMS):
            if not self._wait_click_claim(claim_area):
                break
            self.logger.info(f"孵化领取：已点击第 {claimed + 1} 次领取，等待结果")
            # 领取点击可能未生效；结果页未出现时重新识别并点击，保证流程稳定。
            self.wait_feature(
                FeatureList.home_hatch_result,
                time_out=10,
                raise_if_not_found=True,
                post_action=lambda: self._wait_click_claim(claim_area, time_out=1, after_sleep=0),
            )
            self.wait_feature(
                FeatureList.tutorial_close,
                box=self.box_of_screen(0.63, 0.79, 0.69, 0.89),
                time_out=10,
                raise_if_not_found=True,
                pre_action=lambda: self.click(0.5, 0.93, after_sleep=1),
            )
            claimed += 1
        self.logger.info(f"孵化领取：本柱完成 {claimed} 次领取")
