from __future__ import annotations

from ok import TaskDisabledException, WaitFailedException

from src.core.base_game_task import BaseGameTask
from src.data.feature_list import FeatureList
from src.data.page import page_home, page_main
from src.home.harvest import claim_home
from src.icons import Icons
from src.image.seed_shop import storage_state
from src.tasks.daily.daily_feature import DailyFeature
from src.tasks.onetime.home_hatch_task import HomeHatchTask
from src.tasks.onetime.home_incubate_task import HomeIncubateTask
from src.tasks.onetime.seed_shop_task import SeedShopTask


class HomeDailyTask(BaseGameTask):
    """家园每日任务：收菜 → 领取奇波并按需孵蛋 → 回主界面 → 买种子 → 添加种子。

    独立运行；也可由 ``DailyFeature`` 包装后接入一键日常（日常不继承本类）。
    """

    uses_home = True

    # ── 子任务参数（供 DailyFeature 接入日常时复用） ──
    # 账号覆盖存储挂的任务名；参数配置文件即 configs/<sub_task_config_name>.json，
    # 由框架加载进本实例的 self.config。
    sub_task_config_name = "HomeDailyTask"
    # 参数声明：{配置键: 默认值}。声明后：
    #   1. 本任务面板可编辑（_init_home_daily_config 注册）
    #   2. 被日常执行时经 _sub_task_cfg 读取（多账号覆盖 → 自身配置 → 默认值）
    #   3. 「账号配置」页可按账号覆盖（account_config_tab 收集声明了参数的子任务）
    sub_task_default_config: dict = {
        "自动孵蛋": False,
        "自动买种子": False,
        "自动添加种子": False,
    }
    # 与 sub_task_default_config 同键的说明文案
    sub_task_config_description: dict = {
        "自动孵蛋": "领取奇波后消耗星结卡孵蛋。是否孵化带特殊标志的蛋可在「自动孵蛋」任务中设置。",
        "自动买种子": "在「自动买种子」任务中勾选种子。每种买到当日上限，未勾选时跳过。",
        "自动添加种子": "进入耕作小屋，在种子仓库点击一键添加。",
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "家园每日"
        self.icon = Icons.Task
        self.description = "完成家园每日任务"
        # 注册子任务参数声明
        self._init_home_daily_config()

    def _init_home_daily_config(self):
        """把参数声明注册进本任务的 default_config / config_description。"""
        self.default_config.update(self.sub_task_default_config)
        self.config_description.update(self.sub_task_config_description)

    def _add_seeds(self) -> None:
        """家园中枢 → 耕作小屋 → 种子管理 → 种子仓库 → 一键添加。"""
        if not self.ui_ensure(page_home):
            raise TaskDisabledException()

        stable_since = None
        for frame in self.loop(25, raise_if_time_out=WaitFailedException("Could not verify seed storage")):
            if frame is None or self.is_loading_screen(frame):
                stable_since = None
                continue
            if self.find_one(FeatureList.home_seed_storage, frame=frame):
                enabled, full, reserve = storage_state(frame)
                # 满仓仍可合并同种堆叠。只有确实占满十二格或没有背包种子，
                # 才允许在稳定后结束，绝不以连续丢失输入作为成功证据。
                if full or not reserve:
                    now = self.active_time()
                    if stable_since is None:
                        stable_since = now
                    elif now - stable_since >= (3 if enabled else 1):
                        return
                else:
                    stable_since = None
                if enabled:
                    self.click(0.884, 0.896, after_sleep=0.6)
                else:
                    self.sleep(0.1)
                continue
            stable_since = None
            if button := self.find_one(FeatureList.home_seed_manage, frame=frame) or self.find_one(
                FeatureList.home_farm_hut, frame=frame
            ):
                self.click_box(button, after_sleep=0.6)

    def run_home_daily(self):
        """家园每日完整流程，独立运行与被日常执行共用。"""
        # 收菜
        claim_home(self)

        # 自动孵蛋在同一次遍历中先领取再补蛋，不重复打开建筑。
        if self._sub_task_cfg("自动孵蛋") is True:
            if DailyFeature(self, HomeIncubateTask, switch_key="自动孵蛋").run() is False:
                raise RuntimeError(self.tr("未找到自动孵蛋任务"))
        elif DailyFeature(self, HomeHatchTask, switch_key="自动孵化").run() is False:
            raise RuntimeError("未找到自动孵化任务")

        # 子任务不会执行独立启动时的归位检查，按 H 进家园前必须先回到主界面。
        if not self.ui_ensure(page_main):
            raise TaskDisabledException()
        if (
            self._sub_task_cfg("自动买种子") is True
            and DailyFeature(self, SeedShopTask, switch_key="自动买种子").run() is False
        ):
            raise RuntimeError(self.tr("未找到自动买种子任务"))

        if self._sub_task_cfg("自动添加种子") is True:
            self._add_seeds()

    def run(self):
        self.run_home_daily()
