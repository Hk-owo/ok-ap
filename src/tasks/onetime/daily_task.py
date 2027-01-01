"""一键日常的任务清单、账号配置和汇总报告入口。"""

from ok import TaskDisabledException

from src.core.base_game_task import BaseGameTask
from src.core.config_migration import migrate_home_daily
from src.core.trigger_suspension import suspend_trigger_tasks
from src.core.user_data import REPORTS_DIR
from src.data.page import page_main
from src.home.hatch import HatchClaimFailed
from src.icons import Icons
from src.image.home_inventory import backpack_visible
from src.tasks.daily.account_mixin import AccountMixin
from src.tasks.daily.daily_feature import DailyFeature
from src.tasks.daily.daily_summary import create_task_summary_report, open_local_path_with_default_app
from src.tasks.daily.daily_task_runner import DailyTaskRunner
from src.tasks.onetime.claim_daily_task import ClaimDailyTask
from src.tasks.onetime.commission_daily_task import CommissionDailyTask
from src.tasks.onetime.crisis_raid_task import CrisisRaidFailed, CrisisRaidTask
from src.tasks.onetime.gift_task import GiftTask
from src.tasks.onetime.home_daily_task import HomeDailyTask
from src.tasks.onetime.home_incubate_task import HomeIncubateTask
from src.tasks.onetime.home_inventory_task import HomeInventoryTask, HomeProductionTask


class DailyTask(AccountMixin, BaseGameTask):
    """一键日常任务：多账户 + 任务清单 + 汇总报告。

    继承顺序：AccountMixin 在前，确保多账户能力注入。
    子任务（如家园每日）经 DailyFeature 组合接入，不继承业务逻辑。
    """

    # 允许「多账户独立配置」按账号覆盖本任务的参数
    support_multi_account = True
    suspend_trigger_tasks = True
    uses_home = True
    scroll_cursor_delay = 0.06
    once_sleep_time = 0.45

    # 这些是全账号共用的开关，按账号覆盖没有意义
    account_config_blacklist = {
        "生成汇总文件",
        "自动打开汇总文件",
        "Exit After Task",
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "一键日常"
        self.icon = Icons.Task
        self.description = self.tr("每个账号执行一轮，最后按需等待制作和出售完成。")
        self.support_schedule_task = True
        self.daily_runner = None  # DailyTaskRunner 实例

        # 初始化多账户配置（必须在 super().__init__ 之后）
        self._init_account_config()
        # 初始化本任务的默认配置
        self._init_default_config()
        # 家园每日和库存更新只下单，最后由等待制作出售统一接手。
        self.home_daily = DailyFeature(self, HomeDailyTask, switch_key="家园每日", run_method="prepare")
        self.incubate = DailyFeature(self, HomeIncubateTask, switch_key="孵化奇波")
        self.commission_daily = DailyFeature(self, CommissionDailyTask, switch_key="委托每日")
        self.crisis_raid = DailyFeature(self, CrisisRaidTask, switch_key="危机讨伐")
        self.gift = DailyFeature(self, GiftTask, switch_key="自动送礼")
        self.claim_daily = DailyFeature(self, ClaimDailyTask, switch_key="每日收菜")
        self.home_inventory = DailyFeature(self, HomeInventoryTask, switch_key="更新背包库存", run_method="prepare")
        self.home_production = DailyFeature(self, HomeProductionTask, switch_key="等待制作出售", run_method="prepare")

    def load_config(self):
        migrate_home_daily()
        super().load_config()

    def _init_default_config(self):
        """注册日常任务的配置项。"""
        self.default_config.update(
            {
                "家园每日": True,
                "孵化奇波": True,
                "委托每日": False,
                "危机讨伐": False,
                "自动送礼": False,
                "每日收菜": False,
                "更新背包库存": False,
                "等待制作出售": True,
                "生成汇总文件": True,
                "自动打开汇总文件": False,
            }
        )
        self.config_description.update(
            {
                "家园每日": self.tr("先收菜，再按「家园每日」页的设置执行。"),
                "孵化奇波": self.tr("领取已孵化的奇波。开启自动孵蛋后，按顺序用星结卡补满空位。"),
                "委托每日": "执行委托每日：消耗体力刷选定的每日委托（需先解锁自动战斗）",
                "危机讨伐": self.tr("按「危机讨伐」页的设置，先刷惊喜副本，再刷常驻副本，消耗对应钥石领取奖励。"),
                "自动送礼": self.tr("按「自动送礼」页的名单、次数上限和喜好设置送礼。"),
                "每日收菜": "执行每日收菜：邮件、惊喜盒子、日常/周常活跃、大月卡",
                "更新背包库存": self.tr("一键收集家园并扫描背包，按补货规则下单。"),
                "等待制作出售": self.tr("处理当前账号的终端待办，等待制作完成并按家园每日设置出售。"),
                "生成汇总文件": self.tr("任务结束后将执行情况写入 {folder}").format(
                    folder=REPORTS_DIR.as_posix() + "/"
                ),
                "自动打开汇总文件": "生成汇总后自动用系统默认程序打开它",
            }
        )

    # ── 任务清单 ──────────────────────────────────────────

    def should_ensure_main_on_start(self) -> bool:
        """多账户需先在登录页切号；有启用子任务时由 DailyTaskRunner 归位并记入汇总。"""
        if self.config.get("多账户模式", False):
            return False
        return not any(self.config.get(key, False) for key, _ in self.build_task_plan())

    def _run_incubation(self):
        try:
            return self.incubate.run()
        except HatchClaimFailed as exc:
            # 保留失败现场。只有成功归位才允许后续任务继续。
            self.screenshot("DailyTask_HatchClaimFailed")
            if self.daily_runner is not None:
                self.daily_runner.set_task_failure(str(exc), screenshot_taken=True)
            self.ensure_main(time_out=30)
            return False

    def _run_crisis_raid(self):
        try:
            return self.crisis_raid.run()
        except CrisisRaidFailed as exc:
            # 已确认退出副本。结算或退出超时仍由执行器中止本轮。
            if self.daily_runner is not None:
                self.daily_runner.set_task_failure(str(exc))
            return False

    def _recover_farm(self, error: Exception) -> None:
        """保留现场，只沿已识别的退出路径返回，不代替失败的操作确认弹窗。"""
        assert self.daily_runner is not None
        self.screenshot("DailyTask_FarmHutFailed")
        self.daily_runner.set_task_failure(f"{self.tr('调整耕作小屋')} ({error})", screenshot_taken=True)

        def close_panel(task, frame):
            if close := task.find_panel_close_button(frame):
                task.click(close)
            elif backpack_visible(frame):
                task.send_key("esc")
            else:
                return False
            return True

        ctx = vars(self).get("queue_context")
        if not self.ui_goto(page_main, time_out=30, on_unknown=ctx.recover_page if ctx else close_panel):
            raise TaskDisabledException()

    def _run_home_step(self, feature):
        assert self.daily_runner is not None
        runner = self.daily_runner
        options = {"terminal": runner.round_terminal} if runner.round_terminal else {}
        if feature is self.home_production:
            if runner.round_terminal and vars(self).get("queue_production") is False:
                return True
            return feature.run(scanned=runner.home_scanned, **options)
        if feature is self.home_inventory:
            return feature.run(issued=runner.home_issued, scanned=runner.home_scanned, **options)
        return feature.run(issued=runner.home_issued, recover_farm=self._recover_farm, **options)

    def build_task_plan(self):
        """声明日常任务执行清单。

        元素为 (任务名, 执行函数)，任务名同时是配置开关的键名。
        需要自定义开关判定时追加第三个元素「开关谓词」。
        """
        return [
            (self.home_daily.switch_key, lambda: self._run_home_step(self.home_daily)),
            (self.incubate.switch_key, self._run_incubation),
            # 先完成委托、讨伐与送礼，再统一领取活跃和任务奖励。
            self.commission_daily.plan_item(),
            (self.crisis_raid.switch_key, self._run_crisis_raid),
            self.gift.plan_item(),
            self.claim_daily.plan_item(),
            (self.home_inventory.switch_key, lambda: self._run_home_step(self.home_inventory)),
            (self.home_production.switch_key, lambda: self._run_home_step(self.home_production)),
        ]

    # ── 主执行入口 ────────────────────────────────────────

    def run(self):
        """任务主入口：驱动 DailyTaskRunner 执行任务清单。"""
        with suspend_trigger_tasks(self.executor):
            try:
                self.daily_runner = DailyTaskRunner(self, self.build_task_plan())
                self.daily_runner.run()
            finally:
                # 无论正常结束还是异常中断，都尝试落地汇总
                self.run_daily_finally()

    def run_daily_finally(self):
        """生成执行情况汇总 txt。整个过程失败只记日志，不影响任务本身的结果。"""
        try:
            if (ctx := vars(self).get("queue_context")) and ctx.result is not None:
                return True  # A cooperative handoff has no final summary yet.
            if not self.config.get("生成汇总文件", True):
                return True
            if not (self.daily_runner and self.daily_runner.has_summary_data()):
                self.log_info("无可用汇总信息，跳过生成汇总文件")
                return True

            summary_path = create_task_summary_report(self, REPORTS_DIR, self.daily_runner.final_summary)
            if self.config.get("自动打开汇总文件", False):
                open_local_path_with_default_app(summary_path)
                self.log_info(f"日常执行情况汇总已创建并打开: {summary_path}")
            else:
                self.log_info(f"日常执行情况汇总已创建（未打开）: {summary_path}")
            return True
        except Exception as e:
            self.log_info(f"创建日常任务汇总文件失败: {e}", notify=True)
            return False
