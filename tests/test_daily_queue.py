"""一轮日常先下单，最后由等待制作出售统一调度回访。"""

import unittest
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

from ok.task.exceptions import TaskDisabledException
from ok.util.config import Config

from src.account import store
from src.account.context import AccountScope
from src.data.crisis_raid import RAIDS, RaidPlan
from src.home.scheduler import CommitConflictError
from src.home.terminal import HomeTerminal
from src.tasks.home_production import ProductionJob
from src.tasks.onetime.crisis_raid_task import PLAN_KEY, CrisisRaidTask, KeyStock
from src.tasks.onetime.daily_task import DailyTask
from src.tasks.onetime.home_daily_task import HomeDailyTask
from src.tasks.onetime.home_inventory_task import HomeInventoryTask, HomeProductionTask


class DailyQueueTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("src.home.terminal.HOME_TERMINAL_FILE", self.root / "terminal.json"))
        self.enterContext(patch("src.super_queue.store.QUEUE_TIMING_FILE", self.root / "timing.json"))
        self.now = 100.0
        clock = SimpleNamespace(time=lambda: self.now)
        for module in ("daily.daily_queue", "home_production"):
            self.enterContext(patch("src.tasks." + module + ".time", clock))
        self.advance = self.enterContext(patch("src.tasks.home_production.run_once"))
        self.terminal = HomeTerminal("")
        self.executor = Mock(pause_start=None)
        self.app = SimpleNamespace(tr=str)
        self.daily: Any = DailyTask(self.executor, self.app)
        self.home: Any = HomeDailyTask(self.executor, self.app)
        self.inventory = HomeInventoryTask(self.executor, self.app)
        self.production = HomeProductionTask(self.executor, self.app)
        self.executor.onetime_tasks = [self.daily, self.home, self.inventory, self.production]
        self.daily.config = {**self.daily.default_config, "生成汇总文件": False, "委托每日": True, "每日收菜": True}
        self.daily.ensure_main = Mock()
        self.daily.info_set = Mock()
        self.daily.screenshot = Mock()
        self.daily.log_info = Mock()
        self.daily.sleep = Mock(side_effect=self.tick)
        self.daily.loop = self.loop
        self.events = []
        self.home.config = {**self.home.default_config, "家园订单": True}
        self.inventory.config = dict(self.inventory.default_config)
        self.daily.incubate.run = lambda: self.events.append("hatch")
        self.daily.commission_daily.run = lambda: self.events.append("commission")
        self.daily.claim_daily.run = lambda: self.events.append("claim")
        self.claim = self.enterContext(patch("src.tasks.onetime.home_daily_task.claim_home"))
        self.home._orders = Mock(side_effect=self.order)
        self.manual = self.enterContext(patch("src.tasks.onetime.home_inventory_task.run_production"))

    def loop(self, **kwargs):
        self.assertFalse(kwargs["yield_frame"])
        yield from range(50)
        self.fail("One-pass daily did not finish")

    def tick(self, delay):
        self.assertGreater(delay, 0)
        self.now += delay

    def order(self, _settings, terminal, issued, scanned, _collected_at):
        self.events.append("order")
        terminal.add_request(350000, 1)
        issued.add(350000)
        scanned.add(300000)

    @property
    def summary(self):
        assert self.daily.daily_runner is not None
        return self.daily.daily_runner.final_summary

    def test_gift_pending_review_stops_before_claim(self):
        self.daily.config.update({"家园每日": False, "孵化奇波": False, "自动送礼": True})
        self.daily.gift.run = Mock(side_effect=TimeoutError("送礼结果待核对"))
        with self.assertRaisesRegex(TimeoutError, "送礼结果待核对"):
            self.daily.run()
        self.assertEqual(self.events, ["commission"])
        self.daily.gift.run.assert_called_once_with()
        report = self.summary["per_round"][0]
        self.assertEqual(report["failed"], ["自动送礼"])
        self.assertIn("每日收菜", report["all"])

    def _enable_raid(self):
        self.daily.config.update({"家园每日": False, "孵化奇波": False, "危机讨伐": True, "等待制作出售": False})
        raid = CrisisRaidTask(self.executor, self.app)
        self.executor.onetime_tasks.append(raid)
        raid.config = Config("raid", raid.default_config, folder=str(self.root))
        raid.log_info = raid.info_set = raid.info_add = Mock()
        raid.loop = Mock(side_effect=lambda *args, **kwargs: iter(range(3)))
        raid._prepare = Mock(side_effect=[KeyStock(1, 1), None, KeyStock(0, 1), None])
        raid._start = Mock(side_effect=lambda stage, stock: self.events.append(stage.id))
        raid._route = Mock(return_value=True)
        raid._settle = Mock(return_value=True)
        raid._leave = Mock()
        return raid

    def test_raid_runs_without_commission_and_skips_absent_surprise(self):
        raid = self._enable_raid()
        self.daily.config["委托每日"] = False
        plan = RaidPlan(6, 30601, 10604)
        raid.config[PLAN_KEY] = plan.dump()
        raid._prepare.side_effect = [None, KeyStock(3, 1), None]
        self.daily.run()
        self.assertEqual(self.events, [plan.regular, "claim"])
        raid._settle.assert_called_once_with(RAIDS[plan.regular], KeyStock(3, 1))
        self.assertEqual(self.summary["per_round"][0]["success"], ["危机讨伐", "每日收菜"])
        self.assertEqual(RaidPlan.load(raid.config[PLAN_KEY]), plan)

    def test_daily_raid_does_not_overwrite_an_edited_target_or_claim(self):
        raid = self._enable_raid()
        settings = raid.config
        changed = RaidPlan.default(2)

        def edit_during_raid(stage):
            settings[PLAN_KEY] = changed.dump()
            return True

        raid._route.side_effect = edit_during_raid
        with self.assertRaisesRegex(RuntimeError, "任务参数已变化"):
            self.daily.run()
        self.assertEqual(RaidPlan.load(raid.config[PLAN_KEY]), changed)
        raid._settle.assert_not_called()

    def test_raid_defeat_is_reported_and_daily_continues_only_after_exit(self):
        raid = self._enable_raid()
        raid._settle.return_value = False
        raid._leave.side_effect = lambda **kwargs: self.events.append("exit")
        self.daily.run()
        plan = RaidPlan.default(6)
        self.assertEqual(self.events, ["commission", plan.surprise, "exit", "claim"])
        self.assertEqual(self.summary["per_round"][0]["failed"], ["危机讨伐"])
        self.assertIn(RAIDS[plan.surprise].name, self.summary["failure_details"][""]["危机讨伐"])
        self.assertEqual(RaidPlan.load(raid.config[PLAN_KEY]), plan)

    def test_raid_exit_timeout_stops_daily(self):
        raid = self._enable_raid()
        raid._route.return_value = False
        raid._leave.side_effect = TimeoutError("exit")
        with self.assertRaisesRegex(RuntimeError, "挑战失败"):
            self.daily.run()
        self.assertEqual(self.events, ["commission", RaidPlan.default(6).surprise])
        raid._settle.assert_not_called()

    def test_daily_raid_restarts_from_current_stock_after_timeout(self):
        raid = self._enable_raid()
        plan = RaidPlan.default(3)
        raid.config[PLAN_KEY] = plan.dump()
        raid._settle.side_effect = [TimeoutError("exit"), True]
        with self.assertRaisesRegex(TimeoutError, "exit"):
            self.daily.run()
        self.assertEqual(self.summary["per_round"][0]["failed"], ["危机讨伐"])
        self.assertEqual(self.events, ["commission", plan.surprise])
        raid.config = Config("raid", raid.default_config, folder=str(self.root))
        self.assertEqual(raid.config[PLAN_KEY], plan.dump())
        self.daily.run()
        self.assertEqual(self.events, ["commission", plan.surprise, "commission", plan.regular, "claim"])
        self.assertEqual(raid._start.call_count, 2)

    def test_daily_raid_uses_the_accounts_legacy_selection_without_writing_it(self):
        raid = self._enable_raid()
        self.daily.config["危机讨伐"] = False
        self.enterContext(patch.object(store, "_STORE_PATH", str(self.root / "accounts.json")))
        self.enterContext(patch.object(store, "_LEGACY_STORE_PATH", str(self.root / "old.json")))
        self.enterContext(patch.object(store, "_CACHE_MTIME", store._UNSET))
        self.enterContext(patch.object(store, "_CACHE_DATA", store._new_store()))
        plan = RaidPlan.default(4)
        store.set_account_task_overrides("alice", "DailyTask", {"危机讨伐": True})
        legacy = [{**plan.dump()[0], "pending": plan.regular, "before": 1}]
        store.set_account_task_overrides("alice", "CrisisRaidTask", {PLAN_KEY: legacy})
        with patch.object(store, "save_overrides") as save, self.daily.use_account(AccountScope.load("alice")):
            self.daily.run()
        save.assert_not_called()
        self.assertEqual(self.events, ["commission", plan.surprise, plan.regular, "claim"])
        self.assertFalse(self.daily.config["危机讨伐"])
        self.assertEqual(RaidPlan.load(raid.config[PLAN_KEY]), RaidPlan.default(6))
        self.assertEqual(RaidPlan.load(AccountScope.load("bob").config_for(raid)[PLAN_KEY]), RaidPlan.default(6))
        alice = AccountScope.load("alice")
        self.assertEqual(alice.config_for(raid)[PLAN_KEY], legacy)

    def test_production_starts_last_and_finished_tasks_never_repeat(self):
        scans = []

        def work(task, terminal, *, scanned, **kwargs):
            self.assertIs(task, self.daily)
            self.events.append(("visit", self.now))
            scans.append(set(scanned))
            return ("waiting", 102) if self.now < 102 else ("done", None)

        self.advance.side_effect = work
        self.daily.run()
        self.assertEqual(self.events, ["order", "hatch", "commission", "claim", ("visit", 100), ("visit", 102)])
        self.assertEqual(scans, [set(), set()])
        self.assertEqual(self.daily.sleep.call_count, 2)
        self.assertEqual(
            [c.args for c in self.daily.info_set.call_args_list],
            [("预计回访", datetime.fromtimestamp(102).strftime("%m-%d %H:%M:%S")), ("预计回访", "—")],
        )
        self.assertEqual(self.summary["status"], "完成")
        self.assertCountEqual(
            self.summary["per_round"][0]["success"], ["家园每日", "孵化奇波", "委托每日", "每日收菜", "等待制作出售"]
        )
        self.assertIn("自动送礼", self.summary["per_round"][0]["skipped"])
        self.assertIn("危机讨伐", self.summary["per_round"][0]["skipped"])
        self.claim.assert_called_once()
        self.manual.assert_not_called()
        self.assertFalse((self.root / "timing.json").exists())

    def test_long_intervening_step_does_not_start_production_early(self):
        def hatch():
            self.events.append("hatch")
            self.now += 3700

        self.daily.incubate.run = hatch

        def work(*args, **kwargs):
            self.events.append("visit")
            return ("waiting", 3700) if self.now < 3700 else ("done", None)

        self.advance.side_effect = work
        self.daily.run()
        self.assertEqual(self.events, ["order", "hatch", "commission", "claim", "visit"])
        self.daily.sleep.assert_not_called()
        self.assertEqual(self.home._orders.call_count, 1)

    def test_inventory_supplies_latest_scan_without_duplicate_orders(self):
        self.daily.config.update({"危机讨伐": True, "自动送礼": True, "更新背包库存": True})
        self.daily.crisis_raid.run = lambda: self.events.append("raid")
        self.daily.gift.run = lambda: self.events.append("gift")

        def refresh(task, terminal, issued, scanned):
            self.assertEqual(issued, {350000})
            self.events.append("inventory")
            scanned.add(351000)
            terminal.add_request(351000, 1)

        self.advance.side_effect = [("waiting", 102), ("done", None)]
        with patch("src.tasks.onetime.home_inventory_task.update_inventory", side_effect=refresh) as update:
            self.daily.run()
        self.assertEqual(self.events, ["order", "hatch", "commission", "raid", "gift", "claim", "inventory"])
        update.assert_called_once()
        self.assertEqual(self.now, 102)
        self.assertEqual(len({id(c.args[1]) for c in self.advance.call_args_list}), 1)
        self.assertEqual(self.advance.call_args_list[1].kwargs["scanned"], {351000})
        self.assertCountEqual(self.summary["per_round"][0]["success"], [k for k, _ in self.daily.build_task_plan()])

    def test_disabled_final_step_never_starts_production(self):
        self.daily.config["等待制作出售"] = False
        self.daily.config["更新背包库存"] = True
        self.terminal.add_request(350000, 1)
        with patch("src.tasks.onetime.home_inventory_task.update_inventory") as refresh:
            self.daily.run()
        self.advance.assert_not_called()
        self.claim.assert_called_once()
        refresh.assert_called_once()
        self.daily.sleep.assert_not_called()

    def test_final_step_alone_picks_up_existing_work_and_skips_empty_ledger(self):
        self.daily.config.update(dict.fromkeys(("家园每日", "孵化奇波", "委托每日", "每日收菜"), False))
        self.daily.run()
        self.advance.assert_not_called()
        self.terminal.add_request(350000, 1)
        self.advance.return_value = ("done", None)
        self.daily.run()
        self.advance.assert_called_once()
        self.assertEqual(self.summary["per_round"][0]["success"], ["等待制作出售"])

    def test_final_step_alone_inherits_account_sale_and_revisit_settings(self):
        self.daily.config.update(dict.fromkeys(("家园每日", "孵化奇波", "委托每日", "每日收菜"), False))
        settings = {
            "出售": True,
            "提前出售分钟数": 15,
            "出售清单": [{"item": 350000}],
        }
        wait_settings = {
            "等待回访时关闭游戏": True,
            "关闭游戏等待分钟数": 7,
        }
        HomeTerminal("a").add_request(350000, 1)
        with (
            self.daily.use_account(
                AccountScope("a", lookup={"HomeDailyTask": settings, "HomeProductionTask": wait_settings}.get)
            ),
            patch.object(ProductionJob, "advance", autospec=True, return_value=("done", None)) as advance,
        ):
            self.daily.run()
        job = advance.call_args.args[0]
        self.assertEqual(job.terminal.account, "a")
        self.assertEqual(job.sale_window.account, "cn:a")
        self.assertEqual(job.sale_window.items, (350000,))
        self.assertEqual(job.sale_window.minutes_before_reset, 15)
        self.assertEqual(job.close_game_after, 420)
        self.claim.assert_not_called()
        self.assertFalse(self.home.config["出售"])

    def test_blocked_work_only_fails_final_step(self):
        self.advance.return_value = ("blocked", ("materials", "missing"))
        self.daily.run()
        self.advance.assert_called_once()
        self.assertEqual(self.events, ["order", "hatch", "commission", "claim"])
        self.assertEqual(self.summary["per_round"][0]["failed"], ["等待制作出售"])
        self.assertEqual(self.summary["failure_details"][""]["等待制作出售"], "missing")
        self.assertEqual(self.summary["status"], "部分失败")
        self.assertEqual(len(self.terminal.read()["requests"]), 1)

    def test_uncertain_commit_stops_without_repeating_inventory(self):
        self.daily.config["更新背包库存"] = True
        self.advance.side_effect = CommitConflictError("inspect first")
        with (
            patch("src.tasks.onetime.home_inventory_task.update_inventory") as refresh,
            self.assertRaises(CommitConflictError),
        ):
            self.daily.run()
        refresh.assert_called_once()
        self.advance.assert_called_once()
        self.assertEqual(self.summary["per_round"][0]["failed"], ["等待制作出售"])
        self.assertEqual(len(self.terminal.read()["requests"]), 1)

    def test_stop_during_wait_is_attributed_to_final_step_and_does_not_replay(self):
        self.advance.return_value = ("waiting", 200)
        self.daily.sleep.side_effect = TaskDisabledException()
        with self.assertRaises(TaskDisabledException):
            self.daily.run()
        self.assertEqual(self.summary["status"], "已中止")
        report = self.summary["per_round"][0]
        self.assertEqual(report["aborted"], ["等待制作出售"])
        self.assertEqual(report["success"], ["家园每日", "孵化奇波", "委托每日", "每日收菜"])
        self.assertFalse(report["failed"])
        self.advance.assert_called_once()

    def test_due_sale_wakes_during_production_but_not_after_all_work_finishes(self):
        window = Mock()
        window.next_at.return_value = 102
        self.home.prepare = Mock(return_value=True)
        self.production.prepare = Mock(return_value=ProductionJob(self.terminal, sale_window=window))
        self.advance.side_effect = [("waiting", 900), ("done", None)]

        def sell(*args, **kwargs):
            self.events.append(("sell", self.now))
            window.next_at.return_value = 86502

        with patch("src.tasks.home_production.process_sales", side_effect=sell) as sale:
            self.daily.run()
        sale.assert_called_once()
        self.assertEqual(self.events, ["hatch", "commission", "claim", ("sell", 102)])
        self.assertEqual(self.now, 102)

    def test_sale_crossed_by_earlier_task_runs_at_final_step(self):
        window = Mock()
        window.next_at.return_value = 105
        self.home.prepare = Mock(return_value=True)
        self.production.prepare = Mock(return_value=ProductionJob(self.terminal, sale_window=window))
        self.advance.return_value = ("done", None)

        def hatch():
            self.events.append("hatch")
            self.now = 111

        def sell(*args, **kwargs):
            self.events.append("sell")
            window.next_at.return_value = 86505

        self.daily.incubate.run = hatch
        with patch("src.tasks.home_production.process_sales", side_effect=sell) as sale:
            self.daily.run()
        sale.assert_called_once()
        self.advance.assert_called_once()
        self.assertEqual(self.events, ["hatch", "commission", "claim", "sell"])
        self.daily.sleep.assert_not_called()

    def test_each_login_finishes_before_next_account_and_gets_a_fresh_queue(self):
        self.daily.config["多账户模式"] = True

        def rounds(**kwargs):
            for index, account in enumerate(("a", "b")):
                with self.daily.use_account(AccountScope(account)):
                    self.events.append(("login", account))
                    yield index, 2

        self.daily.iter_multi_account_context = rounds

        def work(task, terminal, **kwargs):
            self.assertEqual(terminal.account, task.current_account_id)
            self.events.append(("visit", terminal.account))
            return ("waiting", self.now + 1) if self.advance.call_count % 2 else ("done", None)

        self.advance.side_effect = work
        self.daily.run()
        self.assertEqual(
            self.events,
            [
                event
                for account in ("a", "b")
                for event in (
                    ("login", account),
                    "order",
                    "hatch",
                    "commission",
                    "claim",
                    ("visit", account),
                    ("visit", account),
                )
            ],
        )
        self.assertEqual([row["account_id"] for row in self.summary["per_round"]], ["a", "b"])
        self.assertIsNot(self.home._orders.call_args_list[0].args[2], self.home._orders.call_args_list[1].args[2])
