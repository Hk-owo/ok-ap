import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

import cv2
import numpy as np
from ok import TaskDisabledException, WaitFailedException
from ok.feature.FeatureSet import FeatureSet

from src.config import config
from src.data.feature_list import FeatureList
from src.data.home_seeds import SHOP_SEEDS, SeedKind
from src.data.page import (
    Page,
    PageNotFoundError,
    page_home,
    page_home_buildings,
    page_home_farm_hut,
    page_home_order,
    page_home_seed_storage,
    page_home_shiny_treasure,
    page_main,
    page_menu,
)
from src.home.farm_hut import FarmHut
from src.home.harvest import claim_home
from src.home.hatch import HatchClaimFailed
from src.home.incubate import HatchIncubator, HatchPlacementFailed
from src.home.reading import HomeReadError
from src.tasks.daily.home_config import HomeSettings
from src.tasks.onetime.daily_task import DailyTask
from src.tasks.onetime.home_daily_task import HomeDailyTask
from src.tasks.onetime.home_incubate_task import HomeIncubateTask
from src.tasks.onetime.shiny_treasure_task import ShinyTreasureTask

SCREENSHOTS = Path(__file__).resolve().parents[1] / "ok_templates"
HARVEST_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "home_harvest"
MEDAL = np.s_[160:281, 900:1021]


def _imread(path: Path) -> np.ndarray:
    frame = cv2.imread(str(path))
    assert frame is not None, f"无法读取测试样本: {path}"
    return frame


class TestHomeDailyFlow(unittest.TestCase):
    def setUp(self):
        self.executor = Mock(pause_start=None)
        self.app = Mock(tr=lambda message: message)
        self.home = HomeDailyTask(self.executor, self.app)
        self.incubate = HomeIncubateTask(self.executor, self.app)
        self.executor.onetime_tasks = [self.home, self.incubate]
        self.home.config = dict(self.home.default_config)
        self.incubate.config = dict(self.incubate.default_config)
        self.steps = Mock()
        module = "src.tasks.onetime.home_daily_task."
        self.enterContext(patch(module + "claim_home", self.steps.claim))
        self.enterContext(patch(module + "SeedShop.buy", self.steps.buy))
        self.enterContext(patch(module + "FarmHut.adjust_daily", self.steps.farm))
        self.sales = self.enterContext(patch("src.tasks.home_production.process_sales"))
        self.incubate.run = self.steps.hatch
        self.production = self.enterContext(
            patch("src.tasks.onetime.home_inventory_task.run_production", return_value=True)
        )

    def test_default_only_collects_and_old_entries_are_removed(self):
        self.home.run()
        self.assertEqual(self.steps.mock_calls, [call.claim(self.home)])
        self.production.assert_not_called()
        names = {cls for _, cls in config["onetime_tasks"]}
        self.assertTrue(names.isdisjoint({"HomeHatchTask", "HomeOrderTask", "SeedShopTask"}))
        self.assertTrue({"HomeDailyTask", "HomeIncubateTask", "ShinyTreasureTask"} <= names)
        with patch("src.tasks.onetime.shiny_treasure_task.ShinyTreasureShop") as shop:
            task = ShinyTreasureTask(self.executor, self.app)
            task.run()
            shop.assert_called_once_with(task)
            shop.return_value.run.assert_called_once_with()

    def test_independent_steps_share_one_collection_and_only_submit(self):
        self.home.config.update(
            {"自动买种子": True, "调整耕作小屋": True, "家园订单": True, "制作": True, "出售": True}
        )
        settings = HomeSettings.read(self.home.config)
        self.assertEqual(
            settings.ratios,
            {
                SeedKind.WHEAT: 9,
                SeedKind.TOMATO: 6,
                SeedKind.PIE: 6,
                SeedKind.POTATO: 6,
                SeedKind.CORN: 3,
                SeedKind.PEPPER: 3,
                SeedKind.CABBAGE: 1,
            },
        )
        self.home._orders = self.steps.orders
        self.home._crafts = self.steps.crafts
        self.assertTrue(self.home.run())
        self.assertEqual([c[0] for c in self.steps.mock_calls], ["claim", "buy", "farm", "orders", "crafts"])
        self.steps.buy.assert_called_once_with(dict.fromkeys(SHOP_SEEDS, 1000))
        self.steps.farm.assert_called_once_with(settings.ratios)
        terminal = self.steps.orders.call_args.args[1]
        self.assertIs(terminal, self.steps.crafts.call_args.args[1])
        self.sales.assert_not_called()
        self.production.assert_not_called()

    def test_queue_only_registers_crafts_and_orders_regardless_of_follow_switch(self):
        self.home.config.update({"家园订单": True, "制作": True, "出售": True})
        self.home._orders = self.steps.orders
        self.home._crafts = self.steps.crafts
        for production in (True, False):
            ctx = vars(self.home)["queue_context"] = Mock()
            ctx.host.home_terminal.account = ""
            ctx.host.trial = False
            vars(self.home)["queue_production"] = production
            self.assertTrue(self.home.run())
            self.assertEqual(ctx.host.sale_window.minutes_before_reset, 30)
            self.assertIs(self.steps.orders.call_args.args[1], ctx.host.home_terminal)
            self.assertIs(self.steps.crafts.call_args.args[1], ctx.host.home_terminal)
        self.assertEqual(self.steps.crafts.call_count, 2)
        self.production.assert_not_called()

    def test_farm_does_not_depend_on_shop(self):
        self.home.config["调整耕作小屋"] = True
        self.home.run()
        self.assertEqual([c[0] for c in self.steps.mock_calls], ["claim", "farm"])

    def test_daily_zero_ratios_skip_adjustment_and_invalid_ratios_fail_before_claim(self):
        self.home.config.update({"调整耕作小屋": True, "产物比例": {"金麦": 0}})
        for value in (-1, True, 1.5, "2"):
            with self.assertRaises(ValueError):
                HomeSettings.read(self.home.config | {"产物比例": {"金麦": value}})
        self.home.run()
        self.assertEqual(self.steps.mock_calls, [call.claim(self.home)])

    def test_old_seed_choices_do_not_change_default_ratios(self):
        old = {"调整耕作小屋": True, "固定全种": ["月麻种子"], "填充空位": []}
        self.assertEqual(self.home.migrate_queue_options(old), {"调整耕作小屋": True})
        self.assertEqual(HomeSettings.read(old).ratios, HomeSettings.read({"调整耕作小屋": True}).ratios)

    def test_purchase_error_blocks_later_steps(self):
        self.home.config.update({"自动买种子": True, "调整耕作小屋": True})
        self.steps.buy.side_effect = WaitFailedException("未确认到账")
        with self.assertRaisesRegex(WaitFailedException, "未确认到账"):
            self.home.run()
        self.steps.buy.assert_called_once()
        self.steps.farm.assert_not_called()

    def test_refresh_only_applies_to_ordinary_pass_before_inventory(self):
        module = "src.tasks.onetime.home_daily_task."
        settings = HomeSettings.read({"家园订单": True, "提交普通订单": True, "刷新材料不足订单": True})
        events = Mock()
        events.inventory.return_value = {"revision": 1, "requests": []}
        events.scan.return_value = Mock(orders=[], skipped=0)
        with (
            patch(module + "OrderBoard.scan", events.scan),
            patch(module + "update_inventory", events.inventory),
            patch(module + "select_orders"),
        ):
            self.home._orders(settings, Mock(), set(), set(), 0)
        self.assertEqual([c[0] for c in events.mock_calls], ["scan", "inventory", "scan"])
        first, second = events.scan.call_args_list
        self.assertTrue(first.kwargs["ordinary"])
        self.assertTrue(first.kwargs["refresh_ordinary"])
        self.assertEqual(second, call())

    def test_blacklist_applies_to_daily_planning_with_ordinary_delivery_disabled(self):
        module = "src.tasks.onetime.home_daily_task."
        settings = HomeSettings.read({"家园订单": True, "订单黑名单": [1104051, 1103065]})
        with (
            patch(module + "OrderBoard") as board,
            patch(module + "update_inventory", return_value={"revision": 1, "requests": []}),
            patch(module + "select_orders"),
        ):
            self.home._orders(settings, Mock(), set(), set(), 0)
        board.assert_called_once_with(self.home, blacklist={1104051, 1103065}, refresh_blacklist=True)
        board.return_value.scan.assert_called_once_with()

    def test_order_selection_timeout_preserves_old_orders_and_continues_crafts_and_sales(self):
        from src.home.planner import OrderSelectionTimeout

        self.home.config.update(
            {
                "家园订单": True,
                "制作": True,
                "出售": True,
                "出售清单": [{"item": 350000}],
                "制作清单": [{"item": 350000, "reserve": 0}],
            }
        )
        self.home.log_info = Mock()
        old_order = {
            "id": 1,
            "item": "virtual:old",
            "quantity": 1,
            "remaining": 1,
            "owner": "home.orders",
            "kiln": False,
            "recipe": {"ingredients": [[350006, 6]], "consumer": "home.submit_orders"},
        }
        snapshot = {
            "revision": 3,
            "requests": [old_order],
            "batches": [],
            "stock": {300000: {"last_count": 30, "consumed": 0}},
        }
        terminal = Mock()
        terminal.read.return_value = snapshot
        board = Mock()
        board.scan.return_value = Mock(orders=[], skipped=0)

        def fake_inventory(_task, _terminal, _issued, scanned, **_kwargs):
            scanned.add(300000)
            return snapshot

        module = "src.tasks.onetime.home_daily_task."
        with (
            patch(module + "task_terminal", return_value=terminal),
            patch(module + "OrderBoard", return_value=board),
            patch(module + "update_inventory", side_effect=fake_inventory),
            patch(module + "select_orders", side_effect=OrderSelectionTimeout("Order selection timed out")),
            patch.object(self.home, "_crafts", wraps=self.home._crafts) as crafts,
        ):
            self.assertTrue(self.home.prepare())
        terminal.replace_virtual_request.assert_not_called()
        crafts.assert_called_once()
        # 30 softwood makes 10 planks; old order reserves 2 planks, leaving 8 for independent craft.
        terminal.add_request.assert_called_once_with(
            350000, 8, owner="home.daily/350000", sale=HomeSettings.read(self.home.config).policy, revision=3
        )
        self.sales.assert_not_called()
        self.home.log_info.assert_called_once()

        # Unrelated TimeoutError from game interaction or user cancellation still propagates.
        for error in (TimeoutError("Loop time out."), TaskDisabledException()):
            with (
                self.subTest(error=type(error)),
                patch(module + "task_terminal", return_value=terminal),
                patch(module + "OrderBoard", return_value=board),
                patch(module + "update_inventory", return_value=snapshot),
                patch.object(board, "scan", side_effect=error),
                self.assertRaises(type(error)),
            ):
                self.home.prepare()

    def test_daily_applies_incubation_options_per_account(self):
        daily = DailyTask(self.executor, self.app)
        daily.running = True
        daily.config = {"多账户独立配置": True}
        selections = []
        task = self.incubate
        task.run = lambda: selections.append(
            (task.current_user, task._sub_task_cfg("自动孵蛋"), task._include_special())
        )
        overrides = {
            ("first", "HomeIncubateTask"): {"自动孵蛋": "true", "孵化带特殊标志的蛋": "true"},
            ("second", "HomeIncubateTask"): {"自动孵蛋": True},
        }
        with patch("src.account.override_mixin.get_account_task_overrides") as lookup:
            lookup.side_effect = lambda account, name, **kwargs: overrides.get((account, name))
            for daily.current_user in ("first", "second", "third"):
                daily.incubate.run()
        self.assertEqual(selections, [("first", True, True), ("second", True, False), ("third", False, False)])
        self.assertIsNone(task._account_override_provider)
        self.assertFalse(task._include_special())

    def _daily_with_followup(self):
        daily = DailyTask(self.executor, self.app)
        daily.config = {"家园每日": False, "孵化奇波": True, "每日收菜": True, "生成汇总文件": False}
        daily.ensure_main = self.steps.ensure_main
        daily.claim_daily.run = self.steps.followup
        daily.screenshot = self.steps.screenshot
        daily.log_info = Mock()
        return daily

    def _daily_with_farm(self):
        daily = self._daily_with_followup()
        daily.config["家园每日"] = True
        self.home.config["调整耕作小屋"] = True
        self.steps.farm.side_effect = HomeReadError("Could not deposit seed 310006")
        return daily

    def test_farm_failure_resumes_orders_crafts_and_daily_only_after_reaching_main(self):
        daily = self._daily_with_farm()
        self.home.config.update({"自动买种子": True, "家园订单": True, "制作": True})
        self.home._orders = self.steps.orders
        self.home._crafts = self.steps.crafts
        daily.ui_goto = self.steps.recover
        self.steps.recover.return_value = True
        with patch("src.tasks.onetime.home_daily_task.task_terminal", return_value=Mock()):
            daily.run()
        self.assertEqual(
            [c[0] for c in self.steps.mock_calls],
            [
                "ensure_main",
                "claim",
                "buy",
                "farm",
                "screenshot",
                "recover",
                "orders",
                "crafts",
                "ensure_main",
                "hatch",
                "ensure_main",
                "followup",
            ],
        )
        self.steps.screenshot.assert_called_once_with("DailyTask_FarmHutFailed")
        self.assertEqual(self.steps.recover.call_args.args, (page_main,))
        summary = daily.daily_runner.final_summary
        self.assertEqual(summary["status"], "部分失败")
        self.assertIn("Could not deposit seed 310006", summary["failure_details"][""]["家园每日"])
        self.assertEqual(summary["per_round"][0]["failed"], ["家园每日"])
        self.assertEqual(summary["per_round"][0]["success"], ["孵化奇波", "每日收菜"])

    def test_farm_recovery_retries_only_recognized_exits_and_waits_for_main(self):
        daily = self._daily_with_farm()
        daily._logged_in = True
        self.executor.exit_event.is_set.return_value = False
        daily.is_task_disabled = Mock(return_value=False)
        daily.sleep = Mock()
        daily._handle_bond_level_up = Mock(return_value=False)
        daily._ui_route_page = lambda destination, frame: frame if isinstance(frame, Page) else None
        daily.is_loading_screen = lambda frame: isinstance(frame, str) and frame == "loading"
        daily.handle_confirm = Mock()
        daily.find_confirm_button = Mock(return_value=None)
        daily.find_panel_close_button = Mock(return_value=None)
        daily.send_key = self.steps.key
        now = 0.0
        daily.active_time = lambda: now
        unknown = np.zeros((1080, 1920, 3), np.uint8)

        def screens(*args, **kwargs):
            nonlocal now
            for frame in (
                page_home_seed_storage,
                None,
                "loading",
                unknown,
                unknown,
                page_home_seed_storage,
                page_home_seed_storage,
                page_home_farm_hut,
                page_home,
                page_menu,
                *([page_main] * 4),
            ):
                now += 0.6
                if frame is page_main:
                    self.steps.hatch.assert_not_called()
                yield frame

        daily.loop = screens
        daily.run()
        self.assertEqual([c.args[0] for c in self.steps.key.call_args_list], ["esc"] * 6)
        daily.handle_confirm.assert_not_called()
        self.steps.hatch.assert_called_once()
        self.steps.followup.assert_called_once()

    def test_failed_farm_recovery_stops_orders_and_followups(self):
        for error in (WaitFailedException("归位超时"), PageNotFoundError("未知页面"), False):
            with self.subTest(error=error):
                self.steps.reset_mock()
                daily = self._daily_with_farm()
                daily.ui_goto = Mock(side_effect=[error])
                self.home.config["家园订单"] = True
                self.home._orders = self.steps.orders
                expected = TaskDisabledException if error is False else type(error)
                with (
                    patch("src.tasks.onetime.home_daily_task.task_terminal", return_value=Mock()),
                    self.assertRaises(expected),
                ):
                    daily.run()
                self.steps.orders.assert_not_called()
                self.steps.hatch.assert_not_called()
                self.steps.followup.assert_not_called()

    def test_only_expected_farm_errors_in_one_click_daily_can_recover(self):
        daily = self._daily_with_farm()
        daily.ui_goto = Mock(return_value=True)
        with self.assertRaises(HomeReadError):
            self.home.run()
        for error in (TaskDisabledException(), ValueError("bad config"), RuntimeError("unexpected")):
            with self.subTest(error=type(error)):
                self.steps.farm.side_effect = error
                with self.assertRaises(type(error)):
                    daily.run()
        self.home.config["自动买种子"] = True
        self.steps.buy.side_effect = HomeReadError("种子购买未确认")
        with self.assertRaisesRegex(HomeReadError, "种子购买未确认"):
            daily.run()
        daily.ui_goto.assert_not_called()
        self.steps.followup.assert_not_called()

    def test_hatch_failure_records_screenshot_then_recovers_and_continues_daily(self):
        daily = self._daily_with_followup()
        self.steps.hatch.side_effect = HatchClaimFailed("孵化未确认")
        daily.run()
        self.assertEqual(
            self.steps.mock_calls,
            [
                call.ensure_main(time_out=90),
                call.hatch(),
                call.screenshot("DailyTask_HatchClaimFailed"),
                call.ensure_main(time_out=30),
                call.ensure_main(time_out=90),
                call.followup(),
            ],
        )
        summary = daily.daily_runner.final_summary
        self.assertEqual(summary["status"], "部分失败")
        self.assertEqual(summary["failure_details"][""]["孵化奇波"], "孵化未确认")
        self.assertEqual(summary["per_round"][0]["success"], ["每日收菜"])

    def test_failed_return_to_main_stops_daily(self):
        daily = self._daily_with_followup()
        self.steps.hatch.side_effect = HatchClaimFailed()
        self.steps.ensure_main.side_effect = [None, WaitFailedException("归位失败")]
        with self.assertRaisesRegex(WaitFailedException, "归位失败"):
            daily.run()
        self.steps.followup.assert_not_called()
        self.steps.buy.assert_not_called()

    def test_placement_timeout_does_not_interrupt_daily(self):
        daily = self._daily_with_followup()
        task = self.incubate
        del task.run
        task.config["自动孵蛋"] = True
        task.ui_goto = Mock(return_value=True)
        task.screenshot = Mock()
        task.log_warning = Mock()
        task.info_set = Mock()
        with patch.object(HatchIncubator, "run", side_effect=HatchPlacementFailed("孵化超时")):
            daily.run()
        task.ui_goto.assert_called_once()
        self.steps.followup.assert_called_once()
        summary = daily.daily_runner.final_summary
        self.assertEqual(summary["status"], "部分失败")
        self.assertEqual(summary["per_round"][0]["success"], ["每日收菜"])

    def test_cancellation_and_unrelated_errors_are_not_recovered_as_hatch_failures(self):
        daily = self._daily_with_followup()
        for error in (TaskDisabledException(), WaitFailedException("进入建筑超时")):
            with self.subTest(error=type(error)):
                self.steps.reset_mock()
                self.steps.hatch.side_effect = error
                with self.assertRaises(type(error)):
                    daily.run()
                self.steps.ensure_main.assert_called_once_with(time_out=90)
                self.steps.followup.assert_not_called()
        self.steps.hatch.side_effect = HatchClaimFailed()
        with self.assertRaises(HatchClaimFailed):
            self.incubate.run()


class TestHomeHarvest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # ty: ignore[invalid-argument-type]  ok-script 3.0.36 FeatureSet.__init__ 漏标 str | None
        cls.templates = FeatureSet(debug=False, coco_json=None, **config["template_matching"])
        cls.popup = _imread(SCREENSHOTS / "screenshot_20261127_225433.png")
        cls.harvest = _imread(SCREENSHOTS / "screenshot_20260920_180007.png")
        cls.home = _imread(SCREENSHOTS / "screenshot_20261127_220754.png")
        dialog = _imread(HARVEST_FIXTURES / "particle_limit_popup.png")
        cls.limit_popup = np.zeros((1440, 2560, 3), dtype=np.uint8)
        cls.limit_popup[540 : 540 + dialog.shape[0], 632 : 632 + dialog.shape[1]] = dialog
        cls.limit_over_home = cv2.resize(cls.home, (2560, 1440))
        cls.limit_over_home[540 : 540 + dialog.shape[0], 632 : 632 + dialog.shape[1]] = dialog

    def claim_frames(self, *frames, step=0.6, click_side_effect=None):
        first = next(frame for frame in frames if frame is not None)
        executor = Mock(frame=first, feature_set=self.templates, pause_start=None)
        executor.next_frame.return_value = first
        executor.method.height, executor.method.width = first.shape[:2]
        executor.device_manager.supported_ratio = 16 / 9
        task = HomeDailyTask(executor, Mock())
        elapsed = 0.0

        def replay():
            nonlocal elapsed
            for frame in frames:
                elapsed += step
                executor.frame = frame
                yield frame

        task.active_time = lambda: elapsed
        task.ui_goto = Mock(return_value=True)
        task.loop = Mock(return_value=replay())
        task.click = Mock(side_effect=click_side_effect)
        task.send_key = Mock()
        task.sleep = Mock()
        claim_home(task)
        return task

    def test_add_seeds_retries_each_entry_until_the_next_page_appears(self):
        hut = _imread(SCREENSHOTS / "home_seed_manage.png")
        storage = _imread(SCREENSHOTS / "home_seed_storage.png")
        # 模拟首击被吞后入口悬停放大，验证路由在两个层级都可继续重试。
        hovered_home = self.home.copy()
        farm_patch = self.home[917:1007, 1245:1335]
        farm_scaled = cv2.resize(farm_patch, (round(90 * 1.1), round(90 * 1.1)), interpolation=cv2.INTER_LINEAR)
        fx, fy = (farm_scaled.shape[1] - 90) // 2, (farm_scaled.shape[0] - 90) // 2
        hovered_home[917:1007, 1245:1335] = farm_scaled[fy : fy + 90, fx : fx + 90]

        hovered_hut = hut.copy()
        seed_patch = hut[906:1016, 1527:1637]
        seed_scaled = cv2.resize(seed_patch, (round(110 * 1.1), round(110 * 1.1)), interpolation=cv2.INTER_LINEAR)
        sx, sy = (seed_scaled.shape[1] - 110) // 2, (seed_scaled.shape[0] - 110) // 2
        hovered_hut[906:1016, 1527:1637] = seed_scaled[sy : sy + 110, sx : sx + 110]

        executor = Mock(feature_set=self.templates, pause_start=None)
        executor.method.height, executor.method.width = self.home.shape[:2]
        executor.device_manager.supported_ratio = 16 / 9
        executor.exit_event.is_set.return_value = False
        executor.frame = self.home
        # 帧 1 为 ui_ensure 快速检查，随后进入 ui_goto 经悬停重试两跳到达种子仓库。
        frames = iter([self.home, self.home, hovered_home, hut, hovered_hut] + [storage] * 9)

        def next_frame():
            executor.frame = next(frames)
            return executor.frame

        executor.next_frame.side_effect = next_frame
        task = HomeDailyTask(executor, Mock())
        self.assertIsNone(task.find_one(FeatureList.home_farm_hut, frame=hovered_home))
        self.assertIsNone(task.find_one(FeatureList.home_seed_manage, frame=hovered_hut))
        actions = Mock()
        task.click = actions.click
        task.sleep = actions.sleep
        task.active_time = lambda: executor.next_frame.call_count * 0.6
        FarmHut(task).add_all()
        farm_box = task.box_of_screen(0.6615, 0.8704, 0.6823, 0.9074)
        seed_box = task.box_of_screen(0.8125, 0.8704, 0.8354, 0.9074)
        nav_clicks = [c.args[0] for c in task.click.call_args_list[:4]]
        add_clicks = task.click.call_args_list[4:]
        self.assertEqual(
            [(b.x, b.y, b.width, b.height) for b in nav_clicks],
            [(farm_box.x, farm_box.y, farm_box.width, farm_box.height)] * 2
            + [(seed_box.x, seed_box.y, seed_box.width, seed_box.height)] * 2,
        )
        self.assertGreater(len(add_clicks), 1)
        self.assertTrue(all(c == call(0.884, 0.896, after_sleep=0.6) for c in add_clicks))

    def test_seed_storage_keeps_retrying_while_space_and_backpack_seeds_are_visible(self):
        from src.image.seed_shop import storage_state

        storage = _imread(SCREENSHOTS / "home_seed_storage.png")
        partial = storage.copy()
        partial[661:688, 1310:1384] = 235
        empty = partial.copy()
        empty[1004:1030, 299:413] = 235
        empty[928:1008, 1656:1736] = 155
        for size in ((1920, 1080), (1280, 720), (2560, 1440)):
            self.assertEqual(storage_state(cv2.resize(storage, size)), (True, True, True))
            self.assertEqual(storage_state(cv2.resize(partial, size)), (True, False, True))
            self.assertEqual(storage_state(cv2.resize(empty, size)), (False, False, False))
        task = Mock()
        task.is_loading_screen.return_value = False
        task.loop.return_value = [partial] * 9 + [None, empty, empty, partial]
        task.active_time.side_effect = range(0, 30, 2)
        FarmHut(task).add_all()
        self.assertEqual(task.click.call_count, 9)

    def test_seed_storage_returns_through_farm_hut(self):
        self.addCleanup(Page.clear_connection)
        Page.init_connection(page_main)
        self.assertIs(page_home_seed_storage.parent, page_home_farm_hut)
        self.assertIs(page_home_farm_hut.parent, page_home)
        self.assertIs(page_home_buildings.parent, page_home)
        self.assertIs(page_home_order.parent, page_home)
        self.assertIs(page_home_shiny_treasure.parent, page_home)

        Page.init_connection(page_home_seed_storage)
        self.assertIs(page_home.parent, page_home_farm_hut)
        self.assertIs(page_home_farm_hut.parent, page_home_seed_storage)

        Page.init_connection(page_home_buildings)
        self.assertIs(page_home.parent, page_home_buildings)

        Page.init_connection(page_home_shiny_treasure)
        self.assertIs(page_home.parent, page_home_shiny_treasure)

    def test_claim_retries_escape_before_opening_home(self):
        grid = _imread(SCREENSHOTS / "home_buildings_idle.png")
        task = self.claim_frames(grid, grid, self.home)
        self.assertEqual(task.send_key.call_args_list, [call("esc", after_sleep=0.6)] * 2)
        task.ui_goto.assert_called_once_with(page_home, interval=1.5)
        self.claim_frames(self.home).send_key.assert_not_called()

    def test_claim_home_ignores_main_and_world_screens_instead_of_closing_building_detail(self):
        main = _imread(SCREENSHOTS / "screenshot_20260918_224930.png")
        detail = _imread(SCREENSHOTS / "home_recipes_cooking_shop_all_recipes_0.png")
        spoofed_main = main.copy()
        spoofed_main[702:768, 450:506] = detail[702:768, 450:506]
        world = _imread(Path(__file__).resolve().parent / "fixtures" / "jenga" / "high_sunlit_monkey.png")
        for name, first in (("spoofed_main", spoofed_main), ("world_3d", world)):
            with self.subTest(name=name):
                executor = Mock(frame=first, feature_set=self.templates, pause_start=None)
                executor.next_frame.return_value = first
                executor.method.height, executor.method.width = first.shape[:2]
                executor.device_manager.supported_ratio = 16 / 9
                task = HomeDailyTask(executor, Mock())
                elapsed = 0.0

                def replay(frames=(self.home, self.home, self.home)):
                    nonlocal elapsed
                    for frame in frames:
                        elapsed += 0.6
                        executor.frame = frame
                        yield frame

                task.active_time = lambda: elapsed
                task.ui_goto = Mock(return_value=True)
                task.loop = Mock(side_effect=lambda *args, **kwargs: replay())
                task.click = Mock()
                task.send_key = Mock()
                task.sleep = Mock()
                claim_home(task)
                task.send_key.assert_not_called()
                task.ui_goto.assert_called_once_with(page_home, interval=1.5)

    def test_claim_home_closes_real_building_detail_before_opening_home(self):
        detail = _imread(SCREENSHOTS / "home_recipes_cooking_shop_all_recipes_0.png")
        grid = _imread(SCREENSHOTS / "home_buildings_idle.png")
        executor = Mock(frame=detail, feature_set=self.templates, pause_start=None)
        executor.next_frame.return_value = detail
        executor.method.height, executor.method.width = detail.shape[:2]
        executor.device_manager.supported_ratio = 16 / 9
        task = HomeDailyTask(executor, Mock())
        elapsed = 0.0

        def make_iter(seq):
            def _gen():
                nonlocal elapsed
                for frame in seq:
                    elapsed += 0.6
                    executor.frame = frame
                    yield frame

            return _gen()

        loops = iter([(detail, grid), (grid, self.home), (self.home, self.home, self.home)])
        task.active_time = lambda: elapsed
        task.ui_goto = Mock(return_value=True)
        task.loop = Mock(side_effect=lambda *args, **kwargs: make_iter(next(loops)))
        task.click = Mock()
        task.send_key = Mock()
        task.sleep = Mock()
        claim_home(task)
        self.assertEqual(task.send_key.call_args_list, [call("esc", after_sleep=0.6)] * 2)
        task.ui_goto.assert_called_once_with(page_home, interval=1.5)

    def test_levelup_closes_across_medal_colors(self):
        medal = self.popup[MEDAL]
        gray = cv2.cvtColor(medal, cv2.COLOR_BGR2GRAY)[:, :, None]
        # A metallic highlight can wash out the embossed detail on the badge.
        glare = np.clip(gray * 0.55 + 206, 0, 255)
        for name, recolored in (
            ("original", medal),
            ("silver", gray * (0.92, 0.94, 0.96)),
            ("gold", gray * (0.3, 0.7, 1.0)),
            ("silver glare", glare * (0.96, 0.97, 1.0)),
            ("gold glare", glare * (0.3, 0.74, 0.97)),
            ("blue", gray * (1, 0, 0)),
            ("reversed highlights", 255 - medal),
        ):
            with self.subTest(color=name):
                frame = self.popup.copy()
                frame[MEDAL] = recolored
                task = self.claim_frames(frame)
                task.click.assert_called_once()
                self.assertEqual(task.click.call_args.args[0].center(), task.safe_box.center())

    def test_ribbon_recognition_scales_with_the_window(self):
        frame = self.popup.copy()
        frame[MEDAL] = 240
        ribbon = np.s_[274:354, 528:1392]
        frame[ribbon] = 255 - frame[ribbon]
        for size in ((1920, 1080), (2560, 1440), (3840, 2160)):
            with self.subTest(size=size):
                task = self.claim_frames(cv2.resize(frame, size))
                task.click.assert_called_once_with(task.safe_box)

    def test_harvest_medal_without_a_close_button_does_not_dismiss(self):
        frame = self.harvest.copy()
        cross = self.templates.get_box_by_name(frame, FeatureList.home_claim_cross)
        frame[cross.y : cross.y + cross.height, cross.x : cross.x + cross.width] = 0
        self.claim_frames(frame).click.assert_not_called()

    def test_harvest_result_still_uses_its_close_button(self):
        task = self.claim_frames(self.harvest)
        task.click.assert_called_once()
        self.assertEqual(task.click.call_args.args[0].name, FeatureList.home_claim_cross)

    def test_levelup_already_open_over_harvest_at_start(self):
        frame = self.popup.copy()
        cross = self.templates.get_box_by_name(frame, FeatureList.home_claim_cross)
        region = np.s_[cross.y : cross.y + cross.height, cross.x : cross.x + cross.width]
        frame[region] = self.harvest[region]
        task = self.claim_frames(frame, self.harvest)
        task.ui_goto.assert_not_called()
        dismiss, close = [call.args[0] for call in task.click.call_args_list]
        self.assertEqual(dismiss, task.safe_box)
        self.assertEqual(close.name, FeatureList.home_claim_cross)

    def test_levelup_after_a_harvest_transition(self):
        transition = np.zeros_like(self.home)
        # Brief glimpses of home during the transition and after dismissing the
        # level-up must not release the next claim before the harvest result.
        task = self.claim_frames(
            self.home, transition, transition, transition, self.home, self.popup, self.home, self.harvest
        )
        claim, dismiss, close = [call.args[0] for call in task.click.call_args_list]
        self.assertEqual(claim.name, FeatureList.home_building_claim)
        self.assertEqual(dismiss, task.safe_box)
        self.assertEqual(close.name, FeatureList.home_claim_cross)

    def test_idle_home_finishes_without_waiting_for_a_levelup(self):
        idle_home = self.home.copy()
        for name in (FeatureList.home_building_claim, FeatureList.home_ranch_claim):
            box = self.templates.get_box_by_name(idle_home, name)
            idle_home[box.y : box.y + box.height, box.x : box.x + box.width] = 0
        # The last frame would trigger a claim if the idle home had not finished.
        task = self.claim_frames(idle_home, idle_home, idle_home, self.home)
        task.click.assert_not_called()

    def test_each_claim_spot_is_claimed_at_most_once_even_when_badges_persist(self):
        # Both badges remain visible in self.home after each harvest, and the trailing
        # harvest frame verifies claim() returned on idle instead of looping further.
        task = self.claim_frames(
            self.home,
            self.harvest,
            self.home,
            self.harvest,
            self.home,
            self.home,
            self.home,
            self.harvest,
        )
        clicked = [call.args[0].name for call in task.click.call_args_list]
        self.assertEqual(
            clicked,
            [
                FeatureList.home_building_claim,
                FeatureList.home_claim_cross,
                FeatureList.home_ranch_claim,
                FeatureList.home_claim_cross,
            ],
        )

    def test_pending_claim_waits_for_harvest_before_claiming_other_spot(self):
        # Both badges remain visible for 2.4 s after each click. The first wait
        # must block the ranch click, and the second must block the idle exit.
        task = self.claim_frames(
            *([self.home] * 5),
            self.harvest,
            *([self.home] * 5),
            self.harvest,
            self.home,
            self.home,
            self.home,
        )
        clicked = [call.args[0].name for call in task.click.call_args_list]
        self.assertEqual(
            clicked,
            [
                *[FeatureList.home_building_claim] * 3,
                FeatureList.home_claim_cross,
                *[FeatureList.home_ranch_claim] * 3,
                FeatureList.home_claim_cross,
            ],
        )

    def test_unresponsive_claim_spot_is_retried_before_the_next(self):
        # Only a sustained lack of response should allow the next claim.
        task = self.claim_frames(
            *([self.home] * 11),
            self.harvest,
            self.home,
            self.home,
            self.home,
            self.harvest,
        )
        clicked = [call.args[0].name for call in task.click.call_args_list]
        self.assertEqual(
            clicked,
            [
                *[FeatureList.home_building_claim] * 5,
                FeatureList.home_ranch_claim,
                FeatureList.home_claim_cross,
            ],
        )

    def test_single_claim_spot_ignores_persisting_badge_and_finishes(self):
        ranch_only = self.home.copy()
        building = self.templates.get_box_by_name(ranch_only, FeatureList.home_building_claim)
        ranch_only[building.y : building.y + building.height, building.x : building.x + building.width] = 0
        task = self.claim_frames(
            ranch_only,
            self.harvest,
            ranch_only,
            ranch_only,
            ranch_only,
            self.harvest,
        )
        clicked = [call.args[0].name for call in task.click.call_args_list]
        self.assertEqual(
            clicked,
            [
                FeatureList.home_ranch_claim,
                FeatureList.home_claim_cross,
            ],
        )

    def test_particle_limit_popup_confirms_across_resolutions_and_continues(self):
        for size in ((1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)):
            with self.subTest(size=size):

                def resize(img):
                    interp = cv2.INTER_AREA if size[0] < img.shape[1] else cv2.INTER_LINEAR
                    return cv2.resize(img, size, interpolation=interp)

                home = resize(self.home)
                harvest = resize(self.harvest)
                limit = resize(self.limit_popup)
                over_home = resize(self.limit_over_home)
                blank = np.zeros_like(home)
                task = self.claim_frames(
                    home,
                    None,
                    blank,
                    over_home,
                    limit,
                    harvest,
                    home,
                    harvest,
                    home,
                    home,
                    home,
                    harvest,
                )
                clicked = [call.args[0].name for call in task.click.call_args_list]
                self.assertEqual(
                    clicked,
                    [
                        FeatureList.home_building_claim,
                        FeatureList.confirm_button_2,
                        FeatureList.confirm_button_2,
                        FeatureList.home_claim_cross,
                        FeatureList.home_ranch_claim,
                        FeatureList.home_claim_cross,
                    ],
                )

    def test_particle_limit_confirm_throttles_and_retries_swallowed_clicks(self):
        home = cv2.resize(self.home, (2560, 1440))
        harvest = cv2.resize(self.harvest, (2560, 1440))
        # 每帧间隔 0.2s：首帧点击后在 0.5s 冷却内不连点，第 4 帧（+0.6s）重试。
        task = self.claim_frames(
            home,
            self.limit_popup,
            self.limit_popup,
            self.limit_popup,
            self.limit_popup,
            harvest,
            step=0.2,
        )
        clicked = [call.args[0].name for call in task.click.call_args_list]
        self.assertEqual(
            clicked,
            [
                FeatureList.home_building_claim,
                FeatureList.confirm_button_2,
                FeatureList.confirm_button_2,
                FeatureList.home_claim_cross,
            ],
        )

    def test_particle_limit_confirmed_does_not_reclick_pending_during_delay_or_empty_result(self):
        home = cv2.resize(self.home, (2560, 1440))
        harvest = cv2.resize(self.harvest, (2560, 1440))
        popup = cv2.resize(self.popup, (2560, 1440))
        # 确认后短暂回到家园、先出升级弹窗再出收获结果：不能重复点击建筑收获。
        delayed = self.claim_frames(
            home,
            self.limit_popup,
            home,
            home,
            home,
            popup,
            harvest,
            home,
            harvest,
            home,
            home,
            home,
        )
        self.assertEqual(
            [c.args[0] if c.args[0] == delayed.safe_box else c.args[0].name for c in delayed.click.call_args_list],
            [
                FeatureList.home_building_claim,
                FeatureList.confirm_button_2,
                delayed.safe_box,
                FeatureList.home_claim_cross,
                FeatureList.home_ranch_claim,
                FeatureList.home_claim_cross,
            ],
        )

        # 确认后若未弹出收获页且徽标仍在：等待结果超时后改领牧场，不能反复点开上限弹窗。
        no_result = self.claim_frames(
            home,
            self.limit_popup,
            *([home] * 11),
            harvest,
            home,
            home,
            home,
        )
        self.assertEqual(
            [c.args[0].name for c in no_result.click.call_args_list],
            [
                FeatureList.home_building_claim,
                FeatureList.confirm_button_2,
                FeatureList.home_ranch_claim,
                FeatureList.home_claim_cross,
            ],
        )

    def test_rejected_limit_confirm_keeps_retrying_without_marking_confirmed(self):
        home = cv2.resize(self.home, (2560, 1440))
        harvest = cv2.resize(self.harvest, (2560, 1440))
        # 确认点击被输入后端拒绝后若弹窗消失回到家园，仍应允许重试建筑收获。
        task = self.claim_frames(
            home,
            self.limit_popup,
            home,
            home,
            home,
            self.limit_popup,
            harvest,
            click_side_effect=[True, False, True, True, True],
        )
        self.assertEqual(
            [c.args[0].name for c in task.click.call_args_list],
            [
                FeatureList.home_building_claim,
                FeatureList.confirm_button_2,
                FeatureList.home_building_claim,
                FeatureList.confirm_button_2,
                FeatureList.home_claim_cross,
            ],
        )

    def test_slow_limit_confirm_followed_by_ranch_and_levelup_within_loop_timeout(self):
        home = cv2.resize(self.home, (2560, 1440))
        harvest = cv2.resize(self.harvest, (2560, 1440))
        popup = cv2.resize(self.popup, (2560, 1440))
        # 复现 #417：微粒上限确认重试 + 无收获页等待 + 牧场领奖 + 升级弹窗跨过旧 20s 上限。
        timeline = iter(
            [
                (0.0, home),
                (1.4, home),
                (5.5, self.limit_popup),
                (9.1, self.limit_popup),
                (10.0, home),
                (15.1, home),
                (18.0, harvest),
                (21.5, popup),
                (24.5, home),
                (26.0, home),
            ]
        )
        executor = Mock(frame=home, feature_set=self.templates, pause_start=None)
        executor.method.height, executor.method.width = home.shape[:2]
        executor.device_manager.supported_ratio = 16 / 9
        executor.exit_event.is_set.return_value = False
        task = HomeDailyTask(executor, Mock())
        elapsed = 0.0

        def next_frame():
            nonlocal elapsed
            elapsed, frame = next(timeline)
            executor.frame = frame
            return frame

        executor.next_frame.side_effect = next_frame
        task.active_time = lambda: elapsed
        task.ui_goto = Mock(return_value=True)
        task.click = Mock(return_value=True)
        task.sleep = Mock()
        claim_home(task)
        self.assertEqual(
            [c.args[0] if c.args[0] == task.safe_box else c.args[0].name for c in task.click.call_args_list],
            [
                FeatureList.home_building_claim,
                FeatureList.confirm_button_2,
                FeatureList.confirm_button_2,
                FeatureList.home_ranch_claim,
                FeatureList.home_claim_cross,
                task.safe_box,
            ],
        )

    def test_stuck_particle_limit_popup_propagates_timeout(self):
        executor = Mock(frame=self.limit_popup, feature_set=self.templates, pause_start=None)
        executor.next_frame.return_value = self.limit_popup
        executor.method.height, executor.method.width = self.limit_popup.shape[:2]
        executor.device_manager.supported_ratio = 16 / 9
        executor.exit_event.is_set.return_value = False
        task = HomeDailyTask(executor, Mock())
        elapsed = 0.0

        def next_frame():
            nonlocal elapsed
            elapsed += 5.0
            executor.frame = self.limit_popup
            return self.limit_popup

        executor.next_frame.side_effect = next_frame
        task.active_time = lambda: elapsed
        task.ui_goto = Mock(return_value=True)
        task.click = Mock(return_value=True)
        task.sleep = Mock()
        with self.assertRaises(TimeoutError):
            claim_home(task)
        self.assertGreater(task.click.call_count, 1)
        self.assertTrue(all(c.args[0].name == FeatureList.confirm_button_2 for c in task.click.call_args_list))
