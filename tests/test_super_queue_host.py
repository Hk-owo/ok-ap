import json
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

from ok import TaskDisabledException, og
from ok.core.start_controller import StartController
from ok.ui.qt.kit.theme import Theme, theme
from PySide6.QtCore import QEvent, QPoint, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

from src.account import store as accounts
from src.config import config
from src.core.base_game_task import BaseGameTask
from src.data.home_orders import FOOD_PRIORITIES, ITEM_RECIPES
from src.gui.account_config_tab import AccountConfigTab
from src.gui.super_queue_tab import MemberDialog, SuperQueueTab
from src.home.orders.board import BoardScan
from src.home.planner import Order
from src.home.terminal import Rule, TerminalStore
from src.route.default_scheduler import DefaultScheduler, PointResult
from src.route.navigation import RoutePathBlocked
from src.super_queue.model import PRODUCTION, Member, Plan, Schedule
from src.super_queue.scheduler import Defer, Done, Entry, Scheduler, State, Yield
from src.super_queue.store import RuntimeStore, legacy_plans, load_plan, save_plan
from src.tasks.account_session import home_session, switching_accounts
from src.tasks.daily.daily_task_runner import DailyTaskRunner
from src.tasks.onetime.daily_task import DailyTask
from src.tasks.onetime.home_daily_task import HomeDailyTask
from src.tasks.onetime.home_incubate_task import HomeIncubateTask
from src.tasks.onetime.home_inventory_task import HomeProductionTask
from src.tasks.onetime.seed_shop_task import SeedShopTask
from src.tasks.onetime.super_queue_task import SuperQueueTask
from src.tasks.queue_members import InvalidMember, MemberSession, ReviewRequired, registered

ITEM = next(iter(ITEM_RECIPES))


class Sample(BaseGameTask):
    def __init__(self, executor, app):
        super().__init__(executor, app)
        self.name = "sample"
        self.config = {"count": 2}
        self.default_config = {"count": 1}
        self.ensure_main = Mock()
        self.run = Mock()


class QueueFixture(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.runtime = RuntimeStore(self.root / "runtime.json")
        self.home = TerminalStore(self.root / "home.json")
        self.enterContext(patch.object(accounts, "_STORE_PATH", str(self.root / "accounts.json")))
        self.enterContext(patch.object(accounts, "_LEGACY_STORE_PATH", str(self.root / "legacy.json")))
        self.enterContext(patch.object(accounts, "_CACHE_MTIME", accounts._UNSET))
        self.enterContext(patch.object(accounts, "_CACHE_DATA", accounts._new_store()))
        self.enterContext(patch("src.tasks.onetime.super_queue_task.terminal_store", self.home))
        self.enterContext(patch("src.gui.super_queue_tab.terminal_store", self.home))
        self.executor = Mock(current_task=None, current_job=None, exclusive_owner=None, paused=False, pause_start=None)
        self.executor.device_manager.config = {"preferred": "pc"}
        self.executor.trigger_tasks = []
        self.app = SimpleNamespace(tr=str)
        self.host: Any = SuperQueueTask(self.executor, self.app)
        self.host.runtime = self.runtime
        self.host.sleep = Mock()
        self.host.ensure_main = Mock()
        self.child: Any = Sample(self.executor, self.app)
        self.production = HomeProductionTask(self.executor, self.app)
        self.executor.onetime_tasks = [self.host, self.child, self.production]
        self.executor.get_task_by_class.side_effect = {type(t): t for t in self.executor.onetime_tasks}.__getitem__
        self.member = Member("task", next(iter(registered(self.executor))), options={"count": 4})


class HostCase(QueueFixture):
    def test_standalone_switch_uses_the_same_ledger_and_recovery_lock(self):
        daily = DailyTask(self.executor, self.app)
        daily.config = {**daily.default_config, "多账户模式": True, "账号列表": "a\na", "生成汇总文件": False}
        daily.login_flow = Mock(return_value=True)
        daily.ensure_main = Mock()
        daily.home_daily.run = Mock()
        daily.screenshot = Mock()
        with (
            patch("src.tasks.account_session.RuntimeStore", return_value=self.runtime),
            patch("src.tasks.account_session.terminal_store", self.home),
        ):
            with self.home.edit() as state:
                state.request(ITEM, 1)
            with self.assertRaises(RuntimeError):
                daily.run()
            daily.login_flow.assert_not_called()
            with self.home.edit() as state:
                state.cancel_pending()
            with self.runtime.claim(), self.assertRaises(BlockingIOError), switching_accounts(daily, None):
                self.fail("the executor is busy")
            daily.run()
            daily.login_flow.assert_called_once_with("a")
            daily.home_daily.run.assert_called_once()
            self.assertEqual(daily.current_account_id, "")
            self.assertTrue(self.home.read().account_review)
            with self.home.edit(allow_review=True) as ledger:
                ledger.rebind("")
            self.assertFalse(self.home.read().account_review)
            self.assertTrue(self.home.read().stale)

    def test_selection_checks_both_the_list_and_the_collapsed_account_field(self):
        task = DailyTask(self.executor, self.app)
        task.find_one = Mock(return_value="switch")
        task.wait_feature = Mock(return_value="login")
        task.box_of_screen = Mock()
        task.click_at_box = Mock()
        task.wait_ocr = Mock(side_effect=[["a", "b"], ["a"], [], ["a"], ["selected"]])
        self.assertFalse(task.login_flow("a.b"))
        pattern = task.wait_ocr.call_args.kwargs["match"]
        self.assertIsNone(pattern.search("axb"))
        self.assertIsNone(pattern.search("a.b2"))
        self.assertFalse(task.login_flow("a.b"))
        self.assertNotIn("login", [args.args[0] for args in task.click_at_box.call_args_list])
        self.assertTrue(task.login_flow("13800001111"))
        self.assertTrue(task.wait_ocr.call_args.kwargs["match"].fullmatch("138****1111"))
        task.click_at_box.assert_called_with("login")

    def test_rescan_that_covers_board_demand_preserves_fresh_snapshot(self):
        card = Order(ITEM, 1)
        with self.home.edit() as ledger:
            ledger.snapshot({})
            ledger.order({ITEM: 1}, kiln=False, followup=[card])
            ledger.stale = True
        self.host._load(Plan())
        with (
            patch("src.home.scheduler.claim_home"),
            patch("src.home.scheduler.HomeInventory.scan", return_value={ITEM: 1}),
        ):
            self.host._run_member(self.host.queue.acquire(PRODUCTION.id, time.time()))
        state = self.home.read()
        self.assertFalse(state.stale)
        self.assertFalse(state.pending)
        self.assertEqual(state.delivery_orders, [card])
        self.assertEqual(self.host.queue.state.history[PRODUCTION.id].blocked_until, 0)

    def test_unowned_nonempty_ledger_never_changes_owner_on_launch(self):
        for content in ("stock", "pending", "equipment", "rules", "receipt"):
            with self.subTest(content=content):
                self.home.path.unlink(missing_ok=True)
                with self.home.edit() as state:
                    if content == "stock":
                        state.snapshot({ITEM: 1})
                    elif content == "pending":
                        state.request(ITEM, 1)
                    elif content == "equipment":
                        state.request_equipment(50016, 1)
                    elif content == "rules":
                        state.rules[ITEM] = Rule(1, 1)
                    else:
                        state.receipts["owner"] = "old-operation"
                before = self.home.path.read_bytes()
                with self.assertRaises(ReviewRequired):
                    self.host._load(Plan(account="other"))
                self.assertEqual(self.home.path.read_bytes(), before)
                self.assertIsNone(self.runtime.latest())

    def test_registering_local_label_cannot_merge_conflicting_ledger_owners(self):
        uid = accounts.resolve_account_id("first", create_if_missing=True)
        with self.home.edit() as ledger:
            ledger.account = "first"
            ledger.rules[ITEM] = Rule(1, 2)
            ledger.saved_rules[uid] = {ITEM: Rule(3, 4)}
        before = self.home.path.read_bytes()
        with self.assertRaises(ReviewRequired):
            self.host._load(Plan(account="first"))
        self.assertEqual(self.home.path.read_bytes(), before)
        with self.home.edit() as ledger:
            ledger.saved_rules.clear()
        self.host._load(Plan(account="first"))
        self.assertEqual(self.home.read().account, uid)
        self.assertEqual(self.home.read().rules, {ITEM: Rule(1, 2)})

    def test_nested_account_config_is_scoped_to_executor_and_row(self):
        uid = accounts.resolve_account_id("first", create_if_missing=True)
        accounts.set_account_task_overrides(uid, "HomeDailyTask", {"自动孵蛋": True, "自动买种子": False})
        accounts.set_account_task_overrides(uid, "HomeIncubateTask", {"孵化带特殊标志的蛋": False})
        accounts.set_account_task_overrides(uid, "SeedShopTask", {"红茄种子": False, "派派种子": True})
        home = HomeDailyTask(self.executor, self.app)
        incubator = HomeIncubateTask(self.executor, self.app)
        shop = SeedShopTask(self.executor, self.app)
        self.executor.onetime_tasks.extend([home, incubator, shop])
        original = home.config = dict(home.default_config)
        incubator.config = {"孵化带特殊标志的蛋": True}
        shop.config = {"红茄种子": True}
        home.ensure_main = Mock()
        home.ui_ensure = Mock(return_value=True)
        seen = []
        outside = []

        def incubate():
            seen.append((incubator.current_account_id, incubator._include_special()))
            viewer = Thread(
                target=lambda: outside.append((home.config, incubator.current_account_id, incubator._include_special()))
            )
            viewer.start()
            viewer.join()
            accounts.set_account_task_overrides(uid, "SeedShopTask", {"红茄种子": True})

        incubator.run = incubate
        shop.run = lambda: seen.append((shop.current_account_id, shop._requested()))
        m = Member("task", "src.tasks.onetime.home_daily_task.HomeDailyTask", options={"自动买种子": True})
        self.host._load(Plan((m,), account="first", production=False))
        self.assertEqual(self.home.read().account, uid)
        with patch("src.tasks.onetime.home_daily_task.claim_home"):
            self.host._run_member(self.host.queue.acquire(m.id, time.time()))
        self.assertEqual(seen, [(uid, False), (uid, ["派派种子"])])
        self.assertEqual(outside, [(original, "", True)])
        self.assertIs(home.config, original)
        self.assertEqual(shop._requested(), ["红茄种子"])
        self.assertEqual(shop.current_account_id, "")

    def test_multi_account_rounds_are_detached_and_fail_closed(self):
        daily = DailyTask(self.executor, self.app)
        self.executor.onetime_tasks.append(daily)
        original = daily.config = {**daily.default_config, "账号列表": "a\nb\nc", "生成汇总文件": False}
        for name, enabled in (("plan", False), ("a", False), ("b", True), ("c", True)):
            accounts.set_account_task_overrides(
                name, "DailyTask", {"家园每日": enabled, "每日收菜": False, "多账户模式": False}
            )
        with self.home.edit() as ledger:
            ledger.account = accounts.account_key("plan")
            ledger.snapshot({ITEM: 9})
        daily.ensure_main = Mock()
        daily.screenshot = Mock()
        daily.login_flow = Mock(side_effect=[True, True, False])
        seen = []
        daily.home_daily.run = lambda: seen.append((daily.current_user, "home"))
        daily.claim_daily.run = lambda: seen.append((daily.current_user, "claim"))
        member = Member(
            "task",
            "src.tasks.onetime.daily_task.DailyTask",
            options={"多账户模式": True, "多账户独立配置": True, "每日收菜": True},
        )
        plan = Plan((member,), account="plan")
        self.host._load(plan)
        with self.assertRaisesRegex(RuntimeError, "未能确认切换账号"):
            ctx = MemberSession(self.host, self.host.queue, self.host.queue.acquire(member.id, time.time()))
            ctx.task()
        self.assertEqual(seen, [("a", "claim"), ("b", "home"), ("b", "claim")])
        self.assertIs(daily.config, original)
        self.assertEqual((daily.current_user, daily.current_account_id), ("", ""))
        self.assertTrue(self.home.read().account_review)
        self.assertTrue(self.home.read().stale)
        self.assertTrue(self.runtime.hold.exists())
        with self.assertRaises(ReviewRequired):
            self.host._load(plan)
        with self.assertRaises(RuntimeError), home_session(daily, self.home):
            self.fail("must not enter the game")
        with self.assertRaises(ValueError), self.home.edit():
            self.fail("must not write while awaiting confirmation")

    def test_materials_backoff_rescans_once_and_sees_acquired_items(self):
        with self.home.edit() as ledger:
            ledger.snapshot({})
            ledger.request(350000, 1)
        self.host._load(Plan())
        queue = self.host.queue
        with (
            patch("src.home.scheduler.claim_home"),
            patch("src.home.scheduler.HomeInventory.scan", return_value={350000: 1}) as scan,
        ):
            self.host._run_member(queue.acquire(PRODUCTION.id, time.time()))
            scan.assert_not_called()
            due = queue.state.history[PRODUCTION.id].blocked_until
            self.assertIsNone(queue.select(due - 0.1, production=True))
            self.assertEqual(queue.select(due, production=True), PRODUCTION.id)
            self.host._run_member(queue.acquire(PRODUCTION.id, due))
            scan.assert_called_once_with()
        self.assertFalse(self.home.read().pending)
        self.assertFalse(self.home.read().stale)

    def test_blocked_route_never_replays_unconfirmed_point_action(self):
        member = Member("route", "demo")
        self.host._load(Plan((member,), production=False))
        actions = []

        class Demo(DefaultScheduler):
            def begin_subroute(self, subroute, lap=1):
                pass

            def go_to_point(self, index, **kwargs):
                if index == 1:
                    raise RoutePathBlocked("blocked")

            def on_point(self, index, lap):
                actions.append(index)
                return PointResult.NEXT

        self.host.run_route = lambda route: Demo(self.host, route).run()
        q = self.host.queue
        with patch("src.tasks.onetime.super_queue_task.route_store") as store:
            store.load.return_value = SimpleNamespace(directory=self.root, runnable=True, points=[1, 2])
            self.host._run_member(q.acquire(member.id, time.time()))
        self.assertEqual(actions, [0])
        self.assertEqual(q.state.runs[member.id].phase, "review")
        self.assertIsNone(q.select(time.time() + 300))
        saved = self.runtime.read()
        assert saved is not None
        self.assertTrue(saved.unconfirmed)

    def test_hidden_entries_and_unarmed_launch(self):
        names = [n for _, n in config["onetime_tasks"]]
        self.assertEqual(names[8:10], ["SuperQueueTask", "HomeProductionTask"])
        self.assertFalse({"RunRouteTask", "RunPatrolTask"}.intersection(names))
        self.assertEqual(list(registered(self.executor).values()), [self.child])
        for task in (self.host, self.production):
            with self.assertRaises(ValueError):
                task.run()
        self.host.ensure_main.assert_not_called()

    def test_task_config_isolated_and_failure_requires_review(self):
        host = self.host
        original = self.child.config

        def work():
            self.assertEqual(self.child.config, {"count": 4})
            self.child.config["count"] = 99
            raise RuntimeError("no receipt")

        self.child.run.side_effect = work
        host._load(Plan((self.member,)))
        run = host.queue.acquire(self.member.id, time.time())
        host._run_member(run)
        self.assertIs(original, self.child.config)
        self.assertEqual(original, {"count": 2})
        self.assertNotIn("queue_context", vars(self.child))
        self.child.ensure_main.assert_called_once()
        self.assertEqual(run.phase, "review")
        host.queue.resolve(self.member.id, time.time())
        self.assertIsNone(host.queue.select(time.time()))
        host.queue.resolve(self.member.id, time.time(), discard=True)
        self.assertFalse(host.queue.state.runs)

    def test_unconfirmed_task_stops_duplicate_rows_and_blocks_other_plans(self):
        other = Member("task", self.member.target)
        self.host.pending_plan = Plan((self.member, other), production=False)
        self.child.run.side_effect = RuntimeError("no receipt")
        self.host.sleep.side_effect = [None, TaskDisabledException()]
        with self.assertRaises(ReviewRequired):
            self.host.run()
        self.child.run.assert_called_once()
        saved = self.runtime.read()
        assert saved
        self.assertEqual(saved.intent, "review")
        self.assertTrue(saved.unconfirmed)
        with self.assertRaises(RuntimeError):
            Scheduler(saved).acquire(other.id, time.time())
        for trial in (False, True):
            self.host.trial = trial
            with self.assertRaises(ReviewRequired):
                self.host._load(Plan((other,), production=False))

    def test_stale_stock_must_be_rescanned_before_board_delivery(self):
        with self.home.edit() as state:
            state.snapshot({353016: 35})
            state.order({353016: 35}, kiln=False, followup=[Order(353016, 35)])
            state.stale = True
        self.host._load(Plan())
        with (
            patch("src.tasks.onetime.super_queue_task.OrderBoard") as board,
            patch("src.home.scheduler.claim_home"),
            patch("src.home.scheduler.HomeInventory.scan", return_value={353016: 5}) as scan,
        ):
            self.host._run_member(self.host.queue.acquire(PRODUCTION.id, time.time()))
            board.assert_not_called()
            scan.assert_called_once_with()
        current = self.home.read()
        self.assertEqual(current.stock[353016], 5)
        self.assertEqual(current.delivery[353016], 35)
        self.assertEqual(current.deliver_after, 1)

    def test_delivery_releases_only_acknowledged_cards_and_stops_on_partial_result(self):
        card = Order(ITEM, 1)
        for submitted in range(3):
            with self.home.edit() as state:
                state.snapshot({ITEM: 2})
                state.order({ITEM: 2}, kiln=False, followup=[card, card])
            self.host._load(Plan())
            q = self.host.queue
            run = q.acquire(PRODUCTION.id, time.time())

            def scan(*, planned, on_delivery):
                self.assertEqual(planned, [card, card])
                self.assertEqual(self.home.read().deliver_after, 0)
                for _ in range(submitted):
                    on_delivery(card)
                return BoardScan([], submitted)

            with patch("src.tasks.onetime.super_queue_task.OrderBoard") as board:
                board.return_value.scan.side_effect = scan
                if submitted < 2:
                    with self.assertRaises(ReviewRequired):
                        self.host._run_member(run)
                    self.assertTrue(q.state.unconfirmed)
                    q.recover(time.time())
                    q.resolve(PRODUCTION.id, time.time(), discard=True)
                    self.host.persist()
                else:
                    self.host._run_member(run)
                    self.assertFalse(q.state.runs)
            current = self.home.read()
            self.assertEqual(current.delivery[ITEM], 2 - submitted)
            self.assertEqual(current.delivery_orders, [card] * (2 - submitted))
            self.assertTrue(current.stale)
            self.assertEqual(current.deliver_after, 0)

    def test_task_defer_wake_and_cooperative_skip(self):
        self.child.ensure_main_on_start = False
        self.child.run.side_effect = [Defer(time.time() + 60, {"pos": 5}), Done()]
        self.host._load(Plan((self.member,)))
        q = self.host.queue
        now = time.time()
        run = q.acquire(self.member.id, now)
        self.host._run_member(run)
        self.assertEqual(run.entry, Entry.WAKE)
        self.assertFalse(run.unsafe)
        self.assertIsNone(q.select(now))
        self.host._run_member(q.acquire(self.member.id, now + 65))
        self.child.ensure_main.assert_not_called()
        self.assertFalse(q.state.runs)

        def work():
            ctx = self.child.queue_context
            self.host.skip_id = ctx.run.id
            self.assertTrue(ctx.boundary({"next": 3}))

        self.child.run.side_effect = work
        self.host._run_member(q.acquire(self.member.id, now + 80))
        self.assertFalse(q.state.runs)
        self.assertEqual(q.state.history[self.member.id].result, "skipped")

    def test_priority_order_keeps_its_mode_and_quantity_when_passed_to_terminal(self):
        item = next(iter(FOOD_PRIORITIES))
        order = Member("order", str(item), options={"quantity": 2})
        self.host.pending_plan = Plan((order,))
        self.host.trial = True
        self.host.run()
        (request,) = self.home.read().pending
        self.assertEqual((request.item, request.quantity, request.owner), (item, 2, order.id))
        with self.assertRaises(ValueError):
            Member("order", "-1")

    def test_queue_orders_are_local_and_trial_preserves_state(self):
        order = Member("order", str(ITEM))
        self.host._produce = Mock(return_value=Done())
        self.host.pending_plan = Plan((order,))
        self.host.trial = True
        self.host.run()
        self.host._produce.assert_not_called()
        self.host.ensure_main.assert_not_called()
        self.assertEqual(len(self.home.read().pending), 1)
        self.assertIsNone(self.runtime.read())
        self.host.pending_plan = Plan((order,))
        self.host.sleep.side_effect = TaskDisabledException()
        with self.assertRaises(TaskDisabledException):
            self.host.run()
        self.host._produce.assert_called_once()
        s = self.runtime.read()
        assert s
        self.assertEqual(len(self.home.read().pending), 1)
        self.assertEqual(s.intent, "stopped")
        self.assertEqual(s.history[order.id].result, "pending")

    def test_real_single_account_daily_resumes_without_repeating_or_resetting_account(self):
        daily: Any = DailyTask(self.executor, self.app)
        original = daily.config = dict(daily.default_config)
        daily.ensure_main = Mock()
        daily.log_info = Mock()
        accounts = []
        daily.home_daily.run = Mock(side_effect=lambda: accounts.append(daily.current_account_id))
        daily.claim_daily.run = Mock(side_effect=lambda: accounts.append(daily.current_account_id))
        self.executor.onetime_tasks.append(daily)
        member = Member("task", "src.tasks.onetime.daily_task.DailyTask", options={"每日收菜": True})
        self.host._load(Plan((member,), production=False, account="first"))
        q = self.host.queue
        with (
            patch("src.tasks.onetime.daily_task.create_task_summary_report") as report,
        ):
            with patch.object(MemberSession, "should_yield", return_value=True):
                self.host._run_member(q.acquire(member.id, time.time()))
            self.assertEqual(accounts, ["first"])
            self.assertEqual(q.state.runs[member.id].phase, "yielded")
            report.assert_not_called()
            self.host._run_member(q.acquire(member.id, time.time()))
            report.assert_called_once()
        self.assertEqual(accounts, ["first", "first"])
        self.assertEqual(q.state.history[member.id].result, "done")
        self.assertIs(daily.config, original)
        self.assertFalse(daily.config["每日收菜"])
        self.assertEqual(daily.current_account_id, "")

    def test_daily_returns_after_one_confirmed_step_and_restores_subtasks(self):
        self.child.config = {"a": True, "b": True}
        a, b = Mock(), Mock()
        host = self.host
        host._load(Plan((self.member,)))
        q = host.queue
        run = q.acquire(self.member.id, time.time())
        session = MemberSession(host, q, run)
        session.should_yield = Mock(return_value=True)
        self.child.queue_context = session
        DailyTaskRunner(self.child, [("a", a), ("b", b)]).run()
        a.assert_called_once()
        b.assert_not_called()
        assert isinstance(session.result, Yield)
        q.apply(run, session.result, time.time())
        self.child.queue_context = MemberSession(host, q, q.acquire(self.member.id, time.time()))
        runner = DailyTaskRunner(self.child, [("a", a), ("b", b)])
        runner.run()
        a.assert_called_once()
        b.assert_called_once()
        self.assertEqual(runner.task_status["success"], ["a", "b"])

    def test_timeout_and_changed_checkpoint_are_not_silently_replayed(self):
        host = self.host
        host.active_time = Mock(return_value=0)
        host._load(Plan((self.member,)))
        q = host.queue
        run = q.acquire(self.member.id, time.time())
        ctx = MemberSession(host, q, run)
        ctx.verify("a")
        with self.assertRaises(InvalidMember):
            ctx.verify("b")
        host.active_time.return_value = 905
        with self.assertRaises(TimeoutError):
            ctx.check()
        self.assertEqual(run.active, 905)

    def test_equipment_blocks_multi_account_daily_without_scheduling_production(self):
        self.executor.onetime_tasks.append(DailyTask(self.executor, self.app))
        member = Member("task", "src.tasks.onetime.daily_task.DailyTask", options={"多账户模式": True})
        self.host._load(Plan((member,), production=True, account="first"))
        with self.home.edit() as state:
            state.account = "first"
            state.request_equipment(50016, 3)
        self.assertFalse(self.host._check_home())
        self.assertIn(member.id, self.host.blocked)
        with self.home.edit() as state:
            req = state.equip_requests[0]
            req.baseline, req.current, req.checked, req.done = 10, 11, True, 1
        self.assertFalse(self.host._check_home())
        self.assertIn(member.id, self.host.blocked)
        with self.home.edit() as state:
            state.cancel_pending()
        self.host._check_home()
        self.assertNotIn(member.id, self.host.blocked)

    def test_account_mismatch_leaves_old_ledger_intact(self):
        with self.home.edit() as state:
            state.account = "a"
            state.request(ITEM, 1)
        with self.assertRaises(ReviewRequired):
            self.host._load(Plan(production=True, account="b"))
        self.assertEqual(self.home.read().account, "a")
        self.assertEqual(len(self.home.read().pending), 1)
        self.host.ensure_main.assert_not_called()

    def test_missing_route_is_isolated_and_later_tasks_continue(self):
        invalid = Member("route", "not-found")
        self.host._load(Plan((invalid, self.member)))
        q = self.host.queue
        with patch("src.tasks.onetime.super_queue_task.route_store") as store:
            store.load.side_effect = FileNotFoundError()
            self.host._run_member(q.acquire(invalid.id, time.time()))
        self.assertTrue(q.state.history[invalid.id].isolated)
        self.assertEqual(q.select(time.time()), self.member.id)
        self.host.ensure_main.assert_not_called()

    def test_changed_device_and_unfinished_plan_are_not_overwritten(self):
        plan = Plan((self.member,))
        self.host._load(plan)
        self.host.queue.acquire(self.member.id, time.time())
        self.host.persist()
        before = self.runtime.path.read_bytes()
        with self.assertRaises(ReviewRequired):
            self.host._load(Plan((self.member,)))
        self.executor.device_manager.config = {"preferred": "other"}
        with self.assertRaises(ReviewRequired):
            self.host._load(plan)
        self.assertEqual(self.runtime.path.read_bytes(), before)

    def test_recover_confirmed_batch_before_new_timed_work(self):
        q = Scheduler(State(Plan((self.member,), production=True)))
        q.acquire(PRODUCTION.id, 10)
        q.recover(20)
        q.recover_production(20, 30, ["x"])
        q.recover_production(25, 30, ["x"])
        self.assertEqual(q.select(30), PRODUCTION.id)
        self.assertEqual(q.state.runs[PRODUCTION.id].generation, 1)

    def test_route_yields_at_subroute_and_resumes_at_the_next(self):
        route = Member("route", "a")
        self.host._load(Plan((route,)))
        q = self.host.queue
        r = q.acquire(route.id, time.time())
        first = MemberSession(self.host, q, r)
        first.should_yield = Mock(return_value=True)
        s: Any = object.__new__(DefaultScheduler)
        s.task = self.host
        s.route = SimpleNamespace(subroutes=[SimpleNamespace(points=[1]), SimpleNamespace(points=[2])])
        self.enterContext(patch("src.route.default_scheduler._route_subroutes", return_value=s.route.subroutes))
        s.begin_subroute = Mock()
        s.go_to_point = Mock()
        self.host.queue_context = first
        s.run()
        assert isinstance(first.result, Yield)
        q.apply(r, first.result, time.time())
        self.host.queue_context = MemberSession(self.host, q, q.acquire(route.id, time.time()))
        s.run()
        self.assertEqual([c.args[0] for c in s.go_to_point.call_args_list], [0, 1])
        self.assertEqual(r.checkpoint, {"next_subroute": 2})

    def test_global_pause_before_initialization_persists_a_hold(self):
        self.executor.paused = True
        self.host._load(Plan((self.member,), auto_resume=True, account="a", production=False))
        self.assertTrue(self.runtime.hold.exists())

    def test_paused_or_stopped_cannot_advance_at_boundary(self):
        self.host._load(Plan((self.member,)))
        self.host._paused = True
        self.executor.sleep.side_effect = TaskDisabledException()
        with self.assertRaises(TaskDisabledException):
            self.host._dispatch()
        self.child.run.assert_not_called()

    def test_legacy_import_survives_bad_files_plans_and_empty_editor_rows(self):
        route = self.root / "RunRouteTask.json"
        route.write_text(json.dumps({"路线队列": ["valid", "", None, "valid"]}))
        named = self.root / "named.json"
        named.write_text(json.dumps({"": {}, "bad": {"queue": 1}, "usable": {"queue": ["missing"]}}))
        broken = self.root / "bad.json"
        broken.write_text("[")
        files = (route, named, broken)
        before = [f.read_bytes() for f in files]
        skipped = []
        plans = dict(legacy_plans(self.root, broken, named, skipped=skipped))
        self.assertEqual([m.target for m in plans["路线队列 · RunRouteTask.json"].members], ["valid", "valid"])
        self.assertEqual(plans["巡游队列 · usable"].members[0].target, "missing")
        self.assertEqual(len(skipped), 5)
        self.assertEqual(before, [f.read_bytes() for f in files])

    def test_legacy_import_preserves_order_and_source(self):
        old = self.root / "RunPatrolTask.json"
        old.write_text(json.dumps({"巡游队列": ["a", "b", "a"]}))
        before = old.read_bytes()
        plans = list(legacy_plans(self.root, self.root / "r", self.root / "p"))
        self.assertEqual([m.target for m in plans[0][1].members], ["a", "b", "a"])
        self.assertEqual(plans, list(legacy_plans(self.root, self.root / "r", self.root / "p")))
        self.assertEqual(before, old.read_bytes())
        self.assertFalse(self.runtime.path.exists())


class GuiCase(QueueFixture):
    @classmethod
    def setUpClass(cls):
        cls.qt_app = QApplication.instance() or QApplication(["queue", "-platform", "offscreen"])

    def close_tab(self, tab):
        # CustomTab installs an application-wide touch filter. Destroy its owner
        # while the Python wrapper and this test's executor are still alive.
        tab.close()
        tab.deleteLater()
        self.qt_app.sendPostedEvents(tab, QEvent.Type.DeferredDelete)

    def setUp(self):
        super().setUp()
        with patch("ok.core.start_controller.Handler"):
            self.controller: Any = StartController({}, Event())
        self.app.start_controller = self.controller
        self.enterContext(patch.object(og, "app", self.app))
        self.enterContext(patch.object(og, "executor", self.executor))
        self.tab = SuperQueueTab(self.runtime, self.root / "plans.json")
        self.tab.executor = self.executor
        self.tab.resize(920, 650)
        self.tab.show()
        self.addCleanup(self.close_tab, self.tab)
        self.tab.set_plan(
            Plan((self.member, Member("order", str(ITEM)), Member("patrol", "missing", schedule=Schedule())))
        )

    def test_account_editor_only_persists_changes_for_the_edited_account(self):
        accounts.sync_account_list_text("first\nsecond")
        daily = DailyTask(self.executor, self.app)
        daily.config = dict(daily.default_config)
        self.executor.onetime_tasks.append(daily)
        tab = AccountConfigTab()
        self.addCleanup(self.close_tab, tab)
        tab.executor = self.executor
        tab.sync_from_source()
        self.assertIs(tab.current_task, daily)
        tab.account_selector.setCurrentIndex(1)
        self.assertEqual(accounts.list_accounts(), [])
        config = tab.current_virtual_config
        assert config is not None
        self.assertNotIn("多账户模式", config)
        config["委托每日"] = True
        tab.account_selector.setCurrentIndex(0)
        self.assertFalse(daily.config["委托每日"])
        self.assertEqual(accounts.get_account_task_overrides("first", "DailyTask"), {})
        self.assertTrue(accounts.get_account_task_overrides("second", "DailyTask")["委托每日"])

    def test_terminal_targets_include_game_priorities(self):
        choices = self.tab.choices("order")
        for key, mode in FOOD_PRIORITIES.items():
            self.assertIn("优先高品质食材" if mode == "high" else "优先低品质食材", choices[str(key)])

    def test_failed_trial_requires_review_without_overwriting_normal_run(self):
        self.runtime.save(State(Plan((self.member,)), device="pc"))
        before = self.runtime.path.read_bytes()
        self.host.trial = True
        self.host.pending_plan = Plan((self.member, Member("task", self.member.target)))
        self.child.run.side_effect = RuntimeError("no receipt")
        with self.assertRaises(ReviewRequired):
            self.host.run()
        self.child.run.assert_called_once()
        self.assertTrue(self.runtime.trial_path.exists())
        self.tab._read()
        self.assertEqual(self.tab.tabs.current_key(), "active")
        self.assertTrue(self.tab.discard.isEnabled())
        for trial in (False, True):
            with self.assertRaises(ValueError):
                self.tab._start(trial=trial)
        with patch("src.gui.super_queue_tab.Dialog.exec", return_value=True):
            self.tab._resolve(True)
        self.assertFalse(self.runtime.trial_path.exists())
        self.assertEqual(self.runtime.path.read_bytes(), before)
        self.assertEqual(self.tab.preview, self.runtime.read())

    def test_crash_during_delivery_focuses_the_uncertain_row_before_auto_resume(self):
        plan = Plan((self.member,), auto_resume=True, account="a")
        self.host._load(plan)
        queue = self.host.queue
        run = queue.acquire(PRODUCTION.id, time.time())
        MemberSession(self.host, queue, run).before_action()
        # No run finally block or recovery pass before the new window reads the receipt.
        with patch.object(self.tab, "_resume") as resume:
            self.tab._startup()
            self.tab._tick()
            resume.assert_not_called()
        self.assertEqual(self.tab._key(), PRODUCTION.id)
        status = self.tab.table.item(1, 5)
        assert status is not None
        self.assertEqual(status.text(), "待核对")
        self.assertTrue(self.tab.discard.isEnabled())
        self.assertFalse(self.tab.resume.isEnabled())
        self.assertFalse(self.tab.start.isEnabled())
        self.assertFalse(self.tab.trial.isEnabled())
        with patch("src.gui.super_queue_tab.Dialog.exec", return_value=True):
            self.tab._resolve(True)
        saved = self.runtime.read()
        assert saved
        self.assertFalse(saved.runs)
        self.assertEqual(saved.intent, "stopped")

    def test_rebinding_requires_explicit_confirmation_and_a_settled_terminal(self):
        with self.home.edit() as state:
            state.account = "first"
            state.snapshot({ITEM: 8})
            state.rules[ITEM] = Rule(5, 10)
            state.request(ITEM, 1)
        with patch("src.gui.super_queue_tab.Dialog.exec", return_value=True) as confirm:
            with self.assertRaises(ValueError):
                self.tab._rebind("second")
            self.assertEqual(self.home.read().account, "first")
            with self.home.edit() as state:
                state.cancel_pending()
            confirm.return_value = False
            self.assertFalse(self.tab._rebind("second"))
            self.assertEqual(self.home.read().stock[ITEM], 8)
            confirm.return_value = True
            self.assertTrue(self.tab._rebind("second"))
        changed = self.home.read()
        self.assertEqual(changed.account, "second")
        self.assertFalse(changed.stock)
        self.assertTrue(changed.stale)
        self.assertEqual(changed.rules, {})
        self.assertEqual(changed.saved_rules["first"], {ITEM: Rule(5, 10)})
        # A local label may be registered while its rules are inactive.
        uid = accounts.resolve_account_id("first", create_if_missing=True)
        with patch("src.gui.super_queue_tab.Dialog.exec", return_value=True):
            self.assertTrue(self.tab._rebind("first"))
        self.assertEqual(self.home.read().account, uid)
        self.assertFalse(self.home.read().saved_rules)
        self.assertEqual(self.home.read().rules, {ITEM: Rule(5, 10)})
        self.assertTrue(self.runtime.hold.exists())

    def test_auto_resume_requires_running_intent_matching_device_and_no_hold(self):
        plan = Plan((self.member,), auto_resume=True, account="a")
        with patch.object(self.tab, "_resume") as resume:
            for device, intent, hold in (
                ("pc", "stopped", False),
                ("pc", "paused", False),
                ("other", "running", False),
                ("pc", "running", True),
                ("pc", "running", False),
            ):
                self.runtime.save(State(plan, device=device, intent=intent))
                if hold:
                    self.runtime.hold.touch()
                self.tab._startup()
                self.runtime.hold.unlink(missing_ok=True)
            resume.assert_called_once()

    def test_cancel_editor_then_launch_queue(self):
        from ok.ui.qt.tasks.tasks_page import stop_task

        from src.gui.route_tab import start_single_route

        start_single_route(self.host, self.tab, "example")
        self.assertTrue(self.controller.is_task_pending(self.host))
        stop_task(self.host)
        self.tab.start.click()
        self.assertTrue(self.controller.is_task_pending(self.host))
        self.assertEqual(self.host.pending_plan, self.tab.plan)
        self.assertIsNone(self.host.single_route_key)
        self.assertTrue(self.tab.stop.isEnabled())
        self.tab.stop.click()

    def test_launch_once_cancel_pending_and_conflict(self):
        self.tab.start.click()
        self.tab.start.click()
        self.assertTrue(self.controller.is_task_pending(self.host), self.tab.message.text())
        self.controller.handler.post.assert_called_once()
        self.assertTrue(self.tab.stop.isEnabled())
        self.tab.stop.click()
        self.assertFalse(self.controller.is_task_pending(self.host))
        self.assertIsNone(self.host.pending_plan)
        self.production._enabled = True
        self.tab.start.click()
        self.assertFalse(self.controller.is_task_pending(self.host))

    def test_table_uses_themed_header_and_numbered_rows_without_select_all_corner(self):
        self.addCleanup(theme.set_theme, theme.mode)
        theme.install(self.tab)
        self.addCleanup(theme.uninstall, self.tab)
        table = self.tab.table
        for mode in (Theme.DARK, Theme.LIGHT):
            theme.set_theme(mode)
            for page in ("loop", "timed", "active", "events"):
                with self.subTest(theme=mode, page=page):
                    self.tab.tabs.set_current(page)
                    self.qt_app.processEvents()
                    self.assertFalse(table.isCornerButtonEnabled())
                    self.assertTrue(table.verticalHeader().isHidden())
                    image = table.grab().toImage()
                    self.assertEqual(
                        image.pixelColor(QPoint(11, 6) * image.devicePixelRatio()), theme.color("surface_alt")
                    )
                    for row in range(table.rowCount()):
                        number = table.item(row, 0)
                        assert number is not None
                        self.assertEqual(number.text(), str(row + 1))
        self.tab.tabs.set_current("loop")
        table.setCurrentCell(1, 0)
        self.assertEqual(self.tab._key(), self.tab.plan.members[1].id)

    def test_edit_two_lanes_and_member_validation(self):
        self.assertEqual(self.tab.table.rowCount(), 2)
        self.tab.copy.click()
        self.assertEqual(len({m.id for m in self.tab.plan.members}), 4)
        self.tab.down.click()
        self.assertEqual(self.tab.plan.members[1].kind, "order")
        self.tab.remove.click()
        self.assertEqual(len(self.tab.plan.members), 3)
        self.tab.tabs.set_current("timed")
        self.assertEqual(self.tab.table.rowCount(), 1)
        row = self.tab.table.item(0, 1)
        assert row is not None
        self.assertIn("missing", row.text())
        dlg = MemberDialog(self.tab, self.member)
        self.addCleanup(dlg.deleteLater)
        dlg.open()
        dlg.options.setPlainText('{"bad":1}')
        dlg.tabs.set_current("schedule")
        self.qt_app.sendEvent(dlg, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier))
        self.assertTrue(dlg.isVisible())
        self.assertTrue(dlg.error.isVisible())
        self.assertTrue(dlg.options.isVisible())
        dlg.options.setPlainText('{"count":7}')
        self.assertFalse(dlg.error.isVisible())
        dlg.tabs.set_current("schedule")
        dlg.mode.setCurrentIndex(dlg.mode.findData("weekly"))
        self.assertTrue(dlg.weekday.isVisible())
        self.assertFalse(dlg.date.isVisible())
        dlg.ok_button.click()
        self.assertTrue(dlg.result())
        assert dlg.member and dlg.member.schedule
        self.assertEqual(dlg.member.id, self.member.id)
        self.assertEqual(dlg.member.schedule.mode, "weekly")
        self.assertEqual(dlg.member.options, {"count": 7})

    def test_add_member_pages_follow_dialog_theme(self):
        self.addCleanup(theme.set_theme, theme.mode)
        key = "12345678-1234-5678-9abc-123456789abc"
        with patch("src.gui.super_queue_tab._folders", return_value={key: "测试路线"}):
            dlg = MemberDialog(self.tab, timed=True)
        self.addCleanup(dlg.deleteLater)
        dlg.open()
        self.assertFalse(dlg.hint.isVisible())
        self.assertEqual(dlg.target.currentText(), "测试路线")
        self.assertEqual(dlg.target.toolTip(), key)
        for mode in (Theme.DARK, Theme.LIGHT):
            theme.set_theme(mode)
            for tab, field in (("member", dlg.target), ("strategy", dlg.cooldown), ("schedule", dlg.clock)):
                with self.subTest(theme=mode, tab=tab):
                    dlg.tabs.item(tab).click()
                    self.qt_app.processEvents()
                    self.assertTrue(field.isVisible())
                    image = dlg.panel.grab().toImage()
                    point = dlg.pages.stack.mapTo(dlg.panel, QPoint(2, 2))
                    self.assertEqual(image.pixelColor(point * image.devicePixelRatio()), theme.color("surface_alt"))
            label = dlg.form.labelForField(dlg.target)
            assert label is not None
            self.assertEqual(label.palette().windowText().color(), theme.color("text"))
        dlg.mode.setCurrentIndex(dlg.mode.findData("interval"))
        dlg.interval.setValue(90)
        self.qt_app.sendEvent(dlg, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier))
        self.assertTrue(dlg.result())
        assert dlg.member and dlg.member.schedule
        self.assertEqual(dlg.member.target, key)
        self.assertEqual(dlg.member.schedule.interval, 90)

    def test_add_member_resizes_for_optional_fields_and_scrolls_in_small_window(self):
        with patch("src.gui.super_queue_tab._folders", side_effect=[{}, {"patrol": "巡游"}]):
            dlg = MemberDialog(self.tab)
            self.addCleanup(dlg.deleteLater)
            dlg.open()
            self.assertTrue(dlg.hint.isVisible())
            self.assertFalse(dlg.ok_button.isEnabled())
            dlg.kind.setCurrentIndex(dlg.kind.findData("patrol"))
            self.assertTrue(dlg.ok_button.isEnabled())
            self.assertFalse(dlg.hint.isVisible())
        dlg.kind.setCurrentIndex(dlg.kind.findData("order"))
        self.qt_app.processEvents()
        self.assertTrue(dlg.kiln.isVisible())
        self.assertLess(dlg.quantity.geometry().bottom(), dlg.kiln.y())
        dlg.kind.setCurrentIndex(dlg.kind.findData("task"))
        self.qt_app.processEvents()
        self.assertTrue(dlg.options.isVisible())
        self.assertFalse(dlg.kiln.isVisible())
        self.assertEqual(dlg.pages.verticalScrollBar().maximum(), 0)
        self.assertLess(dlg.options.geometry().bottom(), dlg.enabled.y())
        self.tab.resize(600, 450)
        self.qt_app.processEvents()
        self.assertTrue(dlg.rect().contains(dlg.panel.geometry()))
        self.assertGreater(dlg.pages.verticalScrollBar().maximum(), 0)
        self.assertLess(dlg.pages.geometry().bottom(), dlg.ok_button.y())
        dlg.pages.verticalScrollBar().setValue(100)
        dlg.tabs.set_current("schedule")
        self.assertEqual(dlg.pages.verticalScrollBar().value(), 0)
        self.assertTrue(dlg.mode.isVisible())
        self.assertFalse(dlg.clock.isVisible())

    def test_production_defaults_on_but_respects_saved_opt_out_and_trial(self):
        self.assertTrue(self.tab.plan.production)
        self.tab.trial.click()
        self.assertFalse(self.host.pending_plan.production)
        self.tab.stop.click()
        self.assertTrue(self.tab.plan.production)
        save_plan("manual", Plan(production=False), self.tab.plans)
        self.tab.set_plan(load_plan("manual", self.tab.plans))
        self.assertFalse(self.tab.plan.production)

    def test_overwrite_confirmation_and_failed_save_leave_file_unchanged(self):
        path = self.tab.plans
        original = Plan()
        save_plan("a", original, path)
        with (
            patch("src.gui.super_queue_tab.choose_plan_name", return_value="a"),
            patch("src.gui.super_queue_tab.confirm_overwrite", return_value=False),
        ):
            self.tab._save()
        self.assertEqual(load_plan("a", path), original)
        with patch("src.core.queue_plans.os.replace", side_effect=OSError), self.assertRaises(OSError):
            save_plan("a", self.tab.plan, path, overwrite=True)
        self.assertEqual(load_plan("a", path), original)
