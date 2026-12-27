import inspect
import json
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
from ok import ExitEvent, FinishedException, TriggerTask, WaitFailedException, og
from ok.core.start_controller import StartController
from ok.task.task import BaseTask
from ok.task.TaskExecutor import TaskExecutor
from ok.util.config import Config

from cloud.route import SuperQueueTask as CloudSuperQueueTask
from cloud.window_route import SuperQueueTask as WindowSuperQueueTask
from src.core import trigger_suspension
from src.core.base_game_task import BaseGameTask
from src.core.trigger_suspension import is_triggers_suspended, should_suspend_triggers, suspend_trigger_tasks
from src.patches import startup_patches, task_login_patch, trigger_suspension_patch
from src.tasks.onetime.claim_daily_task import ClaimDailyTask
from src.tasks.onetime.commission_daily_task import CommissionDailyTask
from src.tasks.onetime.daily_task import DailyTask
from src.tasks.onetime.home_daily_task import HomeDailyTask
from src.tasks.onetime.home_incubate_task import HomeIncubateTask
from src.tasks.onetime.home_inventory_task import HomeInventoryTask, HomeProductionTask
from src.tasks.onetime.shiny_treasure_task import ShinyTreasureTask
from src.tasks.onetime.super_queue_task import SuperQueueTask
from src.tasks.test.test_interaction_task import TestInteractionTask
from src.tasks.test.test_screenshot_task import TestScreenshotTask
from src.tasks.test.test_teleport_task import TestTeleportTask
from src.tasks.test.test_treasure_band_task import TestTreasureBandTask
from src.tasks.test.test_ui_navigate_task import TestUINavigateTask
from src.tasks.trigger import auto_combat_task as combat_mod
from src.tasks.trigger import auto_sprint_task as sprint_mod
from src.tasks.trigger import star_link_assist_task as star_link_mod
from src.tasks.trigger.auto_combat_task import FORCE_ON_KEY, AutoCombatTask
from src.tasks.trigger.auto_minigame_task import AutoMinigameTask
from src.tasks.trigger.auto_pickup_task import AutoPickupTask
from src.tasks.trigger.auto_sprint_task import AutoSprintTask
from src.tasks.trigger.skip_dialog_task import SkipDialogTask
from src.tasks.trigger.star_link_assist_task import E_TOGGLE_KEY, StarLinkAssistTask
from src.tasks.trigger.star_link_state import is_star_link_visible, set_star_link_visible
from tests.test_task_login_patch import _make_executor


class _SampleTriggerTask(BaseGameTask, TriggerTask):
    def __init__(self, executor, app, name="触发样例"):
        super().__init__(executor, app)
        self.name = name
        self.disable_calls = 0
        self.enable_calls = 0
        self.hook_events: list[bool] = []
        self.ran = 0

    def disable(self):
        self.disable_calls += 1
        super().disable()

    def enable(self):
        self.enable_calls += 1
        super().enable()

    def on_trigger_suspension_changed(self, suspended: bool) -> None:
        self.hook_events.append(suspended)

    def run(self):
        self.ran += 1
        return False


class _PlainOnetimeTask(BaseGameTask):
    ensure_main_on_start = False

    def __init__(self, executor, app):
        super().__init__(executor, app)
        self.name = "普通一次性任务"

    def run(self):
        pass


class TestTriggerSuspension(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)

        self.stack.enter_context(patch.object(BaseTask, "disable", BaseTask.disable))
        self.stack.enter_context(patch.object(TriggerTask, "enable", TriggerTask.enable))
        self.stack.enter_context(patch.object(TriggerTask, "disable", TriggerTask.disable))
        self.stack.enter_context(patch.object(TaskExecutor, "enqueue_onetime_task", TaskExecutor.enqueue_onetime_task))
        self.stack.enter_context(
            patch.object(TaskExecutor, "_prepare_task_for_run", TaskExecutor._prepare_task_for_run)
        )
        self.stack.enter_context(patch.object(TaskExecutor, "_finish_task", TaskExecutor._finish_task))
        self.stack.enter_context(patch.object(TaskExecutor, "start", TaskExecutor.start))
        self.stack.enter_context(patch.object(TaskExecutor, "next_task", TaskExecutor.next_task))
        # install_task_login_patch 同时替换启动方法，测试结束时一并还原，避免重复包装。
        self.stack.enter_context(
            patch.multiple(
                StartController,
                start=StartController.start,
                start_device=StartController.start_device,
                _do_start=StartController._do_start,
                _mark_task_enabled=staticmethod(StartController._mark_task_enabled),
            )
        )
        self.stack.enter_context(patch.object(trigger_suspension_patch, "_PATCH_INSTALLED", False))
        self.stack.enter_context(patch.object(trigger_suspension, "_PATCH_ACTIVE", False))
        self.stack.enter_context(patch.object(task_login_patch, "_PATCH_INSTALLED", False))
        self.stack.enter_context(patch.object(task_login_patch, "prevent_sleeping"))
        self.stack.enter_context(patch("ok.task.TaskExecutor.prevent_sleeping"))
        self.mock_exec_comm = self.stack.enter_context(patch("ok.task.TaskExecutor.communicate"))
        self.mock_task_comm = self.stack.enter_context(patch("ok.task.task.communicate"))
        self.mock_patch_comm = self.stack.enter_context(patch.object(trigger_suspension_patch, "communicate"))
        self.mock_core_comm = self.stack.enter_context(patch.object(trigger_suspension, "communicate"))
        self.stack.enter_context(patch.object(task_login_patch, "communicate"))

        task_login_patch.install_task_login_patch()
        trigger_suspension_patch.install_trigger_suspension_patch()

    def _build_task(self, cls, executor=None, *extra_args):
        ex = executor if executor is not None else _make_executor()
        app = SimpleNamespace(tr=str)
        task = cls(ex, app, *extra_args)
        task.config = dict(task.default_config)
        return task

    def _real_config_trigger(self, executor, folder: Path, name: str, *, enabled: bool) -> _SampleTriggerTask:
        app = SimpleNamespace(tr=str)
        task = _SampleTriggerTask(executor, app, name)
        with patch.object(Config, "config_folder", str(folder)):
            task.config = Config(name, dict(task.default_config))
        task.config["_enabled"] = enabled
        task._enabled = enabled
        return task

    def test_opt_in_and_opt_out_task_policies(self):
        opt_in = (DailyTask, SuperQueueTask, CloudSuperQueueTask, WindowSuperQueueTask)
        for cls in opt_in:
            with self.subTest(opt_in=cls.__name__):
                self.assertTrue(should_suspend_triggers(self._build_task(cls)))

        opt_out = (
            HomeDailyTask,
            HomeIncubateTask,
            CommissionDailyTask,
            ClaimDailyTask,
            HomeInventoryTask,
            HomeProductionTask,
            ShinyTreasureTask,
            TestScreenshotTask,
            TestInteractionTask,
            TestTreasureBandTask,
            TestUINavigateTask,
            TestTeleportTask,
            AutoCombatTask,
            SkipDialogTask,
            StarLinkAssistTask,
            AutoSprintTask,
            AutoPickupTask,
            AutoMinigameTask,
        )
        for cls in opt_out:
            with self.subTest(opt_out=cls.__name__):
                self.assertFalse(should_suspend_triggers(self._build_task(cls)))

    def test_daily_task_suspends_and_restores_triggers_without_modifying_config_file(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            executor = _make_executor()
            executor.destroy = Mock()
            enabled_trigger = self._real_config_trigger(executor, folder, "TrigOn", enabled=True)
            disabled_trigger = self._real_config_trigger(executor, folder, "TrigOff", enabled=False)
            daily = self._build_task(DailyTask, executor)
            daily.config.update(
                {
                    "多账户模式": False,
                    "家园每日": False,
                    "孵化奇波": False,
                    "委托每日": False,
                    "每日收菜": False,
                    "更新背包库存": False,
                    "生成汇总文件": False,
                }
            )
            executor.trigger_tasks = [enabled_trigger, disabled_trigger]
            executor.onetime_tasks = [daily]
            executor.next_frame = Mock(return_value=np.zeros((1080, 1920, 3), dtype=np.uint8))

            observations = []

            def fake_ensure_main(**kwargs):
                disk_on = json.loads((folder / "TrigOn.json").read_text(encoding="utf-8"))["_enabled"]
                observations.append(
                    (
                        "ensure_main",
                        enabled_trigger.enabled,
                        disabled_trigger.enabled,
                        disk_on,
                        is_triggers_suspended(executor),
                    )
                )

            daily.ensure_main = fake_ensure_main
            daily.run = lambda: observations.append(
                (
                    "run",
                    enabled_trigger.enabled,
                    disabled_trigger.enabled,
                    json.loads((folder / "TrigOn.json").read_text(encoding="utf-8"))["_enabled"],
                    is_triggers_suspended(executor),
                )
            )

            # Keep exit_event unset until after _finish_task verifies normal restoration.
            orig_finish = executor._finish_task

            def finish_then_exit(finished_task, is_trigger):
                orig_finish(finished_task, is_trigger)
                executor.exit_event.set()

            executor._finish_task = finish_then_exit

            daily._enabled = True
            executor.enqueue_onetime_task(daily)
            self.assertFalse(enabled_trigger.enabled)
            self.assertTrue(is_triggers_suspended(executor))

            executor.execute()

            self.assertEqual(
                observations,
                [
                    ("ensure_main", False, False, True, True),
                    ("run", False, False, True, True),
                ],
            )
            self.assertFalse(is_triggers_suspended(executor))
            self.assertTrue(enabled_trigger.enabled)
            self.assertFalse(disabled_trigger.enabled)
            self.assertEqual(enabled_trigger.hook_events, [True, False])
            self.assertEqual(disabled_trigger.hook_events, [True, False])
            self.assertTrue(json.loads((folder / "TrigOn.json").read_text(encoding="utf-8"))["_enabled"])
            self.assertFalse(json.loads((folder / "TrigOff.json").read_text(encoding="utf-8"))["_enabled"])
            # Restoring triggers must not invoke interaction.on_run().
            self.assertEqual(executor.device_manager.interaction.on_run.call_count, 1)

    def test_super_queue_and_single_route_both_suspend_and_restore_triggers(self):
        for mode in ("plan", "single_route", "single_patrol"):
            with self.subTest(mode=mode):
                executor = _make_executor()
                executor.destroy = Mock()
                trigger = self._build_task(_SampleTriggerTask, executor, "Trig")
                trigger._enabled = True
                trigger.config["_enabled"] = True
                host = self._build_task(SuperQueueTask, executor)
                executor.trigger_tasks = [trigger]
                executor.onetime_tasks = [host]
                executor.next_frame = Mock(return_value=np.zeros((1080, 1920, 3), dtype=np.uint8))

                seen = []
                if mode == "plan":
                    host.pending_plan = SimpleNamespace(account="")
                    host._load = Mock()
                    host._dispatch = Mock(
                        side_effect=lambda: seen.append((trigger.enabled, is_triggers_suspended(executor)))
                    )
                else:
                    host.single_kind = "patrol" if mode == "single_patrol" else "route"
                    host.single_route_key = "demo_key"
                    host._single = Mock(
                        side_effect=lambda key: seen.append((key, trigger.enabled, is_triggers_suspended(executor)))
                    )

                orig_finish = executor._finish_task

                def finish_then_exit(finished_task, is_trigger, orig=orig_finish, ex=executor):
                    orig(finished_task, is_trigger)
                    ex.exit_event.set()

                executor._finish_task = finish_then_exit
                host._enabled = True
                executor.enqueue_onetime_task(host)
                executor.execute()

                if mode == "plan":
                    self.assertEqual(seen, [(False, True)])
                else:
                    self.assertEqual(seen, [("demo_key", False, True)])
                self.assertTrue(trigger.enabled)
                self.assertTrue(trigger.config["_enabled"])
                self.assertFalse(is_triggers_suspended(executor))

    def test_nested_daily_inside_super_queue_does_not_restore_early(self):
        executor = _make_executor()
        trigger = self._build_task(_SampleTriggerTask, executor, "Trig")
        trigger._enabled = True
        trigger.config["_enabled"] = True
        executor.trigger_tasks = [trigger]

        daily = self._build_task(DailyTask, executor)
        daily.config.update(
            {
                "多账户模式": False,
                "家园每日": False,
                "孵化奇波": False,
                "委托每日": False,
                "每日收菜": False,
                "更新背包库存": False,
                "生成汇总文件": False,
            }
        )
        host = self._build_task(SuperQueueTask, executor)
        host.pending_plan = SimpleNamespace(account="")
        host._load = Mock()

        states = []

        def fake_dispatch():
            states.append(("before_daily", trigger.enabled, is_triggers_suspended(executor)))
            daily.run()
            states.append(("after_daily", trigger.enabled, is_triggers_suspended(executor)))

        host._dispatch = fake_dispatch
        host.run()

        self.assertEqual(
            states,
            [
                ("before_daily", False, True),
                ("after_daily", False, True),
            ],
        )
        self.assertTrue(trigger.enabled)
        self.assertFalse(is_triggers_suspended(executor))

    def test_external_enable_is_blocked_while_suspended(self):
        executor = _make_executor()
        trigger = self._build_task(_SampleTriggerTask, executor, "Trig")
        trigger._enabled = False
        trigger.config["_enabled"] = False
        executor.trigger_tasks = [trigger]

        with suspend_trigger_tasks(executor):
            self.mock_patch_comm.task.emit.reset_mock()
            self.mock_patch_comm.notification.emit.reset_mock()
            trigger.enable()
            self.assertFalse(trigger.enabled)
            self.assertFalse(trigger.config["_enabled"])
            self.mock_patch_comm.task.emit.assert_called_once_with(trigger)
            self.mock_patch_comm.notification.emit.assert_called_once()
            self.assertEqual(self.mock_patch_comm.notification.emit.call_args.args[0], "请先停止正在运行的任务。")

        # After suspension ends, enabling works normally again.
        trigger.enable()
        self.assertTrue(trigger.enabled)
        self.assertTrue(trigger.config["_enabled"])

    def test_queuing_daily_interrupts_currently_running_trigger_task_and_restores_after(self):
        executor = _make_executor()
        executor.destroy = Mock()
        daily = self._build_task(DailyTask, executor)
        daily.should_ensure_main_on_start = lambda: False

        events = []

        class _InterruptibleTrigger(_SampleTriggerTask):
            def run(self):
                self.ran += 1
                events.append(("trigger_start", self.ran))
                if self.ran == 1:
                    # Simulate user starting DailyTask while this trigger is mid-run.
                    daily._enabled = True
                    executor.enqueue_onetime_task(daily)
                    # On the next check_enabled(), the trigger must be interrupted immediately.
                    self.executor.check_enabled()
                    events.append(("trigger_unreachable",))
                else:
                    executor.exit_event.set()
                return False

        trigger = self._build_task(_InterruptibleTrigger, executor, "ActiveTrig")
        trigger._enabled = True
        trigger.config["_enabled"] = True

        daily.run = lambda: events.append(("daily_run", trigger.enabled))

        executor.trigger_tasks = [trigger]
        executor.onetime_tasks = [daily]
        executor.next_frame = Mock(return_value=np.zeros((1080, 1920, 3), dtype=np.uint8))

        executor.execute()

        self.assertEqual(
            events,
            [
                ("trigger_start", 1),
                ("daily_run", False),
                ("trigger_start", 2),
            ],
        )
        self.assertTrue(trigger.enabled)
        self.assertTrue(trigger.config["_enabled"])

    def test_cancel_while_queued_restores_immediately_but_mid_run_stop_waits_for_finish(self):
        executor = _make_executor()
        trigger = self._build_task(_SampleTriggerTask, executor, "Trig")
        trigger._enabled = True
        trigger.config["_enabled"] = True
        daily = self._build_task(DailyTask, executor)
        executor.trigger_tasks = [trigger]
        executor.onetime_tasks = [daily]

        # 1. Cancel while queued (not yet running) -> restores immediately.
        daily._enabled = True
        executor.enqueue_onetime_task(daily)
        self.assertFalse(trigger.enabled)
        daily.disable()
        self.assertTrue(trigger.enabled)
        self.assertFalse(is_triggers_suspended(executor))

        # 2. Stop mid-run -> stays suspended during finally cleanup until _finish_task().
        executor.destroy = Mock()
        daily.should_ensure_main_on_start = lambda: False
        executor.next_frame = Mock(return_value=np.zeros((1080, 1920, 3), dtype=np.uint8))
        observed = []

        def run_then_stopped():
            try:
                daily.disable()
                observed.append(("after_disable_in_run", trigger.enabled, is_triggers_suspended(executor)))
                executor.check_enabled()
            finally:
                observed.append(("in_finally", trigger.enabled, is_triggers_suspended(executor)))

        daily.run = run_then_stopped
        orig_finish = executor._finish_task

        def finish_and_exit(finished_task, is_trigger):
            orig_finish(finished_task, is_trigger)
            executor.exit_event.set()

        executor._finish_task = finish_and_exit
        daily._enabled = True
        executor.enqueue_onetime_task(daily)
        executor.execute()
        observed.append(("after_execute", trigger.enabled, is_triggers_suspended(executor)))

        self.assertEqual(
            observed,
            [
                ("after_disable_in_run", False, True),
                ("in_finally", False, True),
                ("after_execute", True, False),
            ],
        )

    def test_failure_in_prepare_or_run_and_exit_after_task_without_interaction_all_restore(self):
        for case in ("prepare_error", "run_error", "exit_after_no_interaction", "shutdown_finished"):
            with self.subTest(case=case):
                executor = _make_executor()
                executor.destroy = Mock()
                trigger = self._build_task(_SampleTriggerTask, executor, "Trig")
                trigger._enabled = True
                trigger.config["_enabled"] = True
                daily = self._build_task(DailyTask, executor)
                executor.trigger_tasks = [trigger]
                executor.onetime_tasks = [daily]
                executor.next_frame = Mock(return_value=np.zeros((1080, 1920, 3), dtype=np.uint8))

                if case == "prepare_error":
                    daily.should_ensure_main_on_start = lambda: True
                    daily.ensure_main = Mock(side_effect=WaitFailedException("login timeout"))
                    daily.run = Mock()
                elif case == "run_error":
                    daily.should_ensure_main_on_start = lambda: False
                    daily.run = Mock(side_effect=RuntimeError("boom"))
                elif case == "exit_after_no_interaction":
                    daily.should_ensure_main_on_start = lambda: False
                    daily.exit_after_task = True

                    def stop_hwnd():
                        executor.device_manager.interaction = None

                    executor.device_manager.stop_hwnd.side_effect = stop_hwnd
                    daily.run = Mock()
                elif case == "shutdown_finished":
                    daily.should_ensure_main_on_start = lambda: False

                    def raise_finished():
                        executor.exit_event.set()
                        raise FinishedException()

                    daily.run = raise_finished

                orig_finish = executor._finish_task

                def finish_and_exit(finished_task, is_trigger, orig=orig_finish, ex=executor):
                    orig(finished_task, is_trigger)
                    ex.exit_event.set()

                executor._finish_task = finish_and_exit
                daily._enabled = True
                executor.enqueue_onetime_task(daily)
                with patch("ok.task.TaskExecutor.time.sleep"):
                    executor.execute()

                self.assertFalse(is_triggers_suspended(executor))
                self.assertTrue(trigger.config["_enabled"])
                if case == "shutdown_finished":
                    # On shutdown (exit_event set), do not spin trigger tasks back up; disk config stays True.
                    self.assertFalse(trigger.enabled)
                else:
                    self.assertTrue(trigger.enabled)

    def test_non_suspending_onetime_task_keeps_triggers_until_daily_starts(self):
        executor = _make_executor()
        executor.destroy = Mock()
        trigger = self._build_task(_SampleTriggerTask, executor, "Trig")
        trigger._enabled = True
        trigger.config["_enabled"] = True
        plain = self._build_task(_PlainOnetimeTask, executor)
        daily = self._build_task(DailyTask, executor)
        daily.should_ensure_main_on_start = lambda: False

        executor.trigger_tasks = [trigger]
        executor.onetime_tasks = [plain, daily]
        executor.next_frame = Mock(return_value=np.zeros((1080, 1920, 3), dtype=np.uint8))

        events = []

        def run_plain():
            # Queue DailyTask while PlainOnetimeTask is running: must NOT suspend triggers yet.
            daily._enabled = True
            executor.enqueue_onetime_task(daily)
            events.append(("plain", trigger.enabled, is_triggers_suspended(executor)))

        def run_daily():
            events.append(("daily", trigger.enabled, is_triggers_suspended(executor)))

        plain.run = run_plain
        daily.run = run_daily

        orig_finish = executor._finish_task

        def finish_check(finished_task, is_trigger):
            orig_finish(finished_task, is_trigger)
            if finished_task is daily:
                events.append(("after_daily", trigger.enabled, is_triggers_suspended(executor)))
                executor.exit_event.set()

        executor._finish_task = finish_check
        plain._enabled = True
        executor.enqueue_onetime_task(plain)
        executor.execute()

        self.assertEqual(
            events,
            [
                ("plain", True, False),
                ("daily", False, True),
                ("after_daily", True, False),
            ],
        )

    def test_ui_switches_sync_off_during_suspension_and_back_on_after(self):
        from ok.ui.qt.tasks.tasks_page import TaskDetail, TaskRow
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        with TemporaryDirectory() as tmp:
            executor = _make_executor()
            trigger = self._real_config_trigger(executor, Path(tmp), "TrigUI", enabled=True)
            executor.trigger_tasks = [trigger]

            with patch.object(og, "app", SimpleNamespace(tr=str)), patch.object(og, "executor", executor):
                row = TaskRow(trigger, is_trigger=True)
                detail = TaskDetail()
                detail.show_task(trigger, is_trigger=True)
                try:
                    assert row.switch is not None
                    self.assertTrue(row.switch.isChecked())
                    self.assertTrue(detail.trigger_switch.isChecked())

                    with suspend_trigger_tasks(executor):
                        row.refresh()
                        detail.refresh()
                        self.assertFalse(row.switch.isChecked())
                        self.assertFalse(detail.trigger_switch.isChecked())

                    row.refresh()
                    detail.refresh()
                    self.assertTrue(row.switch.isChecked())
                    self.assertTrue(detail.trigger_switch.isChecked())
                finally:
                    row.deleteLater()
                    detail.deleteLater()
                    app.processEvents()

    def test_background_listeners_stop_during_suspension_and_restart_after(self):
        executor = MagicMock(
            paused=False,
            exclusive_owner=None,
            current_task=None,
            exit_event=ExitEvent(),
            _frame=np.zeros((1080, 1920, 3), dtype=np.uint8),
        )
        executor.device_manager.hwnd_window.hwnd = 42
        app = SimpleNamespace(tr=str)

        with (
            patch.object(combat_mod.keyboard, "Listener") as combat_listener_cls,
            patch.object(combat_mod, "Handler") as combat_handler_cls,
            patch.object(combat_mod.win32gui, "GetForegroundWindow", return_value=42),
            patch.object(sprint_mod.keyboard, "Listener") as sprint_listener_cls,
            patch.object(sprint_mod, "Handler") as sprint_handler_cls,
            patch.object(sprint_mod.win32gui, "GetForegroundWindow", return_value=42),
            patch.object(star_link_mod.keyboard, "Listener") as sl_listener_cls,
            patch.object(star_link_mod, "Handler") as sl_handler_cls,
            patch.object(star_link_mod.win32gui, "GetForegroundWindow", return_value=42),
        ):
            combat_listener_cls.return_value.is_alive.return_value = True
            sprint_listener_cls.return_value.is_alive.return_value = True
            sl_listener_cls.return_value.is_alive.return_value = True

            # AutoCombatTask disabled, but FORCE_ON_KEY=True keeps background listener alive.
            combat = AutoCombatTask(executor, app)
            combat.config = {**combat.default_config, "_enabled": False, FORCE_ON_KEY: True}
            combat.on_create()
            self.addCleanup(combat.on_destroy)
            self.assertIsNotNone(combat._listener)

            # AutoSprintTask enabled -> background Shift listener alive.
            sprint = AutoSprintTask(executor, app)
            sprint.config = {**sprint.default_config, "_enabled": True}
            sprint.on_create()
            self.addCleanup(sprint.on_destroy)
            self.assertIsNotNone(sprint._input)

            # StarLinkAssistTask disabled, but E_TOGGLE_KEY=True keeps background poll alive.
            star_link = StarLinkAssistTask(executor, app)
            star_link.config = {**star_link.default_config, "_enabled": False, E_TOGGLE_KEY: True}
            star_link.on_create()
            self.addCleanup(star_link.on_destroy)
            self.assertIsNotNone(star_link._e_input)
            set_star_link_visible(True)
            self.addCleanup(set_star_link_visible, False)

            # AutoMinigameTask enabled -> disable releases keys and sets cancel.
            minigame = AutoMinigameTask(executor, app)
            minigame.config = {**minigame.default_config, "_enabled": True}
            minigame.on_create()
            minigame._release_game_keys = Mock()
            self.addCleanup(minigame.on_destroy)
            initial_gen = minigame._session_generation

            executor.trigger_tasks = [combat, sprint, star_link, minigame]
            combat.mark_skill_key()
            combat.combat.request_combat(3.0)

            with suspend_trigger_tasks(executor):
                # Listeners are stopped even for originally disabled AutoCombat & StarLink.
                self.assertIsNone(combat._listener)
                self.assertIsNone(sprint._input)
                self.assertIsNone(star_link._e_input)
                self.assertFalse(combat.enabled)
                self.assertFalse(sprint.enabled)
                self.assertFalse(star_link.enabled)
                self.assertFalse(minigame.enabled)
                self.assertFalse(combat.can_force_combat())
                self.assertFalse(sprint.can_sprint())
                self.assertFalse(is_star_link_visible())
                # Pending skill key and forced combat were cleared, and new presses are ignored.
                combat.mark_skill_key()
                combat._consume_skill_key()
                self.assertFalse(combat.enabled)
                self.assertGreater(minigame._session_generation, initial_gen)
                self.assertTrue(minigame._cancel.is_set())
                minigame._release_game_keys.assert_called_once_with()

            # After restore: originally enabled tasks are re-enabled; originally disabled stay disabled;
            # permanent background listeners restart cleanly.
            self.assertFalse(combat.enabled)
            self.assertIsNotNone(combat._listener)
            self.assertTrue(sprint.enabled)
            self.assertIsNotNone(sprint._input)
            self.assertFalse(star_link.enabled)
            self.assertIsNotNone(star_link._e_input)
            self.assertTrue(minigame.enabled)

            # Also verify _StarLinkEInput._poll() skips frame read while suspended.
            with suspend_trigger_tasks(executor):
                e_input = star_link_mod._StarLinkEInput(star_link)
                with (
                    patch.object(e_input._handler, "post"),
                    patch.object(star_link, "find_feature") as find_feat,
                ):
                    e_input._poll()
                    find_feat.assert_not_called()

            self.assertTrue(combat_handler_cls.called)
            self.assertTrue(sprint_handler_cls.called)
            self.assertTrue(sl_handler_cls.called)

    def test_unpatched_direct_run_fallback_still_preserves_config_file(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(trigger_suspension, "_PATCH_ACTIVE", False),
            patch.object(TriggerTask, "disable", getattr(TriggerTask.disable, "__wrapped__", TriggerTask.disable)),
            patch.object(TriggerTask, "enable", getattr(TriggerTask.enable, "__wrapped__", TriggerTask.enable)),
        ):
            folder = Path(tmp)
            executor = _make_executor()
            trigger = self._real_config_trigger(executor, folder, "TrigFallback", enabled=True)
            executor.trigger_tasks = [trigger]

            with suspend_trigger_tasks(executor):
                self.assertFalse(trigger.enabled)
                self.assertTrue(json.loads((folder / "TrigFallback.json").read_text(encoding="utf-8"))["_enabled"])

            self.assertTrue(trigger.enabled)
            self.assertTrue(json.loads((folder / "TrigFallback.json").read_text(encoding="utf-8"))["_enabled"])

    def test_install_is_idempotent_and_registered_in_startup_patches(self):
        before_base_disable = BaseTask.disable
        before_trig_enable = TriggerTask.enable
        before_trig_disable = TriggerTask.disable
        before_enqueue = TaskExecutor.enqueue_onetime_task
        before_prepare = TaskExecutor._prepare_task_for_run
        before_finish = TaskExecutor._finish_task

        trigger_suspension_patch.install_trigger_suspension_patch()

        self.assertIs(BaseTask.disable, before_base_disable)
        self.assertIs(TriggerTask.enable, before_trig_enable)
        self.assertIs(TriggerTask.disable, before_trig_disable)
        self.assertIs(TaskExecutor.enqueue_onetime_task, before_enqueue)
        self.assertIs(TaskExecutor._prepare_task_for_run, before_prepare)
        self.assertIs(TaskExecutor._finish_task, before_finish)

        source = inspect.getsource(startup_patches.install_startup_patches)
        self.assertIn("install_trigger_suspension_patch()", source)


if __name__ == "__main__":
    unittest.main()
