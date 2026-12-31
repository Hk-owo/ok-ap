import hashlib
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ok import ConfigOption, WaitFailedException, og
from ok.core import start_controller
from ok.core.config_schema import build_config_fields
from ok.device.DeviceManager import DeviceManager
from ok.ui.qt.settings.config_section import ConfigSection
from ok.ui.qt.tasks import config_form
from ok.ui.qt.tasks.tasks_page import TaskDetail
from ok.util import win32_window as ok_win32_window
from ok.util import window as ok_window
from ok.util.config import Config
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

from src.config import config
from src.core import game_window
from src.core.base_game_task import BaseGameTask
from src.core.base_mixin.map_mixin import WaypointLockedError
from src.data.crisis_raid import RaidPlan
from src.data.game_map import map_catalog
from src.gui.account_config_tab import AccountConfigTab, InMemoryConfig
from src.patches import task_config_lock_patch
from src.tasks.onetime.commission_daily_task import CommissionDailyTask
from src.tasks.onetime.crisis_raid_task import PLAN_KEY, CrisisRaidTask
from src.tasks.onetime.daily_task import DailyTask
from src.tasks.test.test_teleport_task import TestTeleportTask
from src.tasks.trigger.auto_minigame_task import AutoMinigameTask
from src.tasks.trigger.auto_pickup_task import AutoPickupTask
from src.tasks.trigger.auto_sprint_task import AutoSprintTask


class TestFrameworkIntegration(unittest.TestCase):
    def test_debug_translation_actions_compile_json_and_ignore_legacy_po(self):
        from ok.core import translation
        from ok.ui.qt.debug import diagnosis_page
        from ok.ui.qt.util import Alert
        from PySide6.QtCore import QCoreApplication

        from src.core import i18n

        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        with TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "i18n_src", Path(tmp) / "i18n"
            src.mkdir()
            module = src / "common.json"
            module.write_bytes(i18n.format_source_json({"确认": {"en_US": "Confirm"}}).encode())
            i18n.compile_all(src, out)
            old_po = i18n.mo_path_for("en_US", out).with_suffix(".po")
            old_po.write_bytes(b'msgid "Confirm"\nmsgstr ""\n')
            legacy_app = Mock()
            with (
                patch.multiple(i18n, I18N_SRC_DIR=src, I18N_OUT_DIR=out),
                patch.object(og, "app", legacy_app),
                patch.object(translation, "convert_to_mo_files") as legacy_convert,
                patch.object(diagnosis_page, "reveal_in_explorer") as reveal,
                patch.object(Alert, "alert_error") as alert,
            ):
                page = diagnosis_page.DiagnosisPage(debug=True)
                self.addCleanup(app.sendPostedEvents, page, QEvent.Type.DeferredDelete)
                self.addCleanup(page.deleteLater)
                actions = {action.text(): action for action in page.dev_menu.actions()}
                self.assertIn(page.reload_action, actions.values())
                for label, value in (("Generate i18n files", "OK"), ("Convert i18n files", "Accept")):
                    with self.subTest(label=label):
                        module.write_bytes(i18n.format_source_json({"确认": {"en_US": value}}).encode())
                        actions[QCoreApplication.translate("DebugTab", label)].trigger()
                        app.processEvents()
                        for locale, expected in i18n.load_catalogs(src).items():
                            self.assertEqual(i18n.read_mo(i18n.mo_path_for(locale, out)), expected)
                alert.assert_not_called()
                compiled = {path: path.read_bytes() for path in out.rglob("*.mo")}
                module.write_bytes(b'{"Test":{"en_US":null}}')
                page.gen_tr()
                alert.assert_called_once()
                alert.reset_mock()
                module.unlink()
                src.rmdir()
                page.convert_tr()
                alert.assert_called_once()
                for path, original in compiled.items():
                    self.assertEqual(path.read_bytes(), original)
                legacy_app.gen_tr_po_files.assert_not_called()
                legacy_convert.assert_not_called()
                reveal.assert_called_once_with(out)
                self.assertEqual(list(out.rglob("*.po")), [old_po])

    def test_language_menu_matches_supported_catalogs_and_saves_the_right_locale(self):
        from ok.ui.qt.common import config as preferences
        from ok.ui.qt.settings import settings_page

        from src.core.i18n import SUPPORTED_LOCALES

        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        self.assertIs(settings_page.Language, preferences.Language)
        self.assertEqual(
            [lang.value.name() for lang in preferences.Language if lang.name != "AUTO"], list(SUPPORTED_LOCALES)
        )
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "ui_config.json"
            path.write_text('{"MainWindow": {"Language": "xx_XX"}, "theme": "dark"}', encoding="utf-8")
            cfg = preferences.UiConfig(str(path))
            self.assertEqual(cfg.language, preferences.Language.AUTO)
            with patch.object(settings_page, "cfg", cfg), patch.object(og, "executor", None):
                page = settings_page.SettingsPage()
                self.addCleanup(page.close)
                combo = page.language_combo
                expected = ["简体中文", "繁體中文", "English", "日本語", "한국어"]
                self.assertEqual(combo.count(), len(preferences.Language))
                for index, locale in enumerate(SUPPORTED_LOCALES):
                    self.assertEqual(combo.itemText(index), expected[index])
                    combo.activated.emit(index)
                    app.processEvents()
                    saved = preferences.UiConfig(str(path))
                    self.assertEqual(saved.language.value.name(), locale)
                    self.assertEqual(saved.theme_mode, "dark")

    def test_loop_reacquires_frames_and_obeys_active_timeout(self):
        executor = Mock(exit_event=Event(), pause_start=None)
        task = BaseGameTask(executor, SimpleNamespace(tr=str))
        executor.next_frame.side_effect = ["source", None, "target"]
        with patch.object(task, "active_time", side_effect=lambda: executor.next_frame.call_count * 0.4):
            self.assertEqual(list(task.loop(1, raise_if_time_out=False)), ["source", None, "target"])
        with self.assertRaises(WaitFailedException):
            next(task.loop(0, raise_if_time_out=WaitFailedException("timeout")))

    def test_minigame_form_shows_options_for_each_enabled_game(self):
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        task = AutoMinigameTask(Mock(), SimpleNamespace(tr=str))
        values = InMemoryConfig(task.default_config, task.default_config)
        form = config_form.ConfigForm(task, values, task.default_config, task.config_description, task.config_type)
        rows = form.config_widget_by_key
        self.assertEqual([key for key, row in rows.items() if not row.isHidden()], list(task.games))
        for category, setting in (("音游", "输入延迟 (ms)"), ("宝箱开锁", "画调试框")):
            rows[category].switch_button.click()
            self.assertFalse(rows[setting].isHidden())
            rows[category].switch_button.click()
            self.assertTrue(rows[setting].isHidden())
        form.deleteLater()
        app.processEvents()

    def test_collection_blacklists_expand_independently_and_keep_edits(self):
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        task = AutoPickupTask(Mock(), SimpleNamespace(tr=str))
        values = InMemoryConfig(task.default_config, task.default_config)
        form = config_form.ConfigForm(task, values, task.default_config, task.config_description, task.config_type)
        form.resize(540, 640)
        form.show()
        app.processEvents()
        editors = [form.config_widget_by_key[key] for key in ("挖矿黑名单", "砍树黑名单", "拾取黑名单")]
        for editor in editors:
            self.assertTrue(editor.text_edit.isHidden())
            self.assertEqual(editor.header.arrowType(), Qt.ArrowType.RightArrow)
        for editor in editors:
            collapsed_height = editor.height()
            header_x = editor.header.x()
            editor.header.click()
            app.processEvents()
            self.assertEqual(editor.header.arrowType(), Qt.ArrowType.DownArrow)
            self.assertFalse(editor.text_edit.isHidden())
            self.assertGreater(editor.height(), collapsed_height)
            self.assertEqual(editor.header.x(), header_x)
            self.assertTrue(all(other.text_edit.isHidden() for other in editors if other is not editor))
            editor.text_edit.setPlainText("商店")
            editor.header.click()
            form.update_config()
            app.processEvents()
            self.assertTrue(editor.text_edit.isHidden())
            self.assertEqual(editor.height(), collapsed_height)
            self.assertEqual(values[editor.key], "商店")
        form.deleteLater()
        app.processEvents()

    def test_running_collection_blacklists_can_be_viewed_and_edited_only_when_unlocked(self):
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        with (
            TemporaryDirectory() as folder,
            patch.object(Config, "config_folder", folder),
            patch.object(TaskDetail, "refresh", TaskDetail.refresh),
            patch.object(task_config_lock_patch, "_PATCH_INSTALLED", False),
        ):
            task_config_lock_patch.install_task_config_lock_patch()
            task = AutoPickupTask(Mock(paused=False), SimpleNamespace(tr=str))
            task.load_config()
            task.config["_enabled"] = True
            task.on_create()
            task.running = True
            detail = TaskDetail()
            detail.show_task(task, is_trigger=True)
            detail.resize(620, 740)
            detail.show()
            app.processEvents()
            assert detail.form is not None
            rows = detail.form.config_widget_by_key
            for width in (430, 740):
                detail.resize(width, 480)
                app.processEvents()
                window_size = detail.size()
                editor = rows["挖矿黑名单"]
                collapsed_height = editor.height()
                other_height = rows["砍树黑名单"].height()
                editor.header.click()
                app.processEvents()
                self.assertEqual(detail.size(), window_size)
                self.assertGreater(editor.text_edit.y(), editor.header.geometry().bottom())
                self.assertEqual(rows["砍树黑名单"].height(), other_height)
                self.assertEqual(detail.form_scroll.horizontalScrollBar().maximum(), 0)
                editor.header.click()
                app.processEvents()
                self.assertEqual(editor.height(), collapsed_height)
            for category in ("挖矿", "砍树", "拾取"):
                previous = task.config[category]
                rows[category].switch_button.click()
                self.assertFalse(rows[category].switch_button.isEnabled())
                self.assertEqual(task.config[category], previous)
                editor = rows[f"{category}黑名单"]
                editor.header.click()
                detail.refresh()
                self.assertTrue(editor.text_edit.isVisible() and editor.text_edit.isEnabled())
                self.assertTrue(editor.text_edit.isReadOnly())
                app.sendEvent(
                    editor.text_edit, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_A, Qt.KeyboardModifier.NoModifier, "a")
                )
                self.assertEqual(task.config[editor.key], "")
                editor.header.click()
                self.assertTrue(editor.text_edit.isHidden())
            task.running = False
            detail.refresh()
            self.assertFalse(rows["拾取"].isEnabled())
            self.assertFalse(detail.reset_button.isEnabled())
            task.executor.paused = True
            detail.refresh()
            self.assertTrue(rows["拾取"].isEnabled())
            self.assertTrue(detail.reset_button.isEnabled())
            editor.header.click()
            self.assertFalse(editor.text_edit.isReadOnly())
            app.sendEvent(
                editor.text_edit, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_A, Qt.KeyboardModifier.NoModifier, "a")
            )
            self.assertEqual(task.config[editor.key], "a")
            task.executor.paused = False
            detail.refresh()
            self.assertTrue(editor.text_edit.isVisible() and editor.text_edit.isReadOnly())
            reloaded = AutoPickupTask(Mock(), SimpleNamespace(tr=str))
            reloaded.load_config()
            self.assertEqual(dict(reloaded.config), dict(task.config))
            other = AutoSprintTask(Mock(), SimpleNamespace(tr=str))
            other.load_config()
            other.running = True
            detail.show_task(other, is_trigger=True)
            assert detail.form is not None
            self.assertFalse(detail.form.isEnabled())
            other.running = False
            detail.refresh()
            self.assertTrue(detail.form.isEnabled())
            detail.deleteLater()
            app.processEvents()

    def test_native_launcher_passes_arguments_to_windows(self):
        for exe_name in ("AzurPromilia.exe", "AzurPromiliaJP.exe"):
            with TemporaryDirectory(prefix="Azur Promilia ") as directory:
                exe = Path(directory, exe_name)
                exe.touch()
                device_manager = Mock()
                device_manager.hwnd_window = None
                device_manager.uses_child_session.return_value = False
                device_manager.get_preferred_device.return_value = {"device": "windows", "connected": False}
                device_manager.get_exe_path.return_value = str(exe)
                global_config = Mock()
                with (
                    patch.object(og, "device_manager", device_manager),
                    patch.object(og, "global_config", global_config, create=True),
                    patch.object(start_controller, "Handler"),
                    patch.object(start_controller, "is_admin", return_value=True),
                    patch.object(start_controller, "communicate"),
                    patch.object(os, "startfile") as launch,
                ):
                    controller = start_controller.StartController(config, Event())
                    # 同一路径的两组参数分别模拟全新启动，跳过重启宽限期。
                    controller.RESTART_GRACE_SECONDS = 0
                    with (
                        patch.object(controller, "_wait_until_started_window_stable", return_value=True),
                        patch.object(controller, "_wait_until_device_ready", return_value=True),
                    ):
                        for dx11, prefix in ((False, ""), (True, "-dx11 -d3d11 -force-d3d11 ")):
                            with self.subTest(exe_name=exe_name, dx11=dx11):
                                global_config.get_config.return_value = {"Launch with DX11": dx11}
                                self.assertTrue(controller.start_device())
                                launch.assert_called_with(
                                    str(exe), "open", prefix + "-start=azurpromilia_launcher", directory, 5
                                )

    def test_find_game_hwnd_matches_cn_and_jp_clients(self):
        windows_by_case = (
            ("AzurPromilia.exe", 1001),
            ("AzurPromiliaJP.exe", 2002),
            ("azurpromiliajp.exe", 2003),
        )
        for exe_name, target_hwnd in windows_by_case:
            with self.subTest(exe_name=exe_name):
                fake_windows = {
                    999: ("OtherWndClass", "AzurPromiliaJP.exe", (0, 0, 1920, 1080)),
                    1000: ("UnityWndClass", "OtherGame.exe", (0, 0, 1920, 1080)),
                    target_hwnd: ("UnityWndClass", exe_name, (0, 0, 1920, 1080)),
                }

                def enum_windows(callback, extra):
                    for hwnd in fake_windows:
                        callback(hwnd, extra)

                with (
                    patch.object(game_window.win32gui, "EnumWindows", side_effect=enum_windows),
                    patch.object(game_window.win32gui, "GetForegroundWindow", return_value=target_hwnd),
                    patch.object(game_window.win32gui, "IsWindowVisible", return_value=True),
                    patch.object(game_window.win32gui, "GetClassName", side_effect=lambda h: fake_windows[h][0]),
                    patch.object(game_window.win32gui, "GetWindowRect", side_effect=lambda h: fake_windows[h][2]),
                    patch.object(game_window.win32process, "GetWindowThreadProcessId", side_effect=lambda h: (1, h)),
                    patch.object(
                        game_window.psutil,
                        "Process",
                        side_effect=lambda pid: SimpleNamespace(name=lambda p=pid: fake_windows[p][1]),
                    ),
                ):
                    self.assertEqual(game_window.find_game_hwnd(config["windows"], timeout=0.01), target_hwnd)

    def test_ok_find_hwnd_and_device_manager_recognize_jp_client_with_stale_cn_cache(self):
        jp_hwnd = 24680
        jp_path = r"D:\YostarGames\AZUPRO_JP\AzurPromiliaJP.exe"
        fake_windows = {
            jp_hwnd: (
                "UnityWndClass",
                "AzurPromiliaJP",
                "AzurPromiliaJP.exe",
                jp_path,
                [jp_path, "-start=azurpromilia_launcher"],
            ),
        }

        def enum_windows(callback, results):
            for hwnd in fake_windows:
                callback(hwnd, results)

        with (
            patch.object(ok_win32_window.win32gui, "EnumWindows", side_effect=enum_windows),
            patch.object(ok_win32_window.win32gui, "IsWindow", return_value=True),
            patch.object(ok_win32_window.win32gui, "IsWindowEnabled", return_value=True),
            patch.object(ok_win32_window.win32gui, "IsWindowVisible", return_value=True),
            patch.object(ok_win32_window.win32gui, "GetClassName", side_effect=lambda h: fake_windows[h][0]),
            patch.object(ok_win32_window.win32gui, "GetWindowText", side_effect=lambda h: fake_windows[h][1]),
            patch.object(
                ok_win32_window,
                "get_exe_by_hwnd",
                side_effect=lambda h: fake_windows[h][2:5],
            ),
            patch.object(
                ok_win32_window,
                "get_window_bounds",
                return_value=(0, 0, 1936, 1119, 1920, 1080, 1.0),
            ),
        ):
            name, hwnd, full_path, _, _, width, height, _ = ok_window.find_hwnd(
                config["windows"].get("title"),
                config["windows"].get("exe"),
                0,
                0,
                player_id=-1,
                class_name=config["windows"].get("hwnd_class"),
                selected_hwnd=920818,
            )
            self.assertEqual(name, "AzurPromiliaJP")
            self.assertEqual(hwnd, jp_hwnd)
            self.assertEqual(full_path, jp_path)
            self.assertEqual((width, height), (1920, 1080))

            manager = object.__new__(DeviceManager)
            manager.windows_capture_config = dict(config["windows"])
            manager.device_dict = {}
            self.enterContext(
                patch.object(
                    manager,
                    "config",
                    {
                        "preferred": "pc_920818",
                        "pc_full_path": r"D:\AzurPromilia\AzurPromilia_Game\AzurPromilia.exe",
                        "selected_exe": ["AzurPromilia.exe"],
                        "selected_hwnd": 920818,
                    },
                    create=True,
                )
            )

            imei = manager.update_pc_device()
            self.assertEqual(imei, f"pc_{jp_hwnd}")
            self.assertEqual(manager.config["pc_full_path"], jp_path)
            device = manager.device_dict[imei]
            self.assertTrue(device["connected"])
            self.assertEqual(device["nick"], "AzurPromiliaJP")
            self.assertEqual(device["full_path"], jp_path)
            self.assertEqual(device["real_hwnd"], jp_hwnd)

    def test_custom_editors_keep_headless_config_fields_serializable(self):
        for task_class, key, kind in (
            (CommissionDailyTask, "选择委托", "select"),
            (TestTeleportTask, "目标传送点", "select"),
            (AutoPickupTask, "挖矿黑名单", "multiline"),
        ):
            with self.subTest(key=key):
                task = task_class(Mock(), SimpleNamespace(tr=str))
                fields = build_config_fields(task.default_config, config_types=task.config_type)
                field = next(row for row in json.loads(json.dumps(fields)) if row["key"] == key)
                self.assertEqual(field["kind"], kind)
                self.assertEqual(field["options"], task.config_type[key].get("options"))

    def test_daily_form_inserts_raid_after_commission_for_existing_configs(self):
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        with TemporaryDirectory() as folder, patch.object(og, "app", SimpleNamespace(tr=str)):
            task = DailyTask(Mock(), og.app)
            previous = {**task.default_config, "委托每日": True, "自动送礼": True}
            previous.pop("危机讨伐")
            Config("daily", previous, folder=folder)
            task.config = Config("daily", task.default_config, folder=folder)
            form = config_form.ConfigForm(
                task, task.config, task.default_config, task.config_description, task.config_type
            )
            index = form.config_keys.index("委托每日")
            self.assertEqual(form.config_keys[index : index + 3], ["委托每日", "危机讨伐", "自动送礼"])
            self.assertNotIn("刷危机讨伐评分", form.config_keys)
            switch = form.config_widget_by_key["危机讨伐"].switch_button
            self.assertFalse(switch.isChecked())
            switch.click()
            self.assertEqual(dict(Config("daily", task.default_config, folder=folder)), {**previous, "危机讨伐": True})
            form.deleteLater()
            app.sendPostedEvents(form, QEvent.Type.DeferredDelete)

    def test_legacy_raid_targets_can_be_edited_directly_in_account_form(self):
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        with patch.object(og, "app", SimpleNamespace(tr=str)):
            task = CrisisRaidTask(Mock(), og.app)
            plan = RaidPlan(6, 30601, 10604)
            legacy = [{**plan.dump()[0], "pending": 10604, "before": 9}]
            values = InMemoryConfig({PLAN_KEY: legacy}, task.default_config)
            option = ConfigOption(task.name, config_description=task.config_description, config_type=task.config_type)
            form = ConfigSection(values, option)
            editor = form.config_widget_by_key[PLAN_KEY]
            self.assertTrue(editor.difficulty.isEnabled())
            self.assertEqual(editor.surprise.currentData(), plan.surprise)
            self.assertEqual(editor.regular.currentData(), plan.regular)
            self.assertFalse(editor.warning.text())
            editor.difficulty.setCurrentIndex(editor.difficulty.findData(3))
            self.assertEqual(values[PLAN_KEY], RaidPlan.default(3).dump())
            self.assertEqual(RaidPlan.load(task.default_config[PLAN_KEY]), RaidPlan.default(6))
            form.deleteLater()
            app.sendPostedEvents(form, QEvent.Type.DeferredDelete)

    def test_grouped_commissions_in_native_settings_form(self):
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        key = "选择委托"
        defaults = CommissionDailyTask.sub_task_default_config
        types = CommissionDailyTask.sub_task_config_type
        values = InMemoryConfig(defaults, defaults)
        with patch.object(og, "app", SimpleNamespace(tr=str)):
            tab = AccountConfigTab()
            option = ConfigOption("委托每日", config_description={}, config_type=types)
            form = ConfigSection(values, option, parent=tab)
            editor = form.config_widget_by_key[key]
            groups = editor.button.menu().actions()
            choices = [action for group in groups for action in group.menu().actions()]
            self.assertEqual([action.data() for action in choices], types[key]["options"])
            self.assertEqual(editor.button.text(), defaults[key])
            events = next(group.menu() for group in groups if group.text() == "活动")
            song = next(action for action in events.actions() if action.text() == "祖灵战歌")
            song.trigger()
            self.assertEqual(editor.button.text(), "祖灵战歌")
            self.assertEqual(values[key], "祖灵战歌")
            self.assertEqual(defaults[key], values.initial[key])
            tab.deleteLater()
            app.processEvents()

    def test_teleport_menu_selection_runs_the_exact_waypoint(self):
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        key = "目标传送点"
        with patch.object(og, "app", SimpleNamespace(tr=str)):
            task = TestTeleportTask(Mock(), og.app)
            task.config = InMemoryConfig(task.default_config, task.default_config)
            form = config_form.ConfigForm(task, task.config, task.default_config, {}, task.config_type)
            editor = form.config_widget_by_key[key]
            groups = editor.button.menu().actions()
            areas = [area for area in map_catalog().values() if area.waypoints]
            self.assertEqual([group.text() for group in groups], [area.name for area in areas])
            actions = {}
            for group, area in zip(groups, areas, strict=True):
                for action, point in zip(group.menu().actions(), area.waypoints, strict=True):
                    self.assertEqual(action.text(), point.name)
                    self.assertEqual(action.data(), f"{area.id}/{point.id}")
                    actions[action.data()] = action

            # The village entrance is selected on the valley map; arrival is measured in the village.
            actions["100000/1000100"].trigger()
            self.assertEqual(editor.button.text(), "夏露露村")
            self.assertEqual(task.config[key], "100000/1000100")
            position = SimpleNamespace(map_name="夏露露村", x=-19.91, z=-56.41, heading_deg=106)
            with (
                patch.object(task, "teleport_to", return_value=position) as travel,
                patch.object(task, "log_info") as log,
            ):
                task.run()
                travel.assert_called_once_with(100000, 1000100)
                message = log.call_args.args[0]
                for value in ("夏露露村", "X=-19.91", "Z=-56.41", "106°"):
                    self.assertIn(value, message)
            form.deleteLater()
            app.processEvents()

    def test_teleport_task_rejects_stale_or_locked_selections(self):
        task = TestTeleportTask(Mock(), SimpleNamespace(tr=str))
        task.config = {"目标传送点": "missing"}
        lock = WaypointLockedError("tracking only")
        with patch.object(task, "teleport_to", side_effect=lock) as travel, patch.object(task, "log_info") as success:
            with self.assertRaisesRegex(ValueError, "重新选择"):
                task.run()
            travel.assert_not_called()
            task.config["目标传送点"] = "101000/1010007"
            with self.assertRaisesRegex(WaypointLockedError, "缤纷巡游团") as error:
                task.run()
            self.assertIs(error.exception.__cause__, lock)
            travel.assert_called_once_with(101000, 1010007)
            success.assert_not_called()

    def test_win32_gdi_uses_isolated_dll_handles_without_polluting_global_windll(self):
        import ctypes
        import ctypes.wintypes as wintypes

        from ok.ui.overlay import win32_gdi

        self.assertIsNot(win32_gdi.user32, ctypes.windll.user32)
        self.assertIsNot(win32_gdi.gdi32, ctypes.windll.gdi32)
        point = wintypes.POINT()
        ctypes.windll.user32.GetCursorPos(ctypes.byref(point))
        gdi_point = win32_gdi.POINT()
        win32_gdi.user32.GetCursorPos(ctypes.byref(gdi_point))

    def test_dev_entrypoint_uses_framework_disable_pyappify_env(self):
        import main as app_main

        fake_ok = Mock()
        with (
            # Windows 下 patch.dict 在还原进程环境时会丢失值为空的 Git 配置。
            patch.object(os, "environ", os.environ.copy()),
            patch("pyappify.pyappify_version", "", create=True),
            patch("pyappify.is_package_install", return_value=False),
            patch("pyappify.get_app_json_path", return_value=None),
            patch.object(app_main, "create_basic_options", wraps=app_main.create_basic_options) as options,
            patch.object(app_main, "WindowChoiceApp", return_value=fake_ok),
        ):
            os.environ.pop("OK_DISABLE_PYAPPIFY", None)
            app_main.main(debug=False)
            self.assertEqual(os.environ.get("OK_DISABLE_PYAPPIFY"), "1")
            options.assert_called_once()
            fake_ok.start.assert_called_once_with()

    def test_portable_marker_skips_dev_options_without_enabling_updates(self):
        import main as app_main

        with (
            TemporaryDirectory() as folder,
            patch.object(os, "environ", os.environ.copy()),
            patch("pyappify.pyappify_version", None),
            patch("pyappify.is_package_install", return_value=False),
            patch("pyappify.get_app_json_path", return_value=str(Path(folder) / "app.json")),
            patch.object(app_main, "create_basic_options") as options,
            patch.object(app_main, "WindowChoiceApp") as app,
        ):
            (Path(folder) / "pyappify-portable.json").write_text("{}", encoding="utf-8")
            os.environ.pop("OK_DISABLE_PYAPPIFY", None)
            app_main.main()
            self.assertEqual(os.environ.get("OK_DISABLE_PYAPPIFY"), "1")
            options.assert_not_called()
            app.return_value.start.assert_called_once_with()

    def test_git_installer_keeps_launcher_updates_enabled(self):
        import main as app_main

        with (
            patch.object(os, "environ", os.environ.copy()),
            patch("pyappify.pyappify_version", "2.0.1"),
            patch("pyappify.is_package_install", return_value=False),
            patch("pyappify.install_portable_launcher") as restore,
            patch.object(app_main, "create_basic_options") as options,
            patch.object(app_main, "WindowChoiceApp") as app,
        ):
            os.environ.pop("OK_DISABLE_PYAPPIFY", None)
            app_main.main()
            self.assertNotIn("OK_DISABLE_PYAPPIFY", os.environ)
            restore.assert_not_called()
            options.assert_not_called()
            app.return_value.start.assert_called_once_with()

    def test_http_package_enables_updates_and_restores_only_verified_launcher(self):
        import main as app_main

        with (
            TemporaryDirectory() as folder,
            patch.object(os, "environ", os.environ.copy()),
            patch("pyappify.pyappify_version", None),
            patch.object(app_main, "create_basic_options") as options,
            patch.object(app_main, "WindowChoiceApp") as app,
        ):
            root = Path(folder)
            app_dir = root / "data/apps/ok-ap"
            app_dir.mkdir(parents=True)
            (root / "ok-ap.cmd").touch()
            launcher = b"test launcher"
            manifest = {
                "app": "ok-ap",
                "platform": "win32",
                "files": {"pyappify-launcher.exe": {"sha256": hashlib.sha256(launcher).hexdigest()}},
            }
            (app_dir / "pyappify-package.json").write_text(json.dumps(manifest), encoding="utf-8")
            os.environ["PYAPPIFY_PACKAGE_DIR"] = str(app_dir)
            os.environ.pop("OK_DISABLE_PYAPPIFY", None)

            bundled = app_dir / "pyappify-launcher.exe"
            bundled.write_bytes(b"damaged")
            with self.assertLogs(level="WARNING"):
                app_main.main()
            self.assertFalse((root / "ok-ap.exe").exists())
            app.return_value.start.assert_called_once_with()

            bundled.write_bytes(launcher)
            app_main.main()
            self.assertEqual((root / "ok-ap.exe").read_bytes(), launcher)
            self.assertNotIn("OK_DISABLE_PYAPPIFY", os.environ)
            options.assert_not_called()
            self.assertEqual(app.return_value.start.call_count, 2)
