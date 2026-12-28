import json
import math
import unittest
from concurrent.futures import Future
from contextlib import chdir, nullcontext
from dataclasses import replace
from datetime import datetime, timedelta
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, get_ident
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import cv2
import numpy as np
from ok import TaskDisabledException
from ok.ui.qt.kit.dialogs import Dialog
from ok.ui.qt.kit.inputs import ComboBox
from PIL import Image
from PySide6.QtCore import QEvent, QPointF, Qt, QTimer
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication, QLineEdit

from src.core.base_mixin.map_mixin import MapArrivalTimeout, MapLockedError, MapUnavailableError, WaypointLockedError
from src.core.game_window import ManualCaptureError
from src.data.game_map import map_catalog
from src.gui.patrol_tab import PatrolTab
from src.image.kibo_hunt import ShinyBadge, hunt_view, restore_shiny_badges, special_kibo_badges
from src.image.route_navigation import MinimapLocator
from src.patrol import PatrolPoint, PatrolScheduler, PatrolStore, PatrolSubroute
from src.patrol.progress import (
    Discoveries,
    Discovery,
    Progress,
    discovery_markers,
    latest_report,
    load_report,
    marker_position,
    save_report,
)
from src.patrol.store import departures
from src.route.navigation import RouteInputReleaseError, RouteNavigationError, RouteNavigationMixin, RoutePathBlocked
from src.super_queue.model import PRODUCTION, Member, Plan
from src.super_queue.scheduler import Defer, Done, Scheduler, State, Yield
from src.tasks.onetime.super_queue_task import SuperQueueTask
from src.tasks.queue_members import MemberSession
from src.workshop import installer, package

FIXTURES = Path(__file__).resolve().parent / "fixtures"


class PatrolTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))
        offline = Future()
        offline.set_result(None)
        self.enterContext(patch("src.gui.patrol_map.request_map", return_value=offline))
        self.enterContext(patch("src.patrol.scheduler.request_map", return_value=offline))
        self.store = PatrolStore()
        plan = self.store.create("Test", 200000, 2000001)
        self.x, self.z = plan.origin
        self.plan = self.store.update(
            plan,
            points=(
                PatrolPoint(self.x + 18, self.z, 6, {"wait": 1}),
                PatrolPoint(self.x + 18, self.z + 12, -3),
            ),
        )

    def test_edits_are_atomic_preserve_custom_code_and_reject_stale_or_invalid_data(self):
        meta = self.plan.directory / "meta.py"
        meta.write_text("raise AssertionError('must not execute')", encoding="utf-8")
        edited = self.store.update(self.plan, points=self.plan.points[::-1], options={"custom": [1]})
        self.assertEqual(edited.points[1].options, {"wait": 1})
        with self.assertRaises(ValueError):
            self.store.update(self.plan, name="stale")
        for point in (PatrolPoint(math.nan, 0), PatrolPoint(1e8, 0), PatrolPoint(0, 0, 1001)):
            with self.assertRaises(ValueError):
                self.store.update(edited, points=(point,))
        self.assertEqual(self.store.load(edited.directory.name), edited)
        self.assertIn("AssertionError", meta.read_text())
        for key in ("", "..", "../outside", "C:/windows"):
            with self.assertRaises(ValueError):
                self.store.folder(key)

    def test_workshop_preview_immediate_run_relative_import_and_changed_plan(self):
        self.plan = self.store.update(self.plan, start_height=-4.5)
        folder = self.plan.directory
        (folder / "meta.py").write_text(
            "from .custom import Scheduler\nMETA = {'scheduler': Scheduler}\n", encoding="utf-8"
        )
        (folder / "custom.py").write_text(
            "from src.patrol import PatrolScheduler\n"
            "class Scheduler(PatrolScheduler):\n"
            "    def run(self):\n"
            "        self.task.record_options(self.plan.points[0].options)\n",
            encoding="utf-8",
        )
        manifest = package.suggest_manifest(folder, "patrol")
        data = package.build_package(folder, manifest)
        details = package.inspect_package(data)
        self.assertTrue(details["cover"])
        self.assertEqual(details["manifest"]["route"]["length_m"], 30)
        row = installer.install(data)
        task = Mock()
        task._watch_frames.return_value = nullcontext()
        task.active_time.return_value = 1.0
        SuperQueueTask.run_patrol(task, row["path"])
        task.record_options.assert_called_once_with({"wait": 1})
        installed = self.store.load(row["directory"])
        self.assertEqual(installed.start_height, -4.5)
        self.store.update(installed, points=installed.points[::-1])
        SuperQueueTask.run_patrol(task, row["path"])
        self.assertEqual(task.record_options.call_args_list, [call({"wait": 1}), call({})])
        with self.assertRaises(ValueError):
            self.store.delete(installed)
        installer.uninstall(row["id"], preserve=True)

    def test_empty_plan_is_editable_but_cannot_be_published(self):
        plan = self.store.update(self.plan, points=())
        with self.assertRaises(ValueError):
            package.build_package(plan.directory, package.suggest_manifest(plan.directory, "patrol"))

    def test_manual_capture_uses_fresh_frames_and_matches_the_selected_map(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        crop = cv2.imread(str(FIXTURES / "map/village.webp"))
        assert crop is not None
        frame[298:782, 548:1372] = crop
        task = object.__new__(SuperQueueTask)
        with (
            patch.object(SuperQueueTask, "executor", Mock()),
            patch.object(SuperQueueTask, "tr", staticmethod(str)),
            patch("src.tasks.onetime.super_queue_task.capture_manual_frame", return_value=frame) as capture,
        ):
            point = task.capture_point(200000)
            self.assertLess(math.dist(point.xz, self.plan.origin), 1)
            with self.assertRaises(ValueError):
                task.capture_point(100000)
            capture.side_effect = ManualCaptureError("window changed")
            with self.assertRaises(ManualCaptureError):
                task.capture_point(200000)
            self.assertFalse(task._capturing)

    def test_minimap_projection_and_refinement(self):
        area = self.plan.area
        locator = SimpleNamespace(area=area, position=self.plan.origin, ratio=0.25, scale=0.4)
        pos, source = marker_position(locator, 85, 60)
        self.assertEqual(source, "minimap")
        px, py = area.projection.world_to_pixel(*pos)
        x, y = area.projection.world_to_pixel(*self.plan.origin)
        self.assertAlmostEqual(px - x, (2 * (85 - 2.6) - 145) * 1.6)
        self.assertAlmostEqual(py - y, (2 * (60 + 1.3) - 123) * 1.6)
        items = Discoveries()
        items.add(*marker_position(locator, 400, 200), 1, 1)
        self.assertEqual(items.items[0].source, "sighting")
        items.add(pos, source, 1, 2)
        self.assertIsNone(items.add(pos, source, 2, 9))
        self.assertEqual([item.source for item in items.items], ["minimap"])
        items.add((pos[0] + 15, pos[1]), source, 2, 10)
        self.assertEqual(len(items.items), 2)

    def test_distant_pinned_badge_is_one_sighting_during_flight(self):
        locator = SimpleNamespace(area=self.plan.area, position=self.plan.origin, ratio=0.25, scale=0.4)
        items = Discoveries()
        # Consecutive observed directions on the same APAP flight.
        for i, ear in enumerate(((106, 46), (108, 61), (107, 72), (101, 81), (92, 88))):
            locator.position = self.plan.origin[0] + 14 * i, self.plan.origin[1]
            items.add(*marker_position(locator, *ear), 4, 2 * i)
        self.assertEqual([item.source for item in items.items], ["sighting"])
        self.assertEqual(items.items[0].xz, self.plan.origin)

    def test_two_pinned_badges_share_a_sighting_position_but_refine_separately(self):
        task = Mock(tr=str, paused=True)
        scheduler = PatrolScheduler(task, self.plan)
        scheduler._started = 0.0
        locator = MinimapLocator(self.plan.area, self.plan.origin)
        locator.scale = 1.6 * locator.ratio
        scheduler.locator = locator
        frame = np.zeros((540, 960, 3), np.uint8)

        def observe(seconds, *ears):
            task.active_time.return_value = seconds
            task.executor.method.frame_timestamp = seconds
            badges = [ShinyBadge(x - 8, y - 4, 12.5, 13.5, 0.9, True) for x, y in ears]
            # The same pair is also visible in the field.
            badges.extend(ShinyBadge(x, 411, 19, 21, 0.9, False) for x in (309, 353))
            with patch("src.image.kibo_hunt.special_kibo_badges", return_value=badges):
                scheduler.observe(frame.copy(), locator.position)
            return task.progress.discoveries

        # R1124, two different bearings at radii 63.95 and 67.81 pixels.
        self.assertEqual(observe(0.8, (96, 36), (108, 52)), ())
        task.screenshot.assert_not_called()
        first, second = observe(1, (96, 36), (108, 52))
        self.assertEqual(first.xz, second.xz)
        self.assertEqual(first.xz, self.plan.origin)
        self.assertNotEqual(first.bearing, second.bearing)
        self.assertEqual(discovery_markers((first, second), self.plan.area_id), {(first.xz, "sighting"): [1, 2]})
        with patch.object(scheduler, "mark", wraps=scheduler.mark) as mark:
            self.assertEqual(observe(1.2, (96, 36), (108, 52)), (first, second))
            self.assertEqual(mark.call_count, 4)  # Two map pins and two confirmed field boxes.
        locator.position = self.x + 14, self.z
        self.assertEqual(observe(1.4, (108, 52), (96, 36)), (first, second))
        left, right = observe(1.6, (94, 55), (96, 36))
        self.assertEqual(left, first)
        self.assertEqual(right.xz, marker_position(locator, 94, 55)[0])
        left, right = observe(1.8, (87, 46), (94, 55))
        self.assertEqual((left.source, right.source), ("minimap", "minimap"))
        self.assertEqual(left.xz, marker_position(locator, 87, 46)[0])
        self.assertEqual(right.xz, marker_position(locator, 94, 55)[0])
        task.screenshot.assert_called_once()
        self.assertIsNone(scheduler._shiny_evidence)

    def test_nearby_field_badges_moving_together_remain_two_discoveries(self):
        task = Mock(tr=str, paused=True)
        scheduler = PatrolScheduler(task, self.plan)
        scheduler._started = 0.0
        scheduler.locator = MinimapLocator(self.plan.area, self.plan.origin)
        frame = cv2.imread(str(FIXTURES / "kibo/shiny_separate_pair.png"))
        assert frame is not None
        # Both move 30 px per scan. The new left badge is closest to the old right badge.
        for index in range(5):
            task.active_time.return_value = task.executor.method.frame_timestamp = 1 + index * 0.2
            scheduler.observe(np.roll(frame, 30 * index, axis=1), self.plan.origin)
        self.assertEqual(len(scheduler.discoveries.items), 2)
        self.assertTrue(all(item.source == "sighting" for item in scheduler.discoveries.items))

    def test_only_confirmed_field_badges_are_registered_and_drawn(self):
        task = Mock(tr=str, paused=True)
        scheduler = PatrolScheduler(task, self.plan)
        scheduler._started = 0.0
        scheduler.locator = MinimapLocator(self.plan.area, self.plan.origin)
        frame = np.zeros((540, 960, 3), np.uint8)
        first, second = (ShinyBadge(x, 411, 19, 21, 0.99, False) for x in (309, 353))
        with (
            patch("src.image.kibo_hunt.special_kibo_badges", side_effect=[[first], [], [first, second]]),
            patch("src.patrol.scheduler.draw_shiny_badges", return_value=frame) as draw,
        ):
            for seconds in (1.0, 1.2):
                task.active_time.return_value = seconds
                task.executor.method.frame_timestamp = seconds
                scheduler.observe(frame.copy(), self.plan.origin)
                self.assertFalse(scheduler.discoveries.items)
                task.screenshot.assert_not_called()
            task.active_time.return_value = 1.4
            task.executor.method.frame_timestamp = 1.4
            scheduler.observe(frame, self.plan.origin)
            self.assertEqual(len(scheduler.discoveries.items), 1)
            task.screenshot.assert_called_once()
            draw.assert_called_once_with(frame, (first,))

    def test_actual_hud_terrain_and_badge_feed_the_same_discovery(self):
        plan = self.store.create("Forest", 100000, 1000003)
        frame = np.zeros((1080, 1920, 3), np.uint8)
        mini = cv2.imread(str(FIXTURES / "map/forest_node_minimap.png"))
        assert mini is not None
        frame[35:211, 56:233] = mini
        badge = hunt_view(cv2.imread(str(FIXTURES / "kibo/shiny_field.jpg")))[268:325, 315:377]
        frame[56:122, 149:215] = cv2.resize(badge, (66, 66))
        task = Mock(tr=str)
        task.active_time.return_value = task.executor.method.frame_timestamp = 1.0
        scheduler = PatrolScheduler(task, plan)
        scheduler._started = 0.0
        scheduler.locator = MinimapLocator(plan.area, plan.origin)
        here = scheduler.locator.locate(frame)
        self.assertIsNotNone(here)
        scheduler.observe(frame, here)
        self.assertFalse(scheduler.discoveries.items)
        task.screenshot.assert_not_called()
        task.active_time.return_value = task.executor.method.frame_timestamp = 1.2
        scheduler.observe(frame.copy(), here)
        (item,) = scheduler.discoveries.items
        self.assertEqual(item.source, "minimap")
        self.assertGreater(math.dist(item.xz, here), 5)
        self.assertLess(math.dist(item.xz, here), 60)

        task.active_time.return_value = task.executor.method.frame_timestamp = 1.4
        scheduler.observe(frame.copy(), here)
        task.screenshot.assert_called_once()
        self.assertEqual(task.screenshot.call_args.args, ("shiny/patrol",))
        annotated = task.screenshot.call_args.kwargs["frame"]
        self.assertEqual(annotated.shape, frame.shape)
        self.assertFalse(np.array_equal(annotated, frame))
        np.testing.assert_array_equal(restore_shiny_badges(annotated, special_kibo_badges(frame)), frame)
        self.assertIsNone(scheduler._shiny_evidence)

    def test_editor_click_pan_zoom_reorder_height_and_reload(self):
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        tab = PatrolTab(self.store)
        self.addCleanup(tab.close)
        tab.resize(980, 720)
        tab.show()
        app.processEvents()
        canvas = tab.canvas
        canvas.fit()
        assert tab.plan is not None and canvas.plan is not None
        pos = QPointF(123, 119)

        def mouse(kind, position):
            button = Qt.MouseButton.LeftButton
            event = QMouseEvent(kind, position, position, button, button, Qt.KeyboardModifier.NoModifier)
            QApplication.sendEvent(canvas, event)

        anchor = canvas.native(pos)
        canvas.zoom_by(1.5, pos)
        self.assertLess((canvas.native(pos) - anchor).manhattanLength(), 1e-6)
        mouse(QEvent.Type.MouseButtonPress, pos)
        mouse(QEvent.Type.MouseMove, pos + QPointF(40, 20))
        mouse(QEvent.Type.MouseButtonRelease, pos + QPointF(40, 20))
        self.assertEqual(len(tab.plan.points), 2)
        self.assertNotEqual(canvas.native(pos), anchor)
        expected = tab.plan.area.projection.pixel_to_world(*canvas.native(pos).toTuple())
        mouse(QEvent.Type.MouseButtonPress, pos)
        mouse(QEvent.Type.MouseButtonRelease, pos)
        self.assertEqual(len(tab.plan.points), 3)
        self.assertLess(math.dist(tab.plan.points[-1].xz, expected), 1e-5)
        tab.coords[2].setValue(-9.5)
        self.assertEqual(canvas.plan.points[-1].height, -9.5)
        tab.up.click()
        self.assertEqual(canvas.plan.points[1].height, -9.5)
        self.assertEqual(canvas.plan.points[2], self.plan.points[1])
        tab.start_height.setText("-7.5")
        tab.start_height.editingFinished.emit()
        tab._refresh()
        self.assertEqual(tab.plan.start_height, -7.5)
        tab.start_height.clear()
        tab.start_height.editingFinished.emit()
        self.assertIsNone(tab.plan.start_height)
        self.assertEqual(tab.plan, self.store.load(self.plan.directory.name))
        progress = Progress(tab.plan, "running", 1, frozenset({0}), expected, (), 42)
        task = SimpleNamespace(enabled=True, progress=progress)
        tab.executor = Mock(current_task=task)
        tab.executor.get_task_by_class.return_value = task
        tab._sync()
        self.assertEqual(canvas.progress, progress)
        self.assertIn("1/3", tab.status.text())
        self.assertIn("预计完成", tab.status.text())
        self.assertEqual([tab.points.item(i).text()[0] for i in range(3)], ["✓", "▶", "·"])
        self.assertFalse(tab.remove.isEnabled())
        self.assertFalse(canvas.editable)
        self.assertFalse(canvas.grab().isNull())

    def test_rename_and_delete_use_themed_dialogs_and_clean_queue(self):
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        tab = PatrolTab(self.store)
        self.addCleanup(tab.close)
        tab.show()
        app.processEvents()
        key = self.plan.directory.name
        task = SimpleNamespace(
            enabled=False,
            running=False,
            progress=None,
            route_config_key="巡游队列",
            config={"巡游队列": [key, "other", key]},
        )
        tab.executor = Mock(current_task=None)
        tab.executor.get_task_by_class.return_value = task
        seen = []

        def respond(accept, new_name=None):
            dialog = next(d for d in tab.findChildren(Dialog) if d.isVisible())
            seen.append(dialog.title_label.text())
            if new_name:
                field = dialog.findChild(QLineEdit)
                assert field is not None
                field.setText(new_name)
            (dialog.ok_button if accept else dialog.cancel_button).click()

        QTimer.singleShot(0, lambda: respond(True, "Renamed"))
        tab.rename.click()
        self.assertEqual(self.store.load(key).name, "Renamed")
        with patch.object(self.store, "delete") as delete:
            QTimer.singleShot(0, lambda: respond(False))
            tab.delete.click()
            delete.assert_not_called()
            QTimer.singleShot(0, lambda: respond(True))
            tab.delete.click()
            delete.assert_called_once()
        self.assertEqual(seen, ["重命名", "删除巡游", "删除巡游"])
        self.assertEqual(task.config["巡游队列"], [key, "other", key])

    def flight(self):
        task = Mock(paused=False, tr=str)
        task._can_drive.return_value = True
        task._set_mounted.return_value = True
        task.teleport_to.return_value = SimpleNamespace(area_id=200000, x=self.x, z=self.z)
        task.active_time.side_effect = lambda: self.now
        self.now = 0.0
        self.frames = []
        self.held = set()
        self.presses = []

        def observed_team(_frame):
            slot = int(task.send_key.call_args.args[0]) if task.send_key.called else 3
            return True, slot - 1, 3

        self.enterContext(patch("src.patrol.scheduler.TeamManager.team_state", side_effect=observed_team))

        def down(key, **kwargs):
            self.presses.append(key)
            self.held.add(key)

        task.executor.interaction = SimpleNamespace(send_key_down=down, send_key_up=self.held.remove)
        self.position = self.plan.origin

        def locate(locator, frame, **kwargs):
            locator.position = self.position
            return self.position

        self.enterContext(patch("src.image.route_navigation.MinimapLocator.locate", locate))
        task._resting_position.side_effect = lambda locator: locator.locate(None)

        def loop(time_out, **kwargs):
            for _ in range(math.ceil(time_out * 10)):
                self.now += 0.1
                self.frames.append(task.progress)
                yield None

        task.loop = loop

        def follow(locator, poses, keys, flight, **kwargs):
            keys.set("w")
            locator.locate(None)
            self.now += 2
            self.position = poses[-1].xz
            locator.locate(None)

        task._follow_line.side_effect = follow
        scheduler = PatrolScheduler(task, self.plan)
        scheduler.detect = lambda frame: [(self.plan.points[0].xz, "minimap")]
        return scheduler

    def test_agent_releases_flight_keys_and_keeps_discovery_on_failure(self):
        self._run_failed_handoff(level_error=None)

    def test_patrol_still_hands_off_if_adjustment_fails(self):
        self._run_failed_handoff(level_error=MapUnavailableError("in combat"))

    def _run_failed_handoff(self, level_error):
        scheduler = self.flight()
        task = scheduler.task
        member = Member("patrol", self.plan.directory.name, options={"auto_catch": True})
        queue = Scheduler(State(Plan((member,), production=False)))
        task.queue_context = session = MemberSession(task, queue, queue.acquire(member.id, 1))
        session.should_yield = lambda **kwargs: False
        loop = task.loop
        task.loop = lambda time_out, **kw: range(3) if math.isinf(time_out) else loop(time_out, **kw)
        scheduler.detect = PatrolScheduler.detect.__get__(scheduler)
        badge = ShinyBadge(300, 200, 18, 20, 0.95, False)

        def set_max():
            self.assertFalse(self.held)
            self.assertIsNone(scheduler._shiny_evidence)
            self.assertEqual(len(scheduler.discoveries.items), 1)
            if level_error:
                raise level_error
            return 4

        task.set_max_world_level.side_effect = set_max

        def handoff(*_):
            self.assertFalse(self.held)
            task.set_max_world_level.assert_called_once_with()
            return False

        with (
            patch("src.route.settings.auto_world_level_enabled", return_value=True),
            patch("src.patrol.scheduler.ShinyConfirmation.scan", side_effect=lambda *_: (badge,) if self.held else ()),
            patch("src.patrol.scheduler.draw_shiny_badges"),
            patch("src.super_queue.shiny_agent.encounter.configured", return_value=object()),
            patch("src.super_queue.shiny_agent.encounter.catch_shiny", side_effect=handoff) as takeover,
        ):
            scheduler.execute()
        task.set_max_world_level.assert_called_once_with()
        takeover.assert_called_once()
        if level_error:
            task.log_warning.assert_called_once()
        self.assertEqual(task.progress.state, "completed")
        self.assertEqual(task.progress.completed, {0, 1})
        self.assertTrue(task.progress.discoveries)

    def test_start_height_overrides_launch_before_the_first_leg_including_zero(self):
        for height in (9, -4, 0, None):
            with self.subTest(height=height):
                scheduler = self.flight()
                scheduler.launch_height = 17
                scheduler.plan = replace(self.plan, start_height=height)
                scheduler.detect = lambda frame: ()
                scheduler.change_height = Mock()
                scheduler.go_to_start()
                scheduler.change_height.assert_called_once_with(17 if height is None else height)
                scheduler.task._follow_line.assert_not_called()

    def test_flight_switches_lifts_releases_and_reports_even_after_last_point(self):
        scheduler = self.flight()
        task = scheduler.task
        scheduler.execute()
        task.teleport_to.assert_called_once_with(200000, 2000001)
        task._ensure_airborne.assert_called_once()
        self.assertEqual(self.presses, ["space", "w", "space", "w", "ctrl"])
        self.assertFalse(self.held)
        self.assertEqual([c.args[0] for c in task.send_key.call_args_list][:3], ["1", "2", "3"])
        self.assertTrue(any(p.segment == 1 and p.completed == {0} and p.remaining > 0 for p in self.frames))
        result = task.progress
        self.assertEqual(result.state, "completed")
        doc = json.loads((result.report / "report.json").read_bytes())
        self.assertIsNotNone(result.started)
        self.assertIsNotNone(result.finished)
        self.assertEqual(result.started.isoformat(), doc["started"])
        self.assertEqual(result.finished.isoformat(), doc["finished"])
        self.assertEqual(doc["completed_segments"], [1, 2])
        self.assertEqual(len(doc["discoveries"]), 1)
        with Image.open(result.report / doc["map"]) as image:
            self.assertEqual(image.size, (1920, 1080))
            self.assertIn((255, 224, 77), {color for _, color in image.getcolors(1 << 20) or []})

    def test_switch_retries_the_same_slot_until_the_hud_changes(self):
        scheduler = self.flight()
        scheduler.segment = 0
        scheduler.position = self.plan.origin
        scheduler._arrived = True
        with patch(
            "src.patrol.scheduler.TeamManager.team_state",
            side_effect=[(True, 2, 3), (False, -1, 0), (True, 2, 3), (True, 0, 3), (True, 0, 3)],
        ):
            for tick in (0, 3, 6, 9, 9.1):
                self.now = tick
                scheduler.on_frame(object())
        self.assertEqual([c.args[0] for c in scheduler.task.send_key.call_args_list], ["1", "1", "2"])

    def test_cancellation_releases_keys_and_preserves_partial_report(self):
        scheduler = self.flight()
        task = scheduler.task
        scheduler.plan = replace(self.plan, options={"switch_interval": 0})

        def stop(locator, poses, keys, *args, **kwargs):
            keys.set("w")
            raise TaskDisabledException()

        task._follow_line.side_effect = stop
        with self.assertRaises(TaskDisabledException):
            scheduler.execute()
        self.assertFalse(self.held)
        task.send_key.assert_not_called()
        self.assertEqual(task.progress.state, "stopped")
        self.assertEqual(task.progress.completed, set())
        self.assertTrue((task.progress.report / "report.json").is_file())

    def test_descent_defers_switching_and_arrival_does_not_count_the_lift_twice(self):
        scheduler = self.flight()
        scheduler.plan = replace(self.plan, points=(PatrolPoint(self.x, self.z, -24),))
        switches = []
        scheduler.task.send_key.side_effect = lambda *a, **kw: switches.append(set(self.held))

        def hover(index, point):
            self.assertEqual(scheduler.task.progress.remaining, 0)
            scheduler.wait(0.3)

        scheduler.on_point = hover
        scheduler.execute()
        self.assertTrue(switches)
        self.assertFalse(any("ctrl" in keys for keys in switches))
        self.assertEqual(switches[-1], set())

    def test_lost_lift_fix_releases_then_only_holds_for_the_remaining_time(self):
        scheduler = self.flight()
        scheduler.locator = Mock(position=self.position)
        scheduler.locator.locate.side_effect = [self.position, self.position, None, *([self.position] * 10)]

        def recover(locator):
            self.assertFalse(self.held)
            self.now += 2.0
            return self.position

        scheduler.task._resting_position.side_effect = recover
        scheduler.change_height(-8)
        self.assertEqual(self.presses, ["ctrl", "ctrl"])
        self.assertAlmostEqual(self.now, 3, delta=0.1)
        self.assertFalse(self.held)
        self.assertIsNone(scheduler._lifting_until)

    def test_lost_lift_fix_cannot_resume_if_displaced_or_lost_again(self):
        for drift in (4, 0):
            with self.subTest(drift=drift):
                scheduler = self.flight()
                scheduler.locator = Mock(position=self.position)
                scheduler.locator.locate.return_value = None
                scheduler.task._resting_position.side_effect = lambda locator: (self.x + drift, self.z)
                with self.assertRaises(RouteNavigationError):
                    scheduler.change_height(8)
                scheduler.task._resting_position.assert_called_once()
                self.assertEqual(len(self.presses), 1 if drift else 2)
                self.assertFalse(self.held)

    def test_navigation_rechecks_coasting_distance_and_corrects_from_rest(self):
        scheduler = self.flight()
        scheduler.arrival_radius = 2
        task = scheduler.task
        task._follow_line.side_effect = lambda *a, **kw: RouteNavigationMixin._follow_line(task, *a, **kw)
        stops = []

        def coast(locator):
            if stops:
                self.assertFalse(self.held)
                self.position = self.position[0] + 1, self.z
            stops.append(self.position)
            return locator.locate(None)

        task._resting_position.side_effect = coast

        def loop(time_out, **kwargs):
            for _ in range(math.ceil(time_out * 10)):
                self.now += 0.1
                if "w" in self.held:
                    self.position = (min(self.x + 18, self.position[0] + 0.8), self.z)
                yield None

        task.loop = loop
        scheduler.plan = replace(self.plan, points=self.plan.points[:1])
        heading = (90 + self.plan.area.projection.rotation_deg) % 360
        with (
            patch("src.route.navigation.minimap_heading", return_value=heading),
            patch("src.patrol.scheduler.minimap_heading", return_value=heading),
        ):
            scheduler.execute()
        self.assertGreaterEqual(len(stops), 3)
        self.assertLess(stops[1][0], self.plan.points[0].x - 2)
        self.assertLessEqual(math.dist(self.position, self.plan.points[0].xz), 2)
        self.assertFalse(self.held)

    def test_patrol_allows_coasting_but_still_settles_before_point_actions(self):
        scheduler = self.flight()
        task = scheduler.task
        scheduler.on_point = Mock()
        scheduler.plan = replace(self.plan, points=self.plan.points[:1])

        def stop_short(locator, poses, keys, flight, **kwargs):
            self.assertEqual(kwargs["arrival_radius"], 6)
            keys.set("w")
            self.position = (self.x + 12, self.z)

        def settle(locator):
            self.assertFalse(self.held)
            return locator.locate(None)

        task._follow_line.side_effect = stop_short
        task._resting_position.side_effect = settle
        scheduler.execute()
        task._follow_line.assert_called_once()
        self.assertEqual(task._resting_position.call_count, 2)
        scheduler.on_point.assert_called_once_with(0, self.plan.points[0])
        self.assertEqual(self.presses, ["space", "w", "space"])
        self.assertEqual(task.progress.position, (self.x + 12, self.z))

    def test_blocked_leg_realigns_from_fresh_fix_without_repeating_previous_points(self):
        scheduler = self.flight()
        task = scheduler.task
        follow = task._follow_line.side_effect
        scheduler.on_point = Mock()
        scheduler.change_height = Mock()
        stopped = self.x + 18, self.z + 2

        def block_once(locator, poses, keys, flight, **kwargs):
            if task._follow_line.call_count == 2:
                keys.set("w")
                self.position = stopped
                raise RoutePathBlocked("tree")
            if task._follow_line.call_count == 3:
                self.assertFalse(self.held)
                self.assertEqual(poses[0].xz, stopped)
                self.assertEqual(task.progress.completed, {0})
            follow(locator, poses, keys, flight, **kwargs)

        task._follow_line.side_effect = block_once
        scheduler.execute()
        task.teleport_to.assert_called_once()
        self.assertEqual(task._follow_line.call_count, 3)
        self.assertEqual(scheduler.change_height.call_args_list, [call(12), call(6), call(8), call(-3)])
        self.assertEqual(scheduler.on_point.call_args_list, [call(i, p) for i, p in enumerate(self.plan.points)])
        self.assertEqual(task.progress.completed, {0, 1})
        self.assertFalse(self.held)

    def test_early_exit_brakes_measured_glide_before_waiting_for_rest_and_retrying(self):
        scheduler = self.flight()
        task = scheduler.task
        scheduler.plan = replace(self.plan, points=self.plan.points[:1])
        task._resting_position.side_effect = lambda locator: RouteNavigationMixin._resting_position(task, locator)
        follow = task._follow_line.side_effect
        loop = task.loop
        gliding = False

        def block_once(locator, poses, keys, *args, **kwargs):
            nonlocal gliding
            if task._follow_line.call_count == 1:
                keys.set("w")
                gliding = True
                raise RoutePathBlocked("unexpected exit in flight")
            self.assertFalse(gliding)
            self.assertFalse(self.held)
            self.assertEqual(poses[0].xz, self.position)
            self.assertGreater(self.position[0], self.x)
            follow(locator, poses, keys, *args, **kwargs)

        def coast(*args, **kwargs):
            for frame in loop(*args, **kwargs):
                if gliding:
                    self.position = (self.position[0] + 0.6, self.z)
                yield frame

        def brake(seconds):
            nonlocal gliding
            self.assertEqual(self.held, {"s"})
            self.assertLessEqual(seconds, 0.2)
            gliding = False

        task.loop = coast
        task.sleep.side_effect = brake
        task._follow_line.side_effect = block_once
        heading = (90 + self.plan.area.projection.rotation_deg) % 360
        with patch("src.patrol.scheduler.minimap_heading", return_value=heading):
            scheduler.execute()
        self.assertEqual(self.presses, ["space", "w", "s", "space", "w", "space"])
        self.assertFalse(self.held)
        self.assertEqual(task.progress.completed, {0})

    def test_braking_needs_continuous_fixes_visible_camera_and_focus(self):
        scheduler = self.flight()
        locator = Mock(area=self.plan.area)
        locator.locate.side_effect = lambda frame: (self.x + 6 * self.now, self.z)
        with patch("src.patrol.scheduler.minimap_heading", return_value=None):
            scheduler._brake_glide(locator)
        with patch("src.patrol.scheduler.minimap_heading", return_value=0):
            locator.locate.side_effect = lambda frame: (
                None if round(self.now * 10) % 2 else (self.x + 6 * self.now, self.z)
            )
            scheduler._brake_glide(locator)
            locator.locate.side_effect = lambda frame: (self.x, self.z)
            scheduler._brake_glide(locator)
            scheduler.task._can_drive.return_value = False
            with self.assertRaises(RouteNavigationError):
                scheduler._brake_glide(locator)
        self.assertFalse(self.presses)

    def test_retry_budget_never_accepts_a_distant_fix_or_repeats_a_lift(self):
        scheduler = self.flight()
        task = scheduler.task
        scheduler.on_point = Mock()
        task._follow_line.side_effect = RoutePathBlocked("tree")
        scheduler.execute()
        self.assertEqual(task._follow_line.call_count, 3)
        self.assertEqual(self.presses, ["space", "space"])
        scheduler.on_point.assert_not_called()
        self.assertFalse(self.held)
        self.assertEqual(task.progress.state, "completed")
        self.assertEqual(task.progress.completed, set())
        self.assertIsNone(task.progress.segment)
        self.assertEqual(scheduler.remaining_seconds(), 0)
        task.log_warning.assert_called_once()
        self.assertIn("tree", task.log_warning.call_args.args[0])
        self.assertEqual(load_report(task.progress.report).blocked_segments, ((0, task.log_warning.call_args.args[0]),))
        tab = self._show_patrol(self.plan)
        self._finish_report_load(tab)
        self.assertIn("因受阻跳过", tab.status.text())
        self.assertIn("tree", tab.status.text())

    def test_patrol_skips_remaining_points_and_starts_the_next_subroute(self):
        scheduler = self.flight()
        key = self.plan.directory.name
        scheduler.plan = self.store.merge("Two", [key, key])
        task = scheduler.task
        scheduler.on_point = Mock()
        follow = task._follow_line.side_effect

        def blocked(*args, **kwargs):
            if scheduler.subroute == 0:
                raise RoutePathBlocked("tree")
            follow(*args, **kwargs)

        task._follow_line.side_effect = blocked
        scheduler.execute()
        self.assertEqual(task.teleport_to.call_count, 2)
        self.assertEqual(task._follow_line.call_count, 5)
        self.assertEqual([c.args[0] for c in scheduler.on_point.call_args_list], [2, 3])
        self.assertEqual(task.progress.completed, {2, 3})
        self.assertEqual(scheduler.remaining_seconds(), 0)
        self.assertFalse(self.held)
        task.log_warning.assert_called_once()

    def test_patrol_does_not_skip_on_point_failures(self):
        scheduler = self.flight()
        scheduler.on_point = Mock(side_effect=RoutePathBlocked("action"))
        with self.assertRaisesRegex(RoutePathBlocked, "action"):
            scheduler.execute()
        scheduler.task.log_warning.assert_not_called()
        self.assertEqual(scheduler.task.progress.state, "failed")

    def test_blocked_patrol_yields_and_resumes_without_completing_skipped_points(self):
        key = self.plan.directory.name
        plan = self.store.merge("Two", [key, key])
        scheduler = self.flight()
        scheduler.plan = plan
        task = scheduler.task
        member = Member("patrol", plan.directory.name, retries=0)
        queue = Scheduler(State(Plan((member,), production=False)))
        run = queue.acquire(member.id, 1)
        task.queue_context = session = MemberSession(task, queue, run)
        session.should_yield = lambda *, allow_preemption=True: allow_preemption
        follow = task._follow_line.side_effect

        def blocked(locator, poses, keys, *args, **kwargs):
            if scheduler.segment == 1:
                keys.set("w")
                raise RoutePathBlocked("tree")
            follow(locator, poses, keys, *args, **kwargs)

        task._follow_line.side_effect = blocked
        scheduler.execute()
        self.assertFalse(self.held)
        self.assertEqual(task.progress.state, "yielded")
        self.assertEqual(task.progress.completed, {0})
        assert isinstance(session.result, Yield)
        queue.apply(run, session.result, 2)
        task.queue_context = MemberSession(task, queue, queue.acquire(member.id, 3))
        task._follow_line.side_effect = follow
        self.position = plan.origin
        resumed = PatrolScheduler(task, plan)
        resumed.detect = lambda frame: ()
        resumed.execute()
        self.assertEqual(task.teleport_to.call_count, 2)
        self.assertEqual(task.progress.completed, {0, 2, 3})
        self.assertEqual(resumed.remaining_seconds(), 0)
        task.log_warning.assert_called_once()
        report = load_report(task.progress.report)
        self.assertEqual(report.completed, {0, 2, 3})
        self.assertEqual(report.blocked_segments, ((1, task.log_warning.call_args.args[0]),))

    def test_no_navigation_retry_after_loss_of_control_or_failed_release(self):
        for error in (RouteInputReleaseError("release"), RoutePathBlocked("blocked")):
            with self.subTest(error=error):
                scheduler = self.flight()
                task = scheduler.task

                def fail(locator, poses, keys, *args, **kwargs):
                    keys.set("w")
                    if isinstance(error, RoutePathBlocked):
                        task._can_drive.return_value = False
                    raise error

                task._follow_line.side_effect = fail
                expected = RouteNavigationError if isinstance(error, RoutePathBlocked) else RouteInputReleaseError
                with self.assertRaises(expected):
                    scheduler.execute()
                task._follow_line.assert_called_once()
                self.assertFalse(self.held)

    def test_lost_minimap_does_not_restart_movement_until_the_position_is_confirmed(self):
        scheduler = self.flight()
        task = scheduler.task
        task._follow_line.side_effect = RouteNavigationError("lost fix")
        task._resting_position.side_effect = [
            self.position,
            RouteNavigationError("moving"),
            RouteNavigationError("lost"),
        ]
        with self.assertRaisesRegex(RouteNavigationError, "lost"):
            scheduler.execute()
        task._follow_line.assert_called_once()
        self.assertEqual(task.progress.completed, set())
        self.assertFalse(self.held)

    def test_teleport_rechecks_late_arrivals_with_the_strict_spawn_radius(self):
        for drift, expected in ((0.33, 1), (4, 2)):
            with self.subTest(drift=drift):
                scheduler = self.flight()
                task = scheduler.task
                self.position = self.x + drift, self.z
                task.teleport_to.side_effect = [MapArrivalTimeout("late"), task.teleport_to.return_value]
                scheduler.execute()
                self.assertEqual(task.teleport_to.call_count, expected)
                task._return_map_hud.assert_called_once()
                task._set_mounted.assert_called_once()

    def test_only_transient_teleport_errors_retry_and_only_once(self):
        for error, attempts in ((MapUnavailableError, 2), (MapLockedError, 1), (WaypointLockedError, 1)):
            with self.subTest(error=error):
                scheduler = self.flight()
                task = scheduler.task
                task.teleport_to.side_effect = error("unavailable")
                with self.assertRaises(error):
                    scheduler.execute()
                self.assertEqual(task.teleport_to.call_count, attempts)
                task._set_mounted.assert_not_called()
                self.assertFalse(self.held)

    def interrupted_task(self, plan, *, failure=TaskDisabledException):
        task = self.flight().task
        task.single_route_key = plan.directory.name
        task.single_kind = "patrol"
        task.run_patrol = SuperQueueTask.run_patrol.__get__(task)
        task._watch_frames.return_value = nullcontext()
        self.enterContext(patch.object(PatrolScheduler, "detect", return_value=()))
        self.enterContext(patch.object(PatrolScheduler, "on_point", task.arrived))
        follow = task._follow_line.side_effect

        def stop_on_last_leg(locator, poses, keys, flight, **kwargs):
            if task._follow_line.call_count >= len(plan.points):
                keys.set("w")
                raise failure("interrupted")
            follow(locator, poses, keys, flight, **kwargs)

        task._follow_line.side_effect = stop_on_last_leg
        with self.assertRaises(failure):
            SuperQueueTask._single(task, task.single_route_key)
        self.assertFalse(self.held)
        self.assertEqual(task.progress.completed, set(range(len(plan.points) - 1)))
        self.assertEqual(task.progress.state, "stopped" if failure is TaskDisabledException else "failed")
        task._follow_line.side_effect = follow
        task.reset_mock()
        self.presses.clear()
        return task

    def test_due_promise_waits_for_subroute_and_resume_skips_completed_flight(self):
        key = self.plan.directory.name
        plan = self.store.merge("Two", [key, key])
        scheduler = self.flight()
        scheduler.plan = plan
        task = scheduler.task
        task.skip_id = ""
        task.blocked = set()
        member = Member("patrol", plan.directory.name)
        queue = Scheduler(State(Plan((member,), production=True)))
        queue.apply(queue.acquire(PRODUCTION.id, 0), Defer(5, {}), 0)
        run = queue.acquire(member.id, 1)
        task.queue_context = session = MemberSession(task, queue, run)
        with patch("src.tasks.queue_members.time") as clock:
            clock.time.return_value = 6
            scheduler.execute()
        self.assertEqual(task.progress.completed, {0, 1})
        self.assertEqual(task.progress.state, "yielded")
        assert isinstance(session.result, Yield)
        queue.apply(run, session.result, 6)
        self.assertEqual(queue.select(6), PRODUCTION.id)
        queue.apply(queue.acquire(PRODUCTION.id, 6), Done(), 7)
        self.assertEqual(queue.select(7), member.id)

        resumed = PatrolScheduler(task, plan)
        resumed.detect = lambda frame: ()
        task.queue_context = MemberSession(task, queue, queue.acquire(member.id, 7))
        self.position = plan.origin
        resumed.execute()
        self.assertEqual(task.progress.state, "completed")
        self.assertEqual(task.teleport_to.call_count, 2)
        self.assertEqual(task._follow_line.call_count, 4)
        self.assertEqual(task.progress.completed, {0, 1, 2, 3})

    def test_manual_skip_still_stops_after_a_patrol_point(self):
        scheduler = self.flight()
        task = scheduler.task
        member = Member("patrol", self.plan.directory.name)
        queue = Scheduler(State(Plan((member,))))
        run = queue.acquire(member.id, 1)
        task.queue_context = MemberSession(task, queue, run)
        task.skip_id = run.id
        scheduler.execute()
        self.assertEqual(task.progress.completed, {0})
        task._follow_line.assert_called_once()

    def test_stopped_or_failed_patrol_always_restarts_from_first_subroute(self):
        key = self.plan.directory.name
        plan = self.store.merge("Two", [key, key])
        for failure in (TaskDisabledException, RouteNavigationError):
            with self.subTest(failure=failure):
                task = self.interrupted_task(plan, failure=failure)
                previous_report = task.progress.report
                self.position = plan.origin
                SuperQueueTask._single(task, task.single_route_key)
                task.get_player_position.assert_not_called()
                self.assertEqual(task.teleport_to.call_count, 2)
                self.assertEqual(task.arrived.call_args_list, [call(i, p) for i, p in enumerate(plan.points)])
                self.assertNotEqual(previous_report, task.progress.report)
                doc = json.loads((task.progress.report / "report.json").read_bytes())
                self.assertNotIn("resumed_from", doc)
                self.assertEqual(doc["completed_segments"], [1, 2, 3, 4])

    def test_edited_patrol_cannot_reuse_an_old_interruption(self):
        task = self.interrupted_task(self.plan)
        edited = self.store.update(self.plan, start_height=3)
        self.position = self.plan.origin
        SuperQueueTask._single(task, task.single_route_key)
        task.get_player_position.assert_not_called()
        task.teleport_to.assert_called_once()
        self.assertEqual(task.arrived.call_args_list, [call(i, p) for i, p in enumerate(edited.points)])

    def test_editor_runs_a_new_patrol_after_stop(self):
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        task = self.interrupted_task(self.plan)
        task.enabled = False
        task.running = False
        tab = PatrolTab(self.store)
        self.addCleanup(tab.close)
        tab.executor = Mock(current_task=None, current_job=None, exclusive_owner=None, onetime_tasks=[])
        tab.executor.get_task_by_class.return_value = task
        tab.show()
        app.processEvents()
        self.assertEqual(tab.run_button.text(), "运行巡游")
        with patch("src.gui.patrol_tab.start_single_route") as start:
            tab.run_button.click()
            start.assert_called_once_with(task, tab, self.plan.directory.name, kind="patrol")
            self.assertIsNone(task.progress)

    def test_editor_waits_for_the_patrol_report_before_allowing_a_new_run(self):
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        task = SimpleNamespace(enabled=False, running=True, single_kind="patrol", progress=None)
        tab = PatrolTab(self.store)
        self.addCleanup(tab.close)
        tab.executor = Mock(current_task=None, current_job=None, exclusive_owner=None, onetime_tasks=[task])
        tab.executor.get_task_by_class.return_value = task
        tab.show()
        app.processEvents()
        with patch("src.gui.patrol_tab.start_single_route") as start, patch("src.gui.patrol_tab.stop_task"):
            self.assertFalse(tab.remove.isEnabled())
            tab.run_button.click()
            start.assert_not_called()
            task.running = False
            task.single_kind = ""
            tab._sync()
            tab.run_button.click()
            start.assert_called_once_with(task, tab, self.plan.directory.name, kind="patrol")

    def test_subroutes_merge_import_cross_map_execution_and_reports(self):
        first = self.store.update(self.plan, start_height=8, options={"switch_interval": 2})
        second = self.store.create("Forest", 100000, 1000003)
        fx, fz = second.origin
        second = self.store.update(
            second,
            start_height=-3,
            options={"switch_interval": 0},
            points=(PatrolPoint(fx + 14, fz + 6, 4, {"wait": 2}),),
        )
        merged = self.store.merge("Combined", [first.directory.name, second.directory.name])
        self.assertTrue(merged.is_multi)
        self.assertEqual(len(merged.subroutes), 2)
        self.assertEqual(merged.areas, (200000, 100000))
        self.assertEqual([s.name for s in merged.subroutes], ["Test", "Forest"])
        self.assertEqual([s.start_height for s in merged.subroutes], [8, -3])
        self.assertEqual([s.options["switch_interval"] for s in merged.subroutes], [2, 0])
        self.assertAlmostEqual(merged.distance, first.distance + second.distance)
        self.assertEqual(self.store.load(merged.directory.name), merged)
        # Legacy single-subroute patrol still round-trips as flat v1 JSON.
        raw_legacy = json.loads((first.directory / "patrol.json").read_text(encoding="utf-8"))
        self.assertNotIn("subroutes", raw_legacy)
        self.assertEqual(raw_legacy["area"], 200000)

        # Importing appends subroutes without modifying source patrols.
        imported = self.store.import_subroutes(first, [second.directory.name])
        self.assertEqual(len(imported.subroutes), 2)
        self.assertEqual(self.store.load(second.directory.name), second)

        # Invalid mixed or empty subroutes are rejected on parse/publish.
        with self.assertRaises(ValueError):
            self.plan.parse(
                self.plan.directory,
                json.dumps(
                    {
                        "version": 1,
                        "name": "Bad",
                        "area": 200000,
                        "waypoint": 2000001,
                        "points": [],
                        "subroutes": [{"area": 200000, "waypoint": 2000001, "points": []}],
                    }
                ),
            )
        with_empty = self.store.update(
            merged, subroutes=(*merged.subroutes, PatrolSubroute(100000, 1000003, (), "Empty"))
        )
        self.assertFalse(with_empty.runnable)
        with self.assertRaises(ValueError):
            package.build_package(with_empty.directory, package.suggest_manifest(with_empty.directory, "patrol"))
        merged = self.store.update(with_empty, subroutes=merged.subroutes)

        # Multi-subroute cross-map execution teleports to each start, separates tracks and discoveries, and writes per-area maps.
        scheduler = self.flight()
        scheduler.plan = merged
        task = scheduler.task
        task.teleport_to.side_effect = [
            SimpleNamespace(area_id=200000, x=self.x, z=self.z),
            SimpleNamespace(area_id=100000, x=fx, z=fz),
        ]
        # Same world coordinates on different maps must NOT be deduplicated.
        scheduler.detect = lambda frame: [((100.0, 200.0), "minimap")]
        scheduler.execute()
        self.assertEqual(task.teleport_to.call_args_list, [call(200000, 2000001), call(100000, 1000003)])
        self.assertEqual(len(scheduler.tracks), 2)
        self.assertEqual([area_id for area_id, _ in scheduler.tracks], [200000, 100000])
        self.assertEqual(len(task.progress.discoveries), 2)
        self.assertEqual([d.area_id for d in task.progress.discoveries], [200000, 100000])
        report_dir = task.progress.report
        doc = json.loads((report_dir / "report.json").read_bytes())
        self.assertEqual(doc["completed_segments"], [1, 2, 3])
        self.assertEqual(set(doc["maps"]), {"200000", "100000"})
        for filename in ("map.png", "map_200000.png", "map_100000.png"):
            with Image.open(report_dir / filename) as img:
                self.assertEqual(img.size, (1920, 1080))

        # Workshop packaging preserves subroutes summary and generates a 960x540 composite cover.
        archive = package.build_package(merged.directory, package.suggest_manifest(merged.directory, "patrol"))
        details = package.inspect_package(archive)
        self.assertEqual(len(details["manifest"]["route"]["subroutes"]), 2)
        self.assertIn("、", details["manifest"]["route"]["area_name"])
        with Image.open(BytesIO(details["cover"])) as cover:
            self.assertEqual(cover.size, (960, 540))

    def _write_report(self, plan, name, **fields):
        folder = Path("user_data/reports/patrol") / name
        folder.mkdir(parents=True)
        doc = {"patrol": plan.document(), "status": "completed", **fields}
        (folder / "report.json").write_bytes(json.dumps(doc).encode())
        return folder

    def test_latest_report_uses_full_start_time_and_rechecks_changed_files(self):
        started = "2026-12-20T12:00:00"
        self._write_report(self.plan, "20261220-120000-ffffffff", started=started + ".100+08:00")
        latest = self._write_report(self.plan, "20261220-120000-00000000", started=started + ".900+08:00")
        self.assertEqual(latest_report(self.plan).report, latest)
        # A different UTC offset can put the older flight in a later local-time folder.
        self._write_report(self.plan, "20261220-130000-east", started="2026-12-20T13:00:00+10:00")
        self.assertEqual(latest_report(self.plan).report, latest)
        legacy = self._write_report(self.plan, "20261221-120000-legacy")
        self.assertEqual(latest_report(self.plan).report, legacy)
        (legacy / "report.json").write_bytes(b"{")
        self.assertEqual(latest_report(self.plan).report, latest)

    def test_latest_report_skips_overflowing_coordinates_and_discoveries(self):
        latest = self._write_report(self.plan, "20261220-120000-valid")
        bad = self._write_report(self.plan, "20261220-120001-a", position=[10**400, 0])
        with self.assertRaises(ValueError):
            load_report(bad)
        self._write_report(
            self.plan,
            "20261220-120002-b",
            discoveries=[{"xz": [1, 2], "source": "minimap", "segment": 1, "seconds": 10**400}],
        )
        self.assertEqual(latest_report(self.plan).report, latest)

    def _show_patrol(self, plan):
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        tab = PatrolTab(self.store)
        self.addCleanup(tab.close)
        task = SimpleNamespace(enabled=False, running=False, progress=None)
        tab.executor = Mock(current_task=None, current_job=None, exclusive_owner=None, onetime_tasks=[])
        tab.executor.get_task_by_class.return_value = task
        tab.resize(980, 720)
        tab.show()
        tab.plans.setCurrentIndex(tab.plans.findData(plan.directory.name))
        app.processEvents()
        return tab

    def _finish_report_load(self, tab):
        if tab._report_future is not None:
            tab._report_future.result(timeout=5)
        tab._sync()

    def test_patrol_tab_restores_the_latest_matching_report_after_restart(self):
        started = datetime.now().astimezone()
        point = self.plan.points[0]
        save_report(
            Progress(self.plan, "completed", None, frozenset({0, 1}), point.xz, (), None),
            started,
            12.0,
            [self.plan.origin, point.xz],
        )
        discovery = Discovery(point.xz, "minimap", 1, 4.5, self.plan.area_id, 1, 30.0)
        latest = save_report(
            Progress(self.plan, "stopped", 1, frozenset({0}), self.plan.origin, (discovery,), None, subroute=0),
            started + timedelta(seconds=1),
            20.0,
            [self.plan.origin],
        )
        other = self.store.create("Other", 100000, 1000003)
        ox, oz = other.origin
        other = self.store.update(other, points=(PatrolPoint(ox + 10, oz),))
        save_report(
            Progress(other, "completed", None, frozenset({0}), None, (), None),
            started + timedelta(seconds=2),
            3.0,
            [],
        )
        loaded = load_report(latest)
        self.assertEqual(loaded.state, "stopped")
        self.assertEqual(loaded.segment, 1)
        self.assertEqual(loaded.completed, {0})
        self.assertEqual(loaded.discoveries, (discovery,))
        self.assertEqual(loaded.subroute, 0)
        self.assertEqual(loaded.report, latest)
        self.assertEqual(loaded.started, started + timedelta(seconds=1))
        self.assertIsNotNone(loaded.finished)

        # Reports written before the subroute field was added still reconstruct from the segment.
        doc = json.loads((latest / "report.json").read_bytes())
        doc.pop("subroute")
        (latest / "report.json").write_bytes(json.dumps(doc).encode())
        self.assertEqual(load_report(latest).subroute, 0)

        tab = self._show_patrol(self.plan)
        self._finish_report_load(tab)
        self.assertEqual(tab.canvas.progress, tab.report)
        assert tab.canvas.progress is not None
        self.assertEqual(tab.canvas.progress.report, latest.absolute())
        self.assertEqual(tab.canvas.progress.completed, {0})
        self.assertIn("已停止", tab.status.text())
        self.assertIn("1/2", tab.status.text())
        self.assertIn(f"开始 {(started + timedelta(seconds=1)).strftime('%Y-%m-%d %H:%M:%S')}", tab.status.text())
        self.assertIn(f"结束 {loaded.finished.strftime('%Y-%m-%d %H:%M:%S')}", tab.status.text())
        self.assertIn("巡游报告", tab.hint.text())
        self.assertFalse(tab.canvas.grab().isNull())

    def test_restored_report_fits_discoveries_and_preserves_selection_during_delete(self):
        first = self.store.create("Alpha", 100000, 1000003)
        x, z = first.origin
        first = self.store.update(first, points=(PatrolPoint(x + 12, z),))
        second = self.store.create("Beta", 100000, 1000003)
        second = self.store.update(second, points=(PatrolPoint(x + 10, z),))
        plan = self.store.merge("Combined", [first.directory.name, second.directory.name])
        marker = first.area.projection.pixel_to_world(100, 100)
        self._write_report(
            plan,
            "20261220-120000-report",
            subroute=2,
            completed_segments=[1, 2],
            discoveries=[{"xz": marker, "source": "minimap", "segment": 1, "seconds": 1.5}],
        )
        tab = self._show_patrol(plan)
        self._finish_report_load(tab)
        self.assertEqual(tab.subroute_index, 1)
        self.assertTrue(tab.canvas.rect().contains(tab.canvas.to_screen(marker).toPoint()))
        tab.subroutes.setCurrentIndex(0)
        tab.hide()
        tab.show()
        self._finish_report_load(tab)
        self.assertEqual(tab.subroute_index, 0)
        self.assertTrue(tab.canvas.rect().contains(tab.canvas.to_screen(marker).toPoint()))
        tab.canvas.zoom_by(1.5)
        zoom = tab.canvas.zoom
        seen = []

        def confirm():
            dialog = next(d for d in tab.findChildren(Dialog) if d.isVisible())
            tab.timer.timeout.emit()
            seen.append((dialog.message_label.text(), tab.subroute_index, tab.canvas.zoom))
            # Even a selection change inside the nested event loop must not retarget the deletion.
            tab.subroutes.setCurrentIndex(1)
            dialog.ok_button.click()

        QTimer.singleShot(0, confirm)
        tab.remove_subroute.click()
        self.assertIn("Alpha", seen[0][0])
        self.assertEqual(seen[0][1:], (0, zoom))
        self.assertEqual([s.name for s in self.store.load(plan.directory.name).subroutes], ["Beta"])
        tab._sync()
        self.assertIsNone(tab.canvas.progress)

    def test_late_report_respects_manual_map_selection_but_live_progress_still_follows(self):
        other = self.store.create("Other", 100000, 1000003)
        x, z = other.origin
        other = self.store.update(other, points=(PatrolPoint(x + 15, z + 5),))
        plan = self.store.merge("Multi", [self.plan.directory.name, other.directory.name])
        tab = self._show_patrol(plan)
        pending = Future()
        with patch("src.gui.patrol_tab._REPORT_POOL.submit", return_value=pending):
            tab._select()
        self._select_map(tab, other.area_id)
        folder = self._write_report(plan, "20261220-120000-legacy", completed_segments=[1, 2], position=plan.origin)
        report = replace(load_report(folder), plan=plan)
        self.assertEqual(report.subroute, 0)
        pending.set_result(report)
        tab._sync()
        self.assertEqual(tab.subroute_index, 1)
        self.assertEqual(tab.canvas.area.id, other.area_id)
        self.assertIsNone(tab.canvas.progress.position_on(other.area_id))
        with patch.object(tab.canvas, "to_screen", wraps=tab.canvas.to_screen) as project:
            tab.canvas.grab()
            self.assertNotIn(call(plan.origin), project.call_args_list)
        # The queue can still be busy after the patrol has ended.
        tab.task.running = True
        tab.task.progress = report
        tab._sync()
        self.assertEqual(tab.subroute_index, 1)
        tab.task.progress = replace(report, state="running", report=None)
        tab._sync()
        self.assertEqual(tab.subroute_index, 0)
        self.assertEqual(tab.canvas.progress.position_on(plan.area_id), plan.origin)
        tab.task.running = False
        tab.task.progress = report
        tab._sync()
        tab.subroutes.setCurrentIndex(1)
        tab._sync()
        self.assertEqual(tab.subroute_index, 1)

    def test_cancel_before_first_update_keeps_the_last_successfully_saved_report(self):
        self._write_report(self.plan, "20261220-120000-first", status="stopped")
        tab = self._show_patrol(self.plan)
        self._finish_report_load(tab)
        self.assertEqual(tab.canvas.progress.state, "stopped")
        old = tab.canvas.progress
        pending = Future()
        pending.set_running_or_notify_cancel()
        with patch("src.gui.patrol_tab._REPORT_POOL.submit", return_value=pending):
            tab._select()
        folder = self._write_report(self.plan, "20261220-130000-second", completed_segments=[1, 2])
        task = tab.task
        task.progress = replace(load_report(folder), plan=self.plan)
        tab._sync()
        self.assertEqual(tab.canvas.progress.report, folder)
        pending.set_result(old)

        def start(task, *args, **kwargs):
            task.running = True

        with patch("src.gui.patrol_tab.start_single_route", side_effect=start):
            tab.run_button.click()
        self.assertIsNone(tab.canvas.progress)
        task.running = False
        tab._sync()
        self.assertEqual(tab.canvas.progress.report, folder)
        with patch.object(tab, "_open") as opened:
            tab.reports.click()
            opened.assert_called_once_with(folder)

    def test_report_lookup_runs_off_thread_and_discards_results_after_edit(self):
        self._write_report(self.plan, "20261220-120000-report")
        gui = get_ident()
        started, release = Event(), Event()

        def lookup(*args, **kwargs):
            self.assertNotEqual(get_ident(), gui)
            started.set()
            self.assertTrue(release.wait(5))
            return latest_report(*args, **kwargs)

        with patch("src.gui.patrol_tab.latest_report", side_effect=lookup):
            try:
                tab = self._show_patrol(self.plan)
                self.assertTrue(started.wait(5))
                pending = tab._report_future
                tab._save(0, name="Edited")
            finally:
                release.set()
            self.assertIsNotNone(pending.result(timeout=5))
        tab._sync()
        self.assertIsNone(tab.report)
        self.assertIsNone(tab.canvas.progress)

    def test_patrol_tab_subroute_management_and_live_progress_switch(self):
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        other = self.store.create("Other", 100000, 1000003)
        ox, oz = other.origin
        other = self.store.update(other, points=(PatrolPoint(ox + 15, oz + 5),))
        merged = self.store.merge("Multi", [self.plan.directory.name, other.directory.name])
        tab = PatrolTab(self.store)
        self.addCleanup(tab.close)
        tab.resize(980, 720)
        tab.show()
        tab._refresh(merged.directory.name)
        app.processEvents()
        self.assertEqual(tab.subroutes.count(), 2)
        self.assertEqual(tab.points.count(), 2)
        self.assertEqual(tab.areas.currentData(), 200000)
        tab.subroutes.setCurrentIndex(1)
        app.processEvents()
        self.assertEqual(tab.points.count(), 1)
        self.assertEqual(tab.areas.currentData(), 100000)
        tab.subroute_up.click()
        app.processEvents()
        self.assertEqual(tab.subroute_index, 0)
        self.assertEqual(self.store.load(merged.directory.name).subroutes[0].area_id, 100000)
        reloaded = self.store.load(merged.directory.name)
        progress = Progress(reloaded, "running", 1, frozenset({0}), self.plan.origin, (), 30, subroute=1)
        task = SimpleNamespace(enabled=True, progress=progress)
        tab.executor = Mock(current_task=task)
        tab.executor.get_task_by_class.return_value = task
        tab._sync()
        self.assertEqual(tab.subroute_index, 1)
        self.assertEqual(tab.areas.currentData(), 200000)
        self.assertIn("子路线 2/2", tab.status.text())
        self.assertFalse(tab.canvas.grab().isNull())

    def _select_map(self, tab, area_id):
        self.assertTrue(tab.areas.isEnabled())
        index = tab.areas.findData(area_id)
        self.assertGreaterEqual(index, 0)
        tab.areas.setCurrentIndex(index)
        tab.areas.activated.emit(index)

    def test_patrol_creation_dialogs_use_all_departures_and_preserve_defaults_by_id(self):
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        tab = PatrolTab(self.store)
        self.addCleanup(tab.close)
        tab.show()
        app.processEvents()
        available = {area.id for area in map_catalog().values() if departures(area)}

        def choose_forest(dialog):
            areas, starts = dialog.findChildren(ComboBox)
            self.assertEqual({areas.itemData(i) for i in range(areas.count())}, available)
            self.assertEqual((areas.currentData(), starts.currentData()), (200000, 2000001))
            name = dialog.findChild(QLineEdit)
            assert name is not None
            name.setText("Forest")
            areas.setCurrentIndex(areas.findData(100000))
            starts.setCurrentIndex(starts.findData(1000003))
            return True

        for create in (tab._new, tab._new_subroute):
            with self.subTest(create=create.__name__), patch.object(Dialog, "exec", choose_forest):
                tab._refresh(self.plan.directory.name)
                self.assertEqual(tab.areas.count(), 1)
                create()
                sub = tab._current_subroute()
                self.assertEqual((sub.area_id, sub.waypoint_id), (100000, 1000003))
                self.assertEqual(tab.starts.currentData(), sub.waypoint_id)
                self.assertEqual(tab.areas.currentData(), sub.area_id)

    def test_browsing_an_empty_subroute_does_not_change_its_origin(self):
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        empty = PatrolSubroute(100000, 1000003, (), "Forest", start_height=4)
        x, z = empty.origin
        other = replace(empty, points=(PatrolPoint(x + 10, z),))
        draft = self.store.update(self.plan, subroutes=(self.plan.subroutes[0], empty, other))
        tab = PatrolTab(self.store)
        self.addCleanup(tab.close)
        tab.show()
        app.processEvents()
        with patch.object(self.store, "update", wraps=self.store.update) as update:
            self._select_map(tab, 100000)
            self.assertEqual(tab.subroute_index, 1)
            self._select_map(tab, 200000)
            update.assert_not_called()
        self.assertEqual(tab.subroute_index, 0)
        self.assertEqual(self.store.load(draft.directory.name), draft)

        self._select_map(tab, 100000)
        self.assertEqual(tab.areas.count(), 2)
        self.assertTrue(tab.edit_origin.isVisible())
        with patch.object(self.store, "update", wraps=self.store.update) as update:
            with patch.object(Dialog, "exec", side_effect=[False, True]) as dialog:
                tab.edit_origin.click()
                tab.edit_origin.click()
                self.assertEqual(dialog.call_count, 2)
            update.assert_not_called()
        self.assertEqual(self.store.load(draft.directory.name), draft)

        def change_origin(dialog):
            areas, starts = dialog.findChildren(ComboBox)
            self.assertEqual((areas.currentData(), starts.currentData()), (100000, 1000003))
            areas.setCurrentIndex(areas.findData(101000))
            return True

        with patch.object(Dialog, "exec", change_origin):
            tab._edit_origin()
        edited = replace(empty, area_id=101000, waypoint_id=departures(map_catalog()[101000])[0].id)
        saved = self.store.load(draft.directory.name)
        self.assertEqual(saved.subroutes, (draft.subroutes[0], edited, other))
        self.assertEqual(tab.areas.currentData(), edited.area_id)
        self.assertEqual(tab.starts.currentData(), edited.waypoint_id)
        self.assertEqual(tab.areas.count(), 3)
        tab.subroutes.setCurrentIndex(0)
        self.assertFalse(tab.edit_origin.isVisible())

    def test_single_map_selector_only_edits_empty_subroutes(self):
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        single_map = self.store.merge("Single map", [self.plan.directory.name] * 2)
        tab = PatrolTab(self.store)
        self.addCleanup(tab.close)
        tab.resize(980, 720)
        tab.show()
        tab._refresh(self.plan.directory.name)
        app.processEvents()
        self.assertFalse(tab.areas.isEnabled())
        tab._refresh(single_map.directory.name)
        app.processEvents()
        self.assertFalse(tab.areas.isEnabled())
        empty = self.store.update(single_map, subroutes=(*single_map.subroutes, PatrolSubroute(200000, 2000001)))
        tab._refresh(empty.directory.name, subroute=2)
        app.processEvents()
        self.assertTrue(tab.areas.isEnabled())
        self.assertGreater(tab.areas.count(), 1)
        self._select_map(tab, 100000)
        saved = self.store.load(empty.directory.name)
        self.assertEqual(saved.subroutes[:2], empty.subroutes[:2])
        self.assertEqual(saved.subroutes[2].area_id, 100000)
        self.assertEqual(saved.subroutes[2].waypoint_id, departures(map_catalog()[100000])[0].id)

    def test_multi_subroute_map_selector_browses_duplicate_areas_after_completion(self):
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        first = self.store.create("Forest A", 100000, 1000003)
        second = self.store.create("Forest B", 100000, 1000003)
        fx, fz = first.origin
        first = self.store.update(first, points=(PatrolPoint(fx + 15, fz + 5),))
        second = self.store.update(second, points=(PatrolPoint(fx + 20, fz + 8),))
        merged = self.store.merge("Multi map", [self.plan.directory.name, first.directory.name, second.directory.name])
        self.assertEqual([sub.area_id for sub in merged.subroutes], [200000, 100000, 100000])
        tab = PatrolTab(self.store)
        self.addCleanup(tab.close)
        tab.resize(980, 720)
        tab.show()
        tab._refresh(merged.directory.name)
        app.processEvents()
        self.assertTrue(tab.areas.isEnabled())
        self.assertEqual({tab.areas.itemData(i) for i in range(tab.areas.count())}, set(merged.areas))

        # While running, the view follows the active subroute. Once the run is
        # finished it must not pull the view back when another map is opened,
        # even when the patrol has two subroutes on one map.
        progress = Progress(
            merged,
            "running",
            None,
            frozenset(range(len(merged.points) - 1)),
            merged.subroutes[2].origin,
            (),
            30,
            subroute=2,
        )
        task = SimpleNamespace(enabled=True, running=True, progress=progress)
        tab.executor = Mock(current_task=task)
        tab.executor.get_task_by_class.return_value = task
        tab._sync()
        self.assertEqual(tab.subroute_index, 2)
        last_position = (fx + 21, fz + 8)
        progress = replace(
            progress,
            state="completed",
            completed=frozenset(range(len(merged.points))),
            position=last_position,
            remaining=None,
        )
        task.enabled = task.running = False
        task.progress = progress
        tab.executor.current_task = None
        tab._sync()
        self.assertEqual(tab.subroute_index, 2)
        self._select_map(tab, 100000)
        self.assertEqual(tab.subroute_index, 1)
        with patch.object(tab.canvas, "to_screen", wraps=tab.canvas.to_screen) as project:
            tab.canvas.grab()
            self.assertIn(call(last_position), project.call_args_list)
        self._select_map(tab, 200000)
        app.processEvents()
        self.assertEqual(tab.subroute_index, 0)
        self.assertEqual(tab.areas.currentData(), 200000)
        assert tab.canvas.area is not None
        self.assertEqual(tab.canvas.area.id, 200000)
        for state in ("stopped", "failed", "yielded", "completed"):
            with self.subTest(state=state):
                task.progress = replace(progress, state=state)
                tab._sync()
                self.assertEqual(tab.subroute_index, 0)
        with patch.object(tab.canvas, "to_screen", wraps=tab.canvas.to_screen) as project:
            tab.canvas.grab()
            self.assertNotIn(call(last_position), project.call_args_list)
        tab.canvas.fit()
        view = tab.canvas.center, tab.canvas.zoom
        tab.canvas.progress = replace(task.progress, position=None)
        tab.canvas.fit()
        self.assertEqual((tab.canvas.center, tab.canvas.zoom), view)
        tab._sync()

        self._select_map(tab, 100000)
        app.processEvents()
        tab._sync()
        self.assertEqual(tab.subroute_index, 1)
        assert tab.canvas.area is not None
        self.assertEqual(tab.canvas.area.id, 100000)
        tab.subroutes.setCurrentIndex(2)
        app.processEvents()
        tab._sync()
        self.assertEqual(tab.subroute_index, 2)
        assert tab.canvas.area is not None
        self.assertEqual(tab.canvas.area.id, 100000)

    def test_subroute_settings_survive_stale_refresh_and_failed_patrol_reorder(self):
        from src.core.subroute_settings import subroute_settings

        first = self.plan.subroutes[0]
        other = replace(first, points=first.points[:1])
        plan = self.store.update(self.plan, subroutes=(first, other))
        tab = self._show_patrol(plan)
        self._finish_report_load(tab)
        second = self.store.create("Other", 100000, 1000003)
        subroute_settings.set_enabled("patrol", second, [False])
        subroute_settings.set_enabled("patrol", plan, [False, True])
        before = subroute_settings.path.read_bytes()
        with patch("src.core.subroute_settings.atomic_write", side_effect=PermissionError("settings busy")):
            tab._move_subroute(1)
        self.assertIn("settings busy", tab.message.text())
        self.assertEqual(self.store.load(plan.directory.name), plan)
        self.assertEqual(subroute_settings.path.read_bytes(), before)
        with (
            patch("src.patrol.store.workshop.atomic_write", side_effect=PermissionError("plan busy")),
            self.assertRaises(PermissionError),
        ):
            self.store.update(plan, subroutes=plan.subroutes[::-1])
        self.assertEqual(subroute_settings.path.read_bytes(), before)
        swapped = self.store.update(plan, subroutes=plan.subroutes[::-1])
        self.assertEqual(subroute_settings.enabled_states("patrol", swapped), (True, True))
        current = self.store.update(swapped, subroutes=(replace(other, name="New"), first))
        subroute_settings.set_enabled("patrol", current, [True, False])
        tab._sync()
        with self.assertRaises(ValueError):
            self.store.set_subroute_enabled(plan, [True, True])
        self.assertEqual(subroute_settings.enabled_states("patrol", current), (True, False))

    def test_bad_subroute_entry_is_isolated_and_broken_file_blocks_run_without_overwriting(self):
        from src.core.subroute_settings import subroute_settings

        bad = self.store.create("Bad", 100000, 1000003)
        bad = self.store.update(bad, points=(PatrolPoint(bad.origin[0] + 10, bad.origin[1]),))
        path = subroute_settings.path
        path.parent.mkdir(exist_ok=True, parents=True)
        entry = {"fingerprint": "bad", "disabled": [False]}
        path.write_text(json.dumps({"patrol": {bad.directory.name: entry}}), encoding="utf-8")
        self.assertTrue(subroute_settings.runnable("patrol", self.plan))
        subroute_settings.set_enabled("patrol", self.plan, [False])
        self.assertEqual(json.loads(path.read_bytes())["patrol"][bad.directory.name], entry)
        tab = self._show_patrol(bad)
        self._finish_report_load(tab)
        for raw in (path.read_bytes(), b"{"):
            path.write_bytes(raw)
            tab._refresh(bad.directory.name)
            tab._sync()
            self.assertFalse(tab.run_button.isEnabled())
            self.assertFalse(tab.manage_subroutes.isEnabled())
            self.assertIn(path.name, tab.message.text())
            with self.assertRaises(ValueError):
                subroute_settings.set_enabled("patrol", bad, [True])
            self.assertEqual(path.read_bytes(), raw)

    def test_custom_patrol_navigation_rejects_disabled_start_and_point_before_moving(self):
        from src.core.subroute_settings import subroute_settings

        plan = self.store.merge("Two", [self.plan.directory.name] * 2)
        subroute_settings.set_enabled("patrol", plan, [False, True])
        for method in ("go_to_start", "go_to_point"):
            scheduler = self.flight()
            scheduler.plan = plan
            scheduler.locator = Mock(position=plan.origin)
            scheduler.approach = Mock()
            scheduler.run = lambda s=scheduler, m=method: getattr(s, m)(0)
            with self.assertRaisesRegex(RouteNavigationError, "禁用"):
                scheduler.execute()
            scheduler.task.teleport_to.assert_not_called()
            scheduler.approach.assert_not_called()
            self.assertFalse(scheduler.completed)

    def test_subroute_enabled_persistence_execution_yield_and_reports(self):
        from src.core.subroute_settings import subroute_settings
        from src.core.user_data import SUBROUTE_SETTINGS_FILE

        second = self.store.create("Forest", 100000, 1000003)
        fx, fz = second.origin
        second = self.store.update(second, points=(PatrolPoint(fx + 14, fz + 6, 4),))
        merged = self.store.merge("Three", [self.plan.directory.name, second.directory.name, self.plan.directory.name])
        raw_patrol_before = (merged.directory / "patrol.json").read_bytes()
        self.assertEqual(subroute_settings.enabled_states("patrol", merged), (True, True, True))
        self.assertFalse(SUBROUTE_SETTINGS_FILE.exists())

        # Disable subroutes 0 and 2 in config dir; patrol.json remains byte-for-byte untouched.
        subroute_settings.set_enabled("patrol", merged, [False, True, False])
        self.assertEqual(subroute_settings.enabled_states("patrol", merged), (False, True, False))
        self.assertEqual((merged.directory / "patrol.json").read_bytes(), raw_patrol_before)
        saved = json.loads(SUBROUTE_SETTINGS_FILE.read_text(encoding="utf-8"))
        self.assertEqual(saved["patrol"][merged.directory.name]["disabled"], [0, 2])
        self.assertTrue(saved["patrol"][merged.directory.name]["fingerprint"])

        # Editing waypoints within a subroute keeps disabled state; updating subroutes discards it.
        extra_point = replace(merged.subroutes[1], points=(*merged.subroutes[1].points, PatrolPoint(fx + 20, fz + 6)))
        point_edited = self.store.update(merged, subroutes=(merged.subroutes[0], extra_point, merged.subroutes[2]))
        self.assertEqual(subroute_settings.enabled_states("patrol", point_edited), (False, True, False))
        reordered = self.store.update(
            point_edited, subroutes=(point_edited.subroutes[1], point_edited.subroutes[0], point_edited.subroutes[2])
        )
        self.assertEqual(subroute_settings.enabled_states("patrol", reordered), (True, True, True))
        self.assertFalse(SUBROUTE_SETTINGS_FILE.exists())
        # Restoring original order must not revive discarded stale config.
        merged = self.store.update(
            reordered, subroutes=(reordered.subroutes[1], merged.subroutes[1], reordered.subroutes[2])
        )
        self.assertEqual(subroute_settings.enabled_states("patrol", merged), (True, True, True))
        subroute_settings.set_enabled("patrol", merged, [False, True, False])

        # Workshop-installed patrol stays unmodified when subroutes are disabled; update/rollback discards old config.
        import hashlib

        v1_manifest = {**package.suggest_manifest(merged.directory, "patrol"), "version": "1.0.0"}
        v1_archive = package.build_package(merged.directory, v1_manifest)
        v1_release = {
            "origin": "https://example.invalid",
            "work_id": 42,
            "version_id": 1,
            "sha256": hashlib.sha256(v1_archive).hexdigest(),
            "file_size": len(v1_archive),
            "type": "patrol",
            "version": "1.0.0",
        }
        row = installer.install(v1_archive, v1_release)
        installed = self.store.load(row["directory"])
        installed_before = (row["path"] / "patrol.json").read_bytes()
        subroute_settings.set_enabled("patrol", installed, [False, True, False])
        self.assertEqual((row["path"] / "patrol.json").read_bytes(), installed_before)
        self.assertFalse(installer.installed()[0]["modified"])

        # Updating to v2 (even with identical subroute names/waypoints) discards the old disabled settings.
        v2_manifest = {**v1_manifest, "version": "1.0.1"}
        v2_archive = package.build_package(merged.directory, v2_manifest)
        v2_release = {
            **v1_release,
            "version_id": 2,
            "sha256": hashlib.sha256(v2_archive).hexdigest(),
            "file_size": len(v2_archive),
            "version": "1.0.1",
        }
        installer.install(v2_archive, v2_release)
        installed_v2 = self.store.load(row["directory"])
        self.assertEqual(subroute_settings.enabled_states("patrol", installed_v2), (True, True, True))

        # Rollback and uninstall also discard any disabled settings for the workshop patrol.
        subroute_settings.set_enabled("patrol", installed_v2, [True, False, True])
        self.assertEqual(subroute_settings.enabled_states("patrol", installed_v2), (True, False, True))
        installer.rollback(row["id"])
        self.assertEqual(
            subroute_settings.enabled_states("patrol", self.store.load(row["directory"])), (True, True, True)
        )
        subroute_settings.set_enabled("patrol", self.store.load(row["directory"]), [True, True, False])
        installer.uninstall(row["id"])
        self.assertNotIn(
            row["directory"], json.loads(SUBROUTE_SETTINGS_FILE.read_text(encoding="utf-8")).get("patrol", {})
        )

        # PatrolScheduler skips disabled subroutes, computes remaining_seconds without them, and writes matching report.
        scheduler = self.flight()
        scheduler.plan = merged
        task = scheduler.task
        task.teleport_to.side_effect = [SimpleNamespace(area_id=100000, x=fx, z=fz)]
        only_second = PatrolScheduler(task, second)
        self.assertAlmostEqual(scheduler.remaining_seconds(), only_second.remaining_seconds(), places=4)
        scheduler.execute()
        self.assertEqual(task.teleport_to.call_args_list, [call(100000, 1000003)])
        self.assertEqual(task.progress.completed, {2})
        self.assertEqual(task.progress.disabled_subroutes, frozenset({0, 2}))
        self.assertEqual(len(scheduler.tracks), 1)
        self.assertEqual(scheduler.tracks[0][0], 100000)
        report_dir = task.progress.report
        loaded_report = load_report(report_dir)
        self.assertEqual(loaded_report.completed, {2})
        self.assertEqual(loaded_report.disabled_subroutes, frozenset({0, 2}))
        self.assertEqual(latest_report(merged).report, report_dir)

        # Disabling all subroutes blocks execution cleanly without affecting patrol.json.
        subroute_settings.set_enabled("patrol", merged, [False, False, False])
        self.assertFalse(subroute_settings.runnable("patrol", merged))
        with self.assertRaises(ValueError):
            PatrolScheduler(task, merged).execute()

        # Super Queue yield/resume with disabled middle subroute does not mark disabled points completed.
        subroute_settings.set_enabled("patrol", merged, [True, False, True])
        sched = self.flight()
        sched.plan = merged
        q_task = sched.task
        q_task.skip_id = ""
        q_task.blocked = set()
        member = Member("patrol", merged.directory.name)
        queue = Scheduler(State(Plan((member,), production=True)))
        queue.apply(queue.acquire(PRODUCTION.id, 0), Defer(5, {}), 0)
        run = queue.acquire(member.id, 1)
        q_task.queue_context = session = MemberSession(q_task, queue, run)
        with patch("src.tasks.queue_members.time") as clock:
            clock.time.return_value = 6
            sched.execute()
        self.assertEqual(q_task.progress.state, "yielded")
        self.assertEqual(q_task.progress.completed, {0, 1})
        assert isinstance(session.result, Yield)
        queue.apply(run, session.result, 6)
        queue.apply(queue.acquire(PRODUCTION.id, 6), Done(), 7)
        resumed = PatrolScheduler(q_task, merged)
        resumed.detect = lambda frame: ()
        q_task.queue_context = MemberSession(q_task, queue, queue.acquire(member.id, 7))
        self.position = merged.origin
        resumed.execute()
        self.assertEqual(q_task.progress.state, "completed")
        self.assertEqual(q_task.progress.completed, {0, 1, 3, 4})
        self.assertEqual(q_task.teleport_to.call_count, 2)

        # Last enabled subroute finishes without yielding even if a trailing disabled subroute exists.
        subroute_settings.set_enabled("patrol", merged, [True, False, False])
        sched2 = self.flight()
        sched2.plan = merged
        q_task2 = sched2.task
        q_task2.skip_id = ""
        q_task2.blocked = set()
        member2 = Member("patrol", merged.directory.name)
        queue2 = Scheduler(State(Plan((member2,), production=True)))
        queue2.apply(queue2.acquire(PRODUCTION.id, 0), Defer(5, {}), 0)
        run2 = queue2.acquire(member2.id, 1)
        q_task2.queue_context = session2 = MemberSession(q_task2, queue2, run2)
        with patch("src.tasks.queue_members.time") as clock:
            clock.time.return_value = 6
            sched2.execute()
        self.assertEqual(q_task2.progress.state, "completed")
        self.assertIsNone(session2.result)

    def test_patrol_tab_subroute_manager_dialog_persists_and_updates_ui(self):
        from src.core.subroute_settings import subroute_settings
        from src.gui.route_tab import SubrouteManagerDialog

        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        other = self.store.create("Other", 100000, 1000003)
        ox, oz = other.origin
        other = self.store.update(other, points=(PatrolPoint(ox + 15, oz + 5),))
        merged = self.store.merge("Multi", [self.plan.directory.name, other.directory.name])
        raw_patrol_before = (merged.directory / "patrol.json").read_bytes()
        tab = self._show_patrol(merged)
        self._finish_report_load(tab)
        self.assertTrue(tab.manage_subroutes.isEnabled())

        def disable_first():
            dialog = next(d for d in tab.findChildren(SubrouteManagerDialog) if d.isVisible())
            self.assertEqual(len(dialog.checkboxes), 2)
            dialog.checkboxes[0].setChecked(False)
            dialog.ok_button.click()

        QTimer.singleShot(0, disable_first)
        tab.manage_subroutes.click()
        app.processEvents()
        self.assertEqual(subroute_settings.enabled_states("patrol", merged), (False, True))
        self.assertEqual((merged.directory / "patrol.json").read_bytes(), raw_patrol_before)
        self.assertIn("已禁用", tab.subroutes.itemText(0))
        self.assertNotIn("已禁用", tab.subroutes.itemText(1))
        self.assertIn("已启用 1/2 条", tab.summary.text())
        self.assertTrue(tab.run_button.isEnabled())
        self.assertFalse(tab.canvas.grab().isNull())

        # Reordering subroutes discards old disabled config instead of risking misalignment.
        tab.subroutes.setCurrentIndex(1)
        app.processEvents()
        tab.subroute_up.click()
        app.processEvents()
        reordered = self.store.load(merged.directory.name)
        self.assertEqual(subroute_settings.enabled_states("patrol", reordered), (True, True))
        self.assertNotIn("已禁用", tab.subroutes.itemText(0))
        self.assertNotIn("已禁用", tab.subroutes.itemText(1))

        # Swapping two unnamed subroutes on the exact same waypoint still discards old config.
        dup = self.store.update(
            reordered,
            subroutes=(
                PatrolSubroute(200000, 2000001, (PatrolPoint(self.x + 10, self.z),)),
                PatrolSubroute(200000, 2000001, (PatrolPoint(self.x, self.z + 10),)),
            ),
        )
        tab._refresh(dup.directory.name)
        app.processEvents()
        QTimer.singleShot(0, disable_first)
        tab.manage_subroutes.click()
        app.processEvents()
        self.assertEqual(subroute_settings.enabled_states("patrol", tab.plan), (False, True))
        tab.subroutes.setCurrentIndex(1)
        app.processEvents()
        tab.subroute_up.click()
        app.processEvents()
        self.assertEqual(subroute_settings.enabled_states("patrol", tab.plan), (True, True))

        # Adding a subroute also discards old disabled config.
        QTimer.singleShot(0, disable_first)
        tab.manage_subroutes.click()
        app.processEvents()
        self.assertEqual(subroute_settings.enabled_states("patrol", tab.plan), (False, True))

        def accept_new_subroute():
            dialog = next(d for d in tab.findChildren(Dialog) if d.isVisible())
            dialog.ok_button.click()

        QTimer.singleShot(0, accept_new_subroute)
        tab.add_subroute.click()
        app.processEvents()
        self.assertEqual(subroute_settings.enabled_states("patrol", tab.plan), (True, True, True))

        # Restore original reordered plan for progress and disable-all checks.
        reordered = self.store.update(tab.plan, subroutes=reordered.subroutes)
        tab._refresh(reordered.directory.name)
        app.processEvents()

        # Live/completed progress displays completed/enabled point count.
        tab.task.progress = Progress(
            reordered,
            "completed",
            None,
            frozenset({0}),
            other.origin,
            (),
            None,
            subroute=0,
            disabled_subroutes=frozenset({1}),
        )
        tab._sync()
        self.assertIn("1/1", tab.status.text())
        self.assertFalse(tab.canvas.grab().isNull())

        # Disabling all subroutes disables Run while keeping Share enabled for complete plans.
        tab.task.progress = None
        tab._sync()

        def disable_all():
            dialog = next(d for d in tab.findChildren(SubrouteManagerDialog) if d.isVisible())
            dialog.clear_all.click()
            dialog.ok_button.click()

        QTimer.singleShot(0, disable_all)
        tab.manage_subroutes.click()
        app.processEvents()
        self.assertEqual(subroute_settings.enabled_states("patrol", reordered), (False, False))
        self.assertFalse(tab.run_button.isEnabled())
        self.assertTrue(tab.share.isEnabled())
