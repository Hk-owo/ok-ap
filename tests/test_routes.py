import json
import logging
import math
import shutil
import sys
import unittest
from collections import deque
from concurrent.futures import Future
from contextlib import nullcontext
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock, call, patch

import cv2
import numpy as np
from ok import Box, TaskDisabledException
from ok.core.events import communicate
from ok.device.interaction import BaseInteraction
from ok.task.exceptions import FinishedException
from ok.task.TaskExecutor import TaskExecutor
from ok.ui.qt.kit.dialogs import Dialog
from onnxocr.onnx_paddleocr import ONNXPaddleOcr
from PySide6.QtCore import QEvent, QTimer
from PySide6.QtWidgets import QApplication

from src.combat import META as COMBAT_META
from src.combat.combat_state import CombatState
from src.config import blur_area, config
from src.core.base_mixin.map_mixin import (
    MapArrivalTimeout,
    MapLocalizationError,
    MapLockedError,
    MapUnavailableError,
    WaypointLockedError,
)
from src.core.game_window import ManualCaptureError
from src.data.feature_list import FeatureList
from src.data.game_map import map_catalog
from src.data.lang import LangAccessor
from src.gui.route_tab import RouteTab, _NewRouteDialog
from src.gui.super_queue_tab import _folders
from src.image.kibo_hunt import (
    has_kibo_target_lock,
    hunt_view,
    restore_shiny_badges,
    special_kibo_badges,
    special_kibo_markers,
)
from src.image.route_navigation import (
    MinimapLocator,
    SceneMatch,
    _rotation_fields,
    encode_scene,
    minimap_heading,
    scene_image,
)
from src.image.shiny_views import ShinyLayout
from src.route.base_scheduler import BaseScheduler, RoutePause
from src.route.collect_scheduler import CollectScheduler
from src.route.default_scheduler import DefaultScheduler, PointResult
from src.route.navigation import (
    FlightControl,
    RecordedLine,
    RouteInputReleaseError,
    RouteKeys,
    RouteNavigationError,
    RoutePathBlocked,
    RouteRecorder,
    RouteSteering,
    _flight_hovers,
)
from src.route.registry import route_labels
from src.route.shiny_scheduler import ShinyRouteCombat, ShinyScheduler
from src.route.store import RoutePoint, RoutePose, RouteStore
from src.route.task import BaseRouteTask, RecordingControl, TaskEventBus
from src.super_queue.model import Member, Plan
from src.tasks.onetime.super_queue_task import SuperQueueTask


class _EventRouteTask[T](SuperQueueTask):
    events: list[T]


FIXTURES = Path(__file__).parent / "fixtures"


def _imread(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    assert image is not None, f"missing fixture image: {path}"
    return image


TWO_TYPES = """from src.route import DefaultScheduler
from src.route.shiny_scheduler import ShinyScheduler

META = {
    "shiny": {"name": "刷闪", "scheduler": ShinyScheduler},
    "walk": {"name": "Walk", "scheduler": DefaultScheduler},
}
"""


class TestRouteTransfer(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.store = RouteStore(self.root / "source" / "route")
        self.area = map_catalog()[100000]
        self.waypoint = self.area.waypoint(1000003)
        self.route = self.store.create("北线", self.area, self.waypoint, self.waypoint.spawn_xz, type_id="shiny")
        self.start = self.route.start(0)
        self.site = (self.start[0] + 23, self.start[1])
        self.segment = (RoutePose(self.start, False), RoutePose(self.site, False))

    def manager(self):
        tab = RouteTab(self.store)
        task = SuperQueueTask(Mock(), Mock())
        task.config = task.default_config.copy()
        tab.executor = cast(
            TaskExecutor,
            SimpleNamespace(
                device_manager=SimpleNamespace(capture_method=object()),
                current_task=None,
                current_job=None,
                exclusive_owner=None,
                onetime_tasks=[task],
                get_task_by_class=lambda cls: task if isinstance(task, cls) else None,
            ),
        )
        self.addCleanup(tab.close)
        return tab

    def test_same_type_uses_each_folders_code_and_reloads_on_next_run(self):
        route = self.store.save_segment(self.route, 0, self.segment)
        shutil.copytree(route.directory, self.store.directory / "重命名-副本")
        other = self.store.load("重命名-副本")
        source = """from pathlib import Path
from src.route import BaseScheduler
Path(__file__).with_suffix(".started").touch()

class Local(BaseScheduler):
    def run(self):
        from .helper import value
        self.task.events.append((__name__, value + 1))

META = {"shiny": {"name": "自定义", "scheduler": Local}}
"""
        for i, item in enumerate((route, other)):
            item.meta_file.write_text(source, encoding="utf-8")
            (item.directory / "helper.py").write_text(f"value = {i}", encoding="utf-8")
        task: _EventRouteTask[tuple[str, int]] = _EventRouteTask(Mock(), SimpleNamespace(tr=str))
        events: list[tuple[str, int]] = []
        task.events = events
        with patch("src.tasks.onetime.super_queue_task.route_store", self.store):
            self.assertEqual(set(_folders(self.store)), set(self.store.folders()))
            self.assertEqual(route_labels(route), {"shiny": "自定义"})
            self.assertFalse(list(self.store.directory.glob("*/meta.started")))
            for item in (route, other, route):
                task.run_route(item)
                route.meta_file.write_text(source.replace("value + 1", "value + 9"), encoding="utf-8")
        self.assertEqual([value for _, value in events], [1, 2, 9])
        for name, _ in events:
            self.assertNotIn(name, sys.modules)
            self.assertNotIn(name + ".helper", sys.modules)

    def test_only_local_meta_is_used_and_missing_v3_meta_gets_the_default(self):
        folder = self.store.directory
        shared = folder / "meta.py"
        shared.write_text(TWO_TYPES, encoding="utf-8")
        (folder / "helper.py").touch()
        self.route.meta_file.unlink()
        route = self.store.load(self.route.directory.name)
        self.assertEqual(route_labels(route), {"shiny": "刷闪", "collect": "收集"})
        self.assertFalse((route.directory / "helper.py").exists())
        route.meta_file.write_text(TWO_TYPES, encoding="utf-8")
        self.assertEqual(route_labels(self.store.load(route.directory.name))["walk"], "Walk")
        self.assertEqual(shared.read_text(encoding="utf-8"), TWO_TYPES)
        self.assertFalse((folder / "meta.py.bak").exists())

    def test_invalid_meta_only_blocks_its_own_route_and_folder_stays_accessible(self):
        _app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        tab = self.manager()
        route = self.store.save_segment(self.route, 0, self.segment)
        other = self.store.create("正常", self.area, self.waypoint, self.start, type_id="shiny")
        self.store.save_segment(other, 0, self.segment)
        task = SuperQueueTask(Mock(), SimpleNamespace(tr=str))
        for source in (
            "META = []",
            "META = {'scheduler': str}",
            "META = {'scheduler': lambda *_: None}",
            "raise RuntimeError('broken')",
            "META = {",
        ):
            route.meta_file.write_text(source, encoding="utf-8")
            with self.assertRaises(RouteNavigationError) as error:
                task.run_route(route)
            self.assertIn(str(route.meta_file), str(error.exception))
            self.assertEqual(route.meta_file.read_text(encoding="utf-8"), source)
        tab._refresh(route.directory.name)
        self.assertIn(str(route.meta_file), tab.config_error.text())
        self.assertFalse(tab.run_button.isEnabled())
        self.assertTrue(tab.new.isEnabled())
        with patch("src.gui.route_tab.QDesktopServices.openUrl") as open_url:
            tab.open_folder.click()
            self.assertEqual(Path(open_url.call_args.args[0].toLocalFile()), route.directory.resolve())
        tab.routes.setCurrentIndex(tab.routes.findData(other.directory.name))
        self.assertTrue(tab.config_error.isHidden())
        self.assertTrue(tab.run_button.isEnabled())
        with task.watching("shiny", other) as instance:
            self.assertIsInstance(instance, ShinyScheduler)

    def test_copied_folder_includes_its_own_configuration(self):
        self.store.save_segment(self.route, 0, self.segment)
        fresh = RouteStore(self.root / "fresh" / "route")
        shutil.copytree(self.route.directory, fresh.directory / "renamed-on-copy")
        shutil.rmtree(self.store.directory)
        route = fresh.load(fresh.folders()[0])
        self.assertEqual(route.waypoint_id, self.waypoint.id)
        self.assertEqual(route.segment(0), self.segment)
        self.assertEqual({p.name for p in route.directory.iterdir()}, {"route.json", "0001.jsonl", "meta.py"})
        manifest = json.loads((route.directory / "route.json").read_text(encoding="utf-8"))
        self.assertEqual(set(manifest), {"name", "area", "waypoint", "origin", "version", "type", "options"})
        self.assertEqual((manifest["version"], manifest["type"]), (3, "shiny"))
        self.assertEqual(route.points, (RoutePoint(self.site),))

    def test_run_route_pauses_for_a_shiny_during_a_teleport_retry(self):
        route = self.store.save_segment(self.route, 0, self.segment)
        task = SuperQueueTask(Mock(), SimpleNamespace(tr=str))
        task.ensure_main = Mock()
        task.loop = Mock(return_value=range(3))
        task._can_drive = Mock(return_value=True)
        frame = cv2.imread(str(FIXTURES / "kibo/shiny_field.jpg"))
        assert frame is not None
        candidates = list(special_kibo_markers(hunt_view(frame)))
        self.assertTrue(any(math.dist(p, (345, 295)) < 8 for p in candidates))
        task._map_hud = Mock(return_value=False)
        task._map_text = Mock(return_value=[])
        task.log_info = Mock()
        task.replay_segment = Mock()

        teleport_mock = Mock()

        def teleport(area, waypoint):
            if teleport_mock.call_count == 1:
                raise MapUnavailableError("map covered")
            task.executor.method.frame_timestamp = 1.0
            task._inspect_frame(frame)
            task.executor.method.frame_timestamp = 1.2
            task._inspect_frame(frame.copy())

        teleport_mock.side_effect = teleport
        task.teleport_to = teleport_mock
        with patch("src.tasks.onetime.super_queue_task.route_store", self.store):
            task._single(route.directory.name)
        self.assertEqual(task.teleport_to.call_args_list, [call(route.area_id, route.waypoint_id)] * 2)
        task.replay_segment.assert_not_called()
        task.executor.pause.assert_called_once()
        self.assertTrue(task.log_info.call_args.kwargs["notify"])
        annotated = task.log_info.call_args.kwargs["images"]
        self.assertEqual(annotated.shape, frame.shape)
        masked = config["screenshot_processor"](frame.copy())
        self.assertFalse(np.array_equal(annotated, masked))
        np.testing.assert_array_equal(restore_shiny_badges(annotated, special_kibo_badges(frame)), masked)
        self.assertIsNone(task.scheduler)
        self.assertIsNone(task.running_route_key)

    def test_one_off_scheduler_owns_the_whole_run_and_does_not_replace_the_registered_type(self):
        route = self.store.save_segment(self.route, 0, self.segment)
        route = self.store.save_segment(route, 1, self.segment[::-1])
        task = SuperQueueTask(Mock(), Mock())
        task.info_set = Mock()
        task.teleport_to = Mock()
        task.replay_segment = Mock()
        task.rejoin_segment = Mock()
        task.loop = Mock(side_effect=AssertionError("Custom scheduler must own the loop"))
        instances = []

        class CustomScheduler(BaseScheduler):
            def run(self):
                instances.append(self)
                self.go_to_point(1, rejoin=True)
                self.go_to_start()
                self.go_to_point(0)

        for _ in range(2):
            task.run_route(route, scheduler=CustomScheduler)
            self.assertIsNone(task.scheduler)
        self.assertIsNot(instances[0], instances[1])
        self.assertEqual(task.teleport_to.call_count, 2)
        self.assertEqual(task.rejoin_segment.call_args_list, [call(route, 1, self.segment[::-1])] * 2)
        self.assertEqual(task.replay_segment.call_args_list, [call(route, 0, self.segment)] * 2)
        with task.watching("shiny", route) as scheduler:
            self.assertIsInstance(scheduler, ShinyScheduler)
        with self.assertRaises(ValueError):
            task.run_route(route, scheduler=lambda *_: instances[0])
        with self.assertRaises(TypeError):
            task.run_route(route, scheduler=lambda *_: object())

    def test_registry_replacement_controls_preview_frames_inputs_and_execution(self):
        route = self.store.save_segment(self.route, 0, self.segment)
        task: _EventRouteTask[object] = _EventRouteTask(Mock(), Mock())
        events: list[object] = []
        task.events = events
        route.meta_file.write_text(
            """from src.route import BaseScheduler

class Observer(BaseScheduler):
    def on_frame(self, frame):
        self.task.events.append(("frame", frame))

    def before_input(self):
        self.task.events.append("input")

    def run(self):
        self.task.events.append("custom run")

META = {"name": "观察", "scheduler": lambda task, route: Observer(task, route)}
""",
            encoding="utf-8",
        )
        self.assertEqual(route_labels(route), {"shiny": "观察"})

        def record(*_):
            assert task.scheduler is not None
            task.scheduler.on_frame("record")
            return self.segment

        with patch.object(task, "_record_motion", side_effect=record):
            task.edit_segment(route, 0, RecordingControl(), Mock(), self.store)
        task.replay_segment = Mock()
        with patch("src.route.navigation.capture_manual_frame", return_value="preview"):
            task.preview_segment(route, 0)
        self.assertEqual(events, [("frame", "record"), ("frame", "preview")])
        self.assertIsNone(task.scheduler)
        with task.watching("shiny", route), patch("src.core.base_game_task.BaseGameTask.send_key"):
            task.send_key("t")
        task.run_route(route)
        self.assertEqual(events, [("frame", "record"), ("frame", "preview"), "input", "custom run"])

    def test_existing_route_switches_type_without_changing_its_points_or_options(self):
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        route = self.store.save_segment(self.route, 0, self.segment, options={"actions": ["visit"]})
        segment = route.directory / "0001.jsonl"
        original = segment.read_bytes()
        # A private single-type meta.py must stay single-type after an upgrade.
        route.meta_file.write_text(
            "from src.route.shiny_scheduler import ShinyScheduler\n"
            'META = {"shiny": {"name": "刷闪", "scheduler": ShinyScheduler}}\n',
            encoding="utf-8",
        )
        tab = self.manager()
        tab.show()
        app.processEvents()
        self.assertFalse(tab.route_type.isVisible())
        with route.meta_file.open("a", encoding="utf-8") as stream:
            stream.write(
                "from src.route.collect_scheduler import CollectScheduler\n"
                'META["collect"] = {"name": "收集", "scheduler": CollectScheduler}\n'
            )
        with patch.object(tab, "isActiveWindow", return_value=True):
            tab.changeEvent(QEvent(QEvent.Type.ActivationChange))
        self.assertTrue(tab.route_type.isVisible())
        tab.route_type.setCurrentIndex(tab.route_type.findData("collect"))
        tab.route_type.activated.emit(tab.route_type.currentIndex())
        changed = self.store.load(route.directory.name)
        self.assertEqual(changed.type_id, "collect")
        self.assertEqual(changed.points, route.points)
        self.assertEqual(segment.read_bytes(), original)
        self.assertEqual(self.store.set_type(changed, "shiny"), route)

    def test_rejects_other_versions_without_modifying_files_or_offering_the_route(self):
        route = self.store.save_segment(self.route, 0, self.segment)
        manifest = route.directory / "route.json"
        data = json.loads(manifest.read_bytes())
        route.meta_file.unlink()
        for version in (1, 2, 3.0, 4, None):
            with self.subTest(version=version), patch("src.tasks.onetime.super_queue_task.route_store", self.store):
                manifest.write_text(json.dumps(dict(data, version=version)), encoding="utf-8")
                original = {p.name: p.read_bytes() for p in route.directory.iterdir()}
                with self.assertRaisesRegex(ValueError, "Unsupported route version"):
                    self.store.load(route.directory.name)
                with self.assertRaises(ValueError):
                    self.store.set_type(route, "walk")
                self.assertEqual(_folders(self.store), {})
                self.assertEqual({p.name: p.read_bytes() for p in route.directory.iterdir()}, original)

    def test_v3_requires_the_current_manifest_fields(self):
        manifest = self.route.directory / "route.json"
        data = json.loads(manifest.read_bytes())
        for key in data:
            with self.subTest(missing=key):
                incomplete = data.copy()
                del incomplete[key]
                manifest.write_text(json.dumps(incomplete), encoding="utf-8")
                with self.assertRaises(ValueError):
                    self.store.load(self.route.directory.name)
        manifest.write_text(json.dumps(dict(data, kibo="portrait")), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.store.load(self.route.directory.name)

    def test_navigation_only_type_runs_once_and_rejects_mismatched_tasks_before_movement(self):
        route = self.store.create("walk", self.area, self.waypoint, self.start, type_id="walk")
        route = self.store.save_segment(route, 0, self.segment)
        walk = SuperQueueTask(Mock(), SimpleNamespace(tr=str))
        walk.teleport_to = Mock()
        walk.replay_segment = Mock()
        walk.info_set = Mock()
        walk.loop = Mock(return_value=range(3))
        walk.config = {"路线队列": [route.directory.name]}
        with patch("src.tasks.onetime.super_queue_task.route_store", self.store):
            self.assertEqual(_folders(self.store), {})
            with self.assertRaises(RouteNavigationError):
                walk.run_route(route)
            walk.teleport_to.assert_not_called()
            route.meta_file.write_text(TWO_TYPES, encoding="utf-8")
            self.assertEqual(_folders(self.store), {route.directory.name: "walk"})
            with patch("src.route.shiny_scheduler.ShinyRouteCombat") as combat:
                walk.run_route(route)
                combat.assert_not_called()
        walk.teleport_to.assert_called_once_with(route.area_id, route.waypoint_id)
        walk.replay_segment.assert_called_once_with(route, 0, self.segment)
        self.assertIsNone(walk.scheduler)
        self.assertIsNone(walk.running_route_key)

    def test_queue_runs_each_entry_once_and_only_repeats_after_the_last_entry(self):
        first = self.store.save_segment(self.route, 0, self.segment)
        second = self.store.create("南线", self.area, self.waypoint, self.start, type_id="walk")
        second.meta_file.write_text(TWO_TYPES, encoding="utf-8")
        second = self.store.save_segment(second, 0, self.segment)
        queue = [first, first, second]
        for repeat in (False, True):
            with (
                self.subTest(repeat=repeat),
                patch("src.tasks.onetime.super_queue_task.route_store", self.store),
                patch.object(ShinyScheduler, "_clear_site", return_value=False),
            ):
                task = SuperQueueTask(Mock(), SimpleNamespace(tr=str))
                task.pending_plan = Plan(tuple(Member("route", r.directory.name) for r in queue), production=False)
                task.trial = not repeat
                task.executor.device_manager.config = {}
                task.executor.paused = False
                task.executor.current_job = None
                task.executor.pause_start = None
                task.ensure_main = Mock()
                task.sleep = Mock()
                task.teleport_to = Mock()
                visits = []
                task.replay_segment = Mock(side_effect=lambda route, *_: visits.append((route, task.scheduler)))

                def guard(events=visits):
                    if len(events) >= 6:
                        raise TaskDisabledException()

                task.executor.check_enabled.side_effect = guard
                if repeat:
                    with self.assertRaises(TaskDisabledException):
                        task.run()
                else:
                    task.run()
                self.assertEqual([r for r, _ in visits], queue * (2 if repeat else 1))
                self.assertEqual(len({scheduler for _, scheduler in visits}), len(visits))
                self.assertEqual(task.info["轮次"], "2" if repeat else "1")
                self.assertIsNone(task.scheduler)
                self.assertIsNone(task.running_route_key)

    def test_existing_custom_actions_can_rejoin_but_cannot_repeat_a_completed_route(self):
        route = self.store.create("walk", self.area, self.waypoint, self.start, type_id="walk", options={"laps": 3})
        route = self.store.save_segment(route, 0, self.segment, options={"actions": ["visit", "return"]})
        route = self.store.save_segment(route, 1, self.segment[::-1])
        self.store.save_segment(route, 0, self.segment)
        route = self.store.load(route.directory.name)
        route.meta_file.write_text(
            """from src.route import DefaultScheduler, PointResult

class CustomScheduler(DefaultScheduler):
    def on_point(self, index, lap):
        self.task.events.append((lap, index, self.route.points[index].options.get("actions")))
        if lap == 2:
            return PointResult.STOP
        return PointResult.REJOIN

    def should_repeat(self, lap):
        return lap < self.route.options["laps"]

META = {"walk": {"name": "Walk", "scheduler": CustomScheduler}}
""",
            encoding="utf-8",
        )
        task: _EventRouteTask[object] = _EventRouteTask(Mock(), Mock())
        events: list[object] = []
        task.events = events
        task.teleport_to = Mock()
        task.replay_segment = Mock()
        task.rejoin_segment = Mock()
        task.info_set = Mock()
        task.loop = Mock(return_value=range(4))
        task.run_route(route)
        self.assertEqual(events, [(1, 0, ["visit", "return"]), (1, 1, None)])
        task.teleport_to.assert_called_once()
        task.rejoin_segment.assert_called_once_with(route, 1, self.segment[::-1])

    def test_v3_flight_recording_round_trips_exact_format_and_actual_start(self):
        first = (self.start[0] + 1, self.start[1])
        path = (RoutePose(first, False, jump=True), RoutePose(self.site, True, scene=b"abc", lift=-1))
        route = self.store.save_segment(self.route, 0, path, options={"visit": True})
        rows = (route.directory / "0001.jsonl").read_bytes().splitlines()
        self.assertEqual(
            list(map(json.loads, rows)),
            [
                {"start": list(first), "end": list(self.site), "options": {"visit": True}},
                [list(first), False, True, "", 0],
                [list(self.site), True, False, "YWJj", -1],
            ],
        )
        loaded = self.store.load(route.directory.name)
        self.assertEqual(loaded.origin, first)
        self.assertEqual(loaded.segment(0), path)

    def test_v3_rejects_mixed_or_incomplete_segment_headers(self):
        route = self.store.save_segment(self.route, 0, self.segment)
        file = route.directory / "0002.jsonl"
        for header in (
            {"site": self.start},
            {"start": self.site, "end": self.start},
            {"start": self.site, "end": self.start, "options": {}, "site": self.start},
        ):
            with self.subTest(header=header):
                rows = [header, self.segment[1].dump(), self.segment[0].dump()]
                file.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "0002.jsonl"):
                    self.store.load(route.directory.name)

    def test_timed_lift_round_trips_alongside_untimed_v3_samples(self):
        timed = RoutePose(self.start, True, scene=b"abc", lift=-1, lift_seconds=0.215)
        old = RoutePose(self.site, True, scene=b"def", lift=1)
        saved = self.store.save_segment(self.route, 0, [timed, old])
        self.assertEqual(self.store.load(saved.directory.name).segment(0), (timed, old))
        self.assertEqual(len(old.dump()), 5)
        for duration in (-1, True, None, float("nan"), float("inf"), 999):
            with self.subTest(duration=duration), self.assertRaises(ValueError):
                RoutePose.load([*old.dump(), duration])
        with self.assertRaises(ValueError):
            RoutePose.load([*self.segment[0].dump(), 0.2])

    def test_v3_rejects_old_observations_before_movement(self):
        route = self.store.save_segment(self.route, 0, self.segment)
        file = route.directory / "0001.jsonl"
        header, first, _ = file.read_text(encoding="utf-8").splitlines()
        task = SuperQueueTask(Mock(), Mock())
        task.teleport_to = Mock()
        for tail in ([], [1]):
            with self.subTest(tail=tail):
                row = [self.site, True, False, 5, "YWJj", [480, 270], *tail]
                file.write_text("\n".join([header, first, json.dumps(row)]), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "five fields"):
                    task.run_route(route)
                task.teleport_to.assert_not_called()

    def test_gap_between_segments_can_be_repaired_before_playback(self):
        route = self.store.save_segment(self.route, 0, self.segment)
        x, z = self.site
        start = (x + 20, z)
        rows = [
            {"start": start, "end": self.start, "options": {}},
            RoutePose(start, False).dump(),
            self.segment[0].dump(),
        ]
        (route.directory / "0002.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        route = self.store.load(route.directory.name)
        task = SuperQueueTask(Mock(), Mock())
        task.teleport_to = Mock()
        with self.assertRaisesRegex(ValueError, "segment 2"):
            task.run_route(route)
        task.teleport_to.assert_not_called()
        repaired = self.store.save_segment(route, 1, self.segment[::-1])
        self.assertEqual(repaired.segment(1)[0].xz, repaired.start(1))

    def test_invalid_observation_cannot_replace_a_saved_segment(self):
        route = self.store.save_segment(self.route, 0, self.segment)
        for pose in (
            RoutePose(self.site, True),
            RoutePose(self.site, False, lift=2),
            RoutePose(self.site, False, jump=1),  # ty: ignore[invalid-argument-type]  刻意传入 int 1 验证只接受 bool
        ):
            with self.subTest(pose=pose):
                with self.assertRaises(ValueError):
                    self.store.save_segment(route, 0, (self.segment[0], pose))
                self.assertEqual(route.segment(0), self.segment)

    def test_task_menu_lists_only_recorded_routes_and_uses_route_combat(self):
        task = SuperQueueTask(Mock(), Mock())
        with task.watching("shiny", self.route) as scheduler:
            self.assertIsInstance(scheduler.combat, ShinyRouteCombat)

        def choices():
            return _folders(self.store)

        with patch("src.tasks.onetime.super_queue_task.route_store", self.store):
            self.assertEqual(choices(), {})
            self.store.save_segment(self.route, 0, self.segment)
            self.assertEqual(choices(), {self.route.directory.name: self.route.name})

    def test_failed_rerecord_keeps_previous_and_following_segments(self):
        route = self.store.save_segment(self.route, 0, self.segment)
        second = self.site[0], self.site[1] + 22
        next_segment = (RoutePose(self.site, False), RoutePose(second, False))
        route = self.store.save_segment(route, 1, next_segment)
        for target in (second, (900, 800)):
            with self.assertRaises(ValueError):
                self.store.save_segment(route, 0, (self.segment[0], RoutePose(target, False)))
        self.assertEqual(route.segment(0), self.segment)
        midway = RoutePose((self.start[0] + 10, self.start[1] + 2), False)
        moved = (self.site[0] + 2, self.site[1] - 1)
        updated = (self.segment[0], midway, RoutePose(moved, False))
        new = self.store.save_segment(route, 0, updated)
        self.assertEqual(new.start(1), moved)
        self.assertEqual(self.store.load(new.directory.name).segment(0), updated)
        self.assertEqual(new.segment(1), next_segment)
        with self.assertRaises(OSError), patch("src.route.store.os.replace", side_effect=OSError):
            self.store.save_segment(new, 0, self.segment)
        self.assertEqual(new.segment(0), updated)

    def recording(self, positions):
        control = RecordingControl()
        task = Mock(tr=str)
        task.watching.return_value = nullcontext()
        task._record_motion = BaseRouteTask._record_motion.__get__(task)
        task._manual_frame = BaseRouteTask._manual_frame.__get__(task)
        task._riding.return_value = False
        task.active_time.return_value = 1
        task._recording_frame.return_value = "moving"
        frames = self.enterContext(patch("src.route.navigation.capture_manual_frame"))
        frames.side_effect = ["start", "save"]
        locator = self.enterContext(patch("src.route.navigation.MinimapLocator"))
        locator.return_value.locate.side_effect = positions
        self.enterContext(patch("src.route.navigation.win32api.GetAsyncKeyState", return_value=0))

        def loop(**kwargs):
            yield None
            yield None
            control.save.set()
            yield None

        task.loop = loop
        return task, control, frames

    def test_direct_recording_uses_fresh_start_and_save_fixes_even_for_a_small_final_step(self):
        route = self.store.save_segment(self.route, 0, self.segment)
        start = tuple(round(v, 2) for v in self.site)
        end = round(start[0] + 32.21, 2), start[1]
        task, control, frames = self.recording([start, (end[0] - 0.12, end[1]), end])
        report = Mock()
        saved = BaseRouteTask.edit_segment(task, route, 1, control, report, self.store)
        self.assertEqual(report.call_args.args[0], "recording")
        self.assertEqual(frames.call_count, 2)
        self.assertEqual([c.args[0] for c in task._riding.call_args_list], ["start", "moving", "save"])
        self.assertEqual(saved.start(2), end)
        self.assertEqual(saved.segment(1), (RoutePose(start, False), RoutePose(end, False)))
        task.click.assert_not_called()
        task.send_key.assert_not_called()
        task.get_player_position.assert_not_called()
        task._route_turn.assert_not_called()

    def test_recording_ignores_space_pressed_in_editor_when_game_regains_focus(self):
        task, control, _ = self.recording([self.start, self.site, self.site])
        task.hwnd.is_foreground.side_effect = [False, False, True, False]
        with patch("src.route.navigation.win32api.GetAsyncKeyState", return_value=1):
            path = task._record_motion(self.route, 0, control, Mock())
        self.assertFalse(any(pose.jump for pose in path))
        task.hwnd.bring_to_front.assert_not_called()

    def test_save_during_dismount_uses_the_landing_fix_and_keeps_flight_scenery(self):
        frame = cv2.imread(str(FIXTURES / "kibo/shiny_field.jpg"))
        x, z = self.site
        end = round(x + 1.5, 2), round(z, 2)
        task, control, frames = self.recording([self.start, self.site, (x + 1, z), end, end])
        frames.side_effect = [frame, frame]
        task._recording_frame.return_value = frame
        task._riding.side_effect = [False, True, False, False, False]

        def loop(**kwargs):
            for i in range(5):
                task.active_time.return_value = i * 0.5
                if i == 2:
                    control.save.set()
                yield None

        task.loop = loop
        saved = BaseRouteTask.edit_segment(task, self.route, 0, control, Mock(), self.store)
        path = saved.segment(0)
        self.assertEqual(saved.points, (RoutePoint(end),))
        self.assertTrue(path[1].flying)
        self.assertEqual(path[1].scene, encode_scene(scene_image(frame)))
        self.assertEqual(path[-1], RoutePose(end, False))

    def test_wrong_recording_origin_rejected_before_movement(self):
        task, control, _ = self.recording([self.site])
        report = Mock()
        with self.assertRaises(RouteNavigationError):
            BaseRouteTask.edit_segment(task, self.route, 0, control, report, self.store)
        report.assert_not_called()
        task._recording_frame.assert_not_called()
        self.assertFalse((self.route.directory / "0001.jsonl").exists())

    def test_failed_save_capture_cannot_publish_the_last_background_fix(self):
        route = self.store.save_segment(self.route, 0, self.segment)
        task, control, frames = self.recording([self.start, self.site])
        frames.side_effect = ["start", ManualCaptureError("window changed")]
        with self.assertRaises(ManualCaptureError):
            BaseRouteTask.edit_segment(task, route, 0, control, Mock(), self.store)
        self.assertEqual(route.segment(0), self.segment)

    def test_saving_in_place_keeps_recording_until_the_player_moves(self):
        end = tuple(round(v, 2) for v in self.site)
        task, control, frames = self.recording([self.start, self.start, self.start, end])
        frames.side_effect = ["start", "save", "save again"]

        def loop(**kwargs):
            yield None
            yield None
            control.save.set()
            yield None
            self.assertFalse(control.save.is_set())
            control.save.set()
            yield None

        task.loop = loop
        saved = BaseRouteTask.edit_segment(task, self.route, 0, control, Mock(), self.store)
        self.assertEqual(saved.points, (RoutePoint(end),))

    def test_manager_lists_transferred_segments_and_recording_controls(self):
        self.store.save_segment(self.route, 0, self.segment)
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        tab = self.manager()
        tab.show()
        app.processEvents()
        self.assertEqual(tab.name, "路线管理")
        self.assertEqual(tab.segments.accessibleName(), "途径点")
        self.assertEqual(tab.segments.count(), 1)
        self.assertIn("途径点 1", tab.segments.item(0).text())
        self.assertEqual(tab.run_button.text(), "运行路线")
        self.assertLess(tab.run_button.y(), tab.delete.y())
        self.assertTrue(tab.preview.isEnabled())
        self.assertTrue(tab.delete.isEnabled())
        task = Mock()
        with patch.object(tab, "_launch", side_effect=lambda action, _: action(task, RecordingControl())):
            tab.preview.click()
        self.assertEqual(task.preview_segment.call_args.args, (tab.route, 0))
        self.assertIsInstance(task.preview_segment.call_args.kwargs["control"], RecordingControl)
        tab.control = RecordingControl()
        with patch.object(tab, "_launch", side_effect=lambda action, _: action(task, tab.control)):
            tab.append.click()
        self.assertEqual(task.edit_segment.call_args.args[:3], (tab.route, 1, tab.control))
        tab._progress("recording", "")
        self.assertFalse(tab.preview.isEnabled())
        self.assertFalse(tab.run_button.isEnabled())
        tab.save.click()
        self.assertTrue(tab.control.save.is_set())
        tab.close()

    def test_manager_starts_selected_type_as_normal_task_and_can_stop_pending_run(self):
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        tab = self.manager()
        walk = tab.route_task
        route = self.store.create("walk", self.area, self.waypoint, self.start, type_id="walk")
        route.meta_file.write_text(TWO_TYPES, encoding="utf-8")
        tab._refresh(route.directory.name)
        self.assertFalse(tab.run_button.isEnabled())
        self.store.save_segment(route, 0, self.segment)
        tab.show()
        app.processEvents()
        with (
            patch("src.gui.route_tab.start_task") as start,
            patch("src.gui.route_tab.stop_task") as stop,
            patch("src.gui.route_tab.start_pending", return_value=False) as pending,
        ):
            walk.config = {"路线队列": ["saved"], "循环运行": True}
            start.side_effect = lambda *_: setattr(pending, "return_value", True)
            tab.executor.current_task = object()  # An unrelated trigger check yields to the scheduler.
            tab.run_button.click()
            start.assert_called_once_with(walk, tab)
            self.assertEqual(walk.single_route_key, route.directory.name)
            self.assertEqual(walk.config, {"路线队列": ["saved"], "循环运行": True})
            self.assertEqual(tab.executor.onetime_tasks, [walk])
            tab._buttons()
            self.assertFalse(tab.delete.isEnabled())
            self.assertEqual(tab.run_button.text(), "停止路线")
            tab.run_button.click()
            stop.assert_called_once_with(walk)
            tab.hide()
            pending.return_value = False
            cast(TaskEventBus, communicate).task.emit(walk)
            self.assertIsNone(walk.single_route_key)
            self.assertEqual(walk.single_kind, "")

    def test_route_editor_waits_for_shared_host_to_finish_stopping_patrol(self):
        _app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        tab = self.manager()
        task = tab.route_task
        route = self.store.save_segment(self.route, 0, self.segment)
        task.single_kind = "patrol"
        task.running = True
        tab._refresh(route.directory.name)
        self.assertFalse(tab.run_button.isEnabled())
        self.assertFalse(tab.delete.isEnabled())
        with patch("src.gui.route_tab.start_single_route") as start:
            tab._run_route()
            start.assert_not_called()
        task.running = False
        task.single_kind = ""
        tab._buttons()
        self.assertTrue(tab.run_button.isEnabled())
        self.assertTrue(tab.delete.isEnabled())

    def test_editor_runs_once_without_changing_the_next_task_queue(self):
        _app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        tab = self.manager()
        task = tab.route_task
        route = self.store.save_segment(self.route, 0, self.segment)
        tab._refresh(route.directory.name)
        task.config = {"路线队列": ["saved"], "循环运行": True}
        task.loop = lambda **_: range(2)
        task.ensure_main = Mock()
        task.run_route = Mock()
        with (
            patch("src.gui.route_tab.start_task", side_effect=lambda *_: task.run()),
            patch("src.tasks.onetime.super_queue_task.route_store", self.store),
        ):
            tab.run_button.click()
        task.run_route.assert_called_once_with(route)
        self.assertIsNone(task.single_route_key)
        self.assertEqual(task.config, {"路线队列": ["saved"], "循环运行": True})

    def test_stop_tracks_running_route_when_next_task_selection_changes(self):
        _app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        tab = self.manager()
        task = tab.executor.onetime_tasks[0]
        route = self.store.save_segment(self.route, 0, self.segment)
        other = self.store.create("南线", self.area, self.waypoint, self.start, type_id="shiny")
        self.store.save_segment(other, 0, self.segment)
        tab._refresh(route.directory.name)
        tab.executor.current_task = task
        task.single_kind = "route"
        task.config["路线队列"] = [route.directory.name]

        def during_run(*_):
            task.config["路线队列"] = [other.directory.name]
            tab.routes.setCurrentIndex(tab.routes.findData(other.directory.name))
            self.assertFalse(tab.run_button.isEnabled())
            tab.routes.setCurrentIndex(tab.routes.findData(route.directory.name))
            self.assertEqual(tab.run_button.text(), "停止路线")
            with patch("src.gui.route_tab.stop_task") as stop:
                tab.run_button.click()
                stop.assert_called_once_with(task)
            raise TaskDisabledException()

        task.teleport_to = during_run
        task.loop = lambda **_: range(1)
        with self.assertRaises(TaskDisabledException):
            task.run_route(route)
        self.assertIsNone(task.running_route_key)

    def test_unknown_type_remains_visible_without_running_shiny_actions(self):
        _app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        tab = self.manager()
        route = self.store.create("future", self.area, self.waypoint, self.start, type_id="future")
        self.store.save_segment(route, 0, self.segment)
        tab._refresh(route.directory.name)
        self.assertIn("future", tab.origin.text())
        self.assertFalse(tab.run_button.isEnabled())
        self.assertFalse(tab.preview.isEnabled())
        self.assertFalse(tab.append.isEnabled())
        self.assertTrue(tab.delete.isEnabled())

    def test_new_route_dialog_selects_type_and_finds_actual_node(self):
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        tab = self.manager()
        tab.show()
        app.processEvents()
        dialog = _NewRouteDialog(tab)
        self.assertEqual(dialog.route_type.count(), 2)
        self.assertEqual(dialog.route_type.currentText(), "刷闪")
        self.assertEqual(dialog.route_type.itemText(dialog.route_type.findData("collect")), "收集")
        dialog.setParent(None)
        dialog.deleteLater()
        task = tab.route_task
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[35:211, 56:233] = _imread(FIXTURES / "map/nightfall_spawn_minimap.png")
        task._manual_frame = Mock(side_effect=[frame, frame.copy()])
        task.get_player_position = Mock()

        def submit(work, **_):
            job = SimpleNamespace(future=Future())
            job.future.set_result(work())
            return job

        tab.executor.submit = submit
        states = []

        def fill_dialog():
            dialog = tab.findChild(_NewRouteDialog)
            dialog.name_edit.setText("  ")
            states.append(dialog.ok_button.isEnabled())
            dialog.name_edit.setText(" 南线 ")
            dialog.route_type.setCurrentIndex(dialog.route_type.findData("collect"))
            dialog.ok_button.click()

        QTimer.singleShot(0, fill_dialog)
        tab.new.click()
        app.processEvents()
        self.assertEqual(states, [False])
        self.assertEqual(task._manual_frame.call_count, 2)
        task.get_player_position.assert_not_called()
        self.assertEqual((tab.route.name, tab.route.waypoint_id), ("南线", 1001005))
        self.assertEqual(tab.route.type_id, "collect")
        self.assertEqual(route_labels(tab.route), {"shiny": "刷闪", "collect": "收集"})
        self.assertEqual(tab.phase, "idle")
        tab.close()

    def test_delete_requires_confirmation_and_only_recycles_selected_route(self):
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        other = self.store.create("南线", self.area, self.waypoint, self.start, type_id="shiny")
        tab = self.manager()
        tab.show()
        app.processEvents()
        key = self.route.directory.name
        tab.routes.setCurrentIndex(tab.routes.findData(key))
        task = tab.executor.onetime_tasks[0]
        task.config = {"路线队列": [key, other.directory.name, key]}

        def press(confirm):
            dialog = next(d for d in tab.findChildren(Dialog) if d.isVisible())
            (dialog.ok_button if confirm else dialog.cancel_button).click()

        def recycle(path):
            Path(path).rename(self.root / "recycled")
            return True

        with patch(
            "src.route.store.QFile", side_effect=lambda p: SimpleNamespace(moveToTrash=lambda: recycle(p))
        ) as move:
            QTimer.singleShot(0, lambda: press(False))
            tab.delete.click()
            move.assert_not_called()
            self.assertEqual(task.config["路线队列"], [key, other.directory.name, key])
            QTimer.singleShot(0, lambda: press(True))
            tab.delete.click()
            move.assert_called_once_with(str(self.route.directory.resolve()))
        self.assertEqual(self.store.folders(), [other.directory.name])
        self.assertEqual(tab.route.name, "南线")
        self.assertEqual(task.config["路线队列"], [key, other.directory.name, key])
        tab.close()

    def test_delete_rejects_paths_outside_route_library(self):
        with patch("src.route.store.QFile.moveToTrash") as move:
            for key in ("..", "../source", str(self.root)):
                with self.assertRaises(ValueError):
                    self.store.delete(key)
            move.assert_not_called()

    def test_unreadable_minimap_falls_back_to_actual_map_position(self):
        task = SuperQueueTask(Mock(), Mock())
        task._manual_frame = Mock()
        task.get_player_position = Mock()
        task._manual_frame.return_value = np.zeros((540, 960, 3), np.uint8)
        task.get_player_position.return_value = SimpleNamespace(area_id=self.area.id, x=self.start[0], z=self.start[1])
        route = task.create_route("南线", "shiny", self.store)
        self.assertEqual(route.waypoint_id, self.waypoint.id)
        task.get_player_position.assert_called_once()

    def test_single_minimap_fix_cannot_create_route_away_from_a_teleport(self):
        task = SuperQueueTask(Mock(), Mock())
        task._manual_frame = Mock()
        task.get_player_position = Mock()
        scene = np.zeros((1080, 1920, 3), np.uint8)
        scene[35:211, 56:233] = _imread(FIXTURES / "map/nightfall_spawn_minimap.png")
        task._manual_frame.side_effect = [scene, np.zeros_like(scene)]
        task.get_player_position.return_value = SimpleNamespace(area_id=self.area.id, x=1200, z=900)
        store = Mock()
        with self.assertRaises(RouteNavigationError):
            task.create_route("南线", "shiny", store)
        store.create.assert_not_called()

    def test_background_recording_accepts_frames_but_rejects_a_replaced_window(self):
        task = Mock()
        task.executor.exit_event.is_set.return_value = False
        task.hwnd = Mock(hwnd=73, top_hwnd=73)
        task.hwnd.is_foreground.return_value = False
        frame = object()
        task.executor.method.get_frame.return_value = frame
        with (
            patch("src.core.game_window.win32gui.IsWindow", return_value=True),
            patch("src.core.game_window.win32gui.IsIconic", return_value=False),
            patch("src.route.navigation.win32gui.GetForegroundWindow", return_value=12),
        ):
            self.assertIs(BaseRouteTask._recording_frame(task), frame)

            def replace(**kwargs):
                task.hwnd.hwnd = 74
                return frame

            task.executor.method.get_frame.side_effect = replace
            self.assertIsNone(BaseRouteTask._recording_frame(task))
        task._inspect_frame.assert_called_once_with(frame)
        task.hwnd.bring_to_front.assert_not_called()


class TestMovementObservations(unittest.TestCase):
    def test_minimap_keeps_camera_and_body_separate_after_turning_in_place(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[55:192, 77:214] = _imread(FIXTURES / "map/turned_camera_minimap.png")
        for size in ((1920, 1080), (1280, 720), (2560, 1440)):
            scaled = cv2.resize(frame, size)
            self.assertAlmostEqual(minimap_heading(scaled, camera=True), 85, delta=3)
            self.assertAlmostEqual(minimap_heading(scaled), 46, delta=5)
        self.assertIsNone(minimap_heading(np.zeros_like(frame), camera=True))

    def test_takeoff_aligns_camera_even_if_body_already_faces_departure(self):
        task, keys = Mock(), Mock()
        task._face_departure = BaseRouteTask._face_departure.__get__(task)
        task.active_time.return_value = 0.0
        task.loop.side_effect = [range(4), [4]]
        locator = Mock()
        locator.locate.return_value = (0, 0)
        locator.area.projection.rotation_deg = 0
        poses = [RoutePose((0, 0), True), RoutePose((5, 0), True)]

        def heading(frame, *, camera=False):
            return (0, 36, 72, 90)[frame] if camera else 90

        with patch("src.route.navigation.minimap_heading", side_effect=heading):
            BaseRouteTask._face_takeoff(task, locator, poses, keys)
        self.assertGreater(task._route_turn.call_count, 0)
        self.assertTrue(all(dx > 0 and dy == 0 for (dx, dy), _ in task._route_turn.call_args_list))
        self.assertNotIn(call("w"), keys.set.call_args_list)

    def test_turn_retries_stationary_heading_without_repeating_a_delayed_turn(self):
        task, locator = Mock(), Mock()
        task.loop.return_value = [0, 0, 0, 15, 45, 90]
        task.active_time.side_effect = [0.0, 0.1, 0.6, 0.7, 0.8]
        locator.locate.return_value = (0, 0)
        locator.area.projection.rotation_deg = 0
        with patch("src.route.navigation.minimap_heading", side_effect=lambda f, **_: f):
            self.assertTrue(BaseRouteTask._face_departure(task, locator, direction=90))
        self.assertEqual(task._route_turn.call_args_list, [call(460, 0)] * 2)

    def test_heading_reads_rotated_player_chevrons_at_different_resolutions(self):
        for fixture, expected in (("forest_node", 232), ("nightfall_spawn", 0)):
            frame = np.zeros((1080, 1920, 3), np.uint8)
            frame[35:211, 56:233] = _imread(FIXTURES / f"map/{fixture}_minimap.png")
            for size in ((1920, 1080), (2560, 1440), (1280, 720)):
                heading = minimap_heading(cv2.resize(frame, size))
                self.assertIsNotNone(heading)
                self.assertLess(abs((heading - expected + 180) % 360 - 180), 14)
        self.assertIsNone(minimap_heading(np.zeros_like(frame)))

    def test_lookahead_keeps_order_at_hairpin(self):
        poses = [RoutePose(p, False) for p in ((0, 0), (0, 8), (2, 8), (2, 0))]
        line = RecordedLine(poses)
        # Despite being on top of the return branch, there are two bends still ahead.
        np.testing.assert_allclose(line.steer((2, 4), 6), (0, 8))
        self.assertEqual(line.edge, 0)
        np.testing.assert_allclose(line.steer((0, 8), 6), (2, 8))
        np.testing.assert_allclose(line.steer((2, 8), 4), (2, 4))

    def test_dismount_inertia_can_pass_nearby_samples_but_not_the_next_turn(self):
        poses = [RoutePose(p, False) for p in ((0, 0), (1, 0), (3, 0), (10, 0), (10, 3))]
        line = RecordedLine(poses)
        line.join_after_mount_change((6.8, 0.3))
        self.assertEqual(line.edge, 2)
        np.testing.assert_allclose(line.steer((6.8, 0.3), 5), (10, 0))
        line = RecordedLine(poses)
        line.join_after_mount_change((10, 2.6))
        self.assertEqual(line.edge, 0)

    def test_airborne_bend_rejoins_the_next_edge_instead_of_circling_a_missed_fix(self):
        points = [(-608.46, -49.65), (-606.89, -51.20), (-603.23, -52.78), (-600.58, -52.37)]
        line = RecordedLine([RoutePose(p, True) for p in points])
        target = line.steer((-604.1, -49.2), 6)
        self.assertEqual(line.edge, 1)
        np.testing.assert_allclose(target, points[-1])
        # A slightly wider take-off crosses two fixes before returning to the corridor.
        points = [(-610.52, -48.32), *points, (-598.36, -51.81)]
        line = RecordedLine([RoutePose(p, True) for p in points])
        target = line.steer((-602.3, -50.7), 7)
        self.assertGreaterEqual(line.edge, 3)
        np.testing.assert_allclose(target, points[-1])
        hairpin = RecordedLine([RoutePose(p, True) for p in ((0, 0), (0, 5), (5, 5), (0, 0))])
        hairpin.steer((4, 5), 6)
        self.assertEqual(hairpin.edge, 0)

    def test_dense_samples_keep_forward_held_across_every_waypoint(self):
        poses = [RoutePose((0, z), False) for z in range(0, 21, 2)]
        device = Mock(spec=BaseInteraction)
        task = Mock()
        frames = [(0, z) for z in np.arange(0, 21, 0.8)]
        clock = iter(np.arange(0, 8, 0.09))
        task.active_time.side_effect = lambda: next(clock)
        task.loop.return_value = iter(frames)
        locator = Mock(position=(0, 0))
        locator.locate.side_effect = lambda f, **_: f
        locator.area.projection.rotation_deg = 0
        with (
            RouteKeys(device, lambda: True) as keys,
            patch(
                "src.route.navigation.minimap_heading",
                return_value=0,
            ),
        ):
            BaseRouteTask._follow_line(task, locator, poses, keys)
            self.assertEqual(keys.held, {"w"})
        device.send_key_down.assert_called_once_with("w", activate=False)
        device.send_key_up.assert_called_once_with("w")

    def test_flight_clears_a_stall_and_dismounts_on_the_recorded_course(self):
        task, flight, keys = Mock(), Mock(), Mock()
        poses = [RoutePose((0, z), True) for z in range(0, 31, 2)]
        task.loop.return_value = [(0, z) for z in [*range(6), *([5] * 30), *range(6, 31)]]
        task.active_time.side_effect = iter(np.arange(0, 10, 0.1))
        flight.in_motion.side_effect = lambda frame, *_: (int(frame[1] == 5), 0)
        locator = Mock(position=(0, 0))
        locator.area.projection.rotation_deg = 0
        locator.locate.side_effect = lambda frame, **_: frame
        with patch("src.route.navigation.minimap_heading", return_value=0):
            self.assertTrue(BaseRouteTask._follow_line(task, locator, poses, keys, flight, dismount_at=(0, 31)))
        commands = keys.set.call_args_list
        stalled = commands[5:36]
        self.assertEqual(stalled[0], call("w", "space"))
        released = stalled.index(call("w"))
        self.assertIn(call("w", "space"), stalled[released + 1 :])  # one clearance probe
        self.assertIn(call(), stalled)  # reissue held movement after a stationary fix
        self.assertEqual([cmd for cmd in stalled if cmd != call()][-8:], [call("w")] * 8)

    def test_blocked_climb_and_level_rejoin_back_away_and_rise_once_before_resuming(self):
        for lift in (0, 1):
            with self.subTest(lift=lift):
                task, flight, keys = Mock(), Mock(), Mock()
                poses = [RoutePose((0, z), True, lift=lift) for z in (0, 6, 30)]
                task.loop.return_value = [(0, z) for z in [0, 3, *([5] * 68), *range(6, 31)]]
                task.active_time.side_effect = iter(np.arange(0, 20, 0.1))
                flight.in_motion.return_value = lift, 0
                locator = Mock(position=(0, 0))
                locator.area.projection.rotation_deg = 0
                locator.locate.side_effect = lambda frame, **_: frame
                with patch("src.route.navigation.minimap_heading", return_value=0):
                    BaseRouteTask._follow_line(task, locator, poses, keys, flight)
                groups = [key for key, _ in groupby(keys.set.call_args_list)]
                start = groups.index(call("s", "space"))
                self.assertEqual(groups[start + 1], call("space"))
                self.assertEqual(groups.count(call("s", "space")), 1)
                forward = call("w", "space") if lift else call("w")
                self.assertIn(forward, groups[start + 2 :])

    def test_moving_dismount_accepts_a_stop_at_the_measured_release(self):
        poses = [RoutePose((0, z), True) for z in (0, 10)]
        for release, stopped, expected in [((0, 13), (0, 13), True), ((4, 10), (0, 10), False)]:
            task, keys, flight = Mock(), Mock(), Mock()
            locator = Mock(position=stopped)
            locator.area.projection.rotation_deg = 0
            locator.locate.return_value = stopped
            task.loop.return_value = range(20)
            task.active_time.side_effect = iter(np.arange(0, 5, 0.1))
            flight.in_motion.return_value = 0, 0
            with patch("src.route.navigation.minimap_heading", return_value=0):
                result = BaseRouteTask._follow_line(task, locator, poses, keys, flight, dismount_at=release)
            self.assertIs(result, expected)

    def test_hover_and_landing_use_only_landmarks(self):
        frame = cv2.imread(str(FIXTURES / "kibo/shiny_field.jpg"))
        pose = RoutePose((4, 5), True, scene=encode_scene(scene_image(frame)))
        task, keys = Mock(), Mock()
        task.loop.return_value = [frame] * 5
        locator = Mock()
        locator.locate.return_value = pose.xz
        flight = FlightControl()
        BaseRouteTask._settle_flight(task, locator, pose, keys, flight)
        task.active_time.side_effect = [0.0, 0.1, 0.35, 0.7]
        BaseRouteTask._landed(task, locator)

    def test_short_hover_correction_waits_for_drift_to_stop(self):
        task, locator, keys = Mock(), Mock(), Mock()
        pose = RoutePose((0, 8), True, scene=b"reference")
        locator.locate.side_effect = [(0, 4), pose.xz, pose.xz]
        task._resting_position.side_effect = [(0, 4), pose.xz]
        task.loop.return_value = range(3)
        flight = Mock()
        flight.scenery.return_value.rotation_and_parallax.return_value = np.zeros(2), 0
        BaseRouteTask._settle_flight(task, locator, pose, keys, flight)
        task._pulse.assert_called_once_with(("w",), 0.2)
        self.assertEqual(task._resting_position.call_count, 2)
        task._follow_line.assert_not_called()

    def test_unmeasurable_hover_releases_the_probe_and_keeps_its_reference(self):
        pose = RoutePose((0, 8), True, scene=b"reference", lift=1)
        task, keys, locator, flight = Mock(), Mock(), Mock(), Mock()
        locator.locate.return_value = pose.xz
        task.loop.return_value = range(12)
        task.active_time.side_effect = iter(i / 10 for i in range(12))
        match = flight.scenery.return_value
        match.rotation_and_parallax.return_value = np.zeros(2), 10
        match.vertical_steps.return_value = None
        with self.assertRaises(RouteNavigationError):
            BaseRouteTask._settle_flight(task, locator, pose, keys, flight)
        self.assertIn(call("space"), keys.set.call_args_list)
        self.assertEqual(keys.set.call_args_list[-6:], [call()] * 6)

    def test_short_airborne_correction_moves_backwards_with_the_camera_still(self):
        task, keys, flight = Mock(), Mock(), Mock()
        poses = [RoutePose((0, z), True) for z in (8, 0)]
        locator = Mock(position=poses[0].xz)
        locator.area.projection.rotation_deg = 0
        locator.locate.side_effect = lambda frame, **_: frame
        task.loop.return_value = [(0, z) for z in range(8, -1, -1)]
        task.active_time.side_effect = iter(np.arange(0, 5, 0.1))
        flight.in_motion.return_value = 0, 0
        with patch("src.route.navigation.minimap_heading", return_value=0):
            BaseRouteTask._follow_line(task, locator, poses, keys, flight)
        commands = keys.set.call_args_list
        first_release = commands.index(call())
        self.assertGreater(first_release, 0)
        self.assertEqual(commands[:first_release], [call("s")] * first_release)
        task._route_turn.assert_not_called()

    def test_airborne_arrival_releases_the_brake_between_probes_while_still_gliding(self):
        task, keys, flight = Mock(), Mock(), Mock()
        poses = [RoutePose((0, 0), True), RoutePose((0, 30), True)]
        locator = Mock(position=poses[0].xz)
        locator.area.projection.rotation_deg = 0
        locator.locate.side_effect = lambda frame, **_: frame
        task.loop.return_value = [(0, z) for z in (*range(31), *([30] * 15))]
        task.active_time.side_effect = iter(np.arange(0, 8, 0.1))
        flight.in_motion.return_value = 0, 0
        with patch("src.route.navigation.minimap_heading", return_value=0):
            BaseRouteTask._follow_line(task, locator, poses, keys, flight, stop_at_end=True)
        self.assertIn(call("w"), keys.set.call_args_list)
        self.assertIn(call(), keys.set.call_args_list)
        pulses = [len(list(group)) for command, group in groupby(keys.set.call_args_list) if command == call("s")]
        self.assertTrue(pulses)
        self.assertLessEqual(max(pulses), 2)

    def test_flight_recovers_an_overshot_corner_without_turning_or_lifting(self):
        task, keys, flight = Mock(), Mock(), Mock()
        poses = [RoutePose(p, True, lift=1) for p in ((0, 0), (0, 10), (10, 10))]
        locator = Mock(position=(0, 0))
        locator.area.projection.rotation_deg = 0
        locator.locate.side_effect = lambda frame, **_: frame
        # A delayed fix puts the mount past a right-angle bend. It must first go back.
        task.loop.return_value = [(0, 0), (0, 3), (0, 6), (0, 15), (0, 16), (0, 15), (0, 10), (3, 10), (6, 10), (9, 10)]
        task.active_time.side_effect = iter(np.arange(0, 5, 0.16))
        flight.in_motion.return_value = 1, 0
        with patch("src.route.navigation.minimap_heading", return_value=0):
            BaseRouteTask._follow_line(task, locator, poses, keys, flight)
        self.assertIn(call("s"), keys.set.call_args_list)
        self.assertNotIn(call("s", "space"), keys.set.call_args_list)
        task._face_departure.assert_called_once()

    def test_takeoff_and_slow_forward_climb_do_not_request_a_stationary_hover(self):
        # These fixes from a moving take-off contain two sub-metre runs and a camera tilt.
        xz = [
            (-612.15, -49.07),
            (-611.33, -48.75),
            (-610.06, -48.05),
            (-608.06, -47.19),
            (-606.19, -46.31),
            (-606.13, -45.51),
            (-605.95, -44.90),
            (-604.88, -44.33),
        ]
        poses = [RoutePose(p, True, lift=int(i >= 2)) for i, p in enumerate(xz)]
        self.assertEqual(list(_flight_hovers(poses)), [])

    def test_stationary_hover_requires_vertical_motion_and_accepts_old_recordings(self):
        poses = [RoutePose((x, 1), True, lift=1) for x in (0, 1.0, 1.8, 2.0, 2.12, 2.14, 3.0)]
        self.assertEqual(list(_flight_hovers(poses)), [(2, 5)])
        # An old route can still show a vertical displacement without a lift key.
        a = RoutePose((1, 2), True, scene=b"first")
        b = RoutePose((1.05, 2), True, scene=b"last")
        with patch("src.route.navigation.Scenery.decode") as decode:
            match = decode.return_value.match.return_value
            match.rotation_and_parallax.side_effect = [((10, 25), 0.4), ((1, 2), 3.1)]
            self.assertEqual(list(_flight_hovers([a, b])), [])
            self.assertEqual(list(_flight_hovers([a, b])), [(0, 1)])

    def test_recording_keeps_lift_duration_and_release_without_landmarks(self):
        recorder = RouteRecorder()
        blank = np.zeros((270, 480), np.uint8)
        for now, lift in [(1.0, 1), (1.11, 1), (1.39, 0), (3.0, -1), (3.23, 0)]:
            recorder.observe((1, 2), True, False, blank, lift=lift, now=now)
        path = recorder.finish()
        self.assertEqual(
            [(p.lift, p.lift_seconds) for p in path], [(1, 0.11), (1, 0.28), (0, None), (-1, 0.23), (0, None)]
        )
        self.assertEqual(list(_flight_hovers(path)), [(0, 4)])

    def test_hover_replays_each_direction_once_without_waiting_for_intermediate_photos(self):
        task, locator, keys, flight = Mock(), Mock(), Mock(), Mock()
        locator.locate.return_value = (0, 0)
        task.loop.side_effect = lambda **kwargs: [object()]
        path = [
            RoutePose((0, 0), True, lift=lift, lift_seconds=dt)
            for lift, dt in [(1, 0.25), (1, 0.5), (0, None), (-1, 0.125), (0, None)]
        ]
        with patch("src.route.navigation.scene_image"), patch("src.route.navigation.Scenery"):
            BaseRouteTask._replay_hover(task, locator, path, keys, flight)
        self.assertEqual([c.kwargs["time_out"] for c in task.loop.call_args_list], [0.75, 0.125])
        self.assertEqual(keys.set.call_args_list, [call("space"), call(), call("ctrl"), call()])
        task._settle_flight.assert_not_called()

    def test_hover_keeps_last_timed_interval_when_release_drifts_outside_stationary_cluster(self):
        path = [RoutePose((x, 0), True, lift=1, lift_seconds=0.25) for x in (0, 0.1, 0.2)]
        path.extend([RoutePose((0.9, 0), True), RoutePose((4, 0), True)])
        self.assertEqual(list(_flight_hovers(path)), [(0, 3)])

    def test_untimed_hover_can_climb_when_old_photos_do_not_match_current_lighting(self):
        task, locator, keys, flight = Mock(), Mock(), Mock(), Mock()
        path = [RoutePose((0, 0), True, lift=1)] * 8 + [RoutePose((0, 0), True)]
        locator.locate.return_value = (0, 0)
        task.loop.return_value = range(3)
        task.active_time.side_effect = [0.0, 0.25, 0.5]
        with patch("src.route.navigation.scene_image"), patch("src.route.navigation.Scenery") as scene:
            scene.return_value.match.return_value.rotation_and_parallax.return_value = ((0, 0), 3)
            BaseRouteTask._replay_hover(task, locator, path, keys, flight)
        task.loop.assert_called_once_with(time_out=2.0, raise_if_time_out=False)
        self.assertEqual(keys.set.call_args_list, [call("space")] * 3 + [call()])
        task._settle_flight.assert_not_called()

    def test_untimed_hover_requires_live_movement_and_releases_on_lost_position(self):
        path = [RoutePose((0, 0), True, lift=1)] * 12
        for lost in (True, False):
            task, locator, keys = Mock(tr=str), Mock(), Mock()
            task.loop.return_value = range(5)
            task.active_time.side_effect = (0.0, 0.3, 0.6, 0.9, 1.2)
            locator.locate.side_effect = [(0, 0), None] if lost else [(0, 0)] * 5
            with patch("src.route.navigation.scene_image"), patch("src.route.navigation.Scenery") as scene:
                scene.return_value.match.return_value = None
                with self.assertRaises(RouteNavigationError):
                    BaseRouteTask._replay_hover(task, locator, path, keys, Mock())
            self.assertIn(call("space"), keys.set.call_args_list)
            self.assertEqual(keys.set.call_args, call())

    def test_navigation_failure_distinguishes_lost_fixes_from_a_stalled_leg(self):
        poses = [RoutePose(p, False) for p in ((0, 0), (0, 12))]
        for fix, reason in ((None, "小地图定位中断"), ((0, 0), "连续 6 秒")):
            with self.subTest(fix=fix), patch("src.route.navigation.minimap_heading", return_value=0):
                task, keys, locator = Mock(), Mock(), Mock(position=(0, 0))
                task.tr = str
                task.loop.return_value = range(10)
                task.active_time.side_effect = iter(range(20))
                locator.locate.return_value = fix
                task.find_one.return_value = None
                locator.area.projection.rotation_deg = 0
                with self.assertRaisesRegex(RouteNavigationError, reason) as stopped:
                    BaseRouteTask._follow_line(task, locator, poses, keys)
                self.assertEqual(keys.set.call_args, call())
                if fix is not None:
                    self.assertIsInstance(stopped.exception, RoutePathBlocked)
                    self.assertIn("0.0, 12.0", str(stopped.exception))
                else:
                    self.assertNotIsInstance(stopped.exception, RoutePathBlocked)

    def test_boss_intro_releases_movement_and_resumes_from_a_fresh_fix(self):
        task, keys, locator = Mock(tr=str), Mock(), Mock(position=(0, 0))
        locator.area.projection.rotation_deg = 0
        poses = [RoutePose((0, z), False) for z in (0, 20)]
        clock = 0.0
        frames = iter(
            [(0.1, (0, 0)), (0.4, None), (3.2, None), (15.0, None), (36.0, (0, 0)), (37.0, (0, 10)), (38.0, (0, 20))]
        )

        def next_frame():
            nonlocal clock
            clock, position = next(frames)
            if clock in (15.0, 36.0):
                self.assertEqual(keys.set.call_args, call())
            return clock, position

        task.active_time.side_effect = lambda: clock
        task.next_frame.side_effect = next_frame
        task.loop = BaseRouteTask.loop.__get__(task)
        locator.locate.side_effect = lambda frame, **_: frame[1]
        with patch("src.route.navigation.minimap_heading", return_value=0):
            BaseRouteTask._follow_line(task, locator, poses, keys)
        task.find_one.assert_called_once_with(FeatureList.skip_dialog, frame=(3.2, None))
        task.click.assert_not_called()
        self.assertEqual(keys.set.call_args, call("w"))

    def test_boss_intro_wait_is_bounded_and_propagates_a_shiny_pause(self):
        for pause in (False, True):
            with self.subTest(pause=pause):
                task, keys, locator = Mock(tr=str), Mock(), Mock(position=(0, 0))
                task.loop = BaseRouteTask.loop.__get__(task)
                times = iter((0.0, 3.1, 65.0))
                task.now = next(times)
                task.active_time.side_effect = lambda: task.now

                def next_frame():
                    task.now = next(times)
                    if pause and task.now > 60:
                        raise RoutePause("found", None)
                    return object()

                task.next_frame.side_effect = next_frame
                locator.locate.return_value = None
                poses = [RoutePose((0, z), False) for z in (0, 20)]
                with self.assertRaises(RoutePause if pause else RouteNavigationError):
                    BaseRouteTask._follow_line(task, locator, poses, keys)
                keys.set.assert_called_once_with()
                task.click.assert_not_called()

    def test_ground_steering_releases_a_persistent_target_lock_before_rejoining(self):
        poses = [RoutePose((0.0, z), False) for z in (0.0, 20.0)]
        for still_locked in (True, False):
            with self.subTest(still_locked=still_locked):
                task, keys = Mock(), Mock()
                locator = Mock(position=(0.0, 0.0))
                locator.area.projection.rotation_deg = 0
                locator.locate.side_effect = lambda frame, **_: frame
                task.active_time.side_effect = iter(np.arange(0, 8, 0.2))
                locked, unlocked = object(), object()
                checks = [locked, None, locked, unlocked] if still_locked else [unlocked]
                task.loop.side_effect = [[(0.0, 0.0)] * 9 + [(0.0, 7.0), (0.0, 19.5)], checks]

                def lock_visible(frame):
                    if frame is locked or frame is unlocked:
                        self.assertEqual(keys.set.call_args, call())
                        return frame is locked
                    return not task.middle_click.called and task.loop.call_count == 1

                task.has_target_lock.side_effect = lock_visible
                with patch("src.route.navigation.minimap_heading", return_value=90.0):
                    BaseRouteTask._follow_line(task, locator, poses, keys)
                self.assertEqual(task.middle_click.call_count, 2 if still_locked else 0)
                self.assertEqual(task._face_departure.call_count, int(still_locked))

    def test_steering_converges_with_delayed_heading_and_different_sensitivities(self):
        for flying, sensitivity in ((True, 0.065), (True, 0.145), (False, 0.045), (False, 0.22)):
            steer = RouteSteering(flying)
            pending = deque()
            heading = 0.0
            for step in range(60):
                now = step * 0.1
                while pending and now - pending[0][0] >= steer.delay:
                    heading += pending.popleft()[1] * sensitivity
                dx = steer.turn(now, 0.1, heading, 85)
                if dx:
                    steer.sent(now, dx)
                    pending.append((now, dx))
                if step >= 40:
                    self.assertAlmostEqual(heading, 85, delta=2.2)
                    self.assertEqual(dx, 0)

    def test_held_keys_release_without_another_frame_and_on_exception(self):
        foreground, released = Event(), Event()
        foreground.set()
        device = Mock(spec=BaseInteraction)
        device.send_key_up.side_effect = lambda _: released.set()
        with self.assertRaises(RoutePause), RouteKeys(device, foreground.is_set) as keys:
            keys.set("w", "space")
            keys.set("w")
            released.clear()
            foreground.clear()
            self.assertTrue(released.wait(1))
            foreground.set()
            keys.set("w")
            raise RoutePause("found", None)
        self.assertEqual([c.args[0] for c in device.send_key_up.call_args_list], ["space", "w", "w"])

    def test_watchdog_releases_other_keys_and_retries_a_refused_release(self):
        device = Mock(spec=BaseInteraction)
        other_released, allow_retry, retried = Event(), Event(), Event()
        refused = None

        def release(key):
            nonlocal refused
            if refused is None:
                refused = key
            if key != refused:
                other_released.set()
            elif allow_retry.is_set():
                retried.set()
            else:
                raise RuntimeError("focus changed")

        device.send_key_up.side_effect = release
        with RouteKeys(device, lambda: True) as keys:
            keys.set("w", "space")
            with keys.lock:
                keys.until = 0  # No more frames arrive to renew either hold.
            try:
                self.assertTrue(other_released.wait(2))
                with keys.lock:
                    self.assertEqual(keys.held, {refused})
            finally:
                allow_retry.set()
            self.assertTrue(retried.wait(2))
        self.assertFalse(keys.held)

    def test_minimap_fixes_world_position_across_resolutions_and_rejects_hidden_map(self):
        mini = _imread(FIXTURES / "map/forest_node_minimap.png")
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[35:211, 56:233] = mini
        area = map_catalog()[100000]
        spawn = area.waypoint(1000003).spawn_xz
        assert spawn is not None
        for size in ((1920, 1080), (2560, 1440), (1280, 720)):
            locator = MinimapLocator(area, (spawn[0] + 4, spawn[1] - 6))
            pos = locator.locate(cv2.resize(frame, size))
            self.assertIsNotNone(pos)
            assert pos is not None
            self.assertLess(math.dist(pos, spawn), 1.7)
            self.assertIsNone(locator.locate(np.zeros_like(frame)))

    def test_stationary_time_drops_out_and_ground_bend_stays(self):
        recorder = RouteRecorder()
        positions = [(0, 0)] * 90 + [(2, 0), (4, 0), (6, 0), (6, 2), (6, 4)]
        for p in positions:
            recorder.observe(p, False, False)
        self.assertEqual([p.xz for p in recorder.finish()], [(0, 0), (6, 0), (6, 4)])

    def test_ground_simplification_keeps_a_return_along_the_same_road(self):
        recorder = RouteRecorder()
        for x in (0, 4, 8, 12, 8, 4, 8, 12, 16):
            recorder.observe((x, 0), False, False)
        self.assertEqual([p.xz[0] for p in recorder.finish()], [0, 12, 4, 16])

    def test_aligned_departure_does_not_turn_back_to_the_stationary_body_arrow(self):
        task, locator, keys = Mock(), Mock(position=(0, 0)), Mock()
        locator.area.projection.rotation_deg = 0
        locator.locate.side_effect = lambda frame, **_: frame
        task.loop.return_value = [(0, 0), (0, 0), (0, 19.5)]
        task.active_time.side_effect = iter(np.arange(0, 3, 0.1))
        with patch("src.route.navigation.minimap_heading", side_effect=lambda f, camera=False: 0 if camera else 180):
            BaseRouteTask._follow_line(
                task, locator, [RoutePose((0, z), False) for z in (0, 20)], keys, align_departure=True
            )
        task._face_departure.assert_called_once()
        task._route_turn.assert_not_called()

    def test_hover_approach_can_stop_just_short_of_dense_last_fixes(self):
        task, locator, keys, flight = Mock(), Mock(position=(0, 0)), Mock(), Mock()
        locator.area.projection.rotation_deg = 0
        locator.locate.side_effect = lambda frame, **_: frame
        task.loop.return_value = [(0, z) for z in [0, 3, 6, 8, *([8.4] * 25)]]
        task.active_time.side_effect = iter(np.arange(0, 15, 0.1))
        flight.in_motion.return_value = (0, 0)
        poses = [RoutePose((0, z), True) for z in (0, 6, 9.6, 9.8, 10)]
        with patch("src.route.navigation.minimap_heading", return_value=0):
            BaseRouteTask._follow_line(task, locator, poses, keys, flight, stop_at_end=True)
        self.assertIn(call("w"), keys.set.call_args_list)
        self.assertEqual(keys.set.call_args, call())

    def test_hovering_drops_animated_scenery_and_keeps_pitched_forward_climb(self):
        recorder = RouteRecorder()
        frame = np.zeros((270, 480), np.uint8)
        with patch("src.route.navigation.Scenery") as scenery:
            scenery.return_value.match.return_value.rotation_and_parallax.return_value = ((0, 1), 3)
            for _ in range(12):
                recorder.observe((0, 0), True, False, frame)
            self.assertEqual(len(recorder.path), 1)
            recorder.observe((0, 0), True, False, frame, steering=True)
        self.assertEqual(len(recorder.path), 2)

    def test_vertical_feedback_separates_pitch_from_measured_mount_speed(self):
        points = np.random.default_rng(18).uniform((86, 54), (396, 219), (65, 2))
        fields = _rotation_fields(points)
        depth_flow = np.column_stack((np.zeros(65), np.linspace(1, 9, 65)))
        for speed in (0.5, 1.5):
            goal = points + 3 * depth_flow + fields @ [3, -2]
            after = points + speed * depth_flow + fields @ [1, 2]
            ids = np.arange(len(points))
            steps = SceneMatch(ids, goal, points).vertical_steps(SceneMatch(ids, goal, after))
            self.assertAlmostEqual(steps, (3 - speed) / speed, delta=0.35)


class TestRouteTravel(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.executor = Mock(current_job=None)
        self.executor.sleep.side_effect = self.advance
        self.task = SuperQueueTask(self.executor, SimpleNamespace(tr=str))
        self.task.active_time = lambda: self.now
        self.scheduler = Mock(inspection_interval=0.18)
        self.task.scheduler = self.scheduler
        self.open_map = self.task.open_region_map = Mock()
        self.task._select_waypoint = Mock(return_value="selected")
        self.task._travel_button = Mock(return_value=Box(1640, 984, 58, 33, name="传送"))
        spawn = map_catalog()[101000].waypoint(1010010).spawn_xz
        assert spawn is not None
        self.position = self.task.get_player_position = Mock(
            return_value=SimpleNamespace(area_id=101000, x=spawn[0], z=spawn[1])
        )
        self.task._map_hud = lambda frame: frame == "hud"
        self.task.is_loading_screen = lambda frame=None: frame == "loading"

    def advance(self, seconds):
        self.now += seconds

    def test_teleport_survives_capture_timeout_after_click_and_during_arrival(self):
        # 首次取帧超时发生在点击传送后的等待中。第二次应打断主界面的连续可见计时。
        frames = iter([(6, None), (12, "loading"), (18, "hud"), (24, None), (25, "hud"), (25.6, "hud"), (26.2, "hud")])

        def next_frame():
            self.now, frame = next(frames)
            return frame

        self.executor.next_frame.side_effect = next_frame
        self.task.teleport_to(101000, 1010010)
        self.assertEqual(self.now, 26.2)
        self.executor.interaction.click.assert_called_once()
        self.open_map.assert_called_once_with(101000)
        self.position.assert_called_once()
        self.assertEqual(self.scheduler.on_frame.call_args_list, [call("loading")] + [call("hud")] * 4)
        with self.assertRaises(RouteNavigationError):
            self.task._inspect_frame(None)

    def test_travel_retargets_after_lost_clicks_and_stops_once_loading_begins(self):
        frames = iter([(1, "panel"), (2.5, "panel"), (3, "loading"), (4, "panel"), (5, "hud"), (6.2, "hud")])

        def next_frame():
            self.now, frame = next(frames)
            return frame

        self.executor.next_frame.side_effect = next_frame
        self.task._travel_button = Mock(side_effect=[Box(x, 984, 58, 33) for x in (1600, 1610, 1620)])
        self.task.teleport_to(101000, 1010010)
        self.assertEqual(self.task._travel_button.call_count, 3)
        self.assertEqual(self.executor.interaction.click.call_count, 3)
        self.position.assert_called_once()

    def test_loading_during_map_recovery_waits_without_sending_escape(self):
        self.executor.next_frame.side_effect = lambda: "loading" if self.now < 15 else "hud"
        self.task._map_text = Mock(return_value=True)
        self.task._return_map_hud()
        self.assertGreaterEqual(self.now, 16)
        self.task._map_text.assert_not_called()
        self.executor.interaction.send_key.assert_not_called()

    def test_teleport_does_not_accept_the_old_hud_before_loading(self):
        self.executor.next_frame.side_effect = lambda: "loading" if 1.2 <= self.now < 4 else "hud"
        self.task.teleport_to(101000, 1010010)
        self.assertGreaterEqual(self.now, 5)
        self.executor.interaction.click.assert_called_once()

    def test_permanent_capture_loss_keeps_arrival_timeout_and_never_moves(self):
        def missing():
            self.advance(6)
            return None

        self.executor.next_frame.side_effect = missing
        with self.assertRaises(MapArrivalTimeout):
            self.task.teleport_to(101000, 1010010)
        self.assertGreaterEqual(self.now, 65)
        self.assertLess(self.now, 72)
        self.position.assert_not_called()
        self.executor.interaction.click.assert_called_once()
        with self.assertRaises(RouteNavigationError):
            self.task._inspect_frame(None)

    def test_arrival_still_pauses_for_shinies(self):
        self.executor.next_frame.side_effect = [None, "hud"]
        self.scheduler.on_frame.side_effect = RoutePause("shiny", "hud")
        with self.assertRaises(RoutePause):
            self.task.teleport_to(101000, 1010010)
        self.position.assert_not_called()
        with self.assertRaises(RouteNavigationError):
            self.task._inspect_frame(None)

    def test_arrival_does_not_swallow_a_stop_during_capture_loss(self):
        self.executor.next_frame.side_effect = [None, TaskDisabledException()]
        with self.assertRaises(TaskDisabledException):
            self.task.teleport_to(101000, 1010010)
        self.position.assert_not_called()
        self.scheduler.on_frame.assert_not_called()


class TestHuntSequence(unittest.TestCase):
    @staticmethod
    def boss_on_foot_frame():
        frame = np.zeros((1080, 1920, 3), np.uint8)
        bar = cv2.imread(str(FIXTURES / "combat/boss_bar.png"))
        assert bar is not None
        frame[82 : 82 + bar.shape[0], 643 : 643 + bar.shape[1]] = bar
        attack = _imread(FIXTURES / "combat/attack_mouse.png")
        frame[1028:1057, 1437:1466] = attack
        return frame

    def test_boss_can_hide_mount_prompt_before_landing_or_site_search(self):
        frame = self.boss_on_foot_frame()
        for size in ((1280, 720), (1920, 1080), (2560, 1440)):
            with self.subTest(size=size):
                task = Mock()
                task._riding.return_value = None
                task.active_time.return_value = 0.0
                task.loop.return_value = [cv2.resize(frame, size)]
                self.assertTrue(BaseRouteTask._set_mounted(task, False))
                task.send_key.assert_not_called()
                task.sleep.assert_not_called()

    def test_boss_dismount_requires_both_signals_on_one_frame_and_cannot_confirm_takeoff(self):
        frame = self.boss_on_foot_frame()
        task = Mock()
        task._riding.return_value = None
        task.active_time.side_effect = range(100)
        task.loop.return_value = [frame]
        self.assertFalse(BaseRouteTask._set_mounted(task, True))
        no_bar = frame.copy()
        no_bar[:900] = 0
        no_attack = frame.copy()
        no_attack[900:] = 0
        task.loop.return_value = [no_bar, no_attack]
        self.assertFalse(BaseRouteTask._set_mounted(task, False))
        task.send_key.assert_not_called()

    def test_flight_prompt_takes_precedence_until_boss_hides_mount_controls(self):
        frame = self.boss_on_foot_frame()
        task = Mock()
        task.loop.return_value = [frame, frame]
        task._riding.side_effect = [True, None]
        task.active_time.return_value = 10
        self.assertTrue(BaseRouteTask._set_mounted(task, False))
        task.send_key.assert_called_once_with("t", down_time=0.09, after_sleep=0.55)

    def test_dismount_does_not_remount_when_altitude_hints_linger(self):
        task = Mock(lang=LangAccessor())
        task.loop.return_value = [object(), object()]
        task._riding.side_effect = lambda frame: BaseRouteTask._riding(task, frame)
        task.active_time.return_value = 10
        task.ocr.side_effect = [
            [SimpleNamespace(name=word) for word in ("提升高度", "降低高度", action)] for action in ("退出骑乘", "骑乘")
        ]
        self.assertTrue(BaseRouteTask._set_mounted(task, False))
        task.send_key.assert_called_once()

    def test_preview_corrects_drift_to_the_last_player_fix(self):
        route, task = Mock(), Mock()
        a, b = RoutePose((0, 0), False), RoutePose((8, 4), False)
        route.segment.return_value = (a, b)
        route.start.return_value = task._position_at.return_value.position = a.xz
        task._resting_position.side_effect = [(12, 7), b.xz]
        task.watching.return_value = nullcontext()
        task.replay_segment.side_effect = lambda *args: BaseRouteTask.replay_segment(task, *args)
        BaseRouteTask.preview_segment(task, route, 2)
        task._manual_frame.assert_called_once()
        task._position_at.assert_called_once_with(route, a.xz)
        recorded, correction = task._follow_line.call_args_list
        self.assertEqual(recorded.args[1], [a, b])
        self.assertEqual(correction.args[1], [RoutePose((12, 7), False), b])
        route.segment.assert_called_once_with(2)

    def test_preview_rejects_a_wrong_origin_before_moving(self):
        route, task = Mock(), Mock()
        task._position_at.side_effect = RouteNavigationError("wrong origin")
        task.watching.return_value = nullcontext()
        task.replay_segment.side_effect = lambda *args: BaseRouteTask.replay_segment(task, *args)
        with self.assertRaisesRegex(RouteNavigationError, "wrong origin"):
            BaseRouteTask.preview_segment(task, route, 0)
        task._set_mounted.assert_not_called()
        task._follow_line.assert_not_called()
        task.hwnd.bring_to_front.assert_not_called()

    def test_preview_requires_input_focus_after_checking_origin(self):
        route, task = Mock(), Mock(tr=str)
        task._can_drive.return_value = False
        task.hwnd.bring_to_front.return_value = False
        with self.assertRaisesRegex(RouteNavigationError, "游戏窗口已失去焦点"):
            BaseRouteTask.replay_segment(task, route, 0, ())
        task._position_at.assert_called_once()
        task.hwnd.bring_to_front.assert_called_once()
        task._set_mounted.assert_not_called()

    @staticmethod
    def run_hunt(task, route):
        scheduler = ShinyScheduler(task, route)
        scheduler._clear_site = task._clear_site
        scheduler.execute()

    def test_shiny_route_visits_each_point_once(self):
        task, route = Mock(), Mock()
        task.loop = lambda **_: range(2)
        task.tr = str
        route.area_id, route.waypoint_id, route.points = 100000, 1000003, [(1, 0), (2, 0)]
        first, second = ((RoutePose(site, False),) for site in route.points)
        task._clear_site.return_value = False
        route.segment.side_effect = [first, second]
        self.run_hunt(task, route)
        events = [c for c in task.mock_calls if c[0] in ("teleport_to", "replay_segment", "_clear_site")]
        self.assertEqual(
            events,
            [
                call.teleport_to(100000, 1000003),
                call.replay_segment(route, 0, first),
                call._clear_site(),
                call.replay_segment(route, 1, second),
                call._clear_site(),
            ],
        )
        task._position_at.assert_not_called()

    def test_failed_teleport_fix_requires_matching_minimap_before_departure(self):
        task, route = Mock(), Mock()
        route.points = [(10, 20)]
        task.loop.return_value = range(2)
        task.tr = str
        task.teleport_to.side_effect = [MapLocalizationError("arrow covered"), None]
        task._position_at.side_effect = [RouteNavigationError("wrong origin"), TaskDisabledException()]
        task.watching.return_value = nullcontext()
        task.replay_segment.side_effect = lambda *args: BaseRouteTask.replay_segment(task, *args)
        with self.assertRaises(TaskDisabledException):
            self.run_hunt(task, route)
        self.assertEqual(task.teleport_to.call_count, 2)
        task._return_map_hud.assert_called_once()
        task._set_mounted.assert_not_called()
        task._clear_site.assert_not_called()

    def test_custom_blocked_retry_remains_limited_to_once_per_segment(self):
        task, route = Mock(tr=str), Mock(points=[(4, 8), (9, 12)])
        task.loop.return_value = range(4)
        scheduler = DefaultScheduler(task, route)
        scheduler.retry_blocked = True
        blocked = RoutePathBlocked("ledge")
        task.replay_segment.side_effect = [None, blocked, blocked, blocked]
        scheduler.execute()
        self.assertEqual([c.args[1] for c in task.replay_segment.call_args_list], [0, 1, 0, 0])
        self.assertEqual(task.teleport_to.call_count, 3)
        task.log_warning.assert_called_once()
        self.assertIn("ledge", task.log_warning.call_args.args[0])

    def test_blocked_exception_outside_movement_does_not_skip_a_subroute(self):
        for hook in ("begin_subroute", "on_point"):
            with self.subTest(hook=hook):
                task = Mock(tr=str)
                task.loop.return_value = range(2)
                scheduler = DefaultScheduler(task, Mock(points=[(4, 8)]))
                setattr(scheduler, hook, Mock(side_effect=RoutePathBlocked("hook")))
                with self.assertRaisesRegex(RoutePathBlocked, "hook"):
                    scheduler.execute()
                task.log_warning.assert_not_called()

    def test_hunt_stops_after_three_consecutive_failed_teleports(self):
        task, route = Mock(tr=str), Mock(points=[(1, 2)])
        task.loop.return_value = range(5)
        failure = MapUnavailableError("Waypoint 1000017 could not be brought into the visible map")
        task.teleport_to.side_effect = failure
        with self.assertRaises(MapUnavailableError) as stopped:
            self.run_hunt(task, route)
        self.assertIs(stopped.exception, failure)
        self.assertEqual(task.teleport_to.call_count, 3)
        task.replay_segment.assert_not_called()

    def test_successful_teleport_resets_hunt_retries_even_if_movement_then_fails(self):
        task, route = Mock(tr=str), Mock(points=[(1, 2)])
        task.loop.return_value = range(6)
        failure = MapUnavailableError("map covered")
        task.teleport_to.side_effect = [failure, failure, None, failure, failure, None]
        task.replay_segment.side_effect = [RoutePathBlocked("ledge"), None]
        task._clear_site.return_value = False
        self.run_hunt(task, route)
        self.assertEqual(task.teleport_to.call_count, 6)
        task._clear_site.assert_called_once()

    def test_hunt_restarts_even_when_the_same_segment_is_blocked_twice(self):
        task, route = Mock(tr=str), Mock(points=[(1, 2), (3, 4)])
        task.loop.return_value = range(3)
        task._clear_site.return_value = False
        blocked = RoutePathBlocked("obstacle")
        task.replay_segment.side_effect = [None, blocked, None, blocked, None, None]
        self.run_hunt(task, route)
        self.assertEqual([c.args[1] for c in task.replay_segment.call_args_list], [0, 1] * 3)
        self.assertEqual(task.teleport_to.call_count, 3)
        self.assertEqual(task._clear_site.call_count, 4)

    def test_hunt_retries_rejoin_and_point_actions_until_success(self):
        task, route = Mock(tr=str), Mock(points=[(1, 2), (3, 4)])
        task.loop.return_value = range(4)
        task.rejoin_segment.side_effect = RouteNavigationError("flight height")
        scheduler = ShinyScheduler(task, route)
        scheduler.on_point = Mock(
            side_effect=[
                PointResult.REJOIN,
                PointResult.NEXT,
                TimeoutError("combat"),
                PointResult.NEXT,
                PointResult.NEXT,
            ]
        )
        scheduler.execute()
        self.assertEqual(task.teleport_to.call_count, 3)
        self.assertEqual([c.args[1] for c in task.replay_segment.call_args_list], [0, 0, 1, 0, 1])
        task.rejoin_segment.assert_called_once_with(route, 1, route.segment.return_value)
        self.assertEqual(
            scheduler.on_point.call_args_list,
            [
                call(0, 1),
                call(0, 1),
                call(1, 1),
                call(0, 1),
                call(1, 1),
            ],
        )

    def test_hunt_propagates_stop_pause_and_locked_destinations(self):
        for exc in (
            TaskDisabledException(),
            RoutePause("found", object()),
            FinishedException(),
            MapLockedError(),
            WaypointLockedError(),
            RouteInputReleaseError("w"),
        ):
            with self.subTest(error=type(exc).__name__):
                task, route = Mock(tr=str), Mock(points=[(1, 2)])
                task.loop.return_value = range(2)
                task.teleport_to.side_effect = exc
                with self.assertRaises(type(exc)) as stopped:
                    self.run_hunt(task, route)
                self.assertIs(stopped.exception, exc)
                task.teleport_to.assert_called_once()
                task.replay_segment.assert_not_called()

    def test_blocked_route_with_lost_focus_does_not_start_a_new_lap(self):
        task, route = Mock(tr=str), Mock(points=[(4, 8)])
        task.loop.return_value = range(2)
        task._can_drive.return_value = False
        task.replay_segment.side_effect = RoutePathBlocked("ledge")
        with self.assertRaises(RoutePathBlocked):
            self.run_hunt(task, route)
        task.teleport_to.assert_called_once()
        task._clear_site.assert_not_called()

    def test_melee_displacement_joins_a_nearby_takeoff_from_the_live_position(self):
        task, route = Mock(), Mock()
        here = (23.0, -31.0)
        task.loop.return_value = [object()]
        route.area_id = 100000
        ground = RoutePose((0.0, 0.0), False)
        air = RoutePose((1.0, 0.0), True)
        segment = (ground, air, RoutePose((25.0, 3.0), False))
        with patch("src.route.navigation.MinimapLocator") as make_locator:
            locator = make_locator.return_value
            locator.locate.return_value = here
            BaseRouteTask.rejoin_segment(task, route, 1, segment)
            joined = task.replay_segment.call_args.args[2]
            self.assertEqual(joined, (RoutePose(here, False), RoutePose(here, True), *segment[1:]))
            self.assertEqual(segment[0], ground)
            task.replay_segment.assert_called_with(
                route, 1, joined, locator=locator, take_off=task._take_off_beyond_point
            )
            task._join_ground_path.assert_not_called()
            ledge = (RoutePose((-2.5, 0.0), False), ground, *segment[1:])
            BaseRouteTask.rejoin_segment(task, route, 1, ledge)
            task.replay_segment.assert_called_with(
                route, 1, joined, locator=locator, take_off=task._take_off_beyond_point
            )
            locator.locate.return_value = (4.0, 4.0)
            BaseRouteTask.rejoin_segment(task, route, 1, ledge)
            self.assertEqual(task.replay_segment.call_args.kwargs["take_off"], task._take_off_near_point)
            for first in (RoutePose((0.0, 0.0), False, jump=True), RoutePose((-4.0, 0.0), False)):
                approach = (first, *segment[1:])
                BaseRouteTask.rejoin_segment(task, route, 1, approach)
                task.replay_segment.assert_called_with(route, 1, approach, locator=locator, take_off=None)
        self.assertEqual(task._join_ground_path.call_count, 2)

    def test_ground_rejoin_detours_around_a_blocked_approach_after_combat(self):
        task = Mock()
        locator = Mock(position=(0.0, 0.0))
        task._follow_line.side_effect = [RouteNavigationError("obstacle"), None]
        with patch("src.route.navigation.RouteKeys"):
            BaseRouteTask._join_ground_path(task, locator, (0.0, 15.0))
        direct, detour = task._follow_line.call_args_list
        self.assertEqual([p.xz for p in direct.args[1]], [(0.0, 0.0), (0.0, 15.0)])
        self.assertEqual([p.xz for p in detour.args[1]], [(0.0, 0.0), (6.0, 0.0), (6.0, 15.0), (0.0, 15.0)])

    def test_cramped_takeoff_moves_aside_only_if_the_first_mount_fails(self):
        task = Mock()
        task.loop.return_value = [object()] * 5
        task.active_time.side_effect = range(100)
        task._riding.side_effect = [False, False, False, False, True]
        self.assertTrue(BaseRouteTask._take_off_near_point(task))
        task._pulse.assert_called_once_with(("d",), 0.70)
        self.assertEqual(task.send_key.call_count, 3)
        task.click.assert_not_called()

    def test_takeoff_without_the_menu_icon_requires_on_foot_controls(self):
        for riding, party, heading in (
            (False, True, 46.0),
            (None, True, 46.0),
            (False, False, 46.0),
            (False, True, None),
        ):
            with self.subTest(riding=riding, party=party, heading=heading):
                task = Mock()
                task._map_hud.return_value = False
                task.active_time.side_effect = range(100)
                valid = riding is False and party and heading is not None
                task._riding.side_effect = [riding, True] if valid else [riding, riding]
                task.loop.return_value = [object(), object()]
                with (
                    patch("src.route.navigation.read_team_hud", return_value=(party,)),
                    patch(
                        "src.route.navigation.minimap_heading",
                        return_value=heading,
                    ),
                ):
                    mounted = BaseRouteTask._take_off_near_point(task)
                self.assertEqual(mounted, riding is False and party and heading is not None)
                self.assertEqual(task.send_key.call_count, int(mounted))

    def test_takeoff_beyond_the_site_climbs_only_after_mounting(self):
        for mounted in (False, True):
            with self.subTest(mounted=mounted):
                task = Mock()
                task._take_off_near_point.return_value = mounted
                self.assertEqual(BaseRouteTask._take_off_beyond_point(task), mounted)
                expected = [call(("s", "space"), 0.8), call(("space",), 4.5)] if mounted else []
                self.assertEqual(task._pulse.call_args_list, expected)

    def _hunt_task(self):
        task = Mock(tr=str)
        task.active_time.return_value = 0.0
        task.next_frame.return_value = np.zeros((540, 960, 3), np.uint8)
        task.loop.side_effect = lambda **_: (task.next_frame() for _ in range(3))
        return task

    def test_empty_site_scans_four_views_in_place_and_leaves(self):
        task = self._hunt_task()
        scheduler = ShinyScheduler(task, None)
        scheduler._recall_kibo = task.next_frame
        scheduler.combat = Mock()
        frame = np.zeros((540, 960, 3), np.uint8)
        task.next_frame.return_value = scheduler.combat.acquire_target.return_value = frame
        with patch("src.route.shiny_scheduler.minimap_heading", return_value=None):
            self.assertFalse(scheduler._clear_site())
        task._set_mounted.assert_called_once_with(False)
        self.assertEqual(task._route_turn.call_args_list, [call(1170, 0)] * 3)
        self.assertEqual(scheduler.combat.acquire_target.call_count, 12)
        self.assertEqual(task.sleep.call_args_list.count(call(0.08)), 3)
        scheduler.combat.combat_once.assert_not_called()
        task.click.assert_not_called()
        task._pulse.assert_not_called()
        self.assertEqual(task.loop.call_count, 7)

    def test_combat_mid_sweep_resumes_remaining_views_once(self):
        task = self._hunt_task()
        scheduler = ShinyScheduler(task, None)
        scheduler._recall_kibo = task.next_frame
        scheduler.combat = Mock()
        scheduler._search_view = Mock(side_effect=[False, True, False, False])
        scheduler._wait_for_field_after_combat = Mock(return_value=np.zeros((540, 960, 3), np.uint8))
        # The second view locks east, then Combat leaves the camera facing west.
        with patch("src.route.shiny_scheduler.minimap_heading", side_effect=[350, 80, 260, 170, 260]):
            self.assertTrue(scheduler._clear_site())
        self.assertEqual(scheduler._search_view.call_count, 4)
        self.assertEqual(task._route_turn.call_args_list, [call(1170, 0), call(-1170, 0), call(1170, 0)])
        task._pulse.assert_not_called()
        self.assertEqual(task.loop.call_count, 3)

    def test_ending_combat_during_a_cutscene_waits_for_the_field_without_input(self):
        hidden = np.zeros((540, 960, 3), np.uint8)
        field = hidden.copy()
        task = self._hunt_task()
        scheduler = ShinyScheduler(task, None)
        scheduler.combat = Mock()
        task.loop.side_effect = None
        task.loop.return_value = [hidden, hidden, field]
        task._map_hud.side_effect = lambda frame: frame is field
        self.assertIs(scheduler._wait_for_field_after_combat(), field)
        task.loop.assert_called_once_with(time_out=6, raise_if_time_out=False)
        task.loop.return_value = [hidden] * 2
        with self.assertRaises(RouteNavigationError):
            scheduler._wait_for_field_after_combat()
        task._route_turn.assert_not_called()
        scheduler.combat.acquire_target.assert_not_called()

    def test_final_view_waits_for_the_field_before_releasing_the_site(self):
        task = self._hunt_task()
        scheduler = ShinyScheduler(task, None)
        scheduler._recall_kibo = task.next_frame
        scheduler.combat = Mock()
        scheduler._search_view = Mock(side_effect=[False, False, False, True])
        scheduler._wait_for_field_after_combat = Mock(return_value=np.zeros((540, 960, 3), np.uint8))
        with patch("src.route.shiny_scheduler.minimap_heading", return_value=None):
            scheduler._clear_site()
        scheduler._wait_for_field_after_combat.assert_called_once_with()

    def test_final_view_fights_a_visible_follow_up_once_even_if_the_marker_persists(self):
        task = self._hunt_task()
        scheduler = ShinyScheduler(task, None)
        scheduler._recall_kibo = task.next_frame
        combat = Mock()
        scheduler.combat = combat
        empty = np.zeros((1080, 1920, 3), np.uint8)
        locked = empty.copy()
        locked[246:334, 720:840] = _imread(FIXTURES / "kibo/locked_butterfly.png")
        # First three angles are empty, the last one finds an enemy on arrival.
        task.next_frame.side_effect = lambda: locked if task._route_turn.call_count == 3 else empty
        combat.acquire_target.return_value = empty
        scheduler._wait_for_field_after_combat = Mock(return_value=locked)

        def fight(*, raise_if_not_found):
            combat.last_result.reason = (
                "combat ended" if combat.combat_once.call_count == 1 else ShinyRouteCombat.REPOSITION_REASON
            )
            return True

        combat.combat_once.side_effect = fight
        with patch("src.route.shiny_scheduler.minimap_heading", return_value=None):
            self.assertTrue(scheduler._clear_site())
        self.assertEqual(combat.combat_once.call_count, 2)
        self.assertEqual(combat.acquire_target.call_count, 9)
        self.assertEqual(task._route_turn.call_count, 3)
        task._pulse.assert_not_called()

    def test_sweep_adapts_to_a_different_mouse_sensitivity_without_extra_turns(self):
        task = self._hunt_task()
        scheduler = ShinyScheduler(task, None)
        scheduler._recall_kibo = task.next_frame
        scheduler.combat = Mock()
        scheduler._search_view = Mock(return_value=False)
        scheduler._wait_for_field_after_combat = Mock()
        with patch("src.route.shiny_scheduler.minimap_heading", side_effect=[0, 120, 180, 270]):
            scheduler._clear_site()
        self.assertEqual(task._route_turn.call_args_list, [call(1170, 0), call(585, 0), call(878, 0)])

    def test_sweep_retries_lost_mouse_turn_only_while_heading_is_unchanged(self):
        task = self._hunt_task()
        scheduler = ShinyScheduler(task, None)
        task.loop.side_effect = None
        task.loop.return_value = [task.next_frame.return_value] * 5
        task.active_time.side_effect = [0, 0.1, 0.6, 0.6]
        with patch("src.route.shiny_scheduler.minimap_heading", side_effect=[12, 12, 102]):
            _, observed = scheduler._turn_view(12, 1170)
        self.assertEqual(observed, 102)
        self.assertEqual(task._route_turn.call_args_list, [call(1170, 0)] * 2)

    def test_sweep_stops_on_focus_loss(self):
        task = self._hunt_task()
        scheduler = ShinyScheduler(task, None)
        scheduler._recall_kibo = task.next_frame
        scheduler.combat = Mock()
        scheduler._search_view = Mock(return_value=False)
        scheduler._wait_for_field_after_combat = Mock()
        task._route_turn.return_value = False
        with (
            patch("src.route.shiny_scheduler.minimap_heading", return_value=None),
            self.assertRaises(RouteNavigationError),
        ):
            scheduler._clear_site()
        scheduler._search_view.assert_called_once()
        task._pulse.assert_not_called()

    def test_lock_on_a_neutral_kibo_dispatches_combat_before_any_attack(self):
        task = self._hunt_task()
        scheduler = ShinyScheduler(task, None)
        scheduler.combat = Mock()
        world = np.zeros((1080, 1920, 3), np.uint8)
        task.next_frame.return_value = world
        frame = world.copy()
        frame[246:334, 720:840] = _imread(FIXTURES / "kibo/locked_butterfly.png")
        scheduler.combat.acquire_target.return_value = frame
        self.assertTrue(scheduler._search_view(world))
        scheduler.combat.acquire_target.assert_called_once_with()
        scheduler.combat.combat_once.assert_called_once_with(raise_if_not_found=False)
        task.click.assert_not_called()
        task.sleep.assert_not_called()
        combat = ShinyRouteCombat.__new__(ShinyRouteCombat)
        combat.task = Mock(frame=frame)
        self.assertTrue(combat.detect_enter_combat())

    def test_lock_appearing_before_or_after_middle_click_dispatches_combat(self):
        empty = np.zeros((1080, 1920, 3), np.uint8)
        locked = empty.copy()
        locked[246:334, 720:840] = _imread(FIXTURES / "kibo/locked_butterfly.png")
        for frames, clicks in (([locked], 0), ([empty, locked], 1), ([empty, empty, locked], 2)):
            with self.subTest(clicks=clicks):
                task = self._hunt_task()
                task.next_frame.side_effect = frames
                scheduler = ShinyScheduler(task, None)
                scheduler.combat = Mock()
                scheduler.combat.acquire_target.return_value = empty
                self.assertTrue(scheduler._search_view(empty))
                self.assertEqual(scheduler.combat.acquire_target.call_count, clicks)
                scheduler.combat.combat_once.assert_called_once_with(raise_if_not_found=False)

    def test_arrival_in_combat_dispatches_before_search_inputs(self):
        task = self._hunt_task()
        scheduler = ShinyScheduler(task, None)
        scheduler.combat = Mock()
        frame = np.zeros((540, 960, 3), np.uint8)
        with patch("src.route.shiny_scheduler.battle_visible", return_value=True):
            self.assertTrue(scheduler._search_view(frame))
        scheduler.combat.combat_once.assert_called_once_with(raise_if_not_found=False)
        scheduler.combat.acquire_target.assert_not_called()
        task._route_turn.assert_not_called()
        task.click.assert_not_called()

    def test_prolonged_lock_leaves_combat_only_while_the_target_is_visible(self):
        combat = ShinyRouteCombat.__new__(ShinyRouteCombat)
        combat.task = Mock()
        combat.state = CombatState(started_at=20.0)
        combat.raise_not_in_combat = Mock(side_effect=RuntimeError("reposition"))
        combat.task.active_time.side_effect = [50.0, 70.0, 70.0]
        with patch("src.route.shiny_scheduler.has_kibo_target_lock", side_effect=[False, True]):
            self.assertTrue(combat.on_combat_check())
            self.assertTrue(combat.on_combat_check())
            with self.assertRaisesRegex(RuntimeError, "reposition"):
                combat.on_combat_check()
        combat.raise_not_in_combat.assert_called_once_with(ShinyRouteCombat.REPOSITION_REASON)

    def test_locked_boss_can_keep_losing_health_beyond_the_reposition_timeout(self):
        task = Mock()
        combat = ShinyRouteCombat(task)
        combat.state.started_at = 10.0
        combat.raise_not_in_combat = Mock(side_effect=RuntimeError("reposition"))
        bar = self.boss_on_foot_frame()

        def check(now, end):
            task.active_time.return_value = now
            task.frame = bar.copy()
            task.frame[94:103, end:1265] = 0
            return combat.on_combat_check()

        with patch("src.route.shiny_scheduler.has_kibo_target_lock", return_value=True):
            self.assertTrue(check(11, 1265))
            self.assertTrue(check(20, 780))  # One frame obscured by a skill.
            self.assertTrue(check(21, 1265))
            self.assertTrue(check(39, 1020))
            self.assertTrue(check(40, 1020))
            self.assertTrue(check(56, 1020))
            self.assertTrue(check(76, 910))
            self.assertTrue(check(77, 910))
            self.assertTrue(check(121, 910))
            with self.assertRaisesRegex(RuntimeError, "reposition"):
                check(122, 910)
            combat.state.started_at = 123.0
            self.assertTrue(check(124, 1265))
            with self.assertRaisesRegex(RuntimeError, "reposition"):
                check(168, 1265)

    def test_next_boss_bar_counts_damage_but_a_refill_alone_does_not_buy_time(self):
        for widths, still_fighting in [
            ([19, 3, 1, 594, 566, 535, 494], True),  # 柯瑞夏换血条后持续掉血。
            ([19, 3, 1, 594, 594, 594, 594], False),
            ([19, 3, 1, 594, 3, 3, 3], False),  # 单帧误读。
            ([19, 3, 1, 35, 35, 19, 19], False),  # 少量回血。
        ]:
            with self.subTest(widths=widths):
                task = Mock()
                combat = ShinyRouteCombat(task)
                combat.state.started_at = 0.0
                combat.raise_not_in_combat = Mock(side_effect=RuntimeError("reposition"))
                with (
                    patch("src.route.shiny_scheduler.boss_health_width", side_effect=widths),
                    patch("src.route.shiny_scheduler.has_kibo_target_lock", return_value=True),
                ):
                    for now in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0):
                        task.active_time.return_value = now
                        self.assertTrue(combat.on_combat_check())
                    task.active_time.return_value = 48.0
                    if still_fighting:
                        self.assertTrue(combat.on_combat_check())
                    else:
                        with self.assertRaisesRegex(RuntimeError, "reposition"):
                            combat.on_combat_check()

    def test_obstructed_target_moves_before_retry_and_stops_after_both_flanks(self):
        task = self._hunt_task()
        scheduler = ShinyScheduler(task, None)
        scheduler.combat = Mock()
        scheduler.combat.combat_once.return_value = True
        scheduler.combat.last_result.reason = ShinyRouteCombat.REPOSITION_REASON
        with patch("src.route.shiny_scheduler.has_kibo_target_lock", return_value=True):
            with self.assertRaises(RouteNavigationError):
                scheduler._search_view(object())
            self.assertEqual(scheduler.combat.combat_once.call_count, 3)
            self.assertEqual(
                [c.args[0] for c in task._pulse.call_args_list],
                [("s", "a"), ("w", "space"), ("s", "d"), ("w", "space")],
            )
            task._pulse.reset_mock()
            task.next_frame.side_effect = RoutePause("found", None)
            with self.assertRaises(RoutePause):
                scheduler._search_view(object())
            task._pulse.assert_not_called()

    def test_hidden_hud_stops_search_before_input(self):
        task = self._hunt_task()
        scheduler = ShinyScheduler(task, None)
        scheduler.combat = Mock()
        field = np.zeros((540, 960, 3), np.uint8)
        task._map_hud.side_effect = lambda frame: frame is field
        task.next_frame.return_value = field.copy()
        with self.assertRaises(RouteNavigationError):
            scheduler._search_view(field)
        scheduler.combat.acquire_target.assert_not_called()
        task.click.assert_not_called()

    def test_on_foot_hud_can_confirm_a_sweep_against_bright_sky(self):
        frame = np.zeros((540, 960, 3), np.uint8)
        for riding in (False, True, None):
            with self.subTest(riding=riding):
                task = self._hunt_task()
                scheduler = ShinyScheduler(task, None)
                scheduler.combat = Mock()
                task._map_hud.return_value = False
                task._riding.return_value = riding
                task.next_frame.return_value = frame
                scheduler.combat.acquire_target.return_value = frame
                with (
                    patch("src.route.navigation.read_team_hud", return_value=(212, 214, 104)),
                    patch(
                        "src.route.navigation.minimap_heading",
                        return_value=100.0,
                    ),
                ):
                    if riding is False:
                        self.assertFalse(scheduler._search_view(frame))
                        self.assertEqual(scheduler.combat.acquire_target.call_count, 3)
                    else:
                        with self.assertRaises(RouteNavigationError):
                            scheduler._search_view(frame)
                        scheduler.combat.acquire_target.assert_not_called()

    def test_lock_star_on_neutral_kibos_and_after_unlocking(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        for name, locked in (("locked_butterfly", True), ("locked_purple_kibo", True), ("unlocked_butterfly", False)):
            frame[246:334, 720:840] = _imread(FIXTURES / f"kibo/{name}.png")
            for size in ((1920, 1080), (1280, 720), (2560, 1440)):
                with self.subTest(name=name, size=size):
                    self.assertEqual(has_kibo_target_lock(cv2.resize(frame, size)), locked)

    def test_combat_effect_is_not_a_target_lock(self):
        frame = np.zeros((540, 960, 3), np.uint8)
        frame[98:387, 352:477] = _imread(FIXTURES / "kibo/combat_glow.webp")
        self.assertFalse(has_kibo_target_lock(frame))

    def test_airborne_lock_at_top_edge_excludes_side_hud(self):
        sample = cv2.imread(str(FIXTURES / "kibo/upper_lock.png"))
        assert sample is not None, "Missing upper-edge lock fixture"
        height, width = sample.shape[:2]
        for left, expected in ((700, True), (300, False), (1300, False)):
            frame = np.zeros((1080, 1920, 3), np.uint8)
            frame[:height, left : left + width] = sample
            for size in ((1280, 720), (1920, 1080), (2560, 1440)):
                with self.subTest(left=left, size=size):
                    self.assertEqual(has_kibo_target_lock(cv2.resize(frame, size)), expected)

    def test_xiaoyu_attacks_after_last_kibo_do_not_extend_combat(self):
        # 实机清怪后，飞花和发饰轮流出现，间隔短于脱战等待时间。
        sheet = cv2.imread(str(FIXTURES / "kibo/xiaoyu_after_combat.webp"))
        assert sheet is not None
        samples = np.vsplit(sheet, 4)
        for size in ((1280, 720), (1920, 1080), (2560, 1440)):
            with self.subTest(size=size):
                frame = np.zeros((1080, 1920, 3), np.uint8)
                frame[246:334, 720:840] = _imread(FIXTURES / "kibo/locked_butterfly.png")
                task = Mock(
                    spec=["frame", "active_time"], frame=cv2.resize(frame, size), active_time=Mock(return_value=0.0)
                )
                team = Mock()
                team.team_state.return_value = (True, 0, 3)
                combat = ShinyRouteCombat(task, COMBAT_META, team_manager=team)
                self.assertTrue(combat.detect_enter_combat())
                combat.state.active = True
                frame.fill(0)
                for now, sample in zip((0.2, 0.9, 1.4, 1.6), samples, strict=True):
                    frame[360:472, 880:992] = sample
                    task.frame = cv2.resize(frame, size)
                    task.active_time.return_value = now
                    self.assertFalse(has_kibo_target_lock(task.frame))
                    self.assertEqual(combat.detect_in_combat(), now < 1.5)

    def test_shiny_after_lock_on_stops_before_attack(self):
        task = self._hunt_task()
        scheduler = ShinyScheduler(task, None)
        scheduler.combat = Mock()
        task.next_frame.return_value = np.zeros((540, 960, 3), np.uint8)
        scheduler.combat.acquire_target.side_effect = RoutePause("found", None)
        with self.assertRaises(RoutePause):
            scheduler._search_view(np.zeros((540, 960, 3), np.uint8))
        task.click.assert_not_called()
        scheduler.combat.combat_once.assert_not_called()

    def test_shiny_pause_during_lock_confirmation_preempts_combat(self):
        empty = np.zeros((540, 960, 3), np.uint8)
        for frames, clicks in (([], 0), ([empty], 1)):
            with self.subTest(clicks=clicks):
                task = self._hunt_task()
                task.next_frame.side_effect = [*frames, RoutePause("found", empty)]
                scheduler = ShinyScheduler(task, None)
                scheduler.combat = Mock()
                scheduler.combat.acquire_target.return_value = empty
                with self.assertRaises(RoutePause):
                    scheduler._search_view(empty)
                self.assertEqual(scheduler.combat.acquire_target.call_count, clicks)
                scheduler.combat.combat_once.assert_not_called()

    def test_live_discovery_halo_stops_the_route_without_distance_ocr(self):
        # At 101 m the animated gold ring filled the gap below the badge's base.
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[808:968, 732:884] = _imread(FIXTURES / "kibo/shiny_gold_ring.png")
        (uid_box,) = blur_area(1920, 1080)
        uid = np.s_[uid_box.y : uid_box.y + uid_box.height, uid_box.x : uid_box.x + uid_box.width]
        frame[uid] = 255
        original = frame.copy()
        task = SuperQueueTask(Mock(), Mock())
        task.executor.method.frame_timestamp = 1.0
        task._map_text = Mock()
        task._map_hud = Mock()
        task.tr = Mock(side_effect=str)
        task._map_text.return_value = []
        with patch("ok.task.task.communicate") as bus, self.assertRaises(RoutePause), task.watching("shiny"):
            task._inspect_frame(frame)
            task._inspect_frame(frame.copy())  # Same WGC capture.
            task.executor.pause.assert_not_called()
            bus.notification.emit.assert_not_called()
            task.executor.method.frame_timestamp = 1.2
            task._inspect_frame(frame.copy())
        self.assertEqual(task.executor.method.frame_timestamp, 1.2)
        task._map_text.assert_not_called()
        task.executor.pause.assert_called_once()
        bus.notification.emit.assert_called_once()
        message, _, _, tray, _, _, (annotated,) = bus.notification.emit.call_args.args
        self.assertEqual(message, "发现闪光奇波！已停止操作，请前往捕捉。")
        self.assertTrue(tray)
        self.assertEqual(annotated.shape, frame.shape)
        masked = config["screenshot_processor"](frame.copy())
        self.assertFalse(np.array_equal(annotated, masked))
        np.testing.assert_array_equal(restore_shiny_badges(annotated, special_kibo_badges(frame)), masked)
        self.assertFalse(np.any(annotated[uid]))
        bus.screenshot.emit.assert_called_once_with(annotated, "notification/notification_1", False, None)
        np.testing.assert_array_equal(frame, original)

    def test_minimap_pause_needs_two_distinct_hits_and_draws_the_current_pin(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[:256, 17:273] = _imread(FIXTURES / "kibo/shiny_map_outer_pulse.png")
        moved = np.roll(frame, 4, axis=1)
        (pin,) = special_kibo_badges(frame)
        (current,) = special_kibo_badges(moved)
        self.assertTrue(pin.minimap and current.minimap)
        self.assertNotEqual(pin.right_ear(), current.right_ear())
        task = SuperQueueTask(Mock(), Mock())
        task.log_info = Mock()
        with self.assertRaises(RoutePause) as pause, task.watching("shiny"):
            task.executor.method.frame_timestamp = 1.0
            task._inspect_frame(frame)
            task._inspect_frame(frame.copy())
            task.executor.method.frame_timestamp = 1.2
            task._inspect_frame(np.zeros_like(frame))
            task.executor.pause.assert_not_called()
            task.log_info.assert_not_called()
            task.executor.method.frame_timestamp = 1.4
            task._inspect_frame(moved)
        self.assertIs(pause.exception.frame, moved)
        task.executor.pause.assert_called_once()
        annotated = task.log_info.call_args.kwargs["images"]
        masked = config["screenshot_processor"](moved.copy())
        np.testing.assert_array_equal(restore_shiny_badges(annotated, [current]), masked)

    def test_badge_in_golden_grass_without_ring_needs_no_distance_ocr(self):
        frame = cv2.imread(str(FIXTURES / "kibo/shiny_flight.png"))
        assert frame is not None
        # Isolate the actual field input so a minimap hit cannot cause the pause.
        view = ShinyLayout(frame.shape[1], frame.shape[0]).field_view(frame)
        (marker,) = special_kibo_markers(view)
        self.assertLessEqual(math.dist(marker, (320, 416)), 4)
        task = Mock(tr=str)
        task._map_text.return_value = []
        scheduler = ShinyScheduler(task, None)
        task.executor.method.frame_timestamp = 1.0
        scheduler.on_frame(view)
        task.executor.method.frame_timestamp = 1.2
        scheduler.on_frame(np.zeros_like(view))
        task.executor.method.frame_timestamp = 1.4
        with self.assertRaises(RoutePause):
            scheduler.on_frame(view.copy())
        task._map_text.assert_not_called()

    def _check_no_shiny_pause(self, task, frame):
        # A single field false positive no longer causes a pause.
        scheduler = ShinyScheduler(task, None)
        task.executor.method.frame_timestamp = 1.0
        scheduler.on_frame(frame)
        task.executor.method.frame_timestamp = 1.2
        scheduler.on_frame(frame.copy())

    def test_flying_mount_wing_is_not_a_shiny_badge(self):
        view = np.zeros((540, 960, 3), np.uint8)
        view[34:118, 490:575] = _imread(FIXTURES / "kibo/flying_wing.png")
        self.assertEqual(list(special_kibo_markers(view)), [])
        task = Mock(tr=str)
        task._map_hud.return_value = False
        task._map_text.return_value = []
        self._check_no_shiny_pause(task, view)

    def test_party_slot_over_companion_does_not_stop_the_hunt(self):
        view = np.zeros((540, 960, 3), np.uint8)
        view[95:235, 835:953] = _imread(FIXTURES / "kibo/party_slots.png")
        task = Mock(tr=str)
        task._map_hud.return_value = True
        task._map_text.return_value = []
        self._check_no_shiny_pause(task, view)

    def test_visible_world_marker_beside_party_badges_still_stops_the_hunt(self):
        view = np.zeros((540, 960, 3), np.uint8)
        view[95:235, 835:953] = _imread(FIXTURES / "kibo/party_slots.png")
        source = hunt_view(cv2.imread(str(FIXTURES / "kibo/shiny_field.jpg")))
        view[141:191, 837:884] = source[274:324, 321:368]
        task = Mock(tr=str)
        task._map_hud.return_value = True
        task._map_text.return_value = []
        scheduler = ShinyScheduler(task, None)
        task.executor.method.frame_timestamp = 1.0
        scheduler.on_frame(view)
        task.executor.method.frame_timestamp = 1.2
        with self.assertRaises(RoutePause):
            scheduler.on_frame(view.copy())

    def test_combat_glow_does_not_stop_the_hunt(self):
        view = np.zeros((540, 960, 3), np.uint8)
        view[98:387, 352:477] = _imread(FIXTURES / "kibo/combat_glow.webp")
        task = Mock(tr=str)
        task._map_text.return_value = []
        self._check_no_shiny_pause(task, view)

    def test_grass_lit_by_rainbow_attack_does_not_stop_the_hunt(self):
        view = np.zeros((540, 960, 3), np.uint8)
        view[332:400, 77:145] = _imread(FIXTURES / "kibo/rainbow_grass.png")
        task = Mock(tr=str)
        task._map_text.return_value = []
        self._check_no_shiny_pause(task, view)

    def test_badge_ears_recognized_at_field_and_minimap_sizes(self):
        reference = hunt_view(cv2.imread(str(FIXTURES / "kibo/shiny_field.jpg")))
        badge = reference[268:325, 315:377]
        for scale in (0.55, 0.70, 0.85, 0.95, 1.0, 1.1, 1.18, 1.25, 1.3, 1.4):
            with self.subTest(scale=scale):
                sample = cv2.resize(badge, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                view = np.zeros((540, 960, 3), np.uint8)
                x, y = (45, 32) if scale < 0.8 else (420, 240)
                h, w = sample.shape[:2]
                view[y : y + h, x : x + w] = sample
                expected = (x + 32 * scale, y + 26 * scale)
                candidates = special_kibo_markers(view)
                self.assertTrue(any(math.dist(p, expected) <= 3 for p in candidates))

    def test_character_sleeve_is_not_a_field_marker_even_near_a_distance_label(self):
        view = np.zeros((540, 960, 3), np.uint8)
        view[282:367, 467:544] = _imread(FIXTURES / "kibo/character_sleeve.webp")
        task = Mock(tr=str)
        task._map_text.return_value = [object()]
        self._check_no_shiny_pause(task, view)

    def test_quest_distance_over_xiaoyu_during_boss_fight_is_not_a_shiny(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[780:920, 850:1010] = _imread(FIXTURES / "kibo/quest_marker.png")
        task = Mock(tr=str)
        task._map_text.return_value = [object()]  # The quest really does say 384 m.
        for size in ((1280, 720), (1920, 1080), (2560, 1440)):
            with self.subTest(size=size):
                self._check_no_shiny_pause(task, cv2.resize(frame, size))
        task._map_text.assert_not_called()

    def test_companion_wing_against_grass_does_not_trigger_a_shiny_pause(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[444:580, 438:598] = _imread(FIXTURES / "kibo/companion_wing.png")
        task = Mock(tr=str)
        for size in ((1280, 720), (1920, 1080), (2560, 1440)):
            with self.subTest(size=size):
                self._check_no_shiny_pause(task, cv2.resize(frame, size))
        task._map_text.assert_not_called()

    def test_cancelled_rerecord_never_replaces_a_saved_segment(self):
        route = SimpleNamespace(type_id="shiny", points=((5, 3),), start=lambda _: (0, 0))
        task, store = Mock(), Mock()
        control = RecordingControl()
        task.watching.return_value = nullcontext()
        task._record_motion.side_effect = lambda *args: control.cancel.set()
        with self.assertRaises(TaskDisabledException):
            BaseRouteTask.edit_segment(task, route, 0, control, Mock(), store)
        store.save_segment.assert_not_called()

    def test_cancel_and_shiny_release_held_keys(self):
        for exception in (TaskDisabledException(), RoutePause("found", None)):
            task = Mock()
            task.loop.side_effect = exception
            task.executor.interaction.send_key_down.return_value = True
            task.executor.interaction.send_key_up.side_effect = [RuntimeError("focus changed"), None, None]
            with self.assertRaises(type(exception)) as stopped:
                BaseRouteTask._pulse(task, ("w", "space"), 1)
            self.assertIs(stopped.exception, exception)
            self.assertEqual(
                [c.args[0] for c in task.executor.interaction.send_key_up.call_args_list], ["space", "w", "space"]
            )

    def test_route_exit_reports_persistent_holds_even_when_paused(self):
        for pulse in (True, False):
            with self.subTest(pulse=pulse):
                device = Mock(spec=BaseInteraction)
                device.send_key_up.side_effect = lambda key: key != "w"
                pause = RoutePause("found", None)
                with self.assertRaisesRegex(RouteInputReleaseError, " w ") as stopped:
                    if pulse:
                        task = Mock()
                        task.executor.interaction = device
                        task.loop.side_effect = pause
                        BaseRouteTask._pulse(task, ("w", "space"), 1)
                    else:
                        with RouteKeys(device, lambda: True) as keys:
                            keys.set("w", "space")
                            raise pause
                self.assertIs(stopped.exception.__context__, pause)
                self.assertCountEqual(device.send_key_up.call_args_list, [call("w"), call("w"), call("space")])

    def test_continuous_key_cleanup_preserves_pause_after_retry(self):
        device = Mock(spec=BaseInteraction)
        device.send_key_up.side_effect = [RuntimeError("focus changed"), None]
        pause = RoutePause("found", None)
        with self.assertRaises(RoutePause) as stopped, RouteKeys(device, lambda: True) as keys:
            keys.set("w")
            raise pause
        self.assertIs(stopped.exception, pause)
        self.assertEqual(device.send_key_up.call_args_list, [call("w"), call("w")])

    def test_pulse_releases_other_keys_and_retries_only_unacknowledged_ones(self):
        task, device = Mock(), Mock()
        task.executor.interaction = device
        task.loop.return_value = []
        device.send_key_up.side_effect = [RuntimeError("focus changed"), None, None]
        with patch("src.route.navigation.Timer") as timer:
            timer.side_effect = lambda seconds, callback: Mock(start=callback)
            BaseRouteTask._pulse(task, ("w", "space"), 1)
        self.assertEqual(device.send_key_up.call_args_list, [call("space"), call("w"), call("space")])

    def test_kibo_prompt_recognizes_recall_and_summon(self):
        task = Mock()
        task.lang = LangAccessor()
        task.ocr.side_effect = [
            [SimpleNamespace(name="唤回奇波")],
            [SimpleNamespace(name="喚回奇波")],
            [SimpleNamespace(name="召出奇波")],
            [SimpleNamespace(name="召喚出奇波")],
            [],
        ]
        scheduler = ShinyScheduler(task, None)
        self.assertIs(scheduler._kibo_prompt(object()), True)
        self.assertIs(scheduler._kibo_prompt(object()), True)
        self.assertIs(scheduler._kibo_prompt(object()), False)
        self.assertIs(scheduler._kibo_prompt(object()), False)
        self.assertIsNone(scheduler._kibo_prompt(object()))

    def test_japanese_kibo_prompts_in_the_game_hud(self):
        executor = Mock(config=config, locale="zh_CN", text_fix={}, ocr_po_translation=None)
        executor.blocked_by_pause.return_value = False
        executor.ocr_lib.return_value = ONNXPaddleOcr(
            logger=logging.getLogger(__name__), use_angle_cls=False, use_npu=False, use_openvino=True
        )
        scheduler = ShinyScheduler(SuperQueueTask(executor, Mock()), None)
        for name, expected in (("ja_recall", True), ("ja_summon", False)):
            # Keep the original HUD coordinates so clipping the initial キ breaks the test.
            frame = np.zeros((1080, 1920, 3), np.uint8)
            frame[756:842, 1613:1901] = _imread(FIXTURES / f"kibo/{name}.png")
            for size in ((1920, 1080), (2560, 1440)):
                with self.subTest(name=name, size=size):
                    self.assertIs(scheduler._kibo_prompt(cv2.resize(frame, size)), expected)

    @staticmethod
    def recall_task():
        # Exercise the real timeout loop with a simulated clock and 25 fps capture.
        task = Mock(tr=str, lang=LangAccessor(), now=0.0, frame=np.zeros((540, 960, 3), np.uint8))

        def advance(seconds):
            task.now += seconds

        def capture():
            advance(0.04)
            return task.frame

        task.next_frame.side_effect = capture
        task.sleep.side_effect = advance
        task.active_time.side_effect = lambda: task.now
        task.loop.side_effect = lambda **kwargs: BaseRouteTask.loop(task, **kwargs)
        task.send_key.side_effect = lambda key, down_time: advance(down_time)
        task.ocr.return_value = [SimpleNamespace(name="唤回奇波")]
        task._can_drive.return_value = True
        return task

    def test_dismount_recalls_the_follower_kibo_with_z(self):
        task = self.recall_task()
        task.ocr.side_effect = [[SimpleNamespace(name="キボを呼び戻す")], [SimpleNamespace(name="キボを召喚")]]
        scheduler = ShinyScheduler(task, None)
        self.assertIs(scheduler._recall_kibo(), task.frame)
        task.send_key.assert_called_once_with("z", down_time=0.06)
        self.assertEqual(task.ocr.call_count, 2)
        task.logger.warning.assert_not_called()

    def test_recall_is_skipped_when_no_companion_prompt_is_visible(self):
        for words in ([], [SimpleNamespace(name="キボを召喚")], [SimpleNamespace(name="キボに乗る")]):
            with self.subTest(words=words):
                task = self.recall_task()
                task.ocr.return_value = words
                ShinyScheduler(task, None)._recall_kibo()
                task.send_key.assert_not_called()
                task.logger.warning.assert_not_called()

    def test_recall_timeout_reserves_time_for_confirmation(self):
        task = self.recall_task()
        presses = []

        def press(key, down_time):
            presses.append(task.now)
            task.now += down_time

        task.send_key.side_effect = press
        ShinyScheduler(task, None)._recall_kibo()
        self.assertEqual(len(presses), 2)
        self.assertGreaterEqual(presses[1] - presses[0], 1.5)
        self.assertLess(presses[-1], 4 - 0.36)
        self.assertGreaterEqual(task.now, 4)
        self.assertLess(task.now, 4.2)
        task.logger.warning.assert_called_once()

    def test_recall_rechecks_time_after_slow_ocr(self):
        task = self.recall_task()

        def read(*args, **kwargs):
            if task.now >= 3.9:
                return [SimpleNamespace(name="召出奇波")]
            if task.now >= 1.9:
                # A retry would have been allowed at the start of this OCR call.
                task.now = 3.9
            return [SimpleNamespace(name="唤回奇波")]

        task.ocr.side_effect = read
        ShinyScheduler(task, None)._recall_kibo()
        self.assertGreaterEqual(task.now, 3.9)
        task.send_key.assert_called_once()
        task.logger.warning.assert_not_called()

    def test_recall_without_confirmation_continues_quietly(self):
        task = self.recall_task()
        task.ocr.side_effect = [[SimpleNamespace(name="唤回奇波")], []]
        ShinyScheduler(task, None)._recall_kibo()
        task.send_key.assert_called_once()
        task.logger.warning.assert_not_called()

    def test_recall_does_not_reactivate_an_unfocused_game(self):
        task = self.recall_task()
        task._can_drive.return_value = False
        with self.assertRaises(RouteNavigationError):
            ShinyScheduler(task, None)._recall_kibo()
        task.send_key.assert_not_called()

    def test_boss_on_arrival_preempts_recall_before_ocr(self):
        task = self.recall_task()
        task.frame = self.boss_on_foot_frame()
        task._riding.return_value = None
        task._set_mounted.side_effect = lambda mounted: BaseRouteTask._set_mounted(task, mounted)
        scheduler = ShinyScheduler(task, None)
        scheduler.combat.combat_once = Mock(side_effect=TaskDisabledException())
        with self.assertRaises(TaskDisabledException):
            scheduler._clear_site()
        scheduler.combat.combat_once.assert_called_once_with(raise_if_not_found=False)
        task.ocr.assert_not_called()
        task.send_key.assert_not_called()
        task.sleep.assert_not_called()

    def test_lock_during_recall_reaches_combat_on_the_same_frame(self):
        task = self.recall_task()
        locked = np.zeros((1080, 1920, 3), np.uint8)
        locked[246:334, 720:840] = _imread(FIXTURES / "kibo/locked_butterfly.png")
        task.next_frame.side_effect = [task.frame, locked]
        scheduler = ShinyScheduler(task, None)
        scheduler.combat.combat_once = Mock(side_effect=TaskDisabledException())
        with self.assertRaises(TaskDisabledException):
            scheduler._clear_site()
        scheduler.combat.combat_once.assert_called_once_with(raise_if_not_found=False)
        task.send_key.assert_called_once()
        task.ocr.assert_called_once()
        task.sleep.assert_not_called()
        task.logger.warning.assert_not_called()

    def test_site_clearing_recalls_the_follower_after_dismounting(self):
        calls = []
        task = self.recall_task()
        task._set_mounted.side_effect = lambda mode: calls.append("dismount") or True
        task.ocr.side_effect = [[SimpleNamespace(name="唤回奇波")], [SimpleNamespace(name="召出奇波")]]
        task.send_key.side_effect = lambda key, **kwargs: calls.append(key)
        scheduler = ShinyScheduler(task, None)
        scheduler._search_view = Mock(side_effect=lambda frame: calls.append("search") or False)
        with patch("src.route.shiny_scheduler.minimap_heading", return_value=None):
            self.assertFalse(scheduler._clear_site())
        self.assertEqual(calls, ["dismount", "z", "search", "search", "search", "search"])


class TestRouteSubroutes(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.settings_file = self.root / "configs" / "subroute_settings.json"
        self.enterContext(patch("src.core.user_data.SUBROUTE_SETTINGS_FILE", self.settings_file))
        self.store = RouteStore(self.root / "route")
        self.area1 = map_catalog()[100000]
        self.wp1 = self.area1.waypoint(1000003)
        self.area2 = map_catalog()[200000]
        self.wp2 = self.area2.waypoint(2000001)
        self.r1 = self.store.create(
            "北线", self.area1, self.wp1, self.wp1.spawn_xz, type_id="shiny", options={"tag": "a"}
        )
        s1 = self.r1.origin
        self.seg1 = (RoutePose(s1, False), RoutePose((s1[0] + 20, s1[1]), False))
        self.r1 = self.store.save_segment(self.r1, 0, self.seg1, options={"wait_seconds": 1})
        self.r2 = self.store.create(
            "南线", self.area2, self.wp2, self.wp2.spawn_xz, type_id="shiny", options={"tag": "b"}
        )
        s2 = self.r2.origin
        self.seg2a = (RoutePose(s2, False), RoutePose((s2[0] + 15, s2[1]), False))
        self.seg2b = (RoutePose((s2[0] + 15, s2[1]), False), RoutePose((s2[0] + 15, s2[1] + 12), False))
        self.r2 = self.store.save_segment(self.r2, 0, self.seg2a, options={"wait_seconds": 2})
        self.r2 = self.store.save_segment(self.r2, 1, self.seg2b, options={"wait_seconds": 3})

    def test_merge_add_import_reorder_rename_and_remove_subroutes(self):
        merged = self.store.merge("双图合集", [self.r1.directory.name, self.r2.directory.name], type_id="shiny")
        self.assertTrue(merged.is_multi)
        self.assertTrue(merged.runnable)
        self.assertEqual(len(merged.subroutes), 2)
        self.assertEqual([s.name for s in merged.subroutes], ["北线", "南线"])
        self.assertEqual(merged.areas, (100000, 200000))
        self.assertEqual(len(merged.points), 3)
        self.assertEqual(merged.subroute_of(0), (0, 0))
        self.assertEqual(merged.subroute_of(1), (1, 0))
        self.assertEqual(merged.subroute_of(2), (1, 1))
        self.assertEqual(merged.subroute_offset(1), 1)
        for index in (-1, 3):
            with self.assertRaises(IndexError):
                merged.subroute_of(index)
        for subroute in (-1, 2):
            with self.assertRaises(IndexError):
                merged.subroute_offset(subroute)
        self.assertEqual(merged.segment(0), self.seg1)
        self.assertEqual(merged.segment(1), self.seg2a)
        self.assertEqual(merged.segment(2), self.seg2b)
        self.assertEqual(merged.subroutes[0].options, {"tag": "a"})
        self.assertEqual(merged.subroutes[1].options, {"tag": "b"})
        self.assertEqual(self.store.load(merged.directory.name), merged)
        # Originals remain untouched in legacy flat V3 format.
        self.assertFalse(self.store.load(self.r1.directory.name).is_multi)
        self.assertTrue((self.r1.directory / "0001.jsonl").is_file())

        # Adding a subroute to a legacy single route migrates its segments cleanly.
        extended = self.store.add_subroute(self.r1, self.area2, self.wp2, self.wp2.spawn_xz, name="新段")
        self.assertTrue(extended.is_multi)
        self.assertFalse(extended.runnable)
        self.assertFalse((extended.directory / "0001.jsonl").exists())
        self.assertEqual(extended.segment(0, subroute=0), self.seg1)
        extended = self.store.save_segment(extended, 0, self.seg2a, subroute=1)
        self.assertTrue(extended.runnable)
        self.assertEqual(extended.segment(0, subroute=1), self.seg2a)

        # Reorder, rename, import, and remove subroutes.
        reordered = self.store.reorder_subroutes(merged, [1, 0])
        self.assertEqual([s.name for s in reordered.subroutes], ["南线", "北线"])
        self.assertEqual(reordered.segment(0), self.seg2a)
        self.assertEqual(reordered.segment(2), self.seg1)
        renamed = self.store.rename_subroute(reordered, 0, "重命名南线")
        self.assertEqual(renamed.subroutes[0].name, "重命名南线")
        imported = self.store.import_subroutes(renamed, [self.r1.directory.name])
        self.assertEqual(len(imported.subroutes), 4)
        removed = self.store.remove_subroute(imported, 1)
        self.assertEqual(len(removed.subroutes), 3)
        self.assertFalse((imported.directory / "subroutes" / imported.subroutes[1].id).exists())

    def test_collect_only_on_full_run_and_land_in_the_current_subroute(self):
        merged = self.store.merge("采集两地", [self.r1.directory.name, self.r2.directory.name], type_id="collect")
        flight = (self.seg2b[0], RoutePose(self.seg2b[1].xz, True, scene=b"sky"))
        merged = self.store.save_segment(merged, 1, flight, subroute=1)
        task = SuperQueueTask(Mock(), SimpleNamespace(tr=str))
        task.info_set = Mock()
        task.teleport_to = Mock()
        task.replay_segment = Mock()
        task.loop = Mock(return_value=range(1))
        task._set_mounted = Mock(return_value=True)
        task._landed = Mock()
        task._can_drive = Mock(return_value=True)
        with (
            patch("src.route.navigation.capture_manual_frame", return_value=object()),
            patch("src.route.shiny_scheduler.ShinyConfirmation", side_effect=AssertionError("shiny check")),
            patch("src.route.shiny_scheduler.ShinyRouteCombat", side_effect=AssertionError("combat")),
            patch.object(CollectScheduler, "_collect") as collect,
        ):
            task.preview_segment(merged, 1, subroute=1)
            task.replay_segment.assert_called_once_with(merged, 2, flight)
            collect.assert_not_called()
            task._set_mounted.assert_not_called()
            task.replay_segment.reset_mock()
            task.run_route(merged)
        self.assertEqual(task.teleport_to.call_args_list, [call(100000, 1000003), call(200000, 2000001)])
        self.assertEqual([c.args[1] for c in task.replay_segment.call_args_list], [0, 1, 2])
        self.assertEqual(task._set_mounted.call_args_list, [call(False)] * 3)
        task._landed.assert_called_once()
        locator = task._landed.call_args.args[0]
        self.assertEqual(locator.area.id, self.area2.id)
        self.assertEqual(locator.position, flight[-1].xz)
        self.assertEqual(collect.call_count, 3)

    def test_unrecoverable_block_skips_only_the_current_subroute(self):
        north, south = self.r1.directory.name, self.r2.directory.name
        route = self.store.merge("合集", [north, south, north], type_id="shiny")
        for kind, attempts in ((DefaultScheduler, 1), (ShinyScheduler, 3)):
            with self.subTest(scheduler=kind):
                task = Mock(tr=str)
                task.loop.side_effect = lambda **_: range(5)
                task.replay_segment.side_effect = [None, *([RoutePathBlocked("rock")] * attempts), None]
                scheduler = kind(task, route)
                scheduler.on_point = Mock(return_value=PointResult.NEXT)
                scheduler.execute()
                self.assertEqual([c.args[1] for c in task.replay_segment.call_args_list], [0, *([1] * attempts), 3])
                self.assertEqual(scheduler.on_point.call_args_list, [call(0, 1), call(3, 1)])
                self.assertEqual(task.teleport_to.call_args, call(100000, 1000003))
                task.log_warning.assert_called_once_with(
                    "「合集」子路线 2 的第 1 段受阻，已跳过该子路线的剩余路段。rock", notify=True
                )

    def test_multi_subroute_scheduler_teleports_retries_only_active_subroute_and_runs_custom_meta(self):
        merged = self.store.merge("双图合集", [self.r1.directory.name, self.r2.directory.name], type_id="shiny")
        task = Mock(tr=str)
        task._can_drive.return_value = True
        task.loop.side_effect = lambda **_: range(3)
        scheduler = ShinyScheduler(task, merged)
        scheduler._clear_site = Mock(side_effect=[True, False, False, False])
        # Second subroute fails once on its second segment; retry must only teleport to subroute 2!
        task.replay_segment.side_effect = [None, None, RoutePathBlocked("rock"), None, None]
        scheduler.execute()
        self.assertEqual(
            task.teleport_to.call_args_list,
            [call(100000, 1000003), call(200000, 2000001), call(200000, 2000001)],
        )
        # Rejoin from subroute 0's fight must NOT leak into subroute 1's first segment.
        task.rejoin_segment.assert_not_called()
        self.assertEqual([c.args[1] for c in task.replay_segment.call_args_list], [0, 1, 2, 1, 2])

        # Custom DefaultScheduler subclass reading self.route.points[index].options works seamlessly.
        merged.meta_file.write_text(
            "from src.route import DefaultScheduler, PointResult\n"
            "class Wait(DefaultScheduler):\n"
            "    def on_point(self, index, lap):\n"
            "        self.task.events.append(self.route.points[index].options['wait_seconds'])\n"
            "        return PointResult.NEXT\n"
            "META = {'shiny': {'name': '等待', 'scheduler': Wait}}\n",
            encoding="utf-8",
        )
        runner: _EventRouteTask[int] = _EventRouteTask(Mock(), SimpleNamespace(tr=str))
        runner.events = []
        runner.teleport_to = Mock()
        runner.replay_segment = Mock()
        runner.rejoin_segment = Mock()
        runner.loop = Mock(return_value=range(2))
        runner.run_route(merged)
        self.assertEqual(runner.events, [1, 2, 3])
        self.assertEqual(runner.teleport_to.call_args_list, [call(100000, 1000003), call(200000, 2000001)])

    def test_route_tab_switches_reorders_and_records_specific_subroute(self):
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        merged = self.store.merge("双图合集", [self.r1.directory.name, self.r2.directory.name], type_id="shiny")
        tab = RouteTab(self.store)
        task = SuperQueueTask(Mock(), Mock())
        task.config = task.default_config.copy()
        tab.executor = cast(
            TaskExecutor,
            SimpleNamespace(
                device_manager=SimpleNamespace(capture_method=object()),
                current_task=None,
                current_job=None,
                exclusive_owner=None,
                onetime_tasks=[task],
                get_task_by_class=lambda cls: task if isinstance(task, cls) else None,
            ),
        )
        self.addCleanup(tab.close)
        tab.show()
        tab._refresh(merged.directory.name)
        app.processEvents()
        self.assertEqual(tab.subroutes.count(), 2)
        self.assertEqual(tab.segments.count(), 1)
        tab.subroutes.setCurrentIndex(1)
        app.processEvents()
        self.assertEqual(tab.segments.count(), 2)
        mock_task = Mock()
        with patch.object(tab, "_launch", side_effect=lambda action, _: action(mock_task, RecordingControl())):
            tab.preview.click()
        self.assertEqual(mock_task.preview_segment.call_args.args, (tab.route, 1))
        self.assertEqual(mock_task.preview_segment.call_args.kwargs["subroute"], 1)
        with patch.object(tab, "_launch", side_effect=lambda action, _: action(mock_task, RecordingControl())):
            tab.append.click()
        self.assertEqual(mock_task.edit_segment.call_args.args[:2], (tab.route, 2))
        self.assertEqual(mock_task.edit_segment.call_args.kwargs["subroute"], 1)
        tab.subroute_up.click()
        app.processEvents()
        self.assertEqual(tab.subroute_index, 0)
        self.assertEqual(self.store.load(merged.directory.name).subroutes[0].name, "南线")

        # Exercise the real MergeRoutesDialog through RouteTab._merge.
        def accept_merge():
            from src.gui.route_tab import MergeRoutesDialog

            dialog = next(d for d in tab.findChildren(MergeRoutesDialog) if d.isVisible())
            assert dialog.name_edit is not None
            dialog.name_edit.setText("对话框合并")
            dialog.source.setCurrentIndex(0)
            dialog.append_button.click()
            dialog.source.setCurrentIndex(1)
            dialog.append_button.click()
            self.assertTrue(dialog.ok_button.isEnabled())
            dialog.ok_button.click()

        QTimer.singleShot(0, accept_merge)
        tab.merge.click()
        app.processEvents()
        assert tab.route is not None
        self.assertEqual(tab.route.name, "对话框合并")
        self.assertGreaterEqual(len(tab.route.subroutes), 2)

    def test_stale_route_views_cannot_erase_new_settings_or_bypass_them_by_case(self):
        from src.core.subroute_settings import subroute_settings

        path = self.settings_file
        old = self.store.merge("合集", [self.r1.directory.name, self.r2.directory.name], type_id="shiny")
        current = self.store.reorder_subroutes(old, [1, 0])
        subroute_settings.set_enabled("route", current, [False, False])
        before = path.read_bytes()
        self.assertEqual(subroute_settings.enabled_states("route", old), (True, True))
        with self.assertRaises(ValueError):
            self.store.set_subroute_enabled(old, [True, True])
        self.assertEqual(path.read_bytes(), before)
        upper = self.store.load(current.directory.name.upper())
        self.assertFalse(subroute_settings.runnable("route", upper))
        subroute_settings.set_enabled("route", upper, [True, False])
        self.assertEqual(subroute_settings.enabled_states("route", current), (True, False))
        self.assertEqual(len(json.loads(path.read_bytes())["route"]), 1)
        subroute_settings.delete("route", upper.directory.name)
        self.assertFalse(path.exists())

    def test_route_add_failure_and_late_completion_preserve_settings_and_return_to_idle(self):
        from src.core.subroute_settings import subroute_settings

        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        tab = RouteTab(self.store)
        self.addCleanup(tab.close)
        tab._refresh(self.r1.directory.name)
        subroute_settings.set_enabled("route", self.r1, [False])
        subroute_settings.set_enabled("route", self.r2, [False])
        tab.phase = "working"
        with (
            patch("src.core.subroute_settings.atomic_write", side_effect=PermissionError("settings busy")),
            self.assertRaises(PermissionError) as failure,
        ):
            self.store.add_subroute(self.r1, self.area2, self.wp2, self.wp2.spawn_xz)
        tab._finished(None, failure.exception)
        self.assertEqual(tab.phase, "idle")
        self.assertIn("settings busy", tab.message.text())
        self.assertEqual(self.store.load(self.r1.directory.name), self.r1)
        self.assertEqual(subroute_settings.enabled_states("route", self.r1), (False,))

        tab.phase = "working"
        added = self.store.add_subroute(self.r1, self.area2, self.wp2, self.wp2.spawn_xz)
        self.assertEqual(subroute_settings.enabled_states("route", added), (True, True))
        subroute_settings.set_enabled("route", added, [True, False])
        tab._finished(added, None)
        app.processEvents()
        self.assertEqual(tab.phase, "idle")
        self.assertEqual(subroute_settings.enabled_states("route", added), (True, False))
        self.settings_file.write_bytes(b"{")
        tab._refresh(added.directory.name)
        self.assertFalse(tab.manage_subroutes.isEnabled())
        self.assertIn(self.settings_file.name, tab.message.text())
        self.assertEqual(self.settings_file.read_bytes(), b"{")

    def test_custom_route_navigation_rejects_disabled_start_and_point_before_moving(self):
        from src.core.subroute_settings import subroute_settings

        route = self.store.merge("合集", [self.r1.directory.name, self.r2.directory.name], type_id="shiny")
        subroute_settings.set_enabled("route", route, [False, True])
        task = Mock(tr=str)
        for method in ("go_to_start", "go_to_point"):
            scheduler = DefaultScheduler(task, route)
            scheduler.run = lambda s=scheduler, m=method: getattr(s, m)(0)
            with self.assertRaisesRegex(RouteNavigationError, "禁用"):
                scheduler.execute()
        task.teleport_to.assert_not_called()
        task.replay_segment.assert_not_called()

    def test_subroute_enabled_persistence_execution_and_queue_boundaries(self):
        from src.core.subroute_settings import subroute_settings
        from src.super_queue.model import PRODUCTION
        from src.super_queue.scheduler import Defer, Done, Scheduler, State, Yield
        from src.tasks.queue_members import MemberSession

        settings_file = self.settings_file

        merged = self.store.merge(
            "三段合集", [self.r1.directory.name, self.r2.directory.name, self.r1.directory.name], type_id="shiny"
        )
        raw_route_before = (merged.directory / "route.json").read_bytes()
        self.assertEqual(subroute_settings.enabled_states("route", merged), (True, True, True))
        self.assertFalse(settings_file.exists())

        # Disable subroutes 0 and 2 in config dir; route.json must remain byte-for-byte untouched.
        subroute_settings.set_enabled("route", merged, [False, True, False])
        self.assertEqual(subroute_settings.enabled_states("route", merged), (False, True, False))
        self.assertEqual((merged.directory / "route.json").read_bytes(), raw_route_before)
        saved = json.loads(settings_file.read_text(encoding="utf-8"))
        entry = saved["route"][merged.directory.name]
        self.assertEqual(entry["disabled"], [merged.subroutes[0].id, merged.subroutes[2].id])
        self.assertTrue(entry["fingerprint"])

        # Recording a segment or switching type does not alter subroute structure and keeps disabled states.
        same_struct = self.store.save_segment(merged, 0, self.seg1, subroute=0)
        same_struct = self.store.set_type(same_struct, "shiny")
        self.assertEqual(subroute_settings.enabled_states("route", same_struct), (False, True, False))

        # Structural subroute updates discard old config instead of risking misalignment (and no zombie restore).
        reordered = self.store.reorder_subroutes(same_struct, [1, 0, 2])
        self.assertEqual(subroute_settings.enabled_states("route", reordered), (True, True, True))
        self.assertFalse(settings_file.exists())
        restored_order = self.store.reorder_subroutes(reordered, [1, 0, 2])
        self.assertEqual(subroute_settings.enabled_states("route", restored_order), (True, True, True))

        # Rename, import, add, and remove subroutes all invalidate stale disabled config.
        subroute_settings.set_enabled("route", restored_order, [False, True, True])
        renamed = self.store.rename_subroute(restored_order, 0, "改名北线")
        self.assertEqual(subroute_settings.enabled_states("route", renamed), (True, True, True))
        self.assertFalse(settings_file.exists())

        subroute_settings.set_enabled("route", renamed, [False, True, True])
        imported = self.store.import_subroutes(renamed, [self.r1.directory.name])
        self.assertEqual(subroute_settings.enabled_states("route", imported), (True, True, True, True))
        self.assertFalse(settings_file.exists())

        subroute_settings.set_enabled("route", imported, [True, False, True, True])
        removed = self.store.remove_subroute(imported, 0)
        self.assertEqual(subroute_settings.enabled_states("route", removed), (True, True, True))
        self.assertFalse(settings_file.exists())

        # Single-subroute flat route toggles without modifying route.json or moving jsonl files.
        flat_before = (self.r1.directory / "route.json").read_bytes()
        subroute_settings.set_enabled("route", self.r1, [False])
        self.assertFalse(subroute_settings.runnable("route", self.r1))
        self.assertEqual((self.r1.directory / "route.json").read_bytes(), flat_before)
        self.assertTrue((self.r1.directory / "0001.jsonl").is_file())
        subroute_settings.set_enabled("route", self.r1, [True])
        self.assertTrue(subroute_settings.runnable("route", self.r1))
        self.assertFalse(settings_file.exists())

        # Execution skips disabled subroutes and preserves global point indices.
        three = self.store.merge(
            "执行测试", [self.r1.directory.name, self.r2.directory.name, self.r1.directory.name], type_id="shiny"
        )
        subroute_settings.set_enabled("route", three, [False, True, False])
        task = Mock(tr=str)
        task._can_drive.return_value = True
        task.loop.side_effect = lambda **_: range(2)
        scheduler = ShinyScheduler(task, three)
        scheduler._clear_site = Mock(return_value=False)
        scheduler.execute()
        self.assertEqual(task.teleport_to.call_args_list, [call(200000, 2000001)])
        self.assertEqual([c.args[1] for c in task.replay_segment.call_args_list], [1, 2])

        # A disabled empty subroute does not block running enabled subroutes.
        with_empty = self.store.add_subroute(self.r1, self.area2, self.wp2, self.wp2.spawn_xz, name="空段")
        self.assertFalse(subroute_settings.runnable("route", with_empty))
        subroute_settings.set_enabled("route", with_empty, [True, False])
        self.assertTrue(subroute_settings.runnable("route", with_empty))
        task2 = Mock(tr=str)
        task2._can_drive.return_value = True
        task2.loop.side_effect = lambda **_: range(2)
        DefaultScheduler(task2, with_empty).execute()
        self.assertEqual(task2.teleport_to.call_args_list, [call(100000, 1000003)])
        self.assertEqual([c.args[1] for c in task2.replay_segment.call_args_list], [0])

        # Disabling all subroutes prevents execution cleanly.
        subroute_settings.set_enabled("route", three, [False, False, False])
        self.assertFalse(subroute_settings.runnable("route", three))
        with self.assertRaises(RouteNavigationError):
            DefaultScheduler(Mock(tr=str), three).execute()

        # Super Queue boundary treats the last enabled subroute as final (no bogus yield).
        subroute_settings.set_enabled("route", three, [True, True, False])
        q_task = Mock(tr=str, skip_id="", blocked=set())
        q_task.active_time.return_value = 0.0
        q_task._can_drive.return_value = True
        q_task.loop.side_effect = lambda **_: range(2)
        member = Member("route", three.directory.name)
        queue = Scheduler(State(Plan((member,), production=True)))
        queue.apply(queue.acquire(PRODUCTION.id, 0), Defer(5, {}), 0)
        run = queue.acquire(member.id, 1)
        q_task.queue_context = session = MemberSession(q_task, queue, run)
        with patch("src.tasks.queue_members.time") as clock:
            clock.time.return_value = 1

            # No preemption yet after subroute 0; becomes due during subroute 1 (last enabled).
            def bump_clock(_route, index, _segment):
                if index == 1:
                    clock.time.return_value = 6

            q_task.replay_segment.side_effect = bump_clock
            DefaultScheduler(q_task, three).execute()
            self.assertEqual(clock.time.return_value, 6)
        self.assertIsNone(session.result)
        self.assertEqual([c.args[1] for c in q_task.replay_segment.call_args_list], [0, 1, 2])

        # Super Queue yields after subroute 0 and skips disabled subroute 1 upon resume.
        subroute_settings.set_enabled("route", three, [True, False, True])
        q_task2 = Mock(tr=str, skip_id="", blocked=set())
        q_task2.active_time.return_value = 0.0
        q_task2._can_drive.return_value = True
        q_task2.loop.side_effect = lambda **_: range(2)
        member2 = Member("route", three.directory.name)
        queue2 = Scheduler(State(Plan((member2,), production=True)))
        queue2.apply(queue2.acquire(PRODUCTION.id, 0), Defer(5, {}), 0)
        run2 = queue2.acquire(member2.id, 1)
        q_task2.queue_context = session2 = MemberSession(q_task2, queue2, run2)
        with patch("src.tasks.queue_members.time") as clock:
            clock.time.return_value = 6
            DefaultScheduler(q_task2, three).execute()
        self.assertIsInstance(session2.result, Yield)
        assert isinstance(session2.result, Yield)
        queue2.apply(run2, session2.result, 6)
        queue2.apply(queue2.acquire(PRODUCTION.id, 6), Done(), 7)
        q_task2.queue_context = MemberSession(q_task2, queue2, queue2.acquire(member2.id, 7))
        DefaultScheduler(q_task2, three).execute()
        self.assertEqual(q_task2.teleport_to.call_args_list, [call(100000, 1000003), call(100000, 1000003)])
        self.assertEqual([c.args[1] for c in q_task2.replay_segment.call_args_list], [0, 3])

    def test_route_tab_subroute_manager_dialog_persists_and_updates_ui(self):
        from src.core.subroute_settings import subroute_settings
        from src.gui.route_tab import SubrouteManagerDialog

        settings_file = self.settings_file

        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        merged = self.store.merge("双图合集", [self.r1.directory.name, self.r2.directory.name], type_id="shiny")
        raw_route_before = (merged.directory / "route.json").read_bytes()
        tab = RouteTab(self.store)
        task = SuperQueueTask(Mock(), Mock())
        task.config = task.default_config.copy()
        tab.executor = cast(
            TaskExecutor,
            SimpleNamespace(
                device_manager=SimpleNamespace(capture_method=object()),
                current_task=None,
                current_job=None,
                exclusive_owner=None,
                onetime_tasks=[task],
                get_task_by_class=lambda cls: task if isinstance(task, cls) else None,
            ),
        )
        self.addCleanup(tab.close)
        tab.resize(980, 720)
        tab.show()
        tab._refresh(merged.directory.name)
        app.processEvents()
        self.assertTrue(tab.manage_subroutes.isEnabled())

        # Uncheck first subroute via dialog and save to config dir without touching route.json.
        def disable_first():
            dialog = next(d for d in tab.findChildren(SubrouteManagerDialog) if d.isVisible())
            self.assertEqual(len(dialog.checkboxes), 2)
            self.assertTrue(all(box.isChecked() for box in dialog.checkboxes))
            self.assertTrue(dialog.warning.isHidden())
            dialog.checkboxes[0].setChecked(False)
            dialog.ok_button.click()

        QTimer.singleShot(0, disable_first)
        tab.manage_subroutes.click()
        app.processEvents()
        self.assertEqual(subroute_settings.enabled_states("route", merged), (False, True))
        self.assertEqual((merged.directory / "route.json").read_bytes(), raw_route_before)
        self.assertIn("已禁用", tab.subroutes.itemText(0))
        self.assertNotIn("已禁用", tab.subroutes.itemText(1))
        self.assertIn("已启用 1/2 条子路线", tab.origin.text())
        self.assertTrue(tab.run_button.isEnabled())

        # Clear all disables running and hides from runnable queue folders.
        def disable_all():
            dialog = next(d for d in tab.findChildren(SubrouteManagerDialog) if d.isVisible())
            dialog.clear_all.click()
            self.assertFalse(dialog.warning.isHidden())
            dialog.ok_button.click()

        QTimer.singleShot(0, disable_all)
        tab.manage_subroutes.click()
        app.processEvents()
        self.assertEqual(subroute_settings.enabled_states("route", merged), (False, False))
        self.assertFalse(tab.run_button.isEnabled())
        self.assertNotIn(merged.directory.name, _folders(self.store))

        # Canceling keeps the persisted state untouched.
        def toggle_and_cancel():
            dialog = next(d for d in tab.findChildren(SubrouteManagerDialog) if d.isVisible())
            dialog.select_all.click()
            dialog.cancel_button.click()

        QTimer.singleShot(0, toggle_and_cancel)
        tab.manage_subroutes.click()
        app.processEvents()
        self.assertEqual(subroute_settings.enabled_states("route", merged), (False, False))

        # Select all re-enables everything and removes the empty config file cleanly.
        def enable_all():
            dialog = next(d for d in tab.findChildren(SubrouteManagerDialog) if d.isVisible())
            dialog.select_all.click()
            self.assertTrue(dialog.warning.isHidden())
            dialog.ok_button.click()

        QTimer.singleShot(0, enable_all)
        tab.manage_subroutes.click()
        app.processEvents()
        self.assertEqual(subroute_settings.enabled_states("route", merged), (True, True))
        self.assertFalse(settings_file.exists())
        self.assertTrue(tab.run_button.isEnabled())

        # Reordering, renaming, importing, or removing subroutes in RouteTab discards old disabled config.
        QTimer.singleShot(0, disable_first)
        tab.manage_subroutes.click()
        app.processEvents()
        self.assertEqual(subroute_settings.enabled_states("route", tab.route), (False, True))
        tab.subroutes.setCurrentIndex(1)
        app.processEvents()
        tab.subroute_up.click()
        app.processEvents()
        self.assertFalse(settings_file.exists())
        self.assertEqual(subroute_settings.enabled_states("route", tab.route), (True, True))
        self.assertNotIn("已禁用", tab.subroutes.itemText(0))
        self.assertNotIn("已禁用", tab.subroutes.itemText(1))

        QTimer.singleShot(0, disable_first)
        tab.manage_subroutes.click()
        app.processEvents()
        self.assertEqual(subroute_settings.enabled_states("route", tab.route), (False, True))

        def confirm_remove():
            dialog = next(d for d in tab.findChildren(Dialog) if d.isVisible())
            dialog.ok_button.click()

        QTimer.singleShot(0, confirm_remove)
        tab.remove_subroute.click()
        app.processEvents()
        self.assertFalse(settings_file.exists())
        self.assertEqual(subroute_settings.enabled_states("route", tab.route), (True,))
