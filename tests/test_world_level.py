"""Unit tests for world-level detection, MapMixin APIs, Route Settings, and shiny handoff."""

from __future__ import annotations

import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock, patch

import numpy as np
from ok import Box, TaskDisabledException, og
from ok.ui.qt.settings.settings_page import SettingsPage
from ok.util.GlobalConfig import GlobalConfig
from PySide6.QtWidgets import QApplication

from src.config import config as app_config
from src.core.base_mixin.map_mixin import MapMixin, MapUnavailableError, WorldLevelUnavailableError
from src.core.route_settings import (
    AUTO_WORLD_LEVEL_KEY,
    ROUTE_SETTINGS_NAME,
    ROUTE_SETTINGS_OPTION,
    auto_world_level_enabled,
)
from src.data.game_map import map_catalog
from src.data.lang import LangAccessor
from src.image.world_level import (
    PILL_CLICK,
    SELECTOR_ENABLE_CLICK,
    SelectorState,
    SideOrb,
    detect_selector_state,
    parse_roman_level,
    parse_world_level_range,
    world_level_pill_visible,
    world_level_selector_visible,
)
from src.patrol.scheduler import PatrolScheduler
from src.patrol.store import PatrolPoint, PatrolStore
from src.route.base_scheduler import BaseScheduler
from src.route.settings import subroute_teleport_world_level
from src.route.shiny_alert import ShinyAlert
from src.route.shiny_scheduler import ShinyScheduler
from src.route.store import RouteStore
from src.route.task import BaseRouteTask


def _orb(offset: int, *, locked: bool = False, active: bool = False) -> SideOrb:
    xs = {-2: 0.104, -1: 0.271, 1: 0.729, 2: 0.896}
    return SideOrb(offset=offset, x=xs[offset], y=0.22, locked=locked, active=active)


def _selector_state(
    centered: int,
    *,
    active_level: int = 1,
    min_level: int = 1,
    max_unlocked: int = 4,
    max_level: int = 7,
    settled: bool = True,
) -> SelectorState:
    orbs: dict[int, SideOrb] = {}
    for offset in (-2, -1, 1, 2):
        lvl = centered + offset
        if min_level <= lvl <= max_level:
            orbs[offset] = _orb(offset, locked=lvl > max_unlocked, active=lvl == active_level)
    locked = centered > max_unlocked
    return SelectorState(
        settled=settled,
        band_y=0.22 if settled else 0.48,
        enable_button=settled and not locked and centered != active_level,
        center_locked=locked,
        orbs=orbs,
    )


class _DummyMapTask(MapMixin):
    """Minimal concrete MapMixin host driven by a synthetic frame script."""

    def __init__(self, frames, *, step: float = 0.15):
        self.lang = LangAccessor("zh_CN")
        self.now = 0.0
        self._step = step
        self._frames = iter(frames)
        self.clicks: list[tuple[float, float]] = []
        self.keys: list[str] = []
        self.opened_player_map = 0
        self.opened_regions: list[int] = []
        self.returned_hud = 0

    def active_time(self):
        return self.now

    def next_frame(self):
        self.now += self._step
        try:
            return next(self._frames)
        except StopIteration:
            return None

    def loop(self, time_out=10, yield_frame=True, raise_if_time_out=True):
        start = self.now
        while self.now - start < time_out:
            frame = self.next_frame() if yield_frame else None
            if not yield_frame:
                self.now += self._step
            yield frame
        if raise_if_time_out:
            raise TimeoutError("Loop time out.")

    def is_loading_screen(self, frame=None):
        return frame == "loading"

    def _map_hud(self, frame):
        return frame == "hud"

    def _map_text(self, frame, key, region):
        if isinstance(frame, dict) and frame.get("screen") == "map" and key == "region_title":
            return [Box(0, 0, 10, 10, name="冒险地图")]
        return []

    def ocr(self, *args, frame=None, **kwargs):
        if isinstance(frame, dict):
            text = frame.get("text")
            if text:
                return [Box(0, 0, 20, 20, name=text)]
        return []

    def click_relative(self, x, y, *args, **kwargs):
        self.clicks.append((round(x, 3), round(y, 3)))
        return True

    def send_key(self, key, *args, **kwargs):
        self.keys.append(key)
        return True

    def _open_player_map(self):
        self.opened_player_map += 1

    def open_region_map(self, area_id: int):
        self.opened_regions.append(area_id)
        return SimpleNamespace(area=map_catalog()[area_id])

    def _return_map_hud(self):
        self.returned_hud += 1


class TestWorldLevelParsing(unittest.TestCase):
    def test_roman_and_level_range_parsers(self):
        for text, expected in (
            ("I", 1),
            ("II", 2),
            ("III", 3),
            ("IV", 4),
            ("V", 5),
            ("VI", 6),
            ("VII", 7),
            (" Ⅳ ", 4),
            ("invalid", None),
            ("", None),
        ):
            self.assertEqual(parse_roman_level(text), expected)

        self.assertEqual(parse_world_level_range("Lv.1 - Lv.50"), 1)
        self.assertEqual(parse_world_level_range("Lv.60-Lv.90", area_id=100000), 4)
        self.assertEqual(parse_world_level_range("Lv.45 - Lv.70", area_id=101000), 2)
        self.assertEqual(parse_world_level_range("Lv.60 - Lv.80", area_id=101000), 3)
        self.assertIsNone(parse_world_level_range("no range"))

    def test_invalid_frames_are_safely_rejected(self):
        blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
        for frame in (None, cast(np.ndarray, "hud"), np.zeros((40, 40, 3), dtype=np.uint8), blank):
            self.assertFalse(world_level_pill_visible(frame))
            self.assertIsNone(detect_selector_state(frame))
            self.assertFalse(world_level_selector_visible(frame))


class TestMapMixinWorldLevel(unittest.TestCase):
    def _patch_detectors(self):
        def pill_vis(frame):
            return isinstance(frame, dict) and frame.get("screen") == "map" and bool(frame.get("pill", True))

        def sel_state(frame):
            return frame.get("state") if isinstance(frame, dict) and frame.get("screen") == "selector" else None

        return (
            patch("src.core.base_mixin.map_mixin.world_level_pill_visible", side_effect=pill_vis),
            patch("src.core.base_mixin.map_mixin.detect_selector_state", side_effect=sel_state),
            patch(
                "src.core.base_mixin.map_mixin.world_level_selector_visible",
                side_effect=lambda f: sel_state(f) is not None,
            ),
        )

    def test_read_world_level_supports_cn_tw_jp_en_and_range_and_roman(self):
        task = _DummyMapTask([])
        with self._patch_detectors()[0]:
            for text, expected in (
                ("初之星溯", 1),
                ("啟之星泉", 2),
                ("躍動の星湧", 3),
                ("Gleaming Starflow", 4),
                ("Lv.68 - Lv.98", 5),
                ("VI", 6),
                ("恒久の星淵", 7),
            ):
                with self.subTest(text=text):
                    self.assertEqual(task.read_world_level({"screen": "map", "text": text}), expected)
            self.assertIsNone(task.read_world_level({"screen": "map", "pill": False, "text": "初之星溯"}))

    def test_get_world_level_reuses_open_map_or_opens_from_hud_and_handles_no_pill_region(self):
        p1, p2, p3 = self._patch_detectors()
        with p1, p2, p3:
            # Explicit frame: pure read.
            task = _DummyMapTask([])
            self.assertEqual(task.get_world_level(frame={"screen": "map", "text": "跃之星涌"}), 3)
            self.assertEqual(task.opened_player_map, 0)
            self.assertEqual(task.returned_hud, 0)

            # Already on map: reads without opening or closing.
            task = _DummyMapTask([{"screen": "map", "text": "莹之星洄"}])
            self.assertEqual(task.get_world_level(), 4)
            self.assertEqual(task.opened_player_map, 0)
            self.assertEqual(task.returned_hud, 0)

            # From HUD: opens map, reads level, returns to HUD.
            task = _DummyMapTask(["hud", {"screen": "map", "text": "启之星泉"}])
            self.assertEqual(task.get_world_level(), 2)
            self.assertEqual(task.opened_player_map, 1)
            self.assertEqual(task.returned_hud, 1)

            # Region without world-level pill (e.g. village): returns None promptly.
            no_pill = {"screen": "map", "pill": False}
            task = _DummyMapTask([no_pill, no_pill, no_pill, no_pill])
            self.assertIsNone(task.get_world_level())
            self.assertEqual(task.returned_hud, 0)

    def test_set_world_level_uses_two_step_jumps_handles_swallowed_inputs_and_validates(self):
        task = _DummyMapTask([])
        for bad in (0, 8, True, False, "1"):
            with self.assertRaises(ValueError):
                task.set_world_level(cast(int, bad))

        p1, p2, p3 = self._patch_detectors()
        with p1, p2, p3:
            # Already at target: zero clicks.
            task = _DummyMapTask([{"screen": "map", "text": "初之星溯"}])
            self.assertEqual(task.set_world_level(1), 1)
            self.assertEqual(task.clicks, [])

            # Jump 1 -> 4 with swallowed pill click, swallowed +2 click, None/loading frames, swallowed enable click.
            m1 = {"screen": "map", "text": "初之星溯"}
            m4 = {"screen": "map", "text": "莹之星洄"}
            s1_mid = {"screen": "selector", "text": "初之星溯", "state": _selector_state(1, settled=False)}
            s3_mid = {"screen": "selector", "text": "跃之星涌", "state": _selector_state(3, settled=False)}
            s4_mid = {"screen": "selector", "text": "莹之星洄", "state": _selector_state(4, settled=False)}
            s4_ready = {"screen": "selector", "text": "莹之星洄", "state": _selector_state(4, settled=True)}
            anim = {"screen": "anim"}
            frames = [
                m1,  # _ensure_map sees open map
                # _switch_world_level_in_map:
                m1,  # pill click #1 (swallowed)
                m1,  # throttled
                m1,  # throttled
                m1,  # pill click #2 -> opens
                None,
                "loading",
                s1_mid,  # clicks +2 immediately while mid-screen!
                s1_mid,  # swallowed, throttled
                s1_mid,  # retries +2
                s3_mid,  # centered changed to 3 -> clicks +1 immediately!
                s4_mid,  # centered changed to 4 -> waits for enable button
                s4_ready,  # clicks enable button #1 (swallowed)
                s4_ready,
                s4_ready,
                s4_ready,
                s4_ready,
                s4_ready,  # retries enable button #2
                anim,
                m4,  # confirmed!
            ]
            task = _DummyMapTask(frames, step=0.16)
            self.assertEqual(task.set_world_level(4), 4)
            self.assertIn((round(PILL_CLICK[0], 3), round(PILL_CLICK[1], 3)), task.clicks)
            self.assertIn((0.896, 0.22), task.clicks)  # +2 orb
            self.assertIn((0.729, 0.22), task.clicks)  # +1 orb
            self.assertIn((round(SELECTOR_ENABLE_CLICK[0], 3), round(SELECTOR_ENABLE_CLICK[1], 3)), task.clicks)

    def test_set_world_level_raises_when_locked_or_below_map_minimum(self):
        p1, p2, p3 = self._patch_detectors()
        with p1, p2, p3:
            # Target 5 is locked when max_unlocked=4.
            m4 = {"screen": "map", "text": "莹之星洄"}
            s4 = {"screen": "selector", "text": "莹之星洄", "state": _selector_state(4, active_level=4, max_unlocked=4)}
            s5 = {"screen": "selector", "text": "灵之星流", "state": _selector_state(5, active_level=4, max_unlocked=4)}
            frames = [m4, m4, s4, s5, s5, s5, s5, m4]
            task = _DummyMapTask(frames, step=0.16)
            with self.assertRaises(WorldLevelUnavailableError):
                task.set_world_level(5)
            self.assertIn("esc", task.keys)

            # Target 1 on city map (minimum is 2).
            m2 = {"screen": "map", "text": "启之星泉"}
            s2 = {
                "screen": "selector",
                "text": "启之星泉",
                "state": _selector_state(2, active_level=2, min_level=2, max_unlocked=4),
            }
            frames = [m2, m2, s2, s2, s2, s2, m2]
            task = _DummyMapTask(frames, step=0.16)
            with self.assertRaises(WorldLevelUnavailableError):
                task.set_world_level(1)
            self.assertIn("esc", task.keys)

    def test_set_max_world_level_jumps_to_highest_unlocked_and_recovers_from_locked_step(self):
        p1, p2, p3 = self._patch_detectors()
        with p1, p2, p3:
            # From 1 to max unlocked 4: +2 (1->3), +1 (3->4), sees +1 locked -> enables 4 without visiting 5.
            m1 = {"screen": "map", "text": "初之星溯"}
            m4 = {"screen": "map", "text": "莹之星洄"}
            s1 = {
                "screen": "selector",
                "text": "初之星溯",
                "state": _selector_state(1, active_level=1, max_unlocked=4, settled=False),
            }
            s3 = {
                "screen": "selector",
                "text": "跃之星涌",
                "state": _selector_state(3, active_level=1, max_unlocked=4, settled=False),
            }
            s4_ready = {
                "screen": "selector",
                "text": "莹之星洄",
                "state": _selector_state(4, active_level=1, max_unlocked=4, settled=True),
            }
            task = _DummyMapTask([m1, m1, s1, s3, s4_ready, m4], step=0.16)
            self.assertEqual(task.set_max_world_level(), 4)
            self.assertEqual(task.clicks, [(0.1, 0.161), (0.896, 0.22), (0.729, 0.22), (0.5, 0.813)])

            # Already at max unlocked (4): sees +1 locked -> presses Esc immediately, zero enable click.
            s4_cur = {
                "screen": "selector",
                "text": "莹之星洄",
                "state": _selector_state(4, active_level=4, max_unlocked=4, settled=False),
            }
            task = _DummyMapTask([m4, m4, s4_cur, m4], step=0.16)
            self.assertEqual(task.set_max_world_level(), 4)
            self.assertEqual(task.clicks, [(0.1, 0.161)])
            self.assertEqual(task.keys, ["esc"])

            # Recovery: if +1 looked unlocked and stepped onto locked 5, steps back to 4 and enables 4.
            s4_false_open = SelectorState(
                settled=True,
                band_y=0.22,
                enable_button=True,
                center_locked=False,
                orbs={-1: _orb(-1), 1: _orb(1, locked=False)},
            )
            s5_locked = _selector_state(5, active_level=1, max_unlocked=4, settled=True)
            task = _DummyMapTask(
                [
                    m1,
                    m1,
                    {"screen": "selector", "text": "莹之星洄", "state": s4_false_open},
                    {"screen": "selector", "text": "灵之星流", "state": s5_locked},
                    {"screen": "selector", "text": "莹之星洄", "state": s4_false_open},
                    m4,
                ],
                step=0.16,
            )
            self.assertEqual(task.set_max_world_level(), 4)
            self.assertIn((0.271, 0.22), task.clicks)  # stepped -1 back from 5 to 4
            self.assertIn((0.5, 0.813), task.clicks)

            # Enable button fade-in (~0.40s after centering unlocked 4) must NOT falsely trigger locked fallback.
            s4_fading = SelectorState(
                settled=True,
                band_y=0.21,
                enable_button=False,
                center_locked=False,
                orbs={-2: _orb(-2), -1: _orb(-1), 1: _orb(1, locked=True), 2: _orb(2, locked=True)},
            )
            s4_faded_in = _selector_state(4, active_level=1, max_unlocked=4, settled=True)
            task = _DummyMapTask(
                [
                    m1,
                    m1,
                    {"screen": "selector", "text": "莹之星洄", "state": s4_fading},
                    {"screen": "selector", "text": "莹之星洄", "state": s4_fading},
                    {"screen": "selector", "text": "莹之星洄", "state": s4_fading},
                    {"screen": "selector", "text": "莹之星洄", "state": s4_fading},
                    {"screen": "selector", "text": "莹之星洄", "state": s4_faded_in},
                    m4,
                ],
                step=0.11,
            )
            self.assertEqual(task.set_max_world_level(), 4)
            self.assertNotIn((0.271, 0.22), task.clicks)
            self.assertIn((0.5, 0.813), task.clicks)

            # Mid-rise orb frames (0.26 < band_y < 0.44) are skipped so we never click a fast-moving orb,
            # while title_region dynamically follows band_y.
            s3_rising = SelectorState(
                settled=True,
                band_y=0.32,
                enable_button=False,
                center_locked=False,
                orbs={-1: _orb(-1), 1: SideOrb(offset=1, x=0.73, y=0.32, locked=False, active=False)},
            )
            self.assertAlmostEqual(s3_rising.title_region[1], 0.38, places=2)
            s3_landed = _selector_state(3, active_level=1, max_unlocked=4, settled=True)
            task = _DummyMapTask(
                [
                    m1,
                    m1,
                    {"screen": "selector", "text": "跃之星涌", "state": s3_rising},
                    {"screen": "selector", "text": "跃之星涌", "state": s3_landed},
                    s4_ready,
                    m4,
                ],
                step=0.11,
            )
            self.assertEqual(task.set_max_world_level(), 4)
            self.assertNotIn((0.73, 0.32), task.clicks)
            self.assertIn((0.729, 0.22), task.clicks)

    def test_set_min_world_level_fast_paths_and_city_minimum(self):
        p1, p2, p3 = self._patch_detectors()
        with p1, p2, p3:
            # Already at 1 -> zero clicks.
            task = _DummyMapTask([{"screen": "map", "text": "初之星溯"}])
            self.assertEqual(task.set_min_world_level(), 1)
            self.assertEqual(task.clicks, [])

            # Already at 2 on area 101000 (city minimum is 2) -> zero clicks.
            with patch(
                "src.core.base_mixin.map_mixin.locate_map_view",
                return_value=SimpleNamespace(area=map_catalog()[101000]),
            ):
                task = _DummyMapTask([{"screen": "map", "text": "启之星泉"}])
                self.assertEqual(task.set_min_world_level(area_id=101000), 2)
                self.assertEqual(task.clicks, [])

            # Level 4 -> 1 on valley: jumps -2 (4->2), -1 (2->1), enables 1.
            m4 = {"screen": "map", "text": "莹之星洄"}
            m1 = {"screen": "map", "text": "初之星溯"}
            s4 = {
                "screen": "selector",
                "text": "莹之星洄",
                "state": _selector_state(4, active_level=4, min_level=1, settled=False),
            }
            s2 = {
                "screen": "selector",
                "text": "启之星泉",
                "state": _selector_state(2, active_level=4, min_level=1, settled=False),
            }
            s1 = {
                "screen": "selector",
                "text": "初之星溯",
                "state": _selector_state(1, active_level=4, min_level=1, settled=True),
            }
            task = _DummyMapTask([m4, m4, s4, s2, s1, m1], step=0.16)
            self.assertEqual(task.set_min_world_level(), 1)
            self.assertEqual(task.clicks, [(0.1, 0.161), (0.104, 0.22), (0.271, 0.22), (0.5, 0.813)])

    def test_map_panel_visible_includes_world_level_selector(self):
        task = _DummyMapTask([])
        with patch("src.core.base_mixin.map_mixin.world_level_selector_visible", return_value=True):
            self.assertTrue(task.map_panel_visible(object()))

    def test_teleport_to_applies_world_level_only_when_requested_or_scoped(self):
        point = map_catalog()[100000].waypoint(1000001)
        assert point.spawn_xz is not None
        pos = SimpleNamespace(area_id=100000, x=point.spawn_xz[0], z=point.spawn_xz[1])

        class _TravelTask(MapMixin):
            def __init__(self):
                self.events = []

            def open_region_map(self, area_id):
                self.events.append(("open", area_id))

            def _apply_world_level_on_open_map(self, desired, *, area_id=None, first_frame=None):
                self.events.append(("wl", desired, area_id))
                return 1

            def _select_waypoint(self, area, point):
                self.events.append(("select", point.id))
                return "selected"

            def _arrival_hud(self, **kwargs):
                self.events.append(("arrive",))

            def get_player_position(self):
                return pos

            def _return_map_hud(self):
                self.events.append(("return_hud",))

        task = _TravelTask()
        task.teleport_to(100000, point.id)
        self.assertEqual(task.events, [("open", 100000), ("select", point.id), ("arrive",)])

        task.events.clear()
        with task.teleport_world_level("min"):
            task.teleport_to(100000, point.id)
        self.assertEqual(task.events, [("open", 100000), ("wl", "min", 100000), ("select", point.id), ("arrive",)])
        self.assertNotIn("_teleport_world_level", vars(task))

    def test_automatic_downgrade_timeout_reopens_region_and_completes_teleport(self):
        point = map_catalog()[100000].waypoint(1000001)
        assert point.spawn_xz is not None
        pos = SimpleNamespace(area_id=100000, x=point.spawn_xz[0], z=point.spawn_xz[1])
        for text in ("unreadable", "莹之星洄"):
            with self.subTest(text=text):
                # Unreadable pill, or a readable level followed by a swallowed selector click.
                task = _DummyMapTask([{"screen": "map", "text": text}] * 2)
                task.logger = Mock()
                task._select_waypoint = Mock(return_value="selected")
                task._arrival_hud = Mock()
                task.get_player_position = Mock(return_value=pos)
                p1, p2, p3 = self._patch_detectors()
                with (
                    p1,
                    p2,
                    p3,
                    patch("src.route.settings.auto_world_level_enabled", return_value=True),
                    subroute_teleport_world_level(task),
                ):
                    self.assertIs(task.teleport_to(100000, point.id), pos)
                self.assertEqual(task.opened_regions, [100000, 100000])
                task.logger.warning.assert_called_once()
                task._select_waypoint.assert_called_once_with(map_catalog()[100000], point)
                task._arrival_hud.assert_called_once()
                self.assertNotIn("_teleport_world_level", vars(task))

    def test_automatic_downgrade_does_not_hide_explicit_requests_cancellation_or_map_failure(self):
        task = _DummyMapTask([])
        task.logger = Mock()
        task._select_waypoint = Mock()
        task._apply_world_level_on_open_map = Mock(side_effect=MapUnavailableError("unreadable"))
        with (
            patch("src.route.settings.auto_world_level_enabled", return_value=True),
            subroute_teleport_world_level(task),
        ):
            with self.assertRaisesRegex(MapUnavailableError, "unreadable"):
                task.teleport_to(100000, 1000001, world_level="min")
            task._apply_world_level_on_open_map.side_effect = TaskDisabledException()
            with self.assertRaises(TaskDisabledException):
                task.teleport_to(100000, 1000001)
            task._apply_world_level_on_open_map.side_effect = MapUnavailableError("unreadable")
            task.open_region_map = Mock(side_effect=[None, MapUnavailableError("cannot reopen")])
            with self.assertRaisesRegex(MapUnavailableError, "cannot reopen"):
                task.teleport_to(100000, 1000001)
        task._select_waypoint.assert_not_called()
        self.assertNotIn("_teleport_world_level", vars(task))


class TestRouteSettingsAndShinyFlows(unittest.TestCase):
    def test_existing_settings_keep_disabled_switch_and_default_to_lowest(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            path = Path("configs") / f"{ROUTE_SETTINGS_NAME}.json"
            path.parent.mkdir()
            for saved in (
                '{"自动调整世界等级": false}',
                '{"自动调整世界等级": false, "目标世界等级": "自动（原逻辑）"}',
            ):
                with self.subTest(saved=saved):
                    path.write_text(saved, encoding="utf-8")
                    settings = GlobalConfig([ROUTE_SETTINGS_OPTION]).get_config(ROUTE_SETTINGS_OPTION)
                    self.assertIs(settings[AUTO_WORLD_LEVEL_KEY], False)
                    self.assertEqual(settings["目标世界等级"], "最低")

    def test_invalid_target_message_uses_app_translation(self):
        assert ROUTE_SETTINGS_OPTION.validator is not None
        with patch.object(og, "app", SimpleNamespace(tr=lambda text: f"translated: {text}"), create=True):
            valid, message = ROUTE_SETTINGS_OPTION.validator("目标世界等级", "8 级")
            self.assertFalse(valid)
            self.assertTrue(message.startswith("translated: "))

    def test_route_settings_registered_default_on_and_shown_in_settings_page(self):
        self.assertIn(ROUTE_SETTINGS_OPTION, app_config["global_configs"])
        self.assertIs(ROUTE_SETTINGS_OPTION.default_config[AUTO_WORLD_LEVEL_KEY], True)

        app = QApplication.instance() or QApplication(["settings", "-platform", "offscreen"])
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            global_config = GlobalConfig(app_config["global_configs"])
            with (
                patch.object(og, "global_config", global_config, create=True),
                patch.object(og, "executor", SimpleNamespace(global_config=global_config), create=True),
                patch.object(og, "app", SimpleNamespace(tr=str), create=True),
            ):
                self.assertTrue(auto_world_level_enabled())
                page = SettingsPage()
                self.addCleanup(page.deleteLater)
                self.addCleanup(page.close)
                app.processEvents()
                anchor_titles = [a.text() for a in page.anchors]
                self.assertIn(ROUTE_SETTINGS_NAME, anchor_titles)
                section = next(s for s in page.sections if s.option.name == ROUTE_SETTINGS_NAME)
                combo = section.config_widget_by_key["目标世界等级"].combo_box
                self.assertEqual(combo.currentText(), "最低")
                self.assertEqual(
                    [combo.itemText(i) for i in range(combo.count())],
                    ["最低", "最高", "1 级", "2 级", "3 级", "4 级", "5 级", "6 级", "7 级"],
                )
                combo.setCurrentIndex(1)
                self.assertEqual(global_config.get_config(ROUTE_SETTINGS_OPTION)["目标世界等级"], "最高")
                row = section.config_widget_by_key[AUTO_WORLD_LEVEL_KEY]
                self.assertTrue(row.switch_button.isChecked())
                row.switch_button.click()
                app.processEvents()
                self.assertFalse(auto_world_level_enabled())

    def test_subroute_teleport_world_level_respects_setting_for_routes_and_patrols(self):
        class _MiniMap(MapMixin):
            def __init__(self):
                self.seen: list[object] = []

            def info_set(self, key, value):
                pass

            def tr(self, message):
                return message

            def teleport_to(self, area_id, waypoint, *, world_level=None):
                self.seen.append(vars(self).get("_teleport_world_level"))
                return SimpleNamespace(area_id=area_id, x=0.0, z=0.0)

        with tempfile.TemporaryDirectory() as tmp:
            area = map_catalog()[100000]
            wp = area.waypoint(1000001)
            assert wp.spawn_xz is not None
            route = RouteStore(Path(tmp) / "route").create("r", area, wp, wp.spawn_xz, type_id="shiny")

            class _Sched(BaseScheduler):
                def run(self):
                    pass

            task = _MiniMap()
            sched = _Sched(cast(BaseRouteTask, task), route)

            # Patrol teleports use the same setting as regular routes.
            patrol_store = PatrolStore(Path(tmp) / "patrol")
            plan = patrol_store.create("p", 100000, 1000001)
            plan = patrol_store.update(plan, points=(PatrolPoint(plan.origin[0] + 5, plan.origin[1]),))
            ptask = _MiniMap()
            psched = PatrolScheduler(ptask, plan)
            settings: dict[str, object] = {AUTO_WORLD_LEVEL_KEY: True}
            with patch.object(og, "global_config", SimpleNamespace(get_config=lambda _: settings), create=True):
                for value, expected in [
                    (None, "min"),
                    ("最低", "min"),
                    ("最高", "max"),
                    ("8 级", "min"),
                    *((f"{n} 级", n) for n in range(1, 8)),
                ]:
                    with self.subTest(value=value):
                        if value is not None:
                            settings["目标世界等级"] = value
                        sched.go_to_start(0)
                        psched._teleport_once(plan.subroutes[0])
                        self.assertEqual(task.seen[-1], (expected, True))
                        self.assertEqual(ptask.seen[-1], (expected, True))
                settings[AUTO_WORLD_LEVEL_KEY] = False
                sched.go_to_start(0)
                psched._teleport_once(plan.subroutes[0])
                self.assertIsNone(task.seen[-1])
                self.assertIsNone(ptask.seen[-1])

    def test_shiny_human_raises_world_level_and_pauses_queue_at_max(self):
        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        alert = ShinyAlert("found", frame, notification_frame=frame)
        task = Mock(tr=str)
        task.loop.return_value = range(1)
        scheduler = ShinyScheduler(task, Mock(points=[(1, 2)]))
        task.scheduler = scheduler
        scheduler.on_point = Mock(side_effect=[alert])
        scheduler_during_switch = []

        def set_max():
            scheduler_during_switch.append(task.scheduler)
            return 4

        task.set_max_world_level.side_effect = set_max

        with (
            patch("src.route.settings.auto_world_level_enabled", return_value=True),
            patch("src.super_queue.shiny_agent.encounter.configured", return_value=None),
        ):
            with self.assertRaises(ShinyAlert) as exc:
                scheduler.execute()
            self.assertIs(exc.exception, alert)
        # Scheduler was cleared during set_max_world_level so on_frame couldn't re-trigger ShinyAlert.
        self.assertEqual(scheduler_during_switch, [None])
        self.assertIs(task.scheduler, scheduler)
        task.set_max_world_level.assert_called_once_with()
        task.teleport_to.assert_called_once()  # Ended without resetting back to min level!

    def test_route_adjusts_once_before_handoff_and_skips_when_not_applicable(self):
        for enabled, level in ((True, 4), (True, None), (False, None)):
            with self.subTest(enabled=enabled, level=level):
                task = Mock(tr=str)
                task.loop.return_value = range(2)
                task.set_max_world_level.return_value = level
                scheduler = ShinyScheduler(task, Mock(points=[(1, 2)]))
                task.scheduler = scheduler
                alert = ShinyAlert("found", None, notification_frame=None, badges=(object(),))
                scheduler.on_point = Mock(side_effect=[alert, None])
                config = object()

                def handoff(host, cfg):
                    self.assertIs(host.scheduler, scheduler)
                    self.assertEqual(host.set_max_world_level.call_count, int(enabled))
                    return True

                with (
                    patch("src.route.settings.auto_world_level_enabled", return_value=enabled),
                    patch("src.super_queue.shiny_agent.encounter.configured", return_value=config),
                    patch("src.super_queue.shiny_agent.encounter.catch_shiny", side_effect=handoff) as catch,
                ):
                    scheduler.execute()
                catch.assert_called_once_with(task, config)
                self.assertEqual(task.set_max_world_level.call_count, int(enabled))

    def test_route_still_hands_off_if_adjustment_fails(self):
        task = Mock(tr=str)
        task.loop.return_value = range(2)
        task.set_max_world_level.side_effect = MapUnavailableError("in combat")
        scheduler = ShinyScheduler(task, Mock(points=[(1, 2)]))
        task.scheduler = scheduler
        alert = ShinyAlert("found", None, notification_frame=None)
        scheduler.on_point = Mock(side_effect=[alert])
        with (
            patch("src.route.settings.auto_world_level_enabled", return_value=True),
            patch("src.super_queue.shiny_agent.encounter.configured", return_value=object()),
            patch("src.super_queue.shiny_agent.encounter.catch_shiny", return_value=False) as catch,
            self.assertRaises(ShinyAlert) as raised,
        ):
            scheduler.execute()
        self.assertIs(raised.exception, alert)
        self.assertIs(task.scheduler, scheduler)
        task.log_warning.assert_called_once()
        task.teleport_to.assert_called_once()
        catch.assert_called_once()


if __name__ == "__main__":
    unittest.main()
