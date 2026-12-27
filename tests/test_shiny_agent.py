"""No model calls. Wire transcripts, executor frames and a local process tree."""

import base64
import json
import sys
import tempfile
import unittest
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import psutil
from ok import Box, TaskDisabledException
from PySide6.QtWidgets import QApplication

from src.core.base_mixin.runtime_mixin import FocusRecoveryFailed
from src.gui.agent_settings import AgentSettings
from src.image.shiny_detector import ShinyBadge
from src.interaction.key import require_input
from src.route.shiny_alert import ShinyAlert
from src.route.shiny_scheduler import ShinyScheduler
from src.super_queue.model import Member, Plan
from src.super_queue.shiny_agent.encounter import (
    STAR_LINK_INPUTS,
    Encounter,
    EncounterSkipped,
    View,
    catch_shiny,
    configured,
)
from src.super_queue.shiny_agent.process import HARNESS_LABELS, HARNESSES, AgentConfig, discover, launch
from src.super_queue.shiny_agent.protocol import Session, arguments
from src.super_queue.shiny_agent.python_tools import PythonTools
from src.super_queue.shiny_agent.skill import ICON_PATHS, SKILL

CFG = AgentConfig(True, "claude", sys.executable, "opus", "high")


def rpc(i, **result):
    return {"id": i, "result": result}


def decode(data):
    image = cv2.imdecode(np.frombuffer(base64.b64decode(data), np.uint8), cv2.IMREAD_UNCHANGED)
    assert image is not None
    return image


class AgentProtocols(unittest.TestCase):
    def test_discovery_does_not_start_turns(self):
        io = Mock()
        io.read.return_value = {
            "type": "control_response",
            "response": {
                "request_id": "init",
                "response": {"models": [{"value": "opus", "supportedEffortLevels": ["high"]}]},
            },
        }
        self.assertEqual(Session(io, CFG).initialize(probe=True), {"opus": ["high"]})
        self.assertEqual([c.args[0]["type"] for c in io.send.call_args_list], ["control_request"])
        io = Mock()
        io.read.side_effect = [
            rpc(1),
            rpc(2, data=[], nextCursor="p"),
            rpc(3, data=[{"model": "example", "supportedReasoningEfforts": [{"reasoningEffort": "low"}]}]),
        ]
        self.assertEqual(Session(io, replace(CFG, harness="codex")).initialize(probe=True), {"example": ["low"]})
        self.assertEqual(
            [c.args[0]["method"] for c in io.send.call_args_list],
            ["initialize", "initialized", "model/list", "model/list"],
        )
        config = replace(CFG, harness="agy")
        self.assertEqual(arguments(config, probe=True), ["acp", "--disable-telemetry"])
        io = Mock()
        io.read.side_effect = [
            rpc(1, agentCapabilities={}),
            rpc(
                2,
                sessionId="s",
                configOptions=[
                    {"id": "model", "options": [{"value": "opus"}], "currentValue": "opus"},
                    {"id": "thought_level", "category": "thought_level", "options": [{"value": "high"}]},
                ],
            ),
        ]
        self.assertEqual(Session(io, config).initialize(probe=True), {"opus": ["high"]})
        self.assertEqual(io.send.call_args.args[0]["params"]["mcpServers"], [])
        self.assertEqual(io.send.call_count, 2)

    def test_acp_grouped_models_and_variant_changes(self):
        for name, key in [
            ("opencode", "effort"),
            ("dsh", "reasoning_effort"),
            ("agy", "thought_level"),
            ("codebuddy", "thought_level"),
        ]:
            config = replace(CFG, harness=name)
            model = {
                "id": "model",
                "options": [{"group": "p", "options": [{"value": "a"}, {"value": "opus"}]}],
                "currentValue": "a",
            }
            effort = {"id": key, "category": key, "options": [{"value": "high"}]}
            io = Mock(server={"command": "test", "args": []})
            io.read.side_effect = [
                rpc(1, agentCapabilities={}),
                rpc(2, sessionId="s", configOptions=[model]),
                rpc(3, configOptions=[model, effort]),
                rpc(4, configOptions=[model, effort]),
                {
                    "method": "session/request_permission",
                    "id": 5,
                    "params": {
                        "sessionId": "s",
                        "toolCall": {"title": "promilia.run_code"},
                        "options": [{"kind": "allow_once", "optionId": "allow"}],
                    },
                },
                {
                    "method": "session/update",
                    "params": {
                        "sessionId": "s",
                        "update": {
                            "sessionUpdate": "agent_message_chunk",
                            "content": {"type": "text", "text": "reply"},
                        },
                    },
                },
                rpc(5, stopReason="end_turn"),
            ]
            s = Session(io, config)
            self.assertEqual(s.initialize(), {"a": None, "opus": ["high"]})
            self.assertEqual(
                [c.args[0]["params"].get("configId") for c in io.send.call_args_list], [None, None, "model", key]
            )
            self.assertEqual(s.prompt("observe", [("image/png", "picture")]), "reply")
            self.assertEqual(
                io.send.call_args_list[-2].args[0]["params"]["prompt"],
                [{"type": "text", "text": "observe"}, {"type": "image", "mimeType": "image/png", "data": "picture"}],
            )
            self.assertEqual(io.send.call_args.args[0]["result"]["outcome"]["optionId"], "allow")

    def test_codex_only_accepts_own_completed_turn(self):
        io = Mock()
        io.read.side_effect = [
            rpc(1, turn={"id": "t"}),
            {
                "method": "item/completed",
                "params": {"threadId": "a", "turnId": "t", "item": {"type": "agentMessage", "text": "ok"}},
            },
            {
                "method": "item/completed",
                "params": {"threadId": "b", "turnId": "t", "item": {"type": "agentMessage", "text": "bad"}},
            },
            {"method": "turn/completed", "params": {"threadId": "a", "turn": {"id": "t", "status": "completed"}}},
        ]
        session = Session(io, replace(CFG, harness="codex"))
        session.thread = "a"
        self.assertEqual(session.prompt("prompt", [("image/jpeg", "jpeg"), ("image/png", "png")]), "ok")
        params = io.send.call_args.args[0]["params"]
        self.assertEqual(params["effort"], "high")
        self.assertEqual(
            [x["url"] for x in params["input"][1:]], ["data:image/jpeg;base64,jpeg", "data:image/png;base64,png"]
        )

    def test_cleanup_includes_grandchildren_and_temp_files(self):
        code = "import subprocess,sys,time; child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(25)']); print(child.pid,flush=True); time.sleep(25)"
        with self.assertRaisesRegex(RuntimeError, "cancel"), launch(CFG, ["-c", code], deadline=monotonic() + 6) as io:
            child = psutil.Process(int(io.line()))
            (io.directory / "test.jpg").write_bytes(b"private")
            raise RuntimeError("cancel")
        self.assertIsNotNone(io.process.poll())
        self.assertFalse(io.directory.exists())
        child.wait(timeout=3)
        self.assertFalse(child.is_running())

    def test_watchdog_unblocks_a_hung_query(self):
        with (
            launch(CFG, ["-c", "import time; time.sleep(25)"], deadline=monotonic() + 0.35) as io,
            self.assertRaises(EOFError),
        ):
            io.read()
        self.assertIsNotNone(io.process.poll())

    def test_codebuddy_arguments_discovery_permissions_and_compact_chunks(self):
        config = replace(CFG, harness="codebuddy")
        expected_args = ["--acp", "--strict-mcp-config", "--no-session-persistence", "--permission-mode", "default"]
        self.assertEqual(arguments(config, probe=True), expected_args)
        self.assertEqual(arguments(config, probe=False), expected_args)

        with tempfile.TemporaryDirectory() as root:
            bin_dir = Path(root) / "npm"
            bin_dir.mkdir()
            shim = bin_dir / ("codebuddy.cmd" if sys.platform == "win32" else "codebuddy")
            shim.write_text("@echo off\n", encoding="utf8")
            shim.chmod(0o755)
            self.assertTrue(replace(config, path=str(shim)).command(expected_args))
            with (
                patch("src.super_queue.shiny_agent.process.Path.home", return_value=Path(root)),
                patch("src.super_queue.shiny_agent.process.os.get_exec_path", return_value=[str(bin_dir)]),
                patch.dict("os.environ", {"APPDATA": root, "LOCALAPPDATA": root, "PROGRAMFILES": root}, clear=False),
            ):
                self.assertEqual(discover("codebuddy"), str(shim))

        allowed_tools = [
            "mcp__promilia__play",
            "Read",
            "LS",
            "Write",
            "Edit",
            "MultiEdit",
            "Glob",
            "Grep",
            "WebFetch",
            "WebSearch",
            "Bash",
            "BashOutput",
            "KillShell",
            "PowerShell",
        ]
        denied_tools = ["AskUserQuestion", "ComputerUse"]
        io = Mock(server={"command": "test", "args": []})
        events = []
        for idx, tool_name in enumerate([*allowed_tools, *denied_tools], start=10):
            events.append(
                {
                    "method": "session/request_permission",
                    "id": idx,
                    "params": {
                        "sessionId": "s",
                        "toolCall": {"toolCallId": f"tc-{idx}", "_meta": {"codebuddy.ai/toolName": tool_name}},
                        "options": [
                            {"kind": "allow_always", "optionId": "allow_always"},
                            {"kind": "allow_once", "optionId": "allow"},
                            {"kind": "reject_once", "optionId": "reject"},
                        ],
                    },
                }
            )
        events.extend(
            [
                {
                    "method": "session/update",
                    "params": {
                        "sessionId": "s",
                        "update": {
                            "sessionUpdate": "agent_message_chunk",
                            "content": {"type": "text", "text": "<conversation_history_summary>"},
                            "_meta": {"codebuddy.ai/isCompactInternal": True},
                        },
                    },
                },
                {
                    "method": "session/update",
                    "params": {
                        "sessionId": "s",
                        "update": {
                            "sessionUpdate": "agent_message_chunk",
                            "content": {"type": "text", "text": "visible reply"},
                        },
                    },
                },
                rpc(1, stopReason="end_turn"),
            ]
        )
        io.read.side_effect = events
        session = Session(io, config)
        session.session = "s"
        self.assertEqual(session.prompt("go"), "visible reply")
        responses = {c.args[0]["id"]: c.args[0]["result"]["outcome"] for c in io.send.call_args_list[1:]}
        for idx, tool_name in enumerate([*allowed_tools, *denied_tools], start=10):
            if tool_name in allowed_tools:
                self.assertEqual(responses[idx], {"outcome": "selected", "optionId": "allow"}, tool_name)
            else:
                self.assertEqual(responses[idx], {"outcome": "cancelled"}, tool_name)


class AgentSettingsTests(unittest.TestCase):
    def test_settings_are_opt_in_and_discovery_is_explicit(self):
        app = QApplication.instance() or QApplication(["agent", "-platform", "offscreen"])
        with (
            tempfile.TemporaryDirectory() as root,
            patch("src.super_queue.shiny_agent.process.EXTERNAL_AGENT_FILE", Path(root) / "a.json"),
            patch("src.gui.agent_settings.catalog") as probe,
        ):
            widget = AgentSettings()
            self.addCleanup(widget.deleteLater)
            app.processEvents()
            self.assertFalse(widget.enabled.isChecked())
            self.assertEqual(
                [widget.harness.itemText(i) for i in range(widget.harness.count())],
                [
                    "Claude Code",
                    "Codex CLI",
                    "Antigravity CLI",
                    "DeepSeek Harness",
                    "OpenCode",
                    "CodeBuddy Code",
                ],
            )
            self.assertEqual(
                [widget.harness.itemData(i) for i in range(widget.harness.count())],
                list(HARNESSES),
            )
            self.assertEqual(tuple(HARNESS_LABELS), HARNESSES)

            widget.harness.setCurrentText("Antigravity CLI")
            self.assertEqual(widget._config().harness, "agy")
            widget.path.setText(sys.executable)
            probe.assert_not_called()
            widget._populate(widget._config(), {"a": ["low", "high"], "b": ["medium"]})
            widget.model.setCurrentText("b")
            self.assertEqual(widget.effort.currentData(), "")
            widget.effort.setCurrentText("medium")
            widget.enabled.setChecked(True)
            widget._save()
            self.assertEqual(AgentConfig.load(), AgentConfig(True, "agy", sys.executable, "b", "medium"))

            reloaded = AgentSettings()
            self.addCleanup(reloaded.deleteLater)
            app.processEvents()
            self.assertEqual(reloaded.harness.currentText(), "Antigravity CLI")
            self.assertEqual(reloaded.harness.currentData(), "agy")

            widget.harness.setCurrentText("DeepSeek Harness")
            widget._add_model('["provider", "model"]')
            self.assertEqual(widget.model.itemText(0), "provider / model")
            self.assertEqual(widget.model.itemData(0), '["provider", "model"]')

            with patch("src.gui.agent_settings.discover", return_value=r"C:\npm\codebuddy.cmd") as find:
                widget.harness.setCurrentText("CodeBuddy Code")
                find.assert_called_once_with("codebuddy")
            self.assertEqual(widget._config().harness, "codebuddy")
            self.assertEqual(widget.path.text(), r"C:\npm\codebuddy.cmd")

            widget.harness.setCurrentText("Claude Code")
            self.assertEqual(widget.model.count(), 0)
            widget.enabled.setChecked(False)
            widget._save()
            self.assertFalse(AgentConfig.load().enabled)

    def test_independent_member_selection_and_legacy_defaults(self):
        plan = Plan((Member("route", "a", options={"auto_catch": True}), Member("patrol", "a")))
        route, patrol = Plan.parse(json.loads(json.dumps(asdict(plan)))).members
        task = SimpleNamespace(queue_context=SimpleNamespace(member=patrol))
        with patch.object(AgentConfig, "load", return_value=CFG) as load:
            self.assertIsNone(configured(task, "patrol"))
            self.assertIsNone(configured(task, "route"))
            load.assert_not_called()
            task.queue_context.member = route
            self.assertEqual(configured(task, "route"), CFG)
            self.assertIsNone(configured(task, "patrol"))
            load.return_value = AgentConfig()
            self.assertIsNone(configured(task, "route"))


class ShinyControl(unittest.TestCase):
    def setUp(self):
        self.task = task = Mock(tr=str, paused=False, skip_id="", scheduler=object())
        self.workspace = Path(self.enterContext(tempfile.TemporaryDirectory())) / "agent"
        self.workspace.mkdir()
        self.enterContext(patch("src.super_queue.shiny_agent.encounter.SHINY_AGENT_DIR", self.workspace))
        task.queue_context.agent_control.return_value = nullcontext()
        task.find_one.return_value = None
        self.now = 0.0
        task.active_time.side_effect = lambda: self.now
        task.executor.paused = False
        task.queue_context.run.id = "run"
        task._can_drive.return_value = True
        task.is_loading_screen.return_value = False
        self.agent = Encounter(task)
        self.frame = np.full((540, 960, 3), 190, np.uint8)
        self.field = View(self.frame, (ShinyBadge(467, 186, 20, 20, 0.9, False),), False, False, None, 0)
        self.aim = replace(self.field, link=True, ring=SimpleNamespace(box=object(), color="green"))
        self.frames = []

        def loop(time_out, yield_frame=True, raise_if_time_out=True):
            start = self.now
            while self.now - start < time_out:
                self.now += 0.25
                yield (self.frames.pop(0) if self.frames else None) if yield_frame else None
            if raise_if_time_out:
                raise TimeoutError

        task.loop = loop

    def test_toggle_lost_delayed_and_already_done(self):
        self.frames = [None, self.field, None, *([self.field] * 9), self.aim, self.aim]
        self.agent._observe = Mock(side_effect=lambda f: f)
        self.assertIs(self.agent.act({"action": "aim"}), self.aim)
        self.assertEqual(self.task.send_key.call_count, 3)
        self.agent.act({"action": "aim"})
        self.assertEqual(self.task.send_key.call_count, 3)

    def test_mounted_aim_does_not_require_a_badge_or_dismount(self):
        mounted = replace(self.field, mounted=True, badges=())
        self.frames = [mounted, replace(mounted, link=True)]
        with patch.object(self.agent, "_observe", side_effect=lambda frame: frame):
            self.assertTrue(self.agent.play("aim")["mounted"])
        self.task.send_key.assert_called_once_with("g", down_time=0.07)
        self.task._riding.return_value = True
        self.task.find_one.return_value = True
        with (
            patch.object(self.agent, "_ring", return_value=None),
            patch("src.super_queue.shiny_agent.encounter.special_kibo_badges", return_value=[]),
        ):
            self.assertTrue(self.agent._observe(self.frame).mounted)

    def test_source_lost_or_unknown_never_operates(self):
        self.agent._observe = Mock(return_value=None)
        for action in ("aim", "land"):
            self.frames = [self.frame, None]
            with self.assertRaises(TimeoutError):
                self.agent.act({"action": action})
        self.task.send_key.assert_not_called()

    def test_old_target_and_invalid_actions(self):
        self.agent._ring = Mock(return_value=None)
        self.task.find_one.side_effect = [False, True]
        self.frames = [self.frame, self.frame]
        self.agent.play("throw")
        self.agent.play("throw")
        self.assertEqual(self.agent._ring.call_count, 1)
        self.task.click.assert_not_called()
        self.agent._fresh = Mock(return_value=self.field)
        for bad in [
            {"action": "move", "keys": ["alt", "f4"], "ms": 100},
            {"action": "turn", "dx": 1234, "dy": 0},
            {"action": "success"},
        ]:
            with self.assertRaises(ValueError):
                self.agent.act(bad)
        self.task._route_turn.assert_not_called()

    def test_face_retries_only_remaining_angle_and_stops_when_pin_disappears(self):
        pin = ShinyBadge(94, 56, 12.5, 13.5, 0.9, True)
        view = replace(self.field, badges=(pin,))
        bearing = view.description()["map"][0]["bearing"]
        aligned = replace(view, camera=bearing)
        self.agent._observe = Mock(side_effect=lambda frame: frame)
        self.frames = [view, None, view, None, replace(view, camera=bearing - 12), None, aligned, self.field]
        self.assertIs(self.agent._face(bearing), aligned)
        self.assertEqual(self.task._route_turn.call_count, 3)
        self.assertAlmostEqual(self.task._route_turn.call_args.args[0], 120, delta=5)
        self.assertIs(self.agent._face(bearing), self.field)
        self.assertEqual(self.task._route_turn.call_count, 3)

    def test_cancel_releases_held_movement(self):
        self.agent._fresh = Mock(return_value=self.field)
        self.frames = [self.frame]
        self.task.is_loading_screen.side_effect = TaskDisabledException()
        device = self.task.executor.interaction
        device.hold_route_key = None
        with self.assertRaises(TaskDisabledException):
            self.agent.act({"action": "move", "keys": ["w"], "ms": 800})
        device.send_key_up.assert_called_once()

    def test_agent_alone_decides_and_can_report_visual_evidence_without_name_or_frame(self):
        self.task.ocr.side_effect = AssertionError("Must not recheck the report")
        report = "新获得的奇波有一圈金边和一个额外彩色天赋。"
        self.agent._call({"tool": "report_capture", "report": report})
        self.assertEqual(self.agent.report, report)
        self.assertIsNone(self.agent.notification_frame)
        self.task.ocr.assert_not_called()
        self.task.send_key.assert_not_called()

    def test_skill_lists_localized_prefixes_and_badges(self):
        labels = json.loads(Path("assets/lang/kibo_hut.json").read_bytes())
        for locale in ("zh_CN", "zh_TW", "ja_JP", "en_US", "ko_KR"):
            words = []
            for key in ("star_color", "shiny", "flash"):
                entry = labels[key][locale]
                words.append((entry.get("string") or entry["pattern"]).split("|")[0])
            self.assertIn(" | ".join(words), SKILL)
        for hint in (
            "只准星结，严禁战斗",
            "金边",
            "额外的特殊彩色天赋",
            "report_capture",
            "30 分钟",
            "严禁换卡",
            "turn_to",
            "aim_at",
            "capture_notice",
            "左侧",
        ):
            self.assertIn(hint, SKILL)

    def test_screenshot_preserves_detail_aspect_ratio_and_does_not_require_ocr(self):
        for h, w, expected in [(1080, 1920, (1080, 1920)), (1440, 3200, (864, 1920)), (768, 1024, (768, 1024))]:
            frame = np.full((h, w, 3), 200, np.uint8)
            self.frames = [None, frame]
            self.agent._observe = Mock(return_value=None)
            result = self.agent._call({"tool": "screenshot"})
            state = json.loads(result["text"])["now"]
            self.assertEqual(state["frame_size"], [w, h])
            self.assertEqual(state["image_size"], list(reversed(expected)))
            mime, data = result["images"][0]
            self.assertEqual(mime, "image/jpeg")
            image = decode(data)
            self.assertEqual(image.shape[:2], expected)
            self.assertEqual(image.min(), 0)
            self.assertEqual(frame.min(), 200)
        self.task.ocr.assert_not_called()

    def test_star_link_rejects_combat_and_unverified_left_clicks_until_control_returns(self):
        from threading import RLock

        from src.combat.combat import Combat
        from src.core.base_mixin.framework_override_mixin import FrameworkOverrideMixin
        from src.interaction.child_session import GameChildSessionInteraction
        from src.interaction.cloud_game import CloudInteraction
        from src.interaction.game_interaction import GameInteraction

        desktop = GameInteraction.__new__(GameInteraction)
        desktop.input_lock = RLock()
        cloud = CloudInteraction(Mock(), None)
        child = GameChildSessionInteraction.__new__(GameChildSessionInteraction)
        child.input_lock = RLock()

        def attempt(agent, config):
            for device in (desktop, cloud, child):
                for button in ("left", "middle", "right"):
                    with self.assertRaises(PermissionError):
                        device.click(key=button)
                for key in ("e", "1", "5"):
                    with self.assertRaises(PermissionError):
                        device.send_key_down(key)
                with self.assertRaises(PermissionError):
                    device.scroll(0, 0, 1)
            with self.assertRaises(PermissionError):
                FrameworkOverrideMixin.scroll(self.task, 0, 0, -1)
            with self.assertRaises(PermissionError):
                Combat.combat_once(Mock())
            with self.assertRaises(PermissionError):
                Combat.acquire_target(Mock())
            for allowed in ("w", "g", "t", "space", "esc"):
                require_input(allowed)
            self.frames = [self.frame]
            self.task.find_one.return_value = True
            self.task.click.side_effect = lambda *a, **kw: require_input("mouse:left")
            agent._ring = Mock(return_value=self.aim.ring)
            self.assertTrue(agent.play("throw")["input_sent"])
            with self.assertRaises(PermissionError):
                require_input("mouse:left")
            raise TaskDisabledException()

        with patch.object(Encounter, "run", attempt), self.assertRaises(TaskDisabledException):
            catch_shiny(self.task, CFG)
        require_input("mouse:left")
        require_input("combat")
        require_input("scroll")

    def test_keep_screenshot_is_optional_and_does_not_end_session(self):
        self.agent._observe = Mock(return_value=self.field)
        self.frames = [None, self.frame]
        self.agent._call({"tool": "screenshot", "keep": True})
        self.assertIsNotNone(self.agent.notification_frame)
        self.assertIsNot(self.agent.notification_frame, self.frame)
        self.assertFalse(self.agent.report)
        self.assertEqual(self.frame.min(), 190)

    def test_throw_does_not_decide_the_outcome_or_limit_attempts(self):
        self.task.find_one.return_value = True
        self.agent._ring = Mock(return_value=self.aim.ring)
        self.frames = [self.frame] * 3
        for _ in range(3):
            self.assertEqual(self.agent.play("throw"), {"input_sent": True})
        self.assertEqual(self.task.click.call_count, 3)
        self.assertFalse(self.agent.report)
        self.task.ocr.assert_not_called()

    def test_burst_rechecks_every_ring_and_stops_on_leaving_star_link(self):
        def ring(color, x):
            frame = np.full((1080, 1920, 3), 30, np.uint8)
            cv2.ellipse(frame, (x, 542), (52, 52), 0, -60, 60, color, 5)
            return frame

        green = ring((0, 255, 0), 962)
        yellow = ring((0, 255, 255), 954)
        red = ring((0, 0, 255), 958)
        self.task.box_of_screen.return_value = Box(907, 478, 123, 128)
        self.task.resolution_scale.return_value = 1.0
        self.task.find_one.side_effect = [True, True, True, True, False]
        self.task.click.side_effect = [True, False, True]
        self.frames = [green, None, np.zeros_like(green), yellow, red, green, green]
        self.assertEqual(self.agent.play("burst", ms=3000), {"inputs_sent": 2})
        self.assertEqual(len(self.frames), 1)
        self.assertEqual(self.task.click.call_count, 3)
        for call in self.task.click.call_args_list:
            self.assertEqual(call.args, ())
            self.assertEqual(call.kwargs, {"down_time": 0.01, "after_sleep": 0})
        self.task.ocr.assert_not_called()
        self.task._riding.assert_not_called()
        self.assertFalse(self.agent.report)

    def test_pixel_dimensions_and_limits(self):
        frame = np.empty((2160, 3840, 3), np.uint8)
        for x, y, size in [(1440, 540, None), (720, 270, [960, 540]), (2880, 1080, [3840, 2160])]:
            self.assertEqual(self.agent._pixel_position(frame, x, y, size), (720, 270))
        for x, y, size in [(1920, 0, None), (-1, 0, None), (0, True, None), (0, 0, [300, 300]), (0, 0, [0, 0])]:
            with self.assertRaises(ValueError):
                self.agent._pixel_position(frame, x, y, size)
        for duration in (0, 3001, False):
            with self.assertRaises(ValueError):
                self.agent.play("aim_at", x=480, y=270, burst_ms=duration)

    def test_turn_to_rechecks_lost_and_delayed_turns_then_only_corrects_residual(self):
        def at(x):
            f = self.frame.copy()
            f[252:289, x - 18 : x + 19] = np.random.default_rng(7).integers(0, 256, (37, 37, 3), dtype=np.uint8)
            return f

        self.frames = [None, at(600), at(600), at(600), at(600), at(600), at(505), at(505), at(480)]
        result = self.agent.play("turn_to", x=600, y=270)
        self.assertEqual(result, {"status": "aligned", "turns": 3})
        self.assertEqual([c.args for c in self.task._route_turn.call_args_list], [(192, 0), (192, 0), (192, 0)])
        self.task._route_turn.reset_mock()
        self.frames = [at(600), None, at(505), at(480)]
        self.assertEqual(self.agent.play("turn_to", x=600, y=270)["status"], "aligned")
        self.assertEqual([c.args for c in self.task._route_turn.call_args_list], [(192, 0), (40, 0)])
        self.task.click.assert_not_called()

    def test_aim_at_throws_on_first_new_ring_even_when_reticle_hides_the_patch(self):
        self.task.find_one.return_value = True
        acquired = self.frame.copy()
        self.agent._ring = Mock(side_effect=lambda f: self.aim.ring if f is acquired else None)
        self.frames = [self.frame, None, acquired, self.frame]
        self.assertEqual(
            self.agent.play("aim_at", x=580, y=220, burst_ms=100), {"status": "fired", "turns": 1, "inputs_sent": 1}
        )
        self.task._route_turn.assert_called_once_with(320, -90)
        self.task.click.assert_called_once_with(down_time=0.01, after_sleep=0)
        self.assertFalse(self.agent.report)

    def test_aim_at_center_waits_for_valid_ring_without_turning_or_blind_clicks(self):
        self.task.find_one.return_value = True
        self.agent._ring = Mock(return_value=None)
        self.frames = [self.frame] * 4
        self.assertEqual(
            self.agent.play("aim_at", x=480, y=270, ms=500), {"status": "no_ring", "turns": 0, "inputs_sent": 0}
        )
        self.task._route_turn.assert_not_called()
        self.task.click.assert_not_called()
        self.frames = [self.frame]
        self.agent._ring.return_value = self.aim.ring
        self.task.executor.exit_event.is_set.return_value = True
        with self.assertRaises(TaskDisabledException):
            self.agent.play("aim_at", x=480, y=270)
        self.task.click.assert_not_called()

    def test_aim_at_stops_when_loading_or_frame_size_changes_during_a_turn(self):
        self.task.find_one.return_value = True
        self.agent._ring = Mock(return_value=None)
        for next_frame in (self.frame, self.frame[::2, ::2]):
            self.frames = [self.frame, next_frame]
            self.task.is_loading_screen.side_effect = [False, next_frame is self.frame]
            result = self.agent.play("aim_at", x=580, y=270)
            self.assertEqual(result, {"status": "source_changed", "turns": 1, "inputs_sent": 0})
        self.task.click.assert_not_called()

    def test_pixel_actions_do_not_fire_at_old_ring_unknown_frame_or_changed_source(self):
        self.agent._ring = Mock(return_value=self.aim.ring)
        self.task.find_one.return_value = True
        self.frames = [self.frame] * 5
        self.assertEqual(self.agent.play("aim_at", x=700, y=250)["status"], "target_lost")
        self.task.find_one.side_effect = [True, False]
        self.frames = [self.frame] * 2
        self.assertEqual(self.agent.play("aim_at", x=700, y=250)["status"], "source_changed")
        self.task.find_one.side_effect = None
        self.task._route_turn.reset_mock()
        self.agent._render(self.frame, self.field, attach=False)
        self.frames = [self.frame]
        self.assertEqual(self.agent.play("aim_at", x=480, y=270)["status"], "source_changed")
        self.task.find_one.return_value = False
        self.frames = [self.frame]
        with self.assertRaises(ValueError):
            self.agent.play("aim_at", x=480, y=270)
        self.task._map_hud.return_value = False
        self.frames = [self.frame]
        with patch("src.super_queue.shiny_agent.encounter.party_and_minimap_visible", return_value=False):
            self.assertEqual(self.agent.play("turn_to", x=720, y=270)["status"], "source_changed")
        self.frames = [None] * 10
        self.assertEqual(self.agent.play("turn_to", x=720, y=270)["status"], "unconfirmed")
        self.task._route_turn.assert_not_called()
        self.task.click.assert_not_called()

    def test_capture_notice_is_a_per_frame_hint_only(self):
        f = self.frame
        f[:] = 45
        f[336:348, 20:125] = 220  # Card refund or item toast.
        self.assertFalse(self.field.description()["capture_notice"])
        f[270:307, :210] = 235
        f[284:294, 120:180:3] = 20
        self.assertFalse(self.field.description()["capture_notice"])
        for y in (315, 330):
            f[y : y + 6, 20:72] = 230
            f[y : y + 6, 107:149] = 230
        f[352:358, 32:75] = 213
        self.assertTrue(self.field.description()["capture_notice"])
        self.assertTrue(replace(self.field, frame=cv2.resize(f, (1920, 1080))).description()["capture_notice"])
        self.assertFalse(self.aim.description()["capture_notice"])
        self.assertFalse(self.agent.report)
        self.task.click.assert_not_called()

    def test_burst_timeout_and_cancellation(self):
        self.task.find_one.return_value = True
        self.agent._ring = Mock(return_value=self.aim.ring)
        self.frames = [self.frame] * 6
        self.assertEqual(self.agent.play("burst", ms=500), {"inputs_sent": 2})
        self.task.executor.exit_event.is_set.return_value = True
        with self.assertRaises(TaskDisabledException):
            self.agent.play("burst")
        self.assertEqual(self.task.click.call_count, 2)

    def test_python_namespace_can_use_project_registered_task_and_external_file(self):
        self.task.executor.get_all_tasks.return_value = [self.task]
        tools = PythonTools(self.agent, self.workspace)
        self.addCleanup(tools.close)
        result = tools.run_code(
            "from src.image.kibo_hunt import special_kibo_badges\nx = 40\nprint(task is self)\nget_task(next(iter(list_tasks()))) is self"
        )
        self.assertEqual(result, "True\nTrue")
        external = self.workspace.parent / "external.py"
        external.write_text(
            "import sys\nif __name__ == '__main__' and sys.argv == [__file__]:\n    (workspace/'memory.txt').write_text('ok')\nx+2",
            encoding="utf8",
        )
        self.assertEqual(tools.run_file(str(external)), "42")
        self.assertEqual((self.workspace / "memory.txt").read_text(), "ok")
        self.assertIn("SystemExit", tools.run_code("raise SystemExit()"))
        self.assertEqual(tools.run_code("x+3"), "43")
        self.assertEqual(self.task.executor.interaction.release_inputs.call_count, 4)
        self.task.executor.submit.assert_not_called()

    def test_script_timeout_and_cancellation_restore_interpreter_and_release(self):
        tools = PythonTools(self.agent, self.workspace)
        self.addCleanup(tools.close)
        trace, argv, path = sys.gettrace(), sys.argv, list(sys.path)
        with patch("src.super_queue.shiny_agent.encounter.monotonic", return_value=self.agent.deadline):
            self.assertIn("TimeoutError", tools.run_code("for i in range(3): pass"))
        self.task.executor.paused = True
        self.assertIn("Encounter interrupted", tools.run_code("print('no')"))
        self.task.executor.exit_event.is_set.return_value = True
        with self.assertRaises(TaskDisabledException):
            tools.run_code("print('no')")
        self.assertIs(sys.gettrace(), trace)
        self.assertIs(sys.argv, argv)
        self.assertEqual(sys.path, path)
        self.assertEqual(self.task.executor.interaction.release_inputs.call_count, 3)

    def test_mcp_stdio_executes_python_on_owner_thread_and_returns_images(self):
        import threading
        from concurrent.futures import ThreadPoolExecutor

        from src.super_queue.shiny_agent import mcp_server

        calls = self.workspace / "calls"
        calls.mkdir()
        self.agent.python = PythonTools(self.agent, self.workspace)
        self.frames = [self.frame]
        self.agent._observe = Mock(return_value=self.field)
        self.addCleanup(self.agent.python.close)
        with (
            launch(CFG, ["-I", str(Path(mcp_server.__file__).resolve()), str(calls)], deadline=monotonic() + 15) as io,
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            io.directory = self.workspace

            def send(i, method, params):
                io.send({"jsonrpc": "2.0", "id": i, "method": method, "params": params})
                return io.read()["result"]

            send(
                1,
                "initialize",
                {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}},
            )
            io.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
            state = self.agent._request(
                pool,
                io,
                send,
                2,
                "tools/call",
                {"name": "run_code", "arguments": {"source": "import threading\nthreading.get_ident()"}},
            )
            self.assertEqual(state["content"][0]["text"], str(threading.get_ident()))
            result = self.agent._request(pool, io, send, 3, "tools/call", {"name": "screenshot", "arguments": {}})
            self.assertEqual(result["content"][1]["type"], "image")
            result = self.agent._request(
                pool,
                io,
                send,
                4,
                "tools/call",
                {
                    "name": "run_code",
                    "arguments": {"source": "import numpy as np\nshow_image(np.zeros((20, 30), np.uint8))"},
                },
            )
            self.assertEqual(result["content"][1]["mimeType"], "image/png")
            self.assertEqual(decode(result["content"][1]["data"]).shape, (341, 512))
            self.assertFalse(self.agent.preview)
            icons = self.agent._request(pool, io, send, 5, "tools/call", {"name": "reference_icons", "arguments": {}})
            self.assertEqual(list(ICON_PATHS), ["星彩", "闪光", "异色"])
            originals = self.agent._request(
                pool, io, send, 6, "tools/call", {"name": "reference_icons", "arguments": {"original": True}}
            )
            for item in icons["content"][1:]:
                self.assertEqual(item["mimeType"], "image/png")
                preview = decode(item["data"])
                self.assertEqual(preview.shape, (384, 384, 3))
                self.assertGreater(preview.max(), 240)
                self.assertTrue(np.all(preview[:30] == preview[0, 0]))
            for item, path in zip(originals["content"][1:], ICON_PATHS.values(), strict=True):
                self.assertEqual(item["mimeType"], "image/png")
                self.assertEqual(base64.b64decode(item["data"]), path.read_bytes())
                image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
                assert image is not None
                self.assertEqual(image.shape[2], 4)
                self.assertGreaterEqual(min(image.shape[:2]), 42)

            for i, action, status in [(7, "turn_to", "aligned"), (8, "aim_at", "fired")]:
                self.frames = [self.frame] * 4
                if action == "aim_at":
                    self.task.find_one.return_value = True
                    self.agent._observe.return_value = self.aim
                    self.agent._ring = Mock(return_value=self.aim.ring)
                    self.agent.play("look", ms=0)
                result = self.agent._request(
                    pool,
                    io,
                    send,
                    i,
                    "tools/call",
                    {
                        "name": "play",
                        "arguments": {"action": action, "x": 480, "y": 270, "image_size": [960, 540], "burst_ms": 50},
                    },
                )
                self.assertEqual(json.loads(result["content"][0]["text"])["result"]["status"], status)
                self.assertEqual(result["content"][1]["type"], "image")

    def test_report_terminates_a_live_cli_without_waiting_for_another_model_turn(self):
        # Stand in for Claude. Report a catch, then deliberately never finish the turn.
        script = """
import json, sys, runpy, os
from pathlib import Path
assert json.loads(sys.stdin.buffer.readline())['type'] == 'control_request'
print(json.dumps({'type':'control_response','response':{'request_id':'init','response':{'models':[]}}}),flush=True)
assert json.loads(sys.stdin.buffer.readline())['type'] == 'user'
agent = json.loads(Path('mcp.json').read_bytes())['mcpServers']['promilia']
Path(sys.argv[1]).write_text(json.dumps([os.getpid(),str(Path.cwd())]))
_, path, folder = agent['args']
runpy.run_path(path)['request'](Path(folder), 'report_capture', report='golden outline')
"""
        info = self.workspace / "session.json"
        with (
            patch("src.super_queue.shiny_agent.encounter.arguments", return_value=["-c", script, str(info)]),
            patch("src.super_queue.shiny_agent.encounter.ENCOUNTER_SECONDS", 8),
        ):
            self.assertTrue(catch_shiny(self.task, CFG))
        pid, directory = json.loads(info.read_bytes())
        self.assertFalse(psutil.pid_exists(pid))
        self.assertFalse(Path(directory).exists())
        self.task.executor.interaction.release_inputs.assert_called_once()
        self.assertIn("golden outline", self.task.log_info.call_args.args[0])

    def test_same_session_trusts_report_and_notifies_once_without_ocr(self):
        io = Mock(directory=self.workspace)
        original = self.task.scheduler
        with (
            patch("src.super_queue.shiny_agent.encounter.launch", return_value=nullcontext(io)),
            patch("src.super_queue.shiny_agent.encounter.Session") as cls,
        ):
            cls.return_value.prompt.side_effect = [
                '{"tool":"run_code","source":"x=42"}',
                '{"tool":"report_capture","report":"星彩水灵仔，捕获界面有特殊标识"}',
            ]
            self.assertTrue(catch_shiny(self.task, CFG))
            self.assertEqual(cls.return_value.prompt.call_count, 2)
        self.task.ocr.assert_not_called()
        self.task.queue_context.progress.assert_called_once()
        self.assertIs(self.task.scheduler, original)
        self.assertEqual(sum(c.kwargs.get("notify", False) for c in self.task.log_info.call_args_list), 1)
        self.assertIn("星彩水灵仔", self.task.log_info.call_args.args[0])
        self.assertTrue((self.workspace / "memory").is_dir())

    def test_tools_do_not_extend_absolute_deadline_or_reset_stall(self):
        io = Mock(directory=self.workspace)
        with (
            patch("src.super_queue.shiny_agent.encounter.monotonic", return_value=100) as clock,
            patch("src.super_queue.shiny_agent.encounter.launch", return_value=nullcontext(io)) as start,
            patch("src.super_queue.shiny_agent.encounter.Session") as cls,
        ):

            def reply(*args):
                clock.return_value += 600
                return '{"tool":"run_code","source":"remaining_seconds()"}'

            cls.return_value.prompt.side_effect = reply
            self.assertFalse(catch_shiny(self.task, CFG))
            self.assertEqual(start.call_args.kwargs["deadline"], 1900)
            self.assertEqual(cls.return_value.prompt.call_count, 3)
            self.task.queue_context.progress.assert_not_called()

    def test_python_call_can_run_past_previous_watchdog(self):
        tools = PythonTools(self.agent, self.workspace)
        self.addCleanup(tools.close)
        with patch("src.super_queue.shiny_agent.encounter.monotonic", return_value=self.agent.deadline - 1800) as clock:

            def advance():
                clock.return_value += 300

            self.task.advance = advance
            self.assertEqual(tools.run_code("task.advance()\nremaining_seconds()"), "1500.0")
            self.agent.check()

    def test_malformed_reply_and_interruption_restore_scheduler(self):
        original = self.task.scheduler
        for reply in ["not-json", '{"success":true}', '{"action":"abort"}', '{"tool":"unknown"}']:
            with (
                patch(
                    "src.super_queue.shiny_agent.encounter.launch",
                    return_value=nullcontext(Mock(directory=self.workspace)),
                ),
                patch("src.super_queue.shiny_agent.encounter.Session") as cls,
            ):
                cls.return_value.prompt.return_value = reply
                self.assertFalse(catch_shiny(self.task, CFG))
                self.assertIs(self.task.scheduler, original)
        self.task.click.assert_not_called()
        with (
            patch.object(Encounter, "run", side_effect=TaskDisabledException()),
            self.assertRaises(TaskDisabledException),
        ):
            catch_shiny(self.task, CFG)
        self.assertIs(self.task.scheduler, original)

    def test_route_only_restarts_on_agent_success(self):
        route = Mock(points=[(1, 2)])
        alert = ShinyAlert("manual", self.frame, notification_frame=self.frame)
        for result in [False, True]:
            task = Mock(tr=str)
            task.loop.return_value = range(2)
            scheduler = ShinyScheduler(task, route)
            scheduler.on_point = Mock(side_effect=[alert, None])
            with (
                patch("src.super_queue.shiny_agent.encounter.configured", return_value=CFG),
                patch("src.super_queue.shiny_agent.encounter.catch_shiny", return_value=result),
            ):
                if result:
                    scheduler.execute()
                else:
                    with self.assertRaises(ShinyAlert) as error:
                        scheduler.execute()
                    self.assertIs(error.exception, alert)
            self.assertEqual(task.teleport_to.call_count, 1 + result)

    def test_star_link_observe_hides_minimap_camera_and_badges(self):
        self.task.find_one.return_value = True
        self.task._riding.return_value = None
        map_badge = ShinyBadge(94, 56, 12, 13, 0.9, True)
        field_badge = ShinyBadge(467, 186, 20, 20, 0.9, False)
        with (
            patch.object(self.agent, "_ring", return_value=None),
            patch("src.super_queue.shiny_agent.encounter.special_kibo_badges", return_value=[map_badge, field_badge]),
            patch("src.super_queue.shiny_agent.encounter.minimap_heading", return_value=123.0) as heading,
        ):
            view = self.agent._observe(self.frame)
        assert view is not None
        self.assertIsNone(view.camera)
        self.assertEqual(view.badges, (field_badge,))
        heading.assert_not_called()

    def test_land_and_mount_exit_star_link_before_checking_lingering_mount_hints(self):
        # On foot in Star Link, lingering altitude hints can make mounted=True or None.
        # Both land and mount must exit Star Link first so the authoritative field HUD is checked.
        lingering_aim = replace(self.field, link=True, mounted=True)
        self.frames = [lingering_aim, self.field]
        with patch.object(self.agent, "_observe", side_effect=lambda frame: frame):
            res = self.agent.play("land")
            self.assertFalse(res["link"])
            self.assertFalse(res["mounted"])
        self.assertEqual([c.args[0] for c in self.task.send_key.call_args_list], ["g"])
        self.task.send_key.reset_mock()
        mounted = replace(self.field, link=False, mounted=True)
        self.frames = [lingering_aim, self.field, mounted]
        with patch.object(self.agent, "_observe", side_effect=lambda frame: frame):
            self.assertTrue(self.agent.play("mount")["mounted"])
        self.assertEqual([c.args[0] for c in self.task.send_key.call_args_list], ["g", "t"])

    def test_move_allows_shift_and_longer_duration_and_turn_defaults_dy(self):
        self.agent._fresh = Mock(return_value=self.field)
        self.task._map_hud.return_value = True
        self.frames = [self.frame] * 12
        device = self.task.executor.interaction
        device.hold_route_key = None
        self.agent.play("turn", dx=120)
        self.task._route_turn.assert_called_once_with(120, 0)
        self.agent.play("move", keys=["w", "shift"], ms=2500)
        pressed = [c.args[0] for c in device.send_key_down.call_args_list]
        self.assertIn("w", pressed)
        self.assertIn("shift", pressed)

    def test_look_and_dismiss_handle_non_field_popups_safely(self):
        # look works on non-field screens without timing out.
        self.frames = [self.frame, self.frame, self.frame]
        self.agent._observe = Mock(return_value=None)
        res = self.agent._call({"tool": "play", "action": "look", "ms": 200})
        self.assertFalse(res.get("is_error"))
        self.assertFalse(json.loads(res["text"])["now"]["field_hud"])
        self.assertEqual(len(res["images"]), 1)

        # dismiss never clicks when already on field HUD.
        self.frames = [self.frame]
        self.agent._observe = Mock(return_value=self.field)
        self.agent.play("dismiss")
        self.task.click.assert_not_called()
        self.task.send_key.assert_not_called()

        # dismiss uses panel_exit / esc / safe_box fallback only on verified non-field screens.
        self.frames = [self.frame] * 9
        self.agent._observe = Mock(side_effect=[None, None, None, None, None, self.field, self.field])
        self.task.queue_context.panel_exit = Mock(return_value=None)
        self.task.safe_box = Box(900, 940, 80, 40)
        with patch("src.super_queue.shiny_agent.encounter.bond_level_up_visible", return_value=False):
            from src.interaction.key import restrict_inputs

            self.task.click.side_effect = lambda *a, **kw: require_input("mouse:left")
            with restrict_inputs(STAR_LINK_INPUTS):
                self.agent.play("dismiss")
                with self.assertRaises(PermissionError):
                    require_input("mouse:left")
        self.task.send_key.assert_called_once_with("esc", down_time=0.07)
        self.task.click.assert_called_once_with(self.task.safe_box)

    def test_face_skips_camera_flicker_before_turning(self):
        pin = ShinyBadge(94, 56, 12.5, 13.5, 0.9, True)
        view = replace(self.field, badges=(pin,))
        bearing = view.description()["map"][0]["bearing"]
        aligned = replace(view, camera=bearing)
        self.agent._observe = Mock(side_effect=lambda frame: frame)
        self.frames = [replace(view, camera=None), replace(view, camera=bearing - 15), None, aligned]
        self.assertIs(self.agent._face(bearing), aligned)
        self.assertEqual(self.task._route_turn.call_count, 1)

    def test_show_image_keeps_multiple_crops_and_play_error_returns_is_error_with_image(self):
        self.agent.python = PythonTools(self.agent, self.workspace)
        self.addCleanup(self.agent.python.close)
        res = self.agent._call(
            {
                "tool": "run_code",
                "source": (
                    "import numpy as np\nfor i in range(5):\n    show_image(np.full((12, 16), i * 40, np.uint8))\n"
                ),
            }
        )
        self.assertEqual(len(res["images"]), 4)
        self.assertEqual(self.agent.previews, [])
        self.frames = [self.frame, self.frame]
        self.agent._observe = Mock(return_value=self.field)
        err = self.agent._call({"tool": "play", "action": "move", "keys": ["alt"], "ms": 100})
        self.assertTrue(err["is_error"])
        self.assertIn("Invalid movement", err["text"])
        self.assertEqual(len(err["images"]), 1)

    def test_serve_executes_requests_in_fifo_order(self):
        calls = self.workspace / "calls"
        calls.mkdir()
        order = []
        self.agent._call = Mock(side_effect=lambda req: (order.append(req["id"]), {"text": "ok"})[1])
        (calls / "00000000000000000002-aaa.request").write_text('{"tool":"get_skill","id":2}', encoding="utf8")
        (calls / "00000000000000000001-zzz.request").write_text('{"tool":"get_skill","id":1}', encoding="utf8")
        self.agent._serve(SimpleNamespace(directory=self.workspace))
        self.assertEqual(order, [1, 2])

    def test_skip_and_focus_failure_propagate_and_skip_route_without_shiny_alert(self):
        self.task.skip_id = self.task.queue_context.run.id
        with self.assertRaises(EncounterSkipped):
            catch_shiny(self.task, CFG)
        self.task.skip_id = ""
        self.task.queue_context.check_target.side_effect = FocusRecoveryFailed("window changed")
        with self.assertRaises(FocusRecoveryFailed):
            catch_shiny(self.task, CFG)

        route = Mock(points=[(1, 2)])
        alert = ShinyAlert("manual", self.frame, notification_frame=self.frame)
        task = Mock(tr=str)
        task.loop.return_value = range(2)
        scheduler = ShinyScheduler(task, route)
        scheduler.on_point = Mock(side_effect=[alert])
        with (
            patch("src.super_queue.shiny_agent.encounter.configured", return_value=CFG),
            patch("src.super_queue.shiny_agent.encounter.catch_shiny", side_effect=EncounterSkipped("Member skipped")),
        ):
            scheduler.execute()
        self.assertEqual(task.teleport_to.call_count, 1)

    def test_stderr_capture_and_cloud_recenter_and_progress_reset(self):
        from cloud.route_recovery import ShinyProgress
        from src.interaction.cloud_game import CloudInteraction
        from src.interaction.key import restrict_inputs

        with launch(
            CFG, ["-c", "import sys; sys.stderr.write('boom_err\\n'); sys.stderr.flush()"], deadline=monotonic() + 5
        ) as io:
            io.process.wait(timeout=3)
            self.assertIn("boom_err", io.stderr_tail())

        session = Mock(hwnd=1)
        session.connected.return_value = True
        session.call.return_value = True
        cloud = CloudInteraction(SimpleNamespace(session=session, connected=session.connected), SimpleNamespace(hwnd=1))
        with restrict_inputs(STAR_LINK_INPUTS), patch("src.interaction.cloud_game.time.sleep"):
            with self.assertRaises(PermissionError):
                cloud.send_key_down("alt")
            cloud._recenter_camera()

        now = 0.0
        task = Mock()
        task.active_time.side_effect = lambda: now
        scheduler = Mock()
        scheduler._handle_shiny.return_value = True
        progress = ShinyProgress(task, scheduler)
        progress.attach()
        now = 400.0
        self.assertTrue(scheduler._handle_shiny(object()))
        self.assertEqual(progress.last_point, 400.0)
        self.assertEqual(progress.last_activity, 400.0)

    def test_acp_permission_allows_parameterized_titles_and_ignores_unknown_server_rpc(self):
        claude_args = arguments(CFG)
        allowed = claude_args[claude_args.index("--allowedTools") + 1].split(",")
        self.assertIn("Bash", allowed)
        self.assertIn("PowerShell", allowed)

        io = Mock(server={"command": "test", "args": []})
        io.read.side_effect = [
            {
                "method": "session/request_permission",
                "id": 10,
                "params": {
                    "sessionId": "s",
                    "toolCall": {"title": "play (action=aim)"},
                    "options": [{"kind": "allow_once", "optionId": "ok"}],
                },
            },
            {
                "method": "session/request_permission",
                "id": 11,
                "params": {
                    "sessionId": "s",
                    "toolCall": {"title": "Run shell command", "kind": "execute"},
                    "options": [{"kind": "allow_once", "optionId": "ok"}],
                },
            },
            {
                "method": "session/request_permission",
                "id": 12,
                "params": {
                    "sessionId": "s",
                    "toolCall": {"title": "Bash (git status)"},
                    "options": [{"kind": "allow_once", "optionId": "ok"}],
                },
            },
            {"method": "custom/ping", "id": 13, "params": {}},
            rpc(1, stopReason="end_turn"),
        ]
        s = Session(io, replace(CFG, harness="agy"))
        s.session = "s"
        self.assertEqual(s.prompt("go"), "")
        self.assertEqual(io.send.call_args_list[1].args[0]["result"]["outcome"]["optionId"], "ok")
        self.assertEqual(io.send.call_args_list[2].args[0]["result"]["outcome"]["optionId"], "ok")
        self.assertEqual(io.send.call_args_list[3].args[0]["result"]["outcome"]["optionId"], "ok")
        self.assertEqual(io.send.call_args_list[4].args[0]["error"]["code"], -32601)

    def test_settings_reset_re_enables_refresh_and_ignores_stale_probe(self):
        app = QApplication.instance() or QApplication(["agent", "-platform", "offscreen"])
        with (
            tempfile.TemporaryDirectory() as root,
            patch("src.super_queue.shiny_agent.process.EXTERNAL_AGENT_FILE", Path(root) / "a.json"),
            patch("src.gui.agent_settings.catalog"),
        ):
            widget = AgentSettings()
            self.addCleanup(widget.deleteLater)
            app.processEvents()
            cfg = widget._config()
            widget._probe_seq = 1
            widget.refresh.setEnabled(False)
            widget._reset()
            self.assertTrue(widget.refresh.isEnabled())
            widget._populate(cfg, {"stale": ["high"]}, seq=1)
            self.assertEqual(widget.model.count(), 0)
