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
from src.image.kibo_hunt import AimPatch
from src.image.team_portraits import read_switch_hud
from src.interaction.key import require_input, restrict_inputs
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
from src.super_queue.shiny_agent.images import reference_icon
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
        self.field = View(self.frame, False, False, None, 0)
        self.aim = replace(self.field, link=True, ring=SimpleNamespace(box=object(), color="green"))
        self.frames = []
        self.idle_frames = []

        def loop(time_out, yield_frame=True, raise_if_time_out=True):
            start = self.now
            while self.now - start < time_out:
                self.now += 0.25
                queue = self.idle_frames if time_out > 6 else self.frames
                yield (queue.pop(0) if queue else None) if yield_frame else None
            if raise_if_time_out:
                raise TimeoutError

        task.loop = loop

    def test_toggle_lost_delayed_and_already_done(self):
        zooming = replace(self.aim, ring=None)
        self.frames = [None, self.field, None, *([self.field] * 9), zooming, zooming, self.aim, self.aim]
        self.agent._observe = Mock(side_effect=lambda f: f)
        self.assertIs(self.agent.act({"action": "aim"}), self.aim)
        self.assertEqual(self.task.send_key.call_count, 3)
        self.agent.act({"action": "aim"})
        self.assertEqual(self.task.send_key.call_count, 3)

    def test_mounted_aim_does_not_require_a_badge_or_dismount(self):
        mounted = replace(self.field, mounted=True)
        self.frames = [mounted, *([replace(mounted, link=True)] * 3)]
        with patch.object(self.agent, "_observe", side_effect=lambda frame: frame):
            self.assertTrue(self.agent.play("aim")["mounted"])
        self.task.send_key.assert_called_once_with("g", down_time=0.07)
        self.task._riding.return_value = True
        self.task.find_one.return_value = True
        with (
            patch.object(self.agent, "_ring", return_value=None),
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
        self.agent.play("look", ms=0)
        self.agent.play("look", ms=0)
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

    def test_face_retries_only_model_bearing_and_stops_on_entering_aim(self):
        view = self.field
        bearing = 90
        aligned = replace(view, camera=bearing)
        self.agent._observe = Mock(side_effect=lambda frame: frame)
        self.frames = [view, None, view, None, replace(view, camera=bearing - 12), None, aligned, self.aim]
        self.assertIs(self.agent._face(bearing), aligned)
        self.assertEqual(self.task._route_turn.call_count, 3)
        self.assertAlmostEqual(self.task._route_turn.call_args.args[0], 120, delta=5)
        self.assertIs(self.agent._face(bearing), self.aim)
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

    def test_skill_lists_localized_prefixes_and_colorful_talent(self):
        labels = json.loads(Path("assets/lang/kibo_hut.json").read_bytes())
        for locale in ("zh_CN", "zh_TW", "ja_JP", "en_US", "ko_KR"):
            words = []
            for key in ("star_color", "shiny"):
                entry = labels[key][locale]
                words.append((entry.get("string") or entry["pattern"]).split("|")[0])
            self.assertIn(" | ".join(words), SKILL)
        for sign in ("gold outline", "three colorful four-pointed diamonds", "silver-white circle"):
            self.assertIn(sign, SKILL)
        for obsolete in ("auto_throw", "burst_ms", 'play("burst"', 'play("throw"'):
            self.assertNotIn(obsolete, SKILL)

    def test_skill_fallback_requests_and_diagnostic_script_work_on_executor(self):
        self.agent.python = PythonTools(self.agent, self.workspace)
        self.addCleanup(self.agent.python.close)
        self.agent._observe = Mock(return_value=self.field)
        self.frames = [self.frame] * 16
        requests = [json.loads(part) for part in SKILL.split("`") if part.startswith('{"tool":')]
        self.assertEqual([request["tool"] for request in requests], ["screenshot", "play"])
        for request, count in zip(requests, (1, 3), strict=True):
            reply = self.agent._call(request)
            self.assertIn("now", json.loads(reply["text"]))
            self.assertEqual(len(reply["images"]), count)
        source = SKILL.split("```python\n", 1)[1].split("\n```", 1)[0]
        result = self.agent._call({"tool": "run_code", "source": source})
        self.assertIn("def _pixel_action", result["text"])
        self.assertNotIn("Traceback", result["text"])
        self.assertEqual(len(result["images"]), 4)
        self.task.send_key.assert_not_called()
        self.task.click.assert_not_called()
        self.assertFalse(self.agent.report)

    def test_switch_hud_requires_white_health_not_just_lit_number_or_blue_bar(self):
        frame = np.full((1080, 1920, 3), 55, np.uint8)
        frame[271:275, 1686:1770] = (250, 220, 70)
        for y in (350, 435):
            frame[y - 2 : y + 3, 1686:1770] = 255
        with patch("src.image.team_portraits.read_team_hud") as digits:
            digits.return_value = (198, 72, 193)
            for h in (1080, 720, 540):
                resized = cv2.resize(frame, (h * 16 // 9, h), interpolation=cv2.INTER_AREA)
                self.assertEqual(read_switch_hud(resized), (2, (2, 3)))
            digits.return_value = (198, 72, 0)
            self.assertEqual(read_switch_hud(frame), (2, (2,)))
            digits.return_value = (80, 72, 92)
            self.assertEqual(read_switch_hud(frame), (None, ()))
            digits.return_value = (198, 72, 193)
            frame[:] = 255
            self.assertEqual(read_switch_hud(frame), (2, ()))

    def test_switch_rechecks_swallowed_and_delayed_inputs_and_scopes_number_key(self):
        self.task._map_hud.return_value = True
        self.frames = [self.frame] * 14
        old = (1, (1, 2, 3))
        new = (2, (1, 2, 3))

        def press(key, **kwargs):
            self.assertEqual(key, "2")
            require_input(key)
            with self.assertRaises(PermissionError):
                require_input("1")
            return self.task.send_key.call_count >= 3

        self.task.send_key.side_effect = press
        with (
            restrict_inputs(STAR_LINK_INPUTS),
            patch("src.super_queue.shiny_agent.encounter.read_switch_hud", side_effect=[old] * 12 + [new] * 2),
        ):
            self.assertEqual(self.agent.play("switch", slot=2), {"status": "switched", "active_slot": 2})
            with self.assertRaises(PermissionError):
                require_input("2")
        self.assertEqual(self.task.send_key.call_count, 3)
        self.assertIsNone(self.agent.last_image)

    def test_switch_skips_dead_slots_and_accepts_automatic_replacement(self):
        self.task._map_hud.return_value = True
        dead = (1, (2, 3))
        replaced = (2, (2, 3))
        with patch("src.super_queue.shiny_agent.encounter.read_switch_hud") as hud:
            self.frames = [self.frame] * 10
            hud.return_value = replaced
            self.assertEqual(self.agent.play("switch", slot=1)["status"], "slot_unavailable")
            self.assertEqual(self.agent.play("switch", slot=2)["status"], "already_active")
            hud.side_effect = [dead, dead, replaced]
            self.assertEqual(self.agent.play("switch", slot=3), {"status": "party_changed", "active_slot": 2})
            hud.side_effect = [replaced, (2, (2,))]
            self.assertEqual(self.agent.play("switch", slot=3)["status"], "slot_unavailable")
        self.task.send_key.assert_not_called()
        self.assertFalse(self.agent.report)

    def test_switch_never_uses_numbers_in_star_link_or_unknown_frames(self):
        for invalid in (None, False, 0, 4, "2"):
            with self.assertRaises(ValueError):
                self.agent.play("switch", slot=invalid)
        self.frames = [self.frame] * 2
        self.task.find_one.return_value = True
        self.agent._ring = Mock(return_value=None)
        self.assertEqual(self.agent.play("switch", slot=2)["status"], "exit_star_link_first")
        self.task.find_one.return_value = False
        self.task._map_hud.return_value = False
        self.assertEqual(self.agent.play("switch", slot=2)["status"], "source_changed")
        self.task._map_hud.return_value = True
        self.frames = [None, self.frame, self.frame]
        self.task.is_loading_screen.side_effect = [True, False]
        self.assertEqual(self.agent.play("switch", slot=2)["status"], "unconfirmed")
        self.task.send_key.assert_not_called()

    def test_switch_stops_retrying_on_source_loss_or_cancellation(self):
        self.task._map_hud.return_value = True
        self.frames = [self.frame] * 4
        self.task.find_one.side_effect = [False, False, True, TaskDisabledException()]
        self.agent._ring = Mock(return_value=None)
        with patch("src.super_queue.shiny_agent.encounter.read_switch_hud", return_value=(1, (1, 2, 3))):
            self.assertEqual(self.agent.play("switch", slot=2)["status"], "exit_star_link_first")
            with self.assertRaises(TaskDisabledException):
                self.agent.play("switch", slot=2)
        self.task.send_key.assert_called_once_with("2", down_time=0.07)

    def test_look_sequence_skips_loading_masks_all_and_remembers_only_latest(self):
        frames = [np.full((720, 1280, 3), n, np.uint8) for n in (25, 50, 100, 150, 200)]
        self.frames = [None, *frames]
        self.task.is_loading_screen.side_effect = lambda f: f is frames[0]
        self.agent._observe = Mock(side_effect=lambda f: replace(self.field, frame=f))
        res = self.agent._call({"tool": "play", "action": "look", "ms": 750, "frames": 4})
        state = json.loads(res["text"])
        self.assertEqual(state["frame_times_ms"], [0, 250, 500, 750])
        self.assertEqual(state["now"]["image_size"], [1280, 720])
        images = [decode(data) for _, data in res["images"]]
        self.assertEqual([im.shape[1] for im in images], [960, 960, 960, 1280])
        self.assertEqual([int(im[0, 0, 0]) for im in images], [50, 100, 150, 200])
        self.assertTrue(all(im.min() == 0 for im in images))
        self.assertEqual([im.min() for im in frames], [25, 50, 100, 150, 200])
        self.assertTrue(np.all(self.agent.last_image == 200))
        self.assertEqual(self.agent.last_view, ((720, 1280), False))
        self.task.send_key.assert_not_called()
        self.task.click.assert_not_called()

    def test_move_sequence_includes_before_during_and_after_without_assuming_progress(self):
        self.task._map_hud.return_value = True
        self.agent._observe = Mock(side_effect=lambda f: replace(self.field, frame=f))
        device = self.task.executor.interaction
        device.hold_route_key = None
        request = {"tool": "play", "action": "move", "keys": ["w"], "ms": 750, "frames": 4}
        for levels in ((60, 60, 60, 60, 60), (60, 60, 70, 80, 90)):
            self.frames = [np.full_like(self.frame, n) for n in levels]
            reply = self.agent._call(request)
            state = json.loads(reply["text"])
            self.assertFalse(state["movement_interrupted"])
            self.assertEqual(state["frame_times_ms"], [0, 250, 500, 1000])
            values = [int(decode(data)[0, 0, 0]) for _, data in reply["images"]]
            self.assertEqual(values, [*levels[:3], levels[-1]])
        self.assertEqual(device.send_key_down.call_count, 2)
        self.assertEqual(device.send_key_up.call_count, 2)

    def test_move_sequence_releases_on_source_loss_and_returns_actual_panel(self):
        device = self.task.executor.interaction
        device.hold_route_key = None
        self.task._map_hud.return_value = False
        self.agent._observe = Mock(side_effect=[self.field, None])
        self.frames = [self.frame, self.frame, None, self.frame]
        with patch("src.super_queue.shiny_agent.encounter.party_and_minimap_visible", return_value=False):
            res = self.agent._call({"tool": "play", "action": "move", "keys": ["a"], "ms": 1500, "frames": 4})
        state = json.loads(res["text"])
        self.assertTrue(state["movement_interrupted"])
        self.assertFalse(state["now"]["field_hud"])
        self.assertEqual(state["frame_times_ms"], [0, 750])
        self.assertEqual(len(res["images"]), 2)
        self.assertIsNone(self.agent.last_image)
        device.send_key_up.assert_called_once()

    def test_sequence_rejects_invalid_arguments_and_handles_timeout(self):
        for options in ({"frames": True}, {"frames": 5}, {"frames": 1}, {"frames": 2, "ms": 0}):
            with self.assertRaises(ValueError):
                self.agent.play("move", keys=["w"], **options)
        with self.assertRaises(ValueError):
            self.agent.play("burst", frames=3)
        self.agent._remember(self.field)
        with self.assertRaises(TimeoutError):
            self.agent.play("look", frames=3)
        self.assertIsNone(self.agent.last_image)
        self.task.executor.interaction.hold_route_key.assert_not_called()
        self.task.click.assert_not_called()

    def test_move_sequence_releases_on_loading_and_cancellation(self):
        self.agent._fresh = Mock(return_value=self.field)
        self.agent._observe = Mock(return_value=None)
        device = self.task.executor.interaction
        device.hold_route_key = None
        self.frames = [self.frame] * 3
        self.task.is_loading_screen.side_effect = [True, False, TaskDisabledException()]
        result = self.agent.play("move", keys=["w"], ms=1000, frames=4)
        self.assertTrue(result["movement_interrupted"])
        self.assertEqual(len(result["frame_times_ms"]), 2)
        with self.assertRaises(TaskDisabledException):
            self.agent.play("move", keys=["w"], ms=1000, frames=4)
        self.assertEqual(device.send_key_up.call_count, 2)

    def test_python_can_inspect_source_and_request_a_sequence(self):
        self.agent.python = PythonTools(self.agent, self.workspace)
        self.addCleanup(self.agent.python.close)
        self.frames = [self.frame] * 3
        self.agent._observe = Mock(return_value=self.field)
        result = self.agent._call(
            {
                "tool": "run_code",
                "source": "import inspect\nprint(inspect.getsource(type(play.__self__)._pixel_action)[:32])\n"
                'play("look", ms=500, frames=3)["frame_times_ms"]',
            }
        )
        self.assertIn("def _pixel_action", result["text"])
        self.assertIn("[0, 250, 500]", result["text"])
        self.assertEqual(len(result["images"]), 3)
        self.assertFalse(self.agent.previews)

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
            self.assertEqual(agent.observe()["auto_inputs_total"], 1)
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

    def test_manual_fire_and_temporary_authorization_are_removed(self):
        for action, params in (
            ("throw", {}),
            ("burst", {}),
            ("look", {"auto_throw": False}),
            ("aim_at", {"burst_ms": 500}),
        ):
            with self.assertRaises(ValueError):
                self.agent.play(action, **params)
        self.task.click.assert_not_called()

    def test_automatic_locks_recheck_every_color_and_stop_outside_star_link(self):
        def ring(color, x):
            frame = np.full((1080, 1920, 3), 30, np.uint8)
            cv2.ellipse(frame, (x, 542), (52, 52), 0, -60, 60, color, 5)
            return frame

        green = ring((0, 255, 0), 962)
        yellow = ring((0, 255, 255), 954)
        red = ring((0, 0, 255), 958)
        self.task.box_of_screen.return_value = Box(907, 478, 123, 128)
        self.task.resolution_scale.return_value = 1.0
        self.task.find_one.side_effect = [True, True, True, True, True, False]
        self.task.click.side_effect = [True, False, True]
        self.frames = [green, None, np.zeros_like(green), yellow, red, red, green, green]
        for _ in self.agent._frames(time_out=1.75, raise_if_time_out=False):
            pass
        self.assertEqual(self.agent._shots, 2)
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
        for track in ([1], [2, 1, 0], [False, 0], [960, 10], "10,20"):
            self.frames = [self.frame]
            with self.assertRaises(ValueError):
                self.agent.play("turn_to", x=480, y=270, track=track)
        self.task._route_turn.assert_not_called()

    def _detail(self, *points):
        frame = self.frame.copy()
        texture = np.random.default_rng(42).integers(0, 256, (27, 27, 3), dtype=np.uint8)
        for x, y in points:
            frame[y - 13 : y + 14, x - 13 : x + 14] = texture
        return frame

    def _ready_target(self):
        self.task.find_one.return_value = True
        self.task.executor.interaction.hold_route_key = None
        start = self._detail((480, 270))
        self.agent._remember(replace(self.aim, frame=start, ring=None))
        self.test_ring = Mock(return_value=None)
        self.agent._ring = self.test_ring
        return start

    def test_model_wait_keeps_firing_without_commands_and_without_clicking_after_report(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event, get_ident

        self.task.find_one.return_value = True
        self.agent._ring = Mock(return_value=self.aim.ring)
        self.idle_frames = [self.frame] * 6
        done = Event()
        owner = get_ident()

        def click(**kwargs):
            self.assertEqual(get_ident(), owner)
            if self.task.click.call_count == 2:
                done.set()

        self.task.click.side_effect = click
        with ThreadPoolExecutor(max_workers=1) as pool:
            self.assertTrue(self.agent._request(pool, Mock(directory=self.workspace), done.wait, 2))
        self.assertEqual(self.task.click.call_count, 2)
        self.assertFalse(self.agent.report)
        self.agent.report = "special"
        self.now += 1
        self.agent.on_frame(self.frame)
        self.assertEqual(self.task.click.call_count, 2)

    def test_approach_turns_before_moving_then_releases_before_click(self):
        start = self._ready_target()
        left = self._detail((390, 270))
        self.agent._remember(replace(self.aim, frame=left, ring=None))
        ring_frame = start.copy()
        self.test_ring.side_effect = lambda f: self.aim.ring if f is ring_frame or f is self.frame else None
        self.frames = [left, left, left, start, start, start, ring_frame, self.frame, ring_frame]
        device = self.task.executor.interaction
        self.task.click.side_effect = lambda **kw: device.send_key_up.assert_called_once()
        result = self.agent.play("approach_and_catch", x=390, y=270, move_ms=1500)
        self.assertEqual(result, {"turns": 2, "status": "fired", "inputs_sent": 1})
        device.send_key_down.assert_called_once_with("w", activate=False)
        device.send_key_up.assert_called_once_with("w")
        self.task.click.assert_called_once()

    def test_approach_already_in_range_retries_swallowed_clicks_across_tools(self):
        start = self._ready_target()
        self.test_ring.return_value = self.aim.ring
        self.frames = [start] * 7
        self.task.click.side_effect = [False, False, True, True]
        result = self.agent.play("approach_and_catch", x=480, y=270)
        self.assertEqual(result["status"], "locked")
        self.agent.play("look", ms=1250)
        self.agent._call({"tool": "screenshot"})
        self.assertEqual(self.agent._shots, 2)
        self.task.executor.interaction.send_key_down.assert_not_called()
        self.task._route_turn.assert_not_called()

    def test_nearby_marker_disappears_body_controls_motion_but_any_ring_fires(self):
        body = self._ready_target()
        start = body.copy()
        start[207:234, 467:494] = np.random.default_rng(5).integers(0, 256, (27, 27, 3), dtype=np.uint8)
        for close, ring, expected in (
            (body, None, "no_ring"),
            (self.frame, None, "target_lost"),
            (self.frame, self.aim.ring, "fired"),
            (self._detail((480, 270), (545, 270)), self.aim.ring, "fired"),
        ):
            self.test_ring.side_effect = lambda f: ring if f is not start else None
            self.agent._remember(replace(self.aim, frame=start))
            self.frames = [start, start] + [close] * 6
            result = self.agent.play("approach_and_catch", x=480, y=270, track=[480, 220], move_ms=500)
            self.assertEqual(result["status"], expected)
        self.assertEqual(self.task.click.call_count, 2)

    def test_approach_requires_fresh_star_link_and_valid_movement_budget(self):
        with self.assertRaises(ValueError):
            self.agent.play("approach_and_catch", x=480, y=270)
        for ms in (False, 59, 3001, 0.5):
            with self.assertRaises(ValueError):
                self.agent.play("approach_and_catch", x=480, y=270, move_ms=ms)
        self.agent._remember(self.field)
        with self.assertRaises(ValueError):
            self.agent.play("approach_and_catch", x=480, y=270)
        self.task.click.assert_not_called()
        self.task.executor.interaction.send_key_down.assert_not_called()

    def test_approach_releases_on_timeout_loading_and_cancellation(self):
        device = self.task.executor.interaction
        start = self._ready_target()
        self.frames = [start] * 10
        res = self.agent.play("approach_and_catch", x=480, y=270, move_ms=500)
        self.assertEqual(res["status"], "no_ring")
        self.assertNotIn("auto_throw", res)
        self.assertLessEqual(self.now, 1.5)
        self.agent._remember(replace(self.aim, frame=start))
        self.frames = [start] * 3
        self.task.is_loading_screen.side_effect = [False, False, True]
        self.assertEqual(self.agent.play("approach_and_catch", x=480, y=270)["status"], "source_changed")
        self.agent._remember(replace(self.aim, frame=start))
        self.task.is_loading_screen.side_effect = [False, False, TaskDisabledException()]
        self.frames = [start] * 3
        with self.assertRaises(TaskDisabledException):
            self.agent.play("approach_and_catch", x=480, y=270)
        self.assertEqual(device.send_key_up.call_count, 3)
        self.task.click.assert_not_called()

    def test_automatic_fire_stops_on_focus_loss_loading_unknown_and_cancellation(self):
        start = self._ready_target()
        self.test_ring.return_value = self.aim.ring
        self.frames = [start] * 5
        self.task._can_drive.return_value = False
        self.agent.observe()
        self.task._can_drive.return_value = True
        self.task.is_loading_screen.side_effect = [True, False, False, False]
        self.task.find_one.side_effect = [False, True, True]
        self.agent.observe()
        self.task.click.assert_not_called()
        self.agent.observe()
        self.task.click.assert_called_once()
        self.task.executor.exit_event.is_set.return_value = True
        with self.assertRaises(TaskDisabledException):
            self.agent.observe()
        self.task.click.assert_called_once()

    def test_zoom_screenshot_and_fresh_look_share_one_cooldown_even_on_reused_buffers(self):
        start = self._ready_target()
        self.task.find_one.side_effect = [False, True, True, True, True, True, True]
        self.frames = [start] * 7
        self.test_ring.return_value = self.aim.ring
        self.agent.play("aim")
        self.assertEqual(self.task.click.call_count, 2)
        self.agent._call({"tool": "screenshot"})
        self.assertEqual(self.task.click.call_count, 2)
        self.test_ring.return_value = None
        self.agent.play("look", ms=0)
        self.test_ring.return_value = self.aim.ring
        self.now += 25
        self.assertEqual(self.agent.observe()["auto_inputs_total"], 3)
        self.task.ocr.assert_not_called()

    def test_move_turn_and_look_fire_on_first_lock_without_prior_selection(self):
        self.task.find_one.return_value = True
        self.agent._ring = Mock(return_value=self.aim.ring)
        for action, params in (("move", {"keys": ["w"]}), ("turn", {"dx": 80}), ("look", {"ms": 0})):
            self.frames = [self.frame] * 2
            self.now += 1
            self.agent.play(action, **params)
        self.assertEqual(self.task.click.call_count, 3)
        self.task._route_turn.assert_not_called()
        self.task.executor.interaction.send_key_down.assert_not_called()

    def test_sequence_stops_for_delayed_ring_and_returns_panel(self):
        start = self._ready_target()
        ready = start.copy()
        self.test_ring.side_effect = lambda f: self.aim.ring if f is ready else None
        self.agent._observe = Mock(side_effect=[replace(self.aim, ring=None), None, None, None])
        self.frames = [start, start, ready, self.frame, self.frame, self.frame]
        reply = self.agent._call({"tool": "play", "action": "move", "keys": ["w"], "ms": 1000, "frames": 4})
        result = json.loads(reply["text"])
        self.assertEqual(result["result"]["status"], "fired")
        self.assertTrue(result["movement_interrupted"])
        self.assertFalse(result["now"]["field_hud"])
        self.assertEqual(len(reply["images"]), 2)
        self.task.click.assert_called_once()
        self.task.executor.interaction.send_key_up.assert_called_once()

    def test_model_detail_crosses_reticle_but_cannot_jump_before_input_or_choose_a_duplicate(self):
        for start, end in [((332, 300), (607, 263)), ((330, 266), (601, 109))]:
            patch_ = AimPatch(self._detail(start), *start)
            self.assertIsNone(patch_.locate(self._detail(end), panning=False))
            self.assertEqual(patch_.locate(self._detail(end)), end)
            self.assertIsNone(patch_.locate(self._detail(end, (480, 270))))
            self.assertIsNone(patch_.locate(self.frame))

    def test_model_anchor_survives_occlusion_and_corrects_overshoot_before_throw(self):
        self.task.find_one.return_value = True
        # The model saw (377,196) with the body 40px lower. Reacquire on
        # the first live frame, then lose one frame and overshoot the centre.
        self.agent._remember(replace(self.aim, frame=self._detail((377, 196))))
        start = self._detail((390, 210))
        overshoot = self._detail((570, 250))
        aligned = self._detail((480, 230))
        self.agent._ring = Mock(side_effect=lambda f: self.aim.ring if f is aligned else None)
        self.frames = [start, self.frame, overshoot, aligned, self.frame]
        result = self.agent.play("aim_at", x=754, y=472, track=[754, 392], image_size=[1920, 1080])
        self.assertEqual(result, {"status": "fired", "turns": 2, "inputs_sent": 1})
        first, second = self.task._route_turn.call_args_list
        self.assertEqual(first.args, (-158, -20))
        self.assertTrue(0 < second.args[0] < abs(first.args[0]))
        self.task.click.assert_called_once()

    def test_missing_selection_stops_turning_but_fires_on_an_unrelated_ring(self):
        self.task.find_one.return_value = True
        start = self._detail((600, 226))
        self.agent._ring = Mock(side_effect=lambda f: None if f is start else self.aim.ring)
        for visible in (False, True):
            self.now += 1
            self.agent._remember(replace(self.aim, frame=start))
            self.frames = ([start] if visible else []) + [self.frame] * 6
            result = self.agent.play("aim_at", x=600, y=270, track=[600, 226])
            self.assertEqual(result, {"status": "fired", "turns": int(visible), "inputs_sent": 1})
        self.assertEqual(self.task.click.call_count, 2)
        self.task._route_turn.assert_called_once()

    def test_auto_fire_returns_panel_and_dismiss_saves_it_without_deciding_success(self):
        panel = self.frame.copy()
        panel[:] = 110
        animation = replace(self.aim, ring=None)
        self.agent._observe = Mock(side_effect=[animation, None, animation, None, None, None, None, self.field])
        self.frames = [self.frame] * 3 + [panel] * 4 + [self.frame]
        self.frames.insert(0, self.frame)
        self.task.find_one.side_effect = [True] + [False] * 8
        self.agent._ring = Mock(return_value=self.aim.ring)
        reply = self.agent._call({"tool": "play", "action": "aim_at", "x": 480, "y": 270})
        self.assertFalse(json.loads(reply["text"])["now"]["field_hud"])
        self.assertEqual(decode(reply["images"][0][1])[20, 20, 0], 110)
        self.assertIsNone(self.agent.notification_frame)
        self.task.queue_context.panel_exit.return_value = None
        self.agent._call({"tool": "play", "action": "dismiss", "keep": True})
        assert self.agent.notification_frame is not None
        self.assertEqual(self.agent.notification_frame[20, 20, 0], 110)
        self.task.send_key.assert_called_once_with("esc", down_time=0.07)
        self.assertFalse(self.agent.report)

    def test_turn_to_rechecks_lost_and_delayed_turns_then_only_corrects_residual(self):
        def at(x):
            f = self.frame.copy()
            f[252:289, x - 18 : x + 19] = np.random.default_rng(7).integers(0, 256, (37, 37, 3), dtype=np.uint8)
            return f

        self.frames = [None, at(600), at(600), at(600), at(600), at(600), at(505), at(505), at(480)]
        result = self.agent.play("turn_to", x=600, y=270)
        self.assertEqual(result, {"status": "aligned", "turns": 4})
        self.assertEqual(
            [c.args for c in self.task._route_turn.call_args_list], [(106, 0), (106, 0), (106, 0), (22, 0)]
        )
        self.task._route_turn.reset_mock()
        self.frames = [at(600), None, at(505), at(480)]
        self.assertEqual(self.agent.play("turn_to", x=600, y=270)["status"], "aligned")
        self.assertEqual([c.args for c in self.task._route_turn.call_args_list], [(106, 0), (22, 0)])
        self.task.click.assert_not_called()

    def test_aim_at_throws_on_first_new_ring_even_when_reticle_hides_the_patch(self):
        self.task.find_one.return_value = True
        acquired = self.frame.copy()
        self.agent._ring = Mock(side_effect=lambda f: self.aim.ring if f is acquired else None)
        self.frames = [self.frame, None, acquired, self.frame]
        self.assertEqual(self.agent.play("aim_at", x=580, y=220), {"status": "fired", "turns": 1, "inputs_sent": 1})
        self.task._route_turn.assert_called_once_with(176, -50)
        self.task.click.assert_called_once_with(down_time=0.01, after_sleep=0)
        self.assertFalse(self.agent.report)

    def test_unrelated_ring_after_a_lost_body_still_fires(self):
        start = self._detail((580, 220))
        unrelated = self.frame.copy()
        self.task.find_one.return_value = True
        self.agent._ring = Mock(side_effect=lambda f: self.aim.ring if f is unrelated else None)
        self.agent._remember(replace(self.aim, frame=start))
        self.frames = [start, self.frame, unrelated, unrelated, unrelated]
        self.assertEqual(self.agent.play("aim_at", x=580, y=220)["status"], "fired")
        self.task.click.assert_called_once()

    def test_aim_at_center_waits_for_valid_ring_without_turning_or_blind_clicks(self):
        self.task.find_one.return_value = True
        self.agent._ring = Mock(return_value=None)
        self.frames = [self.frame] * 4
        self.assertEqual(self.agent.play("aim_at", x=480, y=270), {"status": "no_ring", "turns": 0, "inputs_sent": 0})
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

    def test_pixel_actions_drop_old_points_on_unknown_frame_or_changed_source(self):
        self.agent._ring = Mock(return_value=None)
        self.task.find_one.side_effect = [True, False]
        self.frames = [self.frame] * 2
        self.assertEqual(self.agent.play("aim_at", x=700, y=250)["status"], "source_changed")
        self.task.find_one.side_effect = None
        self.task.find_one.return_value = True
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
            self.assertEqual(list(ICON_PATHS), ["野外与小地图标记", "闪光彩色天赋"])
            self.assertEqual(len(icons["content"]), 3)
            self.assertIn("field/minimap marker and the colorful Flash talent", icons["content"][0]["text"])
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

            self.frames = [self.frame] * 3
            series = self.agent._request(
                pool,
                io,
                send,
                60,
                "tools/call",
                {"name": "play", "arguments": {"action": "look", "ms": 500, "frames": 3}},
            )
            self.assertEqual(json.loads(series["content"][0]["text"])["frame_times_ms"], [0, 250, 500])
            self.assertEqual([item["type"] for item in series["content"][1:]], ["image"] * 3)

            self.frame[214:241, 467:494] = np.random.default_rng(6).integers(0, 256, (27, 27, 3), dtype=np.uint8)
            self.agent._remember(self.field)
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
                        "arguments": {
                            "action": action,
                            "x": 480,
                            "y": 270,
                            "image_size": [960, 540],
                            "track": [480, 227],
                        },
                    },
                )
                self.assertEqual(json.loads(result["content"][0]["text"])["result"]["status"], status)
                self.assertEqual(result["content"][1]["type"], "image")

            start = self._ready_target()
            for i, args, expected in (
                (9, {"action": "aim_at", "x": 480, "y": 270}, "no_ring"),
                (10, {"action": "approach_and_catch", "x": 480, "y": 270, "move_ms": 600}, "fired"),
            ):
                ring = None if i == 9 else self.aim.ring
                self.test_ring.return_value = ring
                self.agent._observe.return_value = replace(self.aim, frame=start, ring=ring)
                self.frames = [start] * 6
                result = self.agent._request(pool, io, send, i, "tools/call", {"name": "play", "arguments": args})
                outcome = json.loads(result["content"][0]["text"])["result"]
                self.assertEqual(outcome["status"], expected)
                self.assertNotIn("auto_throw", outcome)
                self.assertEqual(result["content"][1]["type"], "image")
            tools = send(11, "tools/list", {})
            schema = next(t["inputSchema"] for t in tools["tools"] if t["name"] == "play")
            self.assertIn("switch", schema["properties"]["action"]["enum"])
            self.assertIn("slot", schema["properties"])
            self.task.find_one.return_value = False
            self.task._map_hud.return_value = True
            self.frames = [start] * 5
            self.agent._observe.return_value = self.field
            with patch(
                "src.super_queue.shiny_agent.encounter.read_switch_hud",
                side_effect=[(1, (1, 3))] * 2 + [(3, (1, 3))] * 2,
            ):
                result = self.agent._request(
                    pool, io, send, 12, "tools/call", {"name": "play", "arguments": {"action": "switch", "slot": 3}}
                )
            self.assertEqual(json.loads(result["content"][0]["text"])["result"]["status"], "switched")
            self.task.send_key.assert_called_once_with("3", down_time=0.07)
            for legacy in ("burst", "throw"):
                self.assertNotIn(legacy, schema["properties"]["action"]["enum"])
            self.assertFalse({"auto_throw", "burst_ms"} & schema["properties"].keys())
            self.task.executor.interaction.send_key_down.assert_not_called()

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
                '{"tool":"report_capture","report":"星彩水灵仔，捕获界面有星彩前缀"}',
            ]
            self.assertTrue(catch_shiny(self.task, CFG))
            self.assertEqual(cls.return_value.prompt.call_count, 2)
        self.task.ocr.assert_not_called()
        self.task.queue_context.progress.assert_called_once()
        self.assertIs(self.task.scheduler, original)
        self.assertEqual(sum(c.kwargs.get("notify", False) for c in self.task.log_info.call_args_list), 1)
        self.assertIn("星彩水灵仔", self.task.log_info.call_args.args[0])
        self.assertTrue((self.workspace / "memory").is_dir())

    def test_first_prompt_includes_both_clean_references_then_fresh_masked_frame_with_guides(self):
        io = Mock(directory=self.workspace)
        self.frames = [None, self.frame]
        self.agent._observe = Mock(return_value=self.field)
        with (
            patch("src.super_queue.shiny_agent.encounter.launch", return_value=nullcontext(io)),
            patch("src.super_queue.shiny_agent.encounter.Session") as cls,
        ):
            session = cls.return_value
            session.images = True
            session.prompt.return_value = "stop"
            self.assertFalse(self.agent.run(CFG))
            prompt, (field, talent, screenshot) = session.prompt.call_args.args
            self.assertNotIn('"field":', prompt)
            delivered = self.agent._call({"tool": "get_skill"})["text"]
            self.assertTrue(delivered.startswith(SKILL))
            self.assertTrue(prompt.startswith(delivered))
            self.assertIn(str(self.workspace.resolve()), delivered)
            caption, raw_state = prompt[len(delivered) :].strip().splitlines()
            self.assertIn("field/minimap marker and the colorful Flash talent", caption)
            self.assertIn("Only image 3 is the live game frame", caption)
            self.assertEqual(json.loads(raw_state)["image_size"], [960, 540])
            self.assertIn('"guides": "x,y in image_size"', prompt)
            self.assertEqual(field, reference_icon(ICON_PATHS["野外与小地图标记"], original=False))
            self.assertEqual(talent, reference_icon(ICON_PATHS["闪光彩色天赋"], original=False))
            self.assertEqual(screenshot[0], "image/jpeg")
            guided = decode(screenshot[1])
            self.assertEqual(guided.min(), 0)
            self.assertGreater(guided[120, 160, 0], 210)
            self.assertTrue(np.all(guided[220:320, 425:535] == 190))
            self.assertTrue(np.all(self.agent.last_image == 190))
            self.assertEqual(self.frame.min(), 190)
            session.prompt.assert_called_once()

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

    def test_observe_and_render_leave_target_selection_to_model(self):
        self.task._riding.return_value = None
        with (
            patch.object(self.agent, "_ring", return_value=None),
            patch("src.image.kibo_hunt.shiny_detector", side_effect=AssertionError("no badge detection")),
            patch("src.super_queue.shiny_agent.encounter.minimap_heading", return_value=123.0) as heading,
        ):
            for link in (False, True):
                self.task.find_one.return_value = link
                view = self.agent._observe(self.frame)
                self.assertIsNotNone(view)
                state, image = self.agent._render(self.frame, view)
                self.assertNotIn("map", state)
                self.assertNotIn("field", state)
                self.assertEqual(state["camera"], None if link else 123.0)
                self.assertTrue(np.all(decode(image[1])[:400] == 190))
        heading.assert_called_once()

    def test_aim_guides_do_not_contaminate_tracking_or_notification_images(self):
        self.agent.act = Mock(return_value=self.aim)
        reply = self.agent._call({"tool": "play", "action": "aim"})
        self.assertIn("guides", json.loads(reply["text"])["now"])
        guided = decode(reply["images"][0][1])
        self.assertGreater(guided[120, 160, 0], 210)
        self.assertTrue(np.all(guided[220:320, 425:535] == 190))
        self.assertTrue(np.all(self.agent.last_image == 190))
        self.frames = [self.frame]
        self.agent._observe = Mock(return_value=self.aim)
        clean = self.agent._call({"tool": "screenshot", "keep": True})
        self.assertNotIn("guides", json.loads(clean["text"])["now"])
        self.assertEqual(decode(clean["images"][0][1])[120, 160, 0], 190)
        assert self.agent.notification_frame is not None
        self.assertEqual(self.agent.notification_frame[120, 160, 0], 190)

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
        view = self.field
        bearing = 90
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
