"""Short-lived, private stdio transport for a single catalog query or encounter."""

import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

from src.core.user_data import EXTERNAL_AGENT_FILE

HARNESS_LABELS = {
    "claude": "Claude Code",
    "codex": "Codex CLI",
    "agy": "Antigravity CLI",
    "dsh": "DeepSeek Harness",
    "opencode": "OpenCode",
    "codebuddy": "CodeBuddy Code",
}
HARNESSES = tuple(HARNESS_LABELS)


def discover(name: str) -> str:
    if name not in HARNESSES:
        raise ValueError(name)
    home = Path.home()
    local = Path(os.getenv("LOCALAPPDATA", home / "AppData/Local"))
    paths = [
        home / ".local/bin",
        home / f".{name}/bin",
        local / name / "bin",
        local / "Programs" / name,
        local / "Programs" / name / "bin",
        local / "Microsoft/WinGet/Links",
        Path(os.getenv("APPDATA", home / "AppData/Roaming")) / "npm",
        home / ".bun/bin",
        home / "scoop/shims",
        Path(os.getenv("PROGRAMFILES", "C:/Program Files")) / name,
    ]
    if name == "codex":
        paths.extend(sorted((local / "OpenAI/Codex/bin").glob("*/"), key=lambda p: p.stat().st_mtime, reverse=True))
    paths.extend(Path(p) for p in os.get_exec_path() if p and Path(p).is_absolute())
    for folder in paths:
        for suffix in (".exe", ".cmd", ".bat") if os.name == "nt" else ("",):
            path = folder / (name + suffix)
            if path.is_file() and os.access(path, os.X_OK):
                return str(path)
    return ""


@dataclass(frozen=True)
class AgentConfig:
    enabled: bool = False
    harness: str = "claude"
    path: str = ""
    model: str = ""
    effort: str = ""

    def __post_init__(self):
        if self.harness not in HARNESSES or type(self.enabled) is not bool:
            raise ValueError("Invalid agent configuration")
        if any(not isinstance(v, str) or "\0" in v for v in (self.path, self.model, self.effort)):
            raise ValueError("Invalid agent option")

    @classmethod
    def load(cls):
        try:
            return cls(**json.loads(EXTERNAL_AGENT_FILE.read_text(encoding="utf8")))
        except (ValueError, TypeError, OSError):
            return cls()

    def save(self):
        from src.workshop.store import atomic_write

        atomic_write(EXTERNAL_AGENT_FILE, json.dumps(asdict(self), ensure_ascii=False).encode("utf8"))

    def command(self, args):
        path = Path(self.path)
        if not path.is_absolute() or not path.is_file():
            raise FileNotFoundError(self.path)
        if os.name == "nt" and path.suffix.lower() != ".exe":
            # npm installs .cmd shims. Only constant switches and validated identifiers
            # go through cmd.exe, never prompts, JSON, screenshots or ACP option IDs.
            if path.suffix.lower() not in (".cmd", ".bat") or re.search(r'["%!\r\n]', str(path)):
                raise ValueError("Invalid launcher")
            if any(not re.fullmatch(r"[-\w.:\[\]/+@,]*", arg) for arg in args):
                raise ValueError("Invalid launcher option")
            cmd = Path(os.environ["SYSTEMROOT"]) / "System32/cmd.exe"
            return f'"{cmd}" /d /v:off /s /c ""{path}" {subprocess.list2cmdline(args)}"'
        return [str(path), *args]


class Transport:
    def __init__(self, process, directory, server=None, stderr_tail=None):
        self.process = process
        self.directory = directory
        self.server = server
        self._stderr_tail = stderr_tail

    def send(self, message):
        self.process.stdin.write(json.dumps(message, ensure_ascii=False).encode() + b"\n")
        self.process.stdin.flush()

    def line(self):
        line = self.process.stdout.readline(8 * 1024 * 1024)
        if len(line) >= 8 * 1024 * 1024:
            raise ValueError("Agent response too large")
        return line.decode("utf8").strip()

    def read(self):
        line = self.line()
        if not line:
            raise EOFError("Agent closed its output")
        return json.loads(line)

    def stderr_tail(self, limit: int = 500) -> str:
        return self._stderr_tail(limit) if self._stderr_tail is not None else ""


def prepare_mcp(directory, harness, skill):
    calls = directory / "calls"
    calls.mkdir()
    server = {
        "command": sys.executable,
        "args": ["-I", str(Path(__file__).with_name("mcp_server.py").resolve()), str(calls)],
    }
    if harness == "claude":
        path = directory / "mcp.json"
        path.write_text(json.dumps({"mcpServers": {"promilia": server}}), encoding="utf8")
    doc = directory / ".agents/skills/catch-special-kibo/SKILL.md"
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text(skill, encoding="utf8")
    return server


@contextmanager
def launch(config, args, *, deadline: float, skill=None):
    if deadline <= time.monotonic():
        raise TimeoutError("Agent deadline expired")
    # Suspend before assigning the job so npm shims cannot orphan a grandchild.
    windows = os.name == "nt"
    flags = 0
    if windows:
        import psutil
        import win32api
        import win32job
        import win32process

        flags = subprocess.CREATE_NO_WINDOW | win32process.CREATE_SUSPENDED
    with tempfile.TemporaryDirectory(prefix="ok-ap-", ignore_cleanup_errors=True) as folder:
        directory = Path(folder)
        server = prepare_mcp(directory, config.harness, skill) if skill else None
        process = subprocess.Popen(
            config.command(args),
            cwd=folder,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=flags,
            start_new_session=not windows,
            env={
                **os.environ,
                "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
                "OPENCODE_DISABLE_AUTOUPDATE": "true",
                "DISABLE_AUTOUPDATER": "1",
                "DISABLE_TELEMETRY": "1",
            },
        )
        stderr_lock = threading.Lock()
        stderr_buf = bytearray()

        def drain_stderr():
            stream = process.stderr
            if stream is None:
                return
            try:
                while chunk := stream.read(4096):
                    with stderr_lock:
                        stderr_buf.extend(chunk)
                        if len(stderr_buf) > 4096:
                            del stderr_buf[:-4096]
            except (OSError, ValueError):
                pass

        stderr_reader = threading.Thread(target=drain_stderr, name="AgentStderr", daemon=True)
        stderr_reader.start()

        def read_stderr_tail(limit: int = 500) -> str:
            if process.poll() is not None:
                stderr_reader.join(timeout=0.2)
            with stderr_lock:
                raw = bytes(stderr_buf)
            text = raw.decode("utf8", errors="replace").strip()
            return " ".join(text.splitlines())[-limit:]

        job = timer = None

        def terminate():
            if windows:
                if job is not None:
                    win32job.TerminateJobObject(job, 1)
            else:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)

        try:
            if windows:
                # pywin32 stubs incorrectly annotate the job handle as None.
                job = cast(Any, win32job.CreateJobObject(None, ""))
                info = win32job.JobObjectExtendedLimitInformation
                limits = win32job.QueryInformationJobObject(job, info)
                limits["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                win32job.SetInformationJobObject(job, info, limits)
                handle = win32api.OpenProcess(0x101, False, process.pid)
                try:
                    win32job.AssignProcessToJobObject(job, handle)
                finally:
                    win32api.CloseHandle(handle)
                psutil.Process(process.pid).resume()
            io = Transport(process, directory, server, stderr_tail=read_stderr_tail)
            # One absolute budget. Neither a quiet model nor a long-running local
            # tool needs heartbeats. The timer also runs while the executor is blocked.
            timer = threading.Timer(max(0, deadline - time.monotonic()), terminate)
            timer.name = "AgentWatchdog"
            timer.daemon = True
            timer.start()
            yield io
        finally:
            if timer is not None:
                timer.cancel()
                timer.join()
            if job is not None:
                job.Close()
            elif not windows:
                terminate()
            try:
                if process.poll() is None:
                    process.kill()
                process.wait(timeout=3)
            finally:
                for stream in (process.stdin, process.stdout, process.stderr):
                    if stream:
                        stream.close()
                stderr_reader.join(timeout=0.2)
