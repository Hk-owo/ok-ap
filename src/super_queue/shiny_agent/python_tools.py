"""Python tools for an already running ok-script executor job."""

import ast
import os
import sys
import time
import traceback
from pathlib import Path

from ok.core.code_runner import CodeSession, capture_output
from ok.task.exceptions import FinishedException, TaskDisabledException

from src.interaction.key import InputReleaseError
from src.super_queue.shiny_agent.skill import ICON_PATHS


class PythonTools:
    def __init__(self, encounter, workspace: Path):
        self.host = encounter
        self.workspace = workspace
        self.initial_modules = set(sys.modules)
        task = encounter.task
        self.session = CodeSession(
            task.executor,
            extra={
                "self": task,
                "task": task,
                "get_task": self.get_task,
                "list_tasks": self.list_tasks,
                "workspace": workspace,
                "icon_paths": ICON_PATHS.copy(),
                "project": Path.cwd(),
                "play": encounter.play,
                "observe": encounter.observe,
                "show_image": encounter.show_image,
                "remaining_seconds": encounter.remaining_seconds,
                "keep_screenshot": encounter.keep_screenshot,
            },
        )

    def list_tasks(self):
        return {f"{type(t).__module__}.{type(t).__qualname__}": t for t in self.host.task.executor.get_all_tasks()}

    def get_task(self, task_id):
        return self.list_tasks()[task_id]

    def run_file(self, path):
        file = (self.workspace / path).resolve(strict=True)
        if file.suffix.lower() != ".py":
            raise ValueError("Expected a .py file")
        return self.run_code(file.read_bytes(), file)

    def run_code(self, source, file=None):
        # CodeSession.submit would enqueue behind SuperQueueTask and deadlock.
        # Keep the framework namespace and thread-local output handling.
        name = str(file or self.workspace / "<run_code>")
        ns = self.session.namespace
        assert ns is not None
        old_name = ns.get("__name__", "__run_code__")
        old_argv = sys.argv
        ns["__file__"] = name
        workspace = str(self.workspace) + os.sep
        old_trace, old_path, cwd = sys.gettrace(), sys.path[:], Path.cwd()
        output = ""
        check_at = 0.0

        def trace(frame, event, arg):
            nonlocal check_at
            if frame.f_code.co_filename != name and not frame.f_code.co_filename.startswith(workspace):
                return None
            now = time.monotonic()
            if now >= check_at:
                check_at = now + 0.15
                self.host.check(need_focus=False)
            return trace

        def write(text):
            nonlocal output
            output = (output + text)[-16000:]

        try:
            if file:
                # Support ordinary scripts with a main guard. Do not leak the application's CLI arguments.
                ns["__name__"] = "__main__"
                sys.argv = [name]
            tree = ast.parse(source, name)
            last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
            sys.path[:0] = [str(Path(name).parent), str(self.workspace), str(self.workspace / "scripts")]
            with capture_output(write):
                sys.settrace(trace)
                exec(compile(tree, name, "exec"), ns)
                if last:
                    value = eval(compile(ast.Expression(last.value), name, "eval"), ns)
                    if value is not None:
                        write(repr(value))
            return output or "OK"
        except (TaskDisabledException, FinishedException, InputReleaseError):
            raise
        except (Exception, SystemExit, KeyboardInterrupt):
            return output + traceback.format_exc(limit=8)[-4000:]
        finally:
            sys.settrace(old_trace)
            ns["__name__"] = old_name
            sys.argv = old_argv
            sys.path[:] = old_path
            if Path.cwd() != cwd:
                os.chdir(cwd)
            self.host.release()

    def close(self):
        # Drop references to bound methods and large arrays immediately.
        if self.session.namespace is not None:
            self.session.namespace.clear()
        del self.session
        # Re-import agent modules from disk on the next encounter.
        for key in set(sys.modules) - self.initial_modules:
            path = getattr(sys.modules.get(key), "__file__", None)
            if isinstance(path, str) and Path(path).is_relative_to(self.workspace):
                sys.modules.pop(key, None)
