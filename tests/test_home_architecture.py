"""Keep the planner, inventory and game controls independent of Qt task entries."""

import ast
import unittest
from importlib.util import resolve_name
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
HOME = SRC / "home"


def imports(path):
    package = ".".join(path.parent.relative_to(SRC.parent).parts)
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from (name.name for name in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            yield from (f"{module}.{name.name}" for name in node.names)


class HomeDependencyTests(unittest.TestCase):
    def test_home_controls_never_depend_on_task_entries_or_calling_policies(self):
        for path in HOME.rglob("*.py"):
            forbidden = ["src.tasks", "src.gui"]
            if path.parent == HOME:
                forbidden.append("src.home.orders")
            if path.name in (
                "buildings.py",
                "production.py",
                "inventory.py",
                "workshop.py",
                "harvest.py",
                "forge.py",
                "crafter.py",
                "verifier.py",
                "session.py",
                "hatch.py",
                "incubate.py",
                "reading.py",
            ):
                forbidden.extend(
                    ("src.home.scheduler", "src.home.terminal", "src.home.planning", "src.home.home_terminal")
                )
            for name in imports(path):
                with self.subTest(path=path.name, dependency=name):
                    self.assertFalse(any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden))

    def test_home_tabs_data_layer_stays_pure(self):
        import sys

        for name in imports(SRC / "data" / "home_tabs.py"):
            self.assertTrue(name.startswith("src.data.home_") or name.split(".")[0] in sys.stdlib_module_names, name)

    def test_planning_needs_only_recipe_data_and_the_standard_library(self):
        import sys

        for name in imports(HOME / "planner.py"):
            self.assertTrue(name.startswith("src.data.home_") or name.split(".")[0] in sys.stdlib_module_names, name)

    def test_terminal_ledger_never_depends_on_planner_scheduler_or_execution(self):
        forbidden = (
            "src.home",
            "src.image",
            "src.interaction",
            "src.data.page",
            "src.tasks",
            "src.gui",
        )
        for name in imports(HOME / "terminal.py"):
            with self.subTest(dependency=name):
                self.assertFalse(any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden))

    def test_planning_queries_stay_free_of_game_automation(self):
        import sys

        for name in imports(HOME / "planning.py"):
            with self.subTest(dependency=name):
                self.assertTrue(
                    name.split(".")[0] in sys.stdlib_module_names
                    or name.startswith("src.data.home_")
                    or name in ("src.home.planner", "src.home.terminal")
                    or name.startswith(("src.home.planner.", "src.home.terminal.")),
                    name,
                )

    def test_item_browser_does_not_load_game_automation(self):
        for name in imports(SRC / "gui" / "home_item_grid.py"):
            self.assertFalse(
                name in ("src.home", "src.tasks") or name.startswith(("src.home.", "src.tasks.")),
                name,
            )

    def test_scheduler_delegates_screen_and_input_details_to_execution_layer(self):
        forbidden = (
            "src.image",
            "src.interaction",
            "src.data.page",
            "src.home.buildings",
            "src.home.harvest",
            "src.home.inventory",
            "src.home.workshop",
            "src.home.verifier",
            "src.home.home_terminal",
            "src.home.crafter.OrdinaryCrafter",
            "src.home.crafter.ForgeCrafter",
        )
        for name in imports(HOME / "scheduler.py"):
            with self.subTest(dependency=name):
                self.assertFalse(any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden))

    def test_home_terminal_facade_stays_above_low_level_controls(self):
        forbidden = (
            "src.image",
            "src.interaction",
            "src.data.page",
            "src.home.buildings",
            "src.home.harvest",
            "src.home.inventory",
            "src.home.workshop",
            "src.home.crafter",
            "src.home.verifier",
            "src.home.forge",
            "src.home.production",
            "src.home.hatch",
            "src.home.incubate",
            "src.home.orders",
            "src.tasks",
            "src.gui",
        )
        for name in imports(HOME / "home_terminal.py"):
            with self.subTest(dependency=name):
                self.assertFalse(any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden))

    def test_task_entries_and_gui_use_home_terminal_facade_instead_of_scheduler(self):
        forbidden = (
            "src.home.scheduler",
            "src.home.planning",
            "src.home.session",
            "src.home.crafter",
            "src.home.verifier",
            "src.home.terminal.terminal_store",
            "src.home.terminal.TerminalStore",
        )
        for root in (SRC / "gui", SRC / "tasks"):
            for path in root.rglob("*.py"):
                for name in imports(path):
                    with self.subTest(path=path.name, dependency=name):
                        self.assertFalse(
                            any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden),
                            name,
                        )
