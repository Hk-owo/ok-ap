import json
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import src.tasks.onetime.home_planner_task as task_module
from src.data.home_forging import EQUIPMENT_TARGETS_BY_ID
from src.home.planning.execution.buildings import HomeReader
from src.home.planning.execution.production_executor import ProductionExecutor
from src.home.planning.runtime.engine import Engine
from src.home.planning.runtime.models import ActionResult
from src.home.planning.runtime.plan_store import PLAN_ONCE, PlanStore
from src.home.terminal import Rule, TerminalStore

NOW = datetime(2026, 12, 16, 22, 0, 0)


class ForgeAndRulesTests(TestCase):
    def test_equipment_request_kiln_persistence_and_backward_compat(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "terminal.json"
            store = TerminalStore(path)
            target_id = next(iter(EQUIPMENT_TARGETS_BY_ID))
            with store.edit() as state:
                state.request_equipment(target_id, 2, kiln=True)
            reloaded = TerminalStore(path).read()
            self.assertEqual(len(reloaded.equip_requests), 1)
            self.assertTrue(reloaded.equip_requests[0].kiln)

            # Backward-compatible load when legacy JSON lacks "kiln".
            raw = json.loads(path.read_text(encoding="utf-8"))
            raw["equip_requests"][0].pop("kiln", None)
            path.write_text(json.dumps(raw), encoding="utf-8")
            legacy_reloaded = TerminalStore(path).read()
            self.assertFalse(legacy_reloaded.equip_requests[0].kiln)

    def test_rules_evaluate_once_as_ephemeral_demand_and_never_repeat(self):
        with TemporaryDirectory() as tmp:
            plans = PlanStore(Path(tmp) / "plans", Path(tmp) / "progress")
            store = TerminalStore(Path(tmp) / "terminal.json")
            with store.edit() as state:
                state.rules[1200001] = Rule(threshold=10, quantity=5, enabled=True, kiln=False)

            task = Mock(config={"额外售价上限": 0}, active_time=Mock(return_value=0.0))
            scans = 0
            stock_counts = {350000: 100, 1200001: 2}
            produced = []

            def fake_scan_inv(_self):
                nonlocal scans
                scans += 1
                return dict(stock_counts)

            def fake_scan_fac(_self, _cap=None, *, include_particles=True):
                return {
                    "slots": {"workbench": ("workbench#0:0",)},
                    "capacity": {("workbench", "800001:0"): 5},
                    "buildings": {"workbench": 1},
                    "unavailable": frozenset({"workshop"}),
                }

            def fake_produce(self_exec, action):
                produced.append((action.params["item"], action.params["quantity"]))
                return ActionResult(action.id, "SUCCESS", action.params["quantity"])

            now = [NOW]
            orig_engine = Engine
            created_engines = []

            def make_engine(*args, **kwargs):
                kwargs["clock"] = lambda: now[0]
                eng = orig_engine(*args, **kwargs)
                created_engines.append(eng)
                return eng

            with (
                patch.object(task_module, "PlanStore", return_value=plans),
                patch.object(task_module, "terminal_store", store),
                patch.object(task_module, "claim_production_buildings", return_value=True),
                patch.object(HomeReader, "scan_inventory", fake_scan_inv),
                patch.object(HomeReader, "scan_facilities", fake_scan_fac),
                patch.object(ProductionExecutor, "before_action", return_value=None),
                patch.object(ProductionExecutor, "leave_buildings", return_value=None),
                patch.object(ProductionExecutor, "produce", fake_produce),
                patch.object(ProductionExecutor, "read_remaining", return_value=0),
                patch.object(
                    ProductionExecutor,
                    "collect_production",
                    autospec=True,
                    side_effect=lambda _self, a: ActionResult(a.id, "SUCCESS", 1),
                ),
                patch.object(task_module, "Engine", side_effect=make_engine),
                patch.object(
                    Engine,
                    "wait_once",
                    autospec=True,
                    side_effect=lambda _self, _t: now.__setitem__(0, now[0] + timedelta(seconds=300)),
                ),
            ):
                task_module.HomePlannerTask._run_plans(task)

                self.assertEqual(scans, 1)
                self.assertEqual(produced, [("1200001", 5)])
                self.assertFalse(store.read().pending)
                eng = created_engines[0]
                eng.state.refresh_all()
                self.assertEqual(scans, 2)
                self.assertEqual(list(eng.ledger.demands), ["rule_1200001"])
                self.assertEqual(eng.ledger.records["rule_1200001"]["remaining"], 0)

    def test_rules_skip_items_already_in_terminal_pending_or_short_term_plan(self):
        with TemporaryDirectory() as tmp:
            plans = PlanStore(Path(tmp) / "plans", Path(tmp) / "progress")
            plans.add_demand(PLAN_ONCE, "1200001", 3, scope="short_term")
            store = TerminalStore(Path(tmp) / "terminal.json")
            with store.edit() as state:
                state.rules[1200001] = Rule(threshold=10, quantity=5, enabled=True, kiln=False)

            task = Mock(config={"额外售价上限": 0}, active_time=Mock(return_value=0.0))
            produced = []

            def fake_scan_inv(_self):
                return {350000: 100, 1200001: 0}

            def fake_scan_fac(_self, _cap=None, *, include_particles=True):
                return {
                    "slots": {"workbench": ("workbench#0:0",)},
                    "capacity": {("workbench", "800001:0"): 5},
                    "buildings": {"workbench": 1},
                    "unavailable": frozenset({"workshop"}),
                }

            def fake_produce(self_exec, action):
                produced.append(action.params["quantity"])
                return ActionResult(action.id, "SUCCESS", action.params["quantity"])

            now = [NOW]
            orig_engine = Engine

            def make_engine(*args, **kwargs):
                kwargs["clock"] = lambda: now[0]
                return orig_engine(*args, **kwargs)

            with (
                patch.object(task_module, "PlanStore", return_value=plans),
                patch.object(task_module, "terminal_store", store),
                patch.object(task_module, "claim_production_buildings", return_value=True),
                patch.object(HomeReader, "scan_inventory", fake_scan_inv),
                patch.object(HomeReader, "scan_facilities", fake_scan_fac),
                patch.object(ProductionExecutor, "before_action", return_value=None),
                patch.object(ProductionExecutor, "leave_buildings", return_value=None),
                patch.object(ProductionExecutor, "produce", fake_produce),
                patch.object(ProductionExecutor, "read_remaining", return_value=0),
                patch.object(
                    ProductionExecutor,
                    "collect_production",
                    autospec=True,
                    side_effect=lambda _self, a: ActionResult(a.id, "SUCCESS", 1),
                ),
                patch.object(task_module, "Engine", side_effect=make_engine),
                patch.object(
                    Engine,
                    "wait_once",
                    autospec=True,
                    side_effect=lambda _self, _t: now.__setitem__(0, now[0] + timedelta(seconds=30)),
                ),
            ):
                task_module.HomePlannerTask._run_plans(task)

            self.assertEqual(produced, [3])
