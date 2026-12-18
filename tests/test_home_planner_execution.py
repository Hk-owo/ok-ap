import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from src.data.home_orders import TERMINAL_RECIPES
from src.home.planning.execution.buildings import BuildingActions
from src.home.planning.execution.context_builder import plan_sources
from src.home.planning.execution.production_executor import ProductionExecutor
from src.home.planning.execution.terminal import TerminalSession
from src.home.planning.runtime.models import Action, Share
from src.home.planning.runtime.plan_store import PLAN_ONCE, PlanStore
from src.home.planning.runtime.registry import HOME_COLLECT, RANCH_COLLECT
from src.home.production import BatchUnconfirmed
from src.home.terminal import Slot, TerminalState, TerminalStore


class ExecutionContractTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_manual_target_settles_only_confirmed_prefix_without_running_rows(self):
        store = TerminalStore(self.root / "terminal.json")
        item = 350000
        with store.edit() as state:
            state.request(item, 3)
        session = TerminalSession(Mock(), store, store.read(), Mock(products={str(item)}))
        action = Action("mill", "produce", {}, (Share("term_0_350000", 3),))
        session.reserve(item, 2)
        self.assertEqual(store.read().pending[0].remaining, 3)
        session.started(item, 2, action=action)
        self.assertEqual(store.read().pending[0].remaining, 1)
        session.started(item, 1, action=action)
        state = store.read()
        self.assertFalse(state.pending or state.running or state.ingredients or state.uncertain)
        self.assertEqual(state.stock[item], 0)

    def test_restart_scan_and_mixed_slots(self):
        store = TerminalStore(self.root / "terminal.json")
        item = 350000
        index = Mock(products={str(item)})
        with store.edit() as state:
            state.snapshot({})
            state.request(item, 5)
            state.running[item] = 1
            building = next(iter(TERMINAL_RECIPES[item].buildings))
            state.slots.append(Slot(building.value, 0, item, 1, 0, state.updated))
        action = Action("mill", "produce", {}, (Share("other", 2, ("recipe", "ingredient")),))
        session = TerminalSession(Mock(), store, store.read(), index)
        session.started(item, 2, action=action)
        state = store.read()
        self.assertFalse(state.slots)
        self.assertEqual(state.ingredients[action.id], (item, 2))
        session = TerminalSession(Mock(), store, state, index)
        session.inventory = Mock()
        session.inventory.scan.return_value = {item: 1}
        session.scan()
        self.assertEqual(store.read().ingredients[action.id], (item, 1))
        session.collected([action.id], {str(item): 2})
        self.assertEqual(store.read().stock[item], 2)
        self.assertFalse(store.read().ingredients)
        session.inventory.scan.return_value = {item: 3}
        session.scan()
        self.assertFalse(store.read().running)
        self.assertEqual(store.read().pending[0].remaining, 5)

    def test_once_only_transfers_selected_entries(self):
        store = PlanStore(self.root)
        entries = store.add_batch(PLAN_ONCE, {"1": 1, "2": 1, "3": 1, "4": 1}, scope="short_term")
        store.set_enabled(PLAN_ONCE, entries[2].demand_id, False)
        args = TerminalState(), Mock(products={"1", "2", "3"}), store, {}
        path = self.root / "once.json"
        before = path.read_bytes()
        plan_sources(*args)
        self.assertEqual(before, path.read_bytes())
        with patch("src.home.planning.runtime.plan_store.atomic_write", side_effect=OSError) as write:
            with self.assertRaises(OSError):
                plan_sources(*args, consume_once=True)
            write.assert_called_once()
        self.assertEqual(before, path.read_bytes())
        plan_sources(*args, consume_once=True)
        self.assertEqual({e.item for e in store.load_entries(PLAN_ONCE)}, {"3", "4"})

    def test_empty_and_unconfirmed_claims(self):
        for value, expected in ((True, "SUCCESS"), (False, "SUCCESS"), (None, "UNKNOWN")):
            claim = Mock(return_value=value)
            actions = BuildingActions(Mock(), Mock(), {}, claim=claim, ranch_claim=claim)
            for key in (HOME_COLLECT, RANCH_COLLECT):
                self.assertEqual(actions.handlers()[key](Action(*key)).status, expected)

    def test_close_cannot_mask_unconfirmed_start(self):
        nav = Mock()
        nav.close.side_effect = TimeoutError()
        with self.assertRaises(BatchUnconfirmed), ProductionExecutor._close_after(nav):
            raise BatchUnconfirmed("unknown")
        nav.close.assert_called_once()
