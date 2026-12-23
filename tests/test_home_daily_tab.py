import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from ok.ui.qt.kit.inputs import NumberBox
from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtWidgets import QApplication

from src.account import store
from src.account.context import AccountScope
from src.config import config
from src.data.home_orders import SALE_PRICES, output_ids
from src.data.home_seeds import SHOP_SEEDS
from src.gui.home_daily_tab import HomeDailyTab
from src.tasks.daily.home_config import HOME_DEFAULTS, HomeSettings
from src.tasks.onetime.home_daily_task import HomeDailyTask


class HomeDailyGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(["daily", "-platform", "offscreen"])

    def setUp(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(store, "_STORE_PATH", str(folder / "accounts.json")))
        self.enterContext(patch.object(store, "_LEGACY_STORE_PATH", str(folder / "old.json")))
        self.enterContext(patch.object(store, "_CACHE_MTIME", object()))
        self.enterContext(patch.object(store, "_CACHE_DATA", deepcopy(store._EMPTY_STORE)))
        store.sync_account_list_text("first\nsecond")
        self.executor = Mock(current_job=None, current_task=None, exclusive_owner=None)
        self.task = HomeDailyTask(self.executor, Mock(tr=str))
        self.task.config = deepcopy(self.task.default_config)
        self.executor.get_task_by_class.return_value = self.task
        self.tab = HomeDailyTab()
        self.tab.executor = self.executor
        self.tab.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        self.tab.resize(930, 710)
        self.tab.show()
        self.app.processEvents()
        self.addCleanup(self.close)

    def close(self):
        self.tab.close()
        self.tab.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def test_four_independent_steps_and_mutually_exclusive_seeds(self):
        tab = self.tab
        self.assertIn([HomeDailyTab.__module__, HomeDailyTab.__name__], config["custom_tabs"])
        self.assertEqual(tab.tabs.keys(), ["自动买种子", "调整耕作小屋", "家园订单", "制作与出售"])
        for key in tab._pages:
            tab.tabs.item(key).click()
            self.app.processEvents()
            self.assertTrue(tab.switches[key].isVisible())
            tab.switches[key].click()
            self.assertTrue(self.task.config[key])
        self.assertEqual({k: v.value() for k, v in tab.limits.items()}, dict.fromkeys(SHOP_SEEDS, 1000))
        tab.limits["派派种子"].setValue(0)
        self.assertEqual(self.task.config["派派种子"], 0)
        fixed = tab.groups["固定全种"]
        fillers = tab.groups["填充空位"]
        self.assertEqual(len(fixed), 12)
        self.assertEqual(len(fillers), 12)
        self.assertEqual([k for k, v in fixed.items() if v.isChecked()], HOME_DEFAULTS["固定全种"])
        self.assertFalse(fixed["月麻种子"].isEnabled())
        self.assertFalse(fillers["红茄种子"].isEnabled())
        fixed["红茄种子"].click()
        self.assertTrue(fillers["红茄种子"].isEnabled())
        self.assertTrue(fixed["月麻种子"].isEnabled())
        self.assertFalse(fixed["金麦种子"].isEnabled())
        fillers["金麦种子"].click()
        fixed["金麦种子"].click()
        self.assertFalse(fillers["金麦种子"].isEnabled())
        self.assertFalse(fixed["月麻种子"].isEnabled())
        HomeSettings.read(self.task.config)

    def test_add_reserve_move_and_remove_recipe_and_save_time(self):
        tab = self.tab
        tab.tabs.item("制作与出售").click()
        tab.switches["制作与出售"].click()
        self.assertTrue(tab.switches["仅涨价时出售"].isChecked())
        self.assertTrue(tab.switches["定时收菜出售"].isChecked())
        self.assertTrue(tab.sale_minutes.isEnabled())
        self.assertEqual(tab.sale_minutes.value(), 30)
        tab.switches["定时收菜出售"].click()
        self.assertFalse(tab.sale_minutes.isEnabled())
        tab.switches["定时收菜出售"].click()
        self.assertTrue(tab.sale_minutes.isEnabled())
        tab.sale_minutes.setValue(75)
        self.assertEqual(self.task.config["提前出售分钟数"], 75)
        self.assertEqual(tab.rows.count(), 2)
        self.assertTrue(
            all(k in SALE_PRICES for i in range(tab.choice.count()) for k in output_ids(tab.choice.itemData(i)))
        )
        self.assertTrue(tab.choice.select_key(350000))
        tab.add_button.click()
        self.assertEqual(tab.rows.count(), 3)
        child = tab.rows.itemAt(2)
        assert child is not None
        widget = child.widget()
        assert widget is not None
        reserve = widget.findChild(NumberBox)
        assert reserve is not None
        reserve.setValue(12)
        tab._move(2, -1)
        self.assertEqual(HomeSettings.read(self.task.config).crafts[1], (350000, 12))
        tab._move(1, 0)
        self.assertEqual(self.task.config["制作清单"], HOME_DEFAULTS["制作清单"])

    def test_account_changes_do_not_override_global_or_other_account(self):
        tab = self.tab
        tab.account.setCurrentIndex(tab.account.findText("first"))
        tab.limits["红茄种子"].setValue(10)
        tab.sale_minutes.setValue(45)
        self.assertEqual(AccountScope.load("first").config_for(self.task)["红茄种子"], 10)
        self.assertEqual(AccountScope.load("first").config_for(self.task)["提前出售分钟数"], 45)
        self.assertEqual(self.task.config["红茄种子"], 1000)
        tab.account.setCurrentIndex(tab.account.findText("second"))
        self.assertEqual(tab.limits["红茄种子"].value(), 1000)
        self.assertEqual(tab.sale_minutes.value(), 30)
        tab.account.setCurrentIndex(tab.account.findText("first"))
        self.assertEqual(tab.limits["红茄种子"].value(), 10)
        self.assertEqual(tab.sale_minutes.value(), 45)
        tab.inherit.click()
        self.assertEqual(tab.limits["红茄种子"].value(), 1000)
        self.assertEqual(tab.sale_minutes.value(), 30)
        self.assertFalse(store.get_account_task_overrides("first", "HomeDailyTask"))
