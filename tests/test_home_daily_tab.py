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
from src.data.home_orders import SALE_PRICES, TERMINAL_RECIPES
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

    def test_five_independent_steps_and_crop_ratios(self):
        tab = self.tab
        self.assertIn([HomeDailyTab.__module__, HomeDailyTab.__name__], config["custom_tabs"])
        self.assertEqual(tab.tabs.keys(), ["自动买种子", "调整耕作小屋", "家园订单", "制作", "出售"])
        for key in tab._pages:
            tab.tabs.item(key).click()
            self.app.processEvents()
            self.assertTrue(tab.switches[key].isVisible())
            tab.switches[key].click()
            self.assertTrue(self.task.config[key])
        self.assertEqual({k: v.value() for k, v in tab.limits.items()}, dict.fromkeys(SHOP_SEEDS, 1000))
        tab.limits["派派种子"].setValue(0)
        self.assertEqual(self.task.config["派派种子"], 0)
        tab.tabs.item("调整耕作小屋").click()
        self.assertEqual({name: box.value() for name, box in tab.ratios.items()}, HOME_DEFAULTS["产物比例"])
        self.assertEqual(set(tab.ratios), {name.removesuffix("种子") for name in SHOP_SEEDS})
        self.assertTrue(all(box.isVisible() for box in tab.ratios.values()))
        tab.ratios["月麻"].setValue(8)
        tab.ratios["派派"].setValue(0)
        self.assertEqual(self.task.config["产物比例"], HOME_DEFAULTS["产物比例"] | {"月麻": 8, "派派": 0})
        self.assertEqual(self.task.config["月麻种子"], 1000)

    def test_refresh_orders_follows_ordinary_switch_and_account(self):
        tab = self.tab
        tab.tabs.item("家园订单").click()
        submit = tab.switches["提交普通订单"]
        refresh = tab.switches["刷新材料不足订单"]
        self.assertFalse(refresh.isVisible())
        tab.account.setCurrentIndex(tab.account.findText("first"))
        submit.click()
        self.assertTrue(refresh.isVisible())
        self.assertFalse(refresh.isChecked())
        refresh.click()
        self.assertTrue(HomeSettings.read(tab._config).refresh_ordinary)
        tab.account.setCurrentIndex(tab.account.findText("second"))
        self.assertFalse(refresh.isVisible())
        self.assertFalse(refresh.isChecked())
        tab.account.setCurrentIndex(tab.account.findText("first"))
        self.assertTrue(refresh.isVisible())
        self.assertTrue(refresh.isChecked())
        submit.click()
        self.assertFalse(refresh.isVisible())
        self.assertFalse(HomeSettings.read(tab._config).refresh_ordinary)

    def test_add_reserve_move_and_remove_recipe_and_save_time(self):
        tab = self.tab
        tab.tabs.item("制作").click()
        tab.switches["制作"].click()
        self.assertFalse(tab.switches["仅涨价时出售"].isVisible())
        self.assertIsNone(HomeSettings.read(self.task.config).policy)
        tab.tabs.item("出售").click()
        tab.switches["出售"].click()
        self.assertTrue(tab.switches["仅涨价时出售"].isVisible())
        self.assertFalse(tab.choice.isVisible())
        self.assertTrue(tab.switches["仅涨价时出售"].isChecked())
        self.assertTrue(tab.switches["定时收菜出售"].isChecked())
        self.assertTrue(tab.sale_minutes.isEnabled())
        self.assertEqual(tab.sale_minutes.value(), 30)
        self.assertEqual(tab._config["出售清单"], HOME_DEFAULTS["出售清单"])
        tab.switches["定时收菜出售"].click()
        self.assertFalse(tab.sale_minutes.isEnabled())
        tab.switches["定时收菜出售"].click()
        self.assertTrue(tab.sale_minutes.isEnabled())
        tab.sale_minutes.setValue(75)
        self.assertEqual(self.task.config["提前出售分钟数"], 75)
        self.assertNotIn("等待回访时关闭游戏", tab.switches)
        self.assertNotIn("关闭游戏等待分钟数", self.task.default_config)
        initial = len(HOME_DEFAULTS["出售清单"])
        self.assertEqual(tab.sale_rows.count(), initial)
        self.assertTrue(tab.sale_choice.select_key(300000))
        tab.sale_add_button.click()
        self.assertEqual(tab.sale_rows.count(), initial + 1)
        self.assertIsNone(tab.sale_rows.itemAt(initial).widget().findChild(NumberBox))
        tab._move(initial, -1, "出售清单")
        self.assertEqual(HomeSettings.read(self.task.config).sale_items[initial - 1], 300000)
        self.assertEqual(self.task.config["制作清单"], HOME_DEFAULTS["制作清单"])
        tab._move(initial - 1, 0, "出售清单")
        self.assertEqual(self.task.config["出售清单"], HOME_DEFAULTS["出售清单"])
        tab.tabs.item("制作").click()
        self.assertFalse(tab.sale_choice.isVisible())
        self.assertEqual(tab.rows.count(), 2)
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

    def test_all_terminal_recipes_are_selectable_without_changing_sale_choices(self):
        tab = self.tab
        tab.tabs.item("制作").click()
        tab.switches["制作"].click()
        configured = {row["item"] for row in HOME_DEFAULTS["制作清单"]}
        self.assertEqual(
            {tab.choice.itemData(i) for i in range(tab.choice.count())}, TERMINAL_RECIPES.keys() - configured
        )
        memories = (1810001, 1810002, 1810003)
        for item in memories:
            self.assertTrue(tab.choice.select_key(item))
            tab.add_button.click()
        self.assertEqual(HomeSettings.read(self.task.config).crafts[-3:], tuple((item, 0) for item in memories))
        tab.tabs.item("出售").click()
        self.assertEqual(self.task.config["出售清单"], HOME_DEFAULTS["出售清单"])
        listed = {row["item"] for row in HOME_DEFAULTS["出售清单"]}
        self.assertEqual(
            {tab.sale_choice.itemData(i) for i in range(tab.sale_choice.count())}, SALE_PRICES.keys() - listed
        )

    def test_account_changes_do_not_override_global_or_other_account(self):
        tab = self.tab
        tab.account.setCurrentIndex(tab.account.findText("first"))
        tab.limits["红茄种子"].setValue(10)
        tab.ratios["红茄"].setValue(17)
        tab.sale_minutes.setValue(45)
        tab.tabs.item("出售").click()
        tab._move(0, 0, "出售清单")
        self.assertEqual(AccountScope.load("first").config_for(self.task)["出售清单"], HOME_DEFAULTS["出售清单"][1:])
        self.assertEqual(self.task.config["出售清单"], HOME_DEFAULTS["出售清单"])
        self.assertEqual(AccountScope.load("first").config_for(self.task)["红茄种子"], 10)
        self.assertEqual(AccountScope.load("first").config_for(self.task)["提前出售分钟数"], 45)
        self.assertEqual(self.task.config["红茄种子"], 1000)
        tab.account.setCurrentIndex(tab.account.findText("second"))
        self.assertEqual(tab.ratios["红茄"].value(), 6)
        self.assertEqual(tab.limits["红茄种子"].value(), 1000)
        self.assertEqual(tab.sale_minutes.value(), 30)
        self.assertEqual(tab._config["出售清单"], HOME_DEFAULTS["出售清单"])
        tab.account.setCurrentIndex(tab.account.findText("first"))
        self.assertEqual(tab.limits["红茄种子"].value(), 10)
        self.assertEqual(tab.ratios["红茄"].value(), 17)
        self.assertEqual(tab.sale_minutes.value(), 45)
        self.assertEqual(tab._config["出售清单"], HOME_DEFAULTS["出售清单"][1:])
        tab.inherit.click()
        self.assertEqual(tab.ratios["红茄"].value(), 6)
        self.assertEqual(tab.limits["红茄种子"].value(), 1000)
        self.assertEqual(tab.sale_minutes.value(), 30)
        self.assertEqual(tab._config["出售清单"], HOME_DEFAULTS["出售清单"])
        self.assertFalse(store.get_account_task_overrides("first", "HomeDailyTask"))
