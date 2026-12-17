from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from src.home.planning.execution import merchandise as shop
from src.home.production import BatchUnconfirmed, InsufficientMaterials


def recipe(key):
    option = SimpleNamespace(item=SimpleNamespace(item_id=1), count=2)
    return SimpleNamespace(
        name=str(key),
        products=[SimpleNamespace(item=SimpleNamespace(item_id=key))],
        ingredients=[SimpleNamespace(options=[option])],
    )


class MerchandiseTests(TestCase):
    def setUp(self):
        self.panel = Mock()
        self.panel.start_batch.side_effect = lambda r, n, **kw: SimpleNamespace(quantity=n)
        self.limits = Mock()
        self.limits.limit.return_value = 100
        self.high, self.low = recipe(2), recipe(3)
        self.offers = [(40, 2, self.low), (100, 3, self.high)]
        for name, value in (("find_recipe_cards", [Mock()]), ("marked", True), ("price", 100)):
            stub = patch.object(shop, name, return_value=value)
            setattr(self, name, stub.start())
            self.addCleanup(stub.stop)

    def run_fill(self, budget, stock=100, free=4):
        return shop.fill(self.panel, self.offers, {1: stock}, budget, self.limits, 100, free)

    def test_scarce_input_yield_beats_high_unit_price(self):
        self.high.ingredients[0].options[0].count = 10
        self.offers[0] = 60, 2, self.low
        self.price.return_value = 60
        self.assertEqual(self.run_fill(1000, stock=10), 300)
        self.assertEqual([c.args for c in self.panel.start_batch.call_args_list], [(self.low, 5)])

    def test_price_then_fill_remainder(self):
        self.price.side_effect = [100, 40]
        self.assertEqual(self.run_fill(249), 240)
        self.assertEqual([c.args for c in self.panel.start_batch.call_args_list], [(self.high, 2), (self.low, 1)])

    def test_grade_breaks_ties_and_slots_are_finite(self):
        self.offers[0] = 100, 1, self.low
        self.limits.limit.return_value = 2
        self.assertEqual(self.run_fill(100000, free=2), 400)
        self.assertEqual([c.args for c in self.panel.start_batch.call_args_list], [(self.high, 2)] * 2)

    def test_materials_are_shared(self):
        self.assertEqual(self.run_fill(500, stock=5), 200)
        self.panel.start_batch.assert_called_once()

    def test_skip_changed_marker_or_price(self):
        self.marked.side_effect = [False, True]
        self.price.return_value = 41
        self.assertEqual(self.run_fill(300), 0)
        self.panel.start_batch.assert_not_called()

    def test_no_fit_or_space(self):
        self.assertEqual(self.run_fill(39), 0)
        self.assertEqual(self.run_fill(500, free=0), 0)
        self.panel.start_batch.assert_not_called()

    def test_ambiguous_click_never_retried(self):
        self.panel.start_batch.side_effect = BatchUnconfirmed()
        with self.assertRaises(BatchUnconfirmed):
            self.run_fill(500)
        self.panel.start_batch.assert_called_once()

    def test_partial_receipt_and_insufficient_stock(self):
        self.price.side_effect = [100, 40]
        self.panel.start_batch.side_effect = [SimpleNamespace(quantity=1), InsufficientMaterials()]
        self.assertEqual(self.run_fill(500), 100)
        self.assertEqual(self.panel.start_batch.call_count, 2)

    def test_multiple_workshops_share_one_budget_and_material_balance(self):
        from collections import Counter
        from contextlib import nullcontext

        actions = Mock()
        actions.scan_buildings.return_value = ({"workshop": ("workshop#0:0", "workshop#1:0")}, {"workshop": 2}, None)
        actions.production.open_panel.side_effect = lambda *a, **kw: nullcontext(self.panel)
        self.panel.wait_queue.return_value = (object(), 1)
        self.high.tab_id = 1008
        self.high.products[0].count = 1
        self.high.ingredients[0].options[0].item.item_type = 3
        terminal = SimpleNamespace(rules={}, delivery={})
        progress = []
        with (
            patch.object(shop, "HomeInventory") as inventory,
            patch.object(shop, "CRAFTS_BY_BUILDING", {shop.SHOP: {2: self.high}}),
            patch.object(shop, "offers", return_value=self.offers),
        ):
            inventory.return_value.scan.return_value = Counter({1: 20})
            total = shop.run_extra(
                actions, SimpleNamespace(demands={}), terminal, 600, self.limits, 100, progress.append
            )
        self.assertEqual(total, 600)
        self.assertEqual(progress, [300, 600])
        self.assertEqual([c.kwargs["instance"] for c in actions.production.open_panel.call_args_list], [0, 1])
        self.assertEqual([c.args[1] for c in self.panel.start_batch.call_args_list], [3, 3])
