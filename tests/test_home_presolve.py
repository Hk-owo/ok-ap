"""Check the shipped catalog against live data without regenerating it in tests."""

import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from src.home import planner
from src.home.optimization import load_catalog, presolve


class CatalogTests(unittest.TestCase):
    def setUp(self):
        catalog = load_catalog()
        assert catalog is not None
        self.catalog = catalog
        self.a = catalog.arrays

    def test_immutable_and_cached(self):
        self.assertIs(load_catalog(), self.catalog)
        self.assertEqual(self.catalog.table_sha256, planner._table_hash())
        for array in self.a.values():
            with self.assertRaises(ValueError):
                array.setflags(write=True)

    def test_missing_stale_and_corrupt(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "data"
            folder.mkdir()
            meta = "home_planner_meta.json"
            original = (presolve.ASSETS / "data" / meta).read_bytes()
            with (
                patch.object(presolve, "ASSETS", Path(tmp)),
                patch.object(presolve, "source_hash", return_value=self.catalog.source_sha256) as source,
            ):
                for case in ("missing", "stale", "corrupt"):
                    if case == "stale":
                        (folder / meta).write_bytes(original)
                        source.return_value = "stale"
                    elif case == "corrupt":
                        source.return_value = self.catalog.source_sha256
                        (folder / "home_planner.npz").write_bytes(b"bad")
                    with self.assertLogs(presolve.__name__, level="WARNING"):
                        self.assertIsNone(load_catalog.__wrapped__())
        with patch.object(planner, "_catalog", return_value=None), patch.object(planner, "_food_cache", {}):
            self.assertEqual(planner._mill_input.__wrapped__(353006).item.item_id, 301000)
            key = next(iter(planner.FOOD_PRIORITIES))
            self.assertEqual(planner._food_choices(key), planner._expand_food(key))
            self.assertEqual(planner._item_closure.__wrapped__(key), planner._expand_closure(key))

    def test_full_catalog_matches_live_expansion(self):
        self.assertIs(planner._catalog(), self.catalog)
        with patch.object(planner, "_food_cache", {}):
            for k in self.catalog.item_ids:
                for kiln in (False, True):
                    for target in (False, True):
                        self.assertEqual(
                            self.catalog.closure(k, kiln, target), planner._expand_closure(k, kiln, target=target)
                        )
                if k in planner.TERMINAL_RECIPES:
                    self.assertEqual(planner._mill_input(k), planner._find_mill_input(k))
                    self.assertEqual(planner._food_choices(k), planner._expand_food(k))
                    expected = list(planner._variants(k, planner.TERMINAL_RECIPES[k], None))
                elif k in planner.EQUIPMENT_TARGETS_BY_ID:
                    expected = [
                        v for c in planner.EQUIPMENT_TARGETS_BY_ID[k].candidates for v in planner._forge_parts(c.recipe)
                    ]
                else:
                    continue
                row = self.catalog.index[k]
                lo, hi = self.a["variant_ptr"][row : row + 2]
                actual = []
                for col in range(lo, hi):
                    start, end = self.a["input_ptr"][col : col + 2]
                    actual.append(tuple(map(tuple, self.a["inputs"][start:end].tolist())))
                self.assertEqual(actual, expected, k)

    def test_matrix_and_profiles(self):
        a = self.a
        np.testing.assert_array_equal(
            np.diff(a["indptr"]), np.bincount(a["rows"], minlength=len(self.catalog.item_ids))
        )
        columns = [Counter() for _ in a["output_row"]]
        for i, j, v in zip(a["rows"], a["cols"], a["vals"], strict=True):
            columns[j][self.catalog.item_ids[i]] += int(v)
        for col, row in enumerate(a["output_row"]):
            expected = Counter({self.catalog.item_ids[row]: 1})
            start, end = a["input_ptr"][col : col + 2]
            for key, qty in a["inputs"][start:end].tolist():
                expected[key] -= qty
            self.assertEqual(columns[col], expected)
        scaled = abs(a["vals"]) * a["row_scale"][a["rows"]] * a["col_scale"][a["cols"]]
        maxima = np.zeros(len(columns))
        np.maximum.at(maxima, a["cols"], scaled)
        np.testing.assert_allclose(maxima, 1)
        self.assertAlmostEqual(float(a["eta"] * a["spectral_norm"]), 0.999)
        self.assertTrue(np.all(np.diff(a["cpm_seconds"], axis=2) <= 0))
        np.testing.assert_allclose(a["bottleneck_weight"].sum(axis=-1), a["critical_depth"] > 0)
        row = self.catalog.index[350006]
        lo, hi = a["variant_ptr"][row : row + 2]
        self.assertEqual(hi - lo, 2)
        self.assertEqual(a["fold_steps"][1, lo:hi].tolist(), [1, 2])
        basis = a["pareto_cols"][a["pareto_ptr"][1] :]
        self.assertIn(lo, basis)
        self.assertNotIn(lo + 1, basis)
        kiln = self.catalog.buildings.index("elemental_kiln")
        mask = np.unpackbits(a["building_affected"][:, kiln], axis=-1, bitorder="little")
        self.assertEqual(mask[:, row].tolist(), [0, 1])
