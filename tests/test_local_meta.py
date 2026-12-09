import tempfile
import unittest
from pathlib import Path

from src.core.local_meta import literal_fields, meta_fields, meta_hidden, meta_label


class TestMetaFields(unittest.TestCase):
    def read(self, source):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "meta.py"
            path.write_text(source, encoding="utf-8")
            return meta_fields(path)

    def test_annotation_without_value_does_not_replace_meta(self):
        fields = self.read('META = {"name": "战斗方案"}\nMETA: dict\n')
        self.assertEqual(meta_label(fields, "fallback"), "战斗方案")

    def test_annotation_without_value_does_not_replace_label(self):
        fields = self.read('META = {"name": "路线名称"}\nMETA["name"]: str\n')
        self.assertEqual(meta_label(fields, "fallback"), "路线名称")

    def test_annotation_without_value_does_not_replace_nested_route(self):
        fields = self.read('META = {"gather": {"name": "采集"}}\nMETA["gather"]: dict\n')
        self.assertEqual(meta_label(literal_fields(fields["gather"]), "gather"), "采集")

    def test_annotation_with_value_still_assigns_without_executing_source(self):
        fields = self.read('META: dict = {"name": "旧名称"}\nMETA["name"]: str = "新名称"\nraise RuntimeError\n')
        self.assertEqual(meta_label(fields, "fallback"), "新名称")

    def test_declaration_without_existing_metadata_uses_fallback(self):
        fields = self.read("META: dict\n")
        self.assertEqual(meta_label(fields, "fallback"), "fallback")

    def test_explicit_none_assignment_is_not_a_bare_annotation(self):
        fields = self.read('META = {"name": "旧名称"}\nMETA: dict | None = None\n')
        self.assertEqual(meta_label(fields, "fallback"), "fallback")

    def test_meta_hidden_checks_literal_true(self):
        self.assertTrue(meta_hidden(self.read('META = {"name": "隐藏", "hidden": True}\n')))
        self.assertTrue(meta_hidden(self.read('META = {"name": "隐藏"}\nMETA["hidden"] = True\n')))
        self.assertFalse(meta_hidden(self.read('META = {"name": "显示", "hidden": False}\n')))
        self.assertFalse(meta_hidden(self.read('META = {"name": "显示", "hidden": 1}\n')))
        self.assertFalse(meta_hidden(self.read('META = {"name": "显示"}\n')))

    def test_dict_unpacking_follows_runtime_override_order(self):
        self.assertFalse(meta_hidden(self.read('META = {"hidden": True, **{"hidden": False}}\n')))
        self.assertTrue(meta_hidden(self.read('META = {**{"hidden": True}}\n')))
        self.assertEqual(meta_label(self.read('META = {"name": "旧", **{"name": "新"}}\n'), "fallback"), "新")
