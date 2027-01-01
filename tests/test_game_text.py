"""三服文本回归。无缓存时仍可校验全部 OCR 样本和发布用的 i18n_src/MO。"""

import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from src.core.i18n import (
    I18N_OUT_DIR,
    I18N_SRC_DIR,
    SUPPORTED_LOCALES,
    ensure_mo_compiled,
    load_catalogs,
    mo_path_for,
    read_mo,
)
from src.data.game_map import map_catalog
from src.data.home_buildings import HomeBuilding
from src.data.home_forging import EQUIPMENT_OPTION_LABELS, FORGING_OPTION_LABELS
from src.data.home_orders import BACKPACK_ITEMS, ORDER_CATALOG
from src.data.home_recipes import RECIPES_BY_ID
from src.data.lang import get_lang_accessor, get_supported_locales
from tools import sync_game_text as sync
from tools.game_cdn import RELEASES


class GameTextTests(unittest.TestCase):
    def test_ui_and_ocr_share_the_same_five_locales(self):
        self.assertEqual(SUPPORTED_LOCALES, ("zh_CN", "zh_TW", "en_US", "ja_JP", "ko_KR"))
        self.assertEqual(get_supported_locales(), SUPPORTED_LOCALES)
        for path in sync.LANG.glob("*.json"):
            for key, translations in json.loads(path.read_bytes()).items():
                with self.subTest(module=path.name, key=key):
                    self.assertEqual(set(translations), set(SUPPORTED_LOCALES))

    def test_unsupported_locale_cannot_supply_fallback_or_cross_language_matches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "assets" / "lang"
            folder.mkdir(parents=True)
            data = {"prompt": {"xx_XX": {"string": "old"}, "en_US": {"string": "current"}}}
            (folder / "example.json").write_text(json.dumps(data), encoding="utf-8")
            lang = get_lang_accessor("xx_XX")
            lang._repo_root = root
            self.assertEqual(lang.locale, "zh_CN")
            self.assertEqual(lang.example.get("prompt"), "current")
            self.assertEqual(lang.example.matchers_for_all_locales("prompt"), ["current"])

    def test_exact_signed_reference_not_column_number_or_first_language(self):
        resources = Mock(server="tw")
        archive = resources.archive
        archive.languages = ["en", "cht"]
        ref = -8941026277233280095
        archive.get_table.side_effect = [
            Mock(
                names=["title", "words"],
                rows=[
                    {"title": "low", "words": str(ref)},
                    {"title": "missing", "words": "357"},
                    {"title": "empty", "words": "42"},
                ],
            ),
            Mock(rows=[{"id": 42, "value": ""}, {"id": ref, "value": "優先低品質食材"}]),
        ]
        text = sync.GameText(resources)
        self.assertEqual(text.word("low"), "優先低品質食材")
        archive.get_table.assert_called_with("words", "cht")
        for key in ("missing", "empty", "unknown"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, f"cht.*{key}"):
                text.word(key)

    def test_conflicting_names_cannot_silently_replace_a_translation(self):
        names = {}
        sync.add_name(names, "急炽之御", "急熾之御")
        sync.add_name(names, "急炽之御", "急熾之御")
        with self.assertRaisesRegex(ValueError, "急炽之御"):
            sync.add_name(names, "急炽之御", "急熾之禦")

    def test_write_updates_only_selected_locale_and_compiles_once(self):
        names = {"家园": "家園", "种子": "種子"}
        game = Mock(server="tw", version="1")
        game.resources.texture_version = "1"
        game.text.return_value = game.word.return_value = "排除项"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, out = root / "i18n_src", root / "i18n"
            src.mkdir()
            module = src / "home.json"
            module.write_text('{"家园": {"zh_TW": "旧", "en_US": "Home"}}', encoding="utf-8")
            with (
                patch.multiple(sync, I18N_SRC_DIR=src, I18N_OUT_DIR=out),
                patch.object(sync, "fixture_path", return_value=root / "tw.json"),
                patch.object(sync, "game_names", return_value=(names, {}, {})),
                patch.object(sync, "ocr_examples", return_value={}),
                patch.object(sync, "compile_all", wraps=sync.compile_all) as compile_catalogs,
            ):
                sync.sync_text(Mock(version="1"), game, write=True)
                compile_catalogs.assert_called_once_with(src, out)
            self.assertEqual(json.loads(module.read_bytes()), {"家园": {"zh_TW": "家園", "en_US": "Home"}})
            self.assertEqual(json.loads((src / "game_text.json").read_bytes()), {"种子": {"zh_TW": "種子"}})
            self.assertEqual(read_mo(mo_path_for("zh_TW", out)), names)

    def test_failed_ocr_check_leaves_maps_untouched_and_never_replaces_patterns(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sync, "LANG", Path(tmp)):
            path = Path(tmp) / "map_names.json"
            path.write_text('{"a":{"zh_CN":{"string":"家园"},"zh_TW":{"string":""}}}', encoding="utf-8")
            other = Path(tmp) / "map_ui.json"
            other.write_text('{"locked":{"zh_TW":{"pattern":"未解鎖"}}}', encoding="utf-8")
            original = path.read_bytes()
            rule = other.read_bytes()
            samples = {"map_names": {"a": ["家園"]}, "map_ui": {"locked": ["未啟動"]}}
            with self.assertRaisesRegex(ValueError, "map_ui.locked"):
                sync.check_ocr(samples, "zh_TW", write_labels=True)
            self.assertEqual(path.read_bytes(), original)
            samples["map_ui"]["locked"] = ["未解鎖"]
            sync.check_ocr(samples, "zh_TW", write_labels=True)
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data["a"], {"zh_CN": {"string": "家园"}, "zh_TW": {"string": "家園"}})
            self.assertEqual(other.read_bytes(), rule)

    def test_survey_uses_numeric_order_and_keeps_same_name_forms(self):
        game = Mock(server="tw")
        pets = {
            100: {"iconographyshow": 1, "iconographyNum": 12, "iconographyNumSuffix": "A"},
            101: {"iconographyshow": 0, "iconographyNum": 0, "iconographyNumSuffix": ""},
            102: {"iconographyshow": 1, "iconographyNum": 12, "iconographyNumSuffix": ""},
            103: {"iconographyshow": 1, "iconographyNum": 2, "iconographyNumSuffix": ""},
        }
        game.index.return_value = pets
        game.text.side_effect = lambda table, key: {100: "苗雞", 102: "苗雞", 103: "蓬尾狐"}[key]
        with tempfile.TemporaryDirectory() as tmp, patch.object(sync, "ROOT", Path(tmp)):
            path = Path(tmp) / "assets/kibo/survey_tw.json"
            sync.sync_survey(game, write=True)
            self.assertEqual(json.loads(path.read_bytes()), [["2", "蓬尾狐"], ["12", "苗雞"], ["12A", "苗雞"]])
            before = path.read_bytes()
            pets[100]["iconographyNumSuffix"] = "B"
            with self.assertRaisesRegex(ValueError, "图鉴有变"):
                sync.sync_survey(game, write=False)
            pets[100]["iconographyNumSuffix"] = ""
            with self.assertRaisesRegex(ValueError, "编号重复"):
                sync.sync_survey(game, write=True)
            self.assertEqual(path.read_bytes(), before)

    def test_survey_sync_only_writes_whole_labels_for_selected_locale(self):
        labels = {
            "codex": {"ja_JP": {"string": "旧"}, "zh_CN": {"string": "星临图志"}},
            "skill": {"ja_JP": {"pattern": r"(.+)のアクティブスキルを(\d+)回発動する"}},
            "house": {"ja_JP": {"pattern": r"キボ小屋(\d+)号"}},
        }
        cases = {
            "codex": ["キボ図鑑"],
            "skill": ["シュネルフのアクティブスキルを3回発動する"],
            "house": ["キボ小屋12号"],
        }
        with tempfile.TemporaryDirectory() as tmp, patch.object(sync, "LANG", Path(tmp)):
            path = Path(tmp) / "kibo_survey.json"
            path.write_text(json.dumps(labels), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "kibo_survey.codex"):
                sync.check_ocr({"kibo_survey": cases}, "ja_JP")
            sync.check_ocr({"kibo_survey": cases}, "ja_JP", write_labels=True)
            labels["codex"]["ja_JP"]["string"] = "キボ図鑑"
            self.assertEqual(json.loads(path.read_bytes()), labels)
            with self.assertRaisesRegex(ValueError, "kibo_survey.skill"):
                sync.check_ocr({"kibo_survey": {**cases, "skill": ["別の目標"]}}, "ja_JP", write_labels=True)

    def test_pinned_tables_match_checked_in_data_when_cached(self):
        with patch("tools.game_cdn.requests.get", side_effect=unittest.SkipTest("本机没有该服解包缓存")):
            for server in sync.LOCALES:
                with self.subTest(server=server):
                    sync.main(["--server", server])


class GameLanguageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ensure_mo_compiled(I18N_SRC_DIR, I18N_OUT_DIR)
        all_catalogs = load_catalogs(I18N_SRC_DIR)
        cls.snapshots = {}
        cls.catalogs = {}
        cls.compiled = {}
        for server, locale in sync.LOCALES.items():
            cls.snapshots[server] = json.loads(sync.fixture_path(server).read_text(encoding="utf-8"))
            cls.catalogs[server] = all_catalogs[locale]
            # gettext 对缺失条目返回 msgid，会使简中和同名日文的漏编译无法被发现。
            cls.compiled[server] = read_mo(mo_path_for(locale, I18N_OUT_DIR))

    def test_client_samples_cover_text_rules_without_locale_fallback(self):
        expected = {path.stem: set(json.loads(path.read_text(encoding="utf-8"))) for path in sync.LANG.glob("*.json")}
        # 距离由游戏按当前坐标计算。
        expected["map_ui"].remove("marker_distance")
        for server, locale in sync.LOCALES.items():
            with self.subTest(server=server):
                snapshot = self.snapshots[server]
                self.assertEqual(snapshot["cn"], RELEASES["cn"].version)
                self.assertEqual(snapshot[server], RELEASES[server].version)
                self.assertEqual(snapshot["texture"], RELEASES[server].texture_version)
                cases = snapshot["examples"]
                self.assertEqual(expected, {module: set(entries) for module, entries in cases.items()})
                self.assertTrue(all(samples for entries in cases.values() for samples in entries.values()))
                sync.check_ocr(cases, locale, exclusions=snapshot["exclusions"])
                lang = get_lang_accessor(locale)
                self.assertTrue(lang.map_ui.marker_distance.fullmatch("120m"))
                (kibo_title,) = cases["kibo_pair"]["title"]
                self.assertEqual(self.catalogs[server]["奇波好伙伴"], kibo_title)
                self.assertEqual(self.compiled[server]["奇波好伙伴"], kibo_title)
                prod = cases["home_production"]
                self.assertIsNone(lang.home_production.prefer_high_quality.fullmatch(prod["prefer_low_quality"][0]))
                self.assertIsNone(lang.home_production.prefer_low_quality.fullmatch(prod["prefer_high_quality"][0]))
                self.assertIsNone(lang.map_ui.kibo_summon.search(cases["map_ui"]["kibo_recall"][0]))
                self.assertIsNone(lang.map_ui.kibo_recall.search(cases["map_ui"]["kibo_summon"][0]))
                unlocked = {"cn": "已激活", "tw": "已啟動", "jp": "解放済み"}[server]
                self.assertIsNone(lang.map_ui.locked.search(unlocked))

    def test_cross_locale_interaction_filter_does_not_block_backpack_names(self):
        # 路线收集会合并所有已支持语言的规则。楼层提示和金麦腿扒千层不能混淆。
        rules = get_lang_accessor("zh_CN").resource_gathering.matchers_for_all_locales("blocked_label")
        for server, catalog in self.catalogs.items():
            with self.subTest(server=server):
                names = [catalog[item.name] for item in BACKPACK_ITEMS.values()]
                self.assertEqual([name for name in names if any(re.search(rule, name) for rule in rules)], [])

    def test_commission_and_compass_names_match_the_menu_and_ocr(self):
        for server in sync.LOCALES:
            for module in ("commission", "home_order"):
                cases = self.snapshots[server]["examples"][module]
                for key, (source,) in self.snapshots["cn"]["examples"][module].items():
                    if key.endswith("_objective") or key == "event_view":
                        continue
                    with self.subTest(server=server, key=key):
                        self.assertEqual(self.catalogs[server][source], cases[key][0])
                        self.assertEqual(self.compiled[server][source], cases[key][0])

    def test_map_names_match_both_the_route_menu_and_ocr(self):
        expected = {}
        for area in map_catalog().values():
            expected[f"area_{area.id}"] = area.name
            expected.update({f"waypoint_{wp.id}": wp.name for wp in area.waypoints})
        labels = get_lang_accessor("zh_CN").map_names
        for server, snapshot in self.snapshots.items():
            names = snapshot["examples"]["map_names"]
            self.assertEqual(names.keys(), expected.keys())
            for key, source in expected.items():
                with self.subTest(server=server, key=key):
                    self.assertEqual(labels.get(key), source)
                    self.assertEqual(self.catalogs[server][source], names[key][0])
                    self.assertEqual(self.compiled[server][source], names[key][0])
                    self.assertIn(names[key][0], labels.matchers_for_all_locales(key))

    def test_home_names_include_graded_items_recipes_buildings_and_forge_labels(self):
        required = (
            {item.name for item in BACKPACK_ITEMS.values()}
            | {order.name for order in ORDER_CATALOG.values()}
            | {recipe.name for recipe in RECIPES_BY_ID.values()}
            | {product.item.name for recipe in RECIPES_BY_ID.values() for product in recipe.products}
            | {building.display_name for building in HomeBuilding}
            | set(EQUIPMENT_OPTION_LABELS.values())
            | set(FORGING_OPTION_LABELS.values())
        )
        for server, po in self.catalogs.items():
            with self.subTest(server=server):
                self.assertFalse(required - po.keys())
                self.assertEqual(po, self.compiled[server])
        self.assertFalse({k for k in required if self.catalogs["cn"][k] != k})
        for source, target in {
            "脆心红萝种子": "紅あまダイコンの種",
            "普通脆心红萝种子": "普通の紅あまダイコンの種",
            "奶香薯泥": "クリーミーポテト",
            "普通奶香薯泥": "普通のクリーミーポテト",
            "长风之护 IV": "大気の抱擁 IV",
            "清月果": "ムーンベリー",
            "料理铺": "調理場",
            "珍贵的星结卡": "希少なステラカード",
        }.items():
            self.assertEqual(self.catalogs["jp"][source], target)
        for source, target in {
            "脆心红萝种子": "脆心紅蘿蔔種子",
            "糖心包菜": "糖心高麗菜",
            "普通糖心包菜": "普通糖心高麗菜",
            "奶香薯泥": "乳香薯泥",
            "普通奶香薯泥": "普通奶香薯泥",
            "普通玉米煎饼": "一般玉米煎餅",
            "急炽之御 IV": "急熾之御 IV",
            "强效的喵须草": "強效喵鬚草",
            "织造图谱": "織造圖鑑",
        }.items():
            self.assertEqual(self.catalogs["tw"][source], target)
