"""tools/sync_game_update.py 的单元测试（不访问网络）。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import sync_game_update as tool
from tools.game_cdn import RELEASES, Release


def _write_manifest(root: Path, relative: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"manifest")


class SyncGameUpdateTests(unittest.TestCase):
    def test_parse_version_spec_supports_unified_and_split_texture_versions(self):
        self.assertEqual(tool.parse_version_spec("36073714"), tool.ReleaseSpec("36073714", "36073714", "cli"))
        self.assertEqual(tool.parse_version_spec("36013498:35950337"), tool.ReleaseSpec("36013498", "35950337", "cli"))
        for bad in ("", "abc", "123:abc", "1:2:3", "../123"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                tool.parse_version_spec(bad)

    def test_detect_install_release_handles_cn_jp_tw_and_split_packages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # CN split packages (table 36013498, texture 35950337)
            cn_root = root / "CNGame"
            _write_manifest(
                cn_root, "AzurPromilia_Data/.res/raw_base_package/ManifestFiles/00_raw_base_package_36013498.bytes"
            )
            _write_manifest(
                cn_root,
                "AzurPromilia_Data/.res/raw_streaming_package/ManifestFiles/00_raw_streaming_package_36013498.bytes",
            )
            _write_manifest(
                cn_root, "AzurPromilia_Data/.res/default_package/ManifestFiles/00_default_package_35950337.bytes"
            )
            server, spec = tool.detect_install_release(cn_root)
            self.assertEqual(server, "cn")
            self.assertEqual((spec.version, spec.texture_version), ("36013498", "35950337"))

            # JP unified packages with fallback to StreamingAssets for default_package
            jp_root = root / "AZUPRO_JP"
            _write_manifest(
                jp_root,
                "AzurPromiliaJP_Data/.res/raw_base_package/ManifestFiles/0release_raw_base_package_36073714.bytes",
            )
            _write_manifest(
                jp_root,
                "AzurPromiliaJP_Data/.res/raw_streaming_package/ManifestFiles/0release_raw_streaming_package_36073714.bytes",
            )
            _write_manifest(
                jp_root,
                "AzurPromiliaJP_Data/StreamingAssets/.res/default_package/0release_default_package_3075915.bytes",
            )
            server, spec = tool.detect_install_release(jp_root)
            self.assertEqual(server, "jp")
            self.assertEqual((spec.version, spec.texture_version), ("36073714", "3075915"))

            # TW under AzurPromilia_Data with 0release prefix
            tw_root = root / "TWGame" / "AzurPromilia_Data"
            for pkg in ("raw_base_package", "raw_streaming_package", "default_package"):
                _write_manifest(tw_root, f".res/{pkg}/ManifestFiles/0release_{pkg}_36053139.bytes")
            server, spec = tool.detect_install_release(tw_root)
            self.assertEqual(server, "tw")
            self.assertEqual((spec.version, spec.texture_version), ("36053139", "36053139"))

    def test_detect_install_release_rejects_mismatched_table_versions_or_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "BadGame"
            _write_manifest(
                root, "AzurPromiliaJP_Data/.res/raw_base_package/ManifestFiles/0release_raw_base_package_100.bytes"
            )
            _write_manifest(
                root,
                "AzurPromiliaJP_Data/.res/raw_streaming_package/ManifestFiles/0release_raw_streaming_package_200.bytes",
            )
            _write_manifest(
                root, "AzurPromiliaJP_Data/.res/default_package/ManifestFiles/0release_default_package_200.bytes"
            )
            with self.assertRaisesRegex(ValueError, "不一致"):
                tool.detect_install_release(root)

            _write_manifest(
                root, "AzurPromiliaJP_Data/.res/raw_base_package/ManifestFiles/0release_raw_base_package_200.bytes"
            )
            with self.assertRaisesRegex(ValueError, "预期前缀"):
                tool.detect_install_release(root, server="cn")

    def test_resolve_target_releases_precedence_cli_over_install_over_pinned(self):
        with tempfile.TemporaryDirectory() as tmp:
            jp_root = Path(tmp) / "AZUPRO_JP"
            for pkg in ("raw_base_package", "raw_streaming_package", "default_package"):
                _write_manifest(jp_root, f"AzurPromiliaJP_Data/.res/{pkg}/ManifestFiles/0release_{pkg}_36073714.bytes")
            resolved = tool.resolve_target_releases(
                cli_specs={"cn": "36013498:35950337", "jp": None, "tw": None},
                install_args=[str(jp_root)],
                pinned={
                    "cn": Release("https://cn", "00", "1", "1", "chs"),
                    "jp": Release("https://jp", "0release", "2", "2", "jp"),
                    "tw": Release("https://tw", "0release", "3", "3", "cht"),
                },
            )
            self.assertEqual((resolved["cn"].version, resolved["cn"].texture_version), ("36013498", "35950337"))
            self.assertEqual((resolved["jp"].version, resolved["jp"].texture_version), ("36073714", "36073714"))
            self.assertEqual((resolved["tw"].version, resolved["tw"].texture_version), ("3", "3"))

            overridden = tool.resolve_target_releases(
                cli_specs={"cn": None, "jp": "999:888", "tw": None},
                install_args=[f"jp={jp_root}"],
                pinned=RELEASES,
            )
            self.assertEqual((overridden["jp"].version, overridden["jp"].texture_version), ("999", "888"))

    def test_update_pinned_releases_rewrites_only_changed_entries_cleanly(self):
        sample = (
            '"""header"""\n'
            "from dataclasses import dataclass\n"
            "\n"
            "RELEASES = {\n"
            '    "cn": Release("https://prod-patch-all-p3-cn.manjuu.com/project-3/chs/windows", "00", "10", "9", "chs"),\n'
            '    "jp": Release("https://pjs-static.azurpromilia.jp/project-3/jp/windows", "0release", "20", "19", "jp"),\n'
            '    "tw": Release(\n'
            '        "https://l1-prod-patch-all-p3-cht.jimi-global.com/project-3/cht/windows",\n'
            '        "0release",\n'
            '        "30",\n'
            '        "30",\n'
            '        "cht",\n'
            "    ),\n"
            "}\n"
            "\n"
            "TAIL = 1\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "game_cdn.py"
            path.write_text(sample, encoding="utf-8", newline="\n")
            changed = tool.update_pinned_releases(
                path,
                {
                    "cn": tool.ReleaseSpec("36013498", "35950337"),
                    "jp": tool.ReleaseSpec("36073714", "36073714"),
                    "tw": tool.ReleaseSpec("36053139", "36053139"),
                },
            )
            self.assertTrue(changed)
            text = path.read_text(encoding="utf-8")
            self.assertIn("TAIL = 1", text)
            self.assertIn('"36013498", "35950337"', text)
            self.assertIn('"36073714", "36073714"', text)
            self.assertIn('"36053139",\n        "36053139",', text)
            self.assertFalse(
                tool.update_pinned_releases(
                    path,
                    {
                        "cn": tool.ReleaseSpec("36013498", "35950337"),
                        "jp": tool.ReleaseSpec("36073714", "36073714"),
                        "tw": tool.ReleaseSpec("36053139", "36053139"),
                    },
                )
            )

    def test_collect_ocr_errors_reports_all_mismatches_without_stopping_on_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            lang_dir = Path(tmp)
            (lang_dir / "home_production.json").write_text(
                json.dumps(
                    {
                        "prefer_low_quality": {"ja_JP": {"pattern": "低品質食材を優先"}},
                        "prefer_high_quality": {"ja_JP": {"pattern": "高品質食材を優先"}},
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            with patch.object(tool.sync_game_text, "LANG", lang_dir):
                errors = tool._collect_ocr_errors(
                    {
                        "home_production": {
                            "prefer_low_quality": ["低品質食材優先"],
                            "prefer_high_quality": ["高品質食材優先"],
                        }
                    },
                    {},
                    "ja_JP",
                )
            self.assertEqual(len(errors), 2)
            self.assertTrue(any("prefer_low_quality" in e for e in errors))
            self.assertTrue(any("prefer_high_quality" in e for e in errors))

    def test_survey_preflight_only_allows_planned_label_updates(self):
        labels = {"retry": {"zh_TW": {"string": "舊按鈕"}}, "tier": {"zh_TW": {"string": "影IV"}}}
        samples = {"abyss_survey": {"retry": ["重新挑戰本間"], "tier": ["塑流圜影V"]}}
        with tempfile.TemporaryDirectory() as tmp, patch.object(tool.sync_game_text, "LANG", Path(tmp)):
            path = Path(tmp) / "abyss_survey.json"
            path.write_text(json.dumps(labels), encoding="utf-8")
            self.assertEqual(len(tool._collect_ocr_errors(samples, {}, "zh_TW")), 2)
            (error,) = tool._collect_ocr_errors(samples, {}, "zh_TW", write_text=True)
            self.assertIn("abyss_survey.tier", error)
            self.assertEqual(json.loads(path.read_bytes()), labels)

    def test_raid_preflight_allows_stage_updates_only_when_writing_text(self):
        labels = {"stage_old": {"zh_CN": {"string": "下架副本"}}, "title": {"zh_CN": {"string": "旧标题"}}}
        samples = {"crisis_raid": {"stage_10101": ["新副本"], "title": ["危机讨伐"]}}
        with tempfile.TemporaryDirectory() as tmp, patch.object(tool.sync_game_text, "LANG", Path(tmp)):
            path = Path(tmp) / "crisis_raid.json"
            path.write_text(json.dumps(labels), encoding="utf-8")
            self.assertTrue(tool._collect_ocr_errors(samples, {}, "zh_CN"))
            self.assertEqual(tool._collect_ocr_errors(samples, {}, "zh_CN", write_text=True), [])
            self.assertEqual(json.loads(path.read_bytes()), labels)
            labels["title"]["zh_CN"] = {"pattern": ".*"}
            path.write_text(json.dumps(labels), encoding="utf-8")
            self.assertTrue(tool._collect_ocr_errors(samples, {}, "zh_CN", write_text=True))

    def test_main_blocks_write_when_ocr_preflight_fails(self):
        failed = [
            tool.ServerPreflight(
                server="jp",
                spec=tool.ReleaseSpec("36073714", "36073714", "cli"),
                previous=tool.ReleaseSpec("35107086", "3510739", "pinned"),
                manifest_assets=10,
                changed_names={},
                changed_examples={},
                ocr_errors=("ja_JP home_production.prefer_low_quality 无法匹配",),
                evolution_changes=0,
            )
        ]
        with (
            patch.object(tool, "preflight_updates", return_value=failed),
            patch.object(tool, "update_pinned_releases") as pin,
            patch.object(tool, "execute_write_pipeline") as execute,
        ):
            code = tool.main(["--server", "jp", "--jp", "36073714", "--write"])
        self.assertEqual(code, 1)
        pin.assert_not_called()
        execute.assert_not_called()

    def test_execute_write_pipeline_orders_cn_assets_before_planner_and_text(self):
        calls: list[list[str]] = []
        with patch.object(tool, "_run_subprocess", side_effect=lambda args: calls.append(list(args))):
            tool.execute_write_pipeline(
                ("cn", "jp", "tw"), tool.ALL_STEPS, cache=Path("cache/game_cdn"), run_tests=True
            )
        self.assertEqual(
            [c[0] for c in calls],
            [
                "tools/extract_home.py",
                "tools/home/build_planner_data.py",
                "tools/extract_maps.py",
                "tools/extract_char_portraits.py",
                "tools/sync_game_text.py",
                "tools/i18n.py",
                "tools/i18n.py",
                "-m",
            ],
        )

    def test_execute_write_pipeline_skips_cn_assets_for_jp_only_update(self):
        calls: list[list[str]] = []
        with patch.object(tool, "_run_subprocess", side_effect=lambda args: calls.append(list(args))):
            tool.execute_write_pipeline(("jp",), tool.ALL_STEPS, cache=Path("cache/game_cdn"), run_tests=False)
        self.assertEqual(
            calls,
            [
                ["tools/sync_game_text.py", "--server", "jp", "--cache", "cache\\game_cdn", "--write"]
                if Path("cache/game_cdn").as_posix() != str(Path("cache/game_cdn"))
                else ["tools/sync_game_text.py", "--server", "jp", "--cache", "cache/game_cdn", "--write"],
                ["tools/i18n.py", "format"],
                ["tools/i18n.py", "compile", "--strict-format"],
            ],
        )


if __name__ == "__main__":
    unittest.main()
