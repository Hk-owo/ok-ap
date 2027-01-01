"""一站式核对并同步国服、日服和台服的游戏热更新资源与回归数据。

默认只读预检，不修改仓库文件；确认清单校验和 OCR 规则全部通过后，加 ``--write``
再按依赖顺序更新锁定版本、国服资产（家园、规划器预计算、地图、头像）、三服文本、
奇波图鉴和进化表与 i18n 编译产物。
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.combat.char_factory import CharFactory
from src.core.i18n import I18N_SRC_DIR, load_catalogs
from src.data.char_templates import BUILTIN_CHAR_PORTRAITS_DIR
from src.data.home_buildings import HOME_DIR
from src.data.lang import build_matcher
from tools import extract_char_portraits, extract_maps, sync_game_text
from tools.game_assets import configure_unitypy
from tools.game_cdn import CACHE, RELEASES, GameResources, Release, package_language
from tools.home.buildings import BuildingCatalog
from tools.home.orders import build_orders
from tools.home.recipes import RecipeCatalog
from tools.home.tables import HomeTables

ROOT = Path(__file__).resolve().parents[1]
CDN_FILE = ROOT / "tools" / "game_cdn.py"
SERVERS = tuple(RELEASES)
CN_ASSET_STEPS = ("home", "planner", "maps", "portraits")
ALL_STEPS = (*CN_ASSET_STEPS, "text", "i18n")
REQUIRED_PACKAGES = ("raw_base_package", "raw_streaming_package", "default_package")
REGRESSION_TEST_MODULES = (
    "tests.test_game_cdn",
    "tests.test_game_text",
    "tests.test_extract_home",
    "tests.test_extract_recipes",
    "tests.test_extract_maps",
    "tests.test_char_portraits",
    "tests.test_home_presolve",
    "tests.test_home_buildings",
    "tests.test_sync_game_update",
)
_MANIFEST_RE = re.compile(
    r"^(?P<prefix>[a-zA-Z0-9]+)_(?P<package>raw_base_package|raw_streaming_package|default_package)_(?P<version>[0-9]+)\.bytes$"
)


@dataclass(frozen=True, slots=True)
class ReleaseSpec:
    version: str
    texture_version: str
    source: str = "pinned"

    def label(self) -> str:
        if self.texture_version == self.version:
            return self.version
        return f"{self.version} (tex={self.texture_version})"


@dataclass(frozen=True, slots=True)
class ServerPreflight:
    server: str
    spec: ReleaseSpec
    previous: ReleaseSpec
    manifest_assets: int
    changed_names: dict[str, tuple[str | None, str]]
    changed_examples: dict[str, tuple[list[str] | None, list[str]]]
    ocr_errors: tuple[str, ...]
    evolution_changes: int
    survey_changes: int = 0
    cn_summary: dict[str, object] | None = None


def parse_version_spec(raw: str, *, source: str = "cli") -> ReleaseSpec:
    """解析 ``表版本`` 或 ``表版本:纹理版本``。省略纹理版本时与表版本一致。"""
    parts = raw.strip().split(":")
    if len(parts) not in (1, 2) or any(not re.fullmatch(r"[0-9]+", part) for part in parts):
        raise ValueError(f"无效的版本格式 {raw!r}，请使用纯数字 '表版本' 或 '表版本:纹理版本'")
    version = parts[0]
    texture_version = parts[1] if len(parts) == 2 else version
    return ReleaseSpec(version=version, texture_version=texture_version, source=source)


def _locate_data_dir(install_path: Path) -> Path:
    path = install_path.expanduser()
    if not path.exists():
        raise ValueError(f"游戏目录不存在：{path}")
    if (path / ".res").is_dir() or (path / "StreamingAssets" / ".res").is_dir():
        return path
    for name in ("AzurPromiliaJP_Data", "AzurPromilia_Data"):
        candidate = path / name
        if (candidate / ".res").is_dir() or (candidate / "StreamingAssets" / ".res").is_dir():
            return candidate
    raise ValueError(f"未在 {path} 找到 AzurPromilia*_Data/.res 资源目录")


def _scan_package_manifests(folder: Path, package: str) -> list[tuple[str, str]]:
    if not folder.is_dir():
        return []
    found: list[tuple[str, str]] = []
    for file in sorted(folder.iterdir()):
        if not file.is_file():
            continue
        match = _MANIFEST_RE.fullmatch(file.name)
        if match and match.group("package") == package:
            found.append((match.group("prefix"), match.group("version")))
    return found


def detect_install_release(install_path: Path, *, server: str | None = None) -> tuple[str, ReleaseSpec]:
    """从本地已安装游戏目录的 YooAsset 清单读取区服与表/纹理版本号。"""
    data_dir = _locate_data_dir(install_path)
    prefixes: set[str] = set()
    versions: dict[str, str] = {}
    for package in REQUIRED_PACKAGES:
        candidates = _scan_package_manifests(data_dir / ".res" / package / "ManifestFiles", package)
        if not candidates:
            candidates = _scan_package_manifests(data_dir / "StreamingAssets" / ".res" / package, package)
        if not candidates:
            raise ValueError(f"目录 {data_dir} 缺少 {package} 清单文件")
        prefix, version = max(candidates, key=lambda item: (int(item[1]), item[1]))
        prefixes.add(prefix)
        versions[package] = version

    if len(prefixes) != 1:
        raise ValueError(f"目录 {data_dir} 存在多个清单前缀：{sorted(prefixes)}")
    (prefix,) = prefixes
    if versions["raw_base_package"] != versions["raw_streaming_package"]:
        raise ValueError(
            f"目录 {data_dir} 的字符串池版本 {versions['raw_base_package']} "
            f"与配置表版本 {versions['raw_streaming_package']} 不一致"
        )

    detected = server
    if detected is None:
        if prefix == "00":
            detected = "cn"
        elif prefix == "0release":
            detected = "jp" if data_dir.name == "AzurPromiliaJP_Data" else "tw"
        else:
            raise ValueError(f"无法根据前缀 {prefix!r} 判断区服，请显式写为 <server>=<目录>")
    elif detected not in RELEASES:
        raise ValueError(f"未知区服 {detected!r}")
    elif RELEASES[detected].prefix != prefix:
        raise ValueError(f"区服 {detected} 预期前缀 {RELEASES[detected].prefix!r}，实际目录前缀为 {prefix!r}")

    return detected, ReleaseSpec(
        version=versions["raw_streaming_package"],
        texture_version=versions["default_package"],
        source=f"install:{data_dir}",
    )


def parse_install_argument(raw: str) -> tuple[str | None, Path]:
    """支持 ``<路径>`` 或 ``<server>=<路径>``（兼容 Windows 盘符 ``D:\\...``）。"""
    if "=" in raw:
        prefix, rest = raw.split("=", 1)
        if prefix in RELEASES and rest:
            return prefix, Path(rest)
    return None, Path(raw)


def resolve_target_releases(
    *,
    cli_specs: Mapping[str, str | None],
    install_args: Sequence[str] = (),
    pinned: Mapping[str, Release] = RELEASES,
) -> dict[str, ReleaseSpec]:
    """按 命令行显式版本 > 本地安装目录 > 当前锁定版本 合并各服目标版本。"""
    resolved = {
        server: ReleaseSpec(release.version, release.texture_version, source="pinned")
        for server, release in pinned.items()
    }
    for raw in install_args:
        explicit_server, path = parse_install_argument(raw)
        server, spec = detect_install_release(path, server=explicit_server)
        resolved[server] = spec
    for server, raw in cli_specs.items():
        if raw is not None:
            resolved[server] = parse_version_spec(raw, source="cli")
    return resolved


def _format_release_entry(server: str, release: Release) -> list[str]:
    args = (release.root, release.prefix, release.version, release.texture_version, release.language)
    inline = f'    "{server}": Release({", ".join(json.dumps(arg) for arg in args)}),'
    if len(inline) <= 120:
        return [inline]
    return [
        f'    "{server}": Release(',
        *(f"        {json.dumps(arg)}," for arg in args),
        "    ),",
    ]


def _parse_releases_from_ast(tree: ast.Module) -> tuple[ast.Assign, dict[str, Release]]:
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "RELEASES"
            and isinstance(node.value, ast.Dict)
        ):
            parsed: dict[str, Release] = {}
            for key_node, value_node in zip(node.value.keys, node.value.values, strict=True):
                if (
                    not isinstance(key_node, ast.Constant)
                    or not isinstance(key_node.value, str)
                    or not isinstance(value_node, ast.Call)
                    or not isinstance(value_node.func, ast.Name)
                    or value_node.func.id != "Release"
                    or value_node.keywords
                    or len(value_node.args) != 5
                ):
                    raise ValueError("tools/game_cdn.py 的 RELEASES 结构与预期不符")
                values = [ast.literal_eval(arg) for arg in value_node.args]
                if not all(isinstance(v, str) for v in values):
                    raise ValueError("RELEASES 中的 Release 参数必须为字符串字面量")
                parsed[key_node.value] = Release(*values)
            return node, parsed
    raise ValueError("未在 tools/game_cdn.py 中找到 RELEASES 赋值")


def update_pinned_releases(cdn_path: Path, targets: Mapping[str, ReleaseSpec]) -> bool:
    """安全更新 tools/game_cdn.py 中的 RELEASES 版本号，保持格式符合 Ruff 规范。"""
    source = cdn_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(cdn_path))
    assign, current = _parse_releases_from_ast(tree)
    updated: dict[str, Release] = {}
    changed = False
    for server, release in current.items():
        spec = targets.get(server)
        if spec is not None and (spec.version != release.version or spec.texture_version != release.texture_version):
            updated[server] = Release(
                release.root, release.prefix, spec.version, spec.texture_version, release.language
            )
            changed = True
        else:
            updated[server] = release
    if not changed:
        return False

    assert assign.lineno is not None and assign.end_lineno is not None
    lines = source.splitlines()
    block = ["RELEASES = {"]
    for server, release in updated.items():
        block.extend(_format_release_entry(server, release))
    block.append("}")
    new_lines = [*lines[: assign.lineno - 1], *block, *lines[assign.end_lineno :]]
    new_source = "\n".join(new_lines) + "\n"
    _, verified = _parse_releases_from_ast(ast.parse(new_source, filename=str(cdn_path)))
    if verified != updated:
        raise RuntimeError("更新 RELEASES 后的语法回读校验失败")
    cdn_path.write_text(new_source, encoding="utf-8", newline="\n")
    return True


def _collect_ocr_errors(
    examples: Mapping[str, Mapping[str, Sequence[str]]],
    exclusions: Mapping[str, Mapping[str, Sequence[str]]],
    locale: str,
    *,
    write_text: bool = False,
) -> list[str]:
    errors: list[str] = []
    for module, entries in examples.items():
        labels = json.loads((sync_game_text.LANG / f"{module}.json").read_text(encoding="utf-8"))
        commission = module in sync_game_text.COMMISSION_LABELS
        if (module == "map_names" or (commission and not write_text)) and labels.keys() != entries.keys():
            errors.append(f"{locale} {module} 键集合不一致：{sorted(labels.keys() ^ entries.keys())}")
        for key, samples in entries.items():
            if commission and write_text:
                # 与 check_ocr 的写入规则一致，允许委托目录增删关卡，但不能覆盖手写正则。
                node = labels.get(key, {}).get(locale, {"string": ""})
                if set(node) != {"string"} or len(samples) != 1:
                    errors.append(f"{locale} OCR {module}.{key} 需要单条纯文本")
                    continue
                node = {"string": samples[0]}
            elif key not in labels:
                errors.append(f"{locale} 缺少 OCR 键 {module}.{key}")
                continue
            else:
                node = labels[key][locale]
            if not samples:
                errors.append(f"{locale} OCR {module}.{key} 缺少样本")
                continue
            # 只有即将写入文本时才按生成后的标签预检，手写短词和正则仍须匹配新原文。
            if write_text and sync_game_text.generated_survey_string(module, key, node) and len(samples) == 1:
                node = {"string": samples[0]}
            matcher = build_matcher(node)
            for sample in samples:
                if not sample.strip() or not sync_game_text._matches(matcher, sample, module, key):
                    errors.append(f"{locale} {module}.{key} 无法匹配原文 {sample!r}（当前规则 {node}）")
            for sample in exclusions.get(module, {}).get(key, ()):
                if sync_game_text._matches(matcher, sample, module, key):
                    errors.append(f"{locale} {module}.{key} 误匹配反例 {sample!r}（当前规则 {node}）")
    return errors


def _count_survey_changes(game: sync_game_text.GameText) -> int:
    path = ROOT / "assets" / "kibo" / f"survey_{game.server}.json"
    previous = dict(json.loads(path.read_bytes())) if path.is_file() else {}
    current = dict(sync_game_text.survey_rows(game))
    return sum(previous.get(k) != current.get(k) for k in previous.keys() | current.keys())


def _count_kibo_evolution_changes(game: sync_game_text.GameText) -> int:
    path = ROOT / "assets" / "kibo" / f"evolutions_{game.server}.json"
    old = json.loads(path.read_bytes()) if path.is_file() else {}
    rows: dict[str, list[object]] = {}
    for pet_id, rank in sorted(game.index("pet_rank").items()):
        target = rank["nextPetId"]
        if not target:
            continue
        if rank["rankBreakthroughCoin"]:
            raise ValueError(f"奇波 {pet_id} 需要额外货币")
        item = ""
        item_id = count = 0
        if cost := rank["rankBreakthroughItem"]:
            kind, item_id, count = map(int, cost.split("#"))
            if kind != 3 or count <= 0:
                raise ValueError(f"奇波 {pet_id} 的进化消耗需要复核")
            item = game.text("common_item", item_id)
        rows[str(pet_id)] = [game.text("pet", pet_id), target, game.text("pet", target), item_id, item, count]
    keys = old.keys() | rows.keys()
    return sum(old.get(k) != rows.get(k) for k in keys)


def _preview_cn_assets(resources: GameResources) -> dict[str, object]:
    archive = resources.archive
    lang = package_language("cn", archive)

    tables = HomeTables(archive, lang)
    buildings = BuildingCatalog(tables)
    recipes = RecipeCatalog(tables, buildings.production_groups).build()
    orders = build_orders(tables, recipes["recipes"], recipes["forging_recipes"])
    old_recipes = json.loads((HOME_DIR / "recipes" / "recipes.json").read_text(encoding="utf-8"))
    old_buildings = json.loads((HOME_DIR / "buildings" / "buildings.json").read_text(encoding="utf-8"))
    old_orders = json.loads((HOME_DIR / "orders" / "orders.json").read_text(encoding="utf-8"))

    minimap_assets = resources.assets_by_prefix(f"{extract_maps.MINIMAP_ASSET_PREFIX}UI/Texture/MiniMap/")
    areas = extract_maps.collect_target_areas(archive, lang, minimap_assets)
    map_counts = {}
    for cand in areas:
        meta_path = extract_maps.DEFAULT_OUTPUT_DIR / str(cand.area_id) / "map.json"
        old_tp = len(json.loads(meta_path.read_text(encoding="utf-8"))["teleports"]) if meta_path.is_file() else None
        map_counts[str(cand.area_id)] = {
            "name": cand.name,
            "old_teleports": old_tp,
            "new_teleports": len(cand.teleports),
        }

    portrait_assets = resources.assets_by_prefix(extract_char_portraits.ROOT)
    ui_assets = resources.assets_by_prefix(extract_char_portraits.UI_ROOT)
    portrait_assets.update((k, v) for k, v in ui_assets.items() if k.startswith(extract_char_portraits.MOD_ROOT))
    unity = configure_unitypy()
    battle = extract_char_portraits._battle_photo(
        unity, resources.read_bundle(ui_assets[extract_char_portraits.UI_ROOT + "Pages/MOD/ModPhotoInfos.asset"])
    )
    char_names = [spec.canonical_name for spec in CharFactory().characters]
    sources = extract_char_portraits.portrait_sources(archive, set(portrait_assets), char_names, battle=battle)
    old_index = json.loads((BUILTIN_CHAR_PORTRAITS_DIR / "index.json").read_text(encoding="utf-8"))
    new_index = {Path(p).with_suffix(".webp").name: name for p, name in sources.items()}

    return {
        "home": {
            "buildings": (len(old_buildings["buildings"]), len(buildings.records)),
            "recipes": (len(old_recipes["recipes"]), len(recipes["recipes"])),
            "forging": (len(old_recipes["forging_recipes"]), len(recipes["forging_recipes"])),
            "orders": (len(old_orders["orders"]), len(orders["orders"])),
            "items": (len(old_orders["items"]), len(orders["items"])),
        },
        "maps": map_counts,
        "portraits": {
            "added": sorted(new_index.keys() - old_index.keys()),
            "removed": sorted(old_index.keys() - new_index.keys()),
            "rebound": sorted(k for k in new_index.keys() & old_index.keys() if new_index[k] != old_index[k]),
        },
    }


def preflight_updates(
    servers: Sequence[str],
    targets: Mapping[str, ReleaseSpec],
    *,
    cache: Path = CACHE,
    check_cn_assets: bool = True,
    write_text: bool = False,
) -> list[ServerPreflight]:
    """下载并校验目标区服清单，汇总文本、OCR 规则、进化表与国服资产差异，不写任何仓库文件。"""
    cn_spec = targets["cn"]
    cn_resources = GameResources("cn", cn_spec.version, cache, texture_version=cn_spec.texture_version)
    cn_game = sync_game_text.GameText(cn_resources)
    catalogs = load_catalogs(I18N_SRC_DIR)

    reports: list[ServerPreflight] = []
    for server in servers:
        spec = targets[server]
        previous = ReleaseSpec(RELEASES[server].version, RELEASES[server].texture_version, source="pinned")
        resources = (
            cn_resources
            if server == "cn"
            else GameResources(server, spec.version, cache, texture_version=spec.texture_version)
        )
        # 校验字符串池、配置表和纹理三套清单均可访问且哈希/版本一致。
        resources.manifest("raw_base_package")
        resources.manifest("raw_streaming_package")
        tex_manifest = resources.manifest("default_package")

        game = cn_game if server == "cn" else sync_game_text.GameText(resources)
        locale = sync_game_text.LOCALES[server]
        names, stages, maps = sync_game_text.game_names(cn_game, game)
        examples = sync_game_text.ocr_examples(game, stages, maps)
        exclusions = sync_game_text.ocr_exclusions(game)

        existing_catalog = catalogs[locale]
        changed_names = {
            source: (existing_catalog.get(source), target)
            for source, target in names.items()
            if existing_catalog.get(source) != target
        }

        fixture_file = sync_game_text.fixture_path(server)
        old_examples = (
            json.loads(fixture_file.read_text(encoding="utf-8")).get("examples", {}) if fixture_file.is_file() else {}
        )
        changed_examples: dict[str, tuple[list[str] | None, list[str]]] = {}
        for module, entries in examples.items():
            for key, samples in entries.items():
                prev_samples = old_examples.get(module, {}).get(key)
                if prev_samples != samples:
                    changed_examples[f"{module}.{key}"] = (prev_samples, samples)

        ocr_errors = tuple(_collect_ocr_errors(examples, exclusions, locale, write_text=write_text))
        evolution_changes = _count_kibo_evolution_changes(game)
        cn_summary = _preview_cn_assets(resources) if server == "cn" and check_cn_assets else None
        reports.append(
            ServerPreflight(
                server=server,
                spec=spec,
                previous=previous,
                manifest_assets=len(tex_manifest.assets),
                changed_names=changed_names,
                changed_examples=changed_examples,
                ocr_errors=ocr_errors,
                evolution_changes=evolution_changes,
                survey_changes=_count_survey_changes(game),
                cn_summary=cn_summary,
            )
        )
    return reports


def print_preflight_report(reports: Sequence[ServerPreflight]) -> None:
    for item in reports:
        arrow = (
            f"{item.previous.label()} → {item.spec.label()}"
            if (item.previous.version, item.previous.texture_version) != (item.spec.version, item.spec.texture_version)
            else f"{item.spec.label()} (未变)"
        )
        print(f"\n[{item.server.upper()}] {arrow}  来源={item.spec.source}  纹理清单资产={item.manifest_assets}")
        print(
            f"  译名变化: {len(item.changed_names)} | OCR 样本变化: {len(item.changed_examples)} | "
            f"OCR 规则失败: {len(item.ocr_errors)} | 奇波图鉴变化: {item.survey_changes} | 奇波进化变化: {item.evolution_changes}"
        )
        for source, (old, new) in list(item.changed_names.items())[:20]:
            print(f"    译名 {source}: {old!r} → {new!r}")
        if len(item.changed_names) > 20:
            print(f"    ... 其余 {len(item.changed_names) - 20} 条译名变化已省略")
        for key, (old, new) in list(item.changed_examples.items())[:20]:
            print(f"    样本 {key}: {old} → {new}")
        for err in item.ocr_errors:
            print(f"    [OCR 失败] {err}")
        if item.cn_summary is not None:
            home = item.cn_summary["home"]
            assert isinstance(home, dict)
            print("  国服家园: " + ", ".join(f"{name}={old}→{new}" for name, (old, new) in home.items()))
            maps = item.cn_summary["maps"]
            assert isinstance(maps, dict)
            print(
                "  国服地图: "
                + ", ".join(
                    f"{aid}({info['name']})={info['old_teleports']}→{info['new_teleports']}"
                    for aid, info in maps.items()
                )
            )
            portraits = item.cn_summary["portraits"]
            assert isinstance(portraits, dict)
            print(f"  国服头像: 新增={portraits['added']} 删除={portraits['removed']} 改绑={portraits['rebound']}")


def _run_subprocess(args: Sequence[str]) -> None:
    cmd = [sys.executable, *args]
    print(f"\n>>> {' '.join(args)}", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def execute_write_pipeline(
    servers: Sequence[str],
    steps: Sequence[str],
    *,
    cache: Path = CACHE,
    run_tests: bool = False,
) -> None:
    """按资产依赖顺序以独立子进程执行同步，确保下游步骤读取到最新落盘数据。"""
    cache_args = ["--cache", str(cache)]
    include_cn = "cn" in servers

    if include_cn:
        if "home" in steps:
            _run_subprocess(["tools/extract_home.py", "--server", "cn", *cache_args])
        if "planner" in steps:
            _run_subprocess(["tools/home/build_planner_data.py"])
        if "maps" in steps:
            _run_subprocess(["tools/extract_maps.py", "--server", "cn", *cache_args])
        if "portraits" in steps:
            _run_subprocess(["tools/extract_char_portraits.py", "--server", "cn", *cache_args])

    if "text" in steps:
        if set(servers) == set(SERVERS):
            _run_subprocess(["tools/sync_game_text.py", *cache_args, "--write"])
        else:
            for server in servers:
                _run_subprocess(["tools/sync_game_text.py", "--server", server, *cache_args, "--write"])

    if "i18n" in steps:
        _run_subprocess(["tools/i18n.py", "format"])
        _run_subprocess(["tools/i18n.py", "compile", "--strict-format"])

    if run_tests:
        _run_subprocess(["-m", "unittest", *REGRESSION_TEST_MODULES])


def resolve_steps(steps: Sequence[str] | None, skip: Sequence[str] | None) -> tuple[str, ...]:
    selected = list(steps or ALL_STEPS)
    excluded = set(skip or ())
    return tuple(step for step in ALL_STEPS if step in selected and step not in excluded)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cn", metavar="VER[:TEX]", help="指定国服表版本（可选 :纹理版本）")
    parser.add_argument("--jp", metavar="VER[:TEX]", help="指定日服表版本（可选 :纹理版本）")
    parser.add_argument("--tw", metavar="VER[:TEX]", help="指定台服表版本（可选 :纹理版本）")
    parser.add_argument(
        "--from-install",
        action="append",
        default=[],
        metavar="[SERVER=]PATH",
        help="从本地游戏安装目录读取当前清单版本，可重复指定多个区服目录",
    )
    parser.add_argument(
        "--server",
        action="append",
        choices=SERVERS,
        help="仅同步指定区服，可重复指定（默认全三服）",
    )
    parser.add_argument(
        "--steps",
        nargs="+",
        choices=ALL_STEPS,
        help=f"仅执行指定同步步骤（默认全部：{', '.join(ALL_STEPS)}）",
    )
    parser.add_argument(
        "--skip",
        nargs="+",
        choices=ALL_STEPS,
        help="跳过指定同步步骤",
    )
    parser.add_argument("--cache", type=Path, default=CACHE, help="已校验的 CDN 缓存目录")
    parser.add_argument(
        "--write",
        action="store_true",
        help="通过预检后更新 tools/game_cdn.py 的 RELEASES 并落盘全部同步产物（默认只做预检）",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="同步完成后运行游戏资源与文本相关的 unittest 回归套件",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    servers = tuple(dict.fromkeys(args.server)) if args.server else SERVERS
    steps = resolve_steps(args.steps, args.skip)
    targets = resolve_target_releases(
        cli_specs={"cn": args.cn, "jp": args.jp, "tw": args.tw},
        install_args=args.from_install,
    )

    check_cn_assets = "cn" in servers and bool(set(steps) & set(CN_ASSET_STEPS))
    reports = preflight_updates(
        servers, targets, cache=args.cache, check_cn_assets=check_cn_assets, write_text=args.write and "text" in steps
    )
    print_preflight_report(reports)

    all_errors = [err for item in reports for err in item.ocr_errors]
    if all_errors:
        print(
            f"\n预检未通过：共有 {len(all_errors)} 项 OCR 规则不匹配。请先修复 assets/lang/*.json 后再重试。",
            file=sys.stderr,
        )
        return 1

    if not args.write:
        print("\n预检通过（未加 --write，未修改任何仓库文件）。")
        return 0

    pin_updates = {server: targets[server] for server in servers}
    if update_pinned_releases(CDN_FILE, pin_updates):
        print(f"\n已更新 {CDN_FILE.relative_to(ROOT)} 中的 RELEASES。")
    else:
        print(f"\n{CDN_FILE.relative_to(ROOT)} 中的 RELEASES 已是目标版本。")

    execute_write_pipeline(servers, steps, cache=args.cache, run_tests=args.test)
    print("\n游戏资源同步完成。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
