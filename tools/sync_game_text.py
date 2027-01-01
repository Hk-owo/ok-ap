"""按游戏 ID 核对国服、日服和台服解包文本。默认校验，--write 同步名称和 OCR 回归样本。"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
import warnings
from functools import cached_property
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.i18n import (
    I18N_OUT_DIR,
    I18N_SRC_DIR,
    SUPPORTED_LOCALES,
    compile_all,
    ensure_mo_compiled,
    load_catalogs,
    mo_path_for,
    read_mo,
    update_source_entries,
)
from src.data.game_map import map_catalog
from src.data.home_buildings import HomeBuilding
from src.data.home_forging import EQUIPMENT_TARGETS, FORGING_RECIPES, ROMAN_DIFFICULTY
from src.data.home_orders import BACKPACK_ITEMS, ORDER_CATALOG, PARTICLE_TAB
from src.data.home_recipes import RECIPES_BY_ID, Item
from src.data.lang import build_matcher
from tools.game_assets import configure_unitypy
from tools.game_cdn import CACHE, GameResources, package_language

ROOT = Path(__file__).resolve().parents[1]
LANG = ROOT / "assets/lang"
LOCALES = {"cn": "zh_CN", "jp": "ja_JP", "tw": "zh_TW"}
COMMISSION_LABELS = {"weekly", "crisis_raid"}
# 这些区域只截取句子或关卡名的一部分。保留短词，用解包的完整文本复核。
SURVEY_FRAGMENTS = {
    "kibo_survey": {"inactive", "leave", "level", "locked"},
    "abyss_survey": {"echo", "mode", "tide", "tier", "wave"},
    "abyss": {"buff_title"},
}


def fixture_path(server: str) -> Path:
    return ROOT / f"tests/fixtures/{server}_ocr.json"


class GameText:
    """按主表的实际文本引用读取。words 用有符号的 64 位 ID，部分表的文本列号与字段顺序不同。"""

    def __init__(self, resources: GameResources):
        self.resources = resources
        self.server = resources.server
        self.version = resources.version
        self.archive = resources.archive
        self.lang = package_language(resources.server, self.archive)
        self.rows = {}
        self.values = {}

    def index(self, table):
        if table not in self.rows:
            main = self.archive.get_table(table)
            self.rows[table] = {row[main.names[0]]: row for row in main.rows}
        return self.rows[table]

    def text(self, table, key, field="name") -> str:
        try:
            ref = self.index(table)[key][field]
            if table not in self.values:
                localized = self.archive.get_table(table, self.lang)
                self.values[table] = {row["id"]: row["value"] for row in localized.rows}
            value = self.values[table][int(ref)]
            if not isinstance(value, str) or not value.strip():
                raise ValueError("空文本")
            return value
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"缺少 {self.lang} 文本 {table}[{key}].{field}") from exc

    def word(self, title):
        return self.text("words", title, "words")

    @cached_property
    def static_text(self) -> dict[str, str]:
        """按控件的 m_StaticTextKey 取译文。日服预制体的默认文案也可能是简中。"""
        unity = configure_unitypy()

        def components(path):
            asset = self.resources.assets_by_prefix(path)[path]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                env = unity.load(self.resources.read_bundle(asset))
                return [obj.read_typetree() for obj in env.objects if obj.type.name == "MonoBehaviour"]

        (config,) = components(f"Assets/ResourcesLang/{self.lang}/UI/StaticText/ast_staticTextKeyConfig.asset")
        if config["version"] != self.lang:
            raise ValueError(f"静态文本语言不符：{config['version']} / {self.lang}")
        labels = {item["key"]: item["value"] for item in config["list"]}
        # 国服单队暂停页直接使用控件原文，不能用它补其他区服的缺译。
        if self.server == "cn":
            for node in components("Assets/ResourcesAssets/UI/Pages/Abbys/pageAbbysInsideSinglePause.prefab"):
                if key := node.get("m_StaticTextKey"):
                    labels.setdefault(key, node["m_text"])
        return labels

    def item_reference(self, item: Item):
        table = self.index("reward_type")[item.item_type]["tableName"]
        if table == "accessory_customed":
            return "accessory", self.index(table)[item.item_id]["accessoryId"]
        return table, item.item_id


def add_name(names, source, target):
    if names.setdefault(source, target) != target:
        raise ValueError(f"同一 msgid 存在不同译名：{source} → {names[source]} / {target}")


def weekly_bosses(game: GameText):
    """按卡片顺序合并难度。任务沿用游戏当前难度，各档名称和消耗须一致。"""
    groups = {}
    for row in sorted(game.index("dungeon_weekly").values(), key=lambda r: r["sortId"]):
        group = row["dungeongroup"]
        kind, item, cost = map(int, row["stamina"].split("#"))
        boss = {"group": group, "name": game.text("dungeon_weekly", row["id"]), "cost": cost}
        if (kind, item) != (10, 3) or cost <= 0 or groups.setdefault(group, boss) != boss:
            raise ValueError(f"周本分组 {group} 的名称或体力消耗需要复核")
    if not groups or len({boss["name"] for boss in groups.values()}) != len(groups):
        raise ValueError("周本列表为空或名称重复")
    return groups


def sync_weekly(cn: GameText, game: GameText, *, write: bool):
    path = ROOT / "assets/data/weekly.json"
    bosses = list(weekly_bosses(cn).values())
    if [(r["group"], r["cost"]) for r in bosses] != [(r["group"], r["cost"]) for r in weekly_bosses(game).values()]:
        raise ValueError(f"{game.server} 周本顺序或体力消耗与国服不符")
    if write:
        path.write_text(json.dumps(bosses, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    if not path.exists() or json.loads(path.read_bytes()) != bosses:
        raise ValueError("周本列表有变，请用 --write 更新")


def crisis_raids(game: GameText):
    """惊喜触发表是随机池。读取委托主表，并用副本宝箱核对地图和消耗。"""
    info = "dungeon_crisiscrusade_info"
    levels = {row["difficulty"]: int(game.text(info, key, "recommendlv")) for key, row in game.index(info).items()}
    chests = {row["worldFilter"]: row for row in game.index("stamina_chest_drop").values()}
    checkpoints = {}
    stages = {}
    table = "dungeon_crisiscrusade"
    for row in sorted(game.index(table).values(), key=lambda r: (r["difficulty"], -r["difftype"], r["sortId"])):
        key, difficulty, kind = row["id"], row["difficulty"], row["difftype"]
        currency, cost = map(int, row["stamina"].split("|"))
        chest = chests.get(f"4|{row['dungeonId']}")
        if (
            currency != {1: 411, 2: 412}.get(kind)
            or cost <= 0
            or levels.get(difficulty) != row["level"]
            or not chest
            or chest["need"] != f"10#{currency}#{cost}"
        ):
            raise ValueError(f"{game.server} 危机讨伐 {key} 的类型、等级或钥石消耗需要复核")
        map_id = chest["worldmapcityid"]
        if map_id not in checkpoints:
            points = game.index(f"worldmap_{map_id}").values()
            checkpoints[map_id] = sum(p["spawnerId"] == 6021401 for p in points)
            if not checkpoints[map_id]:
                raise ValueError(f"{game.server} 危机讨伐地图 {map_id} 缺少调查点")
        stages[key] = {
            "id": key,
            "difficulty": difficulty,
            "level": row["level"],
            "map_id": map_id,
            "checkpoints": checkpoints[map_id],
            "surprise": kind == 2,
            "cost": cost,
            "name": game.text(table, key).strip(),
        }
    names = {(r["difficulty"], r["name"]) for r in stages.values()}
    pools = {(r["difficulty"], r["surprise"]) for r in stages.values()}
    if not stages or len(names) != len(stages) or pools != {(d, s) for d in levels for s in (True, False)}:
        raise ValueError(f"{game.server} 危机讨伐缺少关卡或同难度名称重复")
    return stages


def sync_crisis_raids(cn: GameText, game: GameText, *, write: bool):
    path = ROOT / "assets/data/crisis_raid.json"
    stages = list(crisis_raids(cn).values())

    def structure(rows):
        return [{k: v for k, v in row.items() if k != "name"} for row in rows]

    if structure(stages) != structure(crisis_raids(game).values()):
        raise ValueError(f"{game.server} 危机讨伐等级、关卡或消耗与国服不符")
    if write:
        lines = [f"  {json.dumps(row, ensure_ascii=False)}" for row in stages]
        path.write_text("[\n" + ",\n".join(lines) + "\n]\n", encoding="utf-8", newline="\n")
    if not path.exists() or json.loads(path.read_bytes()) != stages:
        raise ValueError("危机讨伐列表有变，请用 --write 更新")


def game_names(cn: GameText, game: GameText):
    """只选项目使用的名称字段，避免用剧情或无关按钮的同名词覆盖应用文案。"""
    names = {}

    def pair(table, key, field="name", *, expected=None):
        source = cn.text(table, key, field)
        if expected is not None and source != expected:
            raise ValueError(f"国服 {table}[{key}] 名称与项目不符：{source} / {expected}")
        target = game.text(table, key, field)
        add_name(names, source, target)
        return target

    def pair_item(item: Item):
        ref = cn.item_reference(item)
        if game.item_reference(item) != ref:
            raise ValueError(f"产物引用不一致 {item.item_type}/{item.item_id}")
        pair(*ref, expected=item.name)

    for key, item in BACKPACK_ITEMS.items():
        table = "currency" if item.tab == PARTICLE_TAB else "common_item"
        label = pair(table, key, expected=item.name)
        # 种子商店不显示品质。日文品质前缀还包含连接助词，不能按中文长度截取。
        if item.name.startswith("普通") and item.name.endswith("种子"):
            prefix = "普通の" if game.server == "jp" else "普通"
            if not label.startswith(prefix):
                raise ValueError(f"需复核种子名称 {label}")
            add_name(names, item.name.removeprefix("普通"), label.removeprefix(prefix))
    for key, order in ORDER_CATALOG.items():
        pair("home_exchange_order", key, "orderName", expected=order.name)
    for building in HomeBuilding:
        pair("home_building", building.game_id, expected=building.display_name)
    for recipe in RECIPES_BY_ID.values():
        if recipe.quality_id is not None:
            pair("products_multi_quality", recipe.quality_id, expected=recipe.name)
        else:
            pair_item(recipe.products[0].item)
    for target in EQUIPMENT_TARGETS.values():
        pair_item(target.item)
        if target.set_id:
            pair("accessory_set", target.set_id, expected=target.set_name)
    for recipe in FORGING_RECIPES.values():
        name = pair("accessory_product", recipe.recipe_id, expected=recipe.name)
        suffix = " " + ROMAN_DIFFICULTY[recipe.difficulty]
        add_name(names, recipe.name + suffix, name + suffix)

    for table, field in (("char_data", "characterName"), ("home_seeds", "cropName")):
        for key in cn.index(table):
            pair(table, key, field)
    for key in (101, 102, 103, 104, 105, 1002, 1003):
        pair("common_tab", key)
    pair("currency", 709)
    for key in (3602, 7901, 80004):
        pair("guide_pic", key, "title")
    for key in ("ui_moduleProduct_01", "ui_moduleProduct_02", "ui_home_common_1", "puzzle_qiboconnect_name"):
        add_name(names, cn.word(key), game.word(key))

    # 简中保留项目任务名和分组格式，其他语言取游戏对应该分类的名称。
    daily = game.text("dungeon_entrust_type", 7)
    add_name(names, "委托每日", "委托每日" if game.server == "cn" else daily)
    group_prefix = {"cn": "每日委托-", "jp": f"{daily} - ", "tw": f"{daily}-"}[game.server]
    for key in (1, 2, 3):
        tag = cn.text("dungeon_material_tag", key)
        add_name(names, f"每日委托-{tag}", group_prefix + game.text("dungeon_material_tag", key))
    stages = {}
    for key in cn.index("dungeon_material"):
        source = cn.text("dungeon_material", key)
        add_name(stages, source, game.text("dungeon_material", key))
    for source, name in stages.items():
        add_name(names, source, name)
    weekly = weekly_bosses(game)
    for group, boss in weekly_bosses(cn).items():
        add_name(names, boss["name"], weekly[group]["name"])
    pair("dungeon_entrust_type", 10, expected="危机讨伐")
    raids = crisis_raids(game)
    for key, raid in crisis_raids(cn).items():
        add_name(names, raid["name"], raids[key]["name"])
    # 旧版台服可能尚无 game_events[10001]，三个区服均已有活动页标题。
    pair("ui_top_bar", 2, "backTxt", expected="活动")
    pair("ui_top_bar", 121, "backTxt", expected="祖灵战歌")

    maps = {}
    for area in map_catalog().values():
        maps[f"area_{area.id}"] = pair("world_area", area.id, expected=area.name)
        for point in area.waypoints:
            table = "world_borthpos" if point.category == "home_roadsign" else "world_filter_mark"
            maps[f"waypoint_{point.id}"] = pair(table, point.id, expected=point.name)
    return names, stages, maps


def survey_ocr(game: GameText):
    """从编队、星临图志和深渊取样，按任务的 OCR 预处理去空白并归一化罗马数字。"""
    word, text, ui = game.word, game.text, game.static_text
    inactive = word("notice_formation_DefaultDisable")
    buff_id = game.index("abbys_level")[10004]["buffId"]
    modules = {
        "kibo_survey": {
            "activate": ui["E077FEF8"],
            "choose": ui["C2076C45"],
            "codex": text("ui_top_bar", 16, "backTxt"),
            "confirm": word("common_window_1"),
            "ecology": ui["735DE487"],
            "edit": ui["B13EA6DF"],
            "entry_number": ui["0B476CBB"],
            "house": word("ui_petState").format(12),
            "inactive": inactive,
            "leave": inactive,
            "level": re.sub(r"<[^>]+>", "", word("ui_iconography_taskclear")).format(2),
            "level_exp": word("ui_modulePetCatalogDetail_06").format(10, 20),
            "locked": word("ui_iconography_text_01"),
            "party": text("ui_top_bar", 26, "backTxt"),
            "proceed": ui["C9761A71"] if game.server == "cn" else ui["C9761A71+1"],
            "quick": text("ui_top_bar", 27, "backTxt"),
            "rare": word("ui_explore_special_pet_refresh_01"),
            "reward": ui["1957251C"],
            "save": ui["BA8F90C6"],
            "skill_level": word("info_char_lv"),
        },
        "abyss_survey": {
            "buff": text("abbys_buff", buff_id),
            "challenge": word("Abbys_pageAbbysLevelPreparation_1001"),
            "close": word("ui_shortcut_text_close"),
            "commission": text("ui_top_bar", 80, "backTxt"),
            "echo": text("abbys_mode", 2),
            "gather": text("dungeon_entrust_toggle", 3),
            "go": word("ui_shortcut_text_goto"),
            "mode": text("abbys_mode", 1),
            "pause": ui["2EACA079"],
            "retry": ui["72283B97"],
            "squad": word("Abbys_pageAbbysLevelPreparation_1002"),
            "tide": text("abbys_mode", 3),
            "tier": text("abbys_level", 10004),
            "title": text("ui_top_bar", 68, "backTxt"),
            "wave": word("dungeon_show_2").format("", 1, 2),
        },
        "abyss": {
            "buff_title": word("ui_abyss_rotation_environment_buff"),
            "continue_room": word("ui_shortcut_text_continue"),
            "exit_challenge": word("ui_abyys_exitConfirm_title"),
            "save_exit": word("ui_abyys_exitConfirm_save"),
            "resume_challenge": word("ui_abyys_execution_status_continue"),
            "abandon": word("ui_abyys_execution_status_cancel"),
            "leave_without_saving": word("ui_abyys_exitConfirm_leave"),
            # 三个结算标题是画面中的英文美术字，按实际 OCR 结果去空白、转大写。
            "room_cleared": "QUEST CLEARED",
            "results": "BATTLE RESULTS",
            "failed": "DUEL DEFEAT",
        },
    }

    def normalize(value):
        return "".join(unicodedata.normalize("NFKC", value).split())

    samples = {
        module: {key: [normalize(value)] for key, value in entries.items()} for module, entries in modules.items()
    }
    survey = samples["kibo_survey"]
    survey["skill"] = [normalize(text("iconography_task", i, "taskname")) for i in range(1, 6)]
    survey["squad_name"] = [normalize(word(f"ui_formaiton_default_name_{i}")) for i in range(1, 11)]
    return samples


def ocr_examples(game: GameText, stages, maps):
    """保留屏幕可见文字，替换动态数量和道具名，去掉按键标记。"""
    word = game.word
    text = game.text
    hints = {
        i: re.sub(r"<(actionkey(?:double)?)>.*?</\1>", "", text("pc_button_hint", i, "text")).strip()
        for i in range(11, 18)
    }
    commission = json.loads((LANG / "commission.json").read_text(encoding="utf-8"))
    event = {
        "event_menu": [text("ui_top_bar", 2, "backTxt")],
        "event_view": [word("ui_gameevents_gotosee")],
        "ancestral_war_song": [text("ui_top_bar", 121, "backTxt")],
    }
    if 10001 in game.index("game_events") and text("game_events", 10001) != event["ancestral_war_song"][0]:
        raise ValueError("祖灵战歌的列表名称与活动页标题不一致")
    chiyo = game.index("game_events")[60002]
    if game.index("game_events_cul")[chiyo["systemId"]]["defaulthero"] != 104001:
        raise ValueError("活动 60002 的修行角色与源千代不符")
    title = text("game_events", 60002)
    guide = chiyo["guideTaskId"]
    prompt = word("gameevents_cul_task_unlock_tips")
    if game.server == "tw" and guide not in game.index("task"):
        # 旧版台服可能尚无序章任务，保留解锁提示原文，用活动标题核对「狩獵盛典」。
        opening = title
    else:
        opening = text("task", guide)
        prompt = prompt.format(title, opening)
    cards = {
        key: entry["zh_CN"]["string"]
        for key, entry in commission.items()
        if key not in event and "string" in entry["zh_CN"]
    }
    if set(cards.values()) != set(stages):
        raise ValueError(f"委托列表与解包数据不符：{set(cards.values()) ^ set(stages)}")
    signs = ("ranch", "house", "garden", "square")
    character = text("char_data", 101007, "characterName")
    hatch_prompt = word("ui_eggSelectCard_tip_text_2")
    # 对话、设施修复、挑战、商店、双人交互等可能和拾取共用按键。
    blocked = (
        1,
        2,
        16,
        21,
        49,
        50,
        51,
        52,
        68,
        113,
        122,
        136,
        1000,
        1001,
        1002,
        1003,
        1013,
        4100,
        4101,
        4109,
        4113,
        6000,
        10030,
        40000,
    )
    return {
        "chiyo": {
            "event": [title],
            "quest_prompt": [prompt],
            "opening": [opening],
            "activity_menu": [text("ui_top_bar", 2, "backTxt")],
            "skip_scene": [word("ui_plot_skip"), word("ui_repeat_skip")],
            "leave_map": [word("ui_cul_events_tips")],
            "formation_button": [word("ui_cul_starting_choose_3")],
            "shop_unavailable": [
                word("Scenario_pageScenarioShop_1001"),
                word("Cul104001_pageScenarioTravel_cul104001_1040"),
            ],
            "claim": [word("ui_cul_101010_trail_desc_22")],
            "milestone_complete": [word("Cul104001_pageScenarioTravel_cul104001_1069")],
            "claimed": [word("ui_novicetask_alreadyreceived")],
        },
        "cloud_route": {"takeoff": [hints[13]], "altitude": [hints[14], hints[15]]},
        "commission": {
            **{key: [stages[name]] for key, name in cards.items()},
            **event,
            "investigate_objective": [word("dungeon_show_110").format("", 0, 1)],
            "reward_objective": [word("dungeon_show_27")],
        },
        "weekly": {
            "title": [text("ui_top_bar", 97, "backTxt")],
            "region": [text("dungeon_entrust_toggle", 1)],
            "solo": [text("ui_top_bar", 101, "backTxt")],
            "start": [word("dungeon_entrust_startbutton")],
            "claim": [word("dungeon_entrust_stamina_get")],
            "rewards": [game.static_text["26C3F332"]],
            # 周本失败页使用统一的英文美术字，不显示 words 表里的本地化提示。
            "failed": ["CHALLENGEFAILED"],
            **{f"boss_{group}": [boss["name"]] for group, boss in weekly_bosses(game).items()},
        },
        "crisis_raid": {
            "title": [text("dungeon_entrust_type", 10)],
            "chest": [word("ui_stamina_chest_01")],
            "statistics": [word("MultiTeam_PageMultiSettlement_1001")],
            "mvp": ["MVP"],
            "target": [word("Cell_cellAbbysLevelConditionInfo_1001")],
            "enemies": [word("dungeon_show_5")],
            "waves": [word("dungeon_show_2").split("{")[0].strip()],
            "interact": [word("ui_novicetask_getreward")],
            "exit": [word("dungeon_show_113")],
            "exit_prompt": [word("notice_fightTeam_01")],
            "confirm": [word("common_window_1")],
            **{f"stage_{key}": [raid["name"]] for key, raid in crisis_raids(game).items()},
        },
        "example": {"confirm_button": [word("common_window_1")], "cancel_button": [word("common_window_2")]},
        "home_order": {
            "praise_compass": [text("common_item", 1830001)],
            "fertility_compass": [text("common_item", 1830002)],
        },
        "home_sales": {
            "title": [word("PageHomeCenterPet_pageHomeCenterNew_1004")],
            "confirm_sale": [word("notice_exchange_sell_immediately")],
            "confirm_materials": [word("notice_exchange_sell_base_material")],
            "confirm_button": [word("common_window_1")],
        },
        "home_production": {
            "batch_duration": [
                word("ui_timeUtil_06").format(1, 7),
                word("ui_timeUtil_07").format(16, 40),
                word("ui_timeUtil_11").format(2),
            ],
            "queue_duration": [
                word("ui_common_time_02").format("01", "21"),
                word("ui_common_time_03").format("12", "16"),
                word("ui_common_time_04").format("09"),
            ],
            "start_hatching": [text("home_building_group", 3023, "startButtonWord")],
            "hatch_unavailable": [
                word("ui_shortcut_text_module_product_queue_cancel_item_egg"),
                word("ui_shortcut_text_module_product_queue_back_egg"),
                word("Product_moduleProductFormula_Normal_1002"),
            ],
            "hatch_card_prompt": [
                hatch_prompt.format("", text("common_item", key))
                for key, item in BACKPACK_ITEMS.items()
                if item.name.endswith("星结卡")
            ],
            "no_upgrade_chance": [word("ui_page_products_probability") + word("ui_page_products_probability_0")],
            "prefer_low_quality": [word("ui_moduleProduct_01")],
            "prefer_high_quality": [word("ui_moduleProduct_02")],
        },
        "kibo_pair": {
            "title": [word("puzzle_qiboconnect_name")],
            # 右下角是 UI 组合标签，配置表只有各自的词条。按实机“剩余奇波”的顺序组装样本。
            "remaining_label": [word("notice_DungeonCountDown") + word("notice_pagePet_01")],
        },
        "kibo_hut": {
            # 筛选面板按钮与状态栏：第 10/25/26/27 条分别是所有小屋、异色、星彩、闪光。
            "all_huts": [text("system_filtercontent", 10, "filterContent")],
            "hut_controls": [
                word("ui_shortcut_text_page_petbox_move_kibo"),
                word("ui_kibo_box_sort_text_01"),
                word("notice_pagePetBox_05"),
                word("notice_pagePetBox_07"),
            ],
            "filter_heading": [text("system_filtertype", i, "filterTypeName") for i in (31, 33)],
            "shiny": [text("system_filtercontent", 25, "filterContent")],
            "star_color": [text("system_filtercontent", 26, "filterContent")],
            "flash": [text("system_filtercontent", 27, "filterContent")],
            "confirm": [word("common_window_1")],
            "filtering": [word("ui_kibo_box_filter_status")],
            "evolve_title": [word("ui_kibo_evolution_title")],
            "evolve_confirm_body": [word("ui_kibo_evolution_text")],
            # 结果页的这两句是叠加提示，不在解包文本表里，按各服实机原文固定。
            "click_continue": [{"cn": "点击继续", "jp": "タップして続行", "tw": "點擊繼續"}[game.server]],
            "click_end": [{"cn": "点击结束", "jp": "タップして終了", "tw": "點擊結束"}[game.server]],
        },
        **survey_ocr(game),
        "login": {
            "cpu_warning": [word("processor_compatibility_main_text")],
            "resource_update": [word("client_not_latest"), text("errorCode", 1909)],
        },
        "map_names": {k: [v] for k, v in maps.items()},
        "map_ui": {
            "mount": [hints[16]],
            "flying": [hints[17], hints[14], hints[15]],
            "kibo_recall": [hints[12]],
            "kibo_summon": [hints[11]],
            "region_title": [text("ui_top_bar", 14, "backTxt")],
            "world_title": [text("ui_top_bar", 15, "backTxt")],
            "travel": [word("ui_moduleMapDungeonInfo_02")],
            "track": [word("ui_moduleMapCollectionInfo_04"), word("ui_moduleMapCollectionInfo_05")],
            "locked": [
                word(k)
                for k in (
                    "menu_common_lock",
                    "menu_common_unactivation",
                    "notice_sceneStore",
                    "notice_commonjump_lock_map",
                )
            ],
            "enter_home": [word("ui_home_common_2")],
            "leave_home": [text("main_bottom_buttons", 7, "exitText")],
            **{
                key: [word("ui_interactiveManager_07").format(maps[f"waypoint_{i}"])]
                for i, key in enumerate(signs, 70103)
            },
            **{f"world_level_{level}": [text("world_difficulty", level, "modifierName")] for level in range(1, 8)},
        },
        "navigation": {"panel_exit": [word("ui_shortcut_text_back"), word("ui_shortcut_text_close")]},
        "resource_gathering": {
            "egg_name": [text("common_tab", 1006)],
            "gather_result": [word("ui_pageReward")],
            "blocked_label": [text("world_interact", i, "desc").format(character) for i in blocked],
        },
        "skip_dialog": {"skip_story_prompt": [word("ui_plot_skip")]},
    }


def _matches(matcher, sample, module, key):
    if not isinstance(matcher, re.Pattern):
        if key in SURVEY_FRAGMENTS.get(module, ()):
            return bool(matcher) and matcher in sample
        return matcher == sample
    if (module == "home_production" and key != "hatch_card_prompt") or (module, key) == ("kibo_survey", "skill"):
        return matcher.fullmatch(sample) is not None
    return matcher.search(sample) is not None


def generated_survey_string(module, key, node):
    return module in SURVEY_FRAGMENTS and key not in SURVEY_FRAGMENTS[module] and set(node) == {"string"}


def check_ocr(examples, locale, *, exclusions=None, write_labels=False):
    """逐项读取指定语言。所有规则通过后才写地图、周本、危机讨伐和调查的完整标签。"""
    updates = {}
    for module, entries in examples.items():
        path = LANG / f"{module}.json"
        if module in COMMISSION_LABELS and write_labels:
            old = json.loads(path.read_bytes()) if path.exists() else {}
            labels = {key: old.get(key, {loc: {"string": ""} for loc in SUPPORTED_LOCALES}) for key in entries}
        else:
            labels = json.loads(path.read_bytes())
        if (module == "map_names" or module in COMMISSION_LABELS) and labels.keys() != entries.keys():
            raise ValueError(f"{module} OCR 键与目录不符：{labels.keys() ^ entries.keys()}")
        for key, samples in entries.items():
            node = labels[key][locale]
            if not samples:
                raise ValueError(f"{locale} OCR {module}.{key} 缺少样本")
            if write_labels and (
                module == "map_names" or module in COMMISSION_LABELS or generated_survey_string(module, key, node)
            ):
                if set(node) != {"string"}:
                    raise ValueError(f"OCR {module}.{key} 不是纯文本")
                (node["string"],) = samples
                updates[module] = labels
            matcher = build_matcher(node)
            for sample in samples:
                if not sample.strip() or not _matches(matcher, sample, module, key):
                    raise ValueError(f"OCR {module}.{key} 无法匹配 {locale} 原文 {sample!r}")
            for sample in (exclusions or {}).get(module, {}).get(key, []):
                if _matches(matcher, sample, module, key):
                    raise ValueError(f"OCR {module}.{key} 误匹配 {locale} 原文 {sample!r}")
    for module, labels in updates.items():
        if module in ("map_names", "crisis_raid"):
            lines = [f'    "{key}": {json.dumps(node, ensure_ascii=False)}' for key, node in labels.items()]
            content = "{\n" + ",\n".join(lines) + "\n}\n"
        else:
            content = json.dumps(labels, ensure_ascii=False, indent=2) + "\n"
        (LANG / f"{module}.json").write_text(content, encoding="utf-8", newline="\n")


def ocr_exclusions(game: GameText) -> dict[str, dict[str, list[str]]]:
    """放弃当前修行、更换用尽的卡片和检查资源完整性时都不能自动确认。"""
    return {
        "chiyo": {
            # 花会缘结之约与源千代共用活动类型和未选中图标。
            "event": [game.text("game_events", 60001)],
            "quest_prompt": [game.word("ui_cul_restart"), game.word("Cul104001_pageScenarioTravel_cul104001_1024")],
            "formation_button": [
                game.word("Cul104001_pageScenarioTravel_cul104001_1089"),
                game.word("Cul104001_pageScenarioTravel_cul104001_1090"),
            ],
            "shop_unavailable": [game.word("Cul_Scenario_pageScenarioShop_btnCost")],
            "claim": [game.word("ui_novicetask_alreadyreceived")],
        },
        "home_production": {"hatch_card_prompt": [game.word("ui_eggSelectCard_tip_text_1")]},
        "kibo_survey": {"skill": [game.text("iconography_task", 6, "taskname")]},
        "login": {"resource_update": [game.word("notice_res_check_content")]},
        "navigation": {"panel_exit": [game.word("common_window_1"), game.word("ui_challenge_retry_defeat_btn")]},
    }


def sync_text(cn: GameText, game: GameText, *, write: bool):
    locale = LOCALES[game.server]
    fixture = fixture_path(game.server)
    names, stages, maps = game_names(cn, game)
    examples = ocr_examples(game, stages, maps)
    exclusions = ocr_exclusions(game)
    snapshot = {
        "cn": cn.version,
        game.server: game.version,
        "texture": game.resources.texture_version,
        "examples": examples,
        "exclusions": exclusions,
    }
    check_ocr(examples, locale, exclusions=exclusions, write_labels=write)
    if write:
        counts, _ = update_source_entries(
            {source: {locale: target} for source, target in names.items()},
            src_dir=I18N_SRC_DIR,
            locales=(locale,),
        )
        print(f"  [i18n] {locale} 更新 {counts[locale]} 条译文")
        fixture.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        compile_all(I18N_SRC_DIR, I18N_OUT_DIR)
    else:
        ensure_mo_compiled(I18N_SRC_DIR, I18N_OUT_DIR)
    if json.loads(fixture.read_text(encoding="utf-8")) != snapshot:
        raise ValueError(f"{locale} OCR 样本或资源版本已变化，请检查差异并用 --write 更新")
    catalog = load_catalogs(I18N_SRC_DIR)[locale]
    mo = read_mo(mo_path_for(locale, I18N_OUT_DIR))
    for source, target in names.items():
        if catalog.get(source) != target or mo.get(source) != target:
            raise ValueError(f"{locale} i18n_src/MO 与解包数据不符：{source} → {target}")
    samples = sum(len(samples) for module in examples.values() for samples in module.values())
    print(
        f"{locale} {game.version}：{len(names)} 条 UI 名称，{sum(map(len, examples.values()))} 个 OCR 键、{samples} 条样本校验通过。"
    )


def survey_rows(game: GameText) -> list[list[str]]:
    """星临图志按数字和形态后缀排列。同名的 12 和 12A 各占一个格子。"""
    pets = sorted(
        (p["iconographyNum"], p["iconographyNumSuffix"], pet_id)
        for pet_id, p in game.index("pet").items()
        if p["iconographyshow"]
    )
    rows = [[f"{number}{suffix}", game.text("pet", pet_id)] for number, suffix, pet_id in pets]
    if not rows or len(dict(rows)) != len(rows):
        raise ValueError(f"{game.server} 奇波图鉴为空或编号重复")
    return rows


def sync_survey(game: GameText, *, write: bool):
    path = ROOT / "assets" / "kibo" / f"survey_{game.server}.json"
    rows = survey_rows(game)
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = ["  " + json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in rows]
        path.write_text("[\n" + ",\n".join(lines) + "\n]\n", encoding="utf-8", newline="\n")
    if not path.is_file() or json.loads(path.read_bytes()) != rows:
        raise ValueError(f"{game.server} 奇波图鉴有变，请核对后用 --write 更新")
    print(f"  [survey] {game.server} 图鉴 {len(rows)} 项校验通过")


def sync_kibo_evolutions(game: GameText, *, write: bool):
    """按客户端宠物 ID 关联下一形态、名称和材料。遇到未知扣费类型时中止生成。"""
    path = ROOT / "assets" / "kibo" / f"evolutions_{game.server}.json"
    rows = {}
    for pet_id, rank in sorted(game.index("pet_rank").items()):
        target = rank["nextPetId"]
        if not target:
            continue
        item = ""
        item_id = count = 0
        if rank["rankBreakthroughCoin"]:
            raise ValueError(f"奇波 {pet_id} 需要额外货币")
        if cost := rank["rankBreakthroughItem"]:
            kind, item_id, count = map(int, cost.split("#"))
            if kind != 3 or count <= 0:
                raise ValueError(f"奇波 {pet_id} 的进化消耗需要复核")
            item = game.text("common_item", item_id)
        rows[str(pet_id)] = [game.text("pet", pet_id), target, game.text("pet", target), item_id, item, count]
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [f'  "{key}": {json.dumps(row, ensure_ascii=False)}' for key, row in rows.items()]
        path.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8", newline="\n")
    if json.loads(path.read_bytes()) != rows:
        raise ValueError(f"{game.server} 奇波进化数据有变，请核对后用 --write 更新")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--server", choices=LOCALES, help="只检查指定区服，默认检查所有区服")
    parser.add_argument("--version", help="试用指定区服的配置表版本")
    parser.add_argument("--texture-version", help="静态界面文本所在的 default_package 版本，与 --version 一起指定")
    parser.add_argument(
        "--write",
        action="store_true",
        help="更新 UI 翻译、地图名称、周本与危机讨伐列表、奇波图鉴、调查标签和 OCR 样本，保留手写匹配规则",
    )
    args = parser.parse_args(argv)
    if args.version and not args.server:
        parser.error("--version 需要同时指定 --server")
    if args.texture_version and not args.version:
        parser.error("--texture-version 需要同时指定 --version")

    def load(server):
        return GameText(GameResources(server, args.version, args.cache, texture_version=args.texture_version))

    cn = load("cn") if args.server == "cn" else GameText(GameResources("cn", cache=args.cache))
    for server in [args.server] if args.server else LOCALES:
        game = cn if server == "cn" else load(server)
        sync_weekly(cn, game, write=args.write)
        sync_crisis_raids(cn, game, write=args.write)
        sync_text(cn, game, write=args.write)
        sync_survey(game, write=args.write)
        sync_kibo_evolutions(game, write=args.write)


if __name__ == "__main__":
    main()
