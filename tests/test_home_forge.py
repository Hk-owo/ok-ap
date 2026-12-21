"""Data, single-frame vision, backpack equipment counting, and wave runner tests for HomeBuilding.FORGE."""

import json
import unittest
from collections import Counter
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, call, patch

import cv2
import numpy as np
from cv2.typing import MatLike
from ok.feature.Box import Box
from ok.feature.FeatureSet import FeatureSet

from src.config import config
from src.core.base_game_task import BaseGameTask
from src.data.home_buildings import ITEM_DIR, HomeBuilding
from src.data.home_forging import (
    EQUIPMENT_OPTION_GROUPS,
    EQUIPMENT_OPTION_LABELS,
    EQUIPMENT_SLOTS,
    EQUIPMENT_TARGETS,
    EQUIPMENT_TARGETS_BY_ID,
    FORGING_OPTION_GROUPS,
    FORGING_OPTION_LABELS,
    FORGING_OUTPUT_ITEMS,
    FORGING_RECIPE_IDS,
    FORGING_RECIPES,
    ROMAN_DIFFICULTY,
    UNSET_EQUIPMENT_GROUPS,
    EquipmentTarget,
    ForgingCandidate,
    difficulty_slot_index,
    forge_ui_slots,
)
from src.data.home_orders import BACKPACK_ITEMS
from src.data.home_recipes import FORGING_RECIPES_BY_ID, RECIPES_BY_BUILDING, ForgingRecipe
from src.data.lang import get_lang_accessor
from src.home.buildings import BuildingNavigator
from src.home.crafter import BuildingSession, EnqueueStatus, ForgeCrafter
from src.home.forge import (
    FORGE_MAX_POS,
    FORGE_PLUS_POS,
    FORGE_SCROLL_POS,
    FORGE_SCROLL_ROW_TICKS,
    FORGE_SCROLL_TOP_TICKS,
    FORGE_START_POS,
    ForgePanel,
    ForgeRecipeLockedError,
    ForgeTargetingOccupiedError,
    planned_slot_targets,
)
from src.home.inventory import SCROLL_CHUNK_SLEEP, SCROLL_CHUNK_TICKS, HomeInventory
from src.home.planner import PlannedJob, forge_verify_tabs
from src.home.production import (
    PICKER_CLOSE_POS,
    PICKER_USE_POS,
    BatchUnconfirmed,
    InsufficientMaterials,
)
from src.home.reading import HomeReadError
from src.home.scheduler import TerminalScheduler
from src.home.terminal import (
    MAX_EQUIP_QUANTITY,
    MIN_EQUIP_QUANTITY,
    Rule,
    TerminalState,
    TerminalStore,
)
from src.home.verifier import HomeVerifier
from src.image.home_forge import (
    FORGE_IDLE_SLOT_BOX,
    FORGE_INGREDIENT_COUNTS,
    FORGE_QUEUE_CLAIM_BOX,
    active_difficulty_index,
    find_forge_set_cards,
    forge_quantity_controls_visible,
    forge_slot_has_red_count,
    forge_targeting_unset,
    has_forge_red_ingredient_count,
    matches_forge_recipe_detail,
    matches_forge_set_any_tier,
    picker_option_columns,
    picker_option_has_red_count,
    selected_forge_option,
)
from src.image.home_inventory import (
    COLUMNS,
    EQUIP_MATCH_THRESHOLD,
    EQUIP_TABS,
    TABS,
    active_equip_tab,
    active_tab,
    detect_overlap_rows,
    equip_cell_score,
    equip_rows,
    equip_scroll_ticks,
    grid,
    match_equip_cells,
)
from src.image.home_recipes import material_choice_info, material_slot_selected
from tests.test_home_fixtures import fixture_frame

ROOT = Path(__file__).resolve().parents[1]
FORGE_FIXTURES = ROOT / "tests" / "fixtures" / "home_forge"


def _paste_fixture(filename: str, x: int, y: int, *, bg: int = 0) -> MatLike:
    frame = np.full((1080, 1920, 3), bg, np.uint8)
    patch_img = cv2.imread(str(FORGE_FIXTURES / filename))
    assert patch_img is not None, filename
    h, w = patch_img.shape[:2]
    frame[y : y + h, x : x + w] = patch_img
    return frame


def _draw_red_ratio(frame: MatLike, cx_norm: float, cy_norm: float) -> None:
    h, w = frame.shape[:2]
    cx, cy = round(cx_norm * w), round(cy_norm * h)
    frame[cy - 10 : cy + 10, cx - 22 : cx + 22] = (230, 235, 240)
    cv2.putText(
        frame,
        "0/5",
        (cx - 18, cy + 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (25, 25, 235),
        2,
        cv2.LINE_AA,
    )


class ForgingCatalogTests(unittest.TestCase):
    def test_semantic_keys_groups_labels_and_building_isolation(self) -> None:
        self.assertNotIn(HomeBuilding.FORGE, RECIPES_BY_BUILDING)
        self.assertEqual(len(FORGING_RECIPE_IDS), 22)
        self.assertEqual(FORGING_RECIPE_IDS["azure_thunder_guard_1"], 1)
        self.assertEqual(FORGING_RECIPE_IDS["hill_thicket_frontier_4"], 22)
        self.assertEqual(set(FORGING_RECIPE_IDS.values()), set(FORGING_RECIPES_BY_ID.keys()))
        self.assertEqual(len(FORGING_RECIPES), 22)
        self.assertEqual(ROMAN_DIFFICULTY, {1: "I", 2: "II", 3: "III", 4: "IV"})

        self.assertEqual(len(FORGING_OPTION_GROUPS), 10)
        flattened = [key for group in FORGING_OPTION_GROUPS.values() for key in group]
        self.assertEqual(flattened, list(FORGING_RECIPE_IDS.keys()))
        for set_name, keys in FORGING_OPTION_GROUPS.items():
            tiers = [FORGING_RECIPES[k].difficulty for k in keys]
            self.assertEqual(tiers, sorted(tiers), set_name)
            for key in keys:
                recipe = FORGING_RECIPES[key]
                self.assertEqual(recipe.name, set_name)
                self.assertEqual(FORGING_OPTION_LABELS[key], f"{set_name} {ROMAN_DIFFICULTY[recipe.difficulty]}")

        self.assertEqual(FORGING_OPTION_LABELS["azure_thunder_guard_1"], "苍雷之卫 I")
        self.assertEqual(FORGING_OPTION_LABELS["gale_guard_4"], "长风之护 IV")

    def test_left_aligned_difficulty_indices_ui_slot_reordering_and_132_unique_outputs(self) -> None:
        self.assertEqual(difficulty_slot_index(FORGING_RECIPES["blazing_flame_guard_1"]), (0, 4))
        self.assertEqual(difficulty_slot_index(FORGING_RECIPES["blazing_flame_guard_4"]), (3, 4))
        self.assertEqual(difficulty_slot_index(FORGING_RECIPES["hill_thicket_frontier_2"]), (0, 3))
        self.assertEqual(difficulty_slot_index(FORGING_RECIPES["hill_thicket_frontier_3"]), (1, 3))
        self.assertEqual(difficulty_slot_index(FORGING_RECIPES["hill_thicket_frontier_4"]), (2, 3))
        self.assertEqual(difficulty_slot_index(FORGING_RECIPES["gale_guard_4"]), (0, 1))

        for key, recipe in FORGING_RECIPES.items():
            slots = forge_ui_slots(recipe)
            self.assertEqual(len(slots), 4, key)
            multi_flags = [len(slot.options) > 1 for slot in slots]
            self.assertEqual(multi_flags, sorted(multi_flags, reverse=True), key)

        self.assertEqual(len(FORGING_OUTPUT_ITEMS), 132)
        icons = [item.icon for item in FORGING_OUTPUT_ITEMS]
        self.assertEqual(len(set(icons)), 132)
        for item in FORGING_OUTPUT_ITEMS:
            self.assertEqual(item.item_type, 33)
            assert item.icon is not None
            self.assertTrue((ITEM_DIR / item.icon).is_file(), item.icon)

    def test_equipment_targets_3_level_groups_and_candidate_priority_sorting(self) -> None:
        self.assertEqual(EQUIPMENT_SLOTS, {1: "武器", 2: "上装", 3: "下装", 4: "头饰", 5: "手饰"})
        self.assertEqual(UNSET_EQUIPMENT_GROUPS, {2: "无套装效果", 3: "无套装效果", 4: "无套装效果"})
        self.assertEqual(len(EQUIPMENT_TARGETS), 132)
        self.assertEqual(len(EQUIPMENT_TARGETS_BY_ID), 132)
        self.assertEqual(set(EQUIPMENT_TARGETS_BY_ID), set(range(50016, 50148)))
        self.assertTrue(set(EQUIPMENT_TARGETS_BY_ID).isdisjoint(BACKPACK_ITEMS))
        for target in EQUIPMENT_TARGETS.values():
            self.assertIs(EQUIPMENT_TARGETS_BY_ID[target.item.item_id], target)
        self.assertEqual([name for _, name in config["onetime_tasks"] if "Forge" in name], [])
        self.assertEqual(
            {target.item.item_id for target in EQUIPMENT_TARGETS.values()},
            set(range(50016, 50148)),
        )
        self.assertEqual(len(set(EQUIPMENT_OPTION_LABELS.values())), 132)

        self.assertEqual(list(EQUIPMENT_OPTION_GROUPS.keys()), ["武器", "上装", "下装", "头饰", "手饰"])
        self.assertEqual(
            list(EQUIPMENT_OPTION_GROUPS["武器"].keys()),
            ["无套装效果"],
        )
        flattened = [
            key
            for slot_groups in EQUIPMENT_OPTION_GROUPS.values()
            for leaf_keys in slot_groups.values()
            for key in leaf_keys
        ]
        self.assertEqual(flattened, list(EQUIPMENT_TARGETS.keys()))
        self.assertEqual(len(set(flattened)), 132)

        slot_counts = {
            slot: sum(len(keys) for keys in EQUIPMENT_OPTION_GROUPS[slot_name].values())
            for slot, slot_name in EQUIPMENT_SLOTS.items()
        }
        self.assertEqual(slot_counts, {1: 24, 2: 17, 3: 17, 4: 37, 5: 37})

        for key, target in EQUIPMENT_TARGETS.items():
            self.assertIsInstance(target, EquipmentTarget)
            self.assertEqual(key, f"equip_{target.item.item_id}")
            self.assertEqual(EQUIPMENT_OPTION_LABELS[key], target.item.name)
            self.assertTrue(target.candidates)
            sort_keys = [
                (-c.weight_bps, c.particle_cost, c.recipe.difficulty, c.recipe.recipe_id) for c in target.candidates
            ]
            self.assertEqual(sort_keys, sorted(sort_keys), key)
            for cand in target.candidates:
                self.assertIsInstance(cand, ForgingCandidate)
                self.assertIs(cand.recipe, FORGING_RECIPES[cand.recipe_key])

        # Purple equipment prefers pure-purple tier III (highest drop rate & 200 particles) over tier IV (400) & II (50)
        purple = EQUIPMENT_TARGETS["equip_50026"]
        self.assertEqual(purple.item.name, "流光之音")
        self.assertEqual(purple.slot, 2)
        self.assertEqual(purple.set_name, "长空协奏")
        self.assertEqual(
            [(c.recipe_key, c.weight_bps, c.particle_cost) for c in purple.candidates],
            [
                ("torrent_guard_3", 2500, 200),
                ("stone_shield_4", 2100, 400),
                ("torrent_guard_4", 2100, 400),
                ("torrent_guard_2", 1250, 50),
            ],
        )

        # Shared gold weapon across two tier-IV cards (different elemental particles)
        shared_gold = EQUIPMENT_TARGETS["equip_50132"]
        self.assertEqual(shared_gold.item.name, "旷野烈阳")
        self.assertEqual(
            [c.recipe_key for c in shared_gold.candidates],
            ["azure_thunder_guard_4", "torrent_guard_4"],
        )


@cache
def _templates() -> FeatureSet:
    # ty: ignore[invalid-argument-type]  ok-script 3.0.23 supports split templates without COCO.
    return FeatureSet(debug=False, coco_json=None, **config["template_matching"])


class ForgeImageRecognitionTests(unittest.TestCase):
    templates: FeatureSet

    @classmethod
    def setUpClass(cls) -> None:
        cls.templates = _templates()

    def _make_task(self, width: int = 1920, height: int = 1080) -> BaseGameTask:
        executor = Mock(config=config, feature_set=self.templates, locale="zh_CN", pause_start=None)
        executor.method.width, executor.method.height = width, height
        executor.device_manager.supported_ratio = 16 / 9
        task = BaseGameTask(executor, Mock(tr=str))
        task.lang = get_lang_accessor("zh_CN")
        return task

    def test_forge_tilted_queue_read_only_idle_slots_and_basket_observation(self) -> None:
        task = self._make_task()
        panel = ForgePanel(BuildingNavigator(task))

        two_finished = _paste_fixture("queue_two_finished.webp", 64, 620)
        four_idle = _paste_fixture("queue_four_idle.webp", 64, 620)

        self.assertTrue(panel.nav.queue_visible(two_finished))
        self.assertTrue(panel.nav.queue_visible(four_idle))
        self.assertEqual(panel.count_idle_slots(two_finished), 2)
        self.assertEqual(panel.count_claim_baskets(two_finished), 2)
        self.assertEqual(panel.count_idle_slots(four_idle), 4)
        self.assertEqual(panel.count_claim_baskets(four_idle), 0)

        baskets = panel.find_claim_baskets(two_finished)
        self.assertEqual(len(baskets), 2)
        self.assertTrue(FORGE_IDLE_SLOT_BOX[0] < 0.08 < FORGE_IDLE_SLOT_BOX[2])
        self.assertTrue(FORGE_QUEUE_CLAIM_BOX[0] < baskets[0].center()[0] / 1920 < FORGE_QUEUE_CLAIM_BOX[2])
        self.assertFalse(hasattr(panel, "claim_completed"))

    def test_set_card_grid_separates_unlocked_locked_and_absent_sets_across_resolutions(self) -> None:
        base_frame = _paste_fixture("card_grid.webp", 394, 167)
        expected_unlocked = {
            "blazing_flame_guard_1": (508, 295),
            "gale_guard_4": (724, 297),
            "stone_shield_4": (508, 559),
            "hill_thicket_frontier_2": (724, 558),
        }
        expected_locked = {
            "azure_thunder_guard_1": (509, 854),
            "evergreen_shelter_2": (722, 852),
        }
        absent_keys = ("torrent_guard_2", "frost_barrier_4", "sun_moon_guard_4", "searing_guard_4")

        for height in (720, 1080, 1440, 2160):
            scale = height / 1080
            screen = cv2.resize(base_frame, (height * 16 // 9, height))
            with self.subTest(height=height):
                for key, (cx, cy) in expected_unlocked.items():
                    hits = find_forge_set_cards(screen, FORGING_RECIPES[key], include_locked=False)
                    self.assertEqual(len(hits), 1, key)
                    self.assertAlmostEqual(hits[0].center()[0], cx * scale, delta=10 * scale)
                    self.assertAlmostEqual(hits[0].center()[1], cy * scale, delta=10 * scale)

                for key, (cx, cy) in expected_locked.items():
                    self.assertEqual(find_forge_set_cards(screen, FORGING_RECIPES[key], include_locked=False), [])
                    locked_hits = find_forge_set_cards(screen, FORGING_RECIPES[key], include_locked=True)
                    self.assertEqual(len(locked_hits), 1, key)
                    self.assertAlmostEqual(locked_hits[0].center()[0], cx * scale, delta=12 * scale)
                    self.assertAlmostEqual(locked_hits[0].center()[1], cy * scale, delta=12 * scale)

                for key in absent_keys:
                    self.assertEqual(find_forge_set_cards(screen, FORGING_RECIPES[key], include_locked=True), [])

    def test_detail_pane_difficulty_ingredients_and_locked_commission_guard(self) -> None:
        cases = (
            ("detail_lieyan_1.webp", "blazing_flame_guard_1", 0, 4, True),
            ("detail_lieyan_4_max4.webp", "blazing_flame_guard_4", 3, 4, True),
            ("detail_changfeng_4.webp", "gale_guard_4", 0, 1, True),
            ("detail_qiusou_2.webp", "hill_thicket_frontier_2", 0, 3, True),
            ("detail_qiusou_4_locked.webp", "hill_thicket_frontier_4", 2, 3, False),
        )
        for filename, expected_key, exp_k, tier_count, unlocked in cases:
            frame = _paste_fixture(filename, 965, 268)
            expected_recipe = FORGING_RECIPES[expected_key]
            for height in (720, 1080, 1440):
                screen = cv2.resize(frame, (height * 16 // 9, height))
                with self.subTest(fixture=filename, height=height):
                    self.assertEqual(active_difficulty_index(screen, tier_count), exp_k)
                    self.assertEqual(forge_quantity_controls_visible(screen), unlocked)
                    self.assertEqual(forge_targeting_unset(screen), unlocked)
                    self.assertEqual(
                        forge_quantity_controls_visible(screen, require_untargeted=True),
                        unlocked,
                    )
                    matched = [
                        key
                        for key, candidate in FORGING_RECIPES.items()
                        if matches_forge_recipe_detail(screen, candidate)
                    ]
                    self.assertEqual(matched, [expected_key])
                    self.assertTrue(matches_forge_set_any_tier(screen, expected_recipe))
                    for key, candidate in FORGING_RECIPES.items():
                        if candidate.name != expected_recipe.name:
                            self.assertFalse(matches_forge_set_any_tier(screen, candidate), key)

        for blank in (None, np.zeros((1080, 1920, 3), np.uint8), np.full((1080, 1920, 3), 235, np.uint8)):
            self.assertIsNone(active_difficulty_index(blank, 1))
            self.assertFalse(forge_quantity_controls_visible(blank))
            self.assertFalse(forge_targeting_unset(blank))
            self.assertFalse(matches_forge_recipe_detail(blank, FORGING_RECIPES["gale_guard_4"]))

    def test_matches_forge_set_any_tier_checks_single_active_tier_and_targeting_skips_template(self) -> None:
        lieyan4 = _paste_fixture("detail_lieyan_4_max4.webp", 965, 268)
        locked = _paste_fixture("detail_qiusou_4_locked.webp", 965, 268)
        blank = np.zeros((1080, 1920, 3), np.uint8)

        with patch(
            "src.image.home_forge.matches_forge_recipe_detail",
            wraps=matches_forge_recipe_detail,
        ) as detail_spy:
            self.assertTrue(matches_forge_set_any_tier(lieyan4, FORGING_RECIPES["blazing_flame_guard_1"]))
            self.assertEqual(detail_spy.call_count, 1)
            self.assertIs(detail_spy.call_args.args[1], FORGING_RECIPES["blazing_flame_guard_4"])

            detail_spy.reset_mock()
            self.assertFalse(matches_forge_set_any_tier(blank, FORGING_RECIPES["blazing_flame_guard_1"]))
            detail_spy.assert_not_called()

        with patch(
            "src.image.home_forge.item_score",
            side_effect=AssertionError("forge_targeting_unset must not call item_score"),
        ):
            self.assertTrue(forge_targeting_unset(lieyan4))
            self.assertFalse(forge_targeting_unset(locked))

    def test_red_ingredient_counts_and_material_picker_columns(self) -> None:
        self.assertEqual(picker_option_columns(2), (879, 1027))
        self.assertEqual(picker_option_columns(3), (805, 953, 1101))

        detail = _paste_fixture("detail_lieyan_4_max4.webp", 965, 268)
        self.assertFalse(has_forge_red_ingredient_count(detail))
        for idx in range(4):
            self.assertFalse(forge_slot_has_red_count(detail, idx))

        _draw_red_ratio(detail, *FORGE_INGREDIENT_COUNTS[0])
        self.assertTrue(forge_slot_has_red_count(detail, 0))
        self.assertFalse(forge_slot_has_red_count(detail, 1))
        self.assertTrue(has_forge_red_ingredient_count(detail))

        picker = _paste_fixture("material_picker.webp", 370, 250)
        self.assertIsNotNone(material_choice_info(picker))
        self.assertTrue(material_slot_selected(picker, 805))
        self.assertFalse(material_slot_selected(picker, 953))
        self.assertFalse(material_slot_selected(picker, 1101))
        for x in (805, 953, 1101):
            self.assertFalse(picker_option_has_red_count(picker, x))

        _draw_red_ratio(picker, 805 / 1920, 489 / 1080)
        self.assertTrue(picker_option_has_red_count(picker, 805))
        self.assertFalse(picker_option_has_red_count(picker, 953))

    def test_backpack_equip_5_subtabs_dual_mask_badge_occlusion_and_overlap_dedup(self) -> None:
        ordinary_mat = fixture_frame("inventory.jpg", 167, 160)
        self.assertEqual(active_tab(ordinary_mat), 33)
        self.assertIsNone(active_equip_tab(ordinary_mat))
        self.assertIsNone(active_equip_tab(None))

        page1 = _paste_fixture("equip_slot1_p1.webp", 167, 160)
        page2 = _paste_fixture("equip_slot1_p2_clamped.webp", 167, 160)

        # Verify all 5 equipment slot subtabs (1..5) activate exclusively without overlapping ordinary TABS.
        active_top_badge = page1[174:204, 437 - 16 : 437 + 16].copy()
        inactive_top_badge = page1[174:204, 613 - 16 : 613 + 16].copy()
        for slot, (sx, _) in EQUIP_TABS.items():
            tab_frame = page1.copy()
            for _, (ox, _) in EQUIP_TABS.items():
                tab_frame[174:204, ox - 16 : ox + 16] = inactive_top_badge
            tab_frame[174:204, sx - 16 : sx + 16] = active_top_badge
            for height in (720, 1080, 1440):
                scaled = cv2.resize(tab_frame, (height * 16 // 9, height), interpolation=cv2.INTER_AREA)
                with self.subTest(slot=slot, height=height):
                    self.assertEqual(active_equip_tab(scaled), slot)
                    self.assertIsNone(active_tab(cv2.resize(scaled, (1920, 1080), interpolation=cv2.INTER_AREA)))

        # Bottom toolbar at y=865 causes ordinary grid() `more` check to return 0 ticks on page 1,
        # whereas equip_scroll_ticks targets y=250 (19..20 ticks), recovers 4-row clipped-top pages,
        # and stops (0) on short <=4-row tabs or partial tail page 2.
        _, ordinary_ticks = grid(page1, 33)
        self.assertEqual(ordinary_ticks, 0)
        r1 = equip_rows(page1)
        r2 = equip_rows(page2)
        self.assertEqual(r1, [237, 370, 503, 635, 768])
        self.assertEqual(r2, [236, 369, 502, 634, 767])
        self.assertEqual(equip_scroll_ticks(page1, r1), 19)
        self.assertIn(equip_scroll_ticks(page1, r1), (19, 20))
        self.assertEqual(equip_scroll_ticks(page2, r2), 0)

        # Short 4-row tab with empty room above y=865 stops immediately, whereas a 4-row page
        # whose first row was clipped above y=230 keeps scrolling so the 5th row is never skipped.
        short_tab = page1.copy()
        short_tab[760:865, 260:1320] = page1[220:221, 260:1320]
        self.assertEqual(equip_rows(short_tab), r1[:4])
        self.assertEqual(equip_scroll_ticks(short_tab), 0)
        clipped_top = page1.copy()
        clipped_top[220:780, 260:1320] = page1[256:816, 260:1320]
        clipped_top[780:865, 260:1320] = page1[780:865, 260:1320]
        clipped_rows = equip_rows(clipped_top)
        self.assertEqual(len(clipped_rows), 4)
        self.assertGreater(clipped_rows[-1] + 133 + 64, 865)
        self.assertEqual(equip_scroll_ticks(clipped_top, clipped_rows), 18)

        # Cumulative upward drift (rows[-1] <= 764) adapts to 19 ticks, and y + 64 <= 865 keeps row 5 at y=796.
        shifted_up = page1.copy()
        shifted_up[221:871, 260:1320] = page1[225:875, 260:1320]
        self.assertEqual(equip_rows(shifted_up), [233, 366, 499, 631, 764])
        self.assertEqual(equip_scroll_ticks(shifted_up), 19)

        shifted_down = page1.copy()
        shifted_down[248:865, 260:1320] = page1[220:837, 260:1320]
        shifted_down[220:248, 260:1320] = page1[220:221, 260:1320]
        self.assertEqual(equip_rows(shifted_down), [265, 398, 531, 663, 796])
        self.assertEqual(equip_scroll_ticks(shifted_down), 20)
        dagger_icon = EQUIPMENT_TARGETS["equip_50021"].item.icon
        assert dagger_icon is not None
        self.assertEqual(
            len(match_equip_cells(shifted_down, dagger_icon, rows=[796])),
            len(match_equip_cells(page1, dagger_icon, rows=[768])),
        )
        # Full 9-column last row clamped at y=722 leaves an empty grey margin above y=865 -> stop immediately.
        clamped_full = page1.copy()
        clamped_full[220:844, 260:1320] = page1[266:890, 260:1320]
        clamped_full[844:865, 260:1320] = page1[220:221, 260:1320]
        self.assertEqual(equip_scroll_ticks(clamped_full, [324, 456, 589, 722]), 0)

        # Verify dual-mask rescue when badges/portraits drop full-mask score into [0.22, 0.43).
        spear = EQUIPMENT_TARGETS["equip_50131"]  # 暗华缭乱 (diagonal spear extending into top-right badge)
        assert spear.item.icon is not None
        heavy_occluded = page1.copy()
        # Paint stronger top-right lock/tier badge, top-left element badge, and bottom-right avatar inside badge zones
        card_face = heavy_occluded[237 : 237 + 94, 313 - 47 : 313 + 47]
        card_face[:20, :20] = (20, 40, 210)
        card_face[:18, 56:] = (210, 30, 190)
        card_face[64:, 58:] = (30, 80, 30)
        self.assertGreaterEqual(equip_cell_score(heavy_occluded, 313, 237, spear.item.icon), EQUIP_MATCH_THRESHOLD)

        # Verify multi-page overlap deduplication across resolutions (including full 9-item identical-ID rows!).
        expected_counts = {
            "equip_50131": 4,  # 暗华缭乱 (+12 & equipped portrait cards across p1 and p2)
            "equip_50144": 6,  # 无瑕重刃
            "equip_50021": 35,  # 卓行先锋之匕 (3 full 9-card rows + partial rows, 2 rows overlapped)
            "equip_50016": 6,  # 历战勇士之剑
            "equip_50132": 0,  # 旷野烈阳 (absent rival weapon)
            "equip_50147": 0,  # Similar silhouette to 50131, absent from both pages.
        }
        for height in (720, 1080, 1089, 1143, 1323, 1440):
            s1 = cv2.resize(page1, (height * 16 // 9, height), interpolation=cv2.INTER_AREA)
            s2 = cv2.resize(page2, (height * 16 // 9, height), interpolation=cv2.INTER_AREA)
            sr1 = equip_rows(s1)
            sr2 = equip_rows(s2)
            overlap_k = detect_overlap_rows(s1, sr1, s2, sr2)
            with self.subTest(height=height):
                self.assertEqual(overlap_k, 3)
                for key, expected in expected_counts.items():
                    icon = EQUIPMENT_TARGETS[key].item.icon
                    assert icon is not None
                    total = len(match_equip_cells(s1, icon, rows=sr1)) + len(
                        match_equip_cells(s2, icon, rows=sr2[overlap_k:])
                    )
                    self.assertEqual(total, expected, key)

        # Verify 9-item identical-icon row with different right-cap quality hues of equal mean brightness
        # (精良 BGR=(189, 165, 132) mean=162 vs 史诗 BGR=(199, 133, 151) mean=161) is NEVER misclassified as overlap!
        prev_page = page1.copy()
        next_diff_quality = page1.copy()
        # Copy row 4 (all 9 equip_50021 daggers, y=768) onto row 0 (y=237) so icon art is 100% identical across 9 cols.
        src_y, dst_y = r1[4], r1[0]
        next_diff_quality[dst_y - 2 : dst_y + 96, 260:1320] = prev_page[src_y - 2 : src_y + 96, 260:1320]
        for x in COLUMNS:
            prev_page[src_y + 6 : src_y + 18, x + 40 : x + 47] = (189, 165, 132)  # 精良
            next_diff_quality[dst_y + 6 : dst_y + 18, x + 40 : x + 47] = (189, 165, 132)

        next_same_quality = next_diff_quality.copy()
        # Flip columns 3..8 on next_diff_quality row 0 from 精良 to 史诗 (same mean brightness ~161, distinct BGR)
        for x in COLUMNS[3:]:
            next_diff_quality[dst_y + 6 : dst_y + 18, x + 40 : x + 47] = (199, 133, 151)  # 史诗

        for height in (720, 1080, 1440):
            sp = cv2.resize(prev_page, (height * 16 // 9, height), interpolation=cv2.INTER_AREA)
            sn_diff = cv2.resize(next_diff_quality, (height * 16 // 9, height), interpolation=cv2.INTER_AREA)
            sn_same = cv2.resize(next_same_quality, (height * 16 // 9, height), interpolation=cv2.INTER_AREA)
            with self.subTest(quality_overlap_height=height):
                self.assertEqual(detect_overlap_rows(sp, equip_rows(sp), sn_diff, equip_rows(sn_diff)), 0)
                self.assertEqual(detect_overlap_rows(sp, equip_rows(sp), sn_same, equip_rows(sn_same)), 1)


class ForgeAutomationTests(unittest.TestCase):
    def setUp(self) -> None:
        executor = Mock(config=config, locale="zh_CN", pause_start=None, text_fix={}, ocr_po_translation=None)
        executor.method.width, executor.method.height = 1920, 1080
        executor.device_manager.supported_ratio = 16 / 9
        self.task = BaseGameTask(executor, Mock(tr=str))
        self.task.lang = get_lang_accessor("zh_CN")
        self.task.tr = lambda message: message
        self.tick = 0.0
        self.task.active_time = lambda: self.tick
        self.task.sleep = Mock(side_effect=self._advance)
        self.clicks: list[tuple[float, float]] = []
        self.box_clicks: list[Box] = []
        self.scrolls: list[tuple[float, float, int]] = []
        self.task.click = Mock(side_effect=self._record_click)
        self.task.click_box = Mock(side_effect=self._record_box_click)
        self.scroll_relative_mock = Mock(side_effect=self._record_scroll)
        self.task.scroll_relative = self.scroll_relative_mock
        self.send_key_mock = Mock()
        self.task.send_key = self.send_key_mock
        self.nav = BuildingNavigator(self.task)
        self.panel = ForgePanel(self.nav)

    def _advance(self, seconds: float) -> bool:
        self.tick += max(seconds, 0.01)
        return True

    def _record_click(self, x: float, y: float, **_kwargs: object) -> bool:
        self.clicks.append((round(x, 4), round(y, 4)))
        return True

    def _record_box_click(self, box: Box, **_kwargs: object) -> bool:
        self.box_clicks.append(box)
        return True

    def _record_scroll(self, x: float, y: float, count: int, **_kwargs: object) -> None:
        self.scrolls.append((round(x, 3), round(y, 3), count))

    def _replay_frames(self, frames: list[MatLike]) -> None:
        iterator = iter(frames)
        last = frames[-1]

        def next_frame() -> MatLike:
            self.tick += 0.05
            try:
                current = next(iterator)
            except StopIteration:
                current = last
            self.task.executor.frame = current
            return current

        self.task.next_frame = next_frame

    def test_home_inventory_count_equipment_and_scan_isolation(self) -> None:
        # 1) HomeInventory.scan() visits ONLY ordinary TABS and switches back from equipment tab if left open!
        equip_open = _paste_fixture("equip_slot1_p1.webp", 167, 160)
        ordinary_mat = fixture_frame("inventory.jpg", 167, 160)
        self.task.ui_ensure = Mock(return_value=True)
        self.task._ui_page_appear_in_frame = Mock(return_value=False)

        # Starts on equipment slot 1 -> _wait(33, select=True) clicks (187, 258) to leave equip tab -> settles on tab 33
        self._replay_frames([equip_open, equip_open, ordinary_mat, ordinary_mat, ordinary_mat, ordinary_mat])
        bag = HomeInventory(self.task)
        with patch.object(bag, "_read_tab") as read_tab_mock, patch.object(bag, "_close_backpack"):
            bag.scan(items=[300000])
        read_tab_mock.assert_called_once()
        self.assertEqual(read_tab_mock.call_args.args[0], 33)
        # Clicked (187/1920, 258/1080) to exit equipment category back to ordinary items, never clicked y=463!
        self.assertIn((round(187 / 1920, 4), round(258 / 1080, 4)), self.clicks)
        for _, (ex, ey) in EQUIP_TABS.items():
            self.assertNotIn((round(187 / 1920, 4), round(ey / 1080, 4)), self.clicks)
            self.assertNotIn((round(ex / 1920, 4), round(190 / 1080, 4)), self.clicks)
        self.assertTrue(set(TABS).isdisjoint(set(EQUIP_TABS)))

        # 2) HomeInventory.count_equipment() opens ONLY the single target slot subtab, deduplicates pages, and exits.
        self.clicks.clear()
        self.scrolls.clear()
        self.send_key_mock.reset_mock()
        page1 = _paste_fixture("equip_slot1_p1.webp", 167, 160)
        page2 = _paste_fixture("equip_slot1_p2_clamped.webp", 167, 160)
        menu_settled = np.zeros((1080, 1920, 3), np.uint8)

        # Opens on ordinary tab 33 -> clicks (187, 463) -> lands on equip slot 1 -> settles -> scrolls -> page2 settles -> esc -> menu
        self.task._ui_page_appear_in_frame = Mock(side_effect=lambda _page, frame: frame is menu_settled)
        self._replay_frames(
            [
                ordinary_mat,  # _open() sees active_tab==33
                ordinary_mat,  # _equipment_frame(1, select=True) clicks (187, 463)
                page1,
                page1,
                page1,
                page1,
                page1,  # settled >= 0.18s on slot 1 page 1
                page2,
                page2,
                page2,
                page2,
                page2,  # settled >= 0.18s on slot 1 page 2 after scroll
                page2,
                menu_settled,  # _close_backpack() sees page_menu settled
            ]
        )
        dagger = EQUIPMENT_TARGETS["equip_50021"]  # 卓行先锋之匕 (slot=1, 35 pieces across overlapping pages)
        counted = bag.count_equipment(dagger)
        self.assertEqual(counted, 35)
        self.assertEqual(self.clicks, [(round(187 / 1920, 4), round(463 / 1080, 4))])
        self.assertEqual(len(self.scrolls), 1)
        self.assertIn(self.scrolls[0][2], (-19, -20))
        self.scroll_relative_mock.assert_called_once_with(
            0.42, 0.65, -19, after_sleep=0, step=SCROLL_CHUNK_TICKS, step_sleep=SCROLL_CHUNK_SLEEP
        )
        # Two unchanged backpack frames simulate missed Esc presses before the menu appears.
        self.assertEqual(self.send_key_mock.call_args_list, [call("esc", after_sleep=0.4)] * 3)

    def test_home_inventory_confirms_boundary_on_elastic_bounce_and_retries_swallowed_wheel(self) -> None:
        from collections import Counter

        page = fixture_frame("inventory.jpg", 167, 160)
        bounced = page.copy()
        bounced[241:912, 265:1310] = np.roll(page[241:912, 265:1310], -30, axis=0)
        bag = HomeInventory(self.task)

        # 1) Elastic bounce on bottom of ordinary tab confirms boundary in 1 scroll instead of 3.
        self.scroll_relative_mock.reset_mock()
        self._replay_frames([bounced, page, page, page, page])
        stock: Counter[int] = Counter()
        with patch("src.home.inventory.recognize", return_value=["10"]):
            bag._read_tab(33, page, {300000, 999999}, stock)
        self.assertEqual(self.scroll_relative_mock.call_count, 1)

        # 2) Swallowed wheel (no bounce) retries all 3 times before exiting.
        self.scroll_relative_mock.reset_mock()
        self._replay_frames([page] * 30)
        stock = Counter()
        with patch("src.home.inventory.recognize", return_value=["10"]):
            bag._read_tab(33, page, {300000, 999999}, stock)
        self.assertEqual(self.scroll_relative_mock.call_count, 3)

        # 3) Equipment tab also exits on 1 confirmed bounce and retries 3 times on swallowed wheel.
        eq_page = _paste_fixture("equip_slot1_p1.webp", 167, 160)
        eq_bounced = eq_page.copy()
        eq_bounced[241:865, 265:1310] = np.roll(eq_page[241:865, 265:1310], -30, axis=0)
        dagger = EQUIPMENT_TARGETS["equip_50021"]
        assert dagger.item.icon is not None

        self.scroll_relative_mock.reset_mock()
        self._replay_frames([eq_bounced, eq_page, eq_page, eq_page, eq_page])
        self.assertEqual(bag._read_equip_tab(1, eq_page, dagger.item.icon), 24)
        self.assertEqual(self.scroll_relative_mock.call_count, 1)

        self.scroll_relative_mock.reset_mock()
        self._replay_frames([eq_page] * 30)
        self.assertEqual(bag._read_equip_tab(1, eq_page, dagger.item.icon), 24)
        self.assertEqual(self.scroll_relative_mock.call_count, 3)

    def test_building_navigator_ensure_list_closes_forge_detail_when_queue_occluded(self) -> None:
        forge_sprite = cv2.imread(str(ROOT / "tests/fixtures/home_buildings/forge.png"))
        assert forge_sprite is not None
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[420 : 420 + forge_sprite.shape[0], 88 : 88 + forge_sprite.shape[1]] = forge_sprite

        self._replay_frames([frame])
        self.nav.list_visible = Mock(return_value=False)
        self.nav.queue_visible = Mock(return_value=False)
        self.nav.close = Mock()
        self.nav.ensure_list()
        self.nav.close.assert_called_once_with()

    def test_read_queue_ignores_slide_in_and_delayed_basket_fade_in(self) -> None:
        f0, f1, f2 = (np.zeros((10, 10, 3), np.uint8) for _ in range(3))
        states = {id(f0): (1, 0), id(f1): (2, 1), id(f2): (2, 2)}
        self._replay_frames([f0, f1, f2, f2, f2])
        self.panel.on_building = Mock(return_value=True)
        self.panel.count_idle_slots = Mock(side_effect=lambda f: states[id(f)][0])
        self.panel.count_claim_baskets = Mock(side_effect=lambda f: states[id(f)][1])

        settled, idle, baskets = self.panel.read_queue()
        self.assertIs(settled, f2)
        self.assertEqual((idle, baskets), (2, 2))

    def test_read_quantity_uses_detector_free_recognize_without_task_ocr(self) -> None:
        detail = _paste_fixture("detail_lieyan_4_max4.webp", 965, 268)
        self.task.ocr = Mock(side_effect=AssertionError("ForgePanel.read_quantity must not call task.ocr"))

        engine = Mock()
        self.task.executor.ocr_lib = Mock(return_value=engine)

        engine.text_recognizer = Mock(return_value=[("3", 0.96)])
        self.assertEqual(self.panel.read_quantity(detail), 3)

        engine.text_recognizer = Mock(return_value=[("3", 0.50)])
        self.assertIsNone(self.panel.read_quantity(detail))

        engine.text_recognizer = Mock(return_value=[("5", 0.96)])
        self.assertIsNone(self.panel.read_quantity(detail))

        self.task.ocr.assert_not_called()

    def test_open_recipe_scrolls_switches_difficulty_and_blocks_locked_commission_button(self) -> None:
        unlocked = _paste_fixture("detail_qiusou_2.webp", 965, 268)
        locked = _paste_fixture("detail_qiusou_4_locked.webp", 965, 268)
        grid_top = _paste_fixture("card_grid.webp", 394, 167)

        self.panel.on_building = Mock(return_value=True)
        target_locked: ForgingRecipe = FORGING_RECIPES["hill_thicket_frontier_4"]

        self._replay_frames([unlocked, locked, locked])
        with self.assertRaises(ForgeRecipeLockedError):
            self.panel.open_recipe(unlocked, target_locked)

        self.assertEqual(self.clicks, [(round((1032 + 96 * 2) / 1920, 4), round(308 / 1080, 4))])
        self.assertNotIn((round(FORGE_START_POS[0], 4), round(FORGE_START_POS[1], 4)), self.clicks)

        self.clicks.clear()
        self.box_clicks.clear()
        self.scrolls.clear()
        blank_grid = np.full((1080, 1920, 3), 220, np.uint8)
        changfeng = _paste_fixture("detail_changfeng_4.webp", 965, 268)
        diff_blank = np.full((1080, 1920, 3), 220, np.uint8)
        diff_blank[200:320, 420:540] = 90
        self._replay_frames([blank_grid] * 16 + [diff_blank, grid_top, grid_top, grid_top, grid_top, changfeng])
        selected = self.panel.open_recipe(blank_grid, FORGING_RECIPES["gale_guard_4"])
        self.assertIs(selected, changfeng)
        self.assertIn((FORGE_SCROLL_POS[0], FORGE_SCROLL_POS[1], FORGE_SCROLL_TOP_TICKS), self.scrolls)
        self.assertIn((FORGE_SCROLL_POS[0], FORGE_SCROLL_POS[1], FORGE_SCROLL_ROW_TICKS), self.scrolls)
        self.assertEqual(len(self.box_clicks), 1)
        self.assertNotIn((round(FORGE_START_POS[0], 4), round(FORGE_START_POS[1], 4)), self.clicks)

    def test_scheduler_indexes_and_opens_forge_through_building_navigator(self) -> None:
        dummy = np.zeros((10, 10, 3), np.uint8)
        target_box = Box(400, 300, 120, 120, name="forge")
        sched = TerminalScheduler(self.task)
        nav = sched.buildings.nav
        nav.ensure_list = Mock()
        nav.list_frame = Mock(return_value=dummy)
        nav.cards = Mock(side_effect=[{}, {(1, 0): target_box}])
        nav.scroll = Mock(return_value=False)
        nav.seek = Mock()
        nav.open = Mock()

        recipe = FORGING_RECIPES["azure_thunder_guard_1"]
        job = PlannedJob(
            kind="equip",
            target=50016,
            recipe_id=recipe.recipe_id,
            recipe_key="azure_thunder_guard_1",
            buildings=(HomeBuilding.FORGE,),
            quantity=1,
            inputs=(),
            slot_mode="unit",
            verify_output=False,
            request_ids=("req1",),
            verify_tabs=frozenset(),
            seconds_per_unit=recipe.seconds,
            batch_limit=4,
        )
        with patch.object(nav, "MAX_SCROLLS", 3):
            visible = sched._index([job])
        self.assertEqual(visible[HomeBuilding.FORGE], 1)
        nav.scroll.assert_called_once_with(down=True)
        crafter = sched.buildings.open(HomeBuilding.FORGE)
        self.assertIsInstance(crafter, ForgeCrafter)
        nav.open.assert_called_once_with(HomeBuilding.FORGE, target_box)

    def test_building_session_switches_instances_checks_idle_and_returns_home(self) -> None:
        dummy = np.zeros((10, 10, 3), np.uint8)
        box_a = Box(100, 200, 120, 120, name="forge_a")
        box_b = Box(400, 200, 120, 120, name="forge_b")
        nav = BuildingNavigator(self.task)
        nav.ensure_list = Mock()
        nav.list_frame = Mock(return_value=dummy)
        nav.cards = Mock(return_value={(0, 0): box_a, (1, 0): box_b})
        nav.scroll = Mock(return_value=False)
        nav.seek = Mock()
        nav.open = Mock()
        nav.close = Mock()
        nav.leave_list = Mock()
        session = BuildingSession(nav)

        with patch.object(nav, "MAX_SCROLLS", 1):
            visible = session.index_buildings({HomeBuilding.FORGE}, exhaustive=True)
        self.assertEqual(visible[HomeBuilding.FORGE], 2)
        first = session.open(HomeBuilding.FORGE)
        self.assertIs(session.open(HomeBuilding.FORGE), first)
        nav.open.assert_called_once_with(HomeBuilding.FORGE, box_a)

        self.assertTrue(session.advance_instance(HomeBuilding.FORGE))
        nav.close.assert_called_once_with()
        self.assertFalse(session.advance_instance(HomeBuilding.FORGE))
        second = session.open(HomeBuilding.FORGE)
        self.assertIsNot(second, first)
        self.assertEqual(nav.open.call_args_list[-1], call(HomeBuilding.FORGE, box_b))

        with patch.object(self.task, "ui_ensure", return_value=True) as ui_ensure:
            session.finish_visit()
            self.assertEqual(session.locations, {})
            self.assertEqual(session.page, 0)
            nav.leave_list.assert_called_once_with()
            ui_ensure.assert_called_once()

            worker_idle = Mock()
            worker_idle.idle.return_value = True
            worker_busy = Mock()
            worker_busy.idle.return_value = False
            with (
                patch.object(nav, "MAX_SCROLLS", 1),
                patch.object(session, "open", side_effect=[worker_idle, worker_busy]),
            ):
                self.assertFalse(session.all_idle({HomeBuilding.FORGE: 2}))
            self.assertEqual(nav.leave_list.call_count, 2)
            self.assertEqual(session.locations, {})

        with (
            patch.object(self.task, "ui_ensure", return_value=False),
            self.assertRaises(HomeReadError),
        ):
            session.finish_visit()

    def test_ensure_materials_substitutes_alternative_and_closes_picker_when_all_depleted(self) -> None:
        recipe = FORGING_RECIPES["blazing_flame_guard_4"]
        red_detail = _paste_fixture("detail_lieyan_4_max4.webp", 965, 268)
        _draw_red_ratio(red_detail, *FORGE_INGREDIENT_COUNTS[0])
        clean_detail = _paste_fixture("detail_lieyan_4_max4.webp", 965, 268)

        picker_initial = _paste_fixture("material_picker.webp", 370, 250)
        _draw_red_ratio(picker_initial, 805 / 1920, 489 / 1080)
        picker_switched = picker_initial.copy()
        picker_switched[354:397, 953 - 36 : 953 + 36] = picker_initial[354:397, 805 - 36 : 805 + 36]

        self.panel.on_building = Mock(return_value=True)
        self.panel.read_quantity = Mock(return_value=1)
        self._replay_frames([red_detail, picker_initial, picker_initial, picker_switched, clean_detail])

        updated = self.panel.ensure_materials(red_detail, recipe)
        self.assertIs(updated, clean_detail)
        self.assertEqual(
            self.clicks,
            [
                (round(1021 / 1920, 4), round(786 / 1080, 4)),
                (round(953 / 1920, 4), round(420 / 1080, 4)),
                (round(PICKER_USE_POS[0], 4), round(PICKER_USE_POS[1], 4)),
            ],
        )

        self.clicks.clear()
        picker_all_red = picker_initial.copy()
        _draw_red_ratio(picker_all_red, 953 / 1920, 489 / 1080)
        _draw_red_ratio(picker_all_red, 1101 / 1920, 489 / 1080)
        self._replay_frames([red_detail, picker_all_red, picker_all_red, red_detail])
        with self.assertRaises(InsufficientMaterials):
            self.panel.ensure_materials(red_detail, recipe)
        self.assertIn((round(PICKER_CLOSE_POS[0], 4), round(PICKER_CLOSE_POS[1], 4)), self.clicks)

    def test_start_batch_corrects_quantity_and_retries_only_on_intact_preview(self) -> None:
        recipe = FORGING_RECIPES["blazing_flame_guard_4"]
        detail = _paste_fixture("detail_lieyan_4_max4.webp", 965, 268)
        self.panel.on_building = Mock(return_value=True)

        self.panel.read_quantity = Mock(side_effect=[1, 2, 2])
        self.panel.count_idle_slots = Mock(side_effect=[4, 4, 2, 2, 2])
        self.panel.count_claim_baskets = Mock(return_value=0)
        self._replay_frames([detail] * 8)

        actual = self.panel.start_batch(detail, recipe, requested=2, free_slots=4)
        self.assertEqual(actual, 2)
        self.assertEqual(
            self.clicks,
            [
                (round(FORGE_PLUS_POS[0], 4), round(FORGE_PLUS_POS[1], 4)),
                (round(FORGE_START_POS[0], 4), round(FORGE_START_POS[1], 4)),
            ],
        )

        self.clicks.clear()
        self.panel.read_quantity = Mock(side_effect=[1] + [4] * 100)
        self.panel.count_idle_slots = Mock(return_value=4)
        self._replay_frames([detail] * 80)

        with self.assertRaises(BatchUnconfirmed):
            self.panel.start_batch(detail, recipe, requested=4, free_slots=4)

        start_coord = (round(FORGE_START_POS[0], 4), round(FORGE_START_POS[1], 4))
        max_coord = (round(FORGE_MAX_POS[0], 4), round(FORGE_MAX_POS[1], 4))
        self.assertEqual(self.clicks[0], max_coord)
        self.assertGreater(self.clicks.count(start_coord), 1)

    def test_forge_start_observes_occupied_slots_even_if_the_preview_was_larger(self) -> None:
        recipe = FORGING_RECIPES["blazing_flame_guard_4"]
        detail = _paste_fixture("detail_lieyan_4_max4.webp", 965, 268)
        self.panel.on_building = Mock(return_value=True)
        self.panel.read_quantity = Mock(return_value=4)
        self.panel.count_idle_slots = Mock(side_effect=[4, 3, 3, 3])
        self.panel.count_claim_baskets = Mock(return_value=0)
        self._replay_frames([detail] * 8)
        self.assertEqual(self.panel.start_batch(detail, recipe, requested=4, free_slots=4), 1)
        self.assertEqual(len(self.clicks), 1)

    def test_forge_panel_select_planned_materials_and_targeting_guard(self) -> None:
        recipe = FORGING_RECIPES["gale_guard_4"]
        frame = _paste_fixture("detail_changfeng_4.webp", 965, 268)
        slot = forge_ui_slots(recipe)[1]
        self.assertEqual(selected_forge_option(frame, 1, slot), 0)

        # Already matches preferred option 0 -> no switch needed.
        with patch.object(self.panel, "_switch_slot_material") as switch:
            self.panel.select_planned_materials(frame, recipe, {slot.options[0].item.item_id})
        switch.assert_not_called()

        # Planner selected alternative option 1 (e.g. option 0 reserved for board) -> switches slot 1 to index 1.
        self.panel.read_quantity = Mock(return_value=1)
        with (
            patch.object(self.panel, "_reset_to_min_quantity", return_value=frame),
            patch.object(self.panel, "_switch_slot_material", return_value=frame) as switch,
        ):
            self.panel.select_planned_materials(frame, recipe, {slot.options[1].item.item_id})
        switch.assert_called_once_with(recipe, 1, 2, preferred_index=1)

        # Occupied targeting blueprint slot raises ForgeTargetingOccupiedError (never spends Weaving Patterns).
        with (
            patch("src.home.forge.forge_quantity_controls_visible", return_value=True),
            patch("src.home.forge.forge_targeting_unset", return_value=False),
            self.assertRaises(ForgeTargetingOccupiedError),
        ):
            self.panel.start_batch(frame, recipe, requested=1, free_slots=4)

    def test_locked_slots_prevent_substitution_and_start_batch_rejects_drifted_selection(self) -> None:
        gale = FORGING_RECIPES["gale_guard_4"]
        self.assertEqual(planned_slot_targets(gale, {353005}), {1: 1})
        self.assertEqual(planned_slot_targets(gale, {353002}), {1: 0})
        self.assertEqual(planned_slot_targets(gale, set()), {})

        # Locked multi-choice slot showing red raises InsufficientMaterials directly without opening picker.
        recipe = FORGING_RECIPES["blazing_flame_guard_4"]
        red_detail = _paste_fixture("detail_lieyan_4_max4.webp", 965, 268)
        _draw_red_ratio(red_detail, *FORGE_INGREDIENT_COUNTS[0])
        self.panel.on_building = Mock(return_value=True)
        self.panel.read_quantity = Mock(return_value=1)
        with (
            patch.object(self.panel, "_switch_slot_material") as switch,
            self.assertRaises(InsufficientMaterials),
        ):
            self.panel.ensure_materials(red_detail, recipe, locked_slots={0})
        switch.assert_not_called()

        # Drifted material selection before Start raises HomeReadError before invoking before_start or Start click.
        changfeng = _paste_fixture("detail_changfeng_4.webp", 965, 268)
        self.clicks.clear()
        before_start = Mock()
        self.panel.count_idle_slots = Mock(return_value=4)
        self.panel.read_quantity = Mock(return_value=1)
        self._replay_frames([changfeng] * 5)
        with self.assertRaisesRegex(HomeReadError, "material selection changed"):
            self.panel.start_batch(
                changfeng,
                gale,
                requested=1,
                free_slots=4,
                before_start=before_start,
                planned_slots={1: 1},
            )
        before_start.assert_not_called()
        self.assertNotIn((round(FORGE_START_POS[0], 4), round(FORGE_START_POS[1], 4)), self.clicks)

    def test_forge_crafter_maps_every_panel_outcome_to_enqueue_status(self) -> None:
        recipe = FORGING_RECIPES["azure_thunder_guard_1"]
        dummy = np.zeros((10, 10, 3), np.uint8)
        job = PlannedJob(
            kind="equip",
            target=50016,
            recipe_id=recipe.recipe_id,
            recipe_key="azure_thunder_guard_1",
            buildings=(HomeBuilding.FORGE,),
            quantity=3,
            inputs=((353016, 10),),
            slot_mode="unit",
            verify_output=True,
            request_ids=("req1",),
            verify_tabs=forge_verify_tabs(recipe, 50016),
            seconds_per_unit=recipe.seconds,
            batch_limit=4,
        )
        crafter = ForgeCrafter(self.panel)

        with patch.object(self.panel, "read_queue", return_value=(dummy, 0, 4)):
            self.assertEqual(crafter.enqueue(job).status, EnqueueStatus.QUEUE_FULL)

        for exc, expected in (
            (InsufficientMaterials("short"), EnqueueStatus.INSUFFICIENT_MATERIALS),
            (ForgeRecipeLockedError("locked"), EnqueueStatus.RECIPE_LOCKED),
            (ForgeTargetingOccupiedError("occupied"), EnqueueStatus.TARGETING_SLOT_OCCUPIED),
            (BatchUnconfirmed("unconfirmed"), EnqueueStatus.BATCH_UNCONFIRMED),
        ):
            with (
                self.subTest(expected=expected),
                patch.object(self.panel, "read_queue", return_value=(dummy, 4, 0)),
                patch.object(self.panel, "open_recipe", return_value=dummy),
                patch.object(self.panel, "ensure_materials", return_value=dummy),
                patch.object(self.panel, "start_batch", side_effect=exc),
            ):
                self.assertEqual(crafter.enqueue(job).status, expected)

        with (
            patch.object(self.panel, "read_queue", return_value=(dummy, 4, 0)),
            patch.object(self.panel, "open_recipe", return_value=dummy),
            patch.object(self.panel, "ensure_materials", return_value=dummy),
            patch.object(self.panel, "start_batch", return_value=3) as start_mock,
        ):
            res = crafter.enqueue(job)
        self.assertEqual(res.status, EnqueueStatus.ENQUEUED)
        self.assertEqual((res.quantity, res.slot, res.eta_seconds), (3, 0, recipe.seconds * 3))
        start_mock.assert_called_once()


class TerminalEquipmentBackendTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = TerminalStore(Path(temp.name) / "home" / "terminal.json")
        self.task = Mock(config={}, tr=str)
        self.task.loop.side_effect = lambda *_a, **_k: range(20)
        self.task.active_time.return_value = 1.0
        self.task.ui_ensure.return_value = True

    def test_terminal_state_equipment_requests_plus_n_semantics_rebind_and_cancel(self) -> None:
        self.assertEqual(MIN_EQUIP_QUANTITY, 1)
        self.assertEqual(MAX_EQUIP_QUANTITY, 999)

        wood, board = 300000, 350000
        bracelet = 50045
        sword = 50144
        state = TerminalState(account="acc_1")
        state.rules[board] = Rule(5, 2)

        for bad_item, bad_qty in (
            (wood, 1),
            (99999, 1),
            (50045.0, 1),
            (True, 1),
            (bracelet, 0),
            (bracelet, MAX_EQUIP_QUANTITY + 1),
            (bracelet, True),
            (bracelet, 2.0),
        ):
            with self.assertRaises(ValueError):
                state.request_equipment(bad_item, bad_qty)  # ty: ignore[invalid-argument-type]

        req = state.request_equipment(bracelet, 5)
        self.assertEqual(
            (req.kind, req.target, req.quantity, req.done, req.verify_output), ("equip", bracelet, 5, 0, True)
        )
        self.assertIsNone(req.baseline)
        self.assertTrue(req.awaiting_baseline)

        # Equipment requests are additive: additional orders append without overwriting existing progress.
        req.baseline = 12
        req.awaiting_baseline = False
        req.done = 3
        req.status = "原材料不足"
        state.equip_stock[bracelet] = 15
        second = state.request(bracelet, 8)
        self.assertEqual((second.kind, second.target, second.quantity, second.done), ("equip", bracelet, 8, 0))
        self.assertEqual((req.quantity, req.done, req.baseline, req.status), (5, 3, 12, "原材料不足"))
        self.assertEqual([r.id for r in state.equip_requests], [req.id, second.id])

        # Unverified equipment order appends with awaiting_baseline=False.
        direct = state.request_equipment(bracelet, 4, verify_output=False)
        self.assertFalse(direct.verify_output)
        self.assertFalse(direct.awaiting_baseline)

        state.equip_stock[sword] = 6
        sword_req = state.request_equipment(sword, 4)

        # Regular full scan preserves equip_stock & equip_requests.
        state.snapshot({wood: 20})
        self.assertEqual(state.equip_stock, {bracelet: 15, sword: 6})
        self.assertEqual([r.id for r in state.equip_requests], [req.id, second.id, direct.id, sword_req.id])

        with self.assertRaises(ValueError):
            state.rebind("acc_2")

        # Single-request cancel removes only the chosen request and returns False for unknown IDs.
        self.assertTrue(state.cancel_request(second.id))
        self.assertFalse(state.cancel_request(second.id))
        self.assertEqual([r.id for r in state.equip_requests], [req.id, direct.id, sword_req.id])

        state.cancel_pending()
        self.assertEqual(state.equip_requests, [])
        self.assertEqual(state.equip_stock, {bracelet: 15, sword: 6})
        self.assertIn(board, state.rules)
        self.assertTrue(state.stale)

        state.rebind("acc_2")
        self.assertEqual(state.account, "acc_2")
        self.assertEqual(state.equip_stock, {})
        self.assertEqual(state.equip_requests, [])

    def test_v3_store_roundtrip_v2_reset_and_validation(self) -> None:
        bracelet = 50045
        sword = 50144
        with self.store.edit() as state:
            state.apply_full_scan({300000: 12})
            state.equip_stock[bracelet] = 15
            req = state.request_equipment(bracelet, 3)
            req.baseline = 15
            req.awaiting_baseline = False
            req.done = 1
            state.request_equipment(sword, MAX_EQUIP_QUANTITY, verify_output=False)

        reloaded = TerminalStore(self.store.path).read()
        self.assertEqual(reloaded.equip_stock, {bracelet: 15})
        self.assertEqual(len(reloaded.equip_requests), 2)
        self.assertEqual((reloaded.equip_requests[0].done, reloaded.equip_requests[0].baseline), (1, 15))
        self.assertFalse(reloaded.equip_requests[1].verify_output)

        # Legacy v2 file resets cleanly to empty stale ledger and upgrades cleanly to v3 on next edit.
        self.store.path.write_text(json.dumps({"version": 2, "updated": 0, "stale": False}), encoding="utf-8")
        reset = self.store.read()
        self.assertTrue(reset.stale)
        self.assertEqual(reset.requests, [])

        with self.store.edit() as state:
            state.apply_full_scan({300000: 12})
        raw = json.loads(self.store.path.read_text(encoding="utf-8"))
        for invalid in (
            {"version": 99},
            {"equip_stock": {"300000": 1}},
            {"equip_stock": {"50045": -1}},
            {"requests": [{"id": "x", "kind": "equip", "target": 300000, "quantity": 1, "source": "manual"}]},
            {"requests": [{"id": "x", "kind": "equip", "target": bracelet, "quantity": 0, "source": "manual"}]},
            {
                "requests": [
                    {
                        "id": "x",
                        "kind": "item",
                        "target": 350000,
                        "quantity": 1,
                        "source": "board",
                        "verify_output": False,
                    }
                ]
            },
        ):
            with self.subTest(invalid=invalid):
                self.store.path.write_text(json.dumps(raw | invalid), encoding="utf-8")
                with self.assertRaises(ValueError):
                    self.store.read()

    def test_direct_unverified_forge_skips_backpack_and_completes_on_enqueue(self) -> None:
        sword = 50144  # 金装备 无瑕重刃
        with self.store.edit() as state:
            state.request_equipment(sword, 3, verify_output=False)

        dummy_box = Box(100, 100, 80, 80)
        sched = TerminalScheduler(self.task, self.store)
        with (
            patch("src.home.verifier.claim_home") as claim,
            patch.object(HomeInventory, "scan_tabs") as scan_tabs,
            patch.object(
                sched.buildings,
                "index_buildings",
                side_effect=lambda buildings, **_: (
                    sched.buildings.locations.__setitem__(HomeBuilding.FORGE, [(0, dummy_box)]),
                    Counter({HomeBuilding.FORGE: 1}),
                )[1],
            ),
            patch.object(sched.buildings, "open") as open_b,
            patch.object(sched.buildings, "finish_visit"),
        ):
            crafter = Mock()
            crafter.building = HomeBuilding.FORGE

            def fake_enqueue(job, *, before_start=None):
                self.assertEqual(job.quantity, 3)
                self.assertFalse(job.verify_output)
                assert before_start is not None
                before_start(3)
                return Mock(status=EnqueueStatus.ENQUEUED, quantity=3, slot=0, eta_seconds=180)

            crafter.enqueue.side_effect = fake_enqueue
            open_b.return_value = crafter
            self.assertTrue(sched.run())

        claim.assert_not_called()
        scan_tabs.assert_not_called()
        final = self.store.read()
        self.assertEqual(final.equip_requests, [])
        self.assertEqual(final.running, [])
        self.assertEqual(final.uncertain, [])

    def test_verified_forge_respects_delivery_reservation_and_downgrades_locked_candidate(self) -> None:
        purple = 50026  # 流光之音: candidates include torrent_guard_3 -> stone_shield_4 -> torrent_guard_4 -> torrent_guard_2
        target_obj = EQUIPMENT_TARGETS_BY_ID[purple]
        t2_recipe = FORGING_RECIPES["torrent_guard_2"]
        # Give plenty of t2 ingredients (and particles), plus reserve part of one material for delivery.
        stock: dict[int, int] = {
            700: 100,
            701: 100,
            702: 100,
            703: 100,
            704: 100,
            705: 100,
            706: 100,
            707: 100,
            708: 100,
        }
        for slot in t2_recipe.ingredients:
            for opt in slot.options:
                if opt.item.item_id in BACKPACK_ITEMS:
                    stock[opt.item.item_id] = max(stock.get(opt.item.item_id, 0), opt.count * 10)
        for cand in target_obj.candidates:
            for slot in cand.recipe.ingredients:
                for opt in slot.options:
                    if opt.item.item_id in BACKPACK_ITEMS:
                        stock[opt.item.item_id] = max(stock.get(opt.item.item_id, 0), opt.count * 10)

        with self.store.edit() as state:
            state.request_equipment(purple, 1, verify_output=True)

        dummy_box = Box(100, 100, 80, 80)
        sched = TerminalScheduler(self.task, self.store)
        seen_recipes: list[str] = []

        with (
            patch("src.home.verifier.claim_home"),
            patch.object(
                HomeInventory,
                "scan_tabs",
                side_effect=[(Counter(stock), {purple: 2}), (Counter(stock), {purple: 3})],
            ) as scan_tabs,
            patch.object(
                sched.buildings,
                "index_buildings",
                side_effect=lambda buildings, **_: (
                    sched.buildings.locations.__setitem__(HomeBuilding.FORGE, [(0, dummy_box)]),
                    Counter({HomeBuilding.FORGE: 1}),
                )[1],
            ),
            patch.object(sched.buildings, "open") as open_b,
            patch.object(sched.buildings, "finish_visit"),
        ):
            crafter = Mock()
            crafter.building = HomeBuilding.FORGE

            def fake_enqueue(job, *, before_start=None):
                seen_recipes.append(job.recipe_key)
                if job.recipe_key != "torrent_guard_2":
                    return Mock(status=EnqueueStatus.RECIPE_LOCKED, quantity=0, slot=0, eta_seconds=0, detail="locked")
                assert before_start is not None
                before_start(4)
                return Mock(status=EnqueueStatus.ENQUEUED, quantity=4, slot=0, eta_seconds=240)

            crafter.enqueue.side_effect = fake_enqueue
            open_b.return_value = crafter
            self.assertTrue(sched.run())

        self.assertEqual(seen_recipes[-1], "torrent_guard_2")
        self.assertGreaterEqual(len(seen_recipes), 2)
        self.assertEqual(scan_tabs.call_count, 2)
        final = self.store.read()
        self.assertEqual(final.equip_requests, [])
        self.assertEqual(final.equip_stock[purple], 3)

    def test_resumed_verified_equip_met_offline_completes_without_entering_forge(self) -> None:
        bracelet = 50045
        with self.store.edit() as state:
            req = state.request_equipment(bracelet, 2, verify_output=True)
            req.baseline = 15
            req.awaiting_baseline = False

        sched = TerminalScheduler(self.task, self.store)
        with (
            patch("src.home.verifier.claim_home") as claim,
            patch.object(HomeInventory, "scan_tabs", return_value=(Counter(), {bracelet: 17})) as scan_tabs,
            patch.object(sched.buildings, "index_buildings") as idx,
        ):
            self.assertTrue(sched.run())

        claim.assert_called_once()
        scan_tabs.assert_called_once()
        idx.assert_not_called()
        final = self.store.read()
        self.assertEqual(final.equip_stock[bracelet], 17)
        self.assertEqual(final.equip_requests, [])

    def test_home_verifier_batches_regular_particles_and_equipment_in_one_visit(self) -> None:
        verifier = HomeVerifier(self.task)
        with (
            patch("src.home.verifier.claim_home") as claim,
            patch.object(HomeInventory, "scan_tabs", return_value=(Counter({700: 50, 353016: 20}), {50016: 2})) as scan,
        ):
            res = verifier.verify_tabs({("bag", 10), ("bag", 33)}, equip_ids={50016})
        claim.assert_called_once_with(self.task)
        scan.assert_called_once()
        self.assertIn(("equip", EQUIPMENT_TARGETS_BY_ID[50016].slot), res.tabs)
        self.assertEqual(res.bag_counts[700], 50)
        self.assertEqual(res.equip_counts[50016], 2)


if __name__ == "__main__":
    unittest.main()
