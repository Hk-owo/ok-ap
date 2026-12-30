from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from src.combat import TeamManager
from src.data.char_templates import (
    BUILTIN_CHAR_PORTRAITS_DIR,
    CharTemplateStore,
    load_builtin_char_portraits,
    load_builtin_char_templates,
)
from src.image.team_portraits import PORTRAIT_SIZE, builtin_portrait_crop, portrait_score, read_slot_knockout
from tools.extract_char_portraits import MOD_ROOT, ROOT, _publish, portrait_sources
from tools.game_assets import configure_unitypy, decode_texture2d
from tools.game_cdn import GameResources


class TestKnockoutBadge(unittest.TestCase):
    def test_empty_hp_requires_the_diagonal_badge(self):
        image = np.zeros((1080, 1920, 3), np.uint8)
        sample = cv2.imread(str(Path(__file__).parent / "fixtures/combat/knocked_out.webp"))
        assert sample is not None
        image[199:455, 1678:1878] = sample
        for width in (1280, 1600, 1920, 2560, 3840):
            with self.subTest(width=width):
                frame = cv2.resize(image, (width, width * 9 // 16))
                self.assertEqual([read_slot_knockout(frame, i) for i in range(3)], [False, False, True])
        # 生命条被遮住、仅剩灰色头像或整帧丢失均不应视为阵亡。
        image[260:271, 1686:1697] = 0
        image[392:427, 1775:1810] = 100
        self.assertIsNone(read_slot_knockout(image, 0))
        self.assertIsNone(read_slot_knockout(image, 2))
        self.assertIsNone(read_slot_knockout(None, 0))
        for index in (-1, 3):
            self.assertIsNone(read_slot_knockout(image, index))


class TestBuiltinPortraits(unittest.TestCase):
    def test_lossless_textures_and_all_static_characters(self):
        index = json.loads((BUILTIN_CHAR_PORTRAITS_DIR / "index.json").read_bytes())
        self.assertEqual(set(index), {p.name for p in BUILTIN_CHAR_PORTRAITS_DIR.glob("*.webp")})
        self.assertFalse(list(BUILTIN_CHAR_PORTRAITS_DIR.glob("*.png")))
        registered = {spec.canonical_name for spec in TeamManager().factory.characters}
        self.assertEqual(set(index.values()), registered)
        templates = load_builtin_char_templates(BUILTIN_CHAR_PORTRAITS_DIR)
        self.assertEqual(len(templates), len(index))
        for filename, template in zip(index, templates, strict=True):
            raw = (BUILTIN_CHAR_PORTRAITS_DIR / filename).read_bytes()
            self.assertEqual(raw[8:16], b"WEBPVP8L")
            texture = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
            assert texture is not None
            size = 664 if template.char_name == "Starborn" else 336
            self.assertEqual(texture.shape, (size, size, 4))
            self.assertEqual((texture[:, :, 3].min(), texture[:, :, 3].max()), (0, 255))
            self.assertEqual(template.uuid, "")
            self.assertIsNotNone(template.image)
            assert template.image is not None
            self.assertEqual(template.image.shape, (PORTRAIT_SIZE, PORTRAIT_SIZE, 4))
            self.assertEqual(portrait_score(np.zeros((56, 56, 3), np.uint8), template.image), 0)

    def test_all_static_skins_on_dark_and_light_backgrounds(self):
        index = json.loads((BUILTIN_CHAR_PORTRAITS_DIR / "index.json").read_bytes())
        expected = {
            "default_femalehead3.webp": "Starborn",
            "default_malehead3.webp": "Starborn",
            "tex_icon_hero_m_101029.webp": "TushanXiaoyu",
            "tex_icon_hero_m_104001_p1.webp": "MinamotoChiyo",
            "tex_icon_hero_m_107001_p1.webp": "Symphoria",
            "tex_icon_hero_m_107003_p1.webp": "Abby",
            "tex_icon_hero_m_109002_p1.webp": "Shalle",
        }
        self.assertLessEqual(expected.items(), index.items())
        with TemporaryDirectory() as tmp:
            manager = TeamManager(CharTemplateStore(Path(tmp)), builtin_dir=BUILTIN_CHAR_PORTRAITS_DIR)
            for filename, template in zip(index, manager._builtin(), strict=True):
                assert template.image is not None
                color = template.image[:, :, :3]
                alpha = template.image[:, :, 3:] / 255
                for background in (0, 245):
                    with self.subTest(filename=filename, background=background):
                        sample = (color * alpha + background * (1 - alpha)).astype(np.uint8)
                        match = manager._match(sample, (), capture=False, extra_names=())
                        self.assertEqual(match.char_name, index[filename])

    def test_real_hud_recognition_without_local_bindings(self):
        with TemporaryDirectory() as tmp:
            manager = TeamManager(CharTemplateStore(Path(tmp)), builtin_dir=BUILTIN_CHAR_PORTRAITS_DIR)
            for screenshot, expected in {
                "20260918_224930": ["Starborn", "Abby", "Anais"],
                "20260924_233956": ["TushanXiaoyu", "Maple", "Metsa"],
                "20261127_005435": ["TushanXiaoyu", "Starborn", "HanYouyou"],
            }.items():
                with self.subTest(screenshot=screenshot):
                    frame = cv2.imread(f"ok_templates/screenshot_{screenshot}.png")
                    self.assertEqual([s.char_name for s in manager.observe(frame)], expected)
            self.assertFalse(manager.store.index.exists())

    def test_team_manager_auto_identifies_from_builtin_and_saves_local_uuid(self):
        texture = cv2.imread(str(BUILTIN_CHAR_PORTRAITS_DIR / "tex_icon_hero_m_101029.webp"))
        assert texture is not None
        portrait = cv2.resize(texture[82:222, 98:238], (56, 56), interpolation=cv2.INTER_AREA)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            manager = TeamManager(CharTemplateStore(folder), builtin_dir=BUILTIN_CHAR_PORTRAITS_DIR)
            with (
                patch("src.combat.team_manager.valid_frame", return_value=True),
                patch("src.combat.team_manager.read_team_hud", return_value=(100.0, 0.0, 0.0)),
                patch("src.combat.team_manager.slot_portrait", return_value=portrait),
            ):
                slots = manager.observe(np.zeros((10, 10, 3), dtype=np.uint8), capture=True)

            self.assertEqual(slots[0].char_name, "TushanXiaoyu")
            self.assertIsNotNone(slots[0].template_id)
            bindings = json.loads((folder / "bindings.json").read_text(encoding="utf-8"))
            self.assertEqual(bindings[slots[0].template_id], "TushanXiaoyu")
            self.assertTrue((folder / f"{slots[0].template_id}.png").is_file())

    def test_builtin_portraits_recognize_existing_ingame_screenshots(self):
        user_bindings_path = Path("user_data/char/bindings.json")
        if not user_bindings_path.is_file():
            self.skipTest("No local user_data/char/bindings.json present")
        bindings = json.loads(user_bindings_path.read_text(encoding="utf-8"))
        candidates = {
            uuid: name
            for uuid, name in bindings.items()
            if name in {"TushanXiaoyu", "Ruby", "Mitty", "Maple"} and (Path("user_data/char") / f"{uuid}.png").is_file()
        }
        if not candidates:
            self.skipTest("No target in-game portraits present in user_data/char")
        with TemporaryDirectory() as tmp:
            manager = TeamManager(CharTemplateStore(Path(tmp)), builtin_dir=BUILTIN_CHAR_PORTRAITS_DIR)
            builtin = manager._builtin()
            for uuid, expected in candidates.items():
                img = cv2.imdecode(
                    np.frombuffer((Path("user_data/char") / f"{uuid}.png").read_bytes(), np.uint8),
                    cv2.IMREAD_COLOR,
                )
                assert img is not None
                matched = manager._match(img, (), capture=False, extra_names=())
                self.assertGreater(len(builtin), 0)
                self.assertEqual(
                    matched.char_name, expected, f"uuid={uuid} matched {matched.char_name} ({matched.similarity})"
                )
                self.assertGreaterEqual(matched.similarity, TeamManager.BUILTIN_MATCH_THRESHOLD)


class TestPortraitExtraction(unittest.TestCase):
    def test_cached_game_textures_match_webp_pixel_for_pixel(self):
        index = json.loads((BUILTIN_CHAR_PORTRAITS_DIR / "index.json").read_bytes())
        resources = GameResources("cn")
        with patch("tools.game_cdn.requests.get", side_effect=unittest.SkipTest("本机缺少国服头像资源包")):
            assets = resources.assets_by_prefix(ROOT) | resources.assets_by_prefix(MOD_ROOT)
            unity = configure_unitypy()
            for filename, name in index.items():
                folder = MOD_ROOT if name == "Starborn" else ROOT
                path = folder + Path(filename).with_suffix(".png").name
                with decode_texture2d(unity, resources.read_bundle(assets[path]), path) as source:
                    webp = cv2.imread(str(BUILTIN_CHAR_PORTRAITS_DIR / filename), cv2.IMREAD_UNCHANGED)
                    assert webp is not None
                    self.assertTrue(np.array_equal(webp, cv2.cvtColor(np.asarray(source), cv2.COLOR_RGBA2BGRA)), path)

    def test_player_uses_configured_battle_photos_only(self):
        hero = "UI/Icon/HeroM/tex_icon_hero_m_1.png"
        player = "UI/Icon/HeroM/tex_icon_hero_m_2.png"
        duel = "UI/Icon/KiboDuelAvatar/tex_icon_kiboduel_avatar_left_2.png"
        tables = {
            "hero": [
                {"id": 1, "isUsable": 1, "englishName": "ABBY"},
                {"id": 2, "isUsable": 1, "englishName": "STARBORN", "kiboDuelAvatar": duel},
            ],
            "hero_clothing": [
                {"hero": 1, "clothingid": 1, "avatarTexture": hero, "icon": ""},
                {"hero": 2, "clothingid": 2, "avatarTexture": player, "icon": ""},
            ],
            "player_avatar": [{"heroid": 2}],
        }
        archive = MagicMock()
        archive.get_table.side_effect = lambda name: MagicMock(rows=tables[name])
        assets = {"Assets/Arts/" + name for name in (hero, player, duel)}
        photos = {MOD_ROOT + f"default_{sex}head8.png" for sex in ("female", "male")}
        assets.update(photos)
        assets.add(MOD_ROOT + "default_femalehead1.png")
        battle = {"Name": "head8"}
        self.assertEqual(
            portrait_sources(archive, assets, ["Abby", "Starborn"], battle=battle),
            {"Assets/Arts/" + hero: "Abby", **dict.fromkeys(photos, "Starborn")},
        )
        assets.remove(MOD_ROOT + "default_malehead8.png")
        with self.assertRaisesRegex(ValueError, "default_malehead8"):
            portrait_sources(archive, assets, ["Abby", "Starborn"], battle=battle)

    def test_new_hero_and_skin_follow_table_references(self):
        default = "UI/Icon/HeroM/tex_icon_hero_m_123456.png"
        skin = "UI/Icon/HeroM/tex_icon_hero_m_999999_p3.png"
        tables = {
            "hero": [
                {"id": 123456, "isUsable": 1, "englishName": "NEW HERO"},
                {"id": 123457, "isUsable": 0, "englishName": "NPC"},
            ],
            "hero_clothing": [
                {"hero": 123456, "clothingid": 123456, "avatarTexture": f"UI/Texture/L.png,{default}", "icon": ""},
                {"hero": 123456, "clothingid": 1234563, "avatarTexture": skin, "icon": skin},
                {"hero": 123457, "clothingid": 123457, "avatarTexture": "", "icon": ""},
            ],
            "player_avatar": [],
        }
        archive = MagicMock()
        archive.get_table.side_effect = lambda name: MagicMock(rows=tables[name])
        assets = {"Assets/Arts/" + name for name in (default, skin)}
        self.assertEqual(portrait_sources(archive, assets, ["NewHero"]), dict.fromkeys(assets, "NewHero"))
        with self.assertRaisesRegex(ValueError, "1234563"):
            portrait_sources(archive, {"Assets/Arts/" + default}, ["NewHero"])

    def test_different_characters_cannot_share_a_texture(self):
        archive = MagicMock()
        path = "UI/Icon/HeroM/tex_icon_hero_m_1.png"
        tables = {
            "hero": [{"id": i, "isUsable": 1, "englishName": f"HERO {i}"} for i in (1, 2)],
            "hero_clothing": [{"hero": i, "clothingid": i, "avatarTexture": path, "icon": ""} for i in (1, 2)],
            "player_avatar": [],
        }
        archive.get_table.side_effect = lambda name: MagicMock(rows=tables[name])
        with self.assertRaisesRegex(ValueError, "冲突"):
            portrait_sources(archive, {"Assets/Arts/" + path}, ["Hero1", "Hero2"])

    def test_interrupted_update_keeps_old_images_and_index(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            stage = output / "stage"
            stage.mkdir()
            (output / "index.json").write_text('{"same.webp":"Old"}')
            (output / "same.webp").write_bytes(b"old")
            (stage / "same.webp").write_bytes(b"replacement")
            (stage / "extra.webp").write_bytes(b"new")
            with self.assertRaises(FileNotFoundError):
                _publish(output, stage, dict.fromkeys(["same.webp", "extra.webp", "missing.webp"], "New"))
            self.assertEqual((output / "same.webp").read_bytes(), b"old")
            self.assertFalse((output / "extra.webp").exists())
            self.assertEqual(json.loads((output / "index.json").read_bytes()), {"same.webp": "Old"})

    def test_update_only_removes_previously_indexed_images(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            stage = output / "stage"
            stage.mkdir()
            (output / "index.json").write_text('{"old.png":"Old","retired.webp":"Old"}')
            for name in ("old.png", "retired.webp", "other.webp"):
                (output / name).write_bytes(b"old")
            (stage / "new.webp").write_bytes(b"new")
            _publish(output, stage, {"new.webp": "New"})
            self.assertEqual({p.name for p in output.iterdir()}, {"index.json", "stage", "new.webp", "other.webp"})
            self.assertEqual(json.loads((output / "index.json").read_bytes()), {"new.webp": "New"})

    def test_builtin_portrait_crop_and_display_pixmap(self):
        from PySide6.QtWidgets import QApplication

        from src.gui.character_tab import portrait_pixmap

        _ = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        registered = {spec.canonical_name for spec in TeamManager().factory.characters}
        portraits = load_builtin_char_portraits(BUILTIN_CHAR_PORTRAITS_DIR)
        self.assertEqual(set(portraits), registered)
        for name, image in portraits.items():
            with self.subTest(name=name):
                self.assertEqual(image.ndim, 3)
                self.assertEqual(image.shape[2], 4)
                pixmap = portrait_pixmap(image)
                self.assertFalse(pixmap.isNull())
                self.assertEqual((pixmap.width(), pixmap.height()), (image.shape[1], image.shape[0]))
        self.assertIsNone(builtin_portrait_crop(np.zeros((100, 100, 4), np.uint8)))
        self.assertIsNone(builtin_portrait_crop(np.zeros((336, 336, 3), np.uint8)))
