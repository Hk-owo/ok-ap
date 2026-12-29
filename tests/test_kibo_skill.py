import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

import numpy as np
from ok import TaskDisabledException

from src.config import config
from src.data.lang import get_lang_accessor
from src.data.page import page_main, page_menu
from src.image import kibo_survey as kb
from src.tasks import kibo_plan as plan
from src.tasks.kibo_abyss import AbyssSurvey
from src.tasks.onetime.kibo_skill_task import KiboSkillTask
from src.tasks.queue_members import ReviewRequired, registered, task_options


class SurveyTests(unittest.TestCase):
    def setUp(self):
        self.task = Mock(lang=get_lang_accessor("zh_CN"), queue_context=None, current_account_id="one", current_user="")
        self.task.is_loading_screen.return_value = False
        self.task.ocr.return_value = []
        self.task.active_time.return_value = 10.0
        self.s = AbyssSurvey(self.task)

    def test_registry_and_queue_overrides(self):
        target = KiboSkillTask(Mock(pause_start=None), Mock())
        module, cls = type(target).__module__, type(target).__name__
        self.assertIn([module, cls], config["onetime_tasks"])
        host = Mock(onetime_tasks=[target])
        self.assertIs(registered(host)[module + "." + cls], target)
        target.config = {}
        cfg = task_options(target, {"每日调查分钟": 12, "调查次数档位": "3"}, "")
        self.assertEqual((cfg["调查备用小队"], cfg["每日调查分钟"], cfg["调查次数档位"]), (9, 12, "3"))

    def test_slot_glow_survives_warm_background_but_requires_a_unique_edge(self):
        f = np.full((1080, 1920, 3), (144, 151, 146), np.uint8)
        for slot, (x, y) in enumerate(kb.PET_CENTERS):
            single = f.copy()
            single[y + 15 : y + 35, x + 51 : x + 57] = (236, 235, 191)
            self.assertEqual(kb.selected_slot(single), slot)
            single[y + 15 : y + 35, x + 68 : x + 74] = (236, 235, 191)
            self.assertIsNone(kb.selected_slot(single))
        for x, y in kb.PET_CENTERS[:2]:
            f[y + 15 : y + 35, x + 51 : x + 57] = (236, 235, 191)
        self.assertIsNone(kb.selected_slot(f))

    def test_exact_species_and_page_numbers(self):
        catalog = self.s.catalog
        self.assertEqual(catalog.species("异色菇噜噜"), "菇噜噜")
        self.assertEqual(kb.Codex(get_lang_accessor("en_US")).species("星彩菇噜噜"), "菇噜噜")
        for text in ("家园中", "苗鸡", "小芽狐骑乘", ""):
            self.assertIsNone(catalog.species(text))
        self.assertEqual(catalog.page_index(["NO.1", "NO.2", "", "", "", "", ""]), 0)
        self.assertIsNone(catalog.page_index(["NO.1", "NO.2", "NO.22", "", "", "", ""]))
        self.assertIsNone(catalog.page_index(["", "", "", "NO.4", "", "", ""]))
        self.assertEqual(kb.counter("３／１０"), (3, 10))
        for raw in ("0/20", "3/15", "5/3", "0/10", "3"):
            self.assertIsNone(kb.counter(raw))

    def test_client_survey_text_resolves_the_same_species_and_tiers(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        title, counter = Mock(), Mock()
        title.center.return_value = (1590, 444)
        counter.center.return_value = (1480, 491)
        for server, locale in (("cn", "zh_CN"), ("jp", "ja_JP"), ("tw", "zh_TW")):
            with self.subTest(server=server):
                data = json.loads(Path(__file__).with_name("fixtures").joinpath(f"{server}_ocr.json").read_bytes())
                examples = data["examples"]["kibo_survey"]
                self.task.lang = get_lang_accessor(locale)
                survey = AbyssSurvey(self.task)
                catalog = survey.catalog
                self.assertEqual([catalog.squad_name(t) for t in examples["squad_name"]], list(range(1, 11)))
                self.assertEqual(catalog.entry_number(examples["entry_number"][0]), "1")
                for key in ("shiny", "star_color", "flash"):
                    prefix = data["examples"]["kibo_hut"][key][0]
                    self.assertEqual(catalog.species(prefix + catalog.names["迅狼"]), "迅狼")
                have = 0
                for text, goal in zip(examples["skill"], kb.TIERS, strict=True):
                    title.name, counter.name = text, f"{have}/{goal}"
                    self.assertEqual(survey._skill_row(frame, "迅狼", [title, counter]), (have, goal))
                    self.assertIsNone(survey._skill_row(frame, "夜蝠", [title, counter]))
                    have = goal
                title.name = data["exclusions"]["kibo_survey"]["skill"][0]
                self.assertIsNone(survey._skill_row(frame, "迅狼", [title, counter]))

    def test_original_skill_name_on_translated_card_requires_its_exact_form_number(self):
        self.task.lang = get_lang_accessor("zh_TW")
        survey = AbyssSurvey(self.task)
        self.assertEqual(survey.catalog.species("珍跡諾諾的豬"), "拱拱")
        frame = np.zeros((1080, 1920, 3), np.uint8)
        title, counter = Mock(), Mock()
        title.name, counter.name = "累計施放拱拱主動戰鬥技能3次", "0/3"
        title.center.return_value = (1590, 444)
        counter.center.return_value = (1480, 491)
        survey.text = Mock(side_effect=["NO.145", "NO.145A"])
        self.assertIsNone(survey._skill_row(frame, "拱拱", [title, counter]))
        self.assertEqual(survey._skill_row(frame, "拱拱", [title, counter]), (0, 3))

    def test_tier_efficiency_and_limits(self):
        data = {
            "小芽狐": (15, 25, 30),
            "蒜鸟": (0, 3, 10),
            "菇噜噜": (9, 10, 20),
            "目绒兔": (0, 3, 30),
            "晶晶萤": (0, 3, 0),
        }
        group = plan.choose(data, data, 15)
        self.assertEqual(group, ["菇噜噜", "目绒兔", "蒜鸟"])
        self.assertEqual(plan.goals(group, data, 15), {"菇噜噜": 6, "蒜鸟": 15, "目绒兔": 15})
        self.assertEqual(plan.choose(data, data, 3), ["目绒兔", "蒜鸟"])
        self.assertEqual(plan.goals(["小芽狐"], data, 50), {"小芽狐": 10})

    def test_record_time_and_ownership(self):
        with tempfile.TemporaryDirectory() as d:
            r = plan.Record(self.task, 9, Path(d))
            r.team["signature"] = [4] * 6
            r.progress["蒜鸟"] = (3, 10, 20)
            self.task.active_time.return_value = 81
            r.save()
            self.assertEqual(plan.Record(self.task, 9, Path(d)).spent, 71)
            self.assertFalse(plan.Record(self.task, 8, Path(d)).team)
            data = json.loads(r.path.read_bytes())
            data["day"] = "2000-12-20"
            r.path.write_text(json.dumps(data), encoding="utf8")
            r = plan.Record(self.task, 9, Path(d))
            self.assertEqual(r.spent, 0)
            self.assertIn("蒜鸟", r.progress)
            self.task.current_account_id = "two"
            self.assertFalse(plan.Record(self.task, 9, Path(d)).progress)

    def test_no_changes_to_an_unowned_team(self):
        self.s.squad = Mock(return_value=np.zeros((1080, 1920, 3), dtype=np.uint8))
        with patch.object(kb, "new_party", return_value=False), self.assertRaises(ValueError):
            self.s.check_editor(9, {}, allow_empty=True)
        self.task.click.assert_not_called()
        self.assertFalse(kb.matches([1] * 6, [1] * 5 + [0xFFFFFFFF]))

    def test_cast_waits_for_slot_then_cooldown(self):
        s = self.s
        s.frames = Mock(return_value=iter(range(8)))
        s.in_stage = lambda f: f != 0
        s.key = Mock()
        self.task.active_time.side_effect = [0, 0.3, 1.9, 2]
        with (
            patch("src.tasks.kibo_abyss.TeamManager.team_state", side_effect=lambda f: (None, int(f > 2), 3)),
            patch("src.tasks.kibo_abyss.skill_ready", side_effect=[True, True, True, False, False]),
        ):
            self.assertTrue(s.cast(1))
        self.assertEqual(s.key.call_args_list, [call("2", 0.64), call("2", 0.64), call("q", 0.32), call("q", 0.32)])

    def test_unknown_frames_do_not_authorize_input(self):
        self.task.loop.return_value = [None, np.zeros((1080, 1920, 3), dtype=np.uint8)]
        self.s.text = Mock(return_value="")
        with self.assertRaises(TimeoutError):
            self.s.cast(0)
        self.task.click.assert_not_called()
        self.task.send_key.assert_not_called()

    def test_reward_only_from_codex_and_once(self):
        s = self.s
        s.codex = Mock()
        s.codex_grid = lambda f: 1
        s.tap = Mock()
        s.frames = Mock(return_value=iter(["星临图志调查奖励"] * 2 + ["调查等级提升点击继续", "星临图志", "星临图志"]))
        s.text = Mock(side_effect=lambda f, *args: f)
        self.assertTrue(s.claim())
        self.assertEqual(s.tap.call_args_list, [call(1836, 975, 1.32), call(960, 985, 1.1)])

    def test_unactivated_team_confirmation_is_specific(self):
        s = self.s
        s.text = Mock(side_effect=lambda f, x, *args: f if x == 639 else "确认")
        s.edit = s.at = s.team = Mock(return_value=False)
        s.tap = Mock()
        s.leave_panel("当前队伍预设尚未启用")
        s.leave_panel("当前队伍要直接退出吗?")
        s.tap.assert_not_called()
        s.leave_panel("当前队伍预设尚未启用，您要直接退出吗?")
        s.tap.assert_called_once_with(1248, 661, 1)

    def test_field_dismisses_late_rewards_before_using_the_next_frame(self):
        s = self.s
        reward = "调查等级提升点击继续"
        s.frames = Mock(return_value=["loading", reward, reward, "popup", "bond", "menu", "world"])
        self.task.is_loading_screen.side_effect = lambda f: f == "loading"
        self.task._handle_bond_level_up.side_effect = lambda f: f == "bond"
        self.task.handle_claim_popup.side_effect = lambda f: f == "popup"
        s.at = Mock(side_effect=lambda page, f: page is (page_menu if f == "menu" else page_main))
        s.text = Mock(side_effect=lambda f, *args: f)
        s.key, s.tap, s.claim = Mock(), Mock(), Mock()
        s.field()
        self.assertEqual(s.tap.call_args_list, [call(960, 985, 1.1)] * 2)
        s.key.assert_called_once_with("esc", 1.04)
        s.claim.assert_not_called()
        self.assertNotIn(call("loading"), self.task._handle_bond_level_up.call_args_list)

    @patch("src.tasks.kibo_survey.panel_close_visible", side_effect=lambda f: f == "cross")
    def test_field_rechecks_grid_and_exit_when_titles_are_unreadable(self, close):
        s = self.s
        s.frames = Mock(return_value=["grid", "grid", "unknown", "cross", "world"])
        self.task._handle_bond_level_up.return_value = self.task.handle_claim_popup.return_value = False
        self.task.find_one.return_value = None
        s.text = Mock(return_value="")
        s.at = Mock(side_effect=lambda page, f: page is page_main and f == "world")
        s.codex_grid = lambda f: 0 if f == "grid" else None
        s.key = Mock()
        s.field()
        self.assertEqual(s.key.call_args_list, [call("esc", 1.04)] * 3)
        self.assertEqual(close.call_args_list, [call("grid"), call("grid"), call("unknown"), call("cross")])
        self.task.click.assert_not_called()

    def test_field_times_out_without_input_and_keeps_last_frame(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.task.loop.return_value = [None, frame, None]
        self.task._handle_bond_level_up.return_value = self.task.handle_claim_popup.return_value = False
        self.task.find_one.return_value = None
        self.s.at = Mock(return_value=False)
        with self.assertRaisesRegex(TimeoutError, "Kibo survey: field"):
            self.s.field()
        self.task.screenshot.assert_called_once_with("KiboSurvey_Field", frame=frame)
        self.task.loop.side_effect = TaskDisabledException()
        with self.assertRaises(TaskDisabledException):
            self.s.field()
        self.task.click.assert_not_called()
        self.task.send_key.assert_not_called()

    def test_completed_skill_requires_its_own_tick_and_final_target(self):
        f = np.zeros((1080, 1920, 3), np.uint8)

        def word(text, x, y):
            box = Mock()
            box.name = text
            box.center.return_value = (x, y)
            return box

        words = [word("生态记录", 1366, 406), word("累计释放松野鹿主动战斗技能", 1590, 459), word("50次", 1487, 482)]
        self.task.ocr.return_value = words
        self.assertIsNone(self.s.detail(f, "松野鹿"))
        f[563:572, 1355:1367, 1] = 180  # Only the level row is checked.
        self.assertIsNone(self.s.detail(f, "松野鹿"))
        f[466:475, 1355:1367, 1] = 180
        self.assertEqual(self.s.detail(f, "松野鹿"), (50, 50, None))
        words.reverse()
        self.assertEqual(self.s.detail(f, "松野鹿"), (50, 50, None))
        words.reverse()
        self.assertIsNone(self.s.detail(f, "风剪鹰"))
        words[1].name = "累计释放小夜蝠主动战斗技能"
        self.assertIsNone(self.s.detail(f, "夜蝠"))
        words[1].name = "累计释放松野鹿主动战斗技能"
        words[-1].name = "25次"
        self.assertIsNone(self.s.detail(f, "松野鹿"))
        words[-1].name = "50次"
        words.append(word("25/50", 1491, 485))
        self.assertEqual(self.s.detail(f, "松野鹿"), (25, 50, None))

    def test_completed_single_line_is_credited_once_and_skipped(self):
        f = np.zeros((1080, 1920, 3), np.uint8)
        f[466:475, 1355:1367, 1] = 180
        words = [Mock(), Mock(), Mock()]
        for box, text, center in zip(
            words,
            ("下一等级(20/30)", "生态记录", "累计释放蒜绒主动战斗技能50次"),
            ((1540, 273), (1366, 406), (1602, 471)),
            strict=True,
        ):
            box.name = text
            box.center.return_value = center
        self.task.ocr.return_value = words
        self.task.loop.return_value = [f]
        self.s.codex = Mock(return_value=f)
        self.s.field = Mock()
        self.s.claim = Mock(return_value=False)
        record = Mock(progress={"蒜绒": (25, 50, 30)}, data={"day": "2026-12-25"})
        self.assertTrue(self.s.credit(record, ["蒜绒"], {"蒜绒": 25}))
        self.assertEqual(record.progress["蒜绒"], (50, 50, 30))
        self.assertEqual((self.s.total, self.s.steps), (25, 1))
        self.assertEqual(plan.choose(["蒜绒"], record.progress, 50), [])
        self.assertFalse(self.s.credit(record, ["蒜绒"], {"蒜绒": 50}))
        self.assertEqual((self.s.total, self.s.steps), (25, 1))

    def test_progress_needs_two_matching_reads(self):
        s = self.s
        s.codex = Mock(return_value=1)
        self.task.loop.return_value = [2, 3]
        s.detail = Mock(side_effect=[(3, 10, 20), (4, 10, 20), (4, 10, 20)])
        self.assertEqual(s.read(["蒜鸟"]), {"蒜鸟": (4, 10, 20)})

    def test_optional_xp_may_disappear_between_matching_skill_counts(self):
        self.s.codex = Mock(return_value=1)
        self.task.loop.return_value = [2]
        self.s.detail = Mock(side_effect=[(15, 25, 20), (15, 25, None)])
        self.assertEqual(self.s.read(["怯影之翼"]), {"怯影之翼": (15, 25, 20)})

    def test_loading_frame_is_not_an_empty_party(self):
        for level in (0, 170, 255):
            self.assertFalse(kb.new_party(np.full((1080, 1920, 3), level, dtype=np.uint8), 0))

    def test_codex_already_at_target_avoids_more_input(self):
        self.s.frames = Mock(return_value=[1])
        self.s.at = Mock(return_value=False)
        self.s.text = Mock(side_effect=lambda *args: "星临图志生态记录木灵朵")
        self.s.codex_grid = Mock(return_value=None)
        self.assertEqual(self.s.codex("木灵朵"), 1)
        self.task.click.assert_not_called()
        self.task.send_key.assert_not_called()

    def test_locked_codex_recovers_to_grid_without_recording_zero(self):
        s = self.s
        s.frames = Mock(side_effect=[["grid", "unknown", "locked", "locked", "grid"], ["grid"]])
        s.at = Mock(return_value=False)
        s.text = lambda f, *args, **kwargs: "星临图志" + ("在世界中与奇波相遇解锁该条目" if f == "locked" else "")
        s.codex_grid = lambda f: 0 if f == "grid" else None
        s.detail = Mock()
        self.assertEqual(s.read(["糖啾啾"]), {})
        s.detail.assert_not_called()
        self.assertEqual(self.task.send_key.call_args_list, [call("esc", down_time=0.1)] * 2)
        self.task.click.assert_called_once()

    def test_unconfirmed_codex_stops_on_grid_after_dropped_clicks(self):
        s = self.s
        s.frames = Mock(return_value=["grid"] * 5)
        s.at = Mock(return_value=False)
        s.text = Mock(return_value="星临图志")
        s.codex_grid = Mock(return_value=0)
        self.assertIsNone(s.codex("糖啾啾"))
        self.assertEqual(self.task.click.call_count, 3)
        self.task.send_key.assert_not_called()

    def test_wrapped_skill_and_badge_are_separate_from_other_rows(self):
        f = np.zeros((1080, 1920, 3), np.uint8)

        def word(text, x, y):
            item = Mock()
            item.name = text
            item.center.return_value = (x, y)
            return item

        header = [word("下一等级(0/20)", 1541, 263), word("生态记录", 1365, 401)]
        row = [
            word("能3次", 1490, 467),
            word("AXP +10", 1378, 467),
            word("累计释放跳跳稻草人主动战斗技", 1599, 444),
            word("0/3", 1480, 491),
        ]
        self.task.ocr.return_value = header + row
        self.assertEqual(self.s.detail(f, "跳跳稻草人"), (0, 3, 20))
        self.task.ocr.side_effect = [header, row]
        self.assertEqual(self.s.detail(f, "跳跳稻草人"), (0, 3, 20))
        self.task.ocr.side_effect = None
        row[-1].name = "4/10"
        self.assertIsNone(self.s.detail(f, "跳跳稻草人"))
        row[0].name = "能10次"
        row[-1].center.return_value = (1480, 558)
        self.assertIsNone(self.s.detail(f, "跳跳稻草人"))

    def test_partial_ecology_heading_requires_a_confirmed_tight_crop(self):
        f = np.zeros((1080, 1920, 3), np.uint8)
        words = [Mock(), Mock(), Mock(), Mock()]
        for box, text, center in zip(
            words,
            ("下一等级(0/20)", "记录", "累计释放角斗蜥主动战斗技能3次", "0/3"),
            ((1542, 268), (1383, 406), (1605, 459), (1479, 483)),
            strict=True,
        ):
            box.name = text
            box.center.return_value = center
        self.task.ocr.return_value = words
        self.s.text = Mock(return_value="记录")
        self.assertIsNone(self.s.detail(f, "角斗蜥"))
        self.s.text.return_value = "生态记录"
        self.assertEqual(self.s.detail(f, "角斗蜥"), (0, 3, 20))
        self.assertIsNone(self.s.detail(f, "水灵仔"))

    def test_obscured_heading_accepts_wrapped_skill_only_with_matching_entry_and_counter(self):
        f = np.zeros((1080, 1920, 3), np.uint8)
        s = self.s
        words = [Mock(), Mock(), Mock()]
        for box, text, center in zip(
            words,
            ("25次", "累计释放角斗蜥主动战斗技能", "15/25"),
            ((1486, 471), (1590, 448), (1488, 495)),
            strict=True,
        ):
            box.name = text
            box.center.return_value = center
        self.task.ocr.return_value = words
        s.text = Mock(return_value="No.161")
        self.assertIsNone(s.detail(f, "角斗蜥"))
        s.text.return_value = "No.162角斗蜥"
        self.assertEqual(s.detail(f, "角斗蜥"), (15, 25, None))
        words[2].name = "25/50"
        self.assertIsNone(s.detail(f, "角斗蜥"))

    def test_misread_requires_the_right_number_and_never_aliases_another_species(self):
        self.assertFalse(self.s.catalog.entry_matches("No.83B乌尔·狼神降临", "乌尔"))
        self.assertFalse(self.s.catalog.entry_matches("小夜蝠", "夜蝠"))
        self.assertTrue(self.s.catalog.entry_matches("N0.129咩鸣狼", "咩呜狼"))
        f = np.zeros((1080, 1920, 3), np.uint8)
        words = [Mock(), Mock(), Mock()]
        for box, text, center in zip(
            words,
            ("生态记录", "累计释放咩鸣狼主动战斗技能3次", "0/3"),
            ((1365, 394), (1607, 448), (1479, 473)),
            strict=True,
        ):
            box.name = text
            box.center.return_value = center
        self.task.ocr.return_value = words
        self.s.text = Mock(return_value="No.128咩鸣狼")
        self.assertIsNone(self.s.detail(f, "咩呜狼"))
        self.s.text.return_value = "No.129咩鸣狼"
        self.assertEqual(self.s.detail(f, "咩呜狼"), (0, 3, None))
        words[1].name = "累计释放小夜蝠主动战斗技能3次"
        self.assertIsNone(self.s.detail(f, "夜蝠"))

    def test_unstable_reads_never_cross_loading_frames(self):
        s = self.s
        s.codex = Mock(return_value=1)
        self.task.loop.return_value = [2, None, 3, 4]
        s.detail = Mock(side_effect=[None, (3, 10, 20), (3, 10, 20), (4, 10, 20)])
        self.assertEqual(s.read(["蒜鸟"]), {})

    def test_house_badges_only_reread_unknown_names(self):
        self.s.lines = Mock(side_effect=[["浮蝶", "星彩夜猫鸭", ""], ["星彩夜猫鸮", ""], ["焰哞哞"]])
        f = np.zeros((1080, 1920, 3), np.uint8)
        self.assertEqual(self.s.cards(f, indices=[1, 2, 3]), ["浮蝶", "星彩夜猫鸮", "焰哞哞"])
        self.assertEqual([len(c.args[1]) for c in self.s.lines.call_args_list], [3, 2, 1])

    def test_last_house_needs_previous_arrow_and_no_next(self):
        f = np.full((1080, 1920, 3), 135, np.uint8)
        self.assertFalse(kb.last_house(f))
        f[665:675, 120:130] = 250
        self.assertTrue(kb.last_house(f))
        f[665:675, 1777:1787] = 250
        self.assertFalse(kb.last_house(f))


class AbyssSurveyTests(unittest.TestCase):
    def setUp(self):
        self.task = Mock(lang=get_lang_accessor("zh_CN"), queue_context=None)
        self.task.is_loading_screen.return_value = False
        self.task.active_time.return_value = 1.0
        self.s = AbyssSurvey(self.task)
        self.record = Mock(
            data={"day": "2026-12-24"},
            team={"members": ["风剪鹰", "长尾啾", "重岩蹄"]},
            progress={"风剪鹰": (12, 15, 20), "长尾啾": (0, 3, 20), "重岩蹄": (0, 3, 20)},
        )

    def reserve_with_gap(self, slot):
        f = np.full((1080, 1920, 3), 154, np.uint8)
        for i, (x, y) in enumerate(kb.PET_CENTERS):
            if i == slot:
                f[y + 21 : y + 24, x + 10 : x + 25] = 230
                f[y + 15 : y + 30, x + 16 : x + 19] = 230
            else:
                f[y - 26 : y + 26, x - 26 : x + 26 : 2] = 90
        if slot != 0:
            x, y = kb.PET_CENTERS[0]
            f[y + 15 : y + 35, x + 51 : x + 57] = (236, 235, 191)
        f[1003:1021, 564:584] = (0, 0, 190)
        self.record.team["signature"] = kb.lineup(f)
        self.record.team["signature"][3 + slot] ^= 0xFFFFFFFF
        self.s.squad = Mock(return_value=f)
        self.s.edit = Mock(return_value=True)
        self.s.house = Mock(return_value=1)
        self.s.dismiss_card = Mock(return_value=False)
        self.task.loop.return_value = [f, f]
        return f

    def test_first_vacant_stand_opens_house_without_glow_or_repeated_clicks(self):
        f = self.reserve_with_gap(0)
        self.s.text = Mock(return_value=self.s.words.choose)
        self.s.house = Mock(side_effect=[None, 1, 1, 1])
        self.s.initialize(9, self.record)
        self.assertEqual(self.record.team["members"], ["", "长尾啾", "重岩蹄"])
        self.assertEqual(self.record.team["signature"], kb.lineup(f))
        self.assertEqual(self.s.available(self.record), {"长尾啾", "重岩蹄"})
        x, y = kb.PET_CENTERS[0]
        self.task.click.assert_called_once_with(x / 1920, y / 1080, down_time=0.075)
        self.task.send_key.assert_not_called()

    def test_multiple_empty_stands_cannot_identify_the_selected_slot(self):
        f = self.reserve_with_gap(0)
        x, y = kb.PET_CENTERS[0]
        u, v = kb.PET_CENTERS[1]
        f[v - 32 : v + 32, u - 32 : u + 32] = f[y - 32 : y + 32, x - 32 : x + 32]
        self.assertIsNone(kb.vacant_slot(f))
        self.assertIsNone(kb.selected_slot(f))

    def test_vacancy_needs_add_mark_and_two_consistent_frames(self):
        f = self.reserve_with_gap(0)
        x, y = kb.PET_CENTERS[0]
        faded = f.copy()
        faded[y + 15 : y + 30, x + 10 : x + 25] = 154
        self.assertIsNone(kb.selected_slot(faded))
        self.task.loop.return_value = [f, faded, f]
        with self.assertRaisesRegex(TimeoutError, "unexpected squad members"):
            self.s.initialize(9, self.record)
        self.assertEqual(self.record.team["members"][0], "风剪鹰")
        self.task.click.assert_not_called()

    def test_vacancy_does_not_authorize_other_changes_or_late_substitutions(self):
        for changed in (0, 4, None):
            with self.subTest(changed=changed):
                self.reserve_with_gap(2)
                if changed is not None:
                    self.record.team["signature"][changed] ^= 0xFFFFFFFF
                with self.assertRaisesRegex(TimeoutError, "unexpected squad members"):
                    self.s.check_editor(9, self.record.team, allow_empty=changed is not None)
                self.assertEqual(self.record.team["members"][2], "重岩蹄")
        self.task.click.assert_not_called()

    def test_partial_group_fills_middle_gap_before_replacing_another_member(self):
        self.reserve_with_gap(1)
        s = self.s
        s.scanned = 45
        s.stock = {"水灵仔": (2, 10)}
        self.record.progress["风剪鹰"] = (50, 50, 0)
        s.read = Mock(return_value={"水灵仔": (25, 50, 30), "重岩蹄": (25, 50, 30)})
        s.assign = Mock()
        s.save_team = Mock()
        s.restore_labels = Mock()
        s.field = Mock()
        self.assertCountEqual(s.select(self.record, 9, 50), ["重岩蹄", "水灵仔"])
        s.assign.assert_called_once_with(1, "水灵仔", (2, 10))
        s.save_team.assert_called_once_with(9, self.record.team, ["风剪鹰", "水灵仔", "重岩蹄"])

    def test_rotated_reserve_member_stays_available_after_last_house(self):
        s = self.s
        s.scanned = 44
        s.initialize = Mock()
        s.show_house = Mock(return_value=(45, "house"))
        s.cards = Mock(return_value=["长尾啾", "水灵仔", "小黑小白"])
        s.restore_labels = Mock()
        s.field = Mock()
        with (
            patch.object(kb, "last_house", return_value=False),
            patch.object(kb, "selected_pet", side_effect=lambda f, i: i < 2),
        ):
            s.collect(self.record, 9, 50)
        self.assertEqual(s.stock, {"长尾啾": (45, 0), "小黑小白": (45, 2)})
        self.record.team["members"] = ["小黑小白"]
        self.assertEqual(s.collect(self.record, 9, 50), {"长尾啾", "小黑小白"})
        s.show_house.assert_called_once()

    def test_partial_replacement_keeps_existing_slots(self):
        s = self.s
        s.stock = {"水灵仔": (2, 10)}
        s.collect = Mock(return_value={"水灵仔", "风剪鹰"})
        s.read = Mock(return_value={"水灵仔": (25, 50, 30), "风剪鹰": (25, 50, 30)})
        s.check_editor = Mock()
        s.assign = Mock()
        s.save_team = Mock()
        s.restore_labels = Mock()
        s.field = Mock()
        self.assertCountEqual(s.select(self.record, 9, 50), ["风剪鹰", "水灵仔"])
        s.assign.assert_called_once_with(1, "水灵仔", (2, 10))
        s.save_team.assert_called_once_with(9, self.record.team, ["风剪鹰", "水灵仔", "重岩蹄"])

    def test_preflight_reopens_only_the_unconfirmed_entry_once(self):
        s = self.s
        s.collect = Mock(return_value={"水灵仔", "怯影之翼"})
        self.record.team["members"] = ["水灵仔", "怯影之翼"]
        s.field = Mock()
        s.read = Mock(side_effect=[{"水灵仔": (50, 50, 30)}, {"怯影之翼": (25, 50, 20)}])
        self.assertEqual(s.select(self.record, 9, 50), ["怯影之翼"])
        self.assertEqual(s.read.call_args_list, [call(["水灵仔", "怯影之翼"]), call(["怯影之翼"])])
        self.assertFalse(s.skipped)

    def test_last_member_uses_original_third_slot_without_reassignment(self):
        s = self.s
        s.scanned = 45
        s.initialize = Mock()
        s.restore_labels = Mock()
        s.field = Mock()
        s.assign = Mock()
        self.record.progress = {"风剪鹰": (50, 50, 30), "长尾啾": (50, 50, 30), "重岩蹄": (49, 50, 20)}
        s.read = Mock(return_value={"重岩蹄": (49, 50, 20)})
        group = s.select(self.record, 9, 50)
        self.assertEqual(group, ["重岩蹄"])
        s.initialize.assert_called_once_with(9, self.record)
        s.read.assert_called_once_with(["重岩蹄"])
        s.assign.assert_not_called()
        s.open_room = Mock()
        s.start = Mock()
        s.cast = Mock()
        s.pause_room = Mock()
        s.close_hall = Mock()
        s.battle(self.record, group, 9, 50, lambda: 500)
        s.cast.assert_called_once_with(2)

    def test_default_task_uses_abyss(self):
        t = KiboSkillTask(Mock(pause_start=None), Mock())
        t.config = {}
        with patch.object(AbyssSurvey, "run", return_value=0) as abyss, patch.object(t, "log_info"):
            t.run()
            abyss.assert_called_once_with(9, 20, 15)

    def test_active_team_is_never_opened_for_editing(self):
        self.s.frames = Mock(return_value=[1])
        self.s.team = Mock(return_value=(9, True))
        with self.assertRaises(ValueError):
            self.s.squad(9)
        self.task.click.assert_not_called()

    def test_only_apply_matching_number_and_gold_selection(self):
        row = Mock()
        row.name = "第九小队"
        row.center.return_value = (432, 522)
        self.task.ocr.return_value = [row]
        f = np.zeros((1080, 1920, 3), np.uint8)
        f[515:529, 738:752] = (50, 178, 199)
        self.s.text = Mock(side_effect=["08", "09"])
        self.assertFalse(self.s.apply(f, 9))
        self.task.send_key.assert_not_called()
        self.assertTrue(self.s.apply(f, 9))
        self.task.send_key.assert_called_once_with("esc", down_time=0.1)
        self.task.click.assert_not_called()

    def test_no_start_without_approved_reserve(self):
        s = self.s
        s.frames = Mock(return_value=["prep", "menu", "prep", "menu", "prep", "prep", "buff"])
        s.preset_menu = lambda f: f == "menu"
        s.hall = lambda f: f == "prep"
        s.prepare = s.hall
        s.apply = Mock(side_effect=[False, True])
        s.buff = lambda f: f == "buff"
        s.waiting = Mock(return_value=False)
        s.tap = Mock()
        s.open_room(9)
        self.assertEqual(s.tap.call_args_list, [call(1180, 903, 0.95)] * 2 + [call(1516, 904, 1.23)])

    def test_trigger_requires_walking_before_accepting_wave(self):
        s = self.s
        s.frames = Mock(return_value=["stale", "buff", "entry", "wave"])
        s.buff = lambda f: f == "buff"
        s.in_stage = lambda f: f in ("stale", "wave")
        s.waiting = lambda f: f == "entry"
        s.start()
        self.task.send_key.assert_called_once_with("w", down_time=1.57)
        self.task.click.assert_called_once()

    def test_start_retries_only_while_approved_preparation_stays_visible(self):
        s = self.s
        s.frames = Mock(return_value=["menu", "prep", "prep", "prep", "loading", "prep", "buff"])
        s.preset_menu = lambda f: f == "menu"
        s.apply = Mock(return_value=True)
        s.hall = s.prepare = lambda f: f == "prep"
        s.buff = lambda f: f == "buff"
        s.waiting = Mock(return_value=False)
        s.tap = Mock()
        self.task.is_loading_screen.side_effect = lambda f: f == "loading"
        self.task.active_time.side_effect = [0, 1, 5]
        s.open_room(9)
        self.assertEqual(s.tap.call_args_list, [call(1516, 904, 1.23)] * 2)

    def test_click_retry_only_from_verified_pause(self):
        s = self.s
        s.frames = Mock(return_value=["room", "unknown", "paused", "paused", "buff"])
        s.room = lambda f: f == "room"
        s.paused = lambda f: f == "paused"
        s.buff = lambda f: f == "buff"
        s.waiting = Mock(return_value=False)
        s.hall = Mock(return_value=False)
        s.tap = Mock()
        s.pause_room(True)
        s.tap.assert_called_once_with(1008, 734, 0.96)
        self.task.send_key.assert_called_once_with("esc", down_time=0.1)

    def test_restart_retries_dropped_click_and_ignores_intermediate_frames(self):
        s = self.s
        s.frames = Mock(return_value=["paused", "paused", "unknown", "paused", "loading", "wait"])
        self.task.is_loading_screen.side_effect = lambda f: f == "loading"
        self.task.active_time.side_effect = [1, 1.5, 4]
        s.paused = lambda f: f == "paused"
        s.waiting = lambda f: f == "wait"
        s.room = s.hall = s.buff = Mock(return_value=False)
        s.tap = Mock()
        self.assertTrue(s.pause_room(True))
        self.assertEqual(s.tap.call_args_list, [call(1008, 734, 0.96)] * 2)
        self.task.send_key.assert_not_called()

    def test_stuck_restart_backs_out_and_rechecks_instead_of_casting_again(self):
        s = self.s
        s.frames = Mock(return_value=["paused"] * 4 + ["hall"])
        self.task.active_time.side_effect = [1, 4, 7, 10]
        s.paused = lambda f: f == "paused"
        s.hall = s.card = lambda f: f == "hall"
        s.waiting = s.buff = Mock(return_value=False)
        s.tap = Mock()
        self.assertFalse(s.pause_room(True))
        self.assertEqual(s.tap.call_args_list, [call(1008, 734, 0.96)] * 3 + [call(535, 734, 0.96)])
        self.task.active_time.side_effect = None
        s.open_room = s.start = s.close_hall = Mock()
        s.cast = Mock()
        s.pause_room = Mock(return_value=False)
        self.assertEqual(s.battle(self.record, list(self.record.progress), 9, 50, lambda: 500), 1)
        self.assertEqual(s.cast.call_count, 3)
        self.assertEqual(s.total, 0)

    def test_assignment_rechecks_name_before_retry_and_waits_for_confirmation(self):
        s = self.s
        s.frames = Mock(return_value=["unknown", "faded", "ready", "selected"])
        s.edit = lambda f: f != "unknown"
        s.show_house = Mock(return_value=(3, "first"))
        s.dismiss_card = Mock(return_value=False)
        s.house = Mock(return_value=3)
        s.cards = Mock(side_effect=[["水岩卫"], [""], ["水岩卫"], ["水岩卫"]])
        s.tap = Mock()
        with (
            patch.object(kb, "selected_slot", return_value=2),
            patch.object(kb, "names_on", return_value=True),
            patch.object(kb, "selected_pet", side_effect=lambda f, i: f == "selected"),
            patch.object(kb, "texture", return_value=18),
        ):
            s.assign(2, "水岩卫", (3, 12))
        self.assertEqual(s.tap.call_count, 2)
        s.show_house.assert_called_once_with(2, 3)

    def test_changed_house_slot_never_gets_clicked(self):
        s = self.s
        s.frames = Mock(return_value=["new"] * 4)
        s.edit = Mock(return_value=True)
        s.show_house = Mock(return_value=(3, "first"))
        s.house = Mock(return_value=3)
        s.cards = Mock(return_value=["水岩灵"])
        with (
            patch.object(kb, "selected_slot", return_value=2),
            patch.object(kb, "names_on", return_value=True),
            self.assertRaises(ValueError),
        ):
            s.assign(2, "水岩卫", (3, 12))
        self.task.click.assert_not_called()

    def test_obscured_title_needs_panel_and_level_labels_after_selection(self):
        f = np.zeros((1080, 1920, 3), np.uint8)
        self.task.ocr.return_value = []
        self.s.text = Mock(side_effect=lambda f, left, *_: "确认编队" if left == 1440 else "Lv.1Lv.1")
        self.assertFalse(self.s.dismiss_card(f, 600))
        f[414:704, 678:1082] = 224
        self.assertFalse(self.s.dismiss_card(f))
        self.assertTrue(self.s.dismiss_card(f, 600))
        self.task.click.assert_called_once()
        self.s.text = Mock(side_effect=lambda f, left, *_: "确认编队" if left == 1440 else "Lv.1")
        self.assertFalse(self.s.dismiss_card(f, 600))

    def stage(self, remaining=500):
        s = self.s
        self.mock_open_room = s.open_room = Mock()
        s.start = Mock()
        self.mock_cast = s.cast = Mock()
        self.mock_pause_room = s.pause_room = Mock()
        self.mock_close_hall = s.close_hall = Mock()
        return s.battle(self.record, list(self.record.progress), 9, 50, lambda: remaining)

    def test_tier_fill_without_extra_restarts(self):
        self.assertEqual(self.stage(), 15)
        self.mock_open_room.assert_called_once_with(9)
        self.assertEqual(self.mock_pause_room.call_args_list, [call(True)] * 14 + [call(False)])
        self.assertEqual(self.mock_cast.call_args_list, [call(0), call(1), call(2)] * 13 + [call(1), call(2)] * 2)
        self.assertEqual(self.record.data["abyss"]["total"], 0)
        self.assertEqual(
            plan.fit_tiers({"风剪鹰": 3, "长尾啾": 15}, self.record.progress, 15), {"风剪鹰": 3, "长尾啾": 15}
        )

    def test_yield_leaves_instead_of_restarting(self):
        self.task.queue_context = Mock()
        self.task.queue_context.should_yield.return_value = True
        self.assertEqual(self.stage(), 1)
        self.mock_pause_room.assert_called_once_with(False)
        self.mock_close_hall.assert_called_once()

    def test_deadline_leaves_time_to_credit(self):
        self.assertEqual(self.stage(71), 1)
        self.mock_pause_room.assert_called_once_with(False)

    def test_only_count_codex_deltas_and_accepted_rewards(self):
        s = self.s
        s.field = Mock()
        s.read = Mock(side_effect=[{"风剪鹰": (25, 50, 30), "长尾啾": (0, 3, 20)}, {"重岩蹄": (15, 25, 30)}])
        s.claim = Mock(return_value=True)
        self.assertTrue(
            s.credit(self.record, list(self.record.progress), {k: v[0] for k, v in self.record.progress.items()})
        )
        self.assertEqual((s.total, s.steps, s.claims), (28, 5, 1))
        self.assertEqual(s.skipped, {"长尾啾"})
        self.assertEqual(self.record.data["abyss"]["total"], 28)
        self.assertEqual(self.record.data["abyss"]["claims"], 1)
        s.claim.assert_called_once()

    def test_same_day_tally_is_displayed_but_not_counted_twice(self):
        s = self.s
        self.record.data["abyss"] = {
            "day": self.record.data["day"],
            "total": 79,
            "rounds": 27,
            "steps": 14,
            "claims": 2,
        }
        self.record.elapsed.return_value = 0
        with patch.object(plan, "Record", return_value=self.record):
            self.assertEqual(s.run(9, 20, 50, deadline=lambda: 59), 0)
        self.assertEqual((s.total, s.steps, s.claims, s.rounds), (79, 14, 2, 27))
        self.task.send_key.assert_not_called()
        self.task.click.assert_not_called()

    def test_unlimited_survey_ignores_elapsed_time_but_obeys_scheduled_stop(self):
        s = self.s
        self.record.elapsed.return_value = 9 * 3600
        s.frames = Mock(return_value=["world"])
        s.at = Mock(return_value=True)
        s.squad = Mock(return_value=1)
        s.field = Mock()
        s.select = Mock(return_value=list(self.record.progress))
        s.battle = Mock()
        s.credit = Mock(return_value=True)
        self.task.queue_context = Mock()
        self.task.queue_context.should_yield.return_value = True
        with patch.object(plan, "Record", return_value=self.record):
            s.run(9, 20, 50)
            s.run(9, 0, 50, deadline=lambda: 90)
            s.select.assert_not_called()
            s.run(9, 0, 50, deadline=lambda: 600)
        s.battle.assert_called_once()
        self.assertEqual(s.battle.call_args.args[-1](), 600)
        s.credit.assert_called_once()

    def test_tooltip_does_not_hide_house_after_a_dropped_click(self):
        s = self.s
        card = np.zeros((1080, 1920, 3), np.uint8)
        s.frames = Mock(return_value=["unknown", card, card, "house"])
        s.edit = lambda f: f is card or f == "house"
        s.house = lambda f: None if f is card else 5

        def label(f, left, top, *args):
            if left == 1440:
                return "确认编队"
            if f is card and top <= 820 <= args[1] and 800 < left < 860 and args[0] - left < 450:
                return "Lv.1Lv.1Lv.1"
            return ""

        s.text = Mock(side_effect=label)
        title = Mock()
        title.name = "目绒兔"
        title.x = 862
        self.task.ocr.side_effect = lambda **kw: [title] if kw["frame"] is card else []
        s.tap = Mock()
        with patch.object(kb, "selected_slot", return_value=1), patch.object(kb, "names_on", return_value=True):
            self.assertEqual(s.show_house(1, 5), (5, "house"))
        self.assertEqual(s.tap.call_args_list, [call(309, 265, 0.68)] * 2)

    def test_list_timeout_reopens_only_verified_inactive_preset(self):
        s = self.s
        s.squad = Mock(return_value="editor")
        s.show_house = Mock(side_effect=[TimeoutError(), (5, "house")])
        s.edit = Mock(return_value=True)
        s.text = Mock(return_value="确认编队")
        s.house = Mock(return_value=5)
        s.frames = Mock(return_value=["verified"])
        s.key = Mock()
        with (
            patch.object(kb, "selected_slot", return_value=0),
            patch.object(kb, "names_on", return_value=True),
            patch.object(kb, "lineup", return_value=[12] * 6),
        ):
            self.assertTrue(s.check_editor(9, {"signature": [12] * 6}))
        self.assertEqual(s.squad.call_args_list, [call(9), call(9)])
        s.key.assert_called_once_with("esc", 1.05)
        self.task.click.assert_not_called()

    def test_unknown_editor_or_cancel_does_not_send_cleanup_input(self):
        s = self.s
        s.squad = Mock(return_value="editor")
        s.edit = Mock(return_value=False)
        s.names_before = True
        for error in (TimeoutError, TaskDisabledException):
            s.show_house = Mock(side_effect=error)
            with self.assertRaises(error):
                s.check_editor(9, {"signature": [12] * 6})
        self.task.send_key.assert_not_called()
        self.task.click.assert_not_called()

    def test_second_list_timeout_stops_instead_of_reopening_forever(self):
        s = self.s
        s.squad = Mock(return_value="editor")
        s.names_before = True
        s.show_house = Mock(side_effect=TimeoutError)
        s.edit = Mock(return_value=True)
        s.text = Mock(return_value="确认编队")
        with self.assertRaises(TimeoutError):
            s.check_editor(9, {"signature": [12] * 6})
        self.assertEqual(s.show_house.call_count, 2)
        self.task.send_key.assert_called_once_with("esc", down_time=0.1)

    def test_active_or_first_squad_is_protected(self):
        s = self.s
        self.record.elapsed.return_value = 0
        s.frames = Mock(return_value=["world"])
        s.at = Mock(return_value=True)
        s.field = Mock()
        s.squad = Mock(return_value=9)
        s.select = Mock()
        with patch.object(plan, "Record", return_value=self.record):
            for n in (1, 9):
                with self.assertRaises(ValueError):
                    s.run(n, 15, 15)
        s.select.assert_not_called()

    def test_ambiguous_cancel_never_restores_or_activates_team(self):
        s = self.s
        self.record.elapsed.return_value = 0
        s.frames = Mock(return_value=["world"])
        s.at = Mock(return_value=True)
        s.field = Mock()
        s.squad = Mock(return_value=1)
        s.select = Mock(side_effect=TaskDisabledException)
        with patch.object(plan, "Record", return_value=self.record), self.assertRaises(TaskDisabledException):
            s.run(9, 15, 15)
        s.field.assert_not_called()
        self.task.send_key.assert_not_called()
        self.task.click.assert_not_called()
        self.record.save.assert_called_once()

    def test_no_progress_quits_after_two_groups(self):
        s = self.s
        self.record.elapsed.return_value = 0
        s.frames = Mock(return_value=["world"])
        s.at = Mock(return_value=True)
        s.squad = Mock(return_value=1)
        s.select = Mock(side_effect=[list(self.record.progress)] * 2)
        s.battle = Mock()
        s.credit = Mock(return_value=False)
        with patch.object(plan, "Record", return_value=self.record), self.assertRaises(ReviewRequired):
            s.run(9, 15, 15)
        self.assertEqual(s.battle.call_count, 2)
