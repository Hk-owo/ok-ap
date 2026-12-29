import unittest
from unittest.mock import patch

from src.char.base_char import SkillCastResult, SwitchPriority
from src.char.peipei import Peipei
from src.combat.combat import Combat
from src.combat.default_scheduler import DefaultScheduler
from src.combat.team_manager import TeamSlot
from src.image.combat_hud import BossState
from tests.test_combat_framework import GameTask, make_combat


def _make_peipei_team(*names: str) -> tuple[Combat, Peipei]:
    combat = make_combat()
    combat.team_manager.observe.return_value = tuple(TeamSlot(char_name=name) for name in names)
    assert combat.in_combat()
    peipei = next(char for char in combat.chars if isinstance(char, Peipei))
    return combat, peipei


class TestPeipei(unittest.TestCase):
    def test_switch_priority_prefers_broken_boss_and_acted_allies(self) -> None:
        combat, peipei = _make_peipei_team("Peipei", "Nono", "Anais")
        self.assertTrue(peipei.defer_opening)
        self.assertEqual(peipei.get_switch_priority(), SwitchPriority.LOW)

        for ally in combat.chars[1:]:
            combat.slot_state(ally).last_perform_end = combat.task.active_time() + 1.0
        self.assertEqual(peipei.get_switch_priority(), SwitchPriority.HIGH)

        combat.state.boss = BossState(present=True, broken=True)
        self.assertEqual(peipei.get_switch_priority(), SwitchPriority.HIGH + 10)

    def test_default_opener_defers_peipei(self) -> None:
        combat, peipei = _make_peipei_team("Peipei", "Anais", "Nono")
        scheduler = DefaultScheduler(combat)
        opener = scheduler.choose_opener(peipei)
        self.assertIsNot(opener, peipei)
        self.assertFalse(opener.defer_opening)

    def rotation(self, e, r, *, mode="continuous_heavy", interrupt=False):
        combat, char = _make_peipei_team("Peipei", "Nono", "Anais")
        combat.meta = {**combat.meta, "peipei_combo_mode": mode}
        actions = []

        def cast(key, **kwargs):
            actions.append(key)
            return {"q": SkillCastResult.CONFIRMED, "e": e, "r": r}[key]

        def normal(count, **kwargs):
            actions.append(count)
            if interrupt:
                assert isinstance(combat.task, GameTask)
                combat.task.hud = (True, 1, 3)
            return not interrupt

        with (
            patch.object(char, "skill_ready", side_effect=lambda k, **kwargs: k not in actions),
            patch.object(char, "cast_skill_once", side_effect=cast),
            patch.object(char, "normal_attack", side_effect=normal),
            patch.object(char, "hold_attack", side_effect=lambda duration, **kwargs: actions.append(duration) or True),
        ):
            char.perform()
        return actions, char

    def test_full_rotation_with_e_and_r(self):
        actions, char = self.rotation(SkillCastResult.CONFIRMED, SkillCastResult.CONFIRMED)
        self.assertEqual(actions, ["q", "e", "r", 0.7, 0.7, 0.7, 0.7])
        self.assertGreaterEqual(char.last_perform_end, 0)

    def test_fallback_r_when_e_not_cast(self):
        actions, _ = self.rotation(SkillCastResult.NOT_SENT, SkillCastResult.CONFIRMED)
        self.assertEqual(actions, ["q", "e", "r", 0.7, 0.7, 0.7, 0.7])

    def test_unconfirmed_skills_cannot_open_window(self):
        actions, _ = self.rotation(SkillCastResult.SENT, SkillCastResult.SENT)
        self.assertEqual(actions, ["q", "e", "r", 4])

    def test_external_switch_aborts_remaining_heavies(self):
        actions, char = self.rotation(SkillCastResult.CONFIRMED, SkillCastResult.NOT_SENT, mode="aa_hh", interrupt=True)
        self.assertEqual(actions, ["q", "e", "r", 2])
        self.assertLess(char.last_perform_end, 0)
