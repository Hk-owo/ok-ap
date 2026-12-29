import unittest
from unittest.mock import patch

from src.char.base_char import SkillCastResult, SwitchPriority
from src.char.maple import Maple, MapleBehavior
from src.combat.combat import Combat
from src.combat.team_manager import TeamSlot
from tests.test_combat_framework import make_combat


def _make_maple_team(*names: str) -> tuple[Combat, Maple]:
    combat = make_combat()
    combat.team_manager.observe.return_value = tuple(TeamSlot(char_name=name) for name in names)
    assert combat.in_combat()
    maple = next(char for char in combat.chars if isinstance(char, Maple))
    return combat, maple


class TestMaple(unittest.TestCase):
    def test_r_grants_cat_and_unlocks_e2(self) -> None:
        _combat, maple = _make_maple_team("TushanXiaoyu", "Maple", "Metsa")
        _combat.switch_to(maple)
        actions: list[str] = []

        with (
            patch.object(maple, "skill_ready", return_value=True),
            patch.object(maple, "cast_skill", side_effect=lambda k: actions.append(f"skill:{k}") or True),
            patch.object(
                maple,
                "cast_skill_once",
                side_effect=lambda k, **_kw: actions.append(f"once:{k}") or SkillCastResult.CONFIRMED,
            ),
            patch.object(maple, "hold_attack", side_effect=lambda *_a, **_kw: actions.append("hold") or True),
        ):
            maple.perform()

        self.assertEqual(actions, ["skill:r", "once:q", "once:e", "skill:e"])
        assert isinstance(maple.behavior, MapleBehavior)
        self.assertFalse(maple.behavior.has_e2_window())

    def test_without_r_uses_heavy_to_grant_cat_before_e1_and_e2(self) -> None:
        _combat, maple = _make_maple_team("TushanXiaoyu", "Maple", "Metsa")
        _combat.switch_to(maple)
        actions: list[str] = []

        with (
            patch.object(maple, "skill_ready", side_effect=lambda k, **_kw: k != "r"),
            patch.object(maple, "cast_skill", side_effect=lambda k: actions.append(f"skill:{k}") or True),
            patch.object(maple, "hold_attack", side_effect=lambda *_a, **_kw: actions.append("hold") or True),
            patch.object(
                maple,
                "cast_skill_once",
                side_effect=lambda k, **_kw: actions.append(f"once:{k}") or SkillCastResult.CONFIRMED,
            ),
        ):
            maple.perform()

        self.assertEqual(actions, ["hold", "once:q", "once:e", "skill:e"])

    def test_swallowed_e1_does_not_open_and_swallowed_e2_preserves_window(self) -> None:
        combat, maple = _make_maple_team("TushanXiaoyu", "Maple", "Metsa")
        combat.switch_to(maple)
        combat.state.timers.set(("char", maple.index, "maple_cat"), MapleBehavior.CAT_DURATION)

        with (
            patch.object(maple, "skill_ready", side_effect=lambda k, **_kw: k == "e"),
            patch.object(maple, "cast_skill_once", return_value=SkillCastResult.SENT),
            patch.object(maple, "cast_skill", return_value=False),
        ):
            maple.perform()
        assert isinstance(maple.behavior, MapleBehavior)
        self.assertFalse(maple.behavior.has_e2_window())

        combat.state.timers.set(("char", maple.index, "maple_e2"), MapleBehavior.E2_WINDOW_DURATION)
        with (
            patch.object(maple, "skill_ready", side_effect=lambda k, **_kw: k == "e"),
            patch.object(maple, "cast_skill_once", return_value=SkillCastResult.SENT),
            patch.object(maple, "cast_skill", return_value=False),
        ):
            maple.perform()
        self.assertTrue(maple.behavior.has_e2_window())

    def test_e2_window_overrides_cooldown_defer(self) -> None:
        combat, maple = _make_maple_team("TushanXiaoyu", "Maple", "Metsa")
        combat.state.timers.set(("skill_cd", maple.index, "e"), 20.0)
        combat.slot_state(maple).burst_ready = False
        self.assertEqual(maple.get_switch_priority(), SwitchPriority.NO)

        combat.state.timers.set(("char", maple.index, "maple_e2"), MapleBehavior.E2_WINDOW_DURATION)
        self.assertEqual(maple.get_switch_priority(), SwitchPriority.NORMAL)


if __name__ == "__main__":
    unittest.main()
