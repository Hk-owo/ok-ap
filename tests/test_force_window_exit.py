"""维护者 CHANGES_REQUESTED：强制窗口结束后的脱战宽限回归测试。"""

import unittest
from types import SimpleNamespace

from src.combat.combat import Combat
from src.combat.combat_state import CombatState


class ForceWindowExitTest(unittest.TestCase):
    """模拟时钟验证强制窗口结束后的脱战宽限。"""

    def setUp(self):
        self.now = 0.0
        task = SimpleNamespace(
            frame=object(),
            active_time=lambda: self.now,
            scene=None,
        )
        combat = Combat.__new__(Combat)
        combat.task = task  # ty: ignore[invalid-assignment]  测试替身，不走真实 Task
        combat.state = CombatState(active=True)
        combat.chars = [object()] * 3  # ty: ignore[invalid-assignment]  只需要长度
        combat._detector = None
        combat._battle_evidence = lambda: False
        combat._keep_evidence = lambda: False
        combat._last_battle_hud = 0.0
        combat._force_combat_until = -1.0
        combat._exit_check_since = 0.0
        combat.poll_force_request = None
        # ty: ignore[invalid-assignment]  只需要 team_state
        combat.team_manager = SimpleNamespace(team_state=lambda frame: (True, 0, 3))
        self.combat = combat

    def test_window_end_restarts_exit_delay(self):
        """窗口内清 _exit_check_since；窗口结束瞬间不脱战，脱战宽限耗尽后才脱战。"""
        self.now = 0.0
        self.combat._force_combat_until = 3.0
        self.now = 2.99
        self.assertTrue(self.combat.detect_in_combat())
        self.assertIsNone(self.combat._exit_check_since, "强制窗口内应清除脱战计时")

        self.now = 3.01
        self.assertTrue(self.combat.detect_in_combat(), "窗口结束瞬间不应脱战")
        self.assertIsNotNone(self.combat._exit_check_since)

        self.now = 3.01 + Combat.COMBAT_EXIT_DELAY - 0.05
        self.assertTrue(self.combat.detect_in_combat())
        self.now = 3.01 + Combat.COMBAT_EXIT_DELAY + 0.05
        self.assertFalse(self.combat.detect_in_combat())

    def test_hud_hidden_uses_long_grace(self):
        """队伍隐藏时用 6 秒宽限。"""
        # ty: ignore[invalid-assignment]  只需要 team_state
        self.combat.team_manager = SimpleNamespace(team_state=lambda frame: (False, -1, 0))
        self.combat._force_combat_until = -1.0
        self.now = 2.0
        self.assertTrue(self.combat.detect_in_combat())
        self.now = 5.5
        self.assertTrue(self.combat.detect_in_combat())
        self.now = 6.5
        self.assertFalse(self.combat.detect_in_combat())

    def test_rekey_extends_window(self):
        """再次按键续时：窗口保持，脱战计时继续被清。"""
        self.now = 2.9
        self.combat.request_combat(3.0)
        self.assertTrue(self.combat.detect_in_combat())
        self.assertIsNone(self.combat._exit_check_since)
        self.now = 5.5
        self.assertTrue(self.combat.detect_in_combat(), "续时窗口内仍应战斗")


if __name__ == "__main__":
    unittest.main()
