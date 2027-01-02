import unittest
from unittest.mock import Mock, patch

from src.char.base_char import SkillCastResult, SwitchPriority
from src.char.cathbelle import Cathbelle, CathbelleBehavior
from src.combat.combat_events import FlashDefensePreempted
from src.combat.combat_policy import CombatPolicy
from src.combat.default_scheduler import DefaultScheduler
from src.combat.flash_defense import CombatFlashDefense, FlashDefenseSettings
from src.combat.team_manager import TeamSlot
from src.image.combat_hud import BossState
from tests.test_combat_framework import make_combat, make_rotation_combat


class TestCathbelle(unittest.TestCase):
    def test_switch_in_qte_rotation_uses_q_e_r_n4_and_refreshed_e(self):
        combat = make_combat()
        combat.task.hud = (True, 0, 3)
        slots = (
            TeamSlot(char_name="Starborn", similarity=1.0),
            TeamSlot(char_name="Mitty", similarity=1.0),
            TeamSlot(char_name="Cathbelle", similarity=1.0),
        )
        combat.team_manager.observe = Mock(return_value=slots)
        self.assertTrue(combat.in_combat())

        cath = combat.require_char(Cathbelle)
        task = combat.task
        task.now += 0.2
        task.hud = (True, 2, 3)
        combat.update_state()

        actions = []
        e_casts = [0]

        def ready(key, *, frame=None):
            if key == "q":
                return "q" not in actions
            if key == "e":
                return e_casts[0] < 2
            if key == "r":
                return "r" not in actions
            return False

        def cast_skill(key):
            actions.append(key)
            if key == "e":
                e_casts[0] += 1
            return True

        def cast_once(key, *, settle=0.35):
            actions.append(key)
            return SkillCastResult.CONFIRMED

        def hold(duration, *, settle=0.0):
            actions.append(f"hold:{duration}")
            return True

        def normal(count=1, *, interval=None, down_time=None):
            actions.append(f"normal:{count}")
            return True

        with (
            patch.object(cath, "skill_ready", side_effect=ready),
            patch.object(cath, "cast_skill", side_effect=cast_skill),
            patch.object(cath, "cast_skill_once", side_effect=cast_once),
            patch.object(cath, "hold_attack", side_effect=hold),
            patch.object(cath, "normal_attack", side_effect=normal),
        ):
            cath.perform()

        self.assertEqual(
            actions,
            [
                "hold:2.05",
                "q",
                "e",
                "hold:2.05",
                "r",
                "hold:2.05",
                *(["normal:1"] * 4),
                "hold:2.05",
                "e",
                "hold:2.05",
            ],
        )

    def test_on_field_without_qte_or_skills_gains_poise_before_n4_heavy3(self):
        combat = make_rotation_combat(Cathbelle)
        self.assertTrue(combat.in_combat())
        cath = combat.require_char(Cathbelle)
        actions = []

        with (
            patch.object(cath, "skill_ready", return_value=False),
            patch.object(
                cath, "hold_attack", side_effect=lambda dur, settle=0.0: actions.append(f"hold:{dur}") or True
            ),
            patch.object(
                cath, "normal_attack", side_effect=lambda count=1, **_: actions.append(f"normal:{count}") or True
            ),
        ):
            cath.perform()

        self.assertEqual(actions, [*(["normal:1"] * 2), "hold:2.05", *(["normal:1"] * 4), "hold:2.05"])

    def test_c1_e_chains_into_heavy3_and_skips_extra_n2_heavy2_when_no_qte(self):
        combat = make_combat()
        combat.meta = {**combat.meta, "cathbelle_c1": True}
        combat.team_manager.observe.return_value = (TeamSlot(char_name="Cathbelle"), TeamSlot(), TeamSlot())
        self.assertTrue(combat.in_combat())
        cath = combat.require_char(Cathbelle)
        actions = []

        with (
            patch.object(cath, "skill_ready", side_effect=lambda key, frame=None: key == "e" and "e" not in actions),
            patch.object(cath, "cast_skill", side_effect=lambda key: actions.append(key) or True),
            patch.object(
                cath, "hold_attack", side_effect=lambda dur, settle=0.0: actions.append(f"hold:{dur}") or True
            ),
            patch.object(
                cath, "normal_attack", side_effect=lambda count=1, **_: actions.append(f"normal:{count}") or True
            ),
        ):
            cath.perform()

        self.assertEqual(actions, ["e", "hold:2.05", *(["normal:1"] * 4), "hold:2.05"])

    def test_fallback_poise_expires_and_invalidates_across_combats_when_track_timers_disabled(self):
        combat = make_rotation_combat(Cathbelle)
        self.assertTrue(combat.in_combat())
        combat.state.set_policy(CombatPolicy(track_timers=False))
        cath = combat.require_char(Cathbelle)

        cath.behavior._mark_poise()
        self.assertTrue(cath.behavior._has_poise_active())

        # clock.now 保持 0.0 时，task.active_time() 推进超过 POISE_DURATION 应正常过期
        combat.task.now += CathbelleBehavior.POISE_DURATION + 0.1
        self.assertEqual(combat.state.clock.now, 0.0)
        self.assertFalse(cath.behavior._has_poise_active())

        # 切换到新战斗后，即便间隔短于 POISE_DURATION 且复用同一 Cathbelle 实例也应失效
        cath.behavior._mark_poise()
        self.assertTrue(cath.behavior._has_poise_active())
        combat.combat_end()
        self.assertFalse(cath.behavior._has_poise_active())

        combat.task.now += 1.0
        self.assertTrue(combat.in_combat())
        combat.state.set_policy(CombatPolicy(track_timers=False))
        self.assertIs(combat.require_char(Cathbelle), cath)
        self.assertFalse(cath.behavior._has_poise_active())

    def test_yellow_flash_parry_triggers_heavy3_after_interruption(self):
        combat = make_rotation_combat(Cathbelle)
        self.assertTrue(combat.in_combat())
        cath = combat.require_char(Cathbelle)
        defense = CombatFlashDefense(combat, FlashDefenseSettings(enabled=True))
        monitor = combat.flash_monitor = defense._make_monitor()
        actions = []

        def normal(count=1, **kwargs):
            actions.append(f"normal:{count}")
            if len(actions) == 4:
                self.assertTrue(defense._execute_flash_defense("yellow", monitor=monitor))
                combat.check_combat()
            return True

        with (
            patch.object(defense, "_is_game_foreground", return_value=True),
            patch.object(defense, "_send_flash_key", return_value=True),
            patch.object(cath, "skill_ready", return_value=False),
            patch.object(
                cath, "hold_attack", side_effect=lambda dur, settle=0.0: actions.append(f"hold:{dur}") or True
            ),
            patch.object(cath, "normal_attack", side_effect=normal),
        ):
            with self.assertRaises(FlashDefensePreempted), combat.preempt_perform_on_flash():
                cath.perform()
            cath.perform()

        self.assertEqual(actions, [*(["normal:1"] * 2), "hold:2.05", "normal:1", "hold:2.05"])

    def test_cathbelle_team_opener_and_broken_priority(self):
        combat = make_combat()
        combat.task.hud = (True, 2, 3)
        combat.team_manager.observe = Mock(
            return_value=(
                TeamSlot(char_name="Starborn", similarity=1.0),
                TeamSlot(char_name="Mitty", similarity=1.0),
                TeamSlot(char_name="Cathbelle", similarity=1.0),
            )
        )
        self.assertTrue(combat.in_combat())
        scheduler = DefaultScheduler(combat)
        self.assertIs(scheduler.choose_opener(combat.get_current_char()), combat.chars[0])

        # 无其他主 C 时，破防后姬瑟贝露保持高优先级；有其他爆发/猛攻位时让位
        combat2 = make_combat()
        combat2.team_manager.observe = Mock(
            return_value=(
                TeamSlot(char_name="Starborn", similarity=1.0),
                TeamSlot(char_name="Mitty", similarity=1.0),
                TeamSlot(char_name="Cathbelle", similarity=1.0),
            )
        )
        self.assertTrue(combat2.in_combat())
        cath2 = combat2.require_char(Cathbelle)
        combat2.state.boss = BossState(present=True, broken=True)
        combat2.slot_state(combat2.chars[0]).last_perform_end = combat2.task.now + 1.0
        combat2.slot_state(combat2.chars[1]).last_perform_end = combat2.task.now + 2.0
        self.assertEqual(cath2.get_switch_priority(), SwitchPriority.HIGH + 15)

        combat3 = make_combat()
        combat3.team_manager.observe = Mock(
            return_value=(
                TeamSlot(char_name="Mitty", similarity=1.0),
                TeamSlot(char_name="Cathbelle", similarity=1.0),
                TeamSlot(char_name="Morwyn", similarity=1.0),
            )
        )
        self.assertTrue(combat3.in_combat())
        cath3 = combat3.require_char(Cathbelle)
        combat3.state.boss = BossState(present=True, broken=True)
        self.assertEqual(cath3.get_switch_priority(), SwitchPriority.NO)

    def test_heavy_defers_break_shield_until_heavy_finishes_on_field(self):
        combat = make_combat()
        combat.task.hud = (True, 0, 2)
        combat.team_manager.observe = Mock(
            return_value=(
                TeamSlot(char_name="Cathbelle", similarity=1.0),
                TeamSlot(char_name="MinamotoChiyo", similarity=1.0),
            )
        )
        self.assertTrue(combat.in_combat())
        scheduler = DefaultScheduler(combat)
        combat._scheduler = scheduler
        combat.state.set_policy(scheduler.policy)
        cath = combat.require_char(Cathbelle)
        cath_beh = scheduler.behavior_for(cath)
        assert isinstance(cath_beh, CathbelleBehavior)
        combat.state.boss = BossState(present=True, can_break_shield=True)

        # 重击蓄力中不能按 F 破防
        saw_deferred_during_hold = []

        def fake_hold(duration, settle=0.0):
            saw_deferred_during_hold.append(scheduler.try_break_shield())
            combat.task.now += duration
            combat.update_state()
            return True

        with (
            patch(
                "src.combat.combat_state.read_boss_state",
                return_value=BossState(present=True, can_break_shield=True),
            ),
            patch.object(cath, "hold_attack", side_effect=fake_hold),
        ):
            cath_beh.op_heavy_hold(heavy_kind=3, switch_cancel=True)

            self.assertEqual(saw_deferred_during_hold, [False])
            self.assertEqual(combat.task.sent_keys, [])
            # 刚松手进入脱手砸地收招窗口：仍在场时不能按 F 破防
            self.assertTrue(cath_beh.defer_break_shield())
            self.assertFalse(scheduler.try_break_shield())
            self.assertEqual(combat.task.sent_keys, [])

            # 等重击砸地收招完成后，恢复允许在场按 F 破防
            combat.task.now += cath_beh.HEAVY_BREAK_DEFER_TIME + 0.05
            combat.update_state()
            self.assertFalse(cath_beh.defer_break_shield())
            self.assertTrue(scheduler.try_break_shield())
            self.assertEqual(combat.task.sent_keys, ["f"])

    def test_heavy_defers_break_shield_until_switch_out_then_ally_breaks(self):
        combat = make_combat()
        combat.task.hud = (True, 0, 2)
        combat.team_manager.observe = Mock(
            return_value=(
                TeamSlot(char_name="Cathbelle", similarity=1.0),
                TeamSlot(char_name="MinamotoChiyo", similarity=1.0),
            )
        )
        self.assertTrue(combat.in_combat())
        scheduler = DefaultScheduler(combat)
        combat._scheduler = scheduler
        combat.state.set_policy(scheduler.policy)
        cath = combat.require_char(Cathbelle)
        chiyo = combat.chars[1]
        cath_beh = scheduler.behavior_for(cath)
        assert isinstance(cath_beh, CathbelleBehavior)

        with patch.object(cath, "hold_attack", return_value=True):
            cath_beh.op_heavy_hold(heavy_kind=3, switch_cancel=True)

        # 重击刚松手且 Boss 出现可破防提示：切人前不能按 F，切到队友后再按 F
        events: list[tuple[int, str]] = []
        orig_send = combat.task.send_key

        def track_send(key, *args, **kwargs):
            events.append((combat.state.current_index, key))
            orig_send(key, *args, **kwargs)
            if key == "2":
                combat.task.hud = (True, 1, 2)
            elif key == "f":
                combat.state.boss = BossState(present=True, can_break_shield=False, broken=True)

        combat.task.send_key = track_send
        with patch(
            "src.combat.combat_state.read_boss_state",
            side_effect=lambda _frame: (
                BossState(present=True, can_break_shield=False, broken=True)
                if any(k == "f" for _, k in events)
                else BossState(present=True, can_break_shield=True)
            ),
        ):
            switched = combat.switch_to(chiyo)

        self.assertIs(switched, chiyo)
        # 先在姬瑟贝露(0)在场时切 2，切到源千代(1)后才按 f
        self.assertEqual(events, [(0, "2"), (1, "f")])

    def test_cast_e_and_r_for_heavy_settle_measured_from_actual_cast_press(self):
        combat = make_combat()
        combat.task.hud = (True, 0, 2)
        combat.team_manager.observe = Mock(
            return_value=(
                TeamSlot(char_name="Cathbelle", similarity=1.0),
                TeamSlot(char_name="MinamotoChiyo", similarity=1.0),
            )
        )
        self.assertTrue(combat.in_combat())
        scheduler = DefaultScheduler(combat)
        cath = combat.require_char(Cathbelle)
        cath_beh = scheduler.behavior_for(cath)
        assert isinstance(cath_beh, CathbelleBehavior)

        # 模拟入场僵直吞键 1.5s 后才真正发出 E，E 确认瞬间仅过 0.05s，仍须等满 E_CANCEL_SETTLE - 0.05
        waits: list[float] = []

        def fake_cast_e(_key):
            combat.task.now += 1.50
            cath._last_cast_press_time = combat.task.now
            combat.task.now += 0.05
            return True

        with (
            patch.object(cath, "skill_ready", return_value=True),
            patch.object(cath, "cast_skill", side_effect=fake_cast_e),
            patch.object(cath, "wait_action", side_effect=lambda sec: waits.append(sec) or True),
        ):
            cath_beh.op_cast_e_for_heavy()

        self.assertEqual(len(waits), 1)
        self.assertAlmostEqual(waits[0], cath_beh.E_CANCEL_SETTLE - 0.05, places=3)

        # switch_cancel=True 放手后仍保留短暂落手确认窗口，避免 16ms 内切人打断重击进入脱手砸地
        switch_waits: list[float] = []
        with (
            patch.object(cath, "hold_attack", return_value=True),
            patch.object(cath, "wait_action", side_effect=lambda sec: switch_waits.append(sec) or True),
        ):
            cath_beh.op_heavy_hold(heavy_kind=3, switch_cancel=True)

        self.assertEqual(switch_waits, [cath_beh.HEAVY_SWITCH_CANCEL_SETTLE])

    def test_mid_charge_boss_recovery_advances_break_cycle_before_recording_pursuit(self):
        combat = make_combat()
        combat.task.hud = (True, 0, 2)
        combat.team_manager.observe = Mock(
            return_value=(
                TeamSlot(char_name="Cathbelle", similarity=1.0),
                TeamSlot(char_name="MinamotoChiyo", similarity=1.0),
            )
        )
        self.assertTrue(combat.in_combat())
        scheduler = DefaultScheduler(combat)
        combat._scheduler = scheduler
        cath = combat.require_char(Cathbelle)
        cath_beh = scheduler.behavior_for(cath)
        assert isinstance(cath_beh, CathbelleBehavior)

        # 旧周期已破防并叠了 3 层趁胜追击
        combat.state.boss = BossState(present=True, broken=True)
        scheduler.sync_break_cycle()
        combat.state.element_marks.update(dark=4, lightning=0)
        cath_beh._record_pursuit(3)
        self.assertEqual(cath_beh.pursuit_stacks(), 3)

        # 蓄力前半段画面已读到首领恢复（调度器因屏蔽 FRAME_ACTION 尚未执行 _sync_state）
        def hold_with_recovery(_dur, settle=0.0):
            combat.state.boss = BossState(present=True, broken=False)
            return True

        with (
            patch.object(cath, "hold_attack", side_effect=hold_with_recovery),
            patch.object(cath, "wait_action", return_value=True),
        ):
            cath_beh.op_heavy_hold(heavy_kind=3, preserve_dark=False)

        # 周期应已推进，新增 2 层记在新周期而非旧周期的 5 层，下一次同步后仍保持 2 层
        self.assertEqual(scheduler._break_cycle, 1)
        self.assertEqual(cath_beh.pursuit_stacks(), 2)
        scheduler._sync_state()
        self.assertEqual(cath_beh.pursuit_stacks(), 2)

        # HUD 暂时隐藏（present=False, broken=False）不应重置当前周期
        combat.state.boss = BossState(present=False, broken=False)
        scheduler._sync_state()
        self.assertEqual(cath_beh.pursuit_stacks(), 2)


if __name__ == "__main__":
    unittest.main()
