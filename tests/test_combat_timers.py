import unittest

from src.combat.combat_timers import CombatClock, CombatTimers
from tests.test_combat_framework import make_combat


class FakeTime:
    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now


class TestCombatClock(unittest.TestCase):
    def test_advance_and_freeze_isolation(self):
        raw = FakeTime(100.0)
        clock = CombatClock(raw)
        clock.reset()
        self.assertEqual(clock.now, 0.0)

        raw.now = 100.5
        self.assertAlmostEqual(clock.advance(frozen=False), 0.5)

        # 进入冻结帧：当帧冻结且恢复首帧也不把冻结期间耗时补加上去
        raw.now = 102.5
        self.assertAlmostEqual(clock.advance(frozen=True), 0.5)

        raw.now = 103.0
        self.assertAlmostEqual(clock.advance(frozen=False), 0.5)

        raw.now = 103.4
        self.assertAlmostEqual(clock.advance(frozen=False), 0.9)

        clock.reset()
        self.assertEqual(clock.now, 0.0)


class TestCombatTimers(unittest.TestCase):
    def test_replace_max_extend_and_set_until(self):
        raw = FakeTime(0.0)
        clock = CombatClock(raw)
        clock.reset()
        timers = CombatTimers(clock)

        timers.set("buff", 5.0)
        self.assertTrue(timers.is_active("buff"))
        self.assertAlmostEqual(timers.remaining("buff"), 5.0)

        # replace 原地覆盖
        raw.now = 2.0
        clock.advance()
        timers.set("buff", 1.0, mode="replace")
        self.assertAlmostEqual(timers.remaining("buff"), 1.0)

        # max 保留较晚时间
        timers.set("buff", 0.5, mode="max")
        self.assertAlmostEqual(timers.remaining("buff"), 1.0)
        timers.set("buff", 3.0, mode="max")
        self.assertAlmostEqual(timers.remaining("buff"), 3.0)

        # extend 在当前未过期基准上顺延
        timers.set("buff", 2.0, mode="extend")
        self.assertAlmostEqual(timers.remaining("buff"), 5.0)

        # set_until 原地覆盖绝对时间
        timers.set_until("buff", 10.0)
        self.assertAlmostEqual(timers.remaining("buff"), 8.0)

    def test_cas_set_version_check(self):
        raw = FakeTime(0.0)
        clock = CombatClock(raw)
        clock.reset()
        timers = CombatTimers(clock)

        timers.set("bond", 10.0)
        v0 = timers.version("bond")
        self.assertEqual(v0, 0)

        # 版本匹配成功，版本号递增
        self.assertTrue(timers.cas_set("bond", v0, 12.0))
        self.assertEqual(timers.version("bond"), 1)
        self.assertAlmostEqual(timers.remaining("bond"), 12.0)

        # 使用旧版本号更新失败，值保持不变
        self.assertFalse(timers.cas_set("bond", v0, 3.0))
        self.assertAlmostEqual(timers.remaining("bond"), 12.0)

    def test_fixed_anchor_interval_prevents_drift(self):
        raw = FakeTime(0.0)
        clock = CombatClock(raw)
        clock.reset()
        timers = CombatTimers(clock)

        fired = []
        timers.set("beat", 1.0, interval=1.0, on_expire=lambda: fired.append(clock.now))

        # 第 1 次在 1.35s 才取帧（滞后 0.35s），但下次锚点仍对齐 2.0s
        raw.now = 1.35
        clock.advance()
        timers.tick()
        self.assertEqual(len(fired), 1)
        self.assertAlmostEqual(timers.remaining("beat"), 0.65)

        # 第 2 次在 2.05s 取帧，依然正常触发且下次锚点对齐 3.0s
        raw.now = 2.05
        clock.advance()
        timers.tick()
        self.assertEqual(len(fired), 2)
        self.assertAlmostEqual(timers.remaining("beat"), 0.95)

    def test_clear_prefix_and_safe_tick_mutation(self):
        raw = FakeTime(0.0)
        clock = CombatClock(raw)
        clock.reset()
        timers = CombatTimers(clock)

        timers.set(("action", 0, "attack"), 1.0)
        timers.set(("action", 0, "heavy"), 2.0)
        timers.set(("buff", 0, "bond"), 5.0)
        timers.clear_prefix(("action", 0))
        self.assertFalse(timers.is_active(("action", 0, "attack")))
        self.assertFalse(timers.is_active(("action", 0, "heavy")))
        self.assertTrue(timers.is_active(("buff", 0, "bond")))

        # tick 回调中取消或续期其他条目不会引发遍历异常或误触发
        triggered = []

        def on_a():
            triggered.append("a")
            timers.cancel("b")
            timers.set("c", 5.0)

        timers.set("a", 1.0, on_expire=on_a)
        timers.set("b", 1.0, on_expire=lambda: triggered.append("b"))
        timers.set("c", 1.0, on_expire=lambda: triggered.append("c"))

        raw.now = 1.1
        clock.advance()
        timers.tick()
        self.assertEqual(triggered, ["a"])
        self.assertTrue(timers.is_active("c"))

    def test_cas_version_not_reused_after_cancel_expiry_or_clear(self):
        raw = FakeTime(0.0)
        clock = CombatClock(raw)
        clock.reset()
        timers = CombatTimers(clock)

        # 1. cancel 后重建同 key，旧版本号不得匹配
        timers.set("bond", 10.0)
        v_cancel = timers.version("bond")
        timers.cancel("bond")
        timers.set("bond", 10.0)
        self.assertNotEqual(timers.version("bond"), v_cancel)
        self.assertFalse(timers.cas_set("bond", v_cancel, 1.0))

        # 2. tick 到期删除后重建同 key，旧版本号不得匹配
        v_expire = timers.version("bond")
        raw.now = 11.0
        clock.advance()
        timers.tick()
        timers.set("bond", 10.0)
        self.assertNotEqual(timers.version("bond"), v_expire)
        self.assertFalse(timers.cas_set("bond", v_expire, 1.0))

        # 3. clear 后重建同 key，旧版本号不得匹配
        v_clear = timers.version("bond")
        timers.clear()
        timers.set("bond", 10.0)
        self.assertNotEqual(timers.version("bond"), v_clear)
        self.assertFalse(timers.cas_set("bond", v_clear, 1.0))

    def test_interval_large_jump_and_precision_limit_no_hang(self):
        raw = FakeTime(0.0)
        clock = CombatClock(raw)
        clock.reset()
        timers = CombatTimers(clock)

        timers.set("tiny", 1e-16, interval=1e-16)
        raw.now = 1000.0
        clock.advance()
        timers.tick()
        self.assertTrue(timers.is_active("tiny"))
        self.assertGreater(timers.remaining("tiny"), 0.0)


class TestCombatTimerIntegration(unittest.TestCase):
    def test_update_state_freezes_clock_during_hud_gap(self):
        combat = make_combat()
        combat.load_chars()
        task = combat.task
        combat.state.timers.set(("buff", 0, "bond"), 5.0)

        # 正常推进 1.0s
        task.now += 1.0
        combat.update_state()
        self.assertAlmostEqual(combat.state.clock.now, 1.0)
        self.assertAlmostEqual(combat.state.timers.remaining(("buff", 0, "bond")), 4.0)

        # HUD 消失 3.0s（模拟大招演出），时钟冻结
        task.hud = (False, -1, 0)
        task.now += 3.0
        self.assertIsNone(combat.update_state())
        self.assertAlmostEqual(combat.state.clock.now, 1.0)
        self.assertAlmostEqual(combat.state.timers.remaining(("buff", 0, "bond")), 4.0)

        # 恢复首帧不补加冻结时长
        task.hud = (True, 0, 3)
        task.now += 0.5
        self.assertIs(combat.update_state(), combat.chars[0])
        self.assertAlmostEqual(combat.state.clock.now, 1.0)

        # 恢复后的下一帧恢复正常推进
        task.now += 0.5
        combat.update_state()
        self.assertAlmostEqual(combat.state.clock.now, 1.5)
        self.assertAlmostEqual(combat.state.timers.remaining(("buff", 0, "bond")), 3.5)

    def test_finish_bond_exits_on_active_time_hard_deadline_when_clock_frozen(self):
        from unittest.mock import patch

        from src.char.tushan_xiaoyu import TushanXiaoyu
        from src.image.xiaoyu_fan import FanReading

        combat = make_combat()
        xiaoyu = TushanXiaoyu(combat, 0)
        combat.chars = [xiaoyu]
        combat.state.reset_team(1)
        combat.state.active = True
        combat.state.set_current(0, combat.task.active_time())

        def fake_frames(_timeout):
            for _ in range(30):
                # 模拟交替冻结，使 clock.now 无法推进
                combat.task.now += 1.0
                combat.state.clock.advance(frozen=True)
                yield combat.task.frame

        start = combat.task.now
        with (
            patch("src.char.tushan_xiaoyu.read_xiaoyu_fan", return_value=None),
            patch.object(xiaoyu, "action_frames", side_effect=fake_frames),
            patch.object(xiaoyu, "normal_attack", side_effect=lambda **_: setattr(combat.task, "now", combat.task.now + 0.05) or True),
        ):
            xiaoyu._finish_bond(
                FanReading(angle=60.0, lit=True),
                ("buff", 0, "burst_window"),
                allow_refresh=False,
            )

        self.assertLess(combat.task.now - start, 12.0)
        self.assertFalse(combat.state.timers.is_active(("buff", 0, "bond")))
        self.assertFalse(combat.state.timers.is_active(("buff", 0, "bond_obscured")))

    def test_finish_bond_refreshes_unreadable_watchdog_on_valid_reading(self):
        from unittest.mock import patch

        from src.char.tushan_xiaoyu import TushanXiaoyu
        from src.image.xiaoyu_fan import FanReading

        combat = make_combat()
        xiaoyu = TushanXiaoyu(combat, 0)
        combat.chars = [xiaoyu]
        combat.state.reset_team(1)
        combat.state.active = True
        combat.state.set_current(0, combat.task.active_time())

        readings = [None] * 8 + [FanReading(angle=24.0, lit=True)] + [None] * 20

        def fake_frames(_timeout):
            for _ in range(len(readings)):
                combat.task.now += 1.0
                combat.state.clock.advance(frozen=True)
                yield combat.task.frame

        start = combat.task.now
        with (
            patch("src.char.tushan_xiaoyu.read_xiaoyu_fan", side_effect=lambda _f: readings.pop(0)),
            patch.object(xiaoyu, "action_frames", side_effect=fake_frames),
            patch.object(xiaoyu, "normal_attack", return_value=True),
        ):
            xiaoyu._finish_bond(
                FanReading(angle=60.0, lit=True),
                ("buff", 0, "burst_window"),
                allow_refresh=False,
            )

        # Valid reading at +9s refreshed the 10s unreadable watchdog past 10s until max_bond_deadline (15s)
        self.assertGreaterEqual(combat.task.now - start, 14.0)


if __name__ == "__main__":
    unittest.main()
