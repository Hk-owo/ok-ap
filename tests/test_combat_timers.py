import unittest

from src.combat.combat_timers import CombatClock, CombatTimers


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


if __name__ == "__main__":
    unittest.main()
