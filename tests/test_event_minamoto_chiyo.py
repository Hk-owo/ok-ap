"""用真实事件板、微队列与交接复核驱动源千代，不向游戏发送输入。"""

from __future__ import annotations

import typing
import unittest
from unittest.mock import MagicMock, patch

from src.char.abby import AbbyBehavior
from src.char.base_char import BaseChar, SkillCastResult
from src.char.cathbelle import CathbelleBehavior
from src.char.roster import resolve_behaviors
from src.char.starborn import StarbornBehavior
from src.combat.combat import Combat
from src.combat.combat_state import BossState, CombatState, SlotState
from src.combat.default_scheduler import DefaultScheduler
from src.combat.default_scheduler.actions import act_char, act_normal
from src.combat.default_scheduler.axes.minamoto_chiyo_team import MinamotoChiyoTeamAxis
from src.combat.default_scheduler.axes.registry import resolve_team_axes_with_report
from src.combat.default_scheduler.tags import TAG_ACTION_OPEN_SPEND
from src.combat.default_scheduler.vision.minamoto_chiyo_fire import CHIYO_FIRE_SNAPSHOT_KEY
from src.combat.meta import META

CORE = "MinamotoChiyo"


class ChiyoTests(unittest.TestCase):
    def team(self, *names: str) -> None:
        task = MagicMock()
        c = Combat(task, meta=META)
        c.chars = [
            (spec.cls if (spec := c.team_manager.factory.get_spec(n)) else BaseChar)(c, i, n)
            for i, n in enumerate((CORE, *names))
        ]
        c.state = CombatState(active=True, hud_visible=True, current_index=0, slots=tuple(SlotState() for _ in c.chars))
        self.c = c
        scheduler = c._create_scheduler()
        assert isinstance(scheduler, DefaultScheduler)
        self.s = scheduler
        c._scheduler = self.s
        self.s._opening = False
        task.active_time.side_effect = lambda: 1 + c.state.clock.now
        self.blocked: set[int] = set()

        def switch(target: BaseChar, *, post_action=None, abort_on_unexpected_switch=False) -> BaseChar:
            c.state.current_index = target.index
            if post_action:
                post_action(target)
            return target

        self.enterContext(patch.object(c, "switch_to", side_effect=switch))
        self.enterContext(patch.object(c, "on_switch_cooldown", side_effect=lambda char: char.index in self.blocked))
        self.s.reload_axis_rules()
        axis = self.s.axes.axes[0]
        assert isinstance(axis, MinamotoChiyoTeamAxis)
        self.axis = axis
        self.b = axis._chiyo
        self.attack = self.enterContext(patch.object(self.b, "normal_attack", return_value=True))
        self.ready = self.enterContext(patch.object(self.b, "skill_ready", return_value=False))

    def emit(self, index: int, event: str) -> None:
        self.c.state.current_index = index
        self.c.emit(event, source=self.c.chars[index])
        self.s.process_events()

    def handoff(self, index: int, event: str, target: int) -> None:
        self.emit(index, event)
        self.assertTrue(self.s.apply_pending_switch(self.c.chars[index]), event)
        self.assertEqual(self.c.state.current_index, target)
        self.assertIsNone(self.s.board.latest(event, now=self.c.state.clock.now))

    def broken(self) -> None:
        self.c.state.boss = BossState(broken=True, present=True)
        self.c.emit("boss.broken")
        self.s.process_events()

    def test_modes_and_openers(self) -> None:
        for a, b, mode, opener in (
            ("Cathbelle", "LanXiangzi", "cathbelle_lanxiangzi", 1),
            ("Cathbelle", "Luruka", "cathbelle_luruka", 1),
            ("Cathbelle", "Starborn", "cathbelle_starborn", 1),
            ("Abby", "Starborn", "abby_starborn", 2),
            ("Starborn", "Abby", "abby_starborn", 1),
            ("Abby", "Luruka", "generic_roles", 2),
            ("Nono", "Starborn", "generic_roles", 1),
            ("Faridah", "Starborn", "generic_roles", 1),
            ("Nono", "Lily", "generic_roles", 2),
        ):
            with self.subTest(mode=mode):
                self.team(a, b)
                self.assertEqual(self.axis._resolve_mode(), mode)
                self.assertIs(self.axis.choose_opener(), self.c.chars[opener])
                for rule in self.axis.get_axis_rules():
                    if rule.enabled and rule.switch:
                        self.assertTrue(rule.consume_events)
                        self.assertEqual(rule.revalidate, self.axis._can_switch_to)
                self.c.state.boss = BossState(broken=True)
                self.assertIs(self.axis.choose_opener(), self.b.char)

    def test_exclusive(self) -> None:
        self.team("Nono", "Lily")
        for other in ("TushanXiaoyu", "Morwyn", "Peipei", "Ruby", "Shalle"):
            self.c.chars[1].char_name = other
            result = resolve_team_axes_with_report(self.c, resolve_behaviors(self.c))
            self.assertFalse(result.conflicts or result.load_errors)
            self.assertEqual(len(result.matched), 1)
            self.assertNotIsInstance(result.matched[0], MinamotoChiyoTeamAxis)

    def test_fire_feedback(self) -> None:
        self.team()
        self.assertEqual(self.b.HEAVY_DURATION, 1.4)
        self.assertEqual(self.b.BURST_SETTLE, 5.7)
        self.assertEqual(self.b.MAX_FIELD_DURATION, 20.0)
        self.s.update_snapshot(CHIYO_FIRE_SNAPSHOT_KEY, 6)
        self.assertTrue(self.b._needs_e())
        self.c.state.element_marks["dark"] = 2
        self.assertFalse(self.b._needs_e())
        for sequence, count in (
            ([6, 6, 5, 4, 3, 2, 1, 0], 7),
            ([0, 0, 0], 0),
            ([0, 6, 0], 1),
            ([None] * 9, 8),
            ([6] * 12, 11),
        ):
            self.s.clear_actions()
            self.attack.reset_mock()
            self.s.enqueue_actions((act_char("fire_attack", prefix="open"), act_normal(name="stop")))
            for i, fire in enumerate(sequence):
                self.c.state.clock.now = i * 0.36
                self.s.update_snapshot(CHIYO_FIRE_SNAPSHOT_KEY, fire)
                self.s.step()
                if fire == 5:
                    self.attack.assert_called_with(interval=0.22)
            self.assertEqual(self.attack.call_count, count)
            self.assertEqual(self.s.next_action_name(), "stop")
        self.s.advance_epoch()
        self.assertIsNone(self.b._fire())

    def test_fire_rise_refreshes_stall_and_keeps_initial_timeout(self) -> None:
        self.team()
        # t=0..1.98 保持 4 层，t=2.20 涨到 5 层刷新 progress_at 且不提前切 0.22s 间隔。
        # 未消耗前停滞窗口为 3.8s，因此会在 t=6.16 (6.16 - 2.20 >= 3.8) 停手。
        sequence = [4] * 10 + [5] * 19
        self.s.enqueue_actions((act_char("fire_attack", prefix="open"), act_normal(name="stop")))
        for i, fire in enumerate(sequence):
            self.c.state.clock.now = i * 0.22
            self.s.update_snapshot(CHIYO_FIRE_SNAPSHOT_KEY, fire)
            self.s.step()
            if self.s.next_action_name() == "stop":
                self.assertEqual(i, 28)
                break
        else:
            self.fail("expected stall stop at t=6.16")
        for call in self.attack.call_args_list:
            self.assertIsNone(call.kwargs.get("interval"))

    def test_op_cast_r_waits_only_when_confirmed(self) -> None:
        from src.char.base_char import SkillCastResult

        self.team()
        self.ready.return_value = True
        for result, elapsed, expected_wait in (
            (SkillCastResult.CONFIRMED, 0.45, 5.25),
            (SkillCastResult.CONFIRMED, 6.0, None),
            (SkillCastResult.SENT, 0.45, None),
            (SkillCastResult.NOT_SENT, 0.0, None),
        ):
            with self.subTest(result=result, elapsed=elapsed):
                self.c.state.clock.now = 0.0

                def cast_once(
                    key: str,
                    *,
                    settle: float,
                    elapsed: float = elapsed,
                    result: SkillCastResult = result,
                ) -> SkillCastResult:
                    self.assertEqual((key, settle), ("r", 0.45))
                    self.c.state.clock.now += elapsed
                    return result

                with (
                    patch.object(self.b, "cast_skill_once", side_effect=cast_once),
                    patch.object(self.b.char, "wait_action", return_value=True) as wait_action,
                ):
                    self.b.op_cast_r()
                if expected_wait is None:
                    wait_action.assert_not_called()
                else:
                    wait_action.assert_called_once()
                    self.assertAlmostEqual(wait_action.call_args.args[0], expected_wait, places=6)

    def test_extend_burst_spends_fire_when_break_ends_after_r(self) -> None:
        self.team()
        self.ready.side_effect = lambda key, frame=None: key == "e"
        self.c.state.boss = BossState(present=True, broken=True)
        self.ready.return_value = True
        self.b.op_extend_burst(double_ghost_hand_on_break=True)
        steps = []
        while step := self.s._action_queue.pop_ready(lambda step: True):
            steps.append(step)
        # 模拟 R 期间破防刚结束
        self.c.state.boss = BossState(present=True, broken=False)
        skip_steps = [step for step in steps if "skip_a" in step.name or "dodge" in step.name]
        for step in skip_steps:
            self.assertFalse(step.condition and step.condition(self.c, self.b), step.name)
        refill_a1 = next(step for step in steps if step.name == "chiyo_refill_a1")
        assert refill_a1.condition is not None
        self.assertTrue(refill_a1.condition(self.c, self.b))

    def test_broken_on_field_skips_mid_open_when_fire_high(self) -> None:
        self.team("Cathbelle", "Luruka")
        self.axis._phase = "chiyo_burst"
        self.c.state.boss = BossState(present=True, broken=True)
        for fire, expected in ((4, "chiyo_open_a2"), (3, "chiyo_open_a2"), (2, "chiyo_broken_r")):
            with self.subTest(fire=fire):
                self.s.clear_actions()
                self.s.enqueue_actions(
                    (act_char("fire_attack", prefix="open", name="chiyo_open_a2", tags=(TAG_ACTION_OPEN_SPEND,)),)
                )
                self.s.update_snapshot(CHIYO_FIRE_SNAPSHOT_KEY, fire)
                self.c.emit("boss.broken")
                self.s.process_events()
                self.assertEqual(self.s.next_action_name(), expected)

    def test_burst_and_parry(self) -> None:
        self.team()
        self.b.op_extend_burst()
        self.assertFalse(self.s.next_action_name())
        self.broken()
        for ready in (False, True):
            self.ready.return_value = ready
            self.b.op_extend_burst()
            steps = []
            while step := self.s._action_queue.pop_ready(lambda step: True):
                steps.append(step)
            self.assertEqual([step.kind for step in steps[-5:]], ["normal", "dodge", "normal", "dodge", "char_op"])
            self.assertEqual(steps[-1].params["prefix"], "refill")
            self.assertEqual(
                [step.key or step.op for step in steps if step.kind == "skill_once" or step.op == "cast_r"],
                ["e", "cast_r"] if ready else ["e"],
            )
            self.assertEqual([step.duration for step in steps if step.kind == "hold"], [] if ready else [1.4])
            self.assertNotIn("chiyo_cancel_e", [step.name for step in steps])
        self.s.enqueue_actions((act_normal(name="pending"),))
        self.emit(0, "combat.flash_yellow")
        self.assertEqual(self.s.next_action_name(), "chiyo_parry_a3")

    def test_ck_waits_for_cathbelle_after_first_e(self) -> None:
        self.team("Cathbelle", "Luruka")
        self.axis._phase = "chiyo_warmup_1"
        self.blocked.add(1)
        steps = self.axis.plan_for(self.b.char)
        assert steps

        def update(frame: int) -> None:
            if frame == 2:
                self.blocked.clear()

        with (
            patch.object(self.c.task, "loop", return_value=iter((1, 2, 3))) as loop,
            patch.object(self.c, "update_state", side_effect=update) as refresh,
        ):
            self.b.execute_step(steps[-1])
            loop.assert_called_once_with(time_out=self.c.switch_cd + 0.15, raise_if_time_out=False)
            self.assertEqual(refresh.call_count, 2)
        self.s.process_events()
        self.assertEqual(self.axis._phase, "chiyo_warmup_1")
        self.assertTrue(self.s.apply_pending_switch(self.b.char))
        self.assertEqual(self.c.state.current_index, 1)
        self.assertEqual(self.axis._phase, "cathbelle_ult")

    def test_ck_wait_ends_on_break_exit_or_timeout(self) -> None:
        for reason in ("broken", "exit", "switch", "timeout"):
            with self.subTest(reason=reason):
                self.team("Cathbelle", "Luruka")
                self.axis._phase = "chiyo_warmup_1"
                self.blocked.add(1)
                steps = self.axis.plan_for(self.b.char)
                assert steps

                def update(frame: int, reason: str = reason) -> None:
                    if reason == "broken":
                        self.c.state.boss = BossState(present=True, broken=True)
                    elif reason == "exit":
                        self.c.state.active = False
                    elif reason == "switch":
                        self.c.state.current_index = 2

                with (
                    patch.object(self.c.task, "loop", return_value=iter((1, 2))),
                    patch.object(self.c, "update_state", side_effect=update) as refresh,
                ):
                    self.b.execute_step(steps[-1])
                    self.assertEqual(refresh.call_count, 2 if reason == "timeout" else 1)
                if reason in ("exit", "switch"):
                    self.assertFalse(self.c.state.events.drain())
                    continue
                self.s.process_events()
                if reason == "broken":
                    self.assertEqual(self.axis._phase, "chiyo_burst")
                    self.assertEqual(self.s.next_action_name(), "chiyo_q")
                else:
                    self.assertTrue(self.s.apply_pending_switch(self.b.char))
                    self.assertEqual(self.axis._phase, "luruka_buff")

    def test_only_ck_first_warmup_waits(self) -> None:
        for support, phase in (
            ("Luruka", "chiyo_warmup_2"),
            ("Starborn", "chiyo_warmup_1"),
            ("LanXiangzi", "chiyo_warmup_1"),
        ):
            self.team("Cathbelle", support)
            self.axis._phase = phase
            self.blocked.add(1)
            steps = self.axis.plan_for(self.b.char)
            assert steps
            with patch.object(self.c.task, "loop") as loop:
                self.b.execute_step(steps[-1])
                loop.assert_not_called()

    def test_setup_requires_confirmed_skill_and_does_not_refresh_on_empty_visit(self) -> None:
        for name, code in (("LanXiangzi", "cl"), ("Luruka", "ck"), ("Starborn", "cs")):
            with self.subTest(name=name):
                self.team("Cathbelle", name)
                self.c.state.current_index = 2
                ally = self.s.behavior_for(self.c.chars[2])
                steps = self.axis.plan_for(ally.char)
                assert steps
                marker = f"chiyo.{code}_buff_ready"

                def finish_at(now, ally=ally, steps=steps, marker=marker):
                    self.s.handoffs.clear()
                    self.c.state.clock.now = now
                    ally.execute_step(steps[-1])
                    self.s.process_events()
                    return self.s.board.latest(marker, now=now)

                with patch.object(ally.char, "cast_skill_once", return_value=SkillCastResult.SENT):
                    ally.cast_skill_once("e")
                with patch.object(ally.char, "cast_skill_once", return_value=SkillCastResult.CONFIRMED):
                    ally.cast_skill_once("q")
                    self.assertIsNone(finish_at(1.0))
                    self.assertTrue(self.s.handoffs.pending)
                    ally.cast_skill_once("e")
                first = finish_at(2.0)
                assert first is not None
                self.s.board.clear(marker)
                reused = finish_at(6.0)
                assert reused is not None
                self.assertEqual(reused.expires_at, first.expires_at)
                self.assertIsNone(finish_at(14.0))

    def test_cath_cycles(self) -> None:
        for support, code, buff in (
            ("LanXiangzi", "cl", "lanxiangzi_buff"),
            ("Luruka", "ck", "luruka_buff"),
            ("Starborn", "cs", "starborn_buff"),
        ):
            self.team("Cathbelle", support)
            self.c.state.current_index = 1
            middle = [(1, "cathbelle_ult"), (2, buff)] if code == "ck" else [(2, buff), (1, "cathbelle_ult")]
            for idx, phase in [
                (1, "cathbelle_open"),
                (0, "chiyo_warmup_1"),
                *middle,
                (0, "chiyo_warmup_2"),
                (1, "cathbelle_break"),
                (0, "chiyo_burst"),
            ]:
                self.assertEqual(self.c.state.current_index, idx)
                self.assertEqual(self.axis._phase, phase)
                steps = self.axis.plan_for(self.c.chars[idx])
                assert steps
                if phase == buff:
                    ally = self.s.behavior_for(self.c.chars[idx])
                    with patch.object(ally.char, "cast_skill_once", return_value=SkillCastResult.CONFIRMED):
                        ally.cast_skill_once("e")
                if phase == "starborn_buff":
                    self.assertEqual([x.key for x in steps if x.key], ["q", "e", "r"])
                if phase == "chiyo_warmup_2":
                    expected_normals = (
                        [1] if (code == "ck" and not self.b.skill_ready("e")) else ([] if code == "ck" else [2])
                    )
                    self.assertEqual([x.count for x in steps if x.kind == "normal"], expected_normals)
                self.s.behavior_for(self.c.chars[idx]).execute_step(steps[-1])
                self.s.process_events()
                self.assertEqual(self.axis._phase, phase)
                self.assertTrue(self.s.apply_pending_switch(self.c.chars[idx]))
            self.assertEqual(self.axis._phase, "cathbelle_open")
            self.assertEqual(self.c.state.current_index, 1)

    def test_replacement_and_off_field(self) -> None:
        for support in ("LanXiangzi", "Luruka", "Starborn"):
            for phase in ("chiyo_warmup_1", "chiyo_warmup_2"):
                self.team("Cathbelle", support)
                self.ready.return_value = True
                self.axis._phase = phase
                self.s.enqueue_actions(self.axis.plan_for(self.b.char) or ())
                self.broken()
                self.assertEqual(self.s.next_action_name(), "chiyo_q")
                self.assertEqual(self.axis._phase, "chiyo_burst")
                self.s.update_snapshot(CHIYO_FIRE_SNAPSHOT_KEY, 6)
                self.s._pop_next_step(self.b.char)
                step = self.s._pop_next_step(self.b.char)
                assert step
                self.assertEqual(step.name, "chiyo_open_a1")
            self.team("Cathbelle", support)
            self.c.state.current_index = 2
            self.broken()
            self.assertEqual(self.axis._phase, "cathbelle_open")
            self.assertTrue(self.s.apply_pending_switch(self.c.chars[2]))
            self.assertEqual(self.axis._phase, "chiyo_burst")
            self.assertEqual(self.c.state.current_index, 0)

    def test_cath_no_r_and_fallback(self) -> None:
        self.team("Cathbelle", "Starborn")
        self.blocked.add(0)
        self.handoff(1, "chiyo.cs_cath_open_done", 2)
        self.assertEqual(self.axis._phase, "starborn_buff")
        self.handoff(2, "chiyo.cs_starborn_done", 1)
        cath = self.s.behavior_for(self.c.chars[1])
        steps = self.axis.plan_for(cath.char)
        assert steps
        with patch.object(cath, "skill_ready", return_value=False):
            cath.execute_step(steps[0])
        self.assertEqual(
            [step.kind for step in steps[1:] if not step.condition or step.condition(self.c, cath)],
            ["normal", "char_op", "custom"],
        )

    def test_single_charge_rechecks_swallowed_and_delayed_input(self) -> None:
        self.team("Starborn", "Abby")
        self.ready.return_value = True
        with (
            patch.object(self.c.task, "loop", return_value=iter((None, object(), object(), object()))),
            patch.object(self.c, "update_state", return_value=self.b.char),
            patch.object(
                self.b, "cast_skill_once", side_effect=[SkillCastResult.SENT] * 2 + [SkillCastResult.CONFIRMED]
            ) as cast,
        ):
            self.assertIs(self.b._cast_single_charge("e"), SkillCastResult.CONFIRMED)
            self.assertEqual(cast.call_count, 3)

        for status in ("delayed", "unavailable", "switched", "hidden", "timeout", "confirmed"):
            with self.subTest(status=status):
                first = SkillCastResult.CONFIRMED if status == "confirmed" else SkillCastResult.SENT
                if status == "unavailable":
                    first = SkillCastResult.NOT_SENT
                self.ready.return_value = status not in ("delayed", "unavailable")
                current = self.c.chars[1] if status == "switched" else self.b.char
                if status == "hidden":
                    current = None
                frames = (None, None if status == "timeout" else object())
                self.b._confirmed_skills.clear()
                with (
                    patch.object(self.c.task, "loop", return_value=iter(frames)),
                    patch.object(self.c, "update_state", return_value=current),
                    patch.object(self.c, "remember_skill_cooldown") as remember,
                    patch.object(self.b, "cast_skill_once", return_value=first) as cast,
                ):
                    expected = SkillCastResult.CONFIRMED if status == "delayed" else first
                    self.assertIs(self.b._cast_single_charge("e"), expected)
                    cast.assert_called_once()
                    if status == "delayed":
                        remember.assert_called_once()
                        self.assertEqual(self.b.confirmed_remaining(("e",), 10), 10)
                    else:
                        remember.assert_not_called()
        self.c.slot_state(self.b.char).knocked_out = True
        with patch.object(self.b, "cast_skill_once") as cast:
            self.assertIs(self.b._cast_single_charge("e"), SkillCastResult.NOT_SENT)
            cast.assert_not_called()

    def test_abby_starborn_extends_only_the_current_break_window(self) -> None:
        for partner, extend in (("Starborn", True), ("Luruka", False)):
            with self.subTest(partner=partner):
                self.team("Abby", partner)
                with patch.object(self.b, "turn_elapsed", return_value=21) as elapsed:
                    self.assertTrue(self.b.turn_timed_out())
                    self.broken()
                    self.assertEqual(self.s._turn_timed_out(self.b.char, self.b), not extend)
                    elapsed.return_value = 24
                    self.assertTrue(self.b.turn_timed_out())
                    elapsed.return_value = 22
                    self.c.state.boss = BossState(present=True)
                    self.assertTrue(self.b.turn_timed_out())

    def test_abby_starborn_saves_r_for_break_and_opens_on_groups(self) -> None:
        self.team("Starborn", "Abby")
        self.ready.return_value = True
        steps = {step.name: step for step in self.axis.plan_for(self.b.char) or ()}
        cast = steps["chiyo_r"].condition
        assert cast
        self.assertTrue(cast(self.c, self.b))
        self.c.state.boss = BossState(present=True)
        self.assertFalse(cast(self.c, self.b))
        self.s.enqueue_actions((steps["chiyo_normals"],))
        self.broken()
        self.assertEqual(self.s.next_action_name(), "chiyo_broken_r")
        self.assertTrue(cast(self.c, self.b))
        self.ready.return_value = False
        self.assertFalse(cast(self.c, self.b))

    def test_starborn_follows_up_when_opening_cast_is_swallowed(self) -> None:
        self.team("Starborn", "Abby")
        star = self.c.chars[1]
        self.c.state.current_index = star.index
        b = typing.cast(StarbornBehavior, star.behavior)
        steps = {step.name: step for step in self.axis.plan_for(star) or ()}
        with (
            patch.object(b, "skill_ready", return_value=True) as ready,
            patch.object(b, "_cast_single_charge", return_value=SkillCastResult.SENT) as tap,
            patch.object(b, "cast_skill", side_effect=[True, True]) as retry,
        ):
            b.execute_step(steps["starborn_e"])
            self.assertFalse(b._timers.active(b._e_cd_key()))
            b.execute_step(steps["starborn_follow_e"])
            self.assertTrue(b._timers.active(b._e_cd_key()))
            b.execute_step(steps["starborn_r"])
            self.assertTrue(b._timers.active(b._r_used_key()))
            self.assertEqual([args[0] for args, _ in retry.call_args_list], ["e", "r"])
            ready.return_value = False
            b.execute_step(steps["starborn_follow_e"])
            ready.return_value = True
            tap.return_value = SkillCastResult.CONFIRMED
            b.execute_step(steps["starborn_r"])
            self.assertEqual(retry.call_count, 2)

    def test_abby_starborn_fills_fire_before_chaining_normals(self) -> None:
        self.team("Abby", "Starborn")
        self.ready.return_value = True
        steps = {step.name: step for step in self.axis.plan_for(self.b.char) or ()}
        e = steps["chiyo_e"].condition
        heavy = steps["chiyo_sustain_heavy"].condition
        assert e and heavy
        self.c.state.element_marks["dark"] = 2
        self.s.update_snapshot(CHIYO_FIRE_SNAPSHOT_KEY, 6)
        self.assertTrue(e(self.c, self.b))
        self.s.update_snapshot(CHIYO_FIRE_SNAPSHOT_KEY, 0)
        self.assertFalse(heavy(self.c, self.b))
        self.c.state.boss = BossState(present=True)
        for fire in (None, 0, 1, 2, 3, 4, 6):
            self.s.update_snapshot(CHIYO_FIRE_SNAPSHOT_KEY, fire)
            self.assertEqual(e(self.c, self.b), fire != 6)
            self.assertEqual(heavy(self.c, self.b), fire in (0, 1, 2, 3))
        for sequence in ((0,), (6, 6, 4, 1, 0)):
            self.s.clear_actions()
            self.attack.reset_mock()
            self.s.enqueue_actions((steps["chiyo_sustain_a1"], act_normal(name="stop")))
            for fire in sequence:
                self.s.update_snapshot(CHIYO_FIRE_SNAPSHOT_KEY, fire)
                self.s.step()
                if fire:
                    self.attack.assert_called_with(interval=0.10)
            self.assertEqual(self.attack.call_count, len(sequence) - 1)
            self.assertEqual(self.s.next_action_name(), "stop")

    def test_abby_starborn_quick_setup_and_handoff(self) -> None:
        self.team("Starborn", "Abby")
        star, abby = self.c.chars[1:]
        setup = [s.name for s in self.axis.plan_for(abby) or ()]
        self.assertIn("abby_e_gather_heavy", setup)
        self.assertIn("abby_post_r", setup)
        self.assertIn("abby_breath_n2_gather_heavy", setup)
        self.assertNotIn("abby_combo_charge3_heavy", setup)
        self.assertEqual(setup[-1], "finish_abby_rotation")
        steps = [s.name for s in self.axis.plan_for(star) or ()]
        self.assertEqual(steps[:4], ["starborn_e", "starborn_q", "starborn_follow_e", "starborn_r"])
        self.handoff(1, "role.amplify_ready", 0)
        b = typing.cast(StarbornBehavior, star.behavior)
        b._timers.set(b._e_cd_key(), 24)
        b._timers.set(b._r_used_key(), 24)
        b.mark_outro_buff()
        self.handoff(0, self.b.ROTATION_DONE, 2)
        self.handoff(2, "role.break_done", 0)
        typing.cast(AbbyBehavior, abby.behavior)._mark_dragon_breath()
        self.emit(0, self.b.ROTATION_DONE)
        self.assertEqual(self.s._stay_index, 0)
        self.assertFalse(self.s.handoffs.pending)

    def test_abby_starborn_boss_handoff(self) -> None:
        self.team("Abby", "Starborn")
        self.c.state.boss = BossState(present=True)
        self.handoff(2, "role.amplify_ready", 1)
        self.assertNotIn("abby_combo_charge3_heavy", [s.name for s in self.axis.plan_for(self.c.chars[1]) or ()])
        self.c.slot_state(self.b.char).burst_ready = True
        self.assertIn("abby_combo_charge3_heavy", [s.name for s in self.axis.plan_for(self.c.chars[1]) or ()])
        self.handoff(1, "role.break_done", 0)
        self.handoff(0, self.b.ROTATION_DONE, 2)
        self.blocked.add(1)
        self.handoff(2, "role.amplify_ready", 0)

    def test_abby_reads_boss_bar_again_after_entry(self) -> None:
        self.team("Starborn", "Abby")
        slot = self.c.slot_state(self.b.char)
        slot.last_switch_time = 1.0
        slot.burst_ready = True
        self.handoff(1, "role.amplify_ready", 0)
        slot.burst_ready = False
        self.handoff(1, "role.amplify_ready", 2)
        abby = self.c.chars[2]
        b = abby.behavior
        steps = {step.name: step for step in self.axis.plan_for(abby) or ()}
        with (
            patch.object(b, "skill_ready", return_value=True) as ready,
            patch.object(b, "_usable_marks", return_value=2),
            patch.object(b, "_has_dragon_breath_active", return_value=True),
        ):
            for name in ("abby_pre_r", "abby_post_r"):
                cast = steps[name].condition
                assert cast
                self.c.state.boss = BossState()
                ready.return_value = True
                self.assertFalse(cast(self.c, b))
                self.c.state.boss = BossState(present=True)
                self.assertTrue(cast(self.c, b))
                ready.return_value = False
                self.assertFalse(cast(self.c, b))

    def test_starborn_renews_buff_on_full_bar_fury_and_hands_off_on_landing(self) -> None:
        self.team("Starborn", "Abby")
        star = self.c.chars[1]
        b = typing.cast(StarbornBehavior, star.behavior)
        b._timers.set(b._e_cd_key(), 24)
        b._timers.set(b._r_used_key(), 24)
        b.mark_outro_buff()
        self.c.state.timers.set(("skill_cd", star.index, "e"), 24)
        self.assertTrue(star.behavior.should_defer_skill_turn())
        self.c.state.boss = BossState(present=True, fury=True)
        with (
            patch("src.char.starborn.boss_health_width", return_value=None) as hp,
            patch("src.char.starborn.boss_has_dark_emblem", return_value=False) as dark,
        ):
            self.assertTrue(star.behavior.should_defer_skill_turn())
            hp.return_value = 610
            self.assertTrue(star.behavior.should_defer_skill_turn())
            self.assertNotIn("normal", [s.kind for s in self.axis.plan_for(star) or ()])
            self.handoff(1, "role.amplify_ready", 2)
            self.handoff(2, "role.break_done", 0)
            dark.return_value = True
            self.blocked.add(star.index)
            self.assertFalse(star.behavior.can_execute_role_turn())
            self.blocked.clear()
            self.handoff(0, self.b.ROTATION_DONE, 1)
            self.assertIn("normal", [s.kind for s in self.axis.plan_for(star) or ()])
            self.emit(1, "role.amplify_ready")
            self.assertEqual(self.s._stay_index, 1)
            self.assertFalse(self.s.handoffs.pending)
            with patch.object(star.behavior, "turn_elapsed", return_value=10) as elapsed:
                self.assertFalse(star.behavior.turn_timed_out())
                elapsed.return_value = 24
                self.assertTrue(star.behavior.turn_timed_out())
                elapsed.return_value = 10
                hp.return_value = 100
                self.assertTrue(star.behavior.turn_timed_out())
            self.assertTrue(star.behavior.should_defer_skill_turn())
            self.assertNotIn("normal", [s.kind for s in self.axis.plan_for(star) or ()])
            self.c.state.boss = BossState(present=True)
            self.handoff(1, "role.amplify_ready", 2)
            self.handoff(2, "role.break_done", 0)

    def test_starborn_can_take_over_from_abby_during_full_bar_fury_only_in_this_trio(self) -> None:
        with (
            patch("src.char.starborn.boss_health_width", return_value=610),
            patch("src.char.starborn.boss_has_dark_emblem", return_value=True),
        ):
            self.team("Abby", "Starborn")
            self.c.state.boss = BossState(present=True, fury=True)
            self.c.state.timers.set(("skill_cd", 2, "e"), 24)
            self.handoff(1, "role.break_done", 2)
            self.team("Cathbelle", "Starborn")
            self.c.state.boss = BossState(present=True, fury=True)
            self.c.state.timers.set(("skill_cd", 2, "e"), 24)
            self.assertTrue(self.c.chars[2].behavior.should_defer_skill_turn())

    def test_abby_starborn_resume_full_combos_when_carry_falls(self) -> None:
        self.team("Starborn", "Abby")
        star, abby = self.c.chars[1:]
        self.c.slot_state(self.b.char).knocked_out = True
        self.assertIn("normal", [s.kind for s in self.axis.plan_for(star) or ()])
        self.assertIn("abby_combo_charge3_heavy", [s.name for s in self.axis.plan_for(abby) or ()])
        self.c.slot_state(self.b.char).knocked_out = False
        self.assertNotIn("normal", [s.kind for s in self.axis.plan_for(star) or ()])

    def test_abby_starborn_skip_unavailable_allies_and_hold_break(self) -> None:
        self.team("Abby", "Starborn")
        self.c.state.boss = BossState(present=True)
        abby, star = self.c.chars[1:]
        self.c.slot_state(star).knocked_out = True
        self.handoff(1, "role.break_done", 0)
        with patch.object(abby.behavior, "_has_dragon_breath_active", return_value=True):
            self.emit(0, self.b.ROTATION_DONE)
            self.assertFalse(self.s.handoffs.pending)
            self.assertEqual(self.s._stay_index, 0)
            self.c.slot_state(abby).burst_ready = True
            self.handoff(0, self.b.ROTATION_DONE, 1)
        self.broken()
        self.assertTrue(self.s.apply_pending_switch(abby))
        self.assertEqual(self.c.state.current_index, 0)
        self.c.slot_state(star).knocked_out = False
        self.emit(0, self.b.ROTATION_DONE)
        self.assertFalse(self.s.handoffs.pending)
        self.assertEqual(self.s._stay_index, 0)

    def test_short_cycles(self) -> None:
        self.team("Abby", "Luruka")
        self.handoff(2, "role.endow_ready", 1)
        self.handoff(1, "role.break_done", 0)
        self.handoff(0, self.b.ROTATION_DONE, 2)
        for name in ("Faridah", "Nono"):
            self.team(name, "Starborn")
            self.handoff(1, "role.break_done", 2)
            self.assertEqual([s.key for s in self.axis.plan_for(self.c.chars[2]) or () if s.key], ["q", "e", "r"])
            self.handoff(2, "role.amplify_ready", 0)
            self.handoff(0, self.b.ROTATION_DONE, 1)

    def test_generic_matrix(self) -> None:
        for names in (
            ("Lily", "Nono"),
            ("Luruka", "Lily"),
            ("Lily", "Mitty"),
            ("Luruka", "Anais"),
            ("Lily",),
            ("Nono",),
            ("Terara",),
        ):
            with self.subTest(names=names):
                self.team(*names)
                for idx in range(1, len(names) + 1):
                    ally = self.s.behavior_for(self.c.chars[idx])
                    self.handoff(idx, ally.DONE_EVENT, (idx + 1) % len(self.c.chars))
                self.handoff(0, self.b.ROTATION_DONE, 1)
        self.team()
        self.assertFalse(any(r.switch for r in self.axis.get_axis_rules()))
        self.assertIs(self.axis.choose_opener(), self.b.char)

    def test_alternate_outputs(self) -> None:
        # 现有其他爆发均有互斥主轴，用职业基类模拟后续加入的普通爆发。
        from src.char.roles import RoleAssaultBehavior, RoleBurstBehavior

        for role in (RoleAssaultBehavior, RoleBurstBehavior):
            self.team("Lily", "Terara")
            self.axis.behaviors[2] = role(self.c.chars[2])
            self.s.reload_axis_rules()
            self.handoff(1, "role.amplify_ready", 0)
            self.handoff(0, self.b.ROTATION_DONE, 1)
            self.handoff(1, "role.amplify_ready", 2)
            self.handoff(2, "role.dps_done", 1)

    def test_revalidate_before_switch(self) -> None:
        self.team("Cathbelle", "LanXiangzi")
        self.emit(1, "chiyo.cl_cath_open_done")
        self.blocked.add(0)
        self.assertFalse(self.s.apply_pending_switch(self.c.chars[1]))
        self.assertEqual(self.axis._phase, "cathbelle_open")
        self.s.process_events()
        self.assertTrue(self.s.apply_pending_switch(self.c.chars[1]))
        self.assertEqual(self.axis._phase, "lanxiangzi_buff")

    def test_full_burst_queue(self) -> None:
        from src.char.base_char import SkillCastResult

        self.team("Cathbelle", "Luruka")
        self.axis._phase = "chiyo_burst"
        self.c.state.boss = BossState(present=True, broken=True)
        self.ready.return_value = True
        actions: list[str] = []

        def cast_once(key: str, *, settle: float) -> SkillCastResult:
            actions.append(key)
            return SkillCastResult.CONFIRMED

        self.enterContext(patch.object(self.b, "cast_skill_once", side_effect=cast_once))
        self.enterContext(patch.object(self.b.char, "wait_action", return_value=True))
        self.enterContext(patch.object(self.b, "dodge", side_effect=lambda: actions.append("dodge")))
        self.attack.side_effect = lambda *args, **kwargs: actions.append("a")
        for i in range(40):
            self.c.state.clock.now = i * 0.18
            hits = actions.count("a")
            remaining = max(0, 14 - hits) if "r" in actions else max(0, 6 - hits)
            self.s.update_snapshot(CHIYO_FIRE_SNAPSHOT_KEY, min(remaining, 6))
            self.s.step()
            if self.c.state.current_index != 0:
                break
        self.assertEqual(actions, ["q"] + ["a"] * 6 + ["dodge", "e", "r", "a", "dodge", "a", "dodge"] + ["a"] * 6)
        self.assertEqual(self.c.state.current_index, 1)
        self.assertEqual(self.axis._phase, "cathbelle_open")
        for event in (self.b.ROTATION_DONE, self.b.DONE_EVENT):
            self.assertIsNone(self.s.board.latest(event, now=self.c.state.clock.now))

    def test_recheck_break_window_and_reserve(self) -> None:
        self.team("Nono", "Starborn")
        self.ready.return_value = True
        self.c.state.boss = BossState(present=True)
        self.s.enqueue_actions(self.axis.plan_for(self.b.char) or ())
        self.s._pop_next_step(self.b.char)
        self.s.update_snapshot(CHIYO_FIRE_SNAPSHOT_KEY, 2)
        step = self.s._pop_next_step(self.b.char)
        assert step
        self.assertEqual(step.key, "e")
        self.broken()
        self.assertEqual(self.s.next_action_name(), "chiyo_broken_r")
        self.c.state.boss = BossState(present=True)
        step = self.s._pop_next_step(self.b.char)
        assert step
        self.assertEqual(step.kind, "hold")
        self.assertEqual(step.duration, 1.4)
        self.assertEqual(step.settle, 0.2)

    def test_dual_burst_cooldown(self) -> None:
        from src.char.roles import RoleBurstBehavior

        for blocked in (True, False):
            self.team("Lily", "Terara")
            self.axis.behaviors[2] = RoleBurstBehavior(self.c.chars[2])
            self.s.reload_axis_rules()
            self.c.state.current_index = 1
            if blocked:
                self.c.state.timers.set(("skill_cd", 0, "e"), 5)
            self.broken()
            self.assertTrue(self.s.apply_pending_switch(self.c.chars[1]))
            self.assertEqual(self.c.state.current_index, 2 if blocked else 0)

    def test_late_break_spends_before_skills(self) -> None:
        for phase in ("chiyo_burst", "chiyo_burst_partial"):
            for fire in (5, 6, 4, None):
                with self.subTest(phase=phase, fire=fire):
                    self.team("Cathbelle", "Luruka")
                    self.ready.return_value = True
                    self.axis._phase = phase
                    self.c.state.boss = BossState(present=True)
                    self.s.update_snapshot(CHIYO_FIRE_SNAPSHOT_KEY, fire)
                    self.s.enqueue_actions(self.axis.plan_for(self.b.char) or ())
                    q = self.s._pop_next_step(self.b.char)
                    assert q
                    self.assertEqual(q.key, "q")
                    first = self.s._pop_next_step(self.b.char)
                    assert first
                    self.assertEqual(first.name, "chiyo_open_a1" if fire in (5, 6) else "chiyo_e")

    def test_already_broken_without_new_event(self) -> None:
        for support, code in (("Luruka", "ck"), ("LanXiangzi", "cl"), ("Starborn", "cs")):
            for event, source in (
                ("cath_open", 1),
                ("cath_ult", 1),
                ("luruka" if code == "ck" else "lan" if code == "cl" else "starborn", 2),
            ):
                with self.subTest(event=event, code=code):
                    self.team("Cathbelle", support)
                    self.c.state.boss = BossState(present=True, broken=True)
                    self.handoff(source, f"chiyo.{code}_{event}_done", 0)
                    self.assertEqual(self.axis._phase, "chiyo_burst")

    def test_single_refill_cancel_requires_confirmed_e(self) -> None:
        from src.char.base_char import SkillCastResult

        self.team()
        self.ready.side_effect = lambda key, frame=None: key == "e"
        self.c.state.boss = BossState(present=True, broken=True)
        for result in (SkillCastResult.CONFIRMED, SkillCastResult.SENT, SkillCastResult.NOT_SENT):
            self.s.clear_actions()
            self.b.op_extend_burst(double_ghost_hand_on_break=False)
            self.s._pop_next_step(self.b.char)
            self.s._pop_next_step(self.b.char)
            skill = self.s._pop_next_step(self.b.char)
            assert skill
            with patch.object(self.b, "cast_skill_once", return_value=result):
                self.b.execute_step(skill)
            after = self.s._pop_next_step(self.b.char)
            assert after
            self.assertEqual(after.name, "chiyo_cancel_e" if result is SkillCastResult.CONFIRMED else "chiyo_refill_a1")

    def test_setup_order_window_and_consumption(self) -> None:
        for support, code in (("Luruka", "ck"), ("LanXiangzi", "cl"), ("Starborn", "cs")):
            w1, buff = f"chiyo.{code}_chiyo_w1_done", f"chiyo.{code}_buff_ready"
            for events, elapsed, full in (
                ((w1, buff), 11.9, True),
                ((w1,), 1, False),
                ((buff,), 1, False),
                ((buff, w1), 2, False),
                ((w1, buff), 12.1, False),
            ):
                with self.subTest(code=code, events=events, elapsed=elapsed):
                    self.team("Cathbelle", support)
                    self.c.state.current_index = 1
                    for event in events:
                        self.c.emit(event, _ttl=12.0)
                    self.s.process_events()
                    self.c.state.clock.now = elapsed
                    self.c.emit("role.break_done", source=self.c.chars[1])
                    done = f"chiyo.{code}_cath_break_done"
                    self.handoff(1, done, 0)
                    self.assertEqual(self.axis._phase, "chiyo_burst" if full else "chiyo_burst_partial")
                    for event in (w1, buff, "role.break_done"):
                        self.assertIsNone(self.s.board.latest(event, now=elapsed))
                    self.handoff(1, done, 0)
                    self.assertEqual(self.axis._phase, "chiyo_burst_partial")

    def test_setup_expires_while_switch_blocked(self) -> None:
        self.team("Cathbelle", "LanXiangzi")
        self.c.state.current_index = 1
        self.c.emit("chiyo.cl_chiyo_w1_done", _ttl=12.0)
        self.c.emit("chiyo.cl_buff_ready", _ttl=12.0)
        self.s.process_events()
        self.blocked.add(0)
        self.blocked.add(2)
        self.c.state.clock.now = 11.99
        self.emit(1, "chiyo.cl_cath_break_done")
        self.assertFalse(self.s.apply_pending_switch(self.c.chars[1]))
        self.blocked.clear()
        self.c.state.clock.now = 12.01
        self.s.process_events()
        self.assertTrue(self.s.apply_pending_switch(self.c.chars[1]))
        self.assertEqual(self.axis._phase, "chiyo_burst_partial")

    def test_break_clears_markers(self) -> None:
        for owner in (0, 1):
            self.team("Cathbelle", "Luruka")
            self.axis._phase = "chiyo_warmup_2"
            self.c.state.current_index = owner
            self.c.emit("chiyo.ck_buff_ready", _ttl=12.0)
            self.broken()
            if owner:
                self.assertTrue(self.s.apply_pending_switch(self.c.chars[owner]))
            self.assertEqual(self.axis._phase, "chiyo_burst")
            self.assertIsNone(self.s.board.latest("chiyo.ck_buff_ready", now=0))

    def test_generic_breaker_reserves_first_r_until_break(self) -> None:
        for broken in (False, True):
            self.team("Abby", "Luruka")
            self.ready.return_value = True
            self.c.state.boss = BossState(present=True, broken=broken)
            steps = self.axis.plan_for(self.b.char)
            assert steps and steps[1].condition
            self.assertEqual(steps[1].condition(self.c, self.b), broken)

    def test_ck_ult_q_before_r(self) -> None:
        self.team("Cathbelle", "Luruka")
        self.axis._phase = "cathbelle_ult"
        cath = self.s.behavior_for(self.c.chars[1])
        steps = self.axis.plan_for(cath.char)
        assert steps
        with patch.object(cath, "_r_casted_for_heavy", True):
            active = [step for step in steps if not step.condition or step.condition(self.c, cath)]
        self.assertEqual(
            [step.name for step in active[:4]],
            ["chiyo_ck_ult_q", "chiyo_cath_r", "chiyo_axe_land", "chiyo_cath_heavy3"],
        )
        self.assertEqual(active[2].duration, 0.35)
        self.assertEqual(active[3].params["heavy_kind"], 3)

    def test_broken_stays_resets_only_after_handoff_succeeds(self) -> None:
        self.team("Cathbelle", "Luruka")
        self.axis._phase = "chiyo_burst"
        self.b._broken_stays = 1
        self.c.state.boss = BossState(present=True, broken=True)
        self.blocked.add(1)
        self.blocked.add(2)
        self.emit(0, self.b.ROTATION_DONE)
        # 条件检查与被阻塞的复核不能清零 _broken_stays。
        self.assertFalse(self.s.apply_pending_switch(self.b.char))
        self.assertEqual(self.b._broken_stays, 1)
        # 交接真正成功后才重置续场计数。
        self.blocked.clear()
        self.emit(0, self.b.ROTATION_DONE)
        self.assertTrue(self.s.apply_pending_switch(self.b.char))
        self.assertEqual(self.c.state.current_index, 1)
        self.assertEqual(self.b._broken_stays, 0)

    def test_timeout_resets_broken_stays_only_on_confirmed_exit(self) -> None:
        self.team("Cathbelle", "Luruka")
        self.b._broken_stays = 1
        with patch.object(self.s, "_turn_timed_out", return_value=True):
            with patch.object(self.s, "choose_switch_target", return_value=None):
                self.s._expire_turn(self.b.char, self.b)
                self.assertEqual(self.b._broken_stays, 1)
            with patch.object(self.s, "choose_switch_target", return_value=self.c.chars[1]):
                self.s._expire_turn(self.b.char, self.b)
        self.assertEqual(self.c.state.current_index, 1)
        self.assertEqual(self.b._broken_stays, 0)

    def test_cathbelle_heavy_reservation_and_c1_poise(self) -> None:
        self.team("Cathbelle", "Luruka")
        self.c.state.current_index = 1
        self.c.meta["cathbelle_c1"] = True
        cath = self.s.behavior_for(self.c.chars[1])
        assert isinstance(cath, CathbelleBehavior)
        self.c.state.element_marks.update(dark=3, lightning=0)
        with patch.object(cath, "hold_attack", side_effect=[True, False, True]) as hold:
            cath.op_heavy_hold(heavy_kind=3)
            self.assertFalse(cath._has_poise_active())
            cath._e_casted_for_heavy = True
            cath.op_heavy_hold(consume_e_casted=True)
            self.assertFalse(cath._has_poise_active())
            cath.op_heavy_hold(consume_e_casted=True)
            self.assertTrue(cath._has_poise_active())
            self.assertFalse(cath._e_casted_for_heavy)
            cath.op_heavy_hold(heavy_kind=3)
            self.assertEqual(hold.call_count, 3)

    def test_cathbelle_pursuit_stacks_track_and_reset_on_break_recovery(self) -> None:
        self.team("Cathbelle", "LanXiangzi")
        self.c.state.current_index = 1
        cath = self.s.behavior_for(self.c.chars[1])
        assert isinstance(cath, CathbelleBehavior)
        self.c.state.element_marks.update(dark=5, lightning=1)
        with (
            patch.object(cath, "skill_ready", return_value=True),
            patch.object(cath, "cast_skill", return_value=True),
            patch.object(cath, "hold_attack", return_value=True),
        ):
            cath.op_heavy_hold(heavy_kind=2, preserve_dark=False)
            self.assertEqual(cath.pursuit_stacks(), 1)
            cath.op_cast_r_for_heavy()
            self.assertEqual(cath.pursuit_stacks(), 3)
            cath.op_heavy_hold(heavy_kind=3, preserve_dark=False)
            self.assertEqual(cath.pursuit_stacks(), 5)
            cath.op_heavy_hold(heavy_kind=3, preserve_dark=False)
            self.assertEqual(cath.pursuit_stacks(), 6)
        # 破防期间暂时丢失 HUD（BossState 默认值 present=False, broken=False）不得误判为恢复归零。
        self.c.state.boss = BossState(present=True, broken=True)
        self.s._sync_state()
        self.assertEqual(cath.pursuit_stacks(), 6)
        self.c.state.boss = BossState()
        self.s._sync_state()
        self.assertEqual(cath.pursuit_stacks(), 6)
        self.c.state.boss = BossState(present=True, broken=True)
        self.s._sync_state()
        self.assertEqual(cath.pursuit_stacks(), 6)
        # 确认首领在场且 broken=False 后才归零。
        self.c.state.boss = BossState(present=True, broken=False)
        self.s._sync_state()
        self.assertEqual(cath.pursuit_stacks(), 0)

    def test_cathbelle_heavy_records_pursuit_even_when_settle_frame_fails(self) -> None:
        self.team("Cathbelle", "LanXiangzi")
        self.c.state.current_index = 1
        cath = self.s.behavior_for(self.c.chars[1])
        assert isinstance(cath, CathbelleBehavior)
        self.c.state.element_marks.update(dark=4, lightning=1)
        with (
            patch.object(cath, "hold_attack", return_value=True),
            patch.object(cath.char, "wait_action", return_value=False),
        ):
            cath.op_heavy_hold(heavy_kind=3, preserve_dark=False)
        self.assertEqual(cath.pursuit_stacks(), 2)

    def test_early_break_switches_to_cathbelle_for_pursuit_r_when_stacks_low(self) -> None:
        self.team("Cathbelle", "LanXiangzi")
        self.c.state.current_index = 2
        self.axis._phase = "lanxiangzi_buff"
        cath = self.s.behavior_for(self.c.chars[1])
        assert isinstance(cath, CathbelleBehavior)
        self.c.slot_state(cath.char).burst_ready = True
        self.c.state.element_marks.update(dark=4, lightning=1)
        # 保留真实 skill_ready：后台角色不可依赖前台 HUD 读取，必须通过槽位缓存 burst_ready 触发切入。
        self.broken()
        self.assertTrue(self.s.apply_pending_switch(self.c.chars[2]))
        self.assertEqual(self.c.state.current_index, 1)
        self.assertEqual(self.axis._phase, "cathbelle_break_pursuit")
        steps = self.axis.plan_for(cath.char)
        assert steps
        self.assertEqual(steps[0].name, "chiyo_cath_break_r")
        self.handoff(1, "chiyo.cl_cath_break_pursuit_done", 0)
        self.assertEqual(self.axis._phase, "chiyo_burst")

    def test_early_break_skips_cathbelle_pursuit_when_stacks_sufficient(self) -> None:
        self.team("Cathbelle", "LanXiangzi")
        self.c.state.current_index = 2
        self.axis._phase = "lanxiangzi_buff"
        cath = self.s.behavior_for(self.c.chars[1])
        assert isinstance(cath, CathbelleBehavior)
        cath._record_pursuit(5)
        self.c.slot_state(cath.char).burst_ready = True
        self.c.state.element_marks.update(dark=4, lightning=1)
        self.broken()
        self.assertTrue(self.s.apply_pending_switch(self.c.chars[2]))
        self.assertEqual(self.c.state.current_index, 0)
        self.assertEqual(self.axis._phase, "chiyo_burst")

    def test_on_field_break_handoff_condition_does_not_call_frameless_skill_ready(self) -> None:
        self.team("Cathbelle", "LanXiangzi")
        self.c.state.current_index = 1
        cath = self.s.behavior_for(self.c.chars[1])
        fake_frame = object()
        self.c.state.element_marks.update(dark=4, lightning=1)

        def _strict_skill_ready(key: str, *, frame=None) -> bool:
            self.assertIs(frame, fake_frame, "破防交接条件不得调用无帧 skill_ready 触发取帧递归")
            return False

        with (
            patch.object(self.c.task, "frame", fake_frame, create=True),
            patch.object(cath, "skill_ready", side_effect=_strict_skill_ready),
        ):
            self.broken()
            self.assertTrue(self.s.apply_pending_switch(self.c.chars[1]))
        self.assertEqual(self.c.state.current_index, 0)

    def test_generic_abby_casts_r_on_break_before_chiyo(self) -> None:
        self.team("Abby", "Luruka")
        self.c.state.current_index = 2
        abby = self.s.behavior_for(self.c.chars[1])
        self.c.slot_state(abby.char).burst_ready = True
        self.broken()
        self.assertTrue(self.s.apply_pending_switch(self.c.chars[2]))
        self.assertEqual(self.c.state.current_index, 1)
        self.assertEqual(self.axis._phase, "abby_break_pursuit")
        steps = self.axis.plan_for(abby.char)
        assert steps
        self.assertEqual(steps[0].name, "chiyo_abby_break_r")
        self.handoff(1, "chiyo.abby_break_pursuit_done", 0)
        self.assertEqual(self.axis._phase, "chiyo_burst")

    def test_abby_starborn_two_consecutive_breaks_do_not_leak_pursuit_phase(self) -> None:
        self.team("Abby", "Starborn")
        self.c.state.current_index = 2  # Starborn on field
        abby = self.s.behavior_for(self.c.chars[1])
        self.c.slot_state(abby.char).burst_ready = True
        self.c.slot_state(self.c.chars[0]).burst_ready = True

        # 第一次破防：星临者在场，切入阿比执行追击短轴，实际执行 R 与收尾步后切回源千代
        self.broken()
        self.assertTrue(self.s.apply_pending_switch(self.c.chars[2]))
        self.assertEqual(self.c.state.current_index, 1)
        self.assertEqual(self.axis._phase, "abby_break_pursuit")
        steps = self.axis.plan_for(abby.char)
        assert steps
        self.assertEqual(steps[0].name, "chiyo_abby_break_r")
        casted: list[str] = []
        with (
            patch.object(abby, "skill_ready", return_value=True),
            patch.object(abby, "cast_skill", side_effect=lambda k: casted.append(k) or True),
        ):
            for step in steps:
                abby.execute_step(step)
        self.assertEqual(casted, ["r"])
        self.s.process_events()
        self.assertTrue(self.s.apply_pending_switch(self.c.chars[1]))
        self.assertEqual(self.c.state.current_index, 0)
        self.assertEqual(self.axis._phase, "chiyo_burst")

        # 首领恢复后第二次破防：阿比在场且 R 未就绪，不应残留 abby_break_pursuit 阻挡源千代接手
        self.c.state.boss = BossState(present=True, broken=False)
        self.s.process_events()
        self.c.state.current_index = 1
        self.c.slot_state(abby.char).burst_ready = False
        with patch.object(abby, "skill_ready", return_value=False):
            self.broken()
            self.assertTrue(self.s.apply_pending_switch(self.c.chars[1]))
        self.assertEqual(self.c.state.current_index, 0)
        self.assertEqual(self.axis._phase, "chiyo_burst")

    def test_cathbelle_warmup_break_completes_pursuit_handoff_without_warmup_conflict(self) -> None:
        for support in ("LanXiangzi", "Luruka", "Starborn"):
            for warmup_phase in ("chiyo_warmup_1", "chiyo_warmup_2"):
                with self.subTest(support=support, warmup_phase=warmup_phase):
                    self.team("Cathbelle", support)
                    self.c.state.current_index = 0
                    self.axis._phase = warmup_phase
                    cath = self.s.behavior_for(self.c.chars[1])
                    assert isinstance(cath, CathbelleBehavior)
                    self.c.slot_state(cath.char).burst_ready = True
                    self.c.state.element_marks.update(dark=4, lightning=0)

                    self.broken()
                    self.assertTrue(self.s.apply_pending_switch(self.c.chars[0]))
                    self.assertEqual(self.c.state.current_index, 1)
                    self.assertEqual(self.axis._phase, "cathbelle_break_pursuit")

    def test_break_pursuit_skips_r_when_boss_recovers_before_first_step(self) -> None:
        # 姬瑟贝露追击切入后首领已恢复架势：跳过追击 R 并正常交接
        self.team("Cathbelle", "LanXiangzi")
        self.c.state.current_index = 1
        self.axis._phase = "cathbelle_break_pursuit"
        cath = self.s.behavior_for(self.c.chars[1])
        self.c.state.boss = BossState(present=True, broken=False)
        steps = self.axis.plan_for(cath.char)
        assert steps
        with (
            patch.object(cath, "skill_ready", return_value=True),
            patch.object(cath, "cast_skill") as cast_mock,
        ):
            for step in steps:
                cath.execute_step(step)
        cast_mock.assert_not_called()

        # 阿比追击切入后首领已恢复架势：跳过追击 R 并正常交接
        self.team("Abby", "Luruka")
        self.c.state.current_index = 1
        self.axis._phase = "abby_break_pursuit"
        abby = self.s.behavior_for(self.c.chars[1])
        self.c.state.boss = BossState(present=True, broken=False)
        steps_abby = self.axis.plan_for(abby.char)
        assert steps_abby
        with (
            patch.object(abby, "skill_ready", return_value=True),
            patch.object(abby, "cast_skill") as cast_mock_abby,
        ):
            for step in steps_abby:
                abby.execute_step(step)
        cast_mock_abby.assert_not_called()

    def test_ruby_chiyo_xiaoyu_keep_flash_defense_unblocked_during_casts(self) -> None:
        from src.char.minamoto_chiyo import MinamotoChiyoBehavior
        from src.char.ruby import Ruby, RubyBehavior
        from src.char.tushan_xiaoyu import TushanXiaoyu, TushanXiaoyuBehavior
        from src.combat.combat_events import InterruptKind
        from tests.test_combat_framework import make_rotation_combat

        # 源千代起手 Q/E 不应屏蔽 FRAME_ACTION（保留闪光防御监控）
        self.team("Cathbelle", "LanXiangzi")
        self.c.state.current_index = 0
        chiyo = self.s.behavior_for(self.c.chars[0])
        assert isinstance(chiyo, MinamotoChiyoBehavior)
        masks_chiyo: list[bool] = []
        with (
            patch.object(chiyo, "skill_ready", return_value=True),
            patch.object(
                chiyo,
                "cast_skill_once",
                side_effect=lambda k, **_kw: (
                    masks_chiyo.append(self.c.is_interrupt_blocked(InterruptKind.FRAME_ACTION))
                    or SkillCastResult.CONFIRMED
                ),
            ),
        ):
            for step in chiyo._opening_skills(quick_swap=False, use_r=lambda c, b: False, use_e=lambda c, b: True):
                if step.name in ("chiyo_q", "chiyo_e"):
                    chiyo.execute_step(step)
        self.assertEqual(masks_chiyo, [False, False])

        # 红宝石换弹 E 不应屏蔽 FRAME_ACTION
        rc = make_rotation_combat(Ruby)
        self.assertTrue(rc.in_combat())
        rc.state.element_marks["fire"] = 1
        ruby = rc.require_char(Ruby)
        ruby_beh = ruby.behavior
        assert isinstance(ruby_beh, RubyBehavior)
        masks_ruby: list[bool] = []
        mag_e = next(
            s
            for s in ruby_beh._magazine_steps("ruby_mag", allow_heavy=False, prioritize_burst=False)
            if s.name == "ruby_mag_e"
        )
        with (
            patch.object(ruby_beh, "skill_ready", side_effect=lambda k, **_: k == "e"),
            patch.object(
                ruby_beh,
                "cast_skill_once",
                side_effect=lambda k, **_kw: (
                    masks_ruby.append(rc.is_interrupt_blocked(InterruptKind.FRAME_ACTION)) or SkillCastResult.CONFIRMED
                ),
            ),
        ):
            ruby_beh.execute_step(mag_e)
        self.assertEqual(masks_ruby, [False])

        # 涂山小玉充能中 R 不应屏蔽 FRAME_ACTION
        xc = make_rotation_combat(TushanXiaoyu)
        self.assertTrue(xc.in_combat())
        xiaoyu = xc.require_char(TushanXiaoyu)
        xiaoyu_beh = xiaoyu.behavior
        assert isinstance(xiaoyu_beh, TushanXiaoyuBehavior)
        masks_xiaoyu: list[bool] = []
        fake_frame = object()
        with (
            patch.object(xiaoyu_beh, "_step_frame", fake_frame),
            patch.object(xiaoyu_beh, "skill_ready", return_value=True),
            patch.object(
                xiaoyu_beh,
                "cast_skill",
                side_effect=lambda k: masks_xiaoyu.append(xc.is_interrupt_blocked(InterruptKind.FRAME_ACTION)) or True,
            ),
            patch.object(xiaoyu_beh, "prepend_actions"),
        ):
            xiaoyu_beh.op_xiaoyu_charge_tick(started=0.0, next_heavy=10.0, next_attack=10.0, next_burst=0.0)
        self.assertEqual(masks_xiaoyu, [False])
