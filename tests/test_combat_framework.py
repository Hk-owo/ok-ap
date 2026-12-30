from __future__ import annotations

import json
import sys
import unittest
from contextlib import nullcontext
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent
from types import MappingProxyType, SimpleNamespace
from unittest.mock import Mock, call, patch

from ok import TaskDisabledException, TriggerTask, WaitFailedException
from ok.task.TaskExecutor import TaskExecutor

from src.char.starborn import Starborn
from src.char.tushan_xiaoyu import TushanXiaoyu
from src.combat import (
    META,
    BaseChar,
    BaseScheduler,
    CharDeadException,
    CharFactory,
    Combat,
    CombatOutcome,
    CombatScene,
    CombatState,
    CombatTeamError,
    DefaultScheduler,
    NotInCombatException,
    PreemptBlockedError,
    SkillCastResult,
    SlotState,
    SwitchPriority,
    TeamManager,
    registry,
)
from src.combat.team_manager import TeamSlot
from src.core.base_game_task import BaseGameTask
from src.image.combat_hud import BossState
from src.image.element_marks import ELEMENTS
from src.image.xiaoyu_fan import FanReading


class CharacterPlan(DefaultScheduler):
    """工坊可复用默认调度循环，直接提交整段角色动作。"""

    use_character_actions = True


class GameTask(BaseGameTask):
    """实际任务基类搭配可控时钟和队伍 HUD。每次取帧都经过框架的 scene 失效边界。"""

    def __init__(self, *, with_scene=True):
        executor = SimpleNamespace(
            frame=object(), scene=CombatScene() if with_scene else None, debug=False, interaction=Mock()
        )
        executor.nullable_frame = lambda: None
        super().__init__(executor, SimpleNamespace(tr=str))
        self.now = 100.0
        self.hud = (True, 0, 3)
        self.battle_visible = True
        self.sent_keys = []
        self.events: list[tuple[str, str]] = []

    def active_time(self):
        return self.now

    def detect_in_combat(self):
        return self.battle_visible

    def next_frame(self):
        self.now += 0.05
        if self.scene is not None:
            self.scene.reset()
        return self.frame

    def sleep(self, timeout):
        self.now += timeout

    def send_key(self, key, down_time=0.02, interval=-1, after_sleep=0):
        self.sent_keys.append(key)
        if key in ("1", "2", "3"):
            self.hud = (True, int(key) - 1, self.hud[2])


def make_combat(task=None, *, meta=META):
    if task is None:
        task = GameTask()
    manager = TeamManager()
    manager.team_state = lambda frame: task.hud
    manager.observe = Mock(return_value=(TeamSlot(), TeamSlot(), TeamSlot(char_name="Starborn")))
    return Combat(task, meta, team_manager=manager)


def make_rotation_combat(char_cls):
    """测试单个角色的连招时，让两名队友沿用相同的首发和切人优先级。"""
    combat = make_combat()
    combat.team_manager.observe.return_value = (TeamSlot(char_name=char_cls.__name__), TeamSlot(), TeamSlot())
    combat.team_manager.factory.default_char_cls = char_cls
    return combat


class TestCombatState(unittest.TestCase):
    def test_boss_events_are_available_without_a_scheduler(self):
        combat = make_combat()
        normal = BossState(present=True)
        broken = BossState(present=True, broken=True)
        with patch("src.combat.combat_state.read_boss_state", side_effect=[normal, broken, broken, normal, broken]):
            self.assertTrue(combat.in_combat())
            self.assertIsNone(combat.scheduler)

            combat.update_state()
            (event,) = combat.state.events.drain()
            self.assertEqual((event.name, event.source_index), ("boss.broken", None))

            combat.task.hud = (False, -1, 0)
            combat.update_state()
            combat.task.hud = (True, 0, 3)
            combat.update_state()
            self.assertEqual(combat.state.events.drain(), [])

            combat.task.now += 1.1
            combat.update_state()
            combat.update_state()
            self.assertEqual([event.name for event in combat.state.events.drain()], ["boss.broken"])

    def test_burst_recovery_waits_for_enemy_hud_after_the_full_party_returns(self):
        task = GameTask()
        self.enterContext(patch.object(task, "detect_in_combat", None))
        combat = make_combat(task)
        with patch("src.combat.combat.battle_visible", side_effect=lambda frame: task.battle_visible):
            self.assertTrue(combat.in_combat())
            started = combat.state.started_at
            task.battle_visible = False
            # 演出中可能误读一个槽位。完整队伍也可能比首领血条先淡入。
            for now, hud in [(100.2, (False, -1, 0)), (102.0, (True, 0, 1)), (103.0, (True, 0, 3))]:
                task.now, task.hud = now, hud
                task.next_frame()
                self.assertTrue(combat.in_combat())
            task.now = 103.6
            task.battle_visible = True
            task.next_frame()
            self.assertTrue(combat.in_combat())
            self.assertEqual(combat.state.started_at, started)

            # 下一次演出击败了目标，界面恢复后应正常脱战。
            task.battle_visible = False
            task.hud = (False, -1, 0)
            task.next_frame()
            self.assertTrue(combat.in_combat())
            task.hud = (True, 0, 3)
            task.now = 107.0
            task.next_frame()
            self.assertTrue(combat.in_combat())
            task.now += 1.5
            task.next_frame()
            self.assertFalse(combat.in_combat())

    def test_flickering_party_without_any_enemy_signal_still_times_out(self):
        task = GameTask()
        self.enterContext(patch.object(task, "detect_in_combat", None))
        combat = make_combat(task)
        with patch("src.combat.combat.battle_visible", side_effect=lambda frame: task.battle_visible):
            self.assertTrue(combat.in_combat())
            task.battle_visible = False
            for now, visible in [
                (100.1, False),
                (103.0, True),
                (103.1, False),
                (104.0, True),
                (104.5, True),
                (106.0, False),
            ]:
                task.now = now
                task.hud = (True, 0, 3) if visible else (False, -1, 0)
                task.next_frame()
                self.assertEqual(combat.in_combat(), now < 104.5)

    def test_acquire_target_middle_clicks_then_reads_the_turned_camera(self):
        task = Mock()
        combat = make_combat(task)
        self.assertIs(combat.acquire_target(), task.next_frame.return_value)
        self.assertEqual(
            task.method_calls,
            [call.middle_click(name="acquire target", down_time=0.05, after_sleep=0.20), call.next_frame()],
        )

    def test_auto_lock_retries_on_combat_frames_then_stops_even_if_star_flickers(self):
        class Scheduler(DefaultScheduler):
            def run(self):
                for _frame in self.combat.frames():
                    if self.combat.task.active_time() >= 102:
                        return

        for delayed in (False, True):
            with self.subTest(delayed=delayed):
                combat = make_combat(meta={"scheduler": Scheduler, "chars": (None, None, None)})
                combat._auto_lock_by_default = True
                presses = []
                task = combat.task

                def middle_click(**kwargs):
                    presses.append(task.active_time())

                def visible(frame, delayed=delayed):
                    return (
                        100.35 <= task.active_time() < 100.50
                        if delayed
                        else len(presses) == 3 and task.active_time() < 101.4
                    )

                task.middle_click = middle_click
                with patch("src.combat.combat.has_kibo_target_lock", side_effect=visible):
                    self.assertTrue(combat.combat_once())
                self.assertEqual(len(presses), 1 if delayed else 3)

    def test_shared_hud_gaps_and_new_fights(self):
        combat = make_combat()
        empty = dict.fromkeys(ELEMENTS, 0)
        marks = empty | {"ice": 5, "dark": 2}
        with (
            patch("src.combat.combat_state.read_element_marks", return_value=marks),
            patch("src.combat.combat_state.read_boss_state", return_value=BossState(can_break_shield=True)),
        ):
            self.assertTrue(combat.in_combat())
            ally = combat.chars[2]
            self.assertEqual(ally.state.element_marks, marks)
            self.assertTrue(ally.state.boss.can_break_shield)
            combat.task.hud = (False, -1, 0)
            self.assertIsNone(combat.update_state())
            self.assertEqual(ally.state.element_marks, marks)
            self.assertEqual(ally.state.boss, BossState())
        combat.combat_end()
        self.assertEqual(ally.state.element_marks, empty)
        combat.task.hud = (True, 1, 3)
        self.assertTrue(combat.in_combat())
        self.assertEqual(combat.state.element_marks, empty)
        self.assertEqual(combat.state.boss, BossState())

    def test_shield_prompt_preempts_a_character_mid_action_and_retries(self):
        class Attacker(BaseChar):
            def do_perform(self):
                assert isinstance(self.task, GameTask)
                for _ in self.action_frames(3):
                    if "e" not in self.task.sent_keys:
                        self.task.send_key("e")
                    else:
                        self.task.send_key("q")
                        self.task.battle_visible = False
                        self.check_combat()

        combat = make_combat(meta=META | {"scheduler": CharacterPlan})
        task = combat.task
        combat.team_manager.factory.default_char_cls = Attacker
        presses = []

        def key(key):
            presses.append((key, task.now))
            task.sent_keys.append(key)

        def boss(frame):
            visible = presses and presses[0][1] < task.now < presses[0][1] + 0.85
            return BossState(can_break_shield=bool(visible))

        task.send_key = key
        with patch("src.combat.combat_state.read_boss_state", side_effect=boss):
            self.assertTrue(combat.combat_once())
        self.assertEqual(task.sent_keys, ["e", "f", "f", "q"])
        self.assertGreaterEqual(presses[2][1] - presses[1][1], 0.35)
        self.assertIsNone(combat.frame_action)

    def test_one_frame_glare_does_not_remove_neighboring_marks_or_delay_a_prompt(self):
        state = CombatState()
        marks = dict.fromkeys(ELEMENTS, 0) | {"water": 2, "wood": 3}
        glare = marks | {"wood": 2}
        prompt = BossState(can_break_shield=True)
        with (
            patch("src.combat.combat_state.read_element_marks", side_effect=[marks, glare, marks, glare, glare]),
            patch("src.combat.combat_state.read_boss_state", side_effect=[BossState(), prompt] + [BossState()] * 3),
        ):
            state.read_hud(None)
            state.read_hud(None)
            self.assertEqual(state.element_marks, marks)
            self.assertEqual(state.boss, prompt)
            for expected in (marks, marks, glare):
                state.read_hud(None)
                self.assertEqual(state.element_marks, expected)

    def test_shield_prompt_during_a_switch_is_consumed_before_the_next_action(self):
        class SwitchingScheduler(DefaultScheduler):
            def step(self, frame=None):
                self.combat.switch_to(self.combat.chars[1], lambda char: char.task.send_key("q"))
                assert isinstance(self.combat.task, GameTask)
                self.combat.task.battle_visible = False

        combat = make_combat(meta=META | {"scheduler": SwitchingScheduler})

        def boss(frame):
            return BossState(can_break_shield=combat.task.sent_keys == ["2"])

        with patch("src.combat.combat_state.read_boss_state", side_effect=boss):
            self.assertTrue(combat.combat_once())
        self.assertEqual(combat.task.sent_keys, ["2", "f", "q"])

    def test_all_characters_see_perform_and_confirmed_switch_at_the_same_time(self):
        combat = make_combat()
        state = combat.state
        observations = []

        class RecordingChar(BaseChar):
            def do_perform(self):
                observations.append(self.combat.chars[2].state.slots[self.index].last_perform)

        combat.team_manager.factory.default_char_cls = RecordingChar
        self.assertTrue(combat.in_combat())
        first, second, third = combat.chars
        self.assertTrue(all(char.state is state and char.task is combat.task for char in combat.chars))
        first.perform()
        self.assertEqual(observations, [100.0])
        self.assertEqual(first.last_perform, 100.0)
        self.assertEqual(state.slots[0].last_switch_in_time, 100.0)
        self.assertEqual(state.slots[1], SlotState())

        combat.task.now += 2.5
        combat.task.hud = (True, 1, 3)
        self.assertIs(combat.update_state(), second)
        self.assertEqual([c.is_current_char for c in combat.chars], [False, True, False])
        self.assertEqual(third.state.slots[0].last_switch_time, 102.5)
        self.assertEqual(first.state.slots[1].last_switch_in_time, 102.5)
        self.assertEqual(first.last_switch_time, second.last_switch_in_time)
        combat.task.now += 1
        combat.update_state()
        self.assertEqual(state.slots[1].last_switch_in_time, 102.5)

        for invalid in ((False, -1, 0), (True, 0, 1), (True, -1, 3)):
            combat.task.hud = invalid
            self.assertIsNone(combat.update_state())
            self.assertIs(combat.get_current_char(), second)
        combat.combat_end()
        self.assertIs(third.state, state)
        self.assertIsNone(state.current_index)
        self.assertEqual(state.slots, (SlotState(),) * 3)
        self.assertFalse(any(c.is_current_char for c in combat.chars))

    def test_sleep_suppression_restores_nested_state_even_on_error(self):
        combat = make_combat()
        combat.load_chars()
        char = combat.chars[0]
        for previous in (False, True):
            for check_combat in (False, True):
                with self.subTest(previous=previous, check_combat=check_combat):
                    combat.state.skip_combat_check = previous

                    def interrupt(seconds, expected=previous or not check_combat):
                        self.assertEqual(combat.state.skip_combat_check, expected)
                        raise TaskDisabledException()

                    combat.task.sleep = interrupt
                    with self.assertRaises(TaskDisabledException):
                        char.sleep(0.1, check_combat=check_combat)
                    self.assertEqual(combat.state.skip_combat_check, previous)
                    self.assertEqual(combat.task.sleep_check_interval, -1)

        flags = []

        def nested_sleep(seconds):
            flags.append(combat.state.skip_combat_check)
            if seconds == 1.0:
                combat.sleep(0.1)
                flags.append(combat.state.skip_combat_check)

        combat.task.sleep = nested_sleep
        combat.state.skip_combat_check = False
        combat.sleep(1.0, check_combat=False)
        self.assertEqual(flags, [True, True, True])
        self.assertFalse(combat.state.skip_combat_check)

    def test_freeze_and_scene_cache_are_isolated_even_with_the_same_host(self):
        task = GameTask()
        first = make_combat(task)
        second = make_combat(task)
        for combat in (first, second):
            combat.detect_in_combat = Mock(return_value=True)
            self.assertTrue(combat.in_combat())
            self.assertTrue(combat.in_combat())
            combat.detect_in_combat.assert_called_once_with()
        first.reset_combat_state()
        self.assertTrue(second.in_combat())
        task.next_frame()
        self.assertTrue(second.in_combat())
        self.assertEqual(second.detect_in_combat.call_count, 2)

        start = task.active_time()
        task.now += 1
        freeze_start = task.active_time()
        task.now += 2
        second.chars[0].add_freeze_duration(freeze_start, freeze_time=0.1)
        self.assertAlmostEqual(second.chars[2].time_elapsed_accounting_for_freeze(start), 1.1)
        self.assertEqual(second.time_elapsed_accounting_for_freeze(-1.0), 10000.0)
        self.assertEqual(first.state.freeze_durations, [])
        self.assertIsNot(first.state, second.state)
        self.assertIsNone(first.scheduler)
        self.assertIsNone(second.scheduler)

        no_scene = make_combat(GameTask(with_scene=False))
        no_scene.detect_in_combat = Mock(return_value=True)
        self.assertTrue(no_scene.in_combat())
        self.assertTrue(no_scene.in_combat())
        self.assertEqual(no_scene.detect_in_combat.call_count, 2)

    def test_combat_check_hooks_and_end_conditions(self):
        combat = make_combat()
        self.assertTrue(combat.in_combat())
        current = combat.get_current_char()
        current.skip_combat_check = lambda: True
        combat.task.battle_visible = False
        combat.task.next_frame()
        self.assertTrue(combat.in_combat())

        current.skip_combat_check = lambda: False
        combat.task.battle_visible = True
        combat.combat_end_condition = lambda: True
        combat.task.next_frame()
        self.assertFalse(combat.in_combat())
        self.assertEqual(combat.state.end_reason, "end condition reached")
        combat.combat_end_condition = None
        self.assertTrue(combat.in_combat())
        combat.on_combat_check = lambda: False
        combat.task.next_frame()
        self.assertFalse(combat.in_combat())
        self.assertEqual(combat.state.end_reason, "on_combat_check failed")

    def test_explicit_detector_can_replace_host_detection(self):
        task = GameTask()
        detector = Mock(return_value=False)
        combat = Combat(task, META, detect_in_combat=detector)
        self.assertFalse(combat.in_combat())
        detector.assert_called_once_with()

    def test_battle_detector_waits_for_enemy_hud_after_team_hud_returns(self):
        combat = make_combat()
        combat._detector = None
        task = combat.task
        started = task.now
        with patch("src.combat.combat.battle_visible", return_value=True) as visible:
            self.assertTrue(combat.in_combat())
            visible.return_value = False
            task.now = started + 2.0
            task.hud = (False, -1, 0)
            self.assertTrue(combat.detect_in_combat())
            task.now = started + 4.0
            task.hud = (True, 0, 3)
            self.assertTrue(combat.detect_in_combat())

            # 队伍栏闪烁不会继续延长这次宽限。
            task.now = started + 5.0
            task.hud = (False, -1, 0)
            self.assertTrue(combat.detect_in_combat())
            task.now = started + 5.6
            task.hud = (True, 0, 3)
            self.assertFalse(combat.detect_in_combat())

    def test_battle_detector_keeps_active_boss_fight_when_only_bar_outline_is_visible(self):
        combat = make_combat()
        combat._detector = None
        with (
            patch("src.combat.combat.battle_visible", return_value=False) as enemy_hud,
            patch("src.combat.combat.read_boss_state", return_value=BossState(present=True)) as boss_hud,
        ):
            self.assertFalse(combat.detect_in_combat())
            boss_hud.assert_not_called()
            enemy_hud.return_value = True
            self.assertTrue(combat.in_combat())
            enemy_hud.return_value = False
            combat.task.now += 7.0
            self.assertTrue(combat.detect_in_combat())
            boss_hud.return_value = BossState()
            combat.task.now += 2.0
            self.assertFalse(combat.detect_in_combat())

    def test_exit_and_death_checks(self):
        combat = make_combat()
        self.assertTrue(combat.in_combat())
        combat.task.battle_visible = False
        combat.state.skip_combat_check = True
        combat.task.next_frame()
        combat.check_combat()
        combat.sleep_check()
        combat.state.skip_combat_check = False
        with self.assertRaises(NotInCombatException):
            combat.sleep_check()
        self.assertFalse(combat.state.active)

        combat.task.battle_visible = True
        self.assertTrue(combat.in_combat())
        combat.is_char_dead = lambda: True
        combat.task.battle_visible = False
        combat.task.next_frame()
        with self.assertRaises(CharDeadException):
            combat.check_combat()
        self.assertFalse(combat.state.active)

    def test_host_owns_reentrancy_flag_and_disabled_propagates(self):
        combat = make_combat()
        for previous in (False, True):
            with self.subTest(previous=previous):
                combat.task.in_sleep_check = previous

                def disabled():
                    self.assertTrue(combat.task.in_sleep_check)
                    raise TaskDisabledException()

                combat.detect_in_combat = disabled
                with self.assertRaises(TaskDisabledException):
                    combat.in_combat()
                self.assertEqual(combat.task.in_sleep_check, previous)

    def test_all_default_team_interrupts_before_dispatch_and_can_retry_after_binding(self):
        factory = Mock(side_effect=DefaultScheduler)
        combat = make_combat(meta=META | {"scheduler": factory})
        combat.team_manager.observe.return_value = (TeamSlot(),) * 3
        with self.assertRaisesRegex(CombatTeamError, "默认.*任务已停止.*角色管理"):
            combat.combat_once(raise_if_not_found=False)
        factory.assert_not_called()
        self.assertEqual(combat.task.sent_keys, [])
        self.assertFalse(combat.state.active)
        self.assertIs(combat.last_result.outcome, CombatOutcome.INTERRUPTED)

        combat.team_manager.observe.return_value = (TeamSlot(), TeamSlot(char_name="Starborn"), TeamSlot())
        with patch.object(DefaultScheduler, "run") as run:
            self.assertTrue(combat.combat_once())
        run.assert_called_once()

    def test_load_chars_dynamic_size_reuse_and_identity_reporting(self):
        combat = make_combat()
        combat.task.info_set = Mock()
        combat.task.hud = (True, 1, 2)
        self.assertTrue(combat.load_chars())
        first, second = combat.chars
        self.assertIs(combat.get_current_char(), second)
        self.assertIs(combat.has_char(BaseChar), first)
        self.assertTrue(combat.load_chars())
        self.assertIs(combat.chars[0], first)
        reported = [c.args for c in combat.task.info_set.call_args_list if c.args[0] == "Chars"]
        self.assertEqual(reported, [("Chars", "默认, 默认")])

        for invalid in ((False, -1, 2), (True, 5, 2), (True, 0, 4)):
            combat.task.hud = invalid
            self.assertFalse(combat.load_chars())
            self.assertIs(combat.get_current_char(), second)
        combat.task.hud = (True, 0, 1)
        self.assertTrue(combat.load_chars())
        self.assertEqual(len(combat.state.slots), 1)
        self.assertFalse(second.is_current_char)
        self.assertIs(combat.get_current_char(), first)
        with self.assertRaises(ValueError):
            second.perform()


class TestCombatRotations(unittest.TestCase):
    def test_skill_observation_and_single_cast_with_remaining_charges(self):
        combat = make_combat()
        self.assertTrue(combat.in_combat())
        char = combat.get_current_char()
        task = combat.task
        frame = object()
        with patch("src.char.base_char.skill_ready", return_value=True) as read:
            now = task.now
            self.assertTrue(char.skill_ready("e", frame=frame))
            read.assert_called_once_with(frame, "e")
            self.assertEqual(task.now, now)
            self.assertIs(char.cast_skill_once("e"), SkillCastResult.SENT)
            self.assertEqual(task.sent_keys, ["e"])
            task.hud = (False, -1, 0)
            self.assertFalse(char.skill_ready("e", frame=frame))
            self.assertIs(char.cast_skill_once("e"), SkillCastResult.NOT_SENT)
            self.assertEqual(task.sent_keys, ["e"])
        task.hud = (True, 0, 3)
        with patch("src.char.base_char.skill_ready", side_effect=lambda f, key: key not in task.sent_keys):
            self.assertIs(char.cast_skill_once("q"), SkillCastResult.CONFIRMED)
            self.assertIs(char.cast_skill_once("q"), SkillCastResult.NOT_SENT)
            self.assertEqual(task.sent_keys, ["e", "q"])

    def test_skill_and_normal_attack_retry_refused_inputs_on_new_actor_frames(self):
        combat = make_combat()
        self.assertTrue(combat.in_combat())
        actor = combat.get_current_char()
        task = combat.task
        task.send_key = Mock(side_effect=[False, False, True])
        with patch.object(actor, "skill_ready", side_effect=lambda *a, **kw: task.send_key.call_count < 3):
            self.assertIs(actor.cast_skill_once("e"), SkillCastResult.CONFIRMED)
        self.assertEqual(task.send_key.call_count, 3)
        task.click = Mock(side_effect=[False, True])
        self.assertTrue(actor.normal_attack(interval=0))
        self.assertEqual(task.click.call_count, 2)

    def test_casts_use_the_character_readiness_rule_and_preserve_the_actor_guard(self):
        combat = make_combat()
        self.assertTrue(combat.in_combat())
        char, off_field, _ = combat.chars

        def ready(key, *, frame):
            return key == "e" and key not in combat.task.sent_keys

        with patch.object(char, "skill_ready", side_effect=ready):
            self.assertFalse(char.cast_skill("r"))
            self.assertTrue(char.cast_skill("e"))
            self.assertFalse(char.cast_skill_once("e"))
            combat.task.sent_keys.clear()
            self.assertIs(char.cast_skill_once("e"), SkillCastResult.CONFIRMED)
        with patch.object(off_field, "skill_ready", return_value=True) as read:
            self.assertFalse(off_field.cast_skill_once("e"))
            read.assert_not_called()
        self.assertEqual(combat.task.sent_keys, ["e"])
        self.assertTrue(SkillCastResult.SENT)

    def test_movement_and_guard_only_send_for_the_observed_actor(self):
        combat = make_combat()
        self.assertTrue(combat.in_combat())
        actor, other, _ = combat.chars
        task = combat.task
        task.send_key = Mock()
        task.click = Mock()
        for char, expected in ((other, False), (actor, True)):
            self.assertEqual([char.dodge(), char.jump(), char.block()], [expected] * 3)
        self.assertEqual(task.send_key.call_args_list, [call("lshift", down_time=0.08), call("space", down_time=0.08)])
        task.click.assert_called_once_with(key="right", down_time=0.08)

    def test_refused_guard_and_hold_retry_only_on_the_active_actor(self):
        combat = make_combat()
        self.assertTrue(combat.in_combat())
        actor = combat.get_current_char()
        task = combat.task
        task.send_key = Mock(side_effect=[False, True, False, True])
        task.click = Mock(side_effect=[False, False, True])
        self.assertTrue(actor.dodge())
        self.assertTrue(actor.jump())
        self.assertTrue(actor.block())
        self.assertEqual(task.send_key.call_count, 4)
        self.assertEqual(task.click.call_count, 3)
        device = task.executor.interaction
        device.mouse_down.side_effect = [False, True]
        device.mouse_up.side_effect = [True, False, True]
        self.assertTrue(actor.hold_attack(0.25))
        self.assertEqual(device.mouse_down.call_count, 2)
        self.assertEqual(device.mouse_up.call_count, 3)

    def test_hold_releases_on_the_first_valid_frame_with_audio(self):
        combat = make_combat()
        self.assertTrue(combat.in_combat())
        actor = combat.get_current_char()
        device = combat.task.executor.interaction

        def release_when(pressed_at):
            self.assertEqual(pressed_at, 345.0)
            device.mouse_down.assert_called_once_with(key="left")
            device.mouse_up.assert_not_called()
            return True

        def clock_after_input():
            device.mouse_down.assert_called_once_with(key="left")
            return 345.0

        before = combat.task.active_time()
        with patch("src.char.base_char.perf_counter", side_effect=clock_after_input):
            self.assertTrue(actor.hold_attack(1.4, release_when=release_when))
        self.assertLess(combat.task.active_time() - before, 0.2)
        device.mouse_up.assert_called_once_with(key="left")

    def test_hold_releases_original_input_on_interruption(self):
        for interruption in ("switch", "reconnect", "disabled", "combat_end"):
            with self.subTest(interruption=interruption):
                combat = make_combat()
                self.assertTrue(combat.in_combat())
                char = combat.get_current_char()
                task = combat.task
                original = task.executor.interaction

                def interrupt(key, interruption=interruption, task=task):
                    if interruption == "disabled":
                        task.next_frame = Mock(side_effect=TaskDisabledException)
                    elif interruption == "combat_end":
                        task.battle_visible = False
                    elif interruption == "switch":
                        task.hud = (True, 1, 3)
                    else:
                        task.executor.interaction = Mock()

                original.mouse_down.side_effect = interrupt
                if interruption == "disabled":
                    with self.assertRaises(TaskDisabledException):
                        char.hold_attack(1.4)
                elif interruption == "combat_end":
                    with self.assertRaises(NotInCombatException):
                        char.hold_attack(1.4)
                else:
                    self.assertFalse(char.hold_attack(1.4))
                original.mouse_up.assert_called_once_with(key="left")
                if interruption == "reconnect":
                    task.executor.interaction.mouse_up.assert_not_called()

    def test_allies_acted_uses_completed_turns_and_optional_filter(self):
        combat = make_combat()
        self.assertTrue(combat.in_combat())
        a, b, c = combat.chars
        self.assertFalse(combat.allies_acted_since(a, -10))
        combat.record_perform(b)
        self.assertFalse(combat.allies_acted_since(a, 5, predicate=lambda ally: ally is b))
        combat.slot_state(b).last_perform_end = 6
        self.assertTrue(combat.allies_acted_since(a, 5, predicate=lambda ally: ally is b))
        self.assertFalse(combat.allies_acted_since(a, 6, predicate=lambda ally: ally is b))
        self.assertFalse(combat.allies_acted_since(a, 5))
        combat.slot_state(c).last_perform_end = 7
        self.assertTrue(combat.allies_acted_since(a, 5))
        self.assertTrue(combat.allies_acted_since(a, 10, predicate=lambda ally: False))

    def test_base_char_retries_blocked_r_then_casts_e_q(self):
        combat = make_combat()
        self.assertTrue(combat.in_combat())
        task = combat.task

        def ready(frame, key):
            return task.sent_keys.count(key) < (2 if key == "r" else 1)

        with patch("src.char.base_char.skill_ready", side_effect=ready):
            combat.chars[0].perform()
        self.assertEqual(task.sent_keys, ["r", "r", "e", "q"])

    def test_unavailable_skills_and_external_switch_interrupt_the_rotation(self):
        combat = make_combat()
        self.assertTrue(combat.in_combat())
        task = combat.task

        def handle_key(key):
            task.sent_keys.append(key)
            task.hud = (True, 2, 3)

        task.send_key = handle_key
        with patch("src.char.base_char.skill_ready", side_effect=lambda frame, key: key != "r"):
            combat.chars[0].perform()
        self.assertEqual(task.sent_keys, ["e"])
        self.assertLess(combat.chars[0].last_perform_end, 0)

    def test_xiaoyu_charges_through_missing_and_partial_fan_until_a_full_bond(self):
        combat = make_rotation_combat(TushanXiaoyu)
        self.assertTrue(combat.in_combat())
        task = combat.task
        start = task.now
        attacks = []
        task.click = lambda down_time: attacks.append((task.now - start, down_time))
        held_at = []
        task.executor.interaction.mouse_down.side_effect = lambda **kw: held_at.append(task.now)
        task.executor.interaction.mouse_up.side_effect = lambda **kw: attacks.append(
            (held_at[-1] - start, round(task.now - held_at[-1], 2))
        )

        def fan(frame):
            elapsed = task.now - start
            if elapsed < 6 or 21 < elapsed < 22:
                return None
            if elapsed < 19:
                return FanReading(60, True)  # 宽亮扇面仍在蓄能。
            if elapsed < 29:
                return FanReading(60 - 6 * (elapsed - 19), True)
            return FanReading(60, False)

        with (
            patch("src.char.base_char.skill_ready", return_value=False),
            patch("src.image.xiaoyu_fan.read_xiaoyu_fan", side_effect=fan),
        ):
            combat.chars[0].perform()
        self.assertEqual(task.sent_keys, [])
        self.assertGreaterEqual(task.now - start, 29)
        self.assertLess(task.now - start, 30)
        early = {duration for when, duration in attacks if when < 18}
        self.assertIn(0.045, early)
        self.assertTrue(any(0.65 <= duration <= 0.75 for duration in early))
        self.assertEqual({duration for when, duration in attacks if 20 < when < 29}, {0.045})
        self.assertGreater(attacks[-1][0], 28.6)

    def test_xiaoyu_waits_for_burst_effect_after_hud_returns(self):
        combat = make_rotation_combat(TushanXiaoyu)
        self.assertTrue(combat.in_combat())
        task = combat.task
        start = task.now
        attacks = []
        task.click = lambda **kwargs: attacks.append(task.now - start)

        def after_burst(frame):
            elapsed = task.now - start
            if elapsed < 4.3 or elapsed > 7:
                return FanReading(60, False)
            return FanReading(60 if elapsed < 5.5 else 24, True)

        with (
            patch.object(TushanXiaoyu, "cast_rotation", return_value=True),
            patch("src.image.xiaoyu_fan.read_xiaoyu_fan", side_effect=after_burst),
        ):
            combat.chars[0].perform()
        self.assertLess(attacks[0], 1)
        self.assertGreater(attacks[-1], 7)
        self.assertEqual(task.sent_keys, [])

    def test_xiaoyu_can_trigger_bond_with_newly_charged_burst_and_finish_under_occlusion(self):
        combat = make_rotation_combat(TushanXiaoyu)
        self.assertTrue(combat.in_combat())
        task = combat.task
        start = task.now
        task.click = Mock()

        def ready(frame, key):
            return key == "r" and task.now - start > 5 and "r" not in task.sent_keys

        def obscured(frame):
            return FanReading(42, True) if 7 < task.now - start < 8 else None

        with (
            patch("src.char.base_char.skill_ready", side_effect=ready),
            patch("src.image.xiaoyu_fan.read_xiaoyu_fan", side_effect=obscured),
        ):
            combat.chars[0].perform()
        self.assertEqual(task.sent_keys, ["r"])
        self.assertGreater(task.click.call_count, 30)
        self.assertGreaterEqual(task.now - start, 17)

    def test_unfinished_charge_stops_on_external_switch_or_combat_end(self):
        for end_battle in (False, True):
            with self.subTest(end_battle=end_battle):
                combat = make_rotation_combat(TushanXiaoyu)
                self.assertTrue(combat.in_combat())
                task = combat.task

                def interrupt(**kwargs):
                    if end_battle:
                        task.battle_visible = False
                    else:
                        task.hud = (True, 2, 3)

                task.click = Mock(side_effect=interrupt)
                with (
                    patch("src.char.base_char.skill_ready", return_value=False),
                    patch("src.image.xiaoyu_fan.read_xiaoyu_fan", return_value=None),
                ):
                    if end_battle:
                        with self.assertRaises(NotInCombatException):
                            combat.chars[0].perform()
                    else:
                        combat.chars[0].perform()
                task.click.assert_called_once()
                self.assertEqual(task.sent_keys, [])
                self.assertLess(combat.chars[0].last_perform_end, 0)


class TestCharFactory(unittest.TestCase):
    def test_create_by_stable_name_reuses_only_same_combat_and_slot(self):
        factory = CharFactory()
        spec = factory.get_spec("Starborn")
        assert spec is not None
        self.assertIs(spec.cls, Starborn)
        self.assertEqual(spec.display_msgid, "星临者")
        combat = make_combat()
        char = factory.create(combat, 0, spec.canonical_name, 0.94)
        self.assertIsInstance(char, Starborn)
        self.assertEqual(char.char_name, "Starborn")
        self.assertIs(factory.create(combat, 0, "Starborn", 0.92, char), char)
        self.assertEqual(char.confidence, 0.92)
        self.assertIsNone(factory.get_spec("星临者"))
        self.assertIsNot(factory.create(make_combat(combat.task), 0, "Starborn", 0.95, char), char)
        self.assertIsNot(factory.create(combat, 1, "Starborn", 0.95, char), char)
        for name in (None, "BaseChar", "unknown", "MissingChar"):
            with self.subTest(name=name):
                unknown = factory.create(combat, 0, name, 0.99, char)
                self.assertIs(type(unknown), BaseChar)
                self.assertEqual((unknown.char_name, unknown.confidence), ("BaseChar", 0.0))

    def test_invalid_register(self):
        factory = CharFactory()
        for name, cls in (
            ("", Starborn),
            ((), Starborn),
            ("OtherName", Starborn),
            ("Starborn", BaseChar),
            ("BaseChar", BaseChar),
        ):
            with self.subTest(name=name, cls=cls), self.assertRaises(ValueError):
                # ty: ignore[invalid-argument-type]  刻意传入非法非字符串名测试 ValueError
                factory.register(name, cls)

    def test_display_msgid_reads_own_class_display_name(self):
        factory = CharFactory()
        self.assertEqual(len(factory.characters), 23)
        self.assertEqual(factory.display_msgid(None), "默认")
        self.assertEqual(factory.display_msgid("BaseChar"), "默认")
        self.assertEqual(factory.display_msgid("Abby"), "阿比")
        self.assertEqual(factory.display_msgid("TushanXiaoyu"), "涂山小玉")
        self.assertEqual(factory.display_msgid("MissingChar"), "MissingChar")
        for spec in factory.characters:
            self.assertEqual(spec.display_msgid, spec.cls.display_name)
            self.assertNotEqual(spec.display_msgid, spec.canonical_name)

        class UnnamedBaseSub(BaseChar):
            pass

        class UnnamedStarbornSub(Starborn):
            pass

        with patch("src.combat.char_factory._char_classes", return_value=(UnnamedBaseSub, UnnamedStarbornSub)):
            custom = CharFactory()
        self.assertEqual(custom.display_msgid("UnnamedBaseSub"), "UnnamedBaseSub")
        self.assertEqual(custom.display_msgid("UnnamedStarbornSub"), "UnnamedStarbornSub")

    def test_char_equality_and_priority_ordering(self):
        combat = make_combat()
        self.assertEqual(BaseChar(combat, 0), BaseChar(combat, 0))
        self.assertNotEqual(BaseChar(combat, 0), BaseChar(combat, 1))
        self.assertNotEqual(BaseChar(combat, 0), Starborn(combat, 0))
        self.assertTrue(
            SwitchPriority.NO < SwitchPriority.LOW < SwitchPriority.NORMAL < SwitchPriority.HIGH < SwitchPriority.MUST
        )


class TestMetadataDictionary(unittest.TestCase):
    def test_scheduler_class_requires_a_run_implementation(self):
        class StepOnlyScheduler(BaseScheduler):
            def step(self, frame=None):
                pass

        combat = make_combat()
        for scheduler in (BaseScheduler, StepOnlyScheduler):
            with self.subTest(scheduler=scheduler):
                with self.assertRaises(TypeError):
                    scheduler(combat)
                with self.assertRaisesRegex(TypeError, "concrete BaseScheduler"):
                    make_combat(meta=META | {"scheduler": scheduler})

    def test_delegating_to_the_abstract_run_reports_how_to_get_the_default_loop(self):
        class OldScheduler(BaseScheduler):
            def run(self):
                super().run()

        combat = make_combat(meta=META | {"scheduler": OldScheduler})
        with self.assertRaisesRegex(NotImplementedError, "DefaultScheduler"):
            combat.combat_once()

    def test_retired_event_plan_is_ignored_without_accepting_other_reserved_keys(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(registry, "COMBAT_DIR", directory))
        selection = directory / "selected.json"
        obsolete = "builtin:event_scheduler"
        for keys, expected in (
            ([obsolete], ()),
            (["first", obsolete, "second", "FIRST"], ("first", "second")),
            (["first", obsolete], ("first",)),
        ):
            selection.write_text(json.dumps({"plans": keys}), encoding="utf8")
            self.assertEqual(registry.selected_plans(), expected)
        selection.write_text(json.dumps({"plans": ["builtin:invalid"]}), encoding="utf8")
        with self.assertRaises(ValueError):
            registry.selected_plans()

    def test_selected_plans_are_loaded_in_priority_order_and_skip_remaining(self):
        directory = Path(self.enterContext(TemporaryDirectory())) / "combat"
        self.enterContext(patch.object(registry, "COMBAT_DIR", directory))
        self.assertEqual(registry.plan_labels(), {"": META["name"]})
        self.assertEqual(registry.selected_plans(), ())
        with registry.load_plan("") as meta:
            self.assertIs(meta, META)
        self.assertFalse(directory.exists())

        def write_plan(key: str, char_import: str, char_expr: str, *, extra: str = "") -> Path:
            folder = directory / key
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "helper.py").write_text(f"tag = {key!r}", encoding="utf-8")
            (folder / "meta.py").write_text(
                dedent(f"""\
                from pathlib import Path
                from src.combat import BaseScheduler
                {char_import}
                Path(__file__).with_suffix(".ran").write_text("ran", encoding="utf-8")
                class Rotation(BaseScheduler):
                    def run(self):
                        from .helper import tag
                        self.combat.task.events.append((tag, __name__))
                META = {{"name": {key!r}, "scheduler": Rotation, "chars": ({char_expr}, None, None){extra}}}
            """),
                encoding="utf-8",
            )
            return folder

        first_dir = write_plan("first", "from src.char.starborn import Starborn", "Starborn")
        second_dir = write_plan("second", "from src.char.tushan_xiaoyu import TushanXiaoyu", "TushanXiaoyu")
        spy_dir = write_plan("spy", "from src.char.abby import Abby", "Abby")

        task = GameTask()
        task.events = []
        combat = Combat(task, team_manager=TeamManager())
        combat.team_manager.team_state = lambda frame: task.hud
        combat.team_manager.observe = Mock(
            return_value=(TeamSlot(char_name="Starborn"), TeamSlot(char_name="TushanXiaoyu"), TeamSlot())
        )

        # First plan matches -> second and spy must not even be imported.
        registry.select_plans(["first", "second", "spy"])
        self.assertTrue(combat.combat_once())
        self.assertEqual(combat.plan_key, "first")
        self.assertEqual([tag for tag, _ in task.events], ["first"])
        self.assertTrue((first_dir / "meta.ran").exists())
        self.assertFalse((second_dir / "meta.ran").exists())
        self.assertFalse((spy_dir / "meta.ran").exists())
        for _, package in task.events:
            self.assertNotIn(package, sys.modules)
            self.assertNotIn(package + ".helper", sys.modules)

        # Swap priority -> second matches first and first is not executed.
        for folder in (first_dir, second_dir, spy_dir):
            (folder / "meta.ran").unlink(missing_ok=True)
        task.events.clear()
        registry.select_plans(["second", "first", "spy"])
        self.assertTrue(combat.combat_once())
        self.assertEqual(combat.plan_key, "second")
        self.assertEqual([tag for tag, _ in task.events], ["second"])
        self.assertTrue((second_dir / "meta.ran").exists())
        self.assertFalse((first_dir / "meta.ran").exists())
        self.assertFalse((spy_dir / "meta.ran").exists())

        # Team only matches second -> first is loaded, rejected, cleaned up, second wins, spy skipped.
        for folder in (first_dir, second_dir, spy_dir):
            (folder / "meta.ran").unlink(missing_ok=True)
        task.events.clear()
        combat.team_manager.observe = Mock(return_value=(TeamSlot(char_name="TushanXiaoyu"), TeamSlot(), TeamSlot()))
        registry.select_plans(["first", "second", "spy"])
        self.assertTrue(combat.combat_once())
        self.assertEqual(combat.plan_key, "second")
        self.assertEqual([tag for tag, _ in task.events], ["second"])
        self.assertTrue((first_dir / "meta.ran").exists())
        self.assertTrue((second_dir / "meta.ran").exists())
        self.assertFalse((spy_dir / "meta.ran").exists())

        # Deleting a listed plan fails loudly when reached during entry.
        (second_dir / "meta.py").unlink()
        task.battle_visible = False
        self.assertFalse(combat.combat_once(raise_if_not_found=False))
        task.battle_visible = True
        with self.assertRaisesRegex(CombatTeamError, "meta.py"):
            combat.combat_once()
        assert combat.last_result is not None
        self.assertEqual(combat.last_result.outcome, CombatOutcome.INTERRUPTED)

    def test_selected_plan_with_mismatched_team_uses_default_scheduler(self):
        combat = make_combat(meta=None)
        observe = combat.team_manager.observe = Mock(return_value=(TeamSlot(char_name="TushanXiaoyu"), TeamSlot()))
        combat.task.hud = (True, 0, 2)
        factory = Mock(return_value=None)
        match = Mock(return_value=False)
        selected = {"scheduler": factory, "chars": (Starborn, None, None), "matches_team": match}
        with (
            patch("src.combat.combat.selected_plans", return_value=("only",)),
            patch("src.combat.combat.load_plan", side_effect=lambda _: nullcontext(selected)),
        ):
            self.assertTrue(combat.load_chars())
            match.assert_not_called()
            self.assertEqual(combat.plan_key, "")
            self.assertIs(type(combat._create_scheduler()), DefaultScheduler)

            selected["chars"] = (TushanXiaoyu, None, None)
            self.assertTrue(combat.load_chars())
            match.assert_called_once_with(("TushanXiaoyu", "BaseChar"))
            self.assertEqual(combat.plan_key, "")
            scheduler = combat._create_scheduler()

        self.assertEqual(observe.call_count, 2)
        factory.assert_not_called()
        self.assertIs(type(scheduler), DefaultScheduler)

    def test_matches_team_false_continues_to_next_priority_plan(self):
        combat = make_combat(meta=None)
        combat.team_manager.observe = Mock(return_value=(TeamSlot(char_name="TushanXiaoyu"), TeamSlot()))
        combat.task.hud = (True, 0, 2)
        first_match = Mock(return_value=False)
        second_match = Mock(return_value=True)
        spy_factory = Mock(side_effect=DefaultScheduler)

        class SecondScheduler(DefaultScheduler):
            pass

        plans = {
            "missing_char": {"scheduler": spy_factory, "chars": (Starborn, None, None), "matches_team": first_match},
            "rejected_match": {
                "scheduler": spy_factory,
                "chars": (TushanXiaoyu, None, None),
                "matches_team": first_match,
            },
            "winner": {"scheduler": SecondScheduler, "chars": (TushanXiaoyu, None, None), "matches_team": second_match},
            "unreached": {"scheduler": spy_factory, "chars": (None, None, None)},
        }
        loaded: list[str] = []

        def fake_load(key: str):
            loaded.append(key)
            return nullcontext(plans[key])

        with (
            patch("src.combat.combat.selected_plans", return_value=tuple(plans)),
            patch("src.combat.combat.load_plan", side_effect=fake_load),
        ):
            self.assertTrue(combat.load_chars())
            scheduler = combat._create_scheduler()

        self.assertEqual(loaded, ["missing_char", "rejected_match", "winner"])
        first_match.assert_called_once_with(("TushanXiaoyu", "BaseChar"))
        second_match.assert_called_once_with(("TushanXiaoyu", "BaseChar"))
        self.assertEqual(combat.plan_key, "winner")
        self.assertIs(type(scheduler), SecondScheduler)
        spy_factory.assert_not_called()

    def test_registry_priority_list_validation_and_legacy_compatibility(self):
        directory = Path(self.enterContext(TemporaryDirectory())) / "combat"
        self.enterContext(patch.object(registry, "COMBAT_DIR", directory))
        self.assertEqual(registry.selected_plans(), ())

        selection = directory / "selected.json"
        directory.mkdir(parents=True)
        for legacy_value, expected in (("", ()), ("default", ()), ("alpha", ("alpha",))):
            selection.write_text(json.dumps({"plan": legacy_value}), encoding="utf-8")
            self.assertEqual(registry.selected_plans(), expected)

        # A real folder named "default" is still preserved.
        (directory / "default").mkdir()
        selection.write_text(json.dumps({"plan": "default"}), encoding="utf-8")
        self.assertEqual(registry.selected_plans(), ("default",))

        # Validation rejects duplicates (case-insensitive), empty strings, traversal, and missing files.
        (directory / "Alpha").mkdir()
        (directory / "Alpha" / "meta.py").write_text("META = {}\n", encoding="utf-8")
        (directory / "beta").mkdir()
        (directory / "beta" / "meta.py").write_text("META = {}\n", encoding="utf-8")
        for invalid in ([""], ["../escape"], ["Alpha", "alpha"]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                registry.select_plans(invalid)
        with self.assertRaises(FileNotFoundError):
            registry.select_plans(["missing"])

        self.assertEqual(registry.select_plans(["Alpha", "beta"]), ("Alpha", "beta"))
        self.assertEqual(json.loads(selection.read_text(encoding="utf-8")), {"plans": ["Alpha", "beta"]})
        self.assertTrue(registry.remove_selected_plan("alpha"))
        self.assertEqual(registry.selected_plans(), ("beta",))
        self.assertFalse(registry.remove_selected_plan("nonexistent"))

        # Deduplicate legacy/manual edits when reading while keeping first occurrence.
        selection.write_text(json.dumps({"plans": ["beta", "Alpha", "BETA"]}), encoding="utf-8")
        self.assertEqual(registry.selected_plans(), ("beta", "Alpha"))

    def test_fallback_to_default_plan_rejects_all_default_effective_team(self):
        class CustomA(BaseChar):
            pass

        class CustomB(BaseChar):
            pass

        combat = make_combat(meta=None)
        combat.team_manager._read_slots = Mock(return_value=(TeamSlot(char_name="CustomA"), TeamSlot(), TeamSlot()))
        combat.team_manager.observe = Mock(return_value=(TeamSlot(), TeamSlot(), TeamSlot()))
        combat.task.hud = (True, 0, 3)
        selected = {"scheduler": DefaultScheduler, "chars": (CustomA, CustomB, None)}
        with (
            patch("src.combat.combat.selected_plans", return_value=("custom",)),
            patch("src.combat.combat.load_plan", side_effect=lambda _: nullcontext(selected)),
            self.assertRaises(CombatTeamError),
        ):
            combat.load_chars()

    def test_explicit_plan_mismatch_raises_combat_team_error(self):
        meta = {"scheduler": DefaultScheduler, "chars": (None, None, None), "matches_team": lambda _names: False}
        combat = make_combat(meta=meta)
        with self.assertRaises(CombatTeamError):
            combat.load_chars()

    def test_explicit_metadata_validates_its_declarations(self):
        task = GameTask()
        self.assertEqual(META, {"name": "默认战斗方案", "scheduler": DefaultScheduler, "chars": (None, None, None)})
        for invalid in ((), DefaultScheduler, MappingProxyType(META)):
            with self.subTest(meta=invalid), self.assertRaisesRegex(TypeError, "dictionary"):
                # ty: ignore[invalid-argument-type]  刻意传入非法非字典 meta 测试 TypeError
                Combat(task, meta=invalid)
        for key in ("scheduler", "chars"):
            incomplete = META.copy()
            del incomplete[key]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                Combat(task, incomplete)
        with self.assertRaisesRegex(TypeError, "chars"):
            Combat(task, META | {"chars": None})
        for entries in ((), (Starborn, None), (None,) * 4):
            with self.subTest(entries=entries), self.assertRaisesRegex(ValueError, "exactly 3"):
                Combat(task, META | {"chars": entries})
        with self.assertRaisesRegex(TypeError, "BaseChar"):
            Combat(task, META | {"chars": (object, None, None)})
        with self.assertRaisesRegex(ValueError, "None"):
            Combat(task, META | {"chars": (BaseChar, None, None)})
        for invalid in (None, object):
            with self.subTest(scheduler=invalid), self.assertRaisesRegex(TypeError, "BaseScheduler"):
                Combat(task, META | {"scheduler": invalid})
        with self.assertRaisesRegex(TypeError, "Combat argument"):
            Combat(task, META | {"scheduler": lambda: None})

        class BurstStarborn(Starborn):
            pass

        class SupportStarborn(Starborn):
            pass

        scheduler_factory = Mock(side_effect=DefaultScheduler)
        task.detect_in_combat = Mock()
        for pair in ((Starborn, Starborn), (Starborn, BurstStarborn), (BurstStarborn, SupportStarborn)):
            with self.subTest(pair=pair), self.assertRaisesRegex(ValueError, "Duplicate.*Starborn"):
                Combat(task, {"scheduler": scheduler_factory, "chars": (*pair, None)})
        scheduler_factory.assert_not_called()
        task.detect_in_combat.assert_not_called()

    def test_scheduler_receives_shallow_copy_with_custom_metadata(self):
        options = {"skill": "e"}

        def factory(combat: Combat):
            self.assertIs(combat.meta["options"], options)
            return DefaultScheduler(combat)

        entries = [None, None, None]
        meta: registry.CombatMeta = {"scheduler": factory, "chars": entries, "options": options}
        combat = Combat(GameTask(), meta)
        self.assertIs(meta["chars"], entries)
        del meta["options"]
        self.assertIsInstance(combat._create_scheduler(), DefaultScheduler)
        self.assertIs(Combat(GameTask(), combat.meta).meta["options"], options)

    def test_chars_accepts_indexed_sequences_without_iter(self):
        class Slots:
            def __getitem__(self, index: int):
                return (Starborn, None, None)[index]

        meta: registry.CombatMeta = {"scheduler": DefaultScheduler, "chars": Slots()}
        combat = Combat(GameTask(), meta)
        self.assertEqual(combat.meta["chars"], (Starborn, None, None))
        self.assertEqual(combat.char_overrides, {"Starborn": Starborn})

    def test_same_meta_creates_independent_schedulers_and_wildcards_use_builtin_classes(self):
        runs = []

        class Scheduler(BaseScheduler):
            def __init__(self, combat, skill):
                super().__init__(combat)
                self.skill = skill

            def run(self):
                runs.append(self)

        entries = [None, None, None]
        factory = Mock(side_effect=lambda combat: Scheduler(combat, "e"))
        meta = {"scheduler": factory, "chars": entries}
        first, second = make_combat(meta=meta), make_combat(meta=meta)
        factory.assert_not_called()
        self.assertIs(meta["chars"], entries)
        entries[0] = Starborn
        meta["scheduler"] = DefaultScheduler
        self.assertEqual(first.meta["chars"], (None, None, None))
        third = make_combat(meta=meta)
        self.assertIs(third.meta["scheduler"], DefaultScheduler)
        self.assertEqual(third.char_overrides, {"Starborn": Starborn})
        first.team_manager.observe = Mock(return_value=(TeamSlot(), TeamSlot(char_name="Starborn"), TeamSlot()))
        self.assertTrue(first.combat_once())
        self.assertTrue(second.combat_once())
        self.assertEqual(factory.call_args_list, [call(first), call(second)])
        self.assertIsNot(runs[0], runs[1])
        self.assertEqual([(s.combat, s.skill) for s in runs], [(first, "e"), (second, "e")])
        self.assertEqual([type(char) for char in first.chars], [BaseChar, Starborn, BaseChar])
        with self.assertRaisesRegex(CombatTeamError, "ambiguous.*BaseChar"):
            first.require_char(BaseChar)

    def test_custom_scheduler_finds_roles_and_switches_in_all_six_hud_orders(self):
        class Support(Starborn):
            pass

        class Healer(BaseChar):
            pass

        class BurstStarborn(Starborn):
            pass

        class FastSupport(Support):
            pass

        class ComboScheduler(BaseScheduler):
            def __init__(self, combat):
                super().__init__(combat)
                self.starborn = combat.require_char(BurstStarborn)
                self.support = combat.require_char("Support")

            def run(self):
                self.combat.switch_to(self.starborn)
                self.combat.task.send_key("e")
                self.combat.switch_to(self.support)

        meta = {"scheduler": ComboScheduler, "chars": (FastSupport, None, BurstStarborn)}
        with patch("src.combat.char_factory._char_classes", return_value=(Starborn, Support, Healer)):
            combat = make_combat(meta=meta)
        for order in permutations(("Starborn", "Support", "Healer")):
            with self.subTest(order=order):
                combat.team_manager.observe = Mock(
                    return_value=tuple(TeamSlot(char_name=name, similarity=0.93) for name in order)
                )
                combat.task.hud = (True, order.index("Healer"), 3)
                combat.task.sent_keys.clear()
                with patch.object(BaseChar, "perform", side_effect=AssertionError("unexpected perform")):
                    self.assertTrue(combat.combat_once())
                self.assertEqual([char.char_name for char in combat.chars], list(order))
                self.assertIs(combat.require_char(Starborn), combat.require_char(BurstStarborn))
                for cls, name in ((BurstStarborn, "Starborn"), (FastSupport, "Support"), (Healer, "Healer")):
                    char = combat.require_char(name)
                    self.assertIs(type(char), cls)
                    self.assertEqual((char.index, char.confidence), (order.index(name), 0.93))
                self.assertEqual(
                    combat.task.sent_keys,
                    [
                        str(order.index("Starborn") + 1),
                        "e",
                        str(order.index("Support") + 1),
                    ],
                )

    def test_missing_or_ambiguous_roles_error_before_dispatch_and_can_retry(self):
        factory = Mock(side_effect=DefaultScheduler)
        combat = make_combat(meta={"scheduler": factory, "chars": (None, Starborn, None)})
        named = TeamSlot(char_name="Starborn")
        portrait = TeamSlot(template_id="26c91f8d-6b06-48bb-8740-ea7873dc117c")
        for slots, message in (
            ((TeamSlot(char_name="TushanXiaoyu"), TeamSlot(), TeamSlot()), "missing.*Starborn"),
            ((named, TeamSlot(), named), "Duplicate.*Starborn"),
            ((portrait, named, portrait), "Duplicate.*26c91f8d"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(CombatTeamError, message):
                combat.team_manager.observe = Mock(return_value=slots)
                combat.combat_once(raise_if_not_found=False)
        factory.assert_not_called()
        self.assertEqual(combat.task.sent_keys, [])
        self.assertEqual(combat.chars, [])
        self.assertFalse(combat.state.active)

        combat.task.hud = (True, 1, 2)
        combat.team_manager.observe = Mock(return_value=(TeamSlot(), named, TeamSlot()))
        with patch.object(DefaultScheduler, "run", autospec=True) as run:
            self.assertTrue(combat.combat_once())
        factory.assert_called_once_with(combat)
        run.assert_called_once()
        self.assertIs(run.call_args.args[0].combat, combat)
        self.assertEqual(combat.require_char(Starborn).index, 1)


class TestWorkshopActions(unittest.TestCase):
    def test_mixed_team_resumes_builtin_steps_but_keeps_custom_perform(self):
        from src.combat.default_scheduler.actions import act_custom, act_normal

        calls = []

        class Combo(Starborn):
            def perform(self):
                self.combat.on_flash_defense_sent("red")
                self.combat.check_combat()
                calls.append("custom")

        combat = make_combat(meta=META | {"chars": (Combo, None, None)})
        combat.team_manager.observe.return_value = (
            TeamSlot(char_name="TushanXiaoyu"),
            TeamSlot(),
            TeamSlot(char_name="Starborn"),
        )
        self.assertTrue(combat.in_combat())
        scheduler = combat._scheduler = DefaultScheduler(combat)
        scheduler.choose_opener = lambda current: current
        scheduler.choose_switch_target = Mock(return_value=None)
        combat.flash_monitor = Mock()
        char = combat.chars[0]

        def interrupted(c, b):
            calls.append("start")
            b.prepend_actions((act_normal(2),))
            c.on_flash_defense_sent("red")
            c.check_combat()
            self.fail("expected red flash to interrupt the step")

        with (
            patch.object(char.behavior, "plan_actions", return_value=(act_custom(interrupted), act_normal(3))) as plan,
            patch.object(char, "normal_attack", side_effect=lambda n, **_: calls.append(n) or True),
        ):
            scheduler.step()
        plan.assert_called_once()
        self.assertEqual(calls, ["start", 2, 3])
        self.assertGreaterEqual(char.last_perform_end, 0)
        self.assertIsNone(combat._flash_preempt)
        self.assertFalse(char.behavior._step_preempt)
        combat.task.hud = (True, 2, 3)
        combat.update_state()
        scheduler.step()
        self.assertEqual(calls, ["start", 2, 3, "custom"])

    def test_workshop_parry_inserts_counter_before_tail_without_replanning(self):
        from src.char.abby import Abby
        from src.combat.default_scheduler.actions import act_custom, act_normal

        combat = make_rotation_combat(Abby)
        self.assertTrue(combat.in_combat())
        scheduler = combat._scheduler = CharacterPlan(combat)
        scheduler.choose_switch_target = Mock(return_value=None)
        combat.flash_monitor = Mock()
        char = combat.chars[0]
        calls = []

        def interrupted(c, _b):
            calls.append("start")
            c.emit("keep.one")
            c.on_flash_defense_sent("yellow")
            c.emit("combat.flash_yellow", source=char)
            c.emit("combat.flash_yellow", source=c.chars[1])
            c.emit("keep.two")
            c.check_combat()
            self.fail("expected parry to interrupt the step")

        def counter(**_):
            calls.append("counter")
            combat.on_flash_defense_sent("red")
            combat.check_combat()
            calls.append("protected")

        with (
            patch.object(char.behavior, "plan_actions", return_value=(act_custom(interrupted), act_normal())) as plan,
            patch.object(char.behavior, "op_parry_heavy3_hold", side_effect=counter),
            patch.object(char, "normal_attack", side_effect=lambda *a, **kw: calls.append("tail") or True),
        ):
            scheduler.step()
        plan.assert_called_once()
        self.assertEqual(calls, ["start", "counter", "protected", "tail"])
        scheduler.choose_switch_target.assert_called_once_with(char)
        self.assertEqual(
            [(e.name, e.source_index) for e in combat.state.events.drain()],
            [("keep.one", None), ("combat.flash_yellow", 1), ("keep.two", None)],
        )

    def test_workshop_parry_between_steps_is_consumed_once(self):
        from src.char.abby import Abby
        from src.combat.default_scheduler.actions import act_normal

        combat = make_rotation_combat(Abby)
        self.assertTrue(combat.in_combat())
        scheduler = combat._scheduler = CharacterPlan(combat)
        scheduler.choose_switch_target = Mock(return_value=None)
        combat.flash_monitor = Mock()
        char = combat.chars[0]
        calls = []
        frames = char.action_frames

        def between_steps(timeout):
            for i, frame in enumerate(frames(timeout)):
                if i == 1:
                    self.assertIsNone(combat._flash_preempt)
                    combat.on_flash_defense_sent("yellow")
                    combat.emit("combat.flash_yellow", source=char)
                yield frame

        with (
            patch.object(char, "action_frames", side_effect=between_steps),
            patch.object(char.behavior, "plan_actions", return_value=(act_normal(1), act_normal(2))),
            patch.object(char.behavior, "op_parry_heavy3_hold", side_effect=lambda: calls.append("counter")),
            patch.object(char, "normal_attack", side_effect=lambda n, **_: calls.append(n) or True),
        ):
            scheduler.step()
        self.assertEqual(calls, [1, "counter", 2])

    def test_workshop_interruption_at_return_rechecks_owner_and_timeout(self):
        from src.combat.default_scheduler.actions import act_custom, act_normal

        for reason in ("switch", "timeout", "last"):
            with self.subTest(reason=reason):
                combat = make_rotation_combat(Starborn)
                self.assertTrue(combat.in_combat())
                scheduler = combat._scheduler = CharacterPlan(combat)
                scheduler.choose_switch_target = Mock(return_value=None)
                combat.flash_monitor = Mock()
                char = combat.chars[0]

                def interrupt(c, b):
                    c.on_flash_defense_sent("red")
                    if reason == "switch":
                        c.task.hud = (True, 1, 3)
                    elif reason == "timeout":
                        c.task.now += b.MAX_FIELD_DURATION + 1

                steps = (act_custom(interrupt),) + (() if reason == "last" else (act_normal(),))
                with (
                    patch.object(char.behavior, "plan_actions", return_value=steps),
                    patch.object(char, "normal_attack") as attack,
                ):
                    scheduler.step()
                attack.assert_not_called()
                self.assertLess(char.last_perform_end, 0)
                self.assertIsNone(char.behavior._rotation)
                self.assertIsNone(combat._flash_preempt)

    def test_builtin_and_workshop_share_plan_and_keep_followups_local(self):
        from src.combat.default_scheduler.actions import act_custom, act_normal

        combat = make_rotation_combat(Starborn)
        self.assertTrue(combat.in_combat())
        char = combat.chars[0]
        behavior = char.behavior
        self.assertIs(DefaultScheduler(combat).behavior_for(char), behavior)
        scheduler = CharacterPlan(combat)
        combat._scheduler = scheduler

        def extend(_combat, b):
            b.prepend_actions((act_normal(2),))

        with (
            patch.object(behavior, "plan_actions", return_value=(act_custom(extend), act_normal(3))) as plan,
            patch.object(char, "normal_attack", return_value=True) as attack,
            patch.object(scheduler, "choose_switch_target", return_value=None),
        ):
            scheduler.step()
        plan.assert_called_once()
        self.assertEqual([c.args[0] for c in attack.call_args_list], [2, 3])
        self.assertFalse(scheduler.next_action_name())
        self.assertGreaterEqual(char.last_perform_end, 0)

    def test_all_builtin_characters_bind_behavior_in_their_own_module_or_role(self):
        for spec in CharFactory().characters:
            with self.subTest(name=spec.canonical_name):
                behavior = spec.cls.behavior_cls
                self.assertIsNotNone(behavior)
                assert behavior is not None
                self.assertIn(behavior.__module__, (spec.cls.__module__, "src.char.roles"))

    def test_break_only_override_uses_character_actions_with_explicit_meta(self):
        class BreakPlan(DefaultScheduler):
            def try_break_shield(self):
                return False

        combat = make_combat(meta=META | {"scheduler": BreakPlan})
        self.assertTrue(combat.in_combat())
        scheduler = combat._create_scheduler()
        current = combat.chars[0]
        combat.emit("workshop.keep")
        with patch.object(current, "perform") as perform, patch.object(combat, "frames", return_value=[object()]):
            scheduler.run()
        perform.assert_called_once()
        self.assertIn("workshop.keep", [event.name for event in combat.state.events.drain()])

    def test_workshop_priority_discounts_remaining_switch_cooldown(self):
        combat = make_combat()
        self.assertTrue(combat.in_combat())
        current, high, ready = combat.chars
        choose = CharacterPlan(combat).choose_switch_target
        high.get_switch_priority = lambda current_char: SwitchPriority.NORMAL + 12
        ready.get_switch_priority = lambda current_char: SwitchPriority.NORMAL
        combat.slot_state(high).last_switch_time = combat.task.now - 0.5
        self.assertIs(choose(current), ready)
        combat.task.now += 0.4
        self.assertTrue(combat.on_switch_cooldown(high))
        self.assertIs(choose(current), high)

    def test_default_unknown_char_uses_only_native_skills(self):
        combat = make_combat()
        self.assertTrue(combat.in_combat())
        scheduler = combat._create_scheduler()
        assert isinstance(scheduler, DefaultScheduler)
        scheduler._opening = False
        current, second, third = combat.chars
        with (
            patch.object(BaseChar, "perform", side_effect=AssertionError("legacy perform")),
            patch.object(BaseChar, "do_perform", side_effect=AssertionError("legacy rotation")),
            patch.object(BaseChar, "get_switch_priority", side_effect=AssertionError("legacy priority")),
            patch.object(current, "cast_skill", side_effect=[False, True, False]) as cast,
            patch.object(scheduler.behavior_for(third), "can_execute_role_turn", return_value=False),
        ):
            for key in "req":
                scheduler.step()
                self.assertEqual(cast.call_args, call(key))
            self.assertEqual(cast.call_count, 3)
            self.assertIs(combat.get_current_char(), second)

    def test_plan_import_and_inner_scheduler_preserve_character_and_events(self):
        directory = Path(self.enterContext(TemporaryDirectory())) / "combat"
        self.enterContext(patch.object(registry, "COMBAT_DIR", directory))
        folder = directory / "dual"
        folder.mkdir(parents=True)
        (folder / "meta.py").write_text(
            'from .rotation import Dual\nMETA = {"scheduler": Dual, "chars": (None, None, None)}',
            encoding="utf8",
        )
        (folder / "rotation.py").write_text(
            dedent("""
            from src.combat import BaseScheduler
            from src.combat.default_scheduler import DefaultScheduler
            from src.char.tushan_xiaoyu import TushanXiaoyu

            class Custom(TushanXiaoyu):
                def do_perform(self):
                    self.task.events.append(("combo", self.char_name))
                    self.task.battle_visible = False

            class Inner(DefaultScheduler):
                def choose_opener(self, current):
                    return current
                def choose_switch_target(self, current):
                    return None

            class Dual(BaseScheduler):
                def __init__(self, combat):
                    super().__init__(combat)
                    combat.chars[0] = Custom(combat, 0, "TushanXiaoyu")
                    self.inner = Inner(combat)
                def run(self):
                    self.combat.emit("plan.start")
                    self.inner.run()
        """),
            encoding="utf8",
        )
        registry.select_plans(["dual"])
        combat = make_combat(meta=None)
        combat.team_manager.observe.return_value = tuple(
            TeamSlot(char_name=name) for name in ("TushanXiaoyu", "Maple", "Starborn")
        )
        with (
            patch(
                "src.combat.default_scheduler.scheduler.resolve_behaviors", side_effect=AssertionError("native axis")
            ),
            patch.object(combat, "record_perform", wraps=combat.record_perform) as record,
        ):
            self.assertTrue(combat.combat_once())
        self.assertEqual(combat.task.events, [("combo", "TushanXiaoyu")])
        record.assert_called_once()
        self.assertEqual(combat.plan_key, "dual")
        self.assertIs(META["scheduler"], DefaultScheduler)

    def test_custom_step_owns_frame_and_event_queue(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(registry, "COMBAT_DIR", directory))
        folder = directory / "pure"
        folder.mkdir()
        (folder / "meta.py").write_text(
            dedent("""
                from src.combat import DefaultScheduler
                class PureAttack(DefaultScheduler):
                    def step(self):
                        self.combat.task.send_key("q")
                META = {"scheduler": PureAttack, "chars": (None, None, None)}
            """),
            encoding="utf8",
        )
        registry.select_plans(["pure"])
        combat = make_combat(meta=None)
        self.assertTrue(combat.in_combat())
        self.addCleanup(combat._plan_modules.close)
        combat.emit("plan.keep")
        previous = combat.frame_action = Mock(return_value=False)
        scheduler = combat._create_scheduler()
        assert isinstance(scheduler, DefaultScheduler)

        def frames():
            for _ in range(2):
                self.assertIs(combat.frame_action, previous)
                yield object()

        with patch.object(combat, "frames", side_effect=frames):
            scheduler.run()
        self.assertIs(combat.frame_action, previous)
        self.assertEqual(combat.task.sent_keys, ["q", "q"])
        self.assertIn("plan.keep", [e.name for e in combat.state.events.drain()])
        self.assertFalse(scheduler.axes.axes)

    def test_static_override_uses_one_step_and_rebinds_same_slot(self):
        calls = []

        class Combo(Starborn):
            def perform(self):
                calls.append("wrapper")
                super().perform()

            def do_perform(self):
                calls.extend(["e", "q"])

        combat = make_combat(meta=META | {"chars": (Combo, None, None)})
        combat.task.hud = (True, 2, 3)
        self.assertTrue(combat.in_combat())
        scheduler = DefaultScheduler(combat)
        scheduler.choose_switch_target = Mock(return_value=None)
        combat.emit("plan.keep")
        with (
            patch.object(combat, "record_perform", wraps=combat.record_perform) as record,
            patch.object(scheduler.runner, "execute_step", wraps=scheduler.runner.execute_step) as run,
        ):
            scheduler.step()
            record.assert_called_once_with(combat.chars[2])
            run.assert_called_once()
            self.assertEqual(run.call_args.args[2].kind, "rotation")
            self.assertEqual(calls, ["wrapper", "e", "q"])
            self.assertIn("plan.keep", [e.name for e in combat.state.events.drain()])
            replacement = combat.chars[2] = Combo(combat, 2, "Starborn")
            replacement.do_perform = Mock()
            scheduler.step()
            replacement.do_perform.assert_called_once()
            self.assertEqual(calls, ["wrapper", "e", "q", "wrapper"])

    def test_rotation_parry_preempts_without_switch_and_reenters_next_frame(self):
        combat = make_combat()
        self.assertTrue(combat.in_combat())
        scheduler = CharacterPlan(combat)
        scheduler.choose_switch_target = Mock(return_value=None)
        current = combat.chars[0]
        current.preempt_on_parry = True
        combat.flash_monitor = Mock()
        colors = iter(("yellow", "red"))

        def combo():
            combat.on_flash_defense_sent(next(colors))
            combat.check_combat()

        current.do_perform = Mock(side_effect=combo)
        scheduler.step()
        scheduler.choose_switch_target.assert_not_called()
        self.assertLess(current.last_perform_end, 0)
        scheduler.step()
        self.assertEqual(current.do_perform.call_count, 2)
        scheduler.choose_switch_target.assert_called_once_with(current)
        self.assertGreater(current.last_perform_end, 0)

    def test_rotation_switch_inside_action_does_not_rotate_twice(self):
        combat = make_combat()
        self.assertTrue(combat.in_combat())
        scheduler = CharacterPlan(combat)
        scheduler.choose_switch_target = Mock()
        current = combat.chars[0]
        current.do_perform = lambda: combat.switch_to(combat.chars[1])
        scheduler.step()
        scheduler.choose_switch_target.assert_not_called()
        self.assertEqual(combat.task.sent_keys, ["2"])
        self.assertLess(current.last_perform_end, 0)


class TestCombatScheduling(unittest.TestCase):
    def test_knocked_out_ally_is_skipped_until_confirmed_alive(self):
        for scheduler_cls in (DefaultScheduler, CharacterPlan):
            for index in range(3):
                with self.subTest(scheduler=scheduler_cls, index=index):
                    combat = make_combat()
                    combat.task.hud = (True, (index + 1) % 3, 3)
                    self.assertTrue(combat.in_combat())
                    scheduler = scheduler_cls(combat)
                    current = combat.get_current_char()
                    target = combat.chars[index]
                    with patch("src.combat.combat_state.read_slot_knockout", side_effect=lambda f, i: i == index):
                        combat.update_state()
                    combat.update_state()  # 模糊帧不能清除阵亡标志。
                    self.assertTrue(combat.slot_state(target).knocked_out)
                    self.assertIsNot(scheduler.choose_opener(current), target)
                    self.assertIsNot(scheduler.choose_switch_target(current), target)
                    self.assertIsNone(scheduler._resolve_switch_target(current, target))
                    with patch("src.combat.combat_state.read_slot_knockout", return_value=False):
                        combat.update_state()
                    self.assertFalse(combat.slot_state(target).knocked_out)
                    self.assertIs(combat.switch_to(target), target)

    def test_knockout_during_lost_switch_aborts_without_restarting_combat(self):
        combat = make_combat()
        self.assertTrue(combat.in_combat())
        current, target, _ = combat.chars
        sent = combat.task.send_key = Mock()
        after = Mock()
        with (
            patch(
                "src.combat.combat_state.read_slot_knockout", side_effect=lambda f, i: i == 1 and sent.call_count >= 2
            ),
            self.assertRaises(PreemptBlockedError),
        ):
            combat.switch_to(target, after)
        self.assertEqual(sent.call_args_list, [call("2"), call("2")])
        self.assertIs(combat.get_current_char(), current)
        self.assertTrue(combat.state.active)
        self.assertEqual(combat._switching_chars, 0)
        after.assert_not_called()

    def test_default_plan_loads_team_axis_and_restores_frame_action(self):
        for team in (
            ("Morwyn", "Mitty", "Starborn"),
            ("Peipei", "Luruka", "Abby"),
            ("Ruby", "Luruka", "Faridah"),
            ("Shalle", "Abby", "Luruka"),
            ("TushanXiaoyu", "Maple", "Starborn"),
            ("MinamotoChiyo", "Abby", "Luruka"),
        ):
            with self.subTest(team=team):
                combat = make_combat()
                combat.team_manager.observe.return_value = tuple(TeamSlot(char_name=name) for name in team)
                previous = combat.frame_action = Mock(return_value=False)
                observed = []

                def observe(scheduler, frame):
                    observed.append(type(scheduler.axes.axes[0]).__name__)
                    self.assertIs(frame, combat.task.frame)
                    combat.task.battle_visible = False

                with patch.object(DefaultScheduler, "step", observe):
                    self.assertTrue(combat.combat_once())
                self.assertEqual(observed, [team[0] + "TeamAxis"])
                self.assertIs(combat.frame_action, previous)

    def test_custom_opener_is_selected_once_regardless_of_current_slot(self):
        for initial in range(3):
            with self.subTest(initial=initial):
                combat = make_combat(meta=META | {"scheduler": CharacterPlan})
                combat.task.hud = (True, initial, 3)
                self.assertTrue(combat.in_combat())
                target = combat.chars[2]
                scheduler = CharacterPlan(combat)
                scheduler.choose_opener = Mock(return_value=target)
                scheduler.choose_switch_target = Mock(return_value=None)
                with patch.object(target, "do_perform") as perform:
                    scheduler.step()
                    scheduler.step()
                    self.assertEqual(perform.call_count, 2 if initial == 2 else 1)
                scheduler.choose_opener.assert_called_once_with(combat.chars[initial])
                self.assertIs(combat.get_current_char(), target)

    def test_result_distinguishes_a_switch_timeout_from_hud_exit(self):
        combat = make_combat()
        self.assertIsNone(combat.last_result)
        combat.switch_char_time_out = 0.25
        combat.task.send_key = Mock()
        with patch.object(DefaultScheduler, "run", side_effect=lambda: combat.switch_to(combat.chars[1])):
            self.assertTrue(combat.combat_once())
        self.assertIs(combat.last_result.outcome, CombatOutcome.SWITCH_TIMEOUT)
        self.assertTrue(combat.last_result.entered)
        self.assertGreaterEqual(combat.last_result.duration, 0.25)
        self.assertIn("failed switch", combat.last_result.reason)
        with patch.object(
            DefaultScheduler, "step", side_effect=lambda frame: setattr(combat.task, "battle_visible", False)
        ):
            self.assertTrue(combat.combat_once())
        self.assertIs(combat.last_result.outcome, CombatOutcome.ENDED)
        self.assertEqual(combat.last_result.reason, "combat ended")

    def test_xiaoyu_resolves_opener_for_each_team_size_and_slot(self):
        for size in (1, 2, 3):
            for xiaoyu_slot in range(size):
                for opener in range(size):
                    with self.subTest(size=size, xiaoyu=xiaoyu_slot, opener=opener):
                        combat = make_combat()
                        combat.task.hud = (True, opener, size)
                        slots = [TeamSlot() for _ in range(size)]
                        slots[xiaoyu_slot] = TeamSlot(char_name="TushanXiaoyu", similarity=1)
                        combat.team_manager.observe = Mock(return_value=slots)
                        self.assertTrue(combat.in_combat())
                        scheduler = DefaultScheduler(combat)
                        current = combat.get_current_char()
                        first = scheduler.choose_opener(current)
                        self.assertIs(first, next((ch for ch in combat.chars if ch.index != xiaoyu_slot), current))
                        self.assertIs(scheduler.behavior_for(first).char, first)
                        if size == 1:
                            self.assertIs(first, current)
                            self.assertIsNone(scheduler.choose_switch_target(first))

    def test_character_plan_rotates_after_each_perform_and_cleans_up(self):
        events = []
        schedulers = []

        def perform(char):
            schedulers.append(char.combat.scheduler)
            events.append(char.index)
            if len(events) == 4:
                char.task.battle_visible = False

        def end(char, chars):
            schedulers.append(char.combat.scheduler)
            events.append(("end", char.index, len(chars)))

        combat = make_combat(meta=META | {"scheduler": CharacterPlan})
        combat.switch_cd = 0
        with (
            patch.object(BaseChar, "do_perform", perform),
            patch.object(Starborn, "do_perform", perform),
            patch.object(BaseChar, "on_combat_end", end),
        ):
            self.assertTrue(combat.combat_once(wait_combat_time=1))
        self.assertIs(type(schedulers[0]), CharacterPlan)
        self.assertTrue(all(scheduler is schedulers[0] for scheduler in schedulers))
        self.assertIsNone(combat.scheduler)
        self.assertEqual(events, [0, 1, 2, 0, ("end", 0, 3)])
        self.assertEqual(combat.task.sent_keys, ["2", "3", "1"])
        self.assertFalse(combat.state.active)
        self.assertIsNone(combat.get_current_char())
        self.assertEqual(combat.state.slots, (SlotState(),) * 3)

    def test_round_robin_order_and_switch_cooldown(self):
        combat = make_combat(meta=META | {"scheduler": CharacterPlan})
        combat.load_chars()
        first, second, third = combat.chars
        choose = CharacterPlan(combat).choose_switch_target
        for index, expected in enumerate((second, third, first)):
            combat.task.hud = (True, index, 3)
            combat.task.now += 2
            current = combat.update_state()
            self.assertIs(choose(current), expected)
        slots = combat.state.slots
        slots[0].last_switch_time = combat.task.now - 0.2
        slots[1].last_switch_time = combat.task.now - 5
        self.assertIs(choose(third), second)
        combat.task.now += 2
        first.get_switch_priority = lambda current_char: SwitchPriority.HIGH + 1
        self.assertIs(choose(third), first)
        first.defer_opening = True
        first.get_switch_priority = lambda current_char: SwitchPriority.MUST
        self.assertIs(choose(third), first)
        first.defer_opening = False
        first.get_switch_priority = lambda current_char: SwitchPriority.NORMAL
        second.get_switch_priority = lambda current_char: SwitchPriority.NO
        self.assertIs(choose(third), first)
        first.get_switch_priority = second.get_switch_priority = lambda current_char: SwitchPriority.NO
        self.assertIsNone(choose(third))

    def test_custom_low_switch_priority_preserves_current_opener(self):
        combat = make_combat(meta=META | {"scheduler": CharacterPlan})
        self.assertTrue(combat.in_combat())
        current = combat.get_current_char()
        current.get_switch_priority = Mock(return_value=SwitchPriority.LOW)
        current.do_perform = Mock()
        CharacterPlan(combat).step()
        current.do_perform.assert_called_once_with()
        self.assertEqual(combat.task.sent_keys, ["2"])

    def test_explicit_switch_handles_hud_gap_wait_switch_and_post_action(self):
        combat = make_combat()
        combat.task.hud = (True, 0, 2)
        self.assertTrue(combat.in_combat())
        first, target = combat.chars
        target.wait_switch = Mock(side_effect=[True, False])
        combat.team_manager.team_state = Mock(
            side_effect=[
                (True, 0, 2),
                (True, 0, 2),
                (False, -1, 0),
                (True, 1, 2),
                (True, 1, 2),
            ]
        )
        observed = []
        clock = combat.state.clock
        before_switch = clock.now

        def after_switch(char):
            observed.append((char, first.state.current_index))
            self.assertEqual(combat._switching_chars, 0)
            self.assertEqual(clock.now, before_switch)
            combat.task.sleep(0.5)
            combat.update_state(combat.task.next_frame())
            self.assertAlmostEqual(clock.now - before_switch, 0.55)

        switched = combat.switch_to(target, after_switch)
        self.assertIs(switched, target)
        self.assertEqual(observed, [(target, 1)])
        self.assertEqual(combat.task.sent_keys, ["2"])
        self.assertEqual(first.state.slots[0].last_switch_time, target.state.slots[1].last_switch_in_time)

    def test_switch_timeout_and_foreign_target_leave_slot_history_intact(self):
        combat = make_combat()
        self.assertTrue(combat.in_combat())
        with self.assertRaises(ValueError):
            combat.switch_to(BaseChar(combat, 1))
        self.assertEqual(combat.task.sent_keys, [])
        combat.switch_char_time_out = 0.2
        combat.team_manager.team_state = lambda frame: (True, 0, 3)
        with self.assertRaises(NotInCombatException):
            combat.switch_to(combat.chars[1])
        self.assertFalse(combat.state.active)
        self.assertEqual(combat.state.current_index, 0)
        self.assertEqual(combat.state.slots[1], SlotState())
        self.assertGreaterEqual(len(combat.task.sent_keys), 1)

    def test_switch_waits_for_the_party_to_return_after_a_burst(self):
        combat = make_combat()
        task = combat.task
        self.assertTrue(combat.in_combat())
        target = combat.chars[1]
        returns_at = task.now + 5.2
        combat.team_manager.team_state = lambda frame: task.hud if task.now >= returns_at else (False, -1, 0)
        self.assertIs(combat.switch_to(target), target)
        self.assertEqual(task.sent_keys, ["2"])

    def test_switch_with_permanently_hidden_party_still_times_out(self):
        combat = make_combat()
        self.assertTrue(combat.in_combat())
        start = combat.task.now
        combat.task.hud = (False, -1, 0)
        with self.assertRaisesRegex(NotInCombatException, "failed switch"):
            combat.switch_to(combat.chars[1])
        self.assertLess(combat.task.now - start, 11.1)
        self.assertEqual(combat.task.sent_keys, [])

    def test_custom_target_only_changes_rotation_order(self):
        events = []

        class ReverseScheduler(DefaultScheduler):
            def choose_switch_target(self, current):
                return self.combat.chars[current.index - 1]

        def perform(char):
            events.append(char.index)
            if len(events) == 3:
                char.task.battle_visible = False

        combat = make_combat(meta=META | {"scheduler": ReverseScheduler})
        with patch.object(BaseChar, "do_perform", perform), patch.object(Starborn, "do_perform", perform):
            self.assertTrue(combat.combat_once())
        self.assertEqual(events, [0, 2, 1])
        self.assertEqual(combat.task.sent_keys, ["3", "2"])

    def test_custom_scheduler_can_act_directly_and_observe_external_switch(self):
        observed = []
        last_switch = []

        class SkillScheduler(DefaultScheduler):
            def step(self, frame=None):
                combat = self.combat
                assert isinstance(combat.task, GameTask)
                observed.append(combat.state.current_index)
                if len(observed) == 1:
                    combat.task.send_key("e")
                    combat.switch_to(combat.chars[2])
                    observed.append(combat.state.current_index)
                    combat.task.send_key("2")
                else:
                    last_switch.append(combat.state.slots[2].last_switch_time)
                    combat.task.battle_visible = False

        combat = make_combat(meta=META | {"scheduler": SkillScheduler})
        with patch.object(BaseChar, "perform", side_effect=AssertionError("unexpected perform")):
            self.assertTrue(combat.combat_once())
        self.assertEqual(observed, [0, 2, 1])
        self.assertGreater(last_switch[0], 100.0)
        self.assertEqual(combat.task.sent_keys, ["e", "3", "2"])

    def test_full_scheduler_can_finish_early_and_see_fresh_state_next_fight(self):
        calls = []

        class ScriptedScheduler(BaseScheduler):
            def __init__(self, combat):
                super().__init__(combat)
                self.target = combat.chars[1]
                self.phase = 0

            def run(self):
                calls.append((self, self.phase, self.target.last_switch_in_time))
                self.phase += 1
                self.combat.switch_to(self.target)
                self.combat.task.send_key("q")

        combat = make_combat(meta=META | {"scheduler": ScriptedScheduler})
        for _ in range(2):
            combat.task.hud = (True, 0, 2)
            with (
                patch.object(BaseChar, "perform", side_effect=AssertionError("unexpected perform")),
                patch("src.combat.combat_state.read_boss_state", return_value=BossState(can_break_shield=True)),
            ):
                self.assertTrue(combat.combat_once())
            self.assertFalse(combat.state.active)
            self.assertIsNone(combat.scheduler)
        self.assertIsNot(calls[0][0], calls[1][0])
        self.assertEqual([(scheduler.combat, phase, last) for scheduler, phase, last in calls], [(combat, 0, -1.0)] * 2)
        self.assertEqual(combat.task.sent_keys, ["2", "q", "2", "q"])

    def test_wait_timeout_and_no_entry_do_not_dispatch(self):
        factory = Mock(side_effect=DefaultScheduler)
        combat = make_combat(meta=META | {"scheduler": factory})
        combat.task.battle_visible = False
        combat.on_wait_combat_tick = Mock()
        self.assertFalse(combat.combat_once(wait_combat_time=0.15, raise_if_not_found=False))
        combat.on_wait_combat_tick.assert_called()
        self.assertFalse(combat.combat_once(raise_if_not_found=False))
        for wait in (0.0, 0.15):
            with self.assertRaises(WaitFailedException):
                combat.combat_once(wait_combat_time=wait)
            self.assertIs(combat.last_result.outcome, CombatOutcome.NOT_ENTERED)
            self.assertFalse(combat.last_result.entered)
            self.assertEqual(combat.last_result.duration, 0)
        combat.task.battle_visible = True
        combat.task.hud = (False, -1, 0)
        self.assertFalse(combat.combat_once(raise_if_not_found=False))
        factory.assert_not_called()
        self.assertIsNone(combat.scheduler)

    def test_factory_failure_cleans_up_and_allows_another_fight(self):
        factory = Mock()
        combat = make_combat(meta=META | {"scheduler": factory})
        factory.side_effect = [None, DefaultScheduler(make_combat()), RuntimeError("construction failed")]
        for error, message in (
            (TypeError, "BaseScheduler"),
            (ValueError, "bound"),
            (RuntimeError, "construction failed"),
        ):
            with self.subTest(error=error):
                with self.assertRaisesRegex(error, message):
                    combat.combat_once()
                self.assertIsNone(combat.scheduler)
                self.assertFalse(combat.state.active)
                self.assertEqual(combat.chars, [])
                self.assertEqual(combat.task.sleep_check_interval, -1)
        factory.side_effect = DefaultScheduler
        with patch.object(DefaultScheduler, "run"):
            self.assertTrue(combat.combat_once())
        self.assertIs(combat.last_result.outcome, CombatOutcome.SCHEDULER_RETURNED)
        self.assertEqual(factory.call_args_list, [call(combat)] * 4)

    def test_factory_cannot_reuse_the_previous_fights_scheduler(self):
        factory = Mock(side_effect=DefaultScheduler)
        combat = make_combat(meta=META | {"scheduler": factory})
        with patch.object(DefaultScheduler, "run", autospec=True) as run:
            self.assertTrue(combat.combat_once())
            factory.side_effect = None
            factory.return_value = run.call_args.args[0]
            with self.assertRaisesRegex(ValueError, "new instance"):
                combat.combat_once()
            run.assert_called_once()
        self.assertIsNone(combat.scheduler)

    def test_sound_setting_is_snapshotted_on_entry(self):
        combat = make_combat()
        device = combat.task.executor.device_manager = object()
        template = Mock()
        listener = Mock()

        with (
            patch("src.combat.combat.sound_detection_enabled") as setting,
            patch("src.audio.game_audio.game_audio_listener", return_value=nullcontext(listener)) as listen,
        ):

            def register_after_setting_changes(_scheduler):
                setting.return_value = not enabled
                self.assertIs(combat.audio_enabled, enabled)
                self.assertIs(combat.listen_audio(template), listener if enabled else None)

            with patch.object(combat, "_run_scheduler", side_effect=register_after_setting_changes):
                for enabled in (False, True):
                    setting.return_value = enabled
                    self.assertTrue(combat.combat_once())
                    self.assertFalse(combat.audio_enabled)

        listen.assert_called_once_with(device, (template,))

    def test_nested_combat_once_cannot_replace_the_running_scheduler(self):
        def factory(combat):
            with self.assertRaisesRegex(RuntimeError, "already running"):
                combat.combat_once()
            return DefaultScheduler(combat)

        def run(scheduler):
            with self.assertRaisesRegex(RuntimeError, "already running"):
                scheduler.combat.combat_once()
            self.assertIs(scheduler.combat.scheduler, scheduler)

        combat = make_combat(meta=META | {"scheduler": factory})
        with patch.object(DefaultScheduler, "run", run):
            self.assertTrue(combat.combat_once())
        self.assertIsNone(combat.scheduler)

    def test_errors_clear_shared_state_and_restore_host_without_normal_end_hook(self):
        for error, expected in (
            (TaskDisabledException(), CombatOutcome.TASK_DISABLED),
            (CharDeadException("char died"), CombatOutcome.CHAR_DEAD),
            (RuntimeError("action failed"), CombatOutcome.INTERRUPTED),
        ):
            with self.subTest(error=type(error)):
                combat = make_combat()
                combat.task.sleep_check_interval = 0.75
                with (
                    patch.object(DefaultScheduler, "run", side_effect=error),
                    patch.object(BaseChar, "on_combat_end") as end,
                    self.assertRaises(type(error)),
                ):
                    combat.combat_once()
                end.assert_not_called()
                self.assertIs(combat.last_result.outcome, expected)
                self.assertTrue(combat.last_result.entered)
                self.assertIsNone(combat.scheduler)
                self.assertFalse(combat.state.active)
                self.assertIsNone(combat.state.current_index)
                self.assertEqual(combat.state.freeze_durations, [])
                self.assertEqual(combat.state.slots, (SlotState(),) * len(combat.chars))
                self.assertEqual(combat.task.sleep_check_interval, 0.75)
                if isinstance(error, TaskDisabledException):
                    self.assertEqual(combat.chars, [])

    def test_frame_driven_scheduler_propagates_death_without_a_switch_or_sleep(self):
        class DeathScheduler(DefaultScheduler):
            def step(self, frame=None):
                assert isinstance(self.combat.task, GameTask)
                self.combat.task.battle_visible = False

        combat = make_combat(meta=META | {"scheduler": DeathScheduler})
        combat.is_char_dead = lambda: True
        with patch.object(BaseChar, "on_combat_end") as end, self.assertRaises(CharDeadException):
            combat.combat_once()
        end.assert_not_called()
        self.assertFalse(combat.state.active)
        self.assertEqual(combat.state.slots, (SlotState(),) * 3)

    def test_task_disabled_during_end_hook_clears_the_team(self):
        combat = make_combat()
        with (
            patch.object(DefaultScheduler, "run"),
            patch.object(BaseChar, "on_combat_end", side_effect=TaskDisabledException()),
            self.assertRaises(TaskDisabledException),
        ):
            combat.combat_once()
        self.assertEqual(combat.chars, [])
        self.assertFalse(combat.state.active)
        self.assertEqual(combat.state.slots, ())
        self.assertEqual(combat.state.end_reason, "task disabled")
        self.assertIsNone(combat.scheduler)

    def test_framework_sleep_during_direct_scheduler_input_detects_exit(self):
        class TriggerGameTask(GameTask, TriggerTask):
            pass

        class SleepScheduler(BaseScheduler):
            def run(self):
                task = self.combat.task
                assert isinstance(task, GameTask)
                task.battle_visible = False
                task.sleep(10)
                raise AssertionError("scheduler continued after combat ended")

        task = TriggerGameTask()
        combat = make_combat(task, meta=META | {"scheduler": SleepScheduler})
        executor = task.executor
        executor.debug_mode = False
        executor.current_task = task
        executor.check_enabled = Mock()
        executor.reset_scene = lambda **kwargs: task.scene.reset()
        executor.next_frame = Mock(wraps=task.next_frame)
        executor.sleep = lambda seconds: TaskExecutor.sleep(executor, seconds)
        task.sleep = BaseGameTask.sleep.__get__(task)
        host_check = Mock()

        with task.use_sleep_check(host_check, 0.8):
            self.assertTrue(combat.combat_once())
            self.assertEqual(task.sleep_check_interval, 0.8)
        host_check.assert_called_once_with()
        executor.next_frame.assert_called_once_with()
        self.assertFalse(task.in_sleep_check)
        self.assertEqual(task.sleep_check_interval, -1)
        self.assertFalse(combat.state.active)

    def test_remember_skill_cooldown_preserves_longer_cd_and_retries_on_switch(self):
        import numpy as np

        combat = make_combat()
        self.assertTrue(combat.in_combat())
        current, target, _ = combat.chars
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        crop = np.zeros((24, 24, 3), dtype=np.uint8)
        ocr = Mock()
        ocr.ocr.side_effect = [
            [[("?", 0.40)]],  # 第 1 帧低置信度
            [[("18", 0.95)]],  # 第 2 帧读到真实 CD
        ]
        combat.task.executor.ocr_lib = lambda: ocr
        combat.state.timers.set(("skill_cd", current.index, "e"), 12.0)

        with (
            patch("src.combat.combat.skill_e_cooldown_crop", return_value=crop),
            patch("src.combat.combat.skill_ready", return_value=False),
        ):
            self.assertFalse(combat.remember_skill_cooldown(current, frame=frame))
            # 失败 OCR 不得把 12s 既有冷却覆盖为 2s
            self.assertGreater(combat.state.timers.remaining(("skill_cd", current.index, "e")), 10.0)
            self.assertTrue(combat.remember_skill_cooldown(current, frame=frame))
            self.assertAlmostEqual(combat.state.timers.remaining(("skill_cd", current.index, "e")), 18.0, places=3)

        # switch_to 在前一次返回 False 后会于后续重试帧继续补读，拿到 True 后不再重复读取
        combat.task.send_key = Mock(
            side_effect=lambda key, **kw: (
                setattr(combat.task, "hud", (True, target.index, 3)) if combat.task.send_key.call_count >= 2 else None
            )
        )
        with patch.object(combat, "remember_skill_cooldown", side_effect=[False, True]) as remember:
            combat.switch_to(target)
        self.assertEqual(remember.call_count, 2)

    def test_cast_skill_once_records_e_cooldown_only_when_confirmed(self):
        combat = make_combat()
        self.assertTrue(combat.in_combat())
        char = combat.get_current_char()
        with (
            patch("src.char.base_char.skill_ready", return_value=True),
            patch.object(combat, "remember_skill_cooldown", return_value=True) as remember,
        ):
            self.assertIs(char.cast_skill_once("e"), SkillCastResult.SENT)
            remember.assert_not_called()

        combat.task.sent_keys.clear()
        with (
            patch("src.char.base_char.skill_ready", side_effect=lambda f, key: key not in combat.task.sent_keys),
            patch.object(combat, "remember_skill_cooldown", side_effect=[False, True]) as remember,
        ):
            self.assertIs(char.cast_skill_once("e"), SkillCastResult.CONFIRMED)
            self.assertEqual(remember.call_count, 2)

    def test_switch_cooldown_remaining_matches_on_switch_cooldown_when_frozen(self):
        combat = make_combat()
        self.assertTrue(combat.in_combat())
        first, second, _ = combat.chars
        combat.switch_cd = 1.0
        slot = combat.slot_state(first)
        slot.last_switch_time = combat.task.now
        # 回退路径（无 timer stamp）：模拟战斗时钟冻结 2.0s，active_time 前进但有效耗时仍为 0.2s
        slot._switch_cd_stamp = None
        combat.add_freeze_duration(combat.task.now + 0.01, duration=2.0, freeze_time=0.0)
        combat.task.now += 2.2
        self.assertTrue(combat.on_switch_cooldown(first))
        self.assertAlmostEqual(combat.switch_cooldown_remaining(first), 0.8, places=3)
        # 计时器路径：直接读取 timers.remaining(("switch_cd", char.index))
        slot._switch_cd_stamp = slot.last_switch_time
        combat.state.timers.set(("switch_cd", first.index), 0.6)
        self.assertTrue(combat.on_switch_cooldown(first))
        self.assertAlmostEqual(combat.switch_cooldown_remaining(first), 0.6, places=3)
        # second 未切出，剩余冷却应为 0
        self.assertFalse(combat.on_switch_cooldown(second))
        self.assertEqual(combat.switch_cooldown_remaining(second), 0.0)

    def test_luruka_endow_heavy_step_respects_mode_and_skip_active_shred(self):
        combat = make_combat(meta=META | {"luruka_heavy_mode": None})
        combat.team_manager.observe = Mock(
            return_value=(
                TeamSlot(char_name="Luruka", similarity=1.0),
                TeamSlot(char_name="BaseChar", similarity=0.0),
                TeamSlot(char_name="BaseChar", similarity=0.0),
            )
        )
        self.assertTrue(combat.in_combat())
        luruka = combat.chars[0]
        step_none = luruka.behavior._endow_heavy_step()
        self.assertIsNotNone(step_none.condition)
        self.assertFalse(step_none.condition(combat, luruka.behavior))

        combat.meta = {"luruka_heavy_mode": "full"}
        step_full = luruka.behavior._endow_heavy_step()
        self.assertEqual(step_full.op, "full_heavy")
        self.assertIsNone(step_full.condition)

        combat.meta = {"luruka_heavy_mode": "full", "luruka_skip_active_shred": True}
        step_full_skip = luruka.behavior._endow_heavy_step()
        self.assertEqual(step_full_skip.op, "full_heavy")
        with patch.object(luruka.behavior, "_should_skip_heavy", return_value=True):
            self.assertFalse(step_full_skip.condition(combat, luruka.behavior))

        combat.meta = {"luruka_heavy_mode": "invalid"}
        with self.assertRaises(ValueError):
            luruka.behavior._endow_heavy_step()

    def test_metsa_cast_burst_only_marks_timer_when_r_actually_cast(self):
        from src.char.metsa import Metsa
        from src.combat.default_scheduler.actions import PerformResult

        combat = make_combat()
        combat.team_manager.observe = Mock(
            return_value=(
                TeamSlot(char_name="Metsa", similarity=1.0),
                TeamSlot(char_name="BaseChar", similarity=0.0),
                TeamSlot(char_name="BaseChar", similarity=0.0),
            )
        )
        self.assertTrue(combat.in_combat())
        metsa = combat.chars[0]

        # skill_ready("r") 在 op_metsa_r 内部翻为 False：op_metsa_r 正常跳过，但 cast_burst 不得误判为施放成功
        with patch.object(metsa, "skill_ready", side_effect=[True, False]), patch.object(metsa, "cast_skill") as cast:
            self.assertFalse(metsa.cast_burst())
        cast.assert_not_called()
        self.assertFalse(combat.state.timers.is_active(Metsa.BURST_TIMER_KEY))
        self.assertEqual(combat.state.events.drain(), [])

        # 直接调用 op_metsa_r 未就绪时仍返回 COMPLETE（正常跳过）
        with patch.object(metsa, "skill_ready", return_value=False):
            self.assertIs(metsa.behavior.op_metsa_r(), PerformResult.COMPLETE)

        # 确认施放 R 后记录 metsa_burst 计时器并发送事件
        with (
            patch.object(metsa, "skill_ready", return_value=True),
            patch.object(metsa, "cast_skill", return_value=True),
        ):
            self.assertTrue(metsa.cast_burst())
        self.assertTrue(combat.state.timers.is_active(Metsa.BURST_TIMER_KEY))
        self.assertIn("metsa.burst_ready", [e.name for e in combat.state.events.drain()])

    def test_starborn_default_plan_syncs_e_and_r_cooldowns(self):
        combat = make_combat()
        combat.team_manager.observe = Mock(
            return_value=(
                TeamSlot(char_name="Starborn", similarity=1.0),
                TeamSlot(char_name="BaseChar", similarity=0.0),
                TeamSlot(char_name="BaseChar", similarity=0.0),
            )
        )
        self.assertTrue(combat.in_combat())
        starborn = combat.chars[0]
        beh = starborn.behavior
        steps = beh.plan_actions()
        self.assertIn("starborn_e", [s.op for s in steps])
        self.assertIn("starborn_r", [s.op for s in steps])

        with (
            patch.object(starborn, "skill_ready", side_effect=lambda k, **_: k in ("e", "r")),
            patch.object(starborn, "cast_skill_once", return_value=SkillCastResult.CONFIRMED),
            patch.object(starborn, "normal_attack", return_value=True),
            patch.object(starborn, "hold_attack", return_value=True),
        ):
            self.assertTrue(beh.perform_rotation())

        self.assertTrue(combat.state.timers.is_active(("char", starborn.index, "starborn_e_cd")))
        self.assertTrue(combat.state.timers.is_active(("char", starborn.index, "starborn_r_used")))
        self.assertTrue(combat.state.timers.is_active(("team", "starborn_outro")))

    def test_tushan_xiaoyu_burst_fail_falls_back_to_charge_and_bond_tail_checks_attack(self):
        from types import SimpleNamespace

        from src.char.tushan_xiaoyu import TushanXiaoyuBehavior
        from src.combat.default_scheduler.actions import PerformResult
        from src.combat.default_scheduler.vision import AsyncSnapshot

        combat = make_combat()
        combat.team_manager.observe = Mock(
            return_value=(
                TeamSlot(char_name="TushanXiaoyu", similarity=1.0),
                TeamSlot(char_name="BaseChar", similarity=0.0),
                TeamSlot(char_name="BaseChar", similarity=0.0),
            )
        )
        self.assertTrue(combat.in_combat())
        xiaoyu = combat.chars[0]
        scheduler = DefaultScheduler(combat)
        combat._scheduler = scheduler
        beh = scheduler.behavior_for(xiaoyu)
        assert isinstance(beh, TushanXiaoyuBehavior)

        # R 施放失败时自动前插充能步骤
        with patch.object(xiaoyu, "cast_skill", return_value=False):
            self.assertIs(beh.op_xiaoyu_burst(), PerformResult.COMPLETE)
        self.assertEqual(scheduler.next_action_name(), "xiaoyu_charge_e")
        self.assertTrue(scheduler.has_queued_action("xiaoyu_charge_tick"))
        self.assertFalse(beh._has_recent_burst())

        # 结缘末尾补普攻失败时返回 RETRY，成功时返回 COMPLETE
        empty_snap = AsyncSnapshot(SimpleNamespace(lit=False, bonded=False, angle=60.0), 0, combat.state.clock.now)
        with (
            patch.object(beh, "_read_fan_snapshot", return_value=empty_snap),
            patch.object(xiaoyu, "normal_attack", return_value=False),
        ):
            res = beh.op_xiaoyu_bond_tick(
                obscured_until=combat.state.clock.now,
                expected_end=combat.state.clock.now,
                empty_frames=2,
            )
            self.assertIs(res, PerformResult.RETRY)
        with (
            patch.object(beh, "_read_fan_snapshot", return_value=empty_snap),
            patch.object(xiaoyu, "normal_attack", return_value=True),
        ):
            res = beh.op_xiaoyu_bond_tick(
                obscured_until=combat.state.clock.now,
                expected_end=combat.state.clock.now,
                empty_frames=2,
            )
            self.assertIs(res, PerformResult.COMPLETE)

    def test_scheduler_marks_perform_end_on_handoff_but_not_mid_turn_preempt(self):
        from src.combat.default_scheduler.actions import PerformResult, act_custom
        from src.combat.default_scheduler.rules import AxisRule

        combat = make_combat()
        combat.team_manager.observe = Mock(
            return_value=(
                TeamSlot(char_name="Luruka", similarity=1.0),
                TeamSlot(char_name="TushanXiaoyu", similarity=1.0),
                TeamSlot(char_name="BaseChar", similarity=0.0),
            )
        )
        self.assertTrue(combat.in_combat())
        luruka, xiaoyu, _ = combat.chars
        scheduler = DefaultScheduler(combat)
        combat._scheduler = scheduler
        combat.state.set_policy(scheduler.policy)
        scheduler._opening = False
        scheduler._rules_loaded = True
        scheduler._axis_rules = [
            AxisRule(
                name="test.endow_to_dps",
                event="role.endow_ready",
                source_index=luruka.index,
                target=xiaoyu,
                priority=40,
            ),
            AxisRule(
                name="test.broken_to_dps",
                event="boss.broken",
                target=xiaoyu,
                priority=45,
            ),
        ]

        def fake_switch(target, post_action=None, abort_on_unexpected_switch=False):
            combat.task.hud = (True, target.index, 3)
            combat.update_state()
            if post_action is not None:
                post_action(target)
            return target

        # 完整回合通过事件交接切走时，必须更新 last_perform_end
        with patch.object(combat, "switch_to", side_effect=fake_switch):
            scheduler._start_plan(
                luruka,
                (act_custom(lambda c, b: (b.emit("role.endow_ready"), PerformResult.COMPLETE)[1], name="done"),),
            )
            scheduler.step()
        self.assertIs(combat.get_current_char(), xiaoyu)
        self.assertGreaterEqual(luruka.last_perform_end, 0.0)

        # 中途破防抢占时队列仍有后续步骤，不得记作完整回合
        combat.task.hud = (True, luruka.index, 3)
        combat.update_state()
        combat.task.now += 2.0
        combat.update_state()
        scheduler._sync_turn_owner(luruka)
        combat.slot_state(luruka).last_perform_end = -1.0
        with patch.object(combat, "switch_to", side_effect=fake_switch):
            scheduler._start_plan(
                luruka,
                (
                    act_custom(lambda c, b: (c.emit("boss.broken"), PerformResult.COMPLETE)[1], name="mid"),
                    act_custom(lambda c, b: PerformResult.COMPLETE, name="remaining"),
                ),
            )
            scheduler.step()
        self.assertIs(combat.get_current_char(), xiaoyu)
        self.assertEqual(luruka.last_perform_end, -1.0)

    def test_scheduler_defers_events_during_switch_and_preserves_boss_broken_handoff(self):
        from src.combat.combat_policy import CombatPolicy
        from src.combat.default_scheduler.rules import AxisRule
        from src.combat.default_scheduler.tags import TAG_BOSS_BROKEN

        combat = make_combat()
        combat.team_manager.observe = Mock(
            return_value=(
                TeamSlot(char_name="Luruka", similarity=1.0),
                TeamSlot(char_name="Starborn", similarity=1.0),
                TeamSlot(char_name="TushanXiaoyu", similarity=1.0),
            )
        )
        self.assertTrue(combat.in_combat())
        luruka, starborn, xiaoyu = combat.chars
        scheduler = DefaultScheduler(combat)
        combat._scheduler = scheduler
        combat.state.set_policy(CombatPolicy(collect_boss=False))
        scheduler._opening = False
        scheduler._rules_loaded = True
        scheduler._axis_rules = [
            AxisRule(
                name="test.broken_to_dps",
                event="boss.broken",
                target=xiaoyu,
                require_tags=(TAG_BOSS_BROKEN,),
                priority=45,
            ),
            AxisRule(
                name="test.stale_luruka",
                event="luruka.stale",
                source_index=luruka.index,
                target=luruka,
                priority=50,
            ),
        ]

        def switch_with_mid_break(target, post_action=None, abort_on_unexpected_switch=False):
            # 切人期间产生旧角色事件与 boss.broken，并触发帧回调
            combat.emit("luruka.stale", source=luruka)
            combat.state.boss = BossState(present=True, broken=True)
            combat.emit("boss.broken")
            scheduler._on_frame()
            combat.task.hud = (True, target.index, 3)
            combat.update_state()
            if post_action is not None:
                post_action(target)
            return target

        with patch.object(combat, "switch_to", side_effect=switch_with_mid_break):
            scheduler.handoffs.execute_switch(starborn, on_switched=scheduler._on_switched)
        self.assertIs(combat.get_current_char(), starborn)

        # 切人确认后再次处理事件：旧角色事件已失效，boss.broken 仍触发交接切到主 C
        with patch.object(
            combat,
            "switch_to",
            side_effect=lambda target, **_: (
                setattr(combat.task, "hud", (True, target.index, 3)),
                combat.update_state(),
                target,
            )[2],
        ):
            scheduler.process_events()
            self.assertTrue(scheduler.apply_pending_switch(starborn))
        self.assertIs(combat.get_current_char(), xiaoyu)

    def test_policy_only_default_scheduler_subclass_consistent_with_and_without_plan_key(self):
        from src.combat.combat_policy import CombatPolicy

        class PolicyOnlyPlan(DefaultScheduler):
            policy = CombatPolicy(auto_break_shield=False)

        combat_explicit = make_combat(meta=META | {"scheduler": PolicyOnlyPlan})
        self.assertTrue(combat_explicit.in_combat())
        self.assertEqual(combat_explicit.plan_key, "")
        sched_explicit = combat_explicit._create_scheduler()
        self.assertTrue(sched_explicit._character_actions)

        combat_plan = make_combat(meta=META | {"scheduler": PolicyOnlyPlan})
        self.assertTrue(combat_plan.in_combat())
        combat_plan.plan_key = "workshop_policy_only"
        sched_plan = combat_plan._create_scheduler()
        self.assertTrue(sched_plan._character_actions)

    def test_event_appended_followup_does_not_mark_perform_end_early(self):
        from src.combat.default_scheduler.actions import PerformResult, act_custom
        from src.combat.default_scheduler.rules import AxisRule

        combat = make_combat()
        combat.team_manager.observe = Mock(
            return_value=(
                TeamSlot(char_name="Luruka", similarity=1.0),
                TeamSlot(char_name="BaseChar", similarity=0.0),
                TeamSlot(char_name="BaseChar", similarity=0.0),
            )
        )
        self.assertTrue(combat.in_combat())
        luruka = combat.chars[0]
        scheduler = DefaultScheduler(combat)
        combat._scheduler = scheduler
        combat.state.set_policy(scheduler.policy)
        scheduler._opening = False
        scheduler._rules_loaded = True
        scheduler._axis_rules = [
            AxisRule(
                name="test.append_followup",
                event="test.trigger_followup",
                source_index=luruka.index,
                switch=False,
                step_mode="append",
                steps=(act_custom(lambda c, b: PerformResult.COMPLETE, name="followup_step"),),
                priority=40,
            ),
        ]
        scheduler._sync_turn_owner(luruka)
        scheduler._start_plan(
            luruka,
            (act_custom(lambda c, b: (b.emit("test.trigger_followup"), PerformResult.COMPLETE)[1], name="last"),),
        )
        scheduler.step()
        self.assertEqual(scheduler.next_action_name(), "followup_step")
        self.assertEqual(luruka.last_perform_end, -1.0)
        with patch.object(scheduler, "_rotate"):
            scheduler.step()
        self.assertGreaterEqual(luruka.last_perform_end, 0.0)

    def test_starborn_and_mitty_unconfirmed_sent_does_not_record_full_cd(self):
        from src.char.mitty import MittyBehavior
        from src.char.starborn import StarbornBehavior

        combat = make_combat()
        combat.team_manager.observe = Mock(
            return_value=(
                TeamSlot(char_name="Starborn", similarity=1.0),
                TeamSlot(char_name="Mitty", similarity=1.0),
                TeamSlot(char_name="BaseChar", similarity=0.0),
            )
        )
        self.assertTrue(combat.in_combat())
        starborn, mitty, _ = combat.chars
        sb = starborn.behavior
        mb = mitty.behavior
        assert isinstance(sb, StarbornBehavior)
        assert isinstance(mb, MittyBehavior)

        with (
            patch.object(starborn, "skill_ready", return_value=True),
            patch.object(starborn, "cast_skill_once", return_value=SkillCastResult.SENT),
        ):
            sb.op_starborn_e()
            sb.op_starborn_r()
        self.assertFalse(combat.state.timers.is_active(("char", starborn.index, "starborn_e_cd")))
        self.assertLessEqual(combat.state.timers.remaining(("char", starborn.index, "starborn_r_used")), 8.5)

        combat.task.hud = (True, mitty.index, 3)
        combat.update_state()
        with (
            patch.object(mitty, "skill_ready", return_value=True),
            patch.object(mitty, "cast_skill_once", return_value=SkillCastResult.SENT),
        ):
            mb.op_mitty_e()
            mb.op_mitty_r()
        self.assertFalse(combat.state.timers.is_active(("char", mitty.index, "mitty_e_cd")))
        self.assertFalse(combat.state.timers.is_active(("char", mitty.index, "mitty_charged")))
        self.assertLessEqual(combat.state.timers.remaining(("char", mitty.index, "mitty_r_buff")), 8.5)

    def test_ruby_and_xiaoyu_use_active_time_when_track_timers_disabled(self):
        from src.char.ruby import RubyBehavior
        from src.char.tushan_xiaoyu import TushanXiaoyuBehavior
        from src.combat.combat_policy import CombatPolicy
        from src.combat.default_scheduler.actions import PerformResult

        combat = make_combat()
        combat.team_manager.observe = Mock(
            return_value=(
                TeamSlot(char_name="Ruby", similarity=1.0),
                TeamSlot(char_name="TushanXiaoyu", similarity=1.0),
                TeamSlot(char_name="BaseChar", similarity=0.0),
            )
        )
        self.assertTrue(combat.in_combat())
        combat.state.set_policy(CombatPolicy(track_timers=False))
        ruby, xiaoyu, _ = combat.chars
        rb = ruby.behavior
        xb = xiaoyu.behavior
        assert isinstance(rb, RubyBehavior)
        assert isinstance(xb, TushanXiaoyuBehavior)

        combat.task.now = 10.0
        self.assertEqual(combat.state.clock.now, 0.0)
        # Ruby: started=0.0, now=10.0 -> 超过 duration=1.0 立即退出
        with patch.object(ruby, "wait_action", return_value=True):
            self.assertIs(rb.op_ruby_fire_tick(duration=1.0, started=0.0), PerformResult.COMPLETE)

        # Xiaoyu: started=0.0, now=10.0 -> 超过 10s 立即退出
        combat.task.hud = (True, xiaoyu.index, 3)
        combat.update_state()
        self.assertIs(xb.op_xiaoyu_charge_tick(started=0.0), PerformResult.COMPLETE)

        # update_snapshot 与 ruby_ammo 节流在 track_timers=False 时统一使用 active_time()
        import numpy as np

        from src.combat.default_scheduler.vision.ruby_ammo import RUBY_AMMO_SNAPSHOT_KEY, update_ruby_ammo_vision

        combat.task.hud = (True, ruby.index, 3)
        combat.update_state()
        scheduler = DefaultScheduler(combat)
        combat._scheduler = scheduler
        frame1 = np.zeros((1, 1, 3), dtype=np.uint8)
        frame2 = np.zeros((1, 1, 3), dtype=np.uint8)
        with patch("src.combat.default_scheduler.vision.ruby_ammo.sample_ammo", side_effect=[6, 4]) as sample:
            self.assertEqual(update_ruby_ammo_vision(scheduler, frame1), 6)
            snap1 = scheduler.get_snapshot(RUBY_AMMO_SNAPSHOT_KEY)
            self.assertIsNotNone(snap1)
            assert snap1 is not None
            self.assertEqual(snap1.timestamp, 10.0)
            combat.task.now = 10.5
            self.assertEqual(update_ruby_ammo_vision(scheduler, frame2), 4)
            snap2 = scheduler.get_snapshot(RUBY_AMMO_SNAPSHOT_KEY)
            self.assertIsNotNone(snap2)
            assert snap2 is not None
            self.assertEqual(snap2.timestamp, 10.5)
        self.assertEqual(sample.call_count, 2)

    def test_metsa_behavior_buff_duration_and_cathbelle_n4_timeout_gate(self):
        from src.char.cathbelle import CathbelleBehavior
        from src.char.metsa import Metsa, MetsaBehavior

        self.assertEqual(MetsaBehavior.BUFF_DURATION, 24.0)
        self.assertEqual(Metsa.BUFF_DURATION, 24.0)

        combat = make_combat()
        combat.team_manager.observe = Mock(
            return_value=(
                TeamSlot(char_name="Cathbelle", similarity=1.0),
                TeamSlot(char_name="BaseChar", similarity=0.0),
                TeamSlot(char_name="BaseChar", similarity=0.0),
            )
        )
        self.assertTrue(combat.in_combat())
        cath = combat.chars[0]
        beh = cath.behavior
        assert isinstance(beh, CathbelleBehavior)
        combat.task.now += CathbelleBehavior.MAX_FIELD_DURATION + 1.0
        n4_steps = [s for s in beh.plan_actions() if s.name.startswith("cathbelle_n4_heavy3")]
        self.assertEqual(len(n4_steps), 5)
        self.assertTrue(all(s.condition is not None and not s.condition(combat, beh) for s in n4_steps))


if __name__ == "__main__":
    unittest.main()
