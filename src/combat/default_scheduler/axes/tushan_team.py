"""涂山小玉专属队伍轴（HTN 任务分解 + 声明式交接转换表）。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

from src.char.maple import MapleBehavior
from src.char.metsa import MetsaBehavior
from src.char.roles import RoleAmplifyBehavior, RoleEndowBehavior
from src.char.starborn import StarbornBehavior
from src.combat.combat_events import InterruptKind

from ..actions import act_char, act_normal
from ..htn import TaskMethod, TransitionSpec
from ..rules import AxisRule
from ..tags import TAG_BOSS_BROKEN
from .base import TeamAxis

if TYPE_CHECKING:
    from src.char.base_char import BaseChar
    from src.char.behavior import BaseBehavior
    from src.combat.combat import Combat

_EXCLUSIVE_MODES: dict[str, tuple[str, str, str, str, str]] = {
    "maple_metsa": ("mm", "Maple", "tushan.maple_ready", "Metsa", "tushan.metsa_ready"),
    "maple_starborn": ("ms", "Maple", "tushan.maple_ready", "Starborn", "tushan.starborn_ready"),
    "maple_lily": ("ml", "Maple", "tushan.maple_ready", "Lily", "tushan.lily_ready"),
    "lily_starborn": ("ls", "Lily", "tushan.lily_ready", "Starborn", "tushan.starborn_ready"),
}


class TushanXiaoyuTeamAxis(TeamAxis):
    core_character = "TushanXiaoyu"
    priority = 25

    MAX_BOND_STAYS = 1

    def __init__(self, combat: Combat, behaviors: dict[int, BaseBehavior]) -> None:
        super().__init__(combat, behaviors)
        self._mode = self._resolve_mode()
        self._bond_stays: int = 0

    def _ally_has_useful_turn(self, name: str) -> bool:
        char = self.combat.has_char(name)
        if char is None:
            return False
        beh = self.behaviors.get(char.index)
        if isinstance(beh, (MapleBehavior, MetsaBehavior, StarbornBehavior)):
            return beh.has_useful_turn()
        return True

    def _should_xiaoyu_stay_short_axis(self, first_name: str, second_name: str) -> bool:
        core = self._core
        if core is None or not core.is_current_char or self._bond_stays >= self.MAX_BOND_STAYS:
            return False
        if core.turn_elapsed() >= 18.0:
            return False
        # 辅助增益均有效且冷却中（或 Boss 破防中且小玉 R 就绪直接续结缘）时，走小玉短轴不回辅助空铺。
        if not self._ally_has_useful_turn(first_name) and not self._ally_has_useful_turn(second_name):
            return core.skill_ready("r") or self.combat.state.boss.broken
        if self.combat.state.boss.broken and core.skill_ready("r"):
            # 破防期若减防/增益仍有效，优先立刻开 R 吃满破防结缘输出。
            return not self._ally_has_useful_turn(second_name)
        return False

    def _can_preempt_support_on_break(self) -> bool:
        core = self._core
        if core is None or core.is_current_char or not self.combat.state.boss.broken:
            return False
        # 关键减防/增幅已就绪（或梅查减防有效）时，破防允许提前切入小玉爆发。
        if metsa_char := self.combat.has_char("Metsa"):
            metsa = self.behaviors.get(metsa_char.index)
            if isinstance(metsa, MetsaBehavior) and not metsa.has_shred_active():
                return False
        return True

    def max_field_duration_for(self, current: BaseChar) -> float | None:
        if current.char_name != self.core_character:
            return None
        # 最长充能和结缘各 10 秒，另留技能及收尾时间。
        return 24.0 if self._mode in _EXCLUSIVE_MODES else 15.0

    @classmethod
    def matches(cls, combat: Combat, behaviors: dict[int, BaseBehavior]) -> bool:
        return combat.has_char("TushanXiaoyu") is not None

    def _resolve_mode(self) -> str:
        for mode, (_, first, _, second, _) in _EXCLUSIVE_MODES.items():
            if self.combat.has_char(first) is not None and self.combat.has_char(second) is not None:
                return mode
        return "generic_roles"

    def choose_opener(self) -> BaseChar | None:
        if self._mode in _EXCLUSIVE_MODES:
            return self.combat.has_char(_EXCLUSIVE_MODES[self._mode][1])
        allies = self._allies_sorted()
        return allies[0].char if allies else self._core.char if self._core else None

    def get_htn_methods(self) -> Sequence[TaskMethod]:
        if self._mode == "generic_roles":
            return ()
        return (
            self._support_method(
                "tushan.maple",
                "Maple",
                RoleAmplifyBehavior,
                "tushan.maple_ready",
                lambda b: cast(MapleBehavior, b).setup_steps(),
                setup_skills=("e", "r"),
            ),
            self._support_method(
                "tushan.metsa",
                "Metsa",
                RoleEndowBehavior,
                "tushan.metsa_ready",
                lambda b: cast(MetsaBehavior, b).setup_steps(),
                setup_skills=("e", "r"),
            ),
            self._support_method(
                "tushan.starborn",
                "Starborn",
                RoleAmplifyBehavior,
                "tushan.starborn_ready",
                lambda b: (
                    self._skill("q", "starborn_q", hold_cast=True),
                    act_char(
                        "starborn_e",
                        uninterruptible=True,
                        interrupt_block=InterruptKind.PREEMPT,
                        condition=lambda c2, b2: b2.skill_ready("e"),
                        on_fail="skip",
                        name="starborn_e",
                    ),
                    act_char(
                        "starborn_r",
                        uninterruptible=True,
                        interrupt_block=InterruptKind.PREEMPT,
                        condition=lambda c2, b2: b2.skill_ready("r"),
                        on_fail="skip",
                        name="starborn_r",
                    ),
                    act_normal(2, on_fail="skip", name="starborn_normal"),
                    act_char("starborn_mark_outro", on_fail="skip", name="starborn_outro"),
                ),
                event_ttl=10.0,
                setup_skills=("e", "r"),
            ),
            self._support_method(
                "tushan.lily",
                "Lily",
                RoleAmplifyBehavior,
                "tushan.lily_ready",
                lambda b: (
                    *self._skills("lily", "req", hold_cast=True),
                    act_normal(2, on_fail="skip", name="lily_normal"),
                    self._hold(0.6, "lily_heavy", settle=0.2),
                ),
                setup_skills=("e", "r"),
            ),
        )

    def get_axis_rules(self) -> Sequence[AxisRule]:
        if self._mode in _EXCLUSIVE_MODES:
            tag, first_name, first_ev, second_name, second_ev = _EXCLUSIVE_MODES[self._mode]
            first = self._member(first_name)
            second = self._member(second_name)
            assert self._core is not None
            staying_this_event = False

            def _should_stay(c, e) -> bool:
                nonlocal staying_this_event
                staying_this_event = self._should_xiaoyu_stay_short_axis(first_name, second_name)
                return staying_this_event

            def _not_staying() -> bool:
                return not staying_this_event and not self._should_xiaoyu_stay_short_axis(first_name, second_name)

            def _left_xiaoyu(_char: BaseChar) -> None:
                self._bond_stays = 0

            stay_short = AxisRule(
                name=f"tushan.{tag}_xiaoyu_stay_short",
                event="tushan.bond_done",
                source_index=self._core.index,
                condition=_should_stay,
                action=lambda c, e: setattr(self, "_bond_stays", self._bond_stays + 1),
                switch=False,
                stay=True,
                consume_events=("tushan.bond_done", "role.dps_done"),
                priority=45,
            )
            broken_early = self._switch_rule(
                f"tushan.{tag}_broken_to_xiaoyu",
                "boss.broken",
                self._core.char,
                consume=("boss.broken", first_ev, second_ev),
                require_tags=(TAG_BOSS_BROKEN,),
                condition=lambda c, e: self._can_preempt_support_on_break(),
                priority=45,
            )
            specs = (
                TransitionSpec(
                    f"tushan.{tag}_{first_name.lower()}_to_{second_name.lower()}",
                    first_ev,
                    first_name,
                    second_name,
                    priority=42,
                    when=lambda: self._ally_has_useful_turn(second_name),
                    extra_consume=(first.DONE_EVENT,),
                ),
                TransitionSpec(
                    f"tushan.{tag}_{first_name.lower()}_to_xiaoyu_fallback",
                    first_ev,
                    first_name,
                    "TushanXiaoyu",
                    priority=35,
                    extra_consume=(first.DONE_EVENT,),
                ),
                TransitionSpec(
                    f"tushan.{tag}_{second_name.lower()}_to_xiaoyu",
                    second_ev,
                    second_name,
                    "TushanXiaoyu",
                    extra_consume=(second.DONE_EVENT,),
                ),
                TransitionSpec(
                    f"tushan.{tag}_xiaoyu_to_{first_name.lower()}",
                    "tushan.bond_done",
                    "TushanXiaoyu",
                    first_name,
                    priority=42,
                    when=lambda: _not_staying() and self._ally_has_useful_turn(first_name),
                    post_action=_left_xiaoyu,
                    extra_consume=("role.dps_done",),
                ),
                TransitionSpec(
                    f"tushan.{tag}_xiaoyu_to_{second_name.lower()}_short",
                    "tushan.bond_done",
                    "TushanXiaoyu",
                    second_name,
                    priority=40,
                    when=lambda: _not_staying() and self._ally_has_useful_turn(second_name),
                    post_action=_left_xiaoyu,
                    extra_consume=("role.dps_done",),
                ),
                TransitionSpec(
                    f"tushan.{tag}_xiaoyu_to_{first_name.lower()}_fallback",
                    "tushan.bond_done",
                    "TushanXiaoyu",
                    first_name,
                    priority=35,
                    when=_not_staying,
                    post_action=_left_xiaoyu,
                    extra_consume=("role.dps_done",),
                ),
                TransitionSpec(
                    f"tushan.{tag}_xiaoyu_to_{second_name.lower()}_fallback",
                    "tushan.bond_done",
                    "TushanXiaoyu",
                    second_name,
                    priority=30,
                    when=_not_staying,
                    post_action=_left_xiaoyu,
                    extra_consume=("role.dps_done",),
                ),
            )
            return (*self._disabled_ally_rules(), broken_early, stay_short, *self._compile_transitions(specs))
        return (
            *self._disabled_ally_rules(),
            *self._build_generic_role_rules(prefix="tushan", core_event="tushan.bond_done", dual_dps_mode="relay"),
        )
