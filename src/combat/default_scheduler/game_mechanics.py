"""游戏级通用机制原语：共享星携冷却、元素印记预留与统一技能冷却/退避视图。

只承接跨角色、跨队伍复用的游戏规则，不包含具体队伍轮换或连招配比。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.char.cooldowns import ENTRY_SKILL_CDS, EXIT_SKILL_CDS

if TYPE_CHECKING:
    from src.char.base_char import BaseChar
    from src.combat.combat import Combat


@dataclass(frozen=True)
class MarkReservation:
    owner_index: int
    element: str
    minimum: int
    reason: str = ""


class ScopedTimers:
    """使用战斗计时器，关闭跟踪时按当前角色或星携追踪器的本地期限判断。"""

    def __init__(self, combat: Combat) -> None:
        self.combat = combat
        self._deadlines: dict[tuple, float] = {}

    def active(self, key: tuple) -> bool:
        state = self.combat.state
        if state.policy.track_timers:
            return state.timers.is_active(key)
        return state.active and self.combat.task.active_time() < self._deadlines.get(key, -1.0)

    def remaining(self, key: tuple) -> float:
        state = self.combat.state
        if state.policy.track_timers:
            return state.timers.remaining(key)
        if not state.active:
            return 0.0
        return max(0.0, self._deadlines.get(key, -1.0) - self.combat.task.active_time())

    def set(self, key: tuple, duration: float, *, started_at: float | None = None) -> None:
        state = self.combat.state
        now = state.clock.now
        if not state.policy.track_timers:
            self._deadlines[key] = self.combat.task.active_time() + duration
            return
        self._deadlines[key] = (now if started_at is None else started_at) + duration
        # 切人可能在下一帧才被观察到，已过期的星携技不重新计时。
        remaining = duration if started_at is None else self._deadlines[key] - now
        if state.policy.track_timers and (started_at is None or remaining > 0):
            state.timers.set(key, remaining)

    def cancel(self, key: tuple) -> None:
        if self.combat.state.policy.track_timers:
            self.combat.state.timers.cancel(key)
        self._deadlines.pop(key, None)

    def reset_local(self) -> None:
        self._deadlines.clear()


class SwitchSkillTracker:
    """统一维护全队入场/离场星携技（entry/exit）冷却与本次切入触发记录。"""

    def __init__(self, combat: Combat) -> None:
        self.combat = combat
        self._cooldowns = ScopedTimers(combat)
        self._entry_triggered_switch: dict[int, float] = {}
        self._last_observed_switch_in: dict[int, float] = {}

    @staticmethod
    def entry_timer_key(char_index: int) -> tuple[str, int, str]:
        return ("switch_skill", char_index, "entry")

    @staticmethod
    def exit_timer_key(char_index: int) -> tuple[str, int, str]:
        return ("switch_skill", char_index, "exit")

    def entry_ready(self, char_index: int, char_name: str) -> bool:
        return char_name in ENTRY_SKILL_CDS and not self._cooldowns.active(self.entry_timer_key(char_index))

    def exit_ready(self, char_index: int, char_name: str) -> bool:
        return char_name in EXIT_SKILL_CDS and not self._cooldowns.active(self.exit_timer_key(char_index))

    def record_switch(
        self,
        old_char: BaseChar | None,
        new_char: BaseChar | None,
        *,
        at_time: float | None = None,
    ) -> None:
        """在观察到真实切人时统一结算离场与入场星携冷却。"""
        state = self.combat.state
        now = state.clock.now if at_time is None else at_time
        is_opening = now <= state.started_at + 0.05

        if old_char is not None and not is_opening:
            exit_cd = EXIT_SKILL_CDS.get(old_char.char_name)
            if exit_cd and self.exit_ready(old_char.index, old_char.char_name):
                self._cooldowns.set(self.exit_timer_key(old_char.index), exit_cd, started_at=now)

        if new_char is not None:
            switch_in = new_char.last_switch_in_time if new_char.last_switch_in_time >= 0 else now
            if self._last_observed_switch_in.get(new_char.index) == switch_in:
                return
            self._last_observed_switch_in[new_char.index] = switch_in
            entry_cd = ENTRY_SKILL_CDS.get(new_char.char_name)
            if (
                entry_cd
                and switch_in > state.started_at + 0.05
                and self.entry_ready(new_char.index, new_char.char_name)
            ):
                self._cooldowns.set(self.entry_timer_key(new_char.index), entry_cd, started_at=switch_in)
                self._entry_triggered_switch[new_char.index] = switch_in
            else:
                self._entry_triggered_switch[new_char.index] = -1.0

    def entry_triggered_for(self, char_index: int, switch_in_time: float) -> bool:
        if switch_in_time < 0:
            return False
        return self._entry_triggered_switch.get(char_index, -1.0) == switch_in_time

    def clear_entry_trigger(self, char_index: int) -> None:
        self._entry_triggered_switch[char_index] = -1.0

    def reset(self) -> None:
        self._cooldowns.reset_local()
        self._entry_triggered_switch.clear()
        self._last_observed_switch_in.clear()


class MarkReservationBook:
    """共享元素印记预留表：主 C 声明最低保留印记，辅助耗印记前统一查询。"""

    def __init__(self) -> None:
        self._reservations: list[MarkReservation] = []

    def clear(self) -> None:
        self._reservations.clear()

    def clear_owner(self, owner_index: int) -> None:
        self._reservations = [r for r in self._reservations if r.owner_index != owner_index]

    def reserve(self, owner_index: int, element: str, minimum: int, *, reason: str = "") -> None:
        if minimum <= 0:
            return
        self._reservations = [
            r for r in self._reservations if not (r.owner_index == owner_index and r.element == element)
        ]
        self._reservations.append(MarkReservation(owner_index, element, int(minimum), reason))

    def reserved_minimum(self, element: str, *, exclude_owner: int | None = None) -> int:
        return max(
            (
                r.minimum
                for r in self._reservations
                if r.element == element and (exclude_owner is None or r.owner_index != exclude_owner)
            ),
            default=0,
        )

    def would_violate(
        self,
        element: str,
        cost: int,
        *,
        marks: Mapping[str, int],
        exclude_owner: int | None = None,
    ) -> bool:
        req = self.reserved_minimum(element, exclude_owner=exclude_owner)
        if req <= 0 or cost <= 0:
            return False
        return int(marks.get(element, 0)) - cost < req

    def spend_target(self, first: str, second: str, marks: Mapping[str, int]) -> str:
        """与游戏一致：优先消耗数量更多的一类，同量时优先技能描述中的第一类。"""
        return first if int(marks.get(first, 0)) >= int(marks.get(second, 0)) else second

    def would_spend_one_type_violate(
        self,
        first: str,
        second: str,
        cost: int,
        *,
        marks: Mapping[str, int],
        exclude_owner: int | None = None,
    ) -> bool:
        target = self.spend_target(first, second, marks)
        return self.would_violate(target, cost, marks=marks, exclude_owner=exclude_owner)


class SkillStateTracker:
    """统一技能冷却/退避视图：复用 CombatTimers，避免短退避覆盖既有长冷却。"""

    def __init__(self, combat: Combat) -> None:
        self.combat = combat

    @staticmethod
    def cd_key(char_index: int, key: str) -> tuple[str, int, str]:
        return ("skill_cd", char_index, key)

    def mark_cooldown(self, char_index: int, key: str, duration: float, *, mode: str = "max") -> None:
        state = self.combat.state
        if duration <= 0 or not state.policy.track_timers:
            return
        state.timers.set(self.cd_key(char_index, key), duration, mode=mode)

    def is_on_cooldown(self, char_index: int, key: str) -> bool:
        state = self.combat.state
        if not state.policy.track_timers:
            return False
        return state.timers.is_active(self.cd_key(char_index, key))

    def remaining(self, char_index: int, key: str) -> float:
        state = self.combat.state
        if not state.policy.track_timers:
            return 0.0
        return state.timers.remaining(self.cd_key(char_index, key))


class GameMechanics:
    """挂接在 DefaultScheduler 上的游戏级原语容器。"""

    def __init__(self, combat: Combat) -> None:
        self.switch_skills = SwitchSkillTracker(combat)
        self.mark_reserves = MarkReservationBook()
        self.skills = SkillStateTracker(combat)

    def reset(self) -> None:
        self.switch_skills.reset()
        self.mark_reserves.clear()
