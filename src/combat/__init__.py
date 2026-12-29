from typing import TYPE_CHECKING

from src.char.base_char import BaseChar, SkillCastResult, SwitchPriority
from src.combat.base_scheduler import BaseScheduler
from src.combat.char_factory import CharFactory, CharSpec
from src.combat.combat_events import (
    CombatEvent,
    EventQueue,
    InterruptKind,
    PreemptBlockedError,
    PreemptRequest,
)
from src.combat.combat_policy import CombatPolicy
from src.combat.combat_state import CombatOutcome, CombatResult, CombatState, SlotState
from src.combat.combat_timers import CombatClock, CombatTimers, TimerEntry
from src.combat.flash_response import FlashDefenseMonitor, FlashResponse, FlashSignal, FlashSignalKind

__all__ = [
    "META",
    "BaseChar",
    "BaseScheduler",
    "CharDeadException",
    "CharFactory",
    "CharSpec",
    "Combat",
    "CombatClock",
    "CombatEvent",
    "CombatOutcome",
    "CombatPolicy",
    "CombatResult",
    "CombatScene",
    "CombatState",
    "CombatTeamError",
    "CombatTimers",
    "DefaultScheduler",
    "EventQueue",
    "FlashDefenseMonitor",
    "FlashResponse",
    "FlashSignal",
    "FlashSignalKind",
    "InterruptKind",
    "NotInCombatException",
    "PreemptBlockedError",
    "PreemptRequest",
    "SkillCastResult",
    "SlotState",
    "SwitchPriority",
    "SwitchTimeoutException",
    "TeamManager",
    "TimerEntry",
]


# 直接导入角色模块时，避免在角色类尚未定义时扫描并初始化队伍。
if TYPE_CHECKING:
    from src.combat.combat import (
        CharDeadException,
        Combat,
        CombatScene,
        CombatTeamError,
        NotInCombatException,
        SwitchTimeoutException,
    )
    from src.combat.default_scheduler import DefaultScheduler
    from src.combat.meta import META
    from src.combat.team_manager import TeamManager


def __getattr__(name: str):
    if name in (
        "CharDeadException",
        "Combat",
        "CombatScene",
        "CombatTeamError",
        "NotInCombatException",
        "SwitchTimeoutException",
    ):
        import src.combat.combat as module

        return getattr(module, name)
    if name in ("DefaultScheduler",):
        import src.combat.default_scheduler as module

        return getattr(module, name)
    if name in ("META",):
        import src.combat.meta as module

        return getattr(module, name)
    if name in ("TeamManager",):
        import src.combat.team_manager as module

        return getattr(module, name)
    raise AttributeError(name)
