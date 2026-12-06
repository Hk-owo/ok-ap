from dataclasses import dataclass


@dataclass(frozen=True)
class CombatPolicy:
    """本场自动动作和状态采集。None 表示沿用宿主的自动动作设置。"""

    auto_dodge: bool | None = None
    auto_parry: bool | None = None
    auto_lock: bool | None = None
    auto_break_shield: bool = False
    allow_preempt: bool = True
    collect_boss: bool = True
    collect_element_marks: bool = True
    collect_buff_icons: bool = True
    collect_skill_cooldowns: bool = True
    collect_events: bool = True
    track_timers: bool = True
