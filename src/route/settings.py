"""Automatic world-level helpers for routes, patrols, and shiny handoff."""

from __future__ import annotations

from contextlib import nullcontext

from ok.task.exceptions import FinishedException, TaskDisabledException

from src.core.base_mixin.map_mixin import MapMixin
from src.core.route_settings import auto_world_level_enabled, target_world_level
from src.interaction.key import InputReleaseError
from src.interaction.mouse import InputFocusError


def subroute_teleport_world_level(task):
    """Apply the configured world level during subroute start teleports when enabled."""
    if not auto_world_level_enabled() or not isinstance(task, MapMixin):
        return nullcontext()
    return task.teleport_world_level(target_world_level(), best_effort=True)


def try_max_world_level_for_shiny(task) -> None:
    """Try the highest unlocked level before handoff, without blocking capture on failure."""
    if not auto_world_level_enabled():
        return
    # Map frames must not trigger another shiny alert during the switch.
    scheduler = task.scheduler
    try:
        task.scheduler = None
        level = task.set_max_world_level()
    except (TaskDisabledException, FinishedException, InputReleaseError, InputFocusError):
        raise
    except Exception as exc:
        detail = " ".join(str(exc).split())[:300]
        reason = detail or type(exc).__name__
        task.log_warning(task.tr("发现闪光奇波，但未能自动调整至最高世界等级：{error}").format(error=reason))
        return
    finally:
        task.scheduler = scheduler
    if level is not None:
        task.log_info(task.tr("发现闪光奇波，已将世界等级调整至最高可用等级（{level} 级）。").format(level=level))
