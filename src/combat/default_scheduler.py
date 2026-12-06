"""Compatibility import for existing combat plans."""

from src.combat.event_scheduler import EventDrivenScheduler as DefaultScheduler

__all__ = ["DefaultScheduler"]
