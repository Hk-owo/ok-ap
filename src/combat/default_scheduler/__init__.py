from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .scheduler import DefaultScheduler

__all__ = ["DefaultScheduler"]


def __getattr__(name: str):
    if name == "DefaultScheduler":
        from .scheduler import DefaultScheduler

        return DefaultScheduler
    raise AttributeError(name)
