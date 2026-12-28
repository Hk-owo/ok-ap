"""GAS 风格 GameplayEffect（效应）与 EffectManager：统一管理 Buff、铺场标记、TTL 与状态同步。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from threading import RLock
from typing import TYPE_CHECKING

from .tags import TagContainer, tag_matches

if TYPE_CHECKING:
    from src.char.behavior import BaseBehavior
    from src.combat.combat import Combat


class EffectPolicy(StrEnum):
    INSTANT = "instant"
    DURATION = "duration"
    WHILE_ACTIVE = "while_active"


class StackPolicy(StrEnum):
    REFRESH = "refresh"
    MAX = "max"
    EXTEND = "extend"
    STACK = "stack"


@dataclass(frozen=True)
class GameplayEffect:
    """声明式战斗效应：一次施加同时维护层级 Tag、团队计时与黑板时序事件。"""

    name: str
    policy: EffectPolicy = EffectPolicy.DURATION
    duration: float = 0.0
    granted_tags: tuple[str, ...] = ()
    remove_tags: tuple[str, ...] = ()
    buff_timer: tuple[str, float] | None = None
    events: tuple[tuple[str, float], ...] = ()
    stacking: StackPolicy = StackPolicy.REFRESH
    max_stacks: int = 1


@dataclass
class ActiveEffect:
    spec: GameplayEffect
    applied_at: float
    expires_at: float | None
    stacks: int = 1


class EffectManager:
    """管理当前活跃的 GameplayEffect，驱动 TagContainer 与底层计时器同步过期。"""

    def __init__(self, tags: TagContainer | None = None) -> None:
        self.tags = tags if tags is not None else TagContainer()
        self._active: dict[str, ActiveEffect] = {}
        self._lock = RLock()

    def apply(
        self,
        effect: GameplayEffect,
        now: float,
        *,
        combat: Combat | None = None,
        behavior: BaseBehavior | None = None,
    ) -> ActiveEffect | None:
        with self._lock:
            if effect.remove_tags:
                # 强制清掉匹配段前缀的所有引用。同步裁剪授权，避免过期时再扣新引用。
                self.tags.remove_all(*effect.remove_tags)
                for key, active in list(self._active.items()):
                    granted = active.spec.granted_tags
                    kept = tuple(t for t in granted if not any(tag_matches(t, p) for p in effect.remove_tags))
                    if kept == granted:
                        continue
                    if kept:
                        active.spec = replace(active.spec, granted_tags=kept)
                    else:
                        del self._active[key]

            if effect.buff_timer is not None and combat is not None and combat.state.policy.track_timers:
                buff_name, buff_dur = effect.buff_timer
                if buff_name and buff_dur > 0:
                    combat.state.timers.set(("team", buff_name), buff_dur)

            if behavior is not None:
                for ev_name, ttl in effect.events:
                    behavior.emit(ev_name, _ttl=ttl if ttl > 0 else None)

            if effect.policy is EffectPolicy.INSTANT:
                return None

            expires_at = (now + effect.duration) if effect.policy is EffectPolicy.DURATION else None
            existing = self._active.get(effect.name)
            if existing is None:
                active_eff = ActiveEffect(spec=effect, applied_at=now, expires_at=expires_at, stacks=1)
                self._active[effect.name] = active_eff
                if effect.granted_tags:
                    self.tags.add(*effect.granted_tags)
                return active_eff

            # 同名效果重新施加时恢复曾被部分驱散的授权。
            if existing.spec.granted_tags != effect.granted_tags:
                self.tags.remove(*existing.spec.granted_tags)
                self.tags.add(*effect.granted_tags)
                existing.spec = effect
            if expires_at is not None and existing.expires_at is not None:
                if effect.stacking is StackPolicy.MAX:
                    existing.expires_at = max(existing.expires_at, expires_at)
                elif effect.stacking is StackPolicy.EXTEND:
                    existing.expires_at = max(existing.expires_at, now) + effect.duration
                else:
                    existing.expires_at = expires_at
            else:
                existing.expires_at = expires_at

            if effect.stacking is StackPolicy.STACK and existing.stacks < effect.max_stacks:
                existing.stacks += 1
            existing.applied_at = now
            return existing

    def sync_while_active(self, name: str, active: bool, granted_tags: tuple[str, ...], now: float) -> None:
        """同步实时状态型效应（如 State.Boss.Broken），状态消失时自动撤销其标签。"""
        with self._lock:
            if active:
                if name not in self._active:
                    spec = GameplayEffect(name=name, policy=EffectPolicy.WHILE_ACTIVE, granted_tags=granted_tags)
                    self._active[name] = ActiveEffect(spec=spec, applied_at=now, expires_at=None, stacks=1)
                    if granted_tags:
                        self.tags.add(*granted_tags)
            else:
                self._deactivate_locked(name)

    def _deactivate_locked(self, name: str) -> None:
        removed = self._active.pop(name, None)
        if removed is not None and removed.spec.granted_tags:
            self.tags.remove(*removed.spec.granted_tags)

    def remove(self, name: str) -> None:
        with self._lock:
            self._deactivate_locked(name)

    def tick(self, now: float) -> None:
        """按逻辑时钟清理已过期的 DURATION 效应并自动卸载其授予标签。"""
        with self._lock:
            expired = [
                name for name, eff in self._active.items() if eff.expires_at is not None and now > eff.expires_at
            ]
            for name in expired:
                self._deactivate_locked(name)

    def is_active(self, name: str, now: float) -> bool:
        self.tick(now)
        with self._lock:
            return name in self._active

    def stacks(self, name: str, now: float) -> int:
        self.tick(now)
        with self._lock:
            eff = self._active.get(name)
            return 0 if eff is None else eff.stacks

    def clear(self) -> None:
        with self._lock:
            for name in list(self._active):
                self._deactivate_locked(name)
