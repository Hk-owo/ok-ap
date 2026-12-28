"""GAS 风格层级标签系统（GameplayTag / TagContainer / TagQuery）。

支持点分层级前缀匹配（如查询 "Action.Warmup" 自动匹配 "Action.Warmup.Replaceable"）
与引用计数（嵌套上下文重复挂载/卸载同一标签互不干扰）。
"""

from __future__ import annotations

from collections.abc import Generator, Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from threading import RLock

# 常用层级标签常量
TAG_BOSS_BROKEN = "State.Boss.Broken"
TAG_BOSS_FURY = "State.Boss.Fury"
TAG_BOSS_CAN_BREAK = "State.Boss.CanBreakShield"

TAG_ACTION_WARMUP = "Action.Warmup"
TAG_ACTION_WARMUP_REPLACEABLE = "Action.Warmup.Replaceable"
TAG_ACTION_SETUP_REPLACEABLE = "Action.Setup.Replaceable"
TAG_ACTION_BURST = "Action.Burst"
TAG_ACTION_NO_BREAK_INSERT = "Action.Burst.NoBreakInsert"
TAG_ACTION_OPEN_SPEND = "Action.Burst.OpenSpend"
TAG_ACTION_REFILL_E = "Action.Skill.RefillE"
TAG_ACTION_PARRY_COUNTER = "Action.Counter.Parry"
TAG_ACTION_FINISHER = "Action.Finisher"

TAG_BLOCK_SWITCH = "Block.Switch"
TAG_BLOCK_PREEMPT = "Block.Preempt"
TAG_BLOCK_FLASH = "Block.FlashPreempt"


def tag_matches(tag: str, prefix: str) -> bool:
    """按点分段边界判断 tag 是否匹配 prefix（严格段前缀，避免 'Action.Warm' 误匹配 'Action.Warmup'）。"""
    if tag == prefix:
        return True
    return tag.startswith(prefix) and len(tag) > len(prefix) and tag[len(prefix)] == "."


def any_tag_matches(tags: Iterable[str], prefix: str) -> bool:
    return any(tag_matches(tag, prefix) for tag in tags)


@dataclass(frozen=True)
class TagQuery:
    """GAS 风格标签查询：同时支持必须包含、任一包含与阻塞排除。"""

    require_all: tuple[str, ...] = ()
    require_any: tuple[str, ...] = ()
    block_any: tuple[str, ...] = ()

    def matches(self, container: TagContainer | Iterable[str]) -> bool:
        if isinstance(container, TagContainer):
            if self.require_all and not container.has_all(self.require_all):
                return False
            if self.require_any and not container.has_any(self.require_any):
                return False
            return not (self.block_any and container.has_any(self.block_any))
        held = tuple(container)
        if self.require_all and not all(any_tag_matches(held, req) for req in self.require_all):
            return False
        if self.require_any and not any(any_tag_matches(held, req) for req in self.require_any):
            return False
        return not (self.block_any and any(any_tag_matches(held, blk) for blk in self.block_any))


class TagContainer:
    """线程安全、带引用计数的层级标签容器。"""

    def __init__(self) -> None:
        self._counts: dict[str, int] = {}
        self._lock = RLock()

    def add(self, *tags: str) -> None:
        with self._lock:
            for tag in tags:
                if tag:
                    self._counts[tag] = self._counts.get(tag, 0) + 1

    def remove(self, *tags: str) -> None:
        with self._lock:
            for tag in tags:
                cur = self._counts.get(tag, 0)
                if cur <= 1:
                    self._counts.pop(tag, None)
                else:
                    self._counts[tag] = cur - 1

    def remove_all(self, *tags: str) -> None:
        """强制清除指定标签（忽略引用计数，也支持按父前缀批量清除）。"""
        with self._lock:
            for prefix in tags:
                to_drop = [t for t in self._counts if tag_matches(t, prefix)]
                for t in to_drop:
                    self._counts.pop(t, None)

    def set_present(self, tag: str, active: bool) -> None:
        """幂等设置二值状态标签（适合与 HUD/Boss 状态同步）。"""
        with self._lock:
            if active:
                if self._counts.get(tag, 0) == 0:
                    self._counts[tag] = 1
            else:
                self._counts.pop(tag, None)

    def count(self, tag: str) -> int:
        with self._lock:
            return self._counts.get(tag, 0)

    def has(self, prefix: str) -> bool:
        with self._lock:
            if prefix in self._counts:
                return True
            return any(tag_matches(t, prefix) for t in self._counts)

    def has_all(self, prefixes: Iterable[str]) -> bool:
        with self._lock:
            return all(self.has(p) for p in prefixes)

    def has_any(self, prefixes: Iterable[str]) -> bool:
        with self._lock:
            return any(self.has(p) for p in prefixes)

    def has_none(self, prefixes: Iterable[str]) -> bool:
        return not self.has_any(prefixes)

    def matches(self, query: TagQuery) -> bool:
        return query.matches(self)

    def snapshot(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._counts)

    def clear(self) -> None:
        with self._lock:
            self._counts.clear()

    @contextmanager
    def scoped(self, *tags: str) -> Generator[None]:
        """RAII 标签作用域：进入时挂载，无论正常返回还是异常退出均自动卸载。"""
        if tags:
            self.add(*tags)
        try:
            yield
        finally:
            if tags:
                self.remove(*tags)

    def __len__(self) -> int:
        with self._lock:
            return len(self._counts)

    def __bool__(self) -> bool:
        with self._lock:
            return bool(self._counts)
