# 自动战斗时间与定时器方案（CombatClock + dict 原地覆盖）

## 1. 背景与现状问题

目前自动战斗子系统（`src/combat/`、`src/char/`）在冷却与持续时间管理上存在以下问题：

1. **冻结补偿机制实际空转**
   `Combat`（`src/combat/combat.py`）和 `BaseChar`（`src/char/base_char.py`）定义了 `add_freeze_duration()` 与 `time_elapsed_accounting_for_freeze()`，但全仓库目前没有任何调用方实际写入 `freeze_durations`。`time_elapsed_accounting_for_freeze()` 实际退化为普通的 `active_time() - start`；且区间边界（`start < since`）与 `FREEZE_HISTORY_WINDOW = 60.0` 裁剪逻辑在交叠或长跨度场景下也存在漏算风险。
2. **局部计时未做演出冻结补偿**
   角色内部的驻场与窗口计时（如 `RoleAssault.FIELD_DURATION = 8.0`、涂山小玉 `burst_until = now + 6.0`）直接基于裸 `self.task.active_time()`。在全屏大招演出或切人动画期间，逻辑时钟仍在走表，导致有效时间被消耗。
3. **动作阻塞导致局部时间基准不一致**
   部分角色循环中混用了动作前的 `now` 与动作结束后的 `self.task.active_time()`（例如 `hold_attack(0.65)` 后仍用阻塞前的 `now` 计算下一次重击间隔），造成实际节拍受动作时长影响。
4. **为什么不选时间堆（`heapq`）或完整时间轮**
   - 战斗中活跃 Buff、切人冷却与动作节拍通常不超过 10~20 个，不需要时间轮或堆面向海量定时器的复杂度；
   - `heapq` 不支持 $O(\log n)$ 随机定位修改/删除堆中节点，面对涂山小玉折扇进度每帧重算 `expected_end` 这类**高频动态刷新**需求时，容易产生大量作废节点或需要频繁重建堆。

---

## 2. 方案概述

采用 **「可冻结逻辑时钟（`CombatClock`） + `dict` 原地覆盖 + 每帧扫描清理（`CombatTimers`）」**：

- **统一时钟源**：基于 `task.active_time()` 累加，仅在“确认在战斗中且未因演出遮挡 HUD”时推进 `clock.now`，将任务暂停与动画冻结统一收口到单点。
- **原地覆盖**：以语义化元组 Key 索引 `dict[Hashable, TimerEntry]`，刷新、续期、取消均为 $O(1)$ 原地操作，无僵尸节点。
- **帧扫清理**：在 `Combat` 每帧更新状态时扫描到期条目并触发清理/回调。
- **视觉校准优先**：`skill_ready`、小玉折扇、首领破盾等可从 HUD 直接读取的状态仍作为硬真相源，用于校准或提前取消定时器。

---

## 3. 核心模块设计

建议新增 `src/combat/combat_timers.py`：

```python
from __future__ import annotations

from dataclasses import dataclass
from math import inf, nextafter
from typing import Callable, Hashable


class CombatClock:
    """可冻结的战斗逻辑时钟。

    - 底层读取 task.active_time()，自动继承任务暂停冻结。
    - 仅在战斗进行中且未处于演出冻结（如 HUD 不可见）时推进逻辑时间。
    """

    def __init__(self, active_time_fn: Callable[[], float]) -> None:
        self._active_time = active_time_fn
        self.now: float = 0.0
        self._last_raw: float | None = None
        self._frozen: bool = False

    def reset(self) -> None:
        self.now = 0.0
        self._last_raw = self._active_time()
        self._frozen = False

    def advance(self, *, frozen: bool) -> float:
        """每帧推进一次逻辑时钟。"""
        raw = self._active_time()
        if self._last_raw is None:
            self._last_raw = raw
            self._frozen = frozen
            return self.now

        dt = max(0.0, raw - self._last_raw)
        self._last_raw = raw

        # 仅当上一帧与当前帧均未冻结时才累加 dt，避免恢复首帧把整段演出耗时补加上去
        if not self._frozen and not frozen:
            self.now += dt
        self._frozen = frozen
        return self.now


@dataclass
class TimerEntry:
    expires_at: float
    interval: float | None = None
    version: int = 0
    on_expire: Callable[[], None] | None = None


class CombatTimers:
    """基于 dict 原地覆盖 + 帧扫的轻量定时器管理器。"""

    def __init__(self, clock: CombatClock) -> None:
        self._clock = clock
        self._entries: dict[Hashable, TimerEntry] = {}
        self._next_version: int = 0

    def _alloc_version(self) -> int:
        version = self._next_version
        self._next_version += 1
        return version

    def set(
        self,
        key: Hashable,
        duration: float,
        *,
        interval: float | None = None,
        on_expire: Callable[[], None] | None = None,
        mode: str = "replace",  # "replace" | "max" | "extend"
    ) -> float:
        """按相对时长设置或刷新定时器。"""
        duration = max(0.0, duration)
        target = self._clock.now + duration
        existing = self._entries.get(key)
        if existing is not None:
            if mode == "max":
                target = max(existing.expires_at, target)
            elif mode == "extend":
                target = max(existing.expires_at, self._clock.now) + duration
        return self.set_until(key, target, interval=interval, on_expire=on_expire)

    def set_until(
        self,
        key: Hashable,
        expires_at: float,
        *,
        interval: float | None = None,
        on_expire: Callable[[], None] | None = None,
    ) -> float:
        """按绝对逻辑时间原地覆盖（适用于视觉进度动态重算）。"""
        entry = self._entries.get(key)
        if entry is None:
            self._entries[key] = TimerEntry(
                expires_at=expires_at,
                interval=interval,
                version=self._alloc_version(),
                on_expire=on_expire,
            )
        else:
            entry.expires_at = expires_at
            entry.interval = interval
            entry.version = self._alloc_version()
            if on_expire is not None:
                entry.on_expire = on_expire
        return expires_at

    def cas_set(
        self,
        key: Hashable,
        expected_version: int,
        new_expires_at: float,
        *,
        interval: float | None = None,
        on_expire: Callable[[], None] | None = None,
    ) -> bool:
        """仅在条目存在且版本号匹配时原地更新，防止旧快照覆写。"""
        entry = self._entries.get(key)
        if entry is None or entry.version != expected_version:
            return False
        entry.expires_at = new_expires_at
        if interval is not None:
            entry.interval = interval
        if on_expire is not None:
            entry.on_expire = on_expire
        entry.version = self._alloc_version()
        return True

    def is_active(self, key: Hashable) -> bool:
        entry = self._entries.get(key)
        return entry is not None and entry.expires_at > self._clock.now

    def remaining(self, key: Hashable) -> float:
        entry = self._entries.get(key)
        if entry is None:
            return 0.0
        return max(0.0, entry.expires_at - self._clock.now)

    def cancel(self, key: Hashable) -> bool:
        return self._entries.pop(key, None) is not None

    def clear_prefix(self, prefix: tuple[Hashable, ...]) -> None:
        """按元组 Key 前缀批量清理（例如切出角色时清理其局部 action 节拍）。"""
        n = len(prefix)
        to_remove = [
            k for k in self._entries
            if isinstance(k, tuple) and len(k) >= n and k[:n] == prefix
        ]
        for k in to_remove:
            self._entries.pop(k, None)

    def clear(self) -> None:
        self._entries.clear()

    def tick(self) -> None:
        """每帧扫描到期条目；先收集 Key 并二次复核截止时间，防止回调期间修改导致误删。"""
        now = self._clock.now
        due_keys = [k for k, v in self._entries.items() if v.expires_at <= now]
        for key in due_keys:
            entry = self._entries.get(key)
            if entry is None or entry.expires_at > now:
                continue

            callback = entry.on_expire
            if entry.interval is None:
                self._entries.pop(key, None)
            else:
                steps = int((now - entry.expires_at) // entry.interval) + 1
                next_at = entry.expires_at + steps * entry.interval
                if next_at <= now:
                    next_at = max(now + entry.interval, nextafter(now, inf))
                entry.expires_at = next_at
                entry.version = self._alloc_version()

            if callback is not None:
                callback()
```

---

## 4. 与现有战斗模块集成

### 4.1 `CombatState`（`src/combat/combat_state.py`）
- 在 `CombatState` 中持有 `clock: CombatClock` 与 `timers: CombatTimers`。
- 在 `reset_team()` 及脱战结束时调用 `clock.reset()` 与 `timers.clear()`。
- 逐步下线原 `freeze_durations` 列表及基于它的历史窗口计算。

### 4.2 `Combat`（`src/combat/combat.py`）
- **单点推进与帧扫**：在 `Combat.update_state(frame)`（覆盖 `combat.frames()` 与 `char.action_frames()` 的帧路径）中：
  ```python
  in_team, index, count = self.team_manager.team_state(frame)
  hud_visible = in_team and count == len(self.chars) and 0 <= index < count
  self.state.clock.advance(frozen=not hud_visible)
  self.state.timers.tick()
  ```
- **切人冷却收口**：
  - 确认切人时，为切出槽位设置冷却：`self.state.timers.set(("switch_cd", out_index), self.switch_cd)`；
  - `on_switch_cooldown(char)` 简化为：`return self.state.timers.is_active(("switch_cd", char.index))`。

---

## 5. Key 命名与生命周期约定

统一使用语义化元组作为 Key，避免字符串拼接冲突：

| 类别 | Key 格式 | 说明与清理时机 |
|---|---|---|
| 切人冷却 | `("switch_cd", slot_index)` | 切出时设置，到期或脱战清理 |
| 角色 Buff / 窗口 | `("buff", slot_index, name)` | 如 `("buff", i, "bond")`；切人时保留以便后台继续计时，脱战清空 |
| 驻场窗口 | `("field", slot_index)` | 如 `RoleAssault` 驻场时长；切出或脱战清理 |
| 连招 / 动作节拍 | `("action", slot_index, name)` | 如 `heavy_cd`、`attack_cd`、`skill_check_r`；切出时可按 `clear_prefix(("action", slot_index))` 批量清理 |

---

## 6. 典型场景改造示例

### 6.1 涂山小玉（动态刷新 Buff 结束时间）

`src/char/tushan_xiaoyu.py` 中，折扇进度每帧重算时直接原地覆盖 `bond_key`，动作节拍在阻塞动作完成后再设置：

```python
clock = self.state.clock
timers = self.state.timers

bond_key = ("buff", self.index, "bond")
obscured_key = ("buff", self.index, "bond_obscured")
burst_key = ("buff", self.index, "burst_window")
heavy_key = ("action", self.index, "heavy_cd")
attack_key = ("action", self.index, "attack_cd")

# 进入 _finish_bond 时先设兜底时长
timers.set(obscured_key, self.BOND_DURATION)
timers.set(bond_key, self.BOND_DURATION)

for frame in frames:
    fan = read_xiaoyu_fan(frame)
    if fan is not None and (fan.bonded or (timers.is_active(burst_key) and fan.lit)):
        # 原地覆盖新的预期结束时间，无堆膨胀/脏节点问题
        timers.set_until(bond_key, clock.now + self.BOND_DURATION * fan.angle / 60)
        empty_frames = 0
    else:
        empty = fan is not None and not fan.lit and fan.angle >= 58
        empty_frames = empty_frames + 1 if empty else 0
        if not timers.is_active(bond_key) and (empty_frames >= 2 or not timers.is_active(obscured_key)):
            timers.cancel(bond_key)
            timers.cancel(obscured_key)
            return

    if not timers.is_active(attack_key):
        if charging and not timers.is_active(heavy_key):
            self.hold_attack(0.65)
            timers.set(heavy_key, 1.6)
        else:
            self.normal_attack(interval=0)
        timers.set(attack_key, 0.15)
```

### 6.2 `RoleAssault` 驻场窗口

`src/char/roles.py` 中使用逻辑时钟管理驻场窗口，演出冻结期间不会提前耗尽 `8.0` 秒窗口；外层 `action_frames` 仍保留较大的物理/活跃时间上限防止异常卡死：

```python
field_key = ("field", self.index)
self.state.timers.set(field_key, self.FIELD_DURATION)

for frame in self.action_frames(self.FIELD_DURATION + 10.0):
    if not self.state.timers.is_active(field_key):
        return
    ...
```

---

## 7. 注意事项

1. **硬超时兜底仍用 `task.active_time()`**：防止因 HUD 长期异常不可见导致逻辑时钟 `clock.now` 停滞而无限循环，外层循环超时（如 `action_frames(timeout)`、`self.loop(time_out=...)`）继续使用原有的活跃时间机制。
2. **技能就绪不依赖定时器预测**：R/E/Q 冷却受命中、词条与打断影响，继续以 `src/image/combat_hud.py` 的 `skill_ready()` 视觉检测为准。
3. **先建单测再迁移角色**：建议在 `tests/` 下为 `CombatClock`（正常推进、冻结帧不推进、恢复首帧不跳变）与 `CombatTimers`（`replace`/`max`/`extend` 原地覆盖、`tick` 回调内修改字典安全）补齐单元测试后，再逐个迁移 `Combat` 切人冷却与 `TushanXiaoyu` / `RoleAssault`。
