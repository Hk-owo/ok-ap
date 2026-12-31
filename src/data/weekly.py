"""往厄残影的解包目录和任务队列。分组 ID 不随游戏语言或难度变化。"""

import json
from dataclasses import dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class WeeklyBoss:
    group: int
    name: str
    cost: int


_CATALOG = Path(__file__).resolve().parents[2] / "assets/data/weekly.json"
BOSSES = {row["group"]: WeeklyBoss(**row) for row in json.loads(_CATALOG.read_bytes())}


@dataclass(frozen=True)
class WeeklyQueue:
    groups: tuple[int, ...] = tuple(BOSSES)
    cursor: int = 0
    pending: int = 0  # 已提交但未核实的开箱操作，记录提交前的周次数。

    @classmethod
    def load(cls, rows):
        groups = []
        cursor = pending = 0
        for row in rows if isinstance(rows, list) else ():
            if not isinstance(row, dict) or type(group := row.get("group")) is not int or group not in BOSSES:
                continue
            if row.get("next"):
                cursor = len(groups)
                pending = row.get("pending", 0)
            groups.append(group)
        return cls(tuple(groups), cursor, pending)

    def dump(self) -> list[dict[str, int]]:
        rows = [{"group": group} for group in self.groups]
        if rows:
            rows[self.cursor]["next"] = 1
            if self.pending:
                rows[self.cursor]["pending"] = self.pending
        return rows

    @property
    def current(self) -> WeeklyBoss:
        return BOSSES[self.groups[self.cursor]]

    def advance(self):
        return replace(self, cursor=(self.cursor + 1) % len(self.groups), pending=0)

    def move(self, index: int, step: int):
        """零表示删除。用位置区分重复条目，删除下次挑战的条目时顺延。"""
        order = list(range(len(self.groups)))
        item = order.pop(index)
        if step:
            order.insert(index + step, item)
        groups = tuple(self.groups[i] for i in order)
        if self.cursor not in order:
            return WeeklyQueue(groups, index if index < len(order) else 0)
        return replace(self, groups=groups, cursor=order.index(self.cursor))
