"""危机讨伐。配置内用委托 ID 区分跨难度同名的副本。"""

import json
from dataclasses import asdict, dataclass
from enum import IntEnum
from pathlib import Path


@dataclass(frozen=True)
class Raid:
    id: int
    difficulty: int
    level: int
    map_id: int
    checkpoints: int
    surprise: bool
    cost: int
    name: str


_CATALOG = Path(__file__).resolve().parents[2] / "assets/data/crisis_raid.json"
RAIDS = {r["id"]: Raid(**r) for r in json.loads(_CATALOG.read_bytes())}
LEVELS = {r.difficulty: r.level for r in RAIDS.values()}
ROMAN = ("", "Ⅰ", "Ⅱ", "Ⅲ", "Ⅳ", "Ⅴ", "Ⅵ")


class RaidGrade(IntEnum):
    """未通关有灰色占位圆。识别不清时返回 None，不能当作未通关。"""

    UNRATED = 0
    C = 1
    B = 2
    A = 3
    S = 4
    SS = 5
    SSS = 6


def choices(difficulty: int, surprise: bool) -> tuple[Raid, ...]:
    return tuple(r for r in RAIDS.values() if r.difficulty == difficulty and r.surprise == surprise)


@dataclass(frozen=True)
class RaidPlan:
    difficulty: int
    surprise: int
    regular: int

    @classmethod
    def default(cls, difficulty: int):
        return cls(difficulty, choices(difficulty, True)[0].id, choices(difficulty, False)[0].id)

    @classmethod
    def load(cls, value):
        if not isinstance(value, list) or len(value) != 1 or not isinstance(value[0], dict):
            raise ValueError(value)
        # 旧版把领奖状态存在选关里。只忽略这两个旧字段，保留玩家选择的副本。
        row = {k: v for k, v in value[0].items() if k not in ("pending", "before")}
        if any(type(v) is not int for v in row.values()):
            raise ValueError(row)
        try:
            plan = cls(**row)
        except TypeError as exc:
            raise ValueError(row) from exc
        if RAIDS.get(plan.surprise) not in choices(plan.difficulty, True) or RAIDS.get(plan.regular) not in choices(
            plan.difficulty, False
        ):
            raise ValueError(row)
        return plan

    def dump(self):
        return [asdict(self)]
