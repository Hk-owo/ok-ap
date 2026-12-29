"""Skill survey scheduling. Only the codex can credit casts to a species."""

import hashlib
import json
from datetime import datetime, timedelta, timezone

from src.core.user_data import USER_DATA
from src.image.kibo_survey import INDEX, TIERS
from src.workshop.store import atomic_write

# Average Uni per XP at each cost of a survey level. Counts and rewards
# follow AzurPromiliaCopilot/tasks/kibo_skill/survey.py.
RATE = {10: 120, 20: 9500 / 60, 30: 19000 / 90}
PARTY_SIZE = 3


def choose(spots, progress, cap, count=PARTY_SIZE):
    def priority(name):
        have, target, band = progress.get(name, (0, 3, None))
        cost = max(1, target - have)
        return (-RATE.get(band, 120) / cost, cost, INDEX[name])

    return sorted(
        (
            name
            for name in spots
            if name in INDEX
            and (
                name not in progress
                or (progress[name][0] < cap and progress[name][1] <= cap and progress[name][2] != 0)
            )
        ),
        key=priority,
    )[:count]


def goals(group, progress, cap):
    result = {}
    for name in group:
        have, goal, _ = progress[name]
        for value in TIERS:
            if goal < value <= cap and value - goal <= 7:
                goal = value
        result[name] = goal - have
    return result


class Record:
    def __init__(self, task, preset, root=USER_DATA / "kibo_survey"):
        identity = task.current_account_id or task.current_user or "default"
        self.path = root / (hashlib.sha256(str(identity).encode()).hexdigest()[:20] + ".json")
        self.data = json.loads(self.path.read_bytes()) if self.path.exists() else {}
        self.progress = self.data.setdefault("progress", {})
        self.team = self.data.setdefault("teams", {}).setdefault(str(preset), {})
        day = (datetime.now(timezone(timedelta(hours=8))) - timedelta(hours=4)).date().isoformat()
        if self.data.get("day") != day:
            self.data.update(day=day, elapsed=0)
        self.start = task.active_time()
        self.spent = self.data["elapsed"]
        self.task = task

    def elapsed(self):
        return self.spent + max(0, self.task.active_time() - self.start)

    def save(self):
        self.data["elapsed"] = round(self.elapsed(), 2)
        atomic_write(self.path, json.dumps(self.data, ensure_ascii=False).encode())


def fit_tiers(wanted, progress, cap):
    visits = max(wanted.values())
    result = dict(wanted)
    for name in wanted:
        have = progress[name][0]
        for tier in TIERS:
            if have + wanted[name] < tier <= cap and tier - have <= visits:
                result[name] = tier - have
    return result
