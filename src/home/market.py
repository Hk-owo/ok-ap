"""按游戏日复用行商手记。未核实的出售单独保留，不能随行情过期。"""

import json
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

from PySide6.QtCore import QLockFile

from src.core.user_data import HOME_MARKET_FILE, HOME_SALE_PENDING_FILE
from src.data.home_orders import MARKET_EVENTS, MarketEvent
from src.home.reading import HomeReadError
from src.workshop.store import atomic_write


def game_day(now: datetime | None = None) -> str:
    """国服 04:00 和日服 05:00 对应同一时刻。"""
    local = (now or datetime.now(UTC)).astimezone(timezone(timedelta(hours=8)))
    return (local - timedelta(hours=4)).date().isoformat()


def _read(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except ValueError:
        data = None
    if isinstance(data, dict):
        return data
    if path == HOME_MARKET_FILE:
        return {}
    raise HomeReadError(f"Invalid pending sale file: {path}")


@contextmanager
def _edit(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = QLockFile(str(path) + ".lock")
    if not lock.tryLock(3000):
        raise BlockingIOError(str(path))
    try:
        data = _read(path)
        yield data
        atomic_write(path, json.dumps(data, ensure_ascii=False).encode())
    finally:
        lock.unlock()


def cached_event(account: str) -> MarketEvent | None:
    data = _read(HOME_MARKET_FILE)
    events = data.get("events")
    if data.get("day") != game_day() or not isinstance(events, dict):
        return None
    key = events.get(account)
    return MARKET_EVENTS.get(key) if type(key) is int else None


def remember_event(account: str, day: str, event: MarketEvent) -> None:
    with _edit(HOME_MARKET_FILE) as data:
        if day != game_day():
            raise HomeReadError("Market refreshed while reading the journal")
        if data.get("day") != day or not isinstance(data.get("events"), dict):
            data.clear()
            data.update(day=day, events={})
        data["events"][account] = event.event_id


def check_pending(account: str) -> None:
    if account in _read(HOME_SALE_PENDING_FILE):
        raise HomeReadError(f"Review the previous sale in {HOME_SALE_PENDING_FILE} before selling again")


def begin_sale(account: str, items: dict[int, int], amount: int, *, weekly_before: int) -> None:
    """提交前写一次，吞输入重试复用同一笔。进程中断也不能自动重放。"""
    with _edit(HOME_SALE_PENDING_FILE) as data:
        if account in data:
            raise HomeReadError("Sale already pending")
        data[account] = {
            "time": datetime.now(UTC).isoformat(),
            "items": items,
            "amount": amount,
            "weekly_before": weekly_before,
        }


def finish_sale(account: str) -> None:
    with _edit(HOME_SALE_PENDING_FILE) as data:
        del data[account]
