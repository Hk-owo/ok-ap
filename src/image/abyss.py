"""汐变圜影横向关卡列表、准备页和结算页的星标。坐标按 1920×1080 计。"""

from dataclasses import dataclass

import numpy as np

from src.image.combat_hud import hud_crop

LEVELS = ("I", "II", "III", "IV", "V", "VI", "VII")
_STAR_ROWS = (740, 822, 740, 667, 740, 822, 740)


@dataclass(frozen=True)
class Card:
    x: int
    y: int
    stars: int | None

    @property
    def visible(self):
        return 120 <= self.x <= 1800


def _fourth_center(frame) -> float | None:
    # IV 是唯一最高的卡片，拖至任一端都完整可见。锁定会压暗卡框，但罗马数字依然明亮。
    strip = hud_crop(frame, 450, 254, 1480, 295)
    vertical = (strip.min(axis=2) >= 173).sum(axis=0) >= 35
    edges = np.flatnonzero(np.diff(vertical, prepend=False, append=False))
    stems = [(a + b - 1) / 2 for a, b in edges.reshape(-1, 2) if 5 <= b - a <= 11]
    if len(stems) != 1:
        return None
    return 450 + stems[0] + 81


def _card_star(frame, x, y) -> bool | None:
    icon = hud_crop(frame, x - 11, y - 9, x + 12, y + 10)
    b, g, r = icon[7:12, 9:14].mean(axis=(0, 1))
    if r > 198 and g > 182 and r - b > 28:
        return True
    # 空星是深蓝色，两个下角都有亮边。缺图、遮挡和过渡帧不能按零星处理。
    if 42 <= r <= 80 and b - r > 7 and min(icon[12:17, i : i + 5, 2].mean() for i in (2, 16)) > r + 12:
        return False
    return None


def read_card(frame, level: int) -> Card | None:
    center = _fourth_center(frame)
    if center is None:
        return None
    x = round(center + (level - 4) * 376.5)
    y = _STAR_ROWS[level - 1]
    card = Card(x, y, None)
    if not card.visible:
        return card
    # 标题与顶边同时变暗才算锁定。解锁过渡期间只要两处不一致就继续取帧。
    label = hud_crop(frame, x - 114, y + 32, x - 30, y + 61)
    rim = hud_crop(frame, x - 85, y - 431, x + 65, y - 423)
    letters = np.count_nonzero(label.min(axis=2) > 180)
    edge = rim.min(axis=2).mean(axis=1).max()
    if letters < 30 and 80 < edge < 130:
        return card
    if letters < 150 or edge < 150:
        return None
    stars = [_card_star(frame, x + dx, y) for dx in (-101, -69, -37)]
    if None in stars:
        return None
    return Card(x, y, stars.count(True))


def objective_stars(frame, *, result: bool) -> int | None:
    """三个挑战目标各有一颗黄星或灰星。结算页右侧和准备页左侧使用同一种星标。"""
    x, rows = (1413, (485, 532, 578)) if result else (250, (661, 707, 753))
    count = 0
    for y in rows:
        icon = hud_crop(frame, x - 3, y - 3, x + 4, y + 4)
        b, g, r = icon.mean(axis=(0, 1))
        if r > 165 and g > 135 and r - b > 110:
            count += 1
        elif not (86 < r < 162 and abs(r - b) < 26):
            return None
    return count
