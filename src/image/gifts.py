"""角色详情、牵绊花和赠礼栏。所有位置按 1920×1080 客户区表示。"""

from dataclasses import dataclass
from functools import cache
from itertools import pairwise

import cv2
import numpy as np

from src.data.char_templates import load_builtin_char_templates
from src.data.gifts import Gift
from src.image.combat_hud import hud_crop
from src.image.team_portraits import portrait_score

DETAIL_FLOWER = (1164, 862)
GIFT_FLOWER = (400, 665)
_Y, _X = np.ogrid[-45:46, -45:46]
_RING = abs(np.hypot(_X, _Y) - 41) < 2


def details_visible(frame) -> bool:
    # 详情页底部选中的页签、六个深底属性图标和右侧浅底属性栏。
    if hud_crop(frame, 82, 1023, 234, 1046).min(axis=2).mean() < 198:
        return False
    stats = hud_crop(frame, 1360, 481, 1480, 683)
    return bool(
        stats[:, 15:].mean() > 155
        and all(0.25 < (stats[y : y + 27, 10:26].max(axis=2) < 130).mean() < 0.76 for y in range(0, 176, 35))
    )


def flower(frame, center) -> bool:
    x, y = center
    core = hud_crop(frame, x - 40, y - 25, x + 40, y + 25)
    return bool(
        cv2.countNonZero(cv2.inRange(core, (201, 198, 93), (255, 255, 218))) > 1400
        and (core.max(axis=2) < 125).sum() > 75
    )


def gift_visible(frame) -> bool:
    return flower(frame, GIFT_FLOWER) and bool((hud_crop(frame, 1848, 24, 1891, 64).min(axis=2) > 210).sum() > 90)


def invitation(frame) -> bool:
    # 右侧白底对话选项中的蓝色礼盒，与文案语言无关。
    button = hud_crop(frame, 1396, 570, 1574, 602)
    icon = button[5:28, 13:35]
    return bool(
        button.min(axis=2).mean() > 178
        and 170 < cv2.countNonZero(cv2.inRange(icon, (120, 70, 53), (205, 145, 125))) < 365
    )


@cache
def _portraits():
    return tuple((t.char_name, t.image) for t in load_builtin_char_templates() if t.image is not None)


def find_portrait(frame, character: str) -> tuple[int, bool] | None:
    """左栏可停在任意滚动位置。用内置角色资源定位，再比对同一张脸与其它角色的分差。"""
    column = hud_crop(frame, 0, 0, 133, 1002)
    search = cv2.GaussianBlur(column[102:982, 43:120], (5, 5), 1.0)
    best = None
    for name, image in _portraits():
        if name != character:
            continue
        # 头像选中时放大约 20%，不同服装资源的缩放也略有差异。
        for side in (43, 46, 49, 54, 57, 60):
            face = cv2.resize(image[5:-5, 5:-5, :3], (side, side), interpolation=cv2.INTER_CUBIC)
            scores = cv2.matchTemplate(search, cv2.GaussianBlur(face, (5, 5), 1.0), cv2.TM_CCOEFF_NORMED)
            _, score, _, (left, top) = cv2.minMaxLoc(scores)
            if best is None or score > best[0]:
                best = score, 43 + left + side // 2, 102 + top + side // 2, side
    if best is None or best[0] < 0.69:
        return None
    _, x, y, side = best
    if abs(x - 81) > 7 or not 136 <= y <= 952:
        return None
    radius = round(28 * side / 46)
    face = cv2.resize(column[y - radius : y + radius, x - radius : x + radius], (56, 56))
    scores = [(portrait_score(face, image), name) for name, image in _portraits()]
    score, name = max(scores)
    if name != character or score < max((s for s, other in scores if other != name), default=0) + 0.045:
        return None
    # 选中白圈的圆心比裁出的头像中心略高，不能只用放大倍数判断选中状态。
    white = column[:, 36:127].min(axis=2) > 220
    selected = any(white[cy - 45 : cy + 46][_RING].mean() > 0.52 for cy in range(y - 10, y + 4))
    return y, selected


@dataclass(frozen=True)
class Bond:
    level: int
    current: int
    total: int

    @property
    def remaining(self):
        return self.total - self.current

    def gained(self, points: int, after: "Bond") -> bool:
        if points < self.remaining:
            return after == Bond(self.level, self.current + points, self.total)
        if self.level == 9:
            return after.level == 10
        # 牵绊按累计值显示，跨级只改变上限，连升多级也不扣除中间等级的门槛。
        return self.level < after.level < 10 and after.current == self.current + points and after.total > after.current


def bond_strips(frame, center):
    x, y = center
    return [hud_crop(frame, x - 37, y - 24, x + 37, y + 24), hud_crop(frame, x - 65, y + 28, x + 65, y + 54)]


def parse_bond(level: str, progress: str) -> Bond | None:
    if level == "10":
        return Bond(10, 0, 0)
    # 角色详情页会把个位数牵绊等级补零，赠礼页可能只显示一位。
    if len(level) == 2:
        level = level.removeprefix("0")
    current, _, total = progress.partition("/")
    if (
        level.isdecimal()
        and len(level) == 1
        and current.isdecimal()
        and total.isdecimal()
        and int(current) < int(total)
    ):
        return Bond(int(level), int(current), int(total))
    return None


@dataclass(frozen=True)
class Tray:
    bond: Bond
    daily: int
    gifts: tuple[Gift, ...]
    selected: int | None = None
    quantity: int | None = None
    quantity_selected: bool = False

    @property
    def empty(self):
        return self.left and self.right and not any(g.stock > 0 for g in self.gifts)

    @property
    def left(self):
        return not self.gifts or self.gifts[0].x == 402 or self._centered()

    @property
    def right(self):
        return not self.gifts or self.gifts[-1].x == 1500 or self._centered()

    def _centered(self):
        return abs(self.gifts[0].x + self.gifts[-1].x - 1894) <= 6


def _centers(bar) -> tuple[int, ...] | None:
    """用浅色卡面和深色库存条间的边界定位。左右被裁切的卡片须滚动后再读。"""
    light = bar[117:121].mean(axis=(0, 2)) > 160
    dark = bar[122:125].mean(axis=(0, 2)) < 132
    bottom = bar[142:146].mean(axis=(0, 2)) < 152
    mask = (light & dark & bottom).astype(np.uint8)[None, :]
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((1, 10), np.uint8))
    runs = [(int(x), int(w)) for x, _, w, _, _ in cv2.connectedComponentsWithStats(mask)[2][1:] if w >= 45]
    if not runs:
        return ()
    # 中途滚动时两端都可能露出残卡，即使完整卡片恰好居中也不能视作已扫完。
    if any(not 104 <= w <= 123 and x > 30 and x + w < 1230 for x, w in runs):
        return None
    centers = [320 + x + w / 2 - 1 for x, w in runs if 104 <= w <= 123]
    if not centers or any(abs(b - a - 143.2) > 5 for a, b in pairwise(centers)):
        return None
    # 库存条的圆角、金色选中边框可能使单格质心偏移一两像素。
    origin = float(np.median([x - i * 143.2 for i, x in enumerate(centers)]))
    span = (len(centers) - 1) * 143.2
    if len(runs) != len(centers) and abs(origin + span / 2 - 947) <= 3:
        return None
    for anchor in (402, 1500 - span, 947 - span / 2):
        if abs(origin - anchor) < 3:
            origin = anchor
            break
    return tuple(round(origin + i * 143.2) for i in range(len(centers)))


def _liked(bar, x):
    i = x - 320
    corner = bar[15:36, i - 60 : i - 34]
    red = cv2.inRange(corner, (25, 47, 150), (102, 127, 220))
    return any(
        12 <= w <= 20 and 11 <= h <= 17 and 105 <= area <= 200 and abs(left + w / 2 - 14) < 4
        for left, _, w, h, area in cv2.connectedComponentsWithStats(red)[2][1:]
    )


def _selected(frame, centers) -> int | None:
    """数量条正下方的小三角指向选中卡，蓝色确认勾在卡心右侧 189 像素。"""
    for x in centers:
        box = hud_crop(frame, x - 36, 828, x + 213, 883)
        check = cv2.inRange(box[:46, 202:], (190, 107, 0), (255, 190, 76))
        if (
            cv2.countNonZero(check) > 950
            and (box[3:44, :72].min(axis=2) > 180).mean() > 0.85
            and (box[45:51, 33:40].min(axis=2) > 180).mean() > 0.65
        ):
            return x
    return None


def _quantity_selected(strip) -> bool:
    """选中整个旧数值后才可覆盖输入。排除光标和仅选中一位的情况。"""
    blue, _, red = cv2.split(strip.astype(np.int16))
    highlight = (blue > 180) & (blue - red > 25)
    columns = np.flatnonzero(highlight.sum(axis=0) >= 5)
    digits = np.flatnonzero((strip.max(axis=2) < 150).any(axis=0))
    return bool(len(columns) >= 6 and len(digits) and columns[0] <= digits[0] + 1 and columns[-1] >= digits[-1] - 1)


def read_tray(frame, recognize) -> Tray | None:
    """批读同一帧的花朵、今日余量、每张完整卡片的加成和库存，缺失读数不能当作零。"""
    bar = hud_crop(frame, 320, 880, 1580, 1030)
    centers = _centers(bar)
    if centers is None:
        return None
    selected = _selected(frame, centers)
    # 10 变成 9 后标题右移，避开紧邻余量的冒号。
    strips = [*bond_strips(frame, GIFT_FLOWER), hud_crop(frame, 1665, 50, 1730, 76)]
    for x in centers:
        i = x - 320
        strips.extend([bar[12:34, i + 27 : i + 67], bar[121:147, i - 27 : i + 27]])
    if selected is not None:
        strips.append(hud_crop(frame, selected - 36, 831, selected + 36, 869))
    texts = recognize(strips)
    if len(texts) != len(strips):
        return None
    bond = parse_bond(*texts[:2])
    daily, _, maximum = texts[2].removeprefix(":").partition("/")
    if bond is None or maximum != "10" or not daily.isdecimal() or int(daily) > 10:
        return None
    gifts = []
    for i, x in enumerate(centers):
        points, stock = texts[3 + 2 * i : 5 + 2 * i]
        if not points.startswith("+") or not points[1:].isdecimal() or not stock.isdecimal() or int(points) <= 0:
            return None
        gifts.append(Gift(x, int(points), int(stock), _liked(bar, x)))
    quantity = int(texts[-1]) if selected is not None and texts[-1].isdecimal() else None
    return Tray(
        bond, int(daily), tuple(gifts), selected, quantity, selected is not None and _quantity_selected(strips[-1])
    )
