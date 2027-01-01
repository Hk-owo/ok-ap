"""Language-independent geometry of the four-column home order board."""

from dataclasses import dataclass
from math import isfinite

import cv2
import numpy as np

from src.data.home_orders import BACKPACK_ITEMS, ORDER_DEMANDS
from src.data.home_tabs import Order
from src.image.home_items import item_score, reference_frame

# Order cards tilt ~2.8 deg CCW and render item icons at ~58px (1080p).
# A 66x66 patch (58 + 2*4) pairs with item_score's (side - 8) template sizing.
_ICON_SIZE = 58
_ICON_MARGIN = 4
_CARD_TILT_DEGREES = -2.8


def _icon_area(frame, x, y):
    image = reference_frame(frame)
    half = _ICON_SIZE // 2 + _ICON_MARGIN
    pad = 4
    span = half + pad
    if y < span or x < span or y + span > image.shape[0] or x + span > image.shape[1]:
        return None
    region = image[y - span : y + span, x - span : x + span, :3]
    side = region.shape[0]
    matrix = cv2.getRotationMatrix2D(((side - 1) / 2, (side - 1) / 2), _CARD_TILT_DEGREES, 1.0)
    rotated = cv2.warpAffine(region, matrix, (side, side), borderMode=cv2.BORDER_REPLICATE)
    return rotated[pad : pad + 2 * half, pad : pad + 2 * half]


class OrderMatchError(ValueError):
    """The tier, quantity candidates and icon do not establish a product."""


@dataclass(frozen=True, slots=True)
class Card:
    x: int
    y: int
    tier: int
    ready: bool

    @property
    def button(self):
        return self.x / 1920, (self.y + 264) / 1080

    @property
    def refresh_button(self):
        return (self.x + 95) / 1920, (self.y - 101) / 1080

    def materials(self, frame):
        # 普通订单有单、双材料两种布局，保留两侧图标和数量。
        return frame[self.y + 106 : self.y + 194, self.x - 99 : self.x + 99]

    def can_refresh(self, frame, *, blacklisted=False):
        if not blacklisted:
            if self.tier != 1 or self.ready:
                return False
            # 缺料按钮是浅色底深色字。仅凭没识别到黄色提交按钮不能判定缺料。
            button = frame[self.y + 254 : self.y + 274, self.x - 48 : self.x + 48]
            if (button.min(axis=2) > 180).mean() < 0.45 or (button.max(axis=2) < 180).mean() < 0.04:
                return False
        # 右上角深色圆底上的白色双箭头，随卡片一起滚动。
        icon = frame[self.y - 116 : self.y - 86, self.x + 80 : self.x + 110]
        gray = cv2.cvtColor(icon, cv2.COLOR_BGR2GRAY)
        return (gray < 156).mean() > 0.42 and (gray > 205).mean() > 0.12

    def quantity(self, frame):
        return frame[self.y + 162 : self.y + 193, self.x - 60 : self.x + 60]

    def pair_quantities(self, frame, materials):
        """双材料的两个图标分居卡片中心两侧。按各自图标下方的数量区分同名订单。"""
        strips = []
        for (item, _), offset in zip(materials, (-52, 52), strict=True):
            x = self.x + offset
            area = _icon_area(frame, x, self.y + 141 - round(offset * 0.05))
            if area is None or item_score(area, BACKPACK_ITEMS[item].icon) < 0.48:
                return []
            strips.append(frame[self.y + 162 : self.y + 193, x - 42 : x + 42])
        return strips

    def identify(self, frame, total):
        try:
            return self.match_order(frame, (total,)).item
        except OrderMatchError:
            return None

    def match_order(self, frame, totals: tuple[int, ...]) -> Order:
        # Score each product once across all totals. A close runner-up for one
        # total must not turn another total into a match by elimination.
        demands: dict[int, int] = {}
        for total in totals:
            for item in ORDER_DEMANDS.get((self.tier, total), ()):
                # 同一商品有多种读法时，按该等级实际存在的最大需求备货。
                demands[item] = max(total, demands.get(item, 0))
        if not demands:
            raise OrderMatchError(f"no catalog demand for totals {totals}")
        area = _icon_area(frame, self.x, self.y + 141)
        if area is None:
            raise OrderMatchError("icon outside frame")
        scores = sorted(((item_score(area, BACKPACK_ITEMS[i].icon), i) for i in demands), reverse=True)
        if not all(isfinite(score) for score, _ in scores):
            raise OrderMatchError("invalid icon score")
        best, item = scores[0]
        if best < 0.48:
            raise OrderMatchError(f"weak icon match for {item} ({best:.3f})")
        if len(scores) > 1 and best - scores[1][0] < 0.07:
            second, other = scores[1]
            raise OrderMatchError(f"ambiguous icon: {item} ({best:.3f}) vs {other} ({second:.3f})")
        return Order(item, demands[item])


def _badges(frame, top, bottom):
    for x in (793, 1095, 1398, 1700):
        strip = frame[top:bottom, x - 41 : x + 29]
        hue, saturation, value = cv2.split(cv2.cvtColor(strip, cv2.COLOR_BGR2HSV))
        # 缩放后黄色「提交订单」文字的色相约为 22，高级徽章约为 17。
        for tier, low, high, minimum in ((1, 106, 116, 65), (2, 124, 134, 55), (3, 13, 20, 135)):
            mask = (hue >= low) & (hue <= high) & (saturation >= minimum) & (value > 110)
            lines = np.flatnonzero(mask.mean(axis=1) > 0.34)
            for run in np.split(lines, np.flatnonzero(np.diff(lines) > 4) + 1):
                if len(run) < 15 or run[-1] - run[0] > 32:
                    continue
                yield x, top + int(run[0] + run[-1]) // 2, tier


def next_row_at_original_position(frame, previous_y):
    """上排交空后，用下排露出的徽章判断看板是否仍在原位。1080p 下两排相距 495 像素。"""
    expected_y = previous_y + 495
    return any(abs(y - expected_y) <= 3 for _, y, _ in _badges(frame, 649, 924))


def board_row(frame):
    """Find the one row whose badges and buttons are both fully in view."""
    cards = []
    for x, y, tier in _badges(frame, 155, 649):
        button = frame[y + 254 : y + 274, x - 89 : x - 54]
        h, s, v = cv2.split(cv2.cvtColor(button, cv2.COLOR_BGR2HSV))
        ready = ((h > 12) & (h < 37) & (s > 82) & (v > 175)).mean() > 0.55
        cards.append(Card(x, y, tier, bool(ready)))
    return cards
