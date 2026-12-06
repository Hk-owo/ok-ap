"""Locate visible icons on the active and team Buff bars."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from ok.feature.Box import Box

from src.data.buff_symbols import SYMBOL_ROWS
from src.image.team_portraits import SLOT_COUNT, valid_frame


# 2560×1440 client coordinates sampled from the live HUD. The row starts
# at the left edge of the corresponding HP bar and fills toward the right.
# Layout fields: first icon center (x, y), icon width/height, stride, visible slots.
_ACTIVE = (1118, 1373, 26, 32, 31.25, 8)
_TEAM = (2259, 337, 22, 26, 24, 4)
_TEAM_ROW_STEP = 340 / 3
_GLYPH_REGION = np.s_[9:28, 4:23]


def _glyph_variants(rows: str) -> tuple[np.ndarray, ...]:
    bits = np.array([int(row, 16) for row in rows.split()], dtype=np.uint16)
    pixels = ((bits[:, None] >> np.arange(15, -1, -1)) & 1).astype(np.uint8) * 255
    x, y, width, height = cv2.boundingRect(pixels)
    glyph = pixels[y:y + height, x:x + width]
    variants = (cv2.resize(glyph, None, fx=scale, fy=scale) for scale in (.80, .93, 1.05, 1.17, 1.28))
    return tuple(variant for variant in variants if max(variant.shape) <= 19)


_GLYPHS = {name: _glyph_variants(rows) for name, rows in SYMBOL_ROWS.items()}


@dataclass(frozen=True)
class BuffIcon:
    slot: int
    box: Box
    attribute: str | None = None


@dataclass(frozen=True)
class BuffBarReading:
    """Only icons actually visible in each bar. Hidden icons have no reading."""

    active: tuple[BuffIcon, ...]
    team: tuple[tuple[BuffIcon, ...], ...]


def _shape_score(glyph: np.ndarray, attribute: str) -> float:
    return max(cv2.matchTemplate(glyph, reference, cv2.TM_CCOEFF_NORMED).max()
               for reference in _GLYPHS[attribute])


def _identify_glyph(cell: np.ndarray, hue: np.ndarray, saturation: np.ndarray, value: np.ndarray) -> str | None:
    glyph = cell[_GLYPH_REGION][:, :, 1]
    hue = hue[_GLYPH_REGION]
    saturation = saturation[_GLYPH_REGION]
    value = value[_GLYPH_REGION]
    pigment = (saturation >= 47) & (value >= 125)
    gold = np.count_nonzero(pigment & (hue >= 17) & (hue <= 44))
    green = np.count_nonzero(pigment & (hue >= 43) & (hue <= 88))
    # Shape and pigment separate these glyphs from neutral stat buffs and the
    # larger gold cat badge seen in the same HUD.
    if gold >= 20:
        return "light_damage" if gold <= 65 and _shape_score(glyph, "light_damage") >= .52 else None
    if green >= 35:
        return "wood_damage" if _shape_score(glyph, "wood_damage") >= .68 else None

    ranked = sorted((_shape_score(glyph, name), name) for name in _GLYPHS)
    (rival, _), (best, attribute) = ranked[-2:]
    if best < .59 or best - rival < .13 or attribute in ("light_damage", "wood_damage"):
        return None
    # Another diagonal glyph can score as a sword when downsampled. Its cyan
    # fill remains visible at both tested sizes, while the attack badge is blue.
    blue_green = (hue >= 85) & (hue < 105) & (saturation > 75) & (value > 160)
    if attribute == "attack" and np.count_nonzero(blue_green) > 12:
        return None
    return attribute


def _scan_row(frame: np.ndarray, layout, y_offset: float = 0) -> tuple[BuffIcon, ...]:
    height, width = frame.shape[:2]
    x, y, icon_width, icon_height, step, count = layout
    top = round((y + y_offset - icon_height / 2) * height / 1440)
    bottom = round((y + y_offset + icon_height / 2) * height / 1440)
    if bottom <= top:
        return ()
    start = x - icon_width / 2
    icons = []
    for slot in range(count):
        left = round((start + slot * step) * width / 2560)
        right = round((start + slot * step + icon_width) * width / 2560)
        if right <= left:
            continue
        cell = cv2.resize(frame[top:bottom, left:right, :3], (26, 32))
        hue, saturation, value = cv2.split(cv2.cvtColor(cell, cv2.COLOR_BGR2HSV))
        blue = (hue >= 94) & (hue <= 120) & (saturation >= 85) & (value >= 95)
        pale = (saturation < 145) & (value >= 153)
        # The badge has a blue roof and blue sides around a light glyph.
        # Bright damage flashes alone do not have both parts.
        if (blue[3:10, 8:18].mean() >= .65 and blue[10:25, 1:5].mean() >= .40
                and blue[10:25, 21:25].mean() >= .25 and pale[10:27, 5:21].mean() >= .28):
            attribute = _identify_glyph(cell, hue, saturation, value)
            icons.append(BuffIcon(slot, Box(left, top, right - left, bottom - top), attribute))
    return tuple(icons)


def read_buff_bar(frame: np.ndarray, team_size: int) -> BuffBarReading | None:
    if not valid_frame(frame):
        return None
    active = _scan_row(frame, _ACTIVE)
    team = tuple(_scan_row(frame, _TEAM, slot * _TEAM_ROW_STEP)
                 for slot in range(min(team_size, SLOT_COUNT)))
    return BuffBarReading(active, team)
