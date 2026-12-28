"""Single-frame recognition for the region map's world-level pill and difficulty selector."""

from __future__ import annotations

import re
from dataclasses import dataclass

import cv2
import numpy as np

from src.image.combat_hud import hud_crop
from src.image.panel_close import _corner_cross
from src.image.team_portraits import valid_frame

MIN_WORLD_LEVEL = 1
MAX_WORLD_LEVEL = 7
WORLD_LEVEL_RANGE = range(MIN_WORLD_LEVEL, MAX_WORLD_LEVEL + 1)

# Minimum available world level per area_id from world_difficulty_city.
# Regions without an entry either have no world level (e.g. village/home) or fall back to live UI discovery.
AREA_MIN_WORLD_LEVEL: dict[int, int] = {
    100000: 1,  # 新芽山谷
    101000: 2,  # 弗利斯城邦
}

# Language-independent Lv.X - Lv.Y ranges per area_id from world_difficulty_city (fallback when OCR skips the title).
LEVEL_RANGES_BY_AREA: dict[int, dict[tuple[int, int], int]] = {
    100000: {
        (1, 50): 1,
        (35, 70): 2,
        (50, 80): 3,
        (60, 90): 4,
        (68, 98): 5,
        (74, 100): 6,
        (79, 100): 7,
    },
    101000: {
        (45, 70): 2,
        (60, 80): 3,
        (70, 90): 4,
        (78, 98): 5,
        (82, 100): 6,
        (86, 100): 7,
    },
}

# Normalized 16:9 screen coordinates.
REGION_NAME_TITLE = (0.36, 0.012, 0.64, 0.085)
PILL_CLICK = (0.100, 0.161)
PILL_TEXT_REGION = (0.056, 0.132, 0.162, 0.192)
PILL_ROMAN_REGION = (0.030, 0.138, 0.064, 0.184)
SELECTOR_ENABLE_CLICK = (0.500, 0.813)
SELECTOR_TITLE_UPPER = (0.39, 0.30, 0.61, 0.38)
SELECTOR_TITLE_MID = (0.39, 0.52, 0.61, 0.63)
SELECTOR_LEFT_ARROW = (0.026, 0.549)
SELECTOR_RIGHT_ARROW = (0.974, 0.549)

_ROMAN_TO_INT = {
    "I": 1,
    "II": 2,
    "III": 3,
    "IV": 4,
    "V": 5,
    "VI": 6,
    "VII": 7,
    "Ⅰ": 1,
    "Ⅱ": 2,
    "Ⅲ": 3,
    "Ⅳ": 4,
    "Ⅴ": 5,
    "Ⅵ": 6,
    "Ⅶ": 7,
}
_LV_RANGE_RE = re.compile(r"lv\.?\s*(\d{1,3})\s*[-~—–]\s*lv\.?\s*(\d{1,3})", re.IGNORECASE)

# Half-resolution (960x540) pure bright circular rim kernel for side orbs (radius ~23 px -> 46 px at 1080p).
_Y, _X = np.mgrid[-28:29, -28:29]
_R = np.hypot(_X, _Y)
_ORB_RING_2X = np.zeros(_R.shape, dtype=np.float32)
_ORB_RING_2X[(_R >= 21.5) & (_R <= 24.5)] = 1.0
_ORB_RING_2X -= _ORB_RING_2X.mean()

# Half-res X bands for the four visible side-orb slots relative to the centered orb.
_SIDE_BANDS: tuple[tuple[int, int, int], ...] = (
    (-2, 50, 155),
    (-1, 205, 315),
    (1, 645, 755),
    (2, 805, 915),
)
_RIM_ANGLES = np.linspace(0, 2 * np.pi, 36, endpoint=False)
_RIM_DX = np.rint(46.0 * np.cos(_RIM_ANGLES)).astype(int)
_RIM_DY = np.rint(46.0 * np.sin(_RIM_ANGLES)).astype(int)


@dataclass(frozen=True, slots=True)
class SideOrb:
    offset: int  # -2, -1, +1, +2
    x: float  # Normalized click x in [0, 1].
    y: float  # Normalized click y in [0, 1].
    locked: bool
    active: bool


@dataclass(frozen=True, slots=True)
class SelectorState:
    settled: bool  # True when orbs have risen to their upper resting band (y ~ 0.21).
    band_y: float  # Normalized median y of detected side orbs.
    enable_button: bool  # True when the yellow "启用该难度" button is visible.
    center_locked: bool  # True when the centered large orb displays the white padlock icon.
    orbs: dict[int, SideOrb]

    @property
    def title_region(self) -> tuple[float, float, float, float]:
        if self.settled and self.band_y <= 0.24:
            return SELECTOR_TITLE_UPPER
        top = max(0.28, min(0.54, self.band_y + 0.06))
        bottom = min(0.66, top + 0.12)
        return (0.39, top, 0.61, bottom)


def parse_roman_level(text: str) -> int | None:
    """Parse a standalone Roman numeral I..VII."""
    token = "".join(ch for ch in text.strip().upper() if not ch.isspace())
    return _ROMAN_TO_INT.get(token)


def isolate_roman_badge(crop: np.ndarray) -> np.ndarray:
    """Isolate the white Roman numeral from the cyan glow ring onto a padded white canvas for OCR."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 2] >= 190) & (hsv[:, :, 1] <= 70)).astype(np.uint8) * 255
    h, w = mask.shape[:2]
    pad_y, pad_x = max(8, h // 4), max(12, w // 3)
    canvas = np.full((h + 2 * pad_y, w + 2 * pad_x, 3), 255, dtype=np.uint8)
    canvas[pad_y : pad_y + h, pad_x : pad_x + w] = cv2.cvtColor(255 - mask, cv2.COLOR_GRAY2BGR)
    return canvas


def parse_world_level_range(text: str, area_id: int | None = None) -> int | None:
    """Resolve an enemy-level range string like 'Lv.1 - Lv.50' to a world level when unambiguous."""
    match = _LV_RANGE_RE.search(text)
    if not match:
        return None
    pair = (int(match.group(1)), int(match.group(2)))
    if area_id is not None:
        return LEVEL_RANGES_BY_AREA.get(area_id, {}).get(pair)
    matches = {level for mapping in LEVEL_RANGES_BY_AREA.values() for rng, level in mapping.items() if rng == pair}
    return next(iter(matches)) if len(matches) == 1 else None


def world_level_pill_visible(frame: np.ndarray | None) -> bool:
    """True when the top-left region-map world-level pill is clearly visible."""
    if not valid_frame(frame):
        return False
    pill = hud_crop(frame, 54, 149, 328, 199)
    hsv = cv2.cvtColor(pill, cv2.COLOR_BGR2HSV)
    val = hsv[:, :, 2]
    sat = hsv[:, :, 1]
    hue = hsv[:, :, 0]
    dark = float(np.mean((val >= 18) & (val <= 95)))
    top_dark = float(np.mean(val[4:10, 40:230] <= 95))
    swap = hsv[8:42, 228:264]
    swap_white = float(np.mean((swap[:, :, 2] >= 210) & (swap[:, :, 1] <= 55)))
    badge_h, badge_s, badge_v = hue[4:46, 8:58], sat[4:46, 8:58], val[4:46, 8:58]
    badge_white = float(np.mean((badge_v >= 200) & (badge_s <= 65)))
    badge_cyan = float(np.mean((badge_h >= 80) & (badge_h <= 112) & (badge_s >= 80) & (badge_v >= 110)))
    return bool(
        dark >= 0.45 and top_dark >= 0.70 and 0.04 <= swap_white <= 0.25 and badge_white >= 0.02 and badge_cyan >= 0.03
    )


def _enclosed_dark_holes(white_mask: np.ndarray, *, min_area: int, max_area: int) -> int:
    """Count enclosed dark components inside a white icon mask.

    Roman numerals I..VII are topologically trees (0 enclosed holes), whereas the
    padlock icon encloses both its shackle arch and its keyhole (>= 1 hole).
    """
    nlab, _, stats, _ = cv2.connectedComponentsWithStats(1 - white_mask, connectivity=4)
    h, w = white_mask.shape
    holes = 0
    for idx in range(1, nlab):
        left = int(stats[idx, cv2.CC_STAT_LEFT])
        top = int(stats[idx, cv2.CC_STAT_TOP])
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if left > 0 and top > 0 and left + bw < w and top + bh < h and min_area <= area <= max_area:
            holes += 1
    return holes


def _is_selector_backdrop(frame: np.ndarray) -> bool:
    if not valid_frame(frame) or not _corner_cross(frame):
        return False
    # Exclude the region map and world map: their top-left shows the white map title/compass.
    tl = hud_crop(frame, 40, 20, 320, 120)
    tl_hsv = cv2.cvtColor(tl, cv2.COLOR_BGR2HSV)
    if float(np.mean((tl_hsv[:, :, 2] >= 200) & (tl_hsv[:, :, 1] <= 55))) > 0.015:
        return False
    return float(np.mean((tl_hsv[:, :, 0] >= 92) & (tl_hsv[:, :, 0] <= 128) & (tl_hsv[:, :, 2] <= 155))) >= 0.65


def detect_selector_state(frame: np.ndarray | None) -> SelectorState | None:
    """Parse the full-screen world-level selector (both mid-screen opening and settled views)."""
    if frame is None or not _is_selector_backdrop(frame):
        return None

    full = hud_crop(frame, 0, 0, 1920, 1080)
    gray = cv2.cvtColor(full, cv2.COLOR_BGR2GRAY).astype(np.float32)
    half = cv2.resize(gray, (960, 540), interpolation=cv2.INTER_AREA)

    candidates: dict[int, tuple[int, int, float, float, int, float]] = {}
    for offset, hx0, hx1 in _SIDE_BANDS:
        roi = half[60:320, hx0:hx1]
        detail = roi - cv2.GaussianBlur(roi, (0, 0), 2.5)
        res = cv2.matchTemplate(detail, _ORB_RING_2X, cv2.TM_CCOEFF_NORMED)
        _, score, _, (mx, my) = cv2.minMaxLoc(res)
        if score < 0.20:
            continue
        cx = (hx0 + mx + 28) * 2
        cy = (60 + my + 28) * 2
        rx = np.clip(cx + _RIM_DX, 0, 1919)
        ry = np.clip(cy + _RIM_DY, 0, 1079)
        rim = float(np.median(gray[ry, rx]))
        if rim < 120:
            continue
        patch = full[max(0, cy - 26) : cy + 26, max(0, cx - 26) : cx + 26]
        phsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        wmask = ((phsv[:, :, 2] >= 200) & (phsv[:, :, 1] <= 65)).astype(np.uint8)
        cwhite = float(wmask.mean())
        holes = _enclosed_dark_holes(wmask, min_area=8, max_area=220)
        is_locked = holes >= 1 and cwhite >= 0.08
        # Unlocked orbs have crisp rims (score >= 0.28, rim >= 145); locked orbs are translucent but have padlock holes.
        if not is_locked and (score < 0.28 or rim < 145):
            continue
        candidates[offset] = (cx, cy, float(score), rim, holes, cwhite)

    if not candidates:
        return None

    med_y = float(np.median([cy for _, cy, *_ in candidates.values()]))
    orbs: dict[int, SideOrb] = {}
    for offset, (cx, cy, _score, _rim, holes, cwhite) in candidates.items():
        if abs(cy - med_y) > 95:
            continue
        locked = holes >= 1 and cwhite >= 0.08
        active = False
        if not locked:
            y0, y1 = max(0, cy - 44), min(1080, cy + 44)
            x0, x1 = max(0, cx - 44), min(1920, cx + 44)
            sub = gray[y0:y1, x0:x1]
            yy, xx = np.ogrid[: sub.shape[0], : sub.shape[1]]
            d2 = (xx - (cx - x0)) ** 2 + (yy - (cy - y0)) ** 2
            ann = (d2 >= 22**2) & (d2 <= 38**2)
            if np.any(ann):
                active = float(np.percentile(sub[ann], 25)) >= 78.0
        orbs[offset] = SideOrb(offset=offset, x=cx / 1920.0, y=cy / 1080.0, locked=locked, active=active)

    if not orbs:
        return None

    settled = med_y < 360.0
    btn = full[835:920, 720:1200]
    btn_hsv = cv2.cvtColor(btn, cv2.COLOR_BGR2HSV)
    yellow = float(
        np.mean(
            (btn_hsv[:, :, 0] >= 15) & (btn_hsv[:, :, 0] <= 32) & (btn_hsv[:, :, 1] >= 70) & (btn_hsv[:, :, 2] >= 180)
        )
    )
    ccy = 215 if settled else round(med_y)
    cpatch = full[max(0, ccy - 52) : min(1080, ccy + 52), 960 - 44 : 960 + 44]
    cphsv = cv2.cvtColor(cpatch, cv2.COLOR_BGR2HSV)
    cwmask = ((cphsv[:, :, 2] >= 210) & (cphsv[:, :, 1] <= 50)).astype(np.uint8)
    center_locked = _enclosed_dark_holes(cwmask, min_area=20, max_area=600) >= 2
    return SelectorState(
        settled=settled,
        band_y=med_y / 1080.0,
        enable_button=yellow >= 0.12,
        center_locked=center_locked,
        orbs=orbs,
    )


def world_level_selector_visible(frame: np.ndarray | None) -> bool:
    """True when the world-level selector overlay is visible (and can be dismissed with Esc)."""
    return detect_selector_state(frame) is not None
