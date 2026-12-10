"""野外闪光标记与锁定星标。识别坐标以 960×540 为基准。"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from src.yolo.models import SHINY_MODEL_KEY, YOLO_MODELS


def hunt_view(frame):
    return cv2.resize(frame[:, :, :3], (960, 540), interpolation=cv2.INTER_AREA)


def _in_range(image: np.ndarray, lower: tuple[int, int, int], upper: tuple[int, int, int]) -> np.ndarray:
    return cv2.inRange(image, np.array(lower, dtype=np.uint8), np.array(upper, dtype=np.uint8))


_LOCK_Y, _LOCK_X = np.ogrid[-11:12, -11:12]
_LOCK_RADIUS2 = _LOCK_X**2 + _LOCK_Y**2
_LOCK_HALO = (_LOCK_RADIUS2 >= 9) & (_LOCK_RADIUS2 <= 49)
_LOCK_OUTSIDE = _LOCK_RADIUS2 >= 100


def _has_star_rays(green):
    # 锁定星标的四条白色尖角比两侧红晕亮。允许一角被特效遮住，
    # 同时排除小玉花瓣、衣饰上的圆形高光。中心取三列以容忍取整偏移。
    rays = 0
    for turns in range(4):
        tip = np.rot90(green, turns)[6:9]
        center = tip[:, 10:13].max(axis=1)
        sides = np.maximum(tip[:, 8:10].mean(axis=1), tip[:, 13:15].mean(axis=1))
        if np.mean(center - sides) > 20:
            rays += 1
    return rays >= 3


def has_kibo_target_lock(frame):
    """The white lock-on star has a red glow even on a neutral Kibo with no health bar."""
    if frame is None:
        return False
    view = hunt_view(frame)
    field = view[:465, 108:850]
    white = _in_range(field, (189, 205, 245), (255, 255, 255))
    # Flying targets can reach the top edge. Exclude the flanking HUD icons there.
    white[:48, : 215 - 108] = 0
    white[:48, 605 - 108 :] = 0
    _, _, stats, centers = cv2.connectedComponentsWithStats(white)
    for (_, _, w, h, area), (cx, cy) in zip(stats[1:], centers[1:], strict=True):
        if not (3 <= w <= 10 and 3 <= h <= 10 and 7 <= area <= 42):
            continue
        x, y = round(cx) + 108, round(cy)
        patch = view[max(y - 11, 0) : y + 12, x - 11 : x + 12]
        if y < 11:
            patch = cv2.copyMakeBorder(patch, 11 - y, 0, 0, 0, cv2.BORDER_REPLICATE)
        b, g, r = patch.astype(np.int16).transpose(2, 0, 1)
        # A blue-purple body can tint the halo while its red light still peaks at the star.
        red = r - np.maximum((b + g) // 2, g)
        halo = red[_LOCK_HALO]
        if np.mean(halo > 22) < 0.70 or np.median((g - b)[_LOCK_HALO]) > 26:
            continue
        if np.median(halo) - np.median(red[_LOCK_OUTSIDE]) > 24 and _has_star_rays(g):
            return True
    return False


_MINIMAP_CONFIDENCE = 0.28
_FIELD_CONFIDENCE = 0.28
_MINIMAP_VERIFICATION = 0.53
_FIELD_VERIFICATION = 0.60


@dataclass(frozen=True)
class ShinyBadge:
    """Full badge bounds in the 960 × 540 coordinate space."""

    x: float
    y: float
    width: float
    height: float
    confidence: float
    minimap: bool

    def right_ear(self) -> tuple[int, int]:
        # Preserve the anchor used by patrol projection and custom routes.
        ear_x, ear_y = (0.64, 0.30) if self.minimap else (0.67, 0.25)
        return round(self.x + ear_x * self.width), round(self.y + ear_y * self.height)

    @property
    def on_minimap(self) -> bool:
        return (self.x + self.width / 2 - 72.5) ** 2 + (self.y + self.height / 2 - 61.5) ** 2 <= 47**2


def draw_shiny_badges(frame: np.ndarray, badges: Iterable[ShinyBadge]) -> np.ndarray:
    """Draw the detected boxes on a copy of the original game frame."""
    annotated = frame[:, :, :3].copy()
    height, width = annotated.shape[:2]
    sx, sy = width / 960, height / 540
    thickness = max(1, round(sy))
    for badge in badges:
        cv2.rectangle(
            annotated,
            (round(badge.x * sx), round(badge.y * sy)),
            (round((badge.x + badge.width) * sx), round((badge.y + badge.height) * sy)),
            (60, 255, 60),
            thickness,
        )
    return annotated


@lru_cache(maxsize=3)
def _shiny_detector(input_size: tuple[int, int]):
    from src.yolo.openvino_detector import OpenVinoYolo8Detect

    spec = YOLO_MODELS[SHINY_MODEL_KEY]
    return OpenVinoYolo8Detect(
        weights=str(Path(__file__).resolve().parents[2] / spec["model_path"]),
        labels=spec["labels"],
        input_size=input_size,
        cpu_threads=3,
    )


def _verify_badge(image, box, confidence, *, field=False):
    # Rerun the same box detector at nearby scales. Effects that resemble the badge at
    # one sampling scale often fail to produce the same box when the scene is resampled.
    detector = _shiny_detector((96, 96))
    cx, cy = box.x + box.width / 2, box.y + box.height / 2
    views = ((0.86, -1.5), (1.06, 0.0), (1.22, 2.0))
    if field:
        # Distant or translucent field icons can be better defined when enlarged.
        views += ((1.36, -1.0),)
    matches = 0
    for scale, offset in views:
        x, y = 48 + offset, 48 - offset
        transform = np.array([[scale, 0, x - cx * scale], [0, scale, y - cy * scale]], dtype=np.float32)
        tile = cv2.warpAffine(image, transform, (96, 96), borderMode=cv2.BORDER_REPLICATE)
        if any(
            (hit.x + hit.width / 2 - x) ** 2 + (hit.y + hit.height / 2 - y) ** 2 < 7**2
            for hit in detector.detect(tile, threshold=confidence)
        ):
            matches += 1
            if matches == 2:
                return True
    return False


def special_kibo_badges(
    frame: np.ndarray | None,
    *,
    minimap_confidence: float = _MINIMAP_CONFIDENCE,
    field_confidence: float = _FIELD_CONFIDENCE,
) -> Iterator[ShinyBadge]:
    """Yield the detected badge boxes, minimap first."""
    if frame is None or not frame.size:
        return
    height, width = frame.shape[:2]
    # Preserve the small map icons by cropping before resizing the field.
    corner = frame[: max(1, round(height * 116 / 540)), : max(1, round(width * 128 / 960)), :3]
    minimap = cv2.resize(corner, (256, 232), interpolation=cv2.INTER_LINEAR)
    for box in _shiny_detector((256, 240)).detect(minimap, threshold=minimap_confidence):
        badge = ShinyBadge(box.x / 2, box.y / 2, box.width / 2, box.height / 2, box.confidence, True)
        if badge.on_minimap and _verify_badge(minimap, box, _MINIMAP_VERIFICATION):
            yield badge
    field = hunt_view(frame)
    for box in _shiny_detector((960, 544)).detect(field, threshold=field_confidence):
        badge = ShinyBadge(box.x, box.y, box.width, box.height, box.confidence, False)
        if not badge.on_minimap and _verify_badge(field, box, _FIELD_VERIFICATION, field=True):
            yield badge


def special_kibo_markers(frame):
    """Yield shiny right ears, minimap first, in 960 × 540 coordinates."""
    for badge in special_kibo_badges(frame):
        yield badge.right_ear()


def confirmed_markers(frame, map_hud=None, map_text=None):
    """Accept the callbacks used by older route meta.py files without invoking OCR."""
    yield from special_kibo_markers(frame)
