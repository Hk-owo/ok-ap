"""Single-pass minimap and field badge detection in the game's reference coordinates."""

from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from ok import Box

from src.yolo.models import SHINY_MODEL_KEY, YOLO_MODELS
from src.yolo.openvino_detector import OpenVinoYolo8Detect
from src.yolo.shiny_views import MAP_SIZE, PAD_COLOR, ShinyLayout, rect_size

MINIMAP_CONFIDENCE = 0.75
FIELD_CONFIDENCE = 0.62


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
        ear_x, ear_y = (0.64, 0.30) if self.minimap else (0.67, 0.25)
        return round(self.x + ear_x * self.width), round(self.y + ear_y * self.height)

    @property
    def on_minimap(self) -> bool:
        return self.minimap


class _BadgeNetwork(OpenVinoYolo8Detect):
    def _preprocess(self, img):
        h, w = img.shape[:2]
        dh, dw = self.input_height - h, self.input_width - w
        top, left = dh // 2, dw // 2
        if dh or dw:
            img = cv2.copyMakeBorder(img, top, dh - top, left, dw - left, cv2.BORDER_CONSTANT, value=(PAD_COLOR,) * 3)
        return cv2.dnn.blobFromImage(img, scalefactor=1 / 255, swapRB=True), (top, left)

    def boxes(self, image, threshold):
        # The owner serializes inference and release. Filter the ranked output before decoding coordinates.
        result = self._infer(image)
        if result is None:
            return []
        output, (top, left) = result
        rows = output[0]
        h, w = image.shape[:2]
        boxes = []
        for x1, y1, x2, y2, score, _ in rows[rows[:, 4] >= threshold].tolist():
            x1, x2 = max(0, x1 - left), min(w, x2 - left)
            y1, y2 = max(0, y1 - top), min(h, y2 - top)
            if x2 > x1 and y2 > y1:
                boxes.append((x1, y1, x2, y2, score))
        if len(boxes) > 1:
            keep = cv2.dnn.NMSBoxes(
                [(x, y, r - x, b - y) for x, y, r, b, _ in boxes], [s for *_, s in boxes], 0.0, 0.45
            )
            return [boxes[i] for i in keep]
        return boxes


def _overexposed_map_core(image, x1, y1, x2, y2):
    """During the weak transition a yellow-white flash can cover the badge body."""
    w, h = x2 - x1, y2 - y1
    core = image[round(y1 + 0.28 * h) : round(y1 + 0.68 * h), round(x1 + 0.29 * w) : round(x1 + 0.65 * w)]
    if not core.size:
        return False
    blue, green, red = core.astype(np.int16).transpose(2, 0, 1)
    return ((red > 180) & (green > 150) & (blue > 120) & (red > blue + 12)).mean() >= 0.60


def _visible_field_badge(image, x1, y1, x2, y2):
    """A field badge has a cool body and often a gold base, even when partially occluded."""
    crop = image[int(y1) : max(int(y1) + 1, round(y2)), int(x1) : max(int(x1) + 1, round(x2))]
    b, g, r = cv2.resize(crop, (24, 28)).astype(np.int16).transpose(2, 0, 1)
    body = np.s_[5:20, 5:19]
    blue, green, red = b[body], g[body], r[body]
    violet = ((blue > 125) & (blue > green + 18) & (blue > red + 13) & (red > green - 8)).mean()
    if violet >= 0.20:
        return True
    base = np.s_[17:25, 4:18]
    blue, green, red = b[base], g[base], r[base]
    return violet >= 0.04 and ((red > 125) & (red > green + 15) & (green > blue + 12)).mean() >= 0.06


class ShinyDetector:
    """Keep one session per view and recompile the field only when its rectangular input changes."""

    requires_full_frame = True

    def __init__(self, minimap_path, field_path, label="shiny"):
        self.paths = {True: minimap_path, False: field_path}
        self.label = label
        self._networks = {}
        self._lock = Lock()
        self._released = False

    def _scan(self, layout, image, minimap, threshold):
        size = (MAP_SIZE, MAP_SIZE) if minimap else rect_size(*layout.field_size)
        with self._lock:
            if self._released:
                return []
            network = self._networks.get(minimap)
            if network is None or (network.input_width, network.input_height) != size:
                if network is not None:
                    network.release()
                network = _BadgeNetwork(weights=str(self.paths[minimap]), input_size=size, cpu_threads=3)
                self._networks[minimap] = network
            boxes = network.boxes(image, threshold)
        sx, sy, ox, oy = layout.to_reference(minimap)
        badges = []
        # Larger-than-nominal badges can lose confidence at this fixed feature stride.
        # Permit the lower band only above 1.15 times the training median in linear scale.
        regular_conf, large_area = (0.78, 26 * 29 * 1.15**2) if minimap else (0.71, 21.5 * 24 * 1.15**2)
        for x1, y1, x2, y2, score in boxes:
            if score < regular_conf and (x2 - x1) * (y2 - y1) < large_area:
                continue
            # Edge indicators can straddle the rim. Accept any overlap with the circular map.
            if minimap and max(x1 - 128, 128 - x2, 0) ** 2 + max(y1 - 123, 123 - y2, 0) ** 2 > 94**2:
                continue
            if minimap and score < 0.80 and _overexposed_map_core(image, x1, y1, x2, y2):
                continue
            if not minimap and not _visible_field_badge(image, x1, y1, x2, y2):
                continue
            badges.append(ShinyBadge(x1 * sx + ox, y1 * sy + oy, (x2 - x1) * sx, (y2 - y1) * sy, score, minimap))
        return badges

    def badges(
        self, frame, minimap_confidence=MINIMAP_CONFIDENCE, field_confidence=FIELD_CONFIDENCE
    ) -> Iterator[ShinyBadge]:
        if frame is None or not frame.size:
            return
        layout = ShinyLayout(frame.shape[1], frame.shape[0])
        yield from self._scan(layout, layout.minimap_view(frame), True, minimap_confidence)
        yield from self._scan(layout, layout.field_view(frame), False, field_confidence)

    def detect(self, image, threshold=None, label=-1):
        """Box interface used by the generic task YOLO loader, in source-image coordinates."""
        if label not in (-1, 0):
            return []
        h, w = image.shape[:2]
        badges = self.badges(image) if threshold is None else self.badges(image, threshold, threshold)
        return [
            Box(
                b.x * w / 960,
                b.y * h / 540,
                b.width * w / 960,
                b.height * h / 540,
                confidence=b.confidence,
                name=self.label,
            )
            for b in badges
        ]

    def release(self):
        with self._lock:
            self._released = True
            for network in self._networks.values():
                network.release()
            self._networks.clear()


@lru_cache(maxsize=1)
def shiny_detector():
    spec = YOLO_MODELS[SHINY_MODEL_KEY]
    root = Path(__file__).resolve().parents[2]
    return ShinyDetector(root / spec["minimap_path"], root / spec["model_path"])
