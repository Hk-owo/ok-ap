"""Vision payloads shared by the MCP and CLI reply paths."""

import base64
from math import sqrt
from pathlib import Path

import cv2
import numpy as np

MAX_EDGE = 1920
MAX_PIXELS = 1920 * 1080
MATTE = (64, 55, 48)  # BGR, dark slate for white contours and bright glyphs.
JPEG_OPTIONS = [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]


def _opaque(image):
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim not in (2, 3) or not image.size:
        raise ValueError("Expected a non-empty uint8 OpenCV image")
    if image.ndim == 2 or image.shape[2] in (1, 3):
        return image
    if image.shape[2] != 4:
        raise ValueError("Expected grayscale, BGR or BGRA")
    # Composite before interpolation so invisible RGB never bleeds into the outlines.
    alpha = image[:, :, 3:].astype(np.float32) / 255
    return np.rint(image[:, :, :3] * alpha + np.array(MATTE, np.float32) * (1 - alpha)).astype(np.uint8)


def _resize(image, scale):
    if scale == 1:
        return image
    h, w = image.shape[:2]
    size = max(1, round(w * scale)), max(1, round(h * scale))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)


def _encode(image, *, lossless):
    if lossless:
        ok, data = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 2])
        if ok and data.nbytes <= 3_500_000:
            return "image/png", base64.b64encode(data).decode("ascii")
    ok, data = cv2.imencode(".jpg", image, JPEG_OPTIONS)
    if not ok:
        raise ValueError("Cannot encode image")
    return "image/jpeg", base64.b64encode(data).decode("ascii")


def preview_scale(w, h, *, crop=False):
    edge = max(h, w)
    return min(MAX_EDGE / edge, sqrt(MAX_PIXELS / (w * h)), max(1, 512 / edge) if crop else 1)


def _coordinate_guides(image):
    """Fixed preview coordinates only. Never annotate a target or the tracking frame."""
    canvas = image.copy()
    h, w = canvas.shape[:2]
    for y in range(120, h - 60, 120):
        for x in range(160, w - 90, 160):
            if abs(x - w / 2) < 85 and abs(y - h / 2) < 75:
                continue
            for color, weight in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                cv2.drawMarker(canvas, (x, y), color, cv2.MARKER_CROSS, 9, weight)
                cv2.putText(
                    canvas, f"{x},{y}", (x + 5, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.37, color, weight, cv2.LINE_AA
                )
    return cv2.addWeighted(canvas, 0.75, image, 0.25, 0)


def preview(image, *, crop=False, guides=False, max_edge=MAX_EDGE):
    """Preserve full-frame aspect ratio. Magnify small diagnostic crops for visual inspection."""
    image = _opaque(image)
    h, w = image.shape[:2]
    image = _resize(image, min(preview_scale(w, h, crop=crop), max_edge / max(w, h)))
    if guides:
        image = _coordinate_guides(image)
    return image.shape[1::-1], _encode(image, lossless=crop)


def reference_icon(path: Path, *, original: bool):
    data = path.read_bytes()
    if original:
        return "image/png", base64.b64encode(data).decode("ascii")
    image = _opaque(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED))
    image = _resize(image, 320 / max(image.shape[:2]))
    canvas = np.full((384, 384, 3), MATTE, np.uint8)
    h, w = image.shape[:2]
    x, y = (384 - w) // 2, (384 - h) // 2
    canvas[y : y + h, x : x + w] = image
    return _encode(canvas, lossless=True)
