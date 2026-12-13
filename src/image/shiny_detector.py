"""Detect shiny badges and verify every field candidate and uncertain map crop locally."""

import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from itertools import batched
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from ok import Box, Logger

from src.image.shiny_appearance import Candidate, candidates, chip_at
from src.image.shiny_views import ShinyLayout

MINIMAP_CONFIDENCE = 0.08
FIELD_CONFIDENCE = 0.15
REVIEW_MODEL = Path(__file__).resolve().parents[2] / "assets/models/shiny/review.onnx"
# The ONNX graph emits a logit. Keep the acceptance test independent of caller cutoffs.
REVIEW_LOGIT = math.log(99.0)
_BATCH_SIZE = 4
logger = Logger.get_logger(__name__)


class ShinyReviewModel:
    """One reusable OpenVINO request, serialized by the owning detector."""

    def __init__(self, model_path: Path):
        from openvino import Core

        core = Core()
        # Read the small, self-contained graph even on non-ASCII installation paths.
        model = core.read_model(model_path.read_bytes())
        # A single static shape avoids recompiling kernels as the candidate count changes.
        model.reshape([_BATCH_SIZE, 3, 33, 33])
        compiled = core.compile_model(
            model,
            "CPU",
            {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_NUM_THREADS": 1, "INFERENCE_PRECISION_HINT": "f32"},
        )
        self._request = compiled.create_infer_request()
        self._input = self._request.get_input_tensor().data

    def predict(self, crops: Iterable[np.ndarray]) -> list[float]:
        logits = []
        for batch in batched(crops, _BATCH_SIZE):
            for i, crop in enumerate(batch):
                # The graph computes its own colour differences from BGR in [0, 255].
                self._input[i] = crop.transpose(2, 0, 1)
            self._input[len(batch) :].fill(0)
            scores = self._request.infer()[0]
            if scores.shape != (_BATCH_SIZE, 1):
                raise ValueError("Expected one logit per input crop")
            logits.extend(scores[: len(batch), 0].tolist())
        return logits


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


class ShinyDetector:
    """Share one lazy CNN across the two views. Each prediction belongs to one centre."""

    requires_full_frame = True

    def __init__(self, model_path: Path = REVIEW_MODEL, label: str = "shiny"):
        self.model_path = Path(model_path)
        self.label = label
        self._network = None
        self._review_failed = False
        self._lock = Lock()
        self._released = False

    def _review(self, image, pending: list[Candidate]) -> list[float]:
        if self._network is None:
            self._network = ShinyReviewModel(self.model_path)
        return self._network.predict(chip_at(image, p) for p in pending)

    def _centres(self, image, minimap) -> list[tuple[Candidate, float]]:
        primary, alternatives = candidates(image, minimap)
        if minimap:
            # A weak peak next to a visible map badge can be its pulse or the player marker.
            direct = [(p, min(p.similarity, 0.999)) for p in primary if p.independent]
            if direct:
                return direct
        if self._review_failed or not (primary or alternatives):
            return []
        try:
            if alternatives and any(p.independent for p in primary):
                # Preserve the old field result whenever a primary survives. A rejected
                # strong shape (e.g. the task HUD) must not hide a distant weak badge.
                if hits := self._verified_centres(image, minimap, primary, []):
                    return hits
                primary = []
            return self._verified_centres(image, minimap, primary, alternatives)
        except (ImportError, OSError, RuntimeError, cv2.error, ValueError) as exc:
            self._review_failed = True
            self._network = None
            logger.error(f"Shiny crop verification failed for {self.model_path}: {exc}")
            return []

    def _verified_centres(self, image, minimap, primary, alternatives) -> list[tuple[Candidate, float]]:
        pending = primary + alternatives
        logits = self._review(image, pending)
        if len(logits) != len(pending):
            raise ValueError("Expected one review score per candidate")
        # Score primary centres first. A fallback peak cannot duplicate a
        # confirmed badge even if the CNN sees its neighbour in the crop.
        accepted = [i for i, score in enumerate(logits) if math.isfinite(score) and score >= REVIEW_LOGIT]
        # Keep the original ordering and caller-facing scores for strong shapes.
        confirmed = [(pending[i], min(pending[i].similarity, 0.999)) for i in accepted if pending[i].independent]
        accepted = [i for i in accepted if not pending[i].independent]
        accepted.sort(key=lambda i: (i < len(primary), logits[i]), reverse=True)
        for i in accepted:
            peak = pending[i]
            if i >= len(primary) and not peak.separated_from((p for p, _ in confirmed), 13 if minimap else 10):
                continue
            confirmed.append((peak, min(0.999999, 1 / (1 + math.exp(-logits[i])))))
        return confirmed

    def boxes(self, image, minimap: bool):
        """Return clipped xyxy boxes and scores in native view coordinates."""
        with self._lock:
            if self._released:
                return []
            centres = self._centres(image, minimap)
        height, width = image.shape[:2]
        w, h = (12.5, 13.5) if minimap else (9.5, 10.5)
        boxes = []
        for peak, score in centres:
            x, y = peak.x + 0.5, peak.y + 0.5
            half_w, half_h = w * peak.scale, h * peak.scale
            boxes.append(
                (max(0, x - half_w), max(0, y - half_h), min(width, x + half_w), min(height, y + half_h), score)
            )
        return boxes

    def _scan(self, layout, image, minimap, threshold):
        sx, sy, ox, oy = layout.to_reference(minimap)
        return [
            ShinyBadge(x1 * sx + ox, y1 * sy + oy, (x2 - x1) * sx, (y2 - y1) * sy, score, minimap)
            for x1, y1, x2, y2, score in self.boxes(image, minimap)
            if score >= threshold
        ]

    def badges(
        self, frame, minimap_confidence=MINIMAP_CONFIDENCE, field_confidence=FIELD_CONFIDENCE
    ) -> Iterator[ShinyBadge]:
        if frame is None or not frame.size:
            return
        layout = ShinyLayout(frame.shape[1], frame.shape[0])
        yield from self._scan(layout, layout.minimap_view(frame), True, minimap_confidence)
        yield from self._scan(layout, layout.field_view(frame), False, field_confidence)

    def detect(self, image, threshold=None, label=-1):
        """Compatibility interface for existing tasks, in source-image coordinates."""
        if label not in (-1, 0) or image is None or not image.size:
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
            self._network = None


@lru_cache(maxsize=1)
def shiny_detector() -> ShinyDetector:
    return ShinyDetector()
