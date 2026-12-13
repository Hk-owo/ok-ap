"""Mine training views with the runtime proposal generator and fit a linear badge verifier."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from src.image.shiny_appearance import colour_peaks, descriptors, opponent, profile


def training_views(root, minimap):
    view = "minimap" if minimap else "field"
    with (root / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["view"] == view]
    excluded = {r["sha256"] for r in rows if r["split"] != "train"}
    seen = set()
    for row in rows:
        if row["split"] != "train":
            continue
        path = root / row["image"]
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if image is None or hashlib.sha256(image.tobytes()).hexdigest() != row["pixels"]:
            raise ValueError(f"Invalid training view {path}")
        if row["sha256"] in excluded or row["pixels"] in seen:
            raise ValueError(f"Repeated or held-out view {path}")
        seen.add(row["pixels"])
        boxes = json.loads(row["boxes"])
        yield image, [(x * image.shape[1], y * image.shape[0]) for x, y, _, _ in boxes]


def augmented(positives, views):
    rng = np.random.default_rng(76)
    for variant in range(8):
        samples = positives.copy()
        for image, minimap in zip(samples, views, strict=True):
            if variant % 2 == 0:
                scale = rng.uniform(0.90, 1.29)
                dx, dy = 16 * (1 - scale) + rng.uniform(-1.0, 1.0, 2)
                transform = np.array([[scale, 0, dx], [0, scale, dy]], dtype=np.float32)
                image[:] = cv2.warpAffine(image, transform, (33, 33))
                image[:] = cv2.GaussianBlur(image, (5, 5), rng.uniform(0.45, 1.15))
            if variant % 3 == 1:
                strength = rng.uniform(0.10, 0.55)
                light = rng.uniform(220, 300, (1, 1, 3))
                image[:] = np.minimum(255, (1 - strength) * image + strength * light)
            if variant >= 3:
                radius = 12 if minimap else 9
                rotated = np.rot90(image, int(rng.integers(4)))
                stop = 16 - radius + int(rng.uniform(0.15, 0.58) * radius)
                rotated[:stop] = rng.integers(0, 255, 3)
        yield samples


def build(minimap_dataset, field_dataset, output):
    samples, labels, views, aligned = [], [], [], []
    for minimap, dataset in ((False, field_dataset), (True, minimap_dataset)):
        for image, centres in training_views(dataset, minimap):
            peaks = list(colour_peaks(image, minimap))
            matched = set()
            for target in centres:
                choices = [(math.dist(target, p[:2]), i) for i, p in enumerate(peaks) if i not in matched]
                if choices and min(choices)[0] <= (11 if minimap else 8):
                    matched.add(min(choices)[1])
            for i, (x, y, _) in enumerate(peaks):
                samples.append(cv2.getRectSubPix(image, (33, 33), (x, y)))
                labels.append(1 if i in matched else -1)
                views.append(minimap)
            if minimap and len(centres) == 1:
                x, y = centres[0]
                patch = cv2.getRectSubPix(image, (44, 44), (x - 0.5, y - 0.5))
                response = cv2.matchTemplate(opponent(patch), profile(True), cv2.TM_CCOEFF_NORMED)
                _, peak, _, (u, v) = cv2.minMaxLoc(response)
                if peak > 0.85 and 5 <= u < 26 and v < 17:
                    aligned.append(cv2.getRectSubPix(patch, (25, 35), (u + 7, v + 11)))

    samples = np.stack(samples)
    labels = np.array(labels, dtype=np.int32)
    views = np.array(views)
    pos = labels > 0
    print(f"{pos.sum()} positives, {(~pos).sum()} hard negatives, {len(aligned)} aligned map badges")
    variants = list(augmented(samples[pos], views[pos]))
    samples = np.concatenate([samples, *variants])
    views = np.concatenate([views, *([views[pos]] * len(variants))])
    labels = np.concatenate([labels, *([labels[pos]] * len(variants))])
    order = views.argsort(kind="stable")
    matrix = np.vstack([descriptors(samples[views == m], m) for m in (False, True)])[order.argsort()]
    svm = cv2.ml.SVM.create()
    svm.setType(cv2.ml.SVM_C_SVC)
    svm.setKernel(cv2.ml.SVM_LINEAR)
    svm.setC(0.023)
    svm.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS, 2000, 1e-4))
    svm.train(matrix, cv2.ml.ROW_SAMPLE, labels)
    # OpenCV's raw decision is positive for the first class (-1).
    weights = -svm.getSupportVectors()[0]
    bias = float(svm.getDecisionFunction(0)[0])
    if not np.array_equal(np.where(matrix @ weights + bias > 0, 1, -1), svm.predict(matrix)[1].ravel()):
        raise ValueError("Exported classifier disagrees with OpenCV")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, weights=weights, bias=bias, minimap=np.median(aligned, axis=0).astype(np.uint8))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("minimap_dataset", type=Path)
    parser.add_argument("field_dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    build(args.minimap_dataset, args.field_dataset, args.output)
