"""Build a YOLO detection dataset from reviewed full frames and legacy badge crops."""

import argparse
import json
from itertools import chain
from pathlib import Path

import cv2
import numpy as np

PATCH_SIZE = 96


def write_patch(directory, index, image, boxes):
    name = f"{index:06d}"
    image_file = directory / "images" / f"{name}.png"
    ok, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise OSError(f"Could not write {image_file}")
    encoded.tofile(image_file)
    labels = []
    for x1, y1, x2, y2 in boxes:
        cx, cy, width, height = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
        coords = " ".join(f"{value / PATCH_SIZE:.7f}" for value in (cx, cy, width, height))
        labels.append(f"0 {coords}\n")
    (directory / "labels" / f"{name}.txt").write_text("".join(labels), encoding="ascii")


def crop(image, center):
    half = PATCH_SIZE // 2
    x, y = (round(n) for n in center)
    x1, y1, x2, y2 = x - half, y - half, x + half, y + half
    height, width = image.shape[:2]
    left, top, right, bottom = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
    patch = image[top:bottom, left:right]
    if patch.shape[:2] != (PATCH_SIZE, PATCH_SIZE):
        patch = cv2.copyMakeBorder(patch, top - y1, y2 - bottom, left - x1, x2 - right, cv2.BORDER_REPLICATE)
    return patch, (x1, y1)


def frame_patches(manifest, rng, copies):
    frames = json.loads(manifest.read_text(encoding="utf-8"))
    for name, annotation in frames.items():
        path = manifest.parent / name
        frame = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"Cannot decode {path}")
        h, w = frame.shape[:2]
        views = {
            "field": cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA),
            "minimap": cv2.resize(frame[: round(h * 116 / 540), : round(w * 128 / 960)], (256, 232)),
        }
        for region, image in views.items():
            gain = 2 if region == "minimap" else 1
            boxes = np.asarray(annotation.get(region, ()), dtype=float).reshape(-1, 4) * gain
            if np.any(boxes[:, :2] < 0) or np.any(boxes[:, 2:] > image.shape[:2][::-1]):
                raise ValueError(f"Out-of-bounds {region} box in {path}")
            if np.any(boxes[:, :2] >= boxes[:, 2:]):
                raise ValueError(f"Degenerate {region} box in {path}")
            for box in boxes:
                center = (box[:2] + box[2:]) / 2
                for _ in range(copies):
                    patch, offset = crop(image, center + rng.integers(-19, 20, size=2))
                    local = boxes - np.tile(offset, 2)
                    # The selected badge always fits. Ignore crops that would add a clipped neighbour.
                    intersects = np.all(local[:, 2:] > 0, axis=1) & np.all(local[:, :2] < PATCH_SIZE, axis=1)
                    contained = np.all(local[:, :2] >= 0, axis=1) & np.all(local[:, 2:] <= PATCH_SIZE, axis=1)
                    if np.array_equal(intersects, contained):
                        yield patch, local[contained]

            height, width = image.shape[:2]
            negatives = [np.array(point) * gain for point in annotation.get(f"hard_{region}", ())]
            negatives += [rng.uniform([0, 0], [width - 1, height - 1]) for _ in range(8 if gain == 1 else 3)]
            for center in negatives:
                # A minimap badge may also be visible in the downsampled field view.
                protected = boxes
                if region == "field" and annotation.get("minimap"):
                    protected = np.vstack((boxes, annotation["minimap"]))
                local = protected - np.tile(center - PATCH_SIZE / 2, 2)
                if not np.any(np.all(local[:, 2:] > 0, axis=1) & np.all(local[:, :2] < PATCH_SIZE, axis=1)):
                    yield crop(image, center)[0], ()


def player_arrows(directory):
    cutouts = []
    yy, xx = np.ogrid[-15:15, -15:15]
    for path in sorted(directory.glob("*.png"))[::5]:
        frame = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if frame is None or frame.shape[:2] != (232, 256):
            continue
        image = frame[108:138, 130:160]
        blue, _, red = image.astype(np.int16).transpose(2, 0, 1)
        mask = ((red > 165) & (red > blue + 25) & (xx**2 + yy**2 < 12**2)).astype(np.uint8)
        if 45 <= mask.sum() <= 230:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            alpha = cv2.GaussianBlur(mask.astype(np.float32), (3, 3), 0.5)
            cutouts.append((image, alpha))
    if not cutouts:
        raise ValueError(f"No player arrows found in {directory}")
    return cutouts


def partial_badge(image, box, arrows, rng):
    pixels, alpha = arrows[rng.integers(len(arrows))]
    x1, y1, x2, y2 = box
    for _ in range(12):
        left, top = rng.integers([x1 - 23, y1 - 25], [x2 - 5, y2 - 12])
        opacity = np.zeros(image.shape[:2], dtype=np.float32)
        opacity[top : top + 30, left : left + 30] = alpha
        coverage = opacity[y1:y2, x1:x2].mean()
        if 0.15 <= coverage <= 0.40:
            result = image.copy()
            target = result[top : top + 30, left : left + 30]
            target[:] = pixels * alpha[:, :, None] + target * (1 - alpha[:, :, None])
            return result
    return None


def legacy_patches(path, rng, negative_count, field_count, minimap_count, arrows):
    with np.load(path, allow_pickle=False) as data:
        for key in ("positive", "negative", "hard_negative"):
            if key not in data:
                continue
            images = data[key]
            indices = (
                rng.choice(len(images), negative_count, replace=False)
                if key == "negative" and len(images) > negative_count
                else range(len(images))
            )
            for index in indices:
                image = images[index]
                side = image.shape[0]
                if image.shape != (side, side, 3) or side not in (80, PATCH_SIZE):
                    raise ValueError(f"Unexpected legacy crop shape {image.shape}")
                if side != PATCH_SIZE:
                    pad = (PATCH_SIZE - side) // 2
                    image = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
                # Legacy targets specify a right ear at (48,48). These full-badge boxes are
                # estimates from that anchor. Reviewed full frames can supply actual box sizes.
                is_minimap = field_count <= index < field_count + minimap_count
                box = (34, 40, 55, 65) if is_minimap else (36, 42, 55, 64)
                yield image, (box,) if key == "positive" else ()
                if key == "positive" and is_minimap and arrows:
                    occluded = partial_badge(image, box, arrows, rng)
                    if occluded is not None:
                        yield occluded, (box,)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--legacy", type=Path, required=True, help="CNN NPZ with optional hard_negative array")
    parser.add_argument("--train", type=Path, required=True, help="Reviewed training-frame JSON manifest")
    parser.add_argument("--val", type=Path, required=True, help="Disjoint validation-frame JSON manifest")
    parser.add_argument("--legacy-negatives", type=int, default=6500)
    parser.add_argument("--legacy-field-count", type=int, default=1057)
    parser.add_argument("--legacy-minimap-count", type=int, default=552)
    parser.add_argument("--arrow-frames", type=Path, help="Training-only 256 × 232 minimap captures")
    parser.add_argument("--seed", type=int, default=20261210)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    rng = np.random.default_rng(args.seed)
    arrows = player_arrows(args.arrow_frames) if args.arrow_frames else ()
    train = legacy_patches(
        args.legacy, rng, args.legacy_negatives, args.legacy_field_count, args.legacy_minimap_count, arrows
    )
    for split, patches in (
        ("train", chain(train, frame_patches(args.train, rng, 12))),
        ("val", frame_patches(args.val, rng, 1)),
    ):
        directory = args.output / split
        (directory / "images").mkdir(parents=True)
        (directory / "labels").mkdir()
        count, positives = 0, 0
        for image, boxes in patches:
            write_patch(directory, count, image, boxes)
            count += 1
            positives += len(boxes) > 0
        print(f"{split}: {count} tiles, {positives} with badges", flush=True)
    (args.output / "data.yaml").write_text(
        f"path: {json.dumps(args.output.resolve().as_posix())}\ntrain: train/images\nval: val/images\nnames: [shiny]\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
