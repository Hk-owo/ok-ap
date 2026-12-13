"""Exercise the runtime OpenVINO classifier, optionally comparing every logit to PyTorch."""

import argparse
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.image.shiny_detector import REVIEW_LOGIT, REVIEW_MODEL, ShinyReviewModel


def validate(path: Path, crops, reference=None):
    if crops.ndim != 4 or crops.shape[1:] != (33, 33, 3) or not len(crops):
        raise ValueError("Expected 33 x 33 BGR crops")
    model = ShinyReviewModel(path)
    logits = np.asarray(model.predict(crops), dtype=np.float32)
    if logits.shape != (len(crops),) or not np.isfinite(logits).all():
        raise ValueError("Expected one finite logit per input crop")
    np.testing.assert_allclose(model.predict(crops[:1]), logits[:1], rtol=1e-5, atol=5e-5)
    if reference is not None:
        import torch  # ty: ignore[import-not-found]

        with torch.no_grad():
            images = torch.from_numpy(crops).permute(0, 3, 1, 2).float()
            expected = torch.cat([reference(batch) for batch in images.split(256)]).squeeze(1).numpy()
        np.testing.assert_allclose(logits, expected, rtol=1e-5, atol=5e-5)
        np.testing.assert_array_equal(logits >= REVIEW_LOGIT, expected >= REVIEW_LOGIT)
        print(f"Maximum absolute logit difference from PyTorch {np.max(np.abs(logits - expected)):.6g}")
    print(f"OpenVINO verified {len(crops)} crops from {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, nargs="?", default=REVIEW_MODEL)
    options = parser.parse_args()
    validate(options.model, np.random.default_rng(946).integers(256, size=(37, 33, 33, 3), dtype=np.uint8))
