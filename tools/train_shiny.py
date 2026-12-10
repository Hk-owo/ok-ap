"""Train and export the small-object YOLO detector for shiny Kibo badges."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import onnx  # ty: ignore[import-not-found]  # The optional train group may be absent during lint.
    import torch  # ty: ignore[import-not-found]  # The optional train group may be absent during lint.
    from ultralytics import YOLO  # ty: ignore[import-not-found]  # The optional train group may be absent during lint.
except ImportError as exc:
    raise SystemExit("Run this command with uv run --locked --group train.") from exc

ARCHITECTURE = """\
nc: 1
reg_max: 8
backbone:
  - [-1, 1, Conv, [12, 3, 2]]
  - [-1, 1, Conv, [24, 3, 2]]
  - [-1, 1, C2f, [24, true]]
  - [-1, 1, Conv, [40, 3, 2]]
  - [-1, 1, C2f, [40, true]]
  - [-1, 1, Conv, [64, 3, 2]]
  - [-1, 1, C2f, [64, true]]
head:
  - [-1, 1, nn.Upsample, [null, 2, nearest]]
  - [[-1, 4], 1, Concat, [1]]
  - [-1, 1, C2f, [40]]
  - [-1, 1, nn.Upsample, [null, 2, nearest]]
  - [[-1, 2], 1, Concat, [1]]
  - [-1, 1, C2f, [24]]
  - [[12, 9], 1, Detect, [nc]]
"""


def export(checkpoint: Path, output: Path):
    model = YOLO(checkpoint, task="detect")
    model.model.names = {0: "shiny"}
    file = Path(model.export(format="onnx", dynamic=True, simplify=False, opset=17, imgsz=96, device="cpu"))
    exported = onnx.load(file)
    for entry in exported.metadata_props:
        if entry.key == "description":
            entry.value = "OK-AzurPromilia shiny Kibo badge detector"
    onnx.checker.check_model(exported)
    onnx.save(exported, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="YOLO detection dataset YAML")
    parser.add_argument("output", type=Path, help="Output ONNX file")
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--weights", type=Path, help="Optional checkpoint to initialize training from")
    parser.add_argument("--export-only", action="store_true", help="Export --weights without training")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.export_only:
        if args.weights is None:
            parser.error("--export-only requires --weights")
        checkpoint = args.weights
    else:
        with TemporaryDirectory(prefix="shiny-yolo-") as temp:
            model_file = Path(temp) / "model.yaml"
            model_file.write_text(ARCHITECTURE, encoding="utf-8")
            model = YOLO(args.weights or model_file, task="detect")
            result = model.train(
                data=str(args.data.resolve()),
                project=str(args.output.parent.resolve()),
                name=args.output.stem,
                imgsz=96,
                epochs=args.epochs,
                batch=args.batch,
                device=args.device,
                seed=args.seed,
                workers=0,
                cache="ram",
                optimizer="AdamW",
                lr0=0.002 if args.weights is None else 0.0006,
                warmup_epochs=3.0 if args.weights is None else 0.5,
                cos_lr=True,
                amp=False,
                deterministic=False,
                plots=False,
                mosaic=0.0,
                degrees=0.0,
                translate=0.24,
                scale=0.30,
                fliplr=0.0,
                hsv_h=0.008,
                hsv_s=0.18,
                hsv_v=0.18,
                patience=12,
            )
        checkpoint = Path(result.save_dir) / "weights" / "best.pt"
    export(checkpoint, args.output)


if __name__ == "__main__":
    main()
