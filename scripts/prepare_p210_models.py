"""Produce the P2.10 shared base models + calibration, once, on x86.

The hardware comparison is contaminated if each device re-downloads/re-exports
its own ONNX. So this script runs ONCE on ubuntu-latest, exports torchvision
weights to a fixed-batch ONNX, applies `quant_pre_process`, writes a seed-0
calibration tensor, and records SHA-256 so every device can assert byte
identity before running `sweep_runner.run_sweep`.

Produces under ``--out``:
  <out>/<model>.onnx         pre-processed, batch=1, opset=13, fp32
  <out>/calibration.npy      (8, 3, 224, 224) float32, seed 0
  <out>/manifest.json        SHA-256 of every .onnx and the calibration

Usage:
    python scripts/prepare_p210_models.py --out prep/
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torchvision.models as models
from onnxruntime.quantization.shape_inference import quant_pre_process

MODELS = {
    "squeezenet1.1": lambda: models.squeezenet1_1(
        weights=models.SqueezeNet1_1_Weights.DEFAULT
    ),
    "mobilenetv2": lambda: models.mobilenet_v2(
        weights=models.MobileNet_V2_Weights.DEFAULT
    ),
    "resnet18": lambda: models.resnet18(weights=models.ResNet18_Weights.DEFAULT),
    "resnet50": lambda: models.resnet50(weights=models.ResNet50_Weights.DEFAULT),
    "shufflenet-v2-13": lambda: models.shufflenet_v2_x1_0(
        weights=models.ShuffleNet_V2_X1_0_Weights.DEFAULT
    ),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument(
        "--models",
        default="squeezenet1.1,mobilenetv2,resnet50,shufflenet-v2-13",
        help="comma-separated subset of " + ",".join(MODELS),
    )
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = [n.strip() for n in args.models.split(",") if n.strip()]
    for name in names:
        if name not in MODELS:
            raise SystemExit(f"unknown model: {name}; known: {sorted(MODELS)}")

    rng = np.random.default_rng(0)
    calib = rng.random((8, 3, 224, 224), dtype=np.float32)
    calib_path = out / "calibration.npy"
    np.save(calib_path, calib)

    manifest: dict[str, str] = {}
    manifest["calibration.npy"] = sha256(calib_path)

    dummy = torch.randn(1, 3, 224, 224)
    for name in names:
        print(f"[prep] {name}: export")
        raw_path = out / f"{name}.raw.onnx"
        base_path = out / f"{name}.onnx"
        model = MODELS[name]()
        model.eval()
        torch.onnx.export(
            model,
            (dummy,),
            str(raw_path),
            input_names=["input"],
            output_names=["output"],
            opset_version=13,
            dynamic_axes=None,
            dynamo=False,
        )
        print(f"[prep] {name}: quant_pre_process")
        quant_pre_process(
            str(raw_path),
            str(base_path),
            skip_symbolic_shape=True,
        )
        raw_path.unlink()
        manifest[f"{name}.onnx"] = sha256(base_path)
        print(f"[prep] {name}: {manifest[f'{name}.onnx'][:16]}…")

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print("[prep] manifest:")
    for k, v in sorted(manifest.items()):
        print(f"  {k}  {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
