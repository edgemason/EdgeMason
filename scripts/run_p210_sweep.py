"""Run one P2.10 (device, model) sweep and emit the register JSONL.

This is the per-device driver the P2.10 spec §3 Step 1 calls for. It assumes
the P2.10 prep artifacts have already been staged under ``--prep-dir``:
``<model>.onnx`` and ``calibration.npy``, with ``manifest.json`` for SHA-256
verification. The output register is written to
``docs/research/data/p2.10/<hardware_tag>/<model>.jsonl``.

Pinned per spec §6:
  intra_op=1 inter_op=1 (via sweep_runner defaults)
  warmup_runs=10, benchmark_runs=100, time_budget_seconds=2.0 (P2.9 parity)
  isolated=True (fresh subprocess per config)
  seed=0

Usage:
    python scripts/run_p210_sweep.py \\
        --prep-dir prep/ \\
        --model squeezenet1.1 \\
        --hardware-tag github_x86_64 \\
        --target 150
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402

from api.optimizer.sweep_runner import run_sweep  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--hardware-tag", required=True)
    ap.add_argument("--target", type=int, default=150)
    ap.add_argument(
        "--out-root",
        default="docs/research/data/p2.10",
        help="root directory for register outputs",
    )
    ap.add_argument(
        "--work-root",
        default="temp_models/p2.10",
        help="scratch directory for lookup + mixed artefacts",
    )
    ap.add_argument("--warmup-runs", type=int, default=10)
    ap.add_argument("--benchmark-runs", type=int, default=100)
    ap.add_argument("--time-budget-seconds", type=float, default=2.0)
    args = ap.parse_args()

    prep = Path(args.prep_dir)
    manifest = json.loads((prep / "manifest.json").read_text())
    model_path = prep / f"{args.model}.onnx"
    calib_path = prep / "calibration.npy"
    expected_model = manifest.get(f"{args.model}.onnx")
    expected_calib = manifest.get("calibration.npy")
    actual_model = sha256(model_path)
    actual_calib = sha256(calib_path)
    if expected_model is None:
        raise SystemExit(f"manifest has no SHA-256 for {args.model}.onnx")
    if actual_model != expected_model:
        raise SystemExit(
            f"model SHA mismatch for {args.model}: expected {expected_model}, got {actual_model}"
        )
    if actual_calib != expected_calib:
        raise SystemExit(
            f"calibration SHA mismatch: expected {expected_calib}, got {actual_calib}"
        )
    print(f"[sweep] SHA ok: model={actual_model[:16]}… calib={actual_calib[:16]}…")

    calibration = np.load(calib_path)
    out_dir = Path(args.out_root) / args.hardware_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    register_path = out_dir / f"{args.model}.jsonl"
    work_dir = Path(args.work_root) / args.hardware_tag / args.model

    env = {
        "hardware_tag": args.hardware_tag,
        "ort_version": ort.__version__,
        "onnxruntime_providers": ort.get_available_providers(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "cpu_count_logical": os.cpu_count(),
        "model_sha256": actual_model,
        "calibration_sha256": actual_calib,
        "target": args.target,
        "warmup_runs": args.warmup_runs,
        "benchmark_runs": args.benchmark_runs,
        "time_budget_seconds": args.time_budget_seconds,
        "model_path": str(model_path.resolve()),
    }
    env_path = out_dir / f"{args.model}.env.json"
    env_path.write_text(json.dumps(env, indent=2, sort_keys=True, default=str))
    print(f"[sweep] env: {env_path}")

    t0 = time.perf_counter()
    rows = run_sweep(
        str(model_path),
        calibration,
        register_path=register_path,
        seed=0,
        target=args.target,
        work_dir=work_dir,
        warmup_runs=args.warmup_runs,
        benchmark_runs=args.benchmark_runs,
        time_budget_seconds=args.time_budget_seconds,
        isolated=True,
    )
    wall = time.perf_counter() - t0
    status_counts: dict[str, int] = {}
    for row in rows:
        status_counts[row.get("status", "unknown")] = (
            status_counts.get(row.get("status", "unknown"), 0) + 1
        )
    print(
        f"[sweep] {args.hardware_tag}/{args.model}: {len(rows)} configs in {wall:.1f}s "
        f"status={status_counts}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
