"""Thin wrapper: run `multi_model` over one device's registers.

Takes a directory of ``<model>.jsonl`` registers under
``docs/research/data/p2.10/<device>/`` and runs the unchanged
``api.optimizer.multi_model`` to emit ``<device>/report.json`` with
pooled leave-one-model-out MAPE, per-model MAPE for every candidate, and
a mechanism table.

Usage:
    python scripts/run_p210_analysis.py \\
        --device-dir docs/research/data/p2.10/github_x86_64 \\
        --prep-dir prep/
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from api.optimizer import multi_model  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device-dir", required=True)
    ap.add_argument(
        "--prep-dir",
        required=True,
        help="directory containing the preprocessed base <model>.onnx files",
    )
    args = ap.parse_args()

    device = Path(args.device_dir)
    prep = Path(args.prep_dir)
    registers = sorted(device.glob("*.jsonl"))
    if not registers:
        print(f"[analysis] no registers under {device}", file=sys.stderr)
        return 2

    cli: list[str] = []
    for r in registers:
        name = r.stem
        cli += ["--register", f"{name}={r}"]
        base = prep / f"{name}.onnx"
        if base.exists():
            cli += ["--base-model", f"{name}={base}"]
    report = device / "report.json"
    cli += ["--report", str(report)]

    print(f"[analysis] {device.name}: {len(registers)} register(s): "
          f"{[r.stem for r in registers]}")
    rc = multi_model.main(cli)
    if rc != 0:
        return rc
    print(f"[analysis] {device.name}: wrote {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
