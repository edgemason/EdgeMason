"""P2.9: pooled leave-one-model-out analysis and the mechanism table.

P2.7 and P2.8 both used one architecture (SqueezeNet) and within-model
cross-validation. This module runs the real generalisation test across
several architectures:

* ``leave_one_model_out`` fits each pre-declared candidate on all but one
  core architecture and predicts the held-out one, pooling predictions
  across folds so every config is scored exactly once. This is the primary
  validation protocol (spec P2.9 S5); within-model CV (``cost_model.
  cross_validate``) stays only as a descriptive continuity check.
* ``mechanism_table`` tests, per architecture, whether keeping the
  highest-resolution ("head") layer fp32 is cheap when the seam is pushed
  past it (the next excludable layer is also fp32) or expensive when the
  seam sits right at the head's output (the next excludable layer is int8).
  The head and "next layer" are derived purely from tensor size and graph
  order -- never from a layer name -- so the same code runs on every
  architecture.

Both reuse ``cost_model.fit_linear_model`` for the OLS fit; this module does
not reimplement that math, only the fold bookkeeping the spec calls for.
"""

from __future__ import annotations

import argparse
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

import numpy as np

from api.optimizer import cost_model
from api.optimizer.quantizer import Quantizer

# The six pre-declared candidates (P2.9 S4). Nothing is added after results
# are seen; "additive" is the no-fit baseline every other candidate is
# measured against.
DEFAULT_CANDIDATES: dict[str, tuple[str, ...]] = {
    "additive": (),
    "p2.7": ("seam_bytes", "stranded_fp32_bytes"),
    "max_fp32": ("max_fp32_tensor",),
    "islands": ("island_count",),
    "max_seam": ("max_seam_resolution",),
    "full": (
        "seam_bytes",
        "stranded_fp32_bytes",
        "max_fp32_tensor",
        "island_count",
        "max_seam_resolution",
    ),
}


def _usable_rows(rows: Sequence[Mapping[str, object]]) -> list[Mapping[str, object]]:
    """Rows that carry a measurement; failed rows are counted but never fitted (B-59)."""
    return [
        row
        for row in rows
        if row.get("status", "ok") == "ok" and row.get("measured_p50_us") is not None
    ]

def _mape(predictions: Sequence[float], actual: Sequence[float]) -> float:
    predictions_arr = np.array(predictions, dtype=float)
    actual_arr = np.array(actual, dtype=float)
    if np.any(actual_arr <= 0):
        raise ValueError("measured latencies must be positive for MAPE")
    return float(np.mean(np.abs(predictions_arr - actual_arr) / actual_arr))


def _predict_row(row: Mapping[str, object], coefficients: Mapping[str, float]) -> float:
    """additive + sum(coefficient * feature) for one row, reading raw register fields."""
    total = float(row["additive_pred_us"])  # type: ignore[arg-type]
    for name, coefficient in coefficients.items():
        total += float(coefficient) * float(row[name])  # type: ignore[arg-type]
    return total


def leave_one_model_out(
    datasets: Mapping[str, Sequence[Mapping[str, object]]],
    candidates: Mapping[str, Sequence[str]] | None = None,
) -> dict:
    """Pooled leave-one-model-out validation (P2.9 S5, primary protocol).

    For each core architecture, fit each candidate on the other architectures'
    usable rows and predict the held-out architecture's usable rows. Held-out
    predictions are pooled across folds so every config is scored exactly
    once. Report, per candidate: pooled MAPE, per-model MAPE, the additive
    baseline MAPE on the same held-out rows, per-fold coefficients and their
    min/max/std, and the row count scored.

    Raises whatever ``cost_model.fit_linear_model`` raises when a fold has
    too few usable rows to identify its coefficients, or a selected feature
    is missing from a row -- this is an integrity failure (spec S9), not
    something this function should mask.
    """
    resolved_candidates = dict(candidates) if candidates is not None else DEFAULT_CANDIDATES
    models = sorted(datasets)
    usable_by_model = {name: _usable_rows(rows) for name, rows in datasets.items()}
    row_counts = {
        name: {
            "usable": len(usable_by_model[name]),
            "failed": len(rows) - len(usable_by_model[name]),
        }
        for name, rows in datasets.items()
    }

    candidate_reports: dict[str, dict] = {}
    for candidate_name, features in resolved_candidates.items():
        names = tuple(features)
        folds: list[dict] = []
        per_model_actual: dict[str, list[float]] = defaultdict(list)
        per_model_pred: dict[str, list[float]] = defaultdict(list)
        pooled_actual: list[float] = []
        pooled_pred: list[float] = []
        pooled_additive: list[float] = []

        for held_out in models:
            train_rows = [
                row
                for name in models
                if name != held_out
                for row in usable_by_model[name]
            ]
            test_rows = usable_by_model[held_out]
            model = cost_model.fit_linear_model(train_rows, names)

            fold_actual: list[float] = []
            fold_pred: list[float] = []
            fold_additive: list[float] = []
            for row in test_rows:
                actual = float(row["measured_p50_us"])  # type: ignore[arg-type]
                additive = float(row["additive_pred_us"])  # type: ignore[arg-type]
                fold_actual.append(actual)
                fold_pred.append(_predict_row(row, model.coefficients))
                fold_additive.append(additive)

            folds.append(
                {
                    "held_out_model": held_out,
                    "n_train": len(train_rows),
                    "n_test": len(test_rows),
                    "coefficients": dict(model.coefficients),
                    "mape": _mape(fold_pred, fold_actual) if fold_actual else None,
                    "additive_mape": _mape(fold_additive, fold_actual) if fold_actual else None,
                }
            )
            per_model_actual[held_out] = fold_actual
            per_model_pred[held_out] = fold_pred
            pooled_actual.extend(fold_actual)
            pooled_pred.extend(fold_pred)
            pooled_additive.extend(fold_additive)

        per_model_mape = {
            name: _mape(per_model_pred[name], per_model_actual[name]) for name in models
        }
        stability: dict[str, dict[str, float]] = {}
        mean_coefficients: dict[str, float] = {}
        for name in names:
            values = [fold["coefficients"][name] for fold in folds]
            stability[name] = {
                "min": float(min(values)),
                "max": float(max(values)),
                "std": float(np.std(values)),
            }
            mean_coefficients[name] = float(statistics.mean(values))

        candidate_reports[candidate_name] = {
            "features": list(names),
            "pooled_mape": _mape(pooled_pred, pooled_actual),
            "additive_mape_pooled": _mape(pooled_additive, pooled_actual),
            "per_model_mape": per_model_mape,
            "folds": folds,
            "n_scored": len(pooled_actual),
            "coefficients": mean_coefficients,
            "stability": stability,
        }

    return {"row_counts": row_counts, "candidates": candidate_reports}


def _group_stats(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    if not rows:
        return {"n": 0, "median_measured_us": None, "median_residual_us": None}
    measured = [float(row["measured_p50_us"]) for row in rows]  # type: ignore[arg-type]
    residual = [
        float(row["measured_p50_us"]) - float(row["additive_pred_us"])  # type: ignore[arg-type]
        for row in rows
    ]
    return {
        "n": len(rows),
        "median_measured_us": float(statistics.median(measured)),
        "median_residual_us": float(statistics.median(residual)),
    }


def mechanism_table(
    datasets: Mapping[str, Sequence[Mapping[str, object]]],
    metadata: Mapping[str, Mapping[str, object]],
) -> dict[str, dict]:
    """Per-model seam-at-high-resolution mechanism test (P2.9 S5, last paragraph).

    ``metadata[model]`` must carry ``vocabulary`` (excludable layer names in
    graph order) and ``layer_sizes`` (output element count per layer). The
    head is the vocabulary layer with the largest output tensor, ties broken
    by graph order (earliest wins) -- never a hardcoded layer name. Configs
    with the head in fp32 split into "contiguous" (the next excludable layer
    is also fp32) and "stranded" (the next excludable layer is int8).
    """
    report: dict[str, dict] = {}
    for model_name, rows in datasets.items():
        model_metadata = metadata[model_name]
        vocabulary = list(model_metadata["vocabulary"])  # type: ignore[arg-type]
        layer_sizes = model_metadata["layer_sizes"]  # type: ignore[assignment]
        if not vocabulary:
            raise ValueError(f"model {model_name!r} has an empty vocabulary")

        head = max(
            vocabulary,
            key=lambda name: (layer_sizes[name], -vocabulary.index(name)),  # type: ignore[index]
        )
        head_index = vocabulary.index(head)
        next_layer = vocabulary[head_index + 1] if head_index + 1 < len(vocabulary) else None

        usable = _usable_rows(rows)
        head_rows = [row for row in usable if head in (row.get("fp32_nodes") or [])]
        if next_layer is None:
            contiguous_rows: list[Mapping[str, object]] = []
            stranded_rows = list(head_rows)
        else:
            contiguous_rows = [
                row for row in head_rows if next_layer in (row.get("fp32_nodes") or [])
            ]
            stranded_rows = [
                row for row in head_rows if next_layer not in (row.get("fp32_nodes") or [])
            ]

        contiguous_stats = _group_stats(contiguous_rows)
        stranded_stats = _group_stats(stranded_rows)
        ratio = None
        contiguous_median = contiguous_stats["median_measured_us"]
        stranded_median = stranded_stats["median_measured_us"]
        if contiguous_median is not None and stranded_median is not None and contiguous_median:
            ratio = float(stranded_median) / float(contiguous_median)  # type: ignore[arg-type]

        report[model_name] = {
            "head": head,
            "next_layer": next_layer,
            "contiguous": contiguous_stats,
            "stranded": stranded_stats,
            "stranded_over_contiguous_ratio": ratio,
        }
    return report


def collect_model_metadata(
    model_path: str,
    rows: Sequence[Mapping[str, object]],
    *,
    work_dir: str | Path = "temp_models/multi_model/metadata",
) -> dict[str, object]:
    """Vocabulary (graph order) and layer sizes for the mechanism table.

    `quantizer.excludable_node_names` lists every op type ONNX Runtime *can*
    quantize, but `run_sweep`'s actual config vocabulary is the narrower
    intersection with the additive lookup: a layer ORT fuses away in one
    precision (e.g. a Relu folded into its Conv under fp32) never gets a
    lookup entry and so is never offered to `generate_decorrelated_configs`.
    Taking the union of `fp32_nodes` actually recorded in `rows` recovers
    that same narrower set without rebuilding the lookup table, so `head`
    and `next_layer` below are chosen from layers that configs could
    actually place, not from the full quantizable-op superset.
    """
    work = Path(work_dir) / "models"
    work.mkdir(parents=True, exist_ok=True)
    quantizer = Quantizer(str(work))
    fp32_path = quantizer.create_fp32(model_path)
    geometry = cost_model.build_geometry(fp32_path)
    full_vocabulary = quantizer.excludable_node_names(model_path)
    used: set[str] = set()
    for row in rows:
        used.update(cast("list[str]", row.get("fp32_nodes") or []))
    vocabulary = [name for name in full_vocabulary if name in used]
    layer_sizes = cost_model.layer_output_elements(geometry, vocabulary)
    return {"vocabulary": vocabulary, "layer_sizes": layer_sizes}


def _parse_named_paths(items: Sequence[str] | None) -> dict[str, str]:
    """Parse repeatable ``name=path`` CLI arguments into a dict."""
    parsed: dict[str, str] = {}
    for item in items or ():
        name, _, path = item.partition("=")
        if not path:
            raise ValueError(f"expected name=path, got {item!r}")
        parsed[name] = path
    return parsed


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--register",
        action="append",
        required=True,
        help="model=register.jsonl, repeatable (one per core architecture)",
    )
    parser.add_argument(
        "--base-model",
        action="append",
        default=None,
        help="model=model.onnx, repeatable; enables the mechanism table for that model",
    )
    parser.add_argument("--report", required=True, help="output report JSON")
    args = parser.parse_args(argv)

    registers = _parse_named_paths(args.register)
    datasets = {name: cost_model.load_register(path) for name, path in registers.items()}

    loo_report = leave_one_model_out(datasets)

    mechanism_report: dict[str, dict] = {}
    base_models = _parse_named_paths(args.base_model)
    if base_models:
        metadata = {
            name: collect_model_metadata(path, datasets[name])
            for name, path in base_models.items()
        }
        mechanism_report = mechanism_table(
            {name: datasets[name] for name in metadata}, metadata
        )

    report = {"leave_one_model_out": loo_report, "mechanism": mechanism_report}
    cost_model.write_report(report, args.report)

    for name, candidate in loo_report["candidates"].items():
        print(f"{name}: pooled MAPE={candidate['pooled_mape']:.1%} n={candidate['n_scored']}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
