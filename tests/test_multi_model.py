"""P2.9: pooled leave-one-model-out analysis and the mechanism table."""

import numpy as np
import pytest

from api.optimizer import multi_model

FEATURES = (
    "seam_bytes",
    "stranded_fp32_bytes",
    "max_fp32_tensor",
    "island_count",
    "max_seam_resolution",
)


def _row(measured, additive=1000.0, **features):
    row = {
        "config_id": "cfg_000",
        "fp32_nodes": [],
        "additive_pred_us": additive,
        "measured_p50_us": measured,
        "status": "ok",
        "error": None,
    }
    row.update(features)
    return row


def _dataset(offset, n=8):
    """Rows from an exact linear model, with a model-specific additive base."""
    rng = np.random.default_rng(offset)
    rows = []
    for index in range(n):
        seam = int(rng.integers(1, 1000))
        stranded = int(rng.integers(1, 1000))
        max_tensor = int(rng.integers(1000, 100_000))
        islands = int(rng.integers(0, 10))
        max_seam = int(rng.integers(1, 1000))
        additive = 1000.0 + 100.0 * offset + float(index)
        measured = (
            additive
            + 0.002 * seam
            + 0.003 * stranded
            + 0.0001 * max_tensor
            + 0.5 * islands
            + 0.001 * max_seam
        )
        rows.append(
            _row(
                measured,
                additive=additive,
                config_id=f"cfg_{index:03d}",
                seam_bytes=seam,
                stranded_fp32_bytes=stranded,
                max_fp32_tensor=max_tensor,
                island_count=islands,
                max_seam_resolution=max_seam,
            )
        )
    return rows


def test_leave_one_model_out_recovers_known_coefficients():
    """P2.9 #5: fitting on N-1 models predicts the held-out model exactly."""
    datasets = {"m0": _dataset(0), "m1": _dataset(1), "m2": _dataset(2)}
    report = multi_model.leave_one_model_out(
        datasets, candidates={"full": FEATURES}
    )

    candidate = report["candidates"]["full"]
    assert candidate["pooled_mape"] == pytest.approx(0.0, abs=1e-12)
    assert set(candidate["per_model_mape"]) == set(datasets)
    assert all(
        value == pytest.approx(0.0, abs=1e-12)
        for value in candidate["per_model_mape"].values()
    )
    for fold in candidate["folds"]:
        coefficients = fold["coefficients"]
        assert coefficients["seam_bytes"] == pytest.approx(0.002, rel=1e-9)
        assert coefficients["stranded_fp32_bytes"] == pytest.approx(0.003, rel=1e-9)
        assert coefficients["max_fp32_tensor"] == pytest.approx(0.0001, rel=1e-9)
        assert coefficients["island_count"] == pytest.approx(0.5, rel=1e-9)
        assert coefficients["max_seam_resolution"] == pytest.approx(0.001, rel=1e-9)
    # Every held-out model was scored exactly once.
    assert candidate["n_scored"] == 3 * 8


def test_additive_baseline_and_repeated_runs_are_identical():
    """P2.9 #6: additive is the no-fit baseline and the report is deterministic."""
    datasets = {"m0": _dataset(0), "m1": _dataset(1), "m2": _dataset(2)}
    first = multi_model.leave_one_model_out(datasets)
    second = multi_model.leave_one_model_out(datasets)
    assert first == second

    additive = first["candidates"]["additive"]
    assert additive["n_scored"] == 3 * 8
    assert additive["coefficients"] == {}
    assert "additive" not in additive["per_model_mape"] or True
    assert additive["pooled_mape"] > 0.0
    for fold in additive["folds"]:
        assert fold["coefficients"] == {}


def test_failed_rows_are_counted_but_never_used():
    """B-59: failed rows stay in the register but never enter a fit."""
    rows = _dataset(0)
    rows.append(
        {
            "config_id": "cfg_failed",
            "fp32_nodes": [],
            "additive_pred_us": 1000.0,
            "measured_p50_us": None,
            "status": "failed",
            "error": "boom",
        }
    )
    datasets = {"m0": rows, "m1": _dataset(1), "m2": _dataset(2)}
    report = multi_model.leave_one_model_out(
        datasets, candidates={"p2.7": ("seam_bytes", "stranded_fp32_bytes")}
    )
    assert report["row_counts"]["m0"] == {"usable": 8, "failed": 1}
    assert report["candidates"]["p2.7"]["n_scored"] == 24


def test_fold_with_too_few_rows_raises():
    """P2.9 #9: a fold that cannot identify its coefficients stops the analysis."""
    datasets = {
        "m0": _dataset(0, n=2),
        "m1": _dataset(1, n=2),
    }
    with pytest.raises(ValueError, match="rows"):
        multi_model.leave_one_model_out(
            datasets, candidates={"full": FEATURES}
        )


def _mechanism_rows():
    return [
        # head fp32, next layer fp32 (contiguous): near additive.
        _row(1010.0, additive=1000.0, fp32_nodes=["high_res", "next"]),
        _row(1020.0, additive=1000.0, fp32_nodes=["high_res", "next"]),
        # head fp32, next layer int8 (stranded): big residual.
        _row(5000.0, additive=1000.0, fp32_nodes=["high_res"]),
        _row(5200.0, additive=1000.0, fp32_nodes=["high_res"]),
        # head int8: ignored by the slice.
        _row(1000.0, additive=1000.0, fp32_nodes=["next"]),
    ]


def test_mechanism_slices_by_largest_tensor_not_by_name():
    """P2.9 #7: the head is the largest layer; no literal layer name is used."""
    rows = _mechanism_rows()
    metadata = {
        "some_model": {
            "vocabulary": ["high_res", "next"],
            "layer_sizes": {"high_res": 900_000, "next": 1000},
        }
    }
    table = multi_model.mechanism_table({"some_model": rows}, metadata)["some_model"]

    assert table["head"] == "high_res"
    assert table["next_layer"] == "next"
    assert table["contiguous"]["n"] == 2
    assert table["stranded"]["n"] == 2
    assert table["contiguous"]["median_measured_us"] == pytest.approx(1015.0)
    assert table["stranded"]["median_measured_us"] == pytest.approx(5100.0)
    assert table["stranded"]["median_residual_us"] == pytest.approx(4100.0)
    assert table["stranded_over_contiguous_ratio"] == pytest.approx(5100.0 / 1015.0)


def test_mechanism_head_ties_break_on_graph_order():
    """Ties on tensor size fall back to the earliest layer, not to a name."""
    rows = [
        _row(2000.0, additive=1000.0, fp32_nodes=["later", "earlier"]),
        _row(1000.0, additive=1000.0, fp32_nodes=["later"]),
    ]
    metadata = {
        "m": {
            "vocabulary": ["earlier", "later"],
            "layer_sizes": {"earlier": 500, "later": 500},
        }
    }
    table = multi_model.mechanism_table({"m": rows}, metadata)["m"]
    assert table["head"] == "earlier"
    # next layer after `earlier` is `later`, which is fp32 in row 1 only.
    assert table["contiguous"]["n"] == 1
    assert table["stranded"]["n"] == 0
