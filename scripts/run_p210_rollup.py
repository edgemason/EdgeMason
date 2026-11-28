"""Roll per-device P2.10 reports into the three cross-hardware tables.

Reads every ``docs/research/data/p2.10/<device>/report.json``, assembles
the three §5 tables from the spec:

    T1  Additive MAPE per (device × model)
    T2  Pooled-LOO additive vs best-candidate MAPE per device
    T3  Mechanism sign (stranded / contiguous residual ratio) per (device × model)

Emits:
    docs/research/data/p2.10/rollup.json      — machine-readable
    docs/research/data/p2.10/rollup.md        — human-readable markdown tables
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def fmt_pct(x: float | None) -> str:
    return "—" if x is None else f"{x * 100:.1f}%"


def fmt_ratio(x: float | None) -> str:
    return "—" if x is None else f"{x:.2f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="docs/research/data/p2.10")
    args = ap.parse_args()

    root = Path(args.root)
    devices = sorted(
        p.parent for p in root.glob("*/report.json")
    )
    if not devices:
        print(f"[rollup] no per-device reports under {root}", file=sys.stderr)
        return 2
    print(f"[rollup] devices: {[d.name for d in devices]}")

    reports: dict[str, dict] = {}
    for d in devices:
        reports[d.name] = json.loads((d / "report.json").read_text())

    models: list[str] = sorted({
        m
        for r in reports.values()
        for m in r["leave_one_model_out"]["candidates"]["additive"]
        .get("per_model_mape", {})
    })
    candidates: list[str] = sorted({
        c for r in reports.values() for c in r["leave_one_model_out"]["candidates"]
    })

    # T1 — additive MAPE per (device × model), pure additive (not LOO fold —
    # within-device additive is just the lookup residual on that device's data).
    t1: dict[str, dict[str, float | None]] = {}
    for dev, rep in reports.items():
        add = rep["leave_one_model_out"]["candidates"]["additive"]
        t1[dev] = dict(add.get("per_model_mape", {}))

    # T2 — pooled LOO additive vs best NON-additive candidate on that device.
    # "Best non-additive" means the strongest challenger, even if it loses to additive.
    t2: list[dict] = []
    for dev, rep in reports.items():
        cands = rep["leave_one_model_out"]["candidates"]
        add_mape = cands["additive"]["pooled_mape"]
        non_add = [
            (name, cand.get("pooled_mape"))
            for name, cand in cands.items()
            if name != "additive" and cand.get("pooled_mape") is not None
        ]
        best_name, best_mape = (None, None)
        if non_add:
            best_name, best_mape = min(non_add, key=lambda kv: kv[1])
        t2.append({
            "device": dev,
            "n_models": len(cands["additive"].get("per_model_mape", {})),
            "additive_mape": add_mape,
            "best_non_additive": best_name,
            "best_non_additive_mape": best_mape,
            "additive_wins": best_mape is None or best_mape >= add_mape,
            "additive_margin_abs_pct": (
                (best_mape - add_mape) * 100 if best_mape is not None else None
            ),
        })

    # T3 — mechanism sign per (device × model). Positive sign means stranding
    # the high-resolution head costs more; negative means it is cheaper. We
    # use the signed residual delta `stranded - contiguous` (µs), AND the
    # existing P2.9 ratio stranded_over_contiguous_ratio for continuity.
    t3: dict[str, dict[str, dict]] = {}
    for dev, rep in reports.items():
        t3[dev] = {}
        for model, mech in (rep.get("mechanism") or {}).items():
            strand = mech.get("stranded", {}).get("median_residual_us")
            cont = mech.get("contiguous", {}).get("median_residual_us")
            ratio = mech.get("stranded_over_contiguous_ratio")
            delta_us = None
            if strand is not None and cont is not None:
                delta_us = strand - cont
            sign = None
            if delta_us is not None:
                sign = "+" if delta_us > 0 else ("−" if delta_us < 0 else "0")
            t3[dev][model] = {
                "stranded_us": strand,
                "contiguous_us": cont,
                "delta_us": delta_us,
                "ratio_strand_over_contig": ratio,
                "sign": sign,
                "head": mech.get("head"),
                "next_layer": mech.get("next_layer"),
            }

    rollup = {
        "devices": [d.name for d in devices],
        "models": models,
        "candidates": candidates,
        "T1_additive_mape": t1,
        "T2_pooled_loo": t2,
        "T3_mechanism_sign": t3,
    }
    (root / "rollup.json").write_text(json.dumps(rollup, indent=2, sort_keys=True))

    lines: list[str] = []
    lines.append("# P2.10 cross-hardware roll-up\n")
    lines.append(f"Devices: `{', '.join(rollup['devices'])}`")
    lines.append(f"Models: `{', '.join(models)}`\n")

    lines.append("## T1 — Additive MAPE per (device × model)\n")
    header = ["device"] + models
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * len(header))
    for dev in rollup["devices"]:
        row = [dev] + [fmt_pct(t1.get(dev, {}).get(m)) for m in models]
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    lines.append("## T2 — Pooled LOO: additive vs best non-additive candidate per device\n")
    lines.append("| device | n_models | additive pooled MAPE | best non-additive | its pooled MAPE | gap (pp) | additive wins? |")
    lines.append("|---|---|---|---|---|---|---|")
    for row in t2:
        gap = row.get("additive_margin_abs_pct")
        gap_str = "—" if gap is None else f"+{gap:.1f}" if gap >= 0 else f"{gap:.1f}"
        lines.append(
            f"| {row['device']} | {row['n_models']} | "
            f"{fmt_pct(row['additive_mape'])} | "
            f"{row['best_non_additive'] or '—'} | "
            f"{fmt_pct(row['best_non_additive_mape'])} | "
            f"{gap_str} | "
            f"{'yes' if row['additive_wins'] else 'NO'} |"
        )
    lines.append("")

    lines.append("## T3 — Mechanism sign per (device × model)\n")
    lines.append(
        "`delta_us = median_residual(stranded) − median_residual(contiguous)`. "
        "A `+` sign means isolating the high-resolution head is *more expensive* "
        "than fusing it with the next fp32 layer; a `−` sign means it is *cheaper*.\n"
    )
    header = ["device"] + models
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * len(header))
    for dev in rollup["devices"]:
        row = [dev]
        for m in models:
            cell = t3.get(dev, {}).get(m)
            if cell is None or cell.get("delta_us") is None:
                row.append("—")
            else:
                row.append(f"{cell['sign']} ({cell['delta_us']:+.0f} µs, "
                           f"ratio {fmt_ratio(cell['ratio_strand_over_contig'])})")
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    (root / "rollup.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\n[rollup] wrote {root / 'rollup.json'} and {root / 'rollup.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
