"""P2.9 sandbox exploration: can a NONLINEAR model beat additive leave-one-model-out?

Honest protocol, mirrors the executor's LOO:
 - 3 models x 150 configs, status ok.
 - Correction models predict the FRACTIONAL residual r = measured/additive - 1
   from graph-geometry features, then pred = additive * (1 + r_hat).
 - Leave-one-model-out: train on 2 architectures, score the held-out 3rd.
 - MAPE = mean(|pred-measured|/measured). Pool across all 450.
No tuning on the held-out fold. Report every candidate vs additive.
"""
import json, glob, os
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

DATA = "/run/media/dark/New Volume/Sem V Minor/edgemason-P2.9/docs/research/data/p2.9"
FEATS = ["seam_bytes", "stranded_fp32_bytes", "max_fp32_tensor",
         "island_count", "max_seam_resolution", "seam_count"]

rows = {}
for f in sorted(glob.glob(os.path.join(DATA, "*.jsonl"))):
    model = os.path.basename(f)[:-6]
    rr = []
    for line in open(f):
        d = json.loads(line)
        if d.get("status") != "ok":
            continue
        rr.append(d)
    rows[model] = rr
models = sorted(rows)
print("models:", {m: len(rows[m]) for m in models})

def mape(pred, meas):
    pred, meas = np.asarray(pred), np.asarray(meas)
    return float(np.mean(np.abs(pred - meas) / meas))

def arrays(rr):
    X = np.array([[r[k] for k in FEATS] for r in rr], float)
    add = np.array([r["additive_pred_us"] for r in rr], float)
    meas = np.array([r["measured_p50_us"] for r in rr], float)
    return X, add, meas

def loo(make_model):
    """Leave-one-model-out. Returns pooled mape and per-model."""
    all_pred, all_meas, per = [], [], {}
    for held in models:
        tr = [m for m in models if m != held]
        Xtr = np.vstack([arrays(rows[m])[0] for m in tr])
        addtr = np.concatenate([arrays(rows[m])[1] for m in tr])
        meastr = np.concatenate([arrays(rows[m])[2] for m in tr])
        rtr = meastr / addtr - 1.0            # fractional residual target
        Xte, addte, measte = arrays(rows[held])
        mdl = make_model()
        mdl.fit(Xtr, rtr)
        rhat = mdl.predict(Xte)
        pred = addte * (1.0 + rhat)
        per[held] = mape(pred, measte)
        all_pred.append(pred); all_meas.append(measte)
    pooled = mape(np.concatenate(all_pred), np.concatenate(all_meas))
    return pooled, per

# additive baseline
ap, am, aM = [], [], {}
for m in models:
    _, add, meas = arrays(rows[m])
    aM[m] = mape(add, meas); ap.append(add); am.append(meas)
print("\n=== additive baseline ===")
print("pooled MAPE %.4f" % mape(np.concatenate(ap), np.concatenate(am)), aM)

cands = {
    "GBM (200,depth3,lr.05)": lambda: GradientBoostingRegressor(
        n_estimators=200, max_depth=3, learning_rate=0.05, random_state=0),
    "RandomForest (300,depth6)": lambda: RandomForestRegressor(
        n_estimators=300, max_depth=6, random_state=0, n_jobs=-1),
    "GBM shallow (100,depth2,lr.1)": lambda: GradientBoostingRegressor(
        n_estimators=100, max_depth=2, learning_rate=0.1, random_state=0),
}
for name, mk in cands.items():
    pooled, per = loo(mk)
    print("\n=== %s (LOO, fractional-residual correction) ===" % name)
    print("pooled MAPE %.4f" % pooled, {k: round(v, 4) for k, v in per.items()})
