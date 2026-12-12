"""
Hyperparameter selection by walk-forward validation (no information after the cutoff).

The `tune_years` years before the cutoff are one-year validation blocks. For each block,
every candidate is estimated on all the data before the block and forecasts the block.
The candidate with the lowest QLIKE over all blocks, all assets together, is kept.
"""
import itertools

import numpy as np
import pandas as pd

from .evaluation import qlike
from .models import default_hyper, make_folds, run_specs

GRIDS = {
    "EWMA": [{"lambda": l} for l in (0.80, 0.85, 0.90, 0.94, 0.97, 0.99)],
    "ARCH": [{"p": p, "dist": d} for p in (1, 3, 5, 10, 22) for d in ("normal", "t")],
    "GARCH": [{"p": p, "q": q, "dist": d} for p in (1, 2) for q in (1, 2) for d in ("normal", "t")],
    "GJR-GARCH": [{"p": 1, "q": q, "dist": d} for q in (1, 2) for d in ("normal", "t")],
    "EGARCH": [{"p": 1, "q": q, "dist": d} for q in (1, 2) for d in ("normal", "t")],
    "MEM": [{"p": p, "q": q} for p in (1, 2) for q in (1, 2)],
    "AMEM": [{"p": p, "q": q} for p in (1, 2) for q in (1, 2)],
    "HAR": [{"pooling": p, "estimator": e} for p in ("pooled", "per_asset") for e in ("ols", "wls")],
    "HARQ": [{"pooling": p, "estimator": e} for p in ("pooled", "per_asset") for e in ("ols", "wls")],
    "logHAR": [{"pooling": p} for p in ("pooled", "per_asset")],
    "logHAR-MJ": [{"pooling": p} for p in ("pooled", "per_asset")],
    "logSHAR": [{"pooling": p} for p in ("pooled", "per_asset")],
}


def tune(panel, cutoff, cfg):
    """Returns (chosen hyperparameters per model, table of every candidate)."""
    hyper = default_hyper(cfg)
    cutoff = pd.Timestamp(cutoff)
    blocks = [(cutoff - pd.DateOffset(years=k + 1), cutoff - pd.DateOffset(years=k))
              for k in reversed(range(cfg.tune_years))]
    specs = {}
    for m in cfg.models:
        for j, hp in enumerate(GRIDS.get(m, [])):
            specs[f"{m}#{j}"] = (m, hp)
    if not specs:
        return hyper, pd.DataFrame()
    losses = {label: [] for label in specs}
    for b0, b1 in blocks:
        sub = panel[panel["date"] < b1]
        folds = make_folds(sub["date"], b0, cfg)
        H, _, _ = run_specs(sub, folds, specs, cfg)
        in_block = (sub["date"] >= b0) & (sub["date"] < b1) & sub["target_rv"].notna()
        ok = in_block & H.notna().all(axis=1)
        for label in specs:
            losses[label].append(qlike(sub.loc[ok, "target_rv"], H.loc[ok, label]))
    rows = []
    for label, (m, hp) in specs.items():
        q = float(np.mean(np.concatenate(losses[label])))
        rows.append({"model": m, "candidate": label, **hp, "val_qlike": q})
    table = pd.DataFrame(rows)
    for m, g in table.groupby("model"):
        best = g.loc[g["val_qlike"].idxmin(), "candidate"]
        hyper[m] = specs[best][1]
    return hyper, table
