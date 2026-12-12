"""
Forecast evaluation: losses, Diebold-Mariano test and Model Confidence Set.

Tests are run on the *daily* loss averaged across assets, so that cross-sectional
correlation on a given day does not inflate the evidence.
"""
import numpy as np
import pandas as pd
from scipy import stats


def qlike(rv, h):
    ratio = np.asarray(rv) / np.asarray(h)
    return ratio - np.log(ratio) - 1


def newey_west_var(d, lags=None):
    """Long-run variance of the mean of d (Bartlett kernel)."""
    d = np.asarray(d, float) - np.mean(d)
    T = d.size
    if lags is None:
        lags = int(np.floor(4 * (T / 100) ** (2 / 9)))
    v = d @ d / T
    for k in range(1, lags + 1):
        w = 1 - k / (lags + 1)
        v += 2 * w * (d[k:] @ d[:-k]) / T
    return v / T


def diebold_mariano(loss_model, loss_bench, lags=None):
    """Two-sided DM test of equal predictive accuracy. Negative statistic = model better."""
    d = np.asarray(loss_model) - np.asarray(loss_bench)
    var = newey_west_var(d, lags)
    if var <= 0:
        return np.nan, np.nan
    stat = d.mean() / np.sqrt(var)
    return stat, 2 * stats.norm.sf(abs(stat))


def stationary_bootstrap_indices(T, reps, block, rng):
    """Politis-Romano stationary bootstrap: blocks of geometric length with mean `block`."""
    p = 1 / block
    idx = np.empty((reps, T), dtype=int)
    idx[:, 0] = rng.integers(0, T, reps)
    new_block = rng.random((reps, T)) < p
    jumps = rng.integers(0, T, (reps, T))
    for t in range(1, T):
        idx[:, t] = np.where(new_block[:, t], jumps[:, t], (idx[:, t - 1] + 1) % T)
    return idx


def model_confidence_set(losses: pd.DataFrame, size=0.10, reps=2000, block=10, seed=0):
    """
    Hansen, Lunde & Nason (2011) MCS with the range statistic T_R.
    `losses`: one column per model, one row per day. Returns {model: MCS p-value}.
    """
    rng = np.random.default_rng(seed)
    L = losses.to_numpy()
    T, M = L.shape
    idx = stationary_bootstrap_indices(T, reps, block, rng)
    boot_means = L[idx].mean(axis=1)                    # (reps, M)
    means = L.mean(axis=0)
    alive = list(range(M))
    pvals = {}
    running_max = 0.0
    while len(alive) > 1:
        a = np.array(alive)
        dbar = means[a][:, None] - means[a][None, :]               # (m, m)
        dboot = boot_means[:, a][:, :, None] - boot_means[:, a][:, None, :]
        var = ((dboot - dbar) ** 2).mean(axis=0)
        np.fill_diagonal(var, 1.0)
        t = dbar / np.sqrt(var)
        TR = np.abs(t).max()
        TR_boot = (np.abs(dboot - dbar) / np.sqrt(var)).max(axis=(1, 2))
        p = (TR_boot >= TR).mean()
        running_max = max(running_max, p)
        # eliminate the model with the largest average t-statistic against the others
        worst = a[np.argmax(t.sum(axis=1))]
        pvals[losses.columns[worst]] = running_max
        alive.remove(worst)
        if p >= size and running_max >= size:
            for k in alive:
                pvals[losses.columns[k]] = 1.0
            break
    else:
        pvals[losses.columns[alive[0]]] = 1.0
    return pvals


def score(panel, H, LOGF, test_mask, cfg):
    """
    Metrics table for one cutoff. Every model is scored on the same asset-days (those where
    all models have a forecast), like the other branches of the project.
    """
    models = list(H.columns)
    common = test_mask & H[models].notna().all(axis=1) & panel["target_rv"].notna()
    df = panel.loc[common, ["date", "symbol", "target", "target_rv"]].copy()
    rows = []
    daily = {}
    per_asset_loss = {}
    for m in models:
        q = pd.Series(qlike(df["target_rv"], H.loc[common, m]), index=df.index)
        daily[m] = q.groupby(df["date"]).mean()
        per_asset_loss[m] = pd.DataFrame({"date": df["date"], "symbol": df["symbol"], "q": q})
        rows.append({
            "model": m, "n_forecasts": int(common.sum()), "qlike": float(np.mean(q)),
            "mse_log_rv": float(np.mean((df["target"] - LOGF.loc[common, m]) ** 2)),
            "mse_rv": float(np.mean((df["target_rv"] - H.loc[common, m]) ** 2)),
        })
    out = pd.DataFrame(rows)
    daily = pd.DataFrame(daily)
    bench = cfg.benchmark
    bq = out.set_index("model").loc[bench, "qlike"]
    out["qlike_vs_benchmark_pct"] = 100 * (out["qlike"] / bq - 1)
    dm, better, worse = [], [], []
    for m in models:
        if m == bench:
            dm.append((np.nan, np.nan)); better.append(np.nan); worse.append(np.nan)
            continue
        dm.append(diebold_mariano(daily[m], daily[bench], cfg.dm_lags))
        b = w = 0
        pa, pb = per_asset_loss[m], per_asset_loss[bench]
        for s in pa["symbol"].unique():
            sel = pa["symbol"] == s
            stat, p = diebold_mariano(pa.loc[sel, "q"].to_numpy(), pb.loc[sel, "q"].to_numpy(), cfg.dm_lags)
            if p < 0.05:
                b += stat < 0
                w += stat > 0
        better.append(b); worse.append(w)
    out["dm_stat_vs_benchmark"] = [d[0] for d in dm]
    out["dm_pvalue_vs_benchmark"] = [d[1] for d in dm]
    out["assets_sig_better"], out["assets_sig_worse"] = better, worse
    out["n_assets"] = df["symbol"].nunique()
    mcs = model_confidence_set(daily, cfg.mcs_size, cfg.mcs_reps, cfg.mcs_block, cfg.seed)
    out["mcs_pvalue"] = out["model"].map(mcs)
    out["in_mcs"] = out["mcs_pvalue"] >= cfg.mcs_size
    out = out.sort_values("qlike").reset_index(drop=True)
    out.insert(0, "qlike_rank", np.arange(1, len(out) + 1))
    return out
