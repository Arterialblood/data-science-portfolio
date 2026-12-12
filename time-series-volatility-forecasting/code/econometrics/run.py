"""
Run every model on one dataset: (tuning) -> estimation -> forecasts -> metrics and tests.

    python -m econometrics.run --dataset futures
    python -m econometrics.run --dataset forex --no-tune
    python -m econometrics.run --dataset stocks --quick
"""
import argparse
import json
import time
from datetime import datetime

import pandas as pd

from .config import ALL_MODELS, COMBINED, DATASETS, RESULTS, RunConfig
from .data import build_panel
from .evaluation import score
from .models import make_folds, run_models
from .tuning import tune


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=[*DATASETS, COMBINED], default="stocks")
    p.add_argument("--cutoffs", nargs="+", default=None)
    p.add_argument("--models", nargs="+", default=None, choices=ALL_MODELS)
    p.add_argument("--split-policy", choices=["fixed", "expanding", "rolling"], default="fixed")
    p.add_argument("--refit-every", type=int, default=252)
    p.add_argument("--window", type=int, default=1000)
    p.add_argument("--start"); p.add_argument("--end")
    p.add_argument("--garch-dist", choices=["normal", "t"], default="normal")
    p.add_argument("--no-tune", action="store_true")
    p.add_argument("--tune-years", type=int, default=2)
    p.add_argument("--quick", action="store_true", help="3 assets, to check the code")
    p.add_argument("--n-jobs", type=int, default=-1)
    a = p.parse_args(argv)

    cfg = RunConfig(dataset=a.dataset, split_policy=a.split_policy, refit_every=a.refit_every,
                    window=a.window, start=a.start, end=a.end, garch_dist=a.garch_dist,
                    tune=not a.no_tune, tune_years=a.tune_years, quick=a.quick, n_jobs=a.n_jobs)
    if a.cutoffs:
        cfg.cutoffs = a.cutoffs
    if a.models:
        cfg.models = a.models if cfg.benchmark in a.models else [cfg.benchmark, *a.models]

    t0 = time.time()
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + f"_{cfg.split_policy}_{'tuned' if cfg.tune else 'default'}"
    out = RESULTS / cfg.dataset / run_id
    out.mkdir(parents=True, exist_ok=True)

    panel, mask_log = build_panel(cfg)
    print(f"{cfg.dataset}: {len(panel):,} rows, {panel['symbol'].nunique()} assets, "
          f"{len(mask_log)} masked asset-days")

    metrics, tuning_tables, chosen = [], [], {}
    for cutoff in cfg.cutoffs:
        if cfg.tune:
            hyper, table = tune(panel, cutoff, cfg)
            table.insert(0, "cutoff", cutoff)
            tuning_tables.append(table)
        else:
            hyper = None
        folds = make_folds(panel["date"], cutoff, cfg)
        H, LOGF, params = run_models(panel, folds, cfg, hyper)
        test = panel["date"] >= pd.Timestamp(cutoff)
        m = score(panel, H, LOGF, test, cfg)
        m.insert(0, "cutoff", cutoff)
        metrics.append(m)
        chosen[cutoff] = hyper
        print(f"\ncutoff {cutoff}")
        print(m[["qlike_rank", "model", "qlike", "mse_log_rv", "dm_pvalue_vs_benchmark", "in_mcs"]]
              .to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    pd.concat(metrics).to_csv(out / "metrics.csv", index=False)
    if tuning_tables:
        pd.concat(tuning_tables).to_csv(out / "tuning.csv", index=False)
    mask_log.to_csv(out / "masked_days.csv", index=False)
    json.dump({"run_id": run_id, "runtime_seconds": round(time.time() - t0, 1),
               "settings": cfg.to_dict(), "hyperparameters": chosen},
              open(out / "run_config.json", "w"), indent=2, default=str)
    print(f"\nresults written to {out}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
