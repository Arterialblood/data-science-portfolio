"""Paths, cutoffs, masked days and default hyperparameters of the econometrics branch."""
from dataclasses import dataclass, field, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # project root (holds data/ and results/)
DATA = ROOT / "data"
RESULTS = ROOT / "results"

DATASETS = {
    name: DATA / f"realized_variance_{name}_20261030" / f"realized_variance_{name}_20261030.csv"
    for name in ("stocks", "forex", "futures")
}
COMBINED = "combined"

# realized measures blanked on a masked asset-day
MEASURES = ["rv1", "rv5", "rv5_ss", "bv1", "bv5", "bv5_ss", "rsp1", "rsn1", "rsp5", "rsn5",
            "rsp5_ss", "rsn5_ss", "medrv1", "medrv5", "medrv5_ss", "minrv1", "minrv5",
            "minrv5_ss", "rk", "rq1", "rq5", "rq5_ss"]

# asset-days flagged in the shared EDA as data errors
BAD_DAYS = {
    "stocks": [("2023-01-24", s) for s in ("MCD", "NKE", "V", "WMT", "XOM")] + [("2016-09-27", "PG")],
    "forex": [],
    "futures": [("2009-12-29", "GC")],
}
# futures roll days: the price jump inflates rv5 but not the jump-robust bv5
JUMP_FILTER = {"stocks": None, "forex": None, "futures": 10.0}

CUTOFFS = ["2019-01-01", "2021-01-01"]
ALL_MODELS = ["RW", "EWMA", "EWMA-RV", "ARCH", "GARCH", "GJR-GARCH", "EGARCH",
              "HAR", "HARQ", "logHAR", "logHAR-MJ", "logSHAR", "MEM", "AMEM"]


@dataclass
class RunConfig:
    dataset: str = "stocks"
    start: str | None = None
    end: str | None = None
    symbols: list | None = None
    cutoffs: list = field(default_factory=lambda: list(CUTOFFS))
    split_policy: str = "fixed"          # fixed | expanding | rolling
    refit_every: int = 252
    window: int = 1000
    models: list = field(default_factory=lambda: list(ALL_MODELS))
    ewma_lambda: float = 0.94
    arch_p: int = 5
    garch_dist: str = "normal"
    har_pooling: str = "pooled"
    har_lags: tuple = (5, 22)
    min_train: int = 400
    tune: bool = True
    tune_years: int = 2
    benchmark: str = "logHAR"
    dm_lags: int | None = None
    mcs_size: float = 0.10
    mcs_reps: int = 2000
    mcs_block: int = 10
    seed: int = 0
    n_jobs: int = -1
    quick: bool = False

    def to_dict(self):
        d = asdict(self)
        d["har_lags"] = list(self.har_lags)
        return d
