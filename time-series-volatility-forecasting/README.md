# One-day-ahead volatility forecasting: GARCH vs HAR vs MEM

Econometrics branch of a team project (Forecasting & Predictive Analytics, CentraleSupélec × ESSEC, Nov 2026). Full team repository: https://github.com/ketanpr14-hub/Cross-Comparison-of-Classical-ML-Deep-Learning-Models-for-Volatility-Forecasting
Forecast tomorrow's realized variance (`rv5`, 5-minute realized variance) for 50 assets of the VOLARE files:
40 US stocks (2015–2026), 5 FX pairs and 5 futures (2009–2026), about 163k asset-days.

## Protocol
- Target: next-session `log(rv5)`, asset by asset; returns are open-to-close.
- Split: train before the cutoff, test after; cutoffs 2019-01-01 and 2021-01-01. Parameters are estimated on training data only, then rolled through the test days.
- Hyperparameter tuning: walk-forward validation on the two years before each cutoff (one-year blocks); lowest QLIKE wins.
- Loss: QLIKE = rv/h − log(rv/h) − 1 (lower is better); MSE on log RV and on RV also reported.
- Tests: two-sided Diebold-Mariano vs logHAR (Newey-West variance) on the cross-asset daily mean loss; Hansen-Lunde-Nason Model Confidence Set (range statistic, stationary bootstrap).
- Cleaning: contract-roll days of futures (rv5/bv5 > 10) and the data errors found in the EDA are masked.

## Models (`code/econometrics/models.py`)
RW, EWMA, EWMA-RV, ARCH, GARCH, GJR-GARCH, EGARCH (return based) · HAR, HARQ, logHAR, logHAR-MJ (market level + jump share), logSHAR (semi-variances), MEM, AMEM (realized-measure based).

## Main results (QLIKE, test from 2019)
| Dataset | Return GARCH | MEM | logHAR | Best model | Best QLIKE |
|---|---:|---:|---:|---|---:|
| Stocks | 0.2724 | 0.1945 | 0.1863 | logHAR-MJ | 0.1811 |
| FX | 0.2021 | 0.1552 | 0.1534 | logHAR-MJ | 0.1511 |
| Futures | 0.2115 | 0.1692 | 0.1698 | AMEM | 0.1674 |

Models that use realized measures beat return-based GARCH everywhere. On stocks, logHAR-MJ is the only model in the 90% Model Confidence Set (DM p ≈ 0.002 vs logHAR).
Full tables: `results_original_team_run/*_metrics.csv`; discussion (in Chinese): `analysis_notes_zh.md`.

## Files
| File | Role |
|---|---|
| `data.py` | loading, cleaning (masked days), HAR / jump / semi-variance features |
| `models.py` | the 14 models and the fixed / expanding / rolling split policies |
| `evaluation.py` | QLIKE, Diebold-Mariano, Model Confidence Set |
| `tuning.py` | walk-forward hyperparameter selection |
| `run.py` | runs everything on one dataset and writes `results/<dataset>/<run>/` |
| `config.py` | paths, cutoffs, masked days, defaults |

`data.py` and `models.py` are the files from the team repository. `config.py`, `evaluation.py`, `tuning.py` and `run.py` were rewritten for this portfolio from the protocol in the run configs, because only the model files were kept locally.

**Check of the rewrite:** re-running futures gives the same number of forecasts (9,778) and the same QLIKE as the team run to 4 decimals for 27 of 28 model × cutoff pairs (`results_rerun/futures`). On FX the forecast counts match. The return-based and MEM models match, and the HAR-family QLIKEs differ by up to about 0.02, because tuning picked different pooling options. The DM p-values are close, and MCS membership differs for a few borderline models (bootstrap details).

## Run
```sh
# put the VOLARE folders under data/  (e.g. data/realized_variance_futures_20261030/realized_variance_futures_20261030.csv)
cd code
pip install -r requirements.txt
python -m econometrics.run --dataset futures            # tuning + 14 models + tests, ~20 s
python -m econometrics.run --dataset stocks --no-tune   # default hyperparameters
```
The VOLARE data files are not included (about 100 MB).
