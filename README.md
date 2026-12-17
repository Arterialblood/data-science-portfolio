# Bohong Wang | Quantitative finance & data science

I study data science at CentraleSupélec and ESSEC. My projects explore how to forecast volatility, test trading signals and measure the risks that remain after hedging.

## Selected research

| Research question | Evidence |
| --- | --- |
| [Which models forecast tomorrow’s realized variance?](time-series-volatility-forecasting/) | Across 14 models and 50 assets, logHAR with market and jump features had the lowest average QLIKE for stocks and FX in the test starting in 2019. |
| [Does a rough volatility model generalize to unseen maturities?](https://github.com/Arterialblood/Volatility-Factors/tree/main/rough-volatility/benchmark) | On one SPX snapshot, quadratic rough Heston lost its lead when the simulation grid was refined. |
| [Can higher volatility hurt a call holder?](market-risk/) | With spot and strike at 100 and an upper barrier at 120, Vega changed from +0.0354 to −0.0527 per volatility point when monitoring changed from maturity only to continuous. |

## Volatility & forecasting

- [GARCH, HAR and MEM](time-series-volatility-forecasting/) · Walk-forward tuning, QLIKE, Diebold–Mariano tests and the Model Confidence Set.
- [Rough volatility](https://github.com/Arterialblood/Volatility-Factors/tree/main/rough-volatility) · Separate experiments on realized variance, simulated smile dynamics and SPX option pricing.
- [Equity volatility factors in R](https://github.com/Arterialblood/Volatility-Factors) · GARCH and idiosyncratic volatility in stock selection.

## Systematic trading & alpha research

- [Industry rotation](https://github.com/Arterialblood/Dual-Objective-Genetic-Programming-Industry-Rotation-Strategy) · Genetic programming searches for signals using both information coefficient and ranking quality (NDCG). The portfolio rebalances weekly.
- [Bollinger bands and moving averages](https://github.com/Arterialblood/bollinger-band-strategy) · Rule-based entries and exits for an A-share backtest.
- [WorldQuant BRAIN research workflow](https://github.com/Arterialblood/wq-alpha-research) · Tooling for expression design, simulation diagnostics and in-sample checks.

## Derivatives, hedging & market risk

[Read the three studies](market-risk/) or go directly to the implementations.

![Barrier option Vega, bond hedge scenarios and equity losses on shared down days](market-risk/risk.svg)

| Study | Implementation |
| --- | --- |
| Barrier options | [Analytical prices, Brownian-bridge checks and Greeks](market-risk/barrier.py) |
| Yield curve risk | [Full revaluation of a DV01-matched 2Y/10Y hedge](market-risk/rates.py) |
| Equity downside | [Rolling VaR and expected shortfall](market-risk/equity.py) · [Coverage tests](market-risk/coverage.py) |

[Derivatives risk indicators](https://github.com/Arterialblood/derivatives-risk-factors) cover six signals including 0DTE activity, gamma exposure and index futures basis.

## Data science & engineering

### Deep learning
**[`deep-learning-pytorch/`](deep-learning-pytorch)**: four PyTorch labs, from hand-written backpropagation to CNNs, ResNets, transfer learning and recurrent sequence models.
- ResNet from scratch: 99.4% test accuracy with 7x fewer parameters than a plain ConvNet.
- Fine-tuned ResNet-18: ~95% validation accuracy, against ~67% when trained from scratch.
- Class-weighted BiLSTM on 18 imbalanced classes: balanced accuracy 0.53, against 0.46 for a plain RNN.

### Signal processing
**[`signal-processing-ppg-kalman/`](signal-processing-ppg-kalman)**: heart-rate tracking from a noisy PPG signal.
- Band-pass filtering and Welch spectral estimation raise the SNR by about 8 dB.
- A local-level state space model is fitted by maximum likelihood, then tracked with a Kalman filter, an RTS smoother and a gated tracker.
- Heart-rate error drops from 8.6 to 4.8 bpm.

### Machine learning from scratch
**[`machine-learning-from-scratch/`](machine-learning-from-scratch)**: NumPy implementations of logistic regression, linear SVM, AUC, LDA/QDA, NMF and EM for Gaussian mixtures.

### Big data
**[`big-data-spark/`](big-data-spark)**: MinHash/LSH near-duplicate detection, PageRank mass analysis, PySpark DataFrame and RDD pipelines.

---
Coursework folders follow the course templates; the `START CODE / END CODE` or `TODO` parts are my implementations. The volatility project and the MinHash homework were group work. Large or licensed datasets are not included.

[bohong.wang@essec.edu](mailto:bohong.wang@essec.edu)
