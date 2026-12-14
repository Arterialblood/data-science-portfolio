# Data science portfolio — Bohong Wang

Code and results behind the projects on my CV. I am a student in the CentraleSupélec × ESSEC MSc in Data Science & Business Analytics.
Every folder has its own README with results and instructions to run it.

## Market risk and derivatives
[**Three Python studies**](market-risk) on barrier option Greeks, DV01 hedging and rolling equity VaR/ES. Includes model checks, scenario P&L and coverage tests.

## Deep learning
**[`deep-learning-pytorch/`](deep-learning-pytorch)**: four PyTorch labs, from hand-written backpropagation to CNNs, ResNets, transfer learning and recurrent sequence models.
- ResNet from scratch: 99.4% test accuracy with 7x fewer parameters than a plain ConvNet.
- Fine-tuned ResNet-18: ~95% validation accuracy, against ~67% when trained from scratch.
- Class-weighted BiLSTM on 18 imbalanced classes: balanced accuracy 0.53, against 0.46 for a plain RNN.

## Signal processing
**[`signal-processing-ppg-kalman/`](signal-processing-ppg-kalman)**: heart-rate tracking from a noisy PPG signal.
- Band-pass filtering and Welch spectral estimation raise the SNR by about 8 dB.
- A local-level state space model is fitted by maximum likelihood, then tracked with a Kalman filter, an RTS smoother and a gated tracker.
- Heart-rate error drops from 8.6 to 4.8 bpm.

## Time series forecasting
**[`time-series-volatility-forecasting/`](time-series-volatility-forecasting)**: one-day-ahead realized-variance forecasting for 50 assets with 14 GARCH, HAR and MEM models.
- Walk-forward hyperparameter tuning.
- Models compared with QLIKE, Diebold-Mariano tests and the Model Confidence Set.

## Machine learning from scratch
**[`machine-learning-from-scratch/`](machine-learning-from-scratch)**: NumPy implementations of logistic regression, linear SVM, AUC, LDA/QDA, NMF and EM for Gaussian mixtures.

## Big data
**[`big-data-spark/`](big-data-spark)**: MinHash/LSH near-duplicate detection, PageRank mass analysis, PySpark DataFrame and RDD pipelines.

---
Notes: coursework folders follow the course templates; the `START CODE / END CODE` or `TODO` parts are my implementations. The volatility project and the MinHash homework were group work. Large or licensed datasets are not included.

Contact: bohong.wang@essec.edu
