# Heart-rate tracking from noisy PPG — filtering, spectral analysis and Kalman filtering

Basic signal-processing project built on the state space / Kalman filter chapter (lecture notes 7) of Forecasting & Predictive Analytics.

Pipeline (`ppg_kalman_hr.py`):
1. Simulated 6-min wrist PPG at 100 Hz (NeuroKit2) whose heart rate goes from rest to light exercise and back, corrupted by baseline wander, white noise, motion bursts and a periodic arm-swing artefact.
2. Zero-phase 4th-order Butterworth band-pass (0.5–4 Hz): SNR −4.1 dB → +4.0 dB.
3. Heart rate every 2 s from the dominant Welch spectral peak on 8 s windows.
4. Local-level state space model (random-walk HR + measurement noise) fitted by maximum likelihood; Kalman filter (online) and Rauch–Tung–Striebel smoother (offline).
5. Gated Kalman tracker: among the 3 strongest spectral peaks, take the one nearest the Kalman prediction, skip the update outside a 3-sigma gate.

Results (MAE vs reference HR measured on the clean signal):
| Method | MAE (bpm) | windows with error > 10 bpm |
|---|---:|---:|
| Spectral peak | 8.6 | 32% |
| Kalman filter | 8.6 | 36% |
| RTS smoother | 8.0 | – |
| Gated Kalman tracker | 4.8 | 18% |

Takeaway: a plain Kalman filter only averages the wrong motion peaks in; using the state space prediction to choose between spectral peaks is what removes most motion errors.

Run: `pip install numpy scipy matplotlib neurokit2` then `python ppg_kalman_hr.py`.
