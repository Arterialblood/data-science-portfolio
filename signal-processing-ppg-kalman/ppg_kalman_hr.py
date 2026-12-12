"""
Heart-rate tracking from a noisy PPG signal: band-pass filtering, spectral
HR estimation and Kalman filtering / smoothing.

Pipeline
  1. Simulate a 6-minute PPG recording (100 Hz) whose true heart rate drifts
     between rest and light exercise, then corrupt it with baseline wander,
     white noise, short motion-artefact bursts and a periodic arm-swing
     artefact during exercise that competes with the cardiac peak.
  2. Clean it with a zero-phase Butterworth band-pass filter (0.5-4 Hz) and
     measure the SNR gain.
  3. Estimate HR every 2 s from the dominant peak of a Welch spectrum on an
     8 s sliding window.
  4. Track the HR with a local-level state space model
         x_t = x_{t-1} + w_t,  w_t ~ N(0, q)     (true HR, random walk)
         y_t = x_t + v_t,      v_t ~ N(0, r)     (noisy spectral estimate)
     whose variances (q, r) are fitted by maximum likelihood (Kalman filter
     prediction-error decomposition), then run the Kalman filter (online)
     and the Rauch-Tung-Striebel smoother (offline).
  5. Add a Kalman tracker that picks, among the strongest spectral peaks, the
     one closest to its own prediction (with a 3-sigma gate), so motion peaks
     are rejected rather than averaged in.
  6. Compare mean absolute error (bpm) of each stage against the true HR.

Run:  python ppg_kalman_hr.py      (needs numpy, scipy, matplotlib, neurokit2)
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import neurokit2 as nk
from scipy import signal
from scipy.optimize import minimize

rng = np.random.default_rng(7)
FS = 100                      # sampling rate (Hz)
DURATION = 360                # seconds

# ---------------------------------------------------------------- 1. data
# True HR profile: rest -> ramp up -> plateau -> recovery (bpm, 1 value / s)
t_sec = np.arange(DURATION)
hr_true_sec = np.interp(t_sec, [0, 60, 150, 240, 300, 360], [65, 66, 105, 110, 80, 72])
hr_true_sec = hr_true_sec + np.cumsum(rng.normal(0, 0.3, DURATION))   # small random drift

# Build a PPG with time-varying HR by stitching 10 s segments
segments = []
for start in range(0, DURATION, 10):
    hr_seg = float(hr_true_sec[start:start + 10].mean())
    seg = nk.ppg_simulate(duration=10, sampling_rate=FS, heart_rate=hr_seg,
                          frequency_modulation=0.05, ibi_randomness=0.05,
                          drift=0, motion_amplitude=0, powerline_amplitude=0,
                          burst_number=0, random_state=int(rng.integers(1e6)))
    segments.append(seg)
clean = np.concatenate(segments)
clean = (clean - clean.mean()) / clean.std()
n = clean.size
t = np.arange(n) / FS

# Noise: baseline wander + white noise + motion-artefact bursts
wander = 1.2 * np.sin(2 * np.pi * 0.08 * t) + 0.6 * np.sin(2 * np.pi * 0.21 * t + 1.0)
white = rng.normal(0, 1.0, n)
motion = np.zeros(n)
for c in rng.choice(np.arange(5 * FS, n - 5 * FS), size=12, replace=False):
    L = int(rng.integers(2 * FS, 5 * FS))
    burst = rng.normal(0, 2.5, L) * np.hanning(L)
    motion[c:c + L] += burst[: max(0, min(L, n - c))]
# Periodic motion artefact during exercise (arm swing near, but not at, the HR
# frequency): it creates competing spectral peaks, as in real wrist PPG.
cadence_hz = 1.25 + 0.15 * np.sin(2 * np.pi * t / 90)
swing_amp = 1.6 * np.clip((t - 100) / 40, 0, 1) * np.clip((300 - t) / 40, 0, 1)
swing_amp *= 0.6 + 0.4 * (rng.random(n) > 0.0) * np.abs(np.sin(2 * np.pi * t / 23))
periodic_motion = swing_amp * np.sin(2 * np.pi * np.cumsum(cadence_hz) / FS)
raw = clean + wander + white + motion + periodic_motion


def snr_db(sig, ref):
    noise = sig - ref
    return 10 * np.log10(np.sum(ref ** 2) / np.sum(noise ** 2))


# ---------------------------------------------------------------- 2. band-pass
sos = signal.butter(4, [0.5, 4.0], btype="bandpass", fs=FS, output="sos")
filtered = signal.sosfiltfilt(sos, raw)
# scale filtered signal to the reference before computing SNR
filtered_scaled = filtered * (np.dot(filtered, clean) / np.dot(filtered, filtered))

# ---------------------------------------------------------------- 3. spectral HR
WIN, STEP = 8 * FS, 2 * FS
centers, hr_spec, hr_ref, candidates = [], [], [], []
for s in range(0, n - WIN + 1, STEP):
    seg = filtered[s:s + WIN]
    f, pxx = signal.welch(seg, fs=FS, nperseg=4 * FS, noverlap=3 * FS, nfft=16 * FS)
    band = (f >= 0.7) & (f <= 3.5)            # 42-210 bpm
    fb, pb = f[band], pxx[band]
    hr_spec.append(60 * fb[np.argmax(pb)])
    pk, _ = signal.find_peaks(pb)
    top = pk[np.argsort(pb[pk])[::-1][:3]] if pk.size else np.array([np.argmax(pb)])
    candidates.append(60 * fb[top])
    c = (s + WIN / 2) / FS
    centers.append(c)
    # reference HR measured on the clean (noise-free) signal, same window
    fc, pc = signal.welch(clean[s:s + WIN], fs=FS, nperseg=4 * FS, noverlap=3 * FS, nfft=16 * FS)
    bc = (fc >= 0.7) & (fc <= 3.5)
    hr_ref.append(60 * fc[bc][np.argmax(pc[bc])])
centers, hr_spec, hr_ref = map(np.asarray, (centers, hr_spec, hr_ref))

# ---------------------------------------------------------------- 4. Kalman
def kalman_filter(y, q, r, x0, p0):
    T = y.size
    xf, pf, xp, pp = (np.empty(T) for _ in range(4))
    loglik = 0.0
    x, p = x0, p0
    for k in range(T):
        x_pred, p_pred = x, p + q                # predict
        s = p_pred + r                           # innovation variance
        e = y[k] - x_pred                        # innovation
        loglik += -0.5 * (np.log(2 * np.pi * s) + e ** 2 / s)
        kgain = p_pred / s                       # update
        x = x_pred + kgain * e
        p = (1 - kgain) * p_pred
        xp[k], pp[k], xf[k], pf[k] = x_pred, p_pred, x, p
    return xf, pf, xp, pp, loglik


def rts_smoother(xf, pf, xp, pp):
    xs, ps = xf.copy(), pf.copy()
    for k in range(xf.size - 2, -1, -1):
        g = pf[k] / pp[k + 1]
        xs[k] = xf[k] + g * (xs[k + 1] - xp[k + 1])
        ps[k] = pf[k] + g ** 2 * (ps[k + 1] - pp[k + 1])
    return xs, ps


def neg_loglik(log_params):
    q, r = np.exp(log_params)
    return -kalman_filter(hr_spec, q, r, hr_spec[0], 100.0)[-1]


opt = minimize(neg_loglik, x0=np.log([1.0, 25.0]), method="Nelder-Mead")
q_hat, r_hat = np.exp(opt.x)
xf, pf, xp, pp, _ = kalman_filter(hr_spec, q_hat, r_hat, hr_spec[0], 100.0)
xs, ps = rts_smoother(xf, pf, xp, pp)

# Kalman tracker with peak association: in each window, among the 3 strongest
# spectral peaks, take the one closest to the Kalman prediction (and skip the
# update when none lies within a 3-sigma gate). This uses the state space model
# to reject motion peaks instead of just averaging them in.
def kalman_tracker(cands, q, r, x0, p0, gate=3.0):
    x, p = x0, p0
    out_x, out_p = [], []
    for c in cands:
        x_pred, p_pred = x, p + q
        s = p_pred + r
        j = int(np.argmin(np.abs(c - x_pred)))
        e = c[j] - x_pred
        if abs(e) <= gate * np.sqrt(s):
            k = p_pred / s
            x, p = x_pred + k * e, (1 - k) * p_pred
        else:
            x, p = x_pred, p_pred
        out_x.append(x); out_p.append(p)
    return np.array(out_x), np.array(out_p)


# tracker noise levels: process variance from the ML fit on the clean first
# minute (before exercise), measurement variance from the same segment
calib = centers < 60
opt_c = minimize(lambda lp: -kalman_filter(hr_spec[calib], *np.exp(lp), hr_spec[0], 100.0)[-1],
                 x0=np.log([1.0, 4.0]), method="Nelder-Mead")
q_c, r_c = np.exp(opt_c.x)
q_c = max(q_c, 5.0)   # let the tracker follow exercise ramps
xt, pt = kalman_tracker(candidates, q_c, r_c, hr_spec[0], 25.0)

# ---------------------------------------------------------------- 5. results
mae = lambda est: float(np.mean(np.abs(est - hr_ref)))
results = {
    "SNR raw (dB)": snr_db(raw, clean),
    "SNR band-passed (dB)": snr_db(filtered_scaled, clean),
    "MAE spectral HR (bpm)": mae(hr_spec),
    "MAE Kalman filter (bpm)": mae(xf),
    "MAE RTS smoother (bpm)": mae(xs),
    "MAE Kalman tracker w/ peak association (bpm)": mae(xt),
    "q_hat (process var)": q_hat,
    "r_hat (measurement var)": r_hat,
    "share of windows with error > 10 bpm, spectral": float(np.mean(np.abs(hr_spec - hr_ref) > 10)),
    "share of windows with error > 10 bpm, Kalman": float(np.mean(np.abs(xf - hr_ref) > 10)),
    "share of windows with error > 10 bpm, tracker": float(np.mean(np.abs(xt - hr_ref) > 10)),
}
for k, v in results.items():
    print(f"{k:50s} {v:8.3f}")

fig, ax = plt.subplots(3, 1, figsize=(11, 9))
sl = slice(100 * FS, 110 * FS)
ax[0].plot(t[sl], raw[sl], lw=0.8, label="raw (noisy)")
ax[0].plot(t[sl], filtered[sl], lw=1.2, label="band-passed 0.5-4 Hz")
ax[0].plot(t[sl], clean[sl], lw=1, ls="--", label="clean reference")
ax[0].set_title("PPG segment"); ax[0].legend(loc="upper right"); ax[0].set_xlabel("s")
f, pr = signal.welch(raw, fs=FS, nperseg=8 * FS)
_, pfl = signal.welch(filtered, fs=FS, nperseg=8 * FS)
ax[1].semilogy(f, pr, label="raw"); ax[1].semilogy(f, pfl, label="band-passed")
ax[1].set_xlim(0, 8); ax[1].set_title("Welch power spectral density"); ax[1].set_xlabel("Hz"); ax[1].legend()
ax[2].plot(centers, hr_ref, "k", lw=2, label="true HR")
ax[2].plot(centers, hr_spec, ".", ms=4, alpha=0.6, label=f"spectral (MAE {results['MAE spectral HR (bpm)']:.1f})")
ax[2].plot(centers, xf, lw=1.5, label=f"Kalman filter (MAE {results['MAE Kalman filter (bpm)']:.1f})")
ax[2].plot(centers, xs, lw=1.5, label=f"RTS smoother (MAE {results['MAE RTS smoother (bpm)']:.1f})")
ax[2].plot(centers, xt, lw=2, label=f"Kalman tracker + peak association (MAE {results['MAE Kalman tracker w/ peak association (bpm)']:.1f})")
ax[2].fill_between(centers, xt - 1.96 * np.sqrt(pt), xt + 1.96 * np.sqrt(pt), alpha=0.15)
ax[2].set_title("Heart-rate tracking"); ax[2].set_xlabel("s"); ax[2].set_ylabel("bpm"); ax[2].legend(loc="upper right")
plt.tight_layout(); plt.savefig("ppg_kalman_hr.png", dpi=130)
print("figure saved to ppg_kalman_hr.png")
