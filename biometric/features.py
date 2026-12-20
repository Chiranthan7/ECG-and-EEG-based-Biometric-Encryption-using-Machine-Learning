"""Per-beat ECG feature extraction: time, frequency, wavelet and non-linear domains.

The functions are taken unchanged from the original notebook (ecg_eeg_biometric_pipeline.ipynb).
"""
import numpy as np
import pywt
from scipy.signal import welch
from scipy.stats import entropy as scipy_entropy

from .config import FS, PRE_SAMPLES

# ---- Time-domain features ----
def time_domain_features(beat, fs=FS, pre=PRE_SAMPLES):
    x = beat.astype(float)
    N = len(x)
    dx = np.diff(x)

    mean = np.mean(x)
    std = np.std(x)
    var = np.var(x)
    median = np.median(x)
    x_max = np.max(x)
    x_min = np.min(x)
    ptp = x_max - x_min
    rms = np.sqrt(np.mean(x**2))
    energy = np.sum(x**2)
    zc = np.sum(x[:-1] * x[1:] < 0) / N

    dx_mean = np.mean(dx)
    dx_energy = np.sum(dx**2)

    if pre < len(x):
        r_amp = x[pre]
        k = 10
        pre_idx = max(0, pre - k)
        post_idx = min(len(x) - 1, pre + k)
        pre_slope = (x[pre] - x[pre_idx]) / (pre - pre_idx + 1e-6)
        post_slope = (x[post_idx] - x[pre]) / (post_idx - pre + 1e-6)
    else:
        r_amp = np.nan
        pre_slope = np.nan
        post_slope = np.nan

    return [
        mean, std, var, median, x_max, x_min, ptp,
        rms, energy, zc, dx_mean, dx_energy,
        r_amp, pre_slope, post_slope
    ]

# ---- Frequency-domain features ----
def frequency_domain_features(beat, fs=FS):
    x = beat.astype(float)
    f, Pxx = welch(x, fs=fs, nperseg=min(256, len(x)))

    total_power = np.sum(Pxx)
    if total_power <= 0:
        total_power = 1e-12

    dom_idx = np.argmax(Pxx)
    dom_freq = f[dom_idx]

    def band_power(fmin, fmax):
        idx = np.logical_and(f >= fmin, f <= fmax)
        return np.sum(Pxx[idx])

    p_0_5   = band_power(0, 5)
    p_5_15  = band_power(5, 15)
    p_15_40 = band_power(15, 40)

    centroid = np.sum(f * Pxx) / total_power
    mean_freq = centroid

    # Safe median frequency
    cum_power = np.cumsum(Pxx)
    half_power = total_power / 2
    idx_med = np.searchsorted(cum_power, half_power)
    if idx_med >= len(f):
        idx_med = len(f) - 1
    median_freq = f[idx_med]

    Pxx_norm = Pxx / total_power
    spec_entropy = scipy_entropy(Pxx_norm + 1e-12, base=2)

    gm = np.exp(np.mean(np.log(Pxx + 1e-12)))
    am = np.mean(Pxx)
    spec_flatness = gm / (am + 1e-12)

    return [
        total_power, dom_freq,
        p_0_5, p_5_15, p_15_40,
        centroid, mean_freq, median_freq,
        spec_entropy, spec_flatness
    ]

# ---- Wavelet-domain features ----
def wavelet_features(beat, wavelet="db4", level=4):
    x = beat.astype(float)
    coeffs = pywt.wavedec(x, wavelet, level=level)
    feats = []
    for c in coeffs:
        c = np.asarray(c)
        mean_c = np.mean(c)
        var_c = np.var(c)
        energy_c = np.sum(c**2)
        ps = (c**2) / (energy_c + 1e-12)
        ent_c = scipy_entropy(ps + 1e-12, base=2)
        feats.extend([mean_c, var_c, energy_c, ent_c])
    return feats  # 5 subbands × 4 = 20 features

# ---- Non-linear features ----

def _phi(x, m, r):
    N = len(x)
    if N <= m + 1:
        return 1e-12
    X = np.array([x[i:i+m] for i in range(N - m + 1)])
    C = np.sum(
        np.max(np.abs(X[:, None, :] - X[None, :, :]), axis=2) <= r,
        axis=0
    ) / (N - m + 1)
    return np.sum(C) / (N - m + 1)

def approximate_entropy(x, m=2, r_ratio=0.2):
    x = np.asarray(x, float)
    r = r_ratio * np.std(x)
    return np.log((_phi(x, m, r) + 1e-12) / (_phi(x, m+1, r) + 1e-12))

def sample_entropy(x, m=2, r_ratio=0.2):
    x = np.asarray(x, float)
    N = len(x)
    r = r_ratio * np.std(x)

    def _count(m):
        count = 0
        X = np.array([x[i:i+m] for i in range(N - m + 1)])
        for i in range(len(X)):
            dist = np.max(np.abs(X[i+1:] - X[i]), axis=1)
            count += np.sum(dist <= r)
        return count

    A = _count(m+1)
    B = _count(m)
    if B == 0 or A == 0:
        return np.nan
    return -np.log(A / B)

def higuchi_fd(x, kmax=6):
    x = np.asarray(x, float)
    N = len(x)
    L = []
    k_vals = range(1, kmax+1)
    for k in k_vals:
        Lk = []
        for m in range(k):
            idx = np.arange(m, N, k)
            if len(idx) < 2:
                continue
            Lm = np.sum(np.abs(np.diff(x[idx]))) * (N-1) / (k * (len(idx)-1))
            Lk.append(Lm)
        L.append(np.mean(Lk))
    L = np.log(np.array(L) + 1e-12)
    k = np.log(np.array(list(k_vals)))
    slope, _ = np.polyfit(k, L, 1)
    return -slope

def poincare_features(rr_series):
    rr = np.asarray(rr_series, float)
    rr = rr[~np.isnan(rr)]
    if len(rr) < 3:
        return np.nan, np.nan, np.nan
    x1 = rr[:-1]
    x2 = rr[1:]
    diff = x2 - x1
    sd1 = np.sqrt(np.var(diff) / 2)
    # the variance identity can go slightly negative on short, irregular RR series: clamp instead of returning NaN
    sd2 = np.sqrt(max(2*np.var(rr) - 0.5*np.var(diff), 0.0))
    ratio = sd1 / (sd2 + 1e-12)
    return sd1, sd2, ratio

def nonlinear_features(beat, rr_for_person):
    x = beat.astype(float)
    apen = approximate_entropy(x)
    sampen = sample_entropy(x)
    hfd = higuchi_fd(x)
    sd1, sd2, ratio = poincare_features(rr_for_person)
    return [apen, sampen, hfd, sd1, sd2, ratio]


def ecg_feature_vector(beat, rr_series):
    """All 51 ECG features of one beat; `rr_series` gives the RR intervals of the session the beat belongs to."""
    return (time_domain_features(beat) + frequency_domain_features(beat)
            + wavelet_features(beat) + nonlinear_features(beat, rr_series))
