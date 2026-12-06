"""Shared signal preprocessing and feature extraction for Guardian HAR & Fall Detection.

Both offline model training scripts (ml/) and live/demo backend inference
(backend/prediction.py) MUST import and call this module so feature vectors
are guaranteed 1:1 identical across training and inference.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import kurtosis, skew

SAMPLING_RATE: int = 50
WINDOW_SIZE: int = 128
LIVE_PREDICT_STRIDE: int = 25

AXIS_NAMES: list[str] = ["ax", "ay", "az", "gx", "gy", "gz"]
ACTIVITY_LABELS: list[str] = [
    "Walking",
    "Walking Upstairs",
    "Walking Downstairs",
    "Sitting",
    "Standing",
    "Laying",
]


def _build_feature_names() -> list[str]:
    names: list[str] = []
    # 1. Per-axis time-domain stats (6 * 8 = 48)
    for axis in AXIS_NAMES:
        for stat in ("mean", "std", "min", "max", "median", "iqr", "rms", "energy"):
            names.append(f"{axis}_{stat}")

    # 2. Signal magnitude vectors (2 * 8 = 16)
    for mag in ("acc_mag", "gyro_mag"):
        for stat in ("mean", "std", "min", "max", "iqr", "energy", "skew", "kurtosis"):
            names.append(f"{mag}_{stat}")

    # 3. Jerk magnitudes (2 * 4 = 8)
    for jerk in ("acc_jerk", "gyro_jerk"):
        for stat in ("mean", "std", "max", "energy"):
            names.append(f"{jerk}_{stat}")

    # 4. Signal Magnitude Area (2)
    names.extend(["acc_sma", "gyro_sma"])

    # 5. Pairwise axis correlations (6)
    names.extend([
        "corr_ax_ay",
        "corr_ax_az",
        "corr_ay_az",
        "corr_gx_gy",
        "corr_gx_gz",
        "corr_gy_gz",
    ])

    # 6. Frequency-domain rFFT features (5 * 4 = 20)
    for sig in ("acc_mag", "gyro_mag", "ax", "ay", "az"):
        for stat in ("dominant_freq_hz", "spectral_energy", "spectral_entropy", "mean_freq_hz"):
            names.append(f"{sig}_{stat}")

    # 7. Fall / impact biomechanical features (5)
    names.extend([
        "acc_peak_to_trough",
        "freefall_ratio",
        "impact_ratio",
        "post_peak_std",
        "tilt_change_deg",
    ])
    return names


FEATURE_NAMES: list[str] = _build_feature_names()


def _safe_skew(arr: np.ndarray) -> float:
    if float(np.std(arr)) < 1e-9:
        return 0.0
    val = float(skew(arr, bias=False))
    return val if np.isfinite(val) else 0.0


def _safe_kurtosis(arr: np.ndarray) -> float:
    if float(np.std(arr)) < 1e-9:
        return 0.0
    val = float(kurtosis(arr, bias=False))
    return val if np.isfinite(val) else 0.0


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if float(np.std(a)) < 1e-9 or float(np.std(b)) < 1e-9:
        return 0.0
    val = float(np.corrcoef(a, b)[0, 1])
    return val if np.isfinite(val) else 0.0


def _fft_features(signal: np.ndarray, fs: int = SAMPLING_RATE) -> list[float]:
    centered = signal - float(np.mean(signal))
    spec = np.fft.rfft(centered)
    freqs = np.fft.rfftfreq(len(centered), d=1.0 / fs)
    power = np.abs(spec) ** 2

    # Exclude DC bin (index 0) for frequency summaries when length > 1
    if len(power) > 1:
        ac_power = power[1:]
        ac_freqs = freqs[1:]
    else:
        ac_power = power
        ac_freqs = freqs

    total_power = float(np.sum(ac_power))
    spectral_energy = float(total_power / len(centered))
    if total_power <= 1e-12:
        return [0.0, 0.0, 0.0, 0.0]

    dominant_freq = float(ac_freqs[int(np.argmax(ac_power))])
    prob = ac_power / total_power
    prob_nonzero = prob[prob > 1e-15]
    entropy = float(-np.sum(prob_nonzero * np.log2(prob_nonzero)))
    if len(ac_power) > 1:
        entropy /= float(np.log2(len(ac_power)))
    mean_freq = float(np.sum(ac_freqs * prob))
    return [dominant_freq, spectral_energy, entropy, mean_freq]


def _tilt_change_deg(acc: np.ndarray) -> float:
    start_vec = np.mean(acc[:32], axis=0)
    end_vec = np.mean(acc[-32:], axis=0)
    n1 = float(np.linalg.norm(start_vec))
    n2 = float(np.linalg.norm(end_vec))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_theta = float(np.clip(np.dot(start_vec, end_vec) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_theta)))


def extract_features(window: np.ndarray) -> np.ndarray:
    """Extract 105 deterministic time, frequency, and biomechanical features.

    Args:
        window: Array of shape (128, 6) with columns [ax, ay, az, gx, gy, gz],
            where accelerometer is in g and gyroscope is in rad/s at 50 Hz.

    Returns:
        1D numpy.float64 array of length 105 matching FEATURE_NAMES.
    """
    arr = np.asarray(window, dtype=np.float64)
    if arr.shape != (WINDOW_SIZE, 6):
        raise ValueError(
            f"Expected window shape ({WINDOW_SIZE}, 6), got {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    feats: list[float] = []

    # 1. Per-axis stats (48)
    for col in range(6):
        x = arr[:, col]
        q75, q25 = np.percentile(x, [75, 25])
        energy = float(np.mean(x ** 2))
        feats.extend([
            float(np.mean(x)),
            float(np.std(x)),
            float(np.min(x)),
            float(np.max(x)),
            float(np.median(x)),
            float(q75 - q25),
            float(np.sqrt(energy)),
            energy,
        ])

    # 2. Signal Magnitude Vectors (16)
    acc = arr[:, :3]
    gyro = arr[:, 3:]
    acc_mag = np.linalg.norm(acc, axis=1)
    gyro_mag = np.linalg.norm(gyro, axis=1)

    for mag in (acc_mag, gyro_mag):
        q75, q25 = np.percentile(mag, [75, 25])
        feats.extend([
            float(np.mean(mag)),
            float(np.std(mag)),
            float(np.min(mag)),
            float(np.max(mag)),
            float(q75 - q25),
            float(np.mean(mag ** 2)),
            _safe_skew(mag),
            _safe_kurtosis(mag),
        ])

    # 3. Jerk magnitudes (8)
    acc_jerk = np.abs(np.diff(acc_mag)) * SAMPLING_RATE
    gyro_jerk = np.abs(np.diff(gyro_mag)) * SAMPLING_RATE
    for jerk in (acc_jerk, gyro_jerk):
        feats.extend([
            float(np.mean(jerk)),
            float(np.std(jerk)),
            float(np.max(jerk)),
            float(np.mean(jerk ** 2)),
        ])

    # 4. Signal Magnitude Area (2)
    feats.append(float(np.mean(np.sum(np.abs(acc), axis=1))))
    feats.append(float(np.mean(np.sum(np.abs(gyro), axis=1))))

    # 5. Pairwise axis correlations (6)
    feats.append(_safe_corr(arr[:, 0], arr[:, 1]))
    feats.append(_safe_corr(arr[:, 0], arr[:, 2]))
    feats.append(_safe_corr(arr[:, 1], arr[:, 2]))
    feats.append(_safe_corr(arr[:, 3], arr[:, 4]))
    feats.append(_safe_corr(arr[:, 3], arr[:, 5]))
    feats.append(_safe_corr(arr[:, 4], arr[:, 5]))

    # 6. Frequency-domain rFFT features (20)
    for sig in (acc_mag, gyro_mag, arr[:, 0], arr[:, 1], arr[:, 2]):
        feats.extend(_fft_features(sig, SAMPLING_RATE))

    # 7. Fall / impact biomechanical features (5)
    peak_idx = int(np.argmax(acc_mag))
    post_slice = acc_mag[peak_idx + 1 :] if peak_idx < WINDOW_SIZE - 8 else acc_mag[-32:]
    post_peak_std = float(np.std(post_slice)) if len(post_slice) > 0 else 0.0

    feats.extend([
        float(np.max(acc_mag) - np.min(acc_mag)),
        float(np.mean(acc_mag < 0.6)),
        float(np.mean(acc_mag > 2.2)),
        post_peak_std,
        _tilt_change_deg(acc),
    ])

    out = np.asarray(feats, dtype=np.float64)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def extract_batch_features(windows: np.ndarray) -> np.ndarray:
    """Vector-loop wrapper extracting features for shape (N, 128, 6)."""
    arr = np.asarray(windows, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[1:] != (WINDOW_SIZE, 6):
        raise ValueError(
            f"Expected batch shape (N, {WINDOW_SIZE}, 6), got {arr.shape}."
        )
    out = np.empty((arr.shape[0], len(FEATURE_NAMES)), dtype=np.float64)
    for idx in range(arr.shape[0]):
        out[idx] = extract_features(arr[idx])
    return out


def compute_biomechanical_fall_score(window: np.ndarray) -> dict[str, float | bool]:
    """Transparent 3-phase biomechanical fall check (free-fall -> impact -> stillness/tilt).

    Used as diagnostic telemetry alongside the ML fall model, or as the
    primary fallback if no trained fall_model.pkl is present.
    """
    arr = np.asarray(window, dtype=np.float64)
    if arr.shape != (WINDOW_SIZE, 6):
        raise ValueError(
            f"Expected window shape ({WINDOW_SIZE}, 6), got {arr.shape}."
        )

    acc = arr[:, :3]
    gyro = arr[:, 3:]
    acc_mag = np.linalg.norm(acc, axis=1)
    gyro_mag = np.linalg.norm(gyro, axis=1)

    peak_idx = int(np.argmax(acc_mag))
    peak_g = float(acc_mag[peak_idx])
    pre_slice = acc_mag[: max(1, peak_idx)]
    min_g = float(np.min(pre_slice))
    peak_gyro = float(np.max(gyro_mag))
    tilt_deg = _tilt_change_deg(acc)

    post_slice = acc_mag[min(WINDOW_SIZE - 16, peak_idx + 10) :]
    post_peak_std = float(np.std(post_slice)) if len(post_slice) > 0 else 1.0

    # Weighted biomechanical heuristic score in [0, 1]
    score = 0.0
    if peak_g >= 2.3:
        score += min(0.40, 0.20 + (peak_g - 2.3) * 0.12)
    if min_g <= 0.65:
        score += 0.20
    if peak_gyro >= 2.5:
        score += min(0.20, 0.10 + (peak_gyro - 2.5) * 0.03)
    if tilt_deg >= 40.0:
        score += 0.15
    if post_peak_std <= 0.35 and peak_g >= 2.2:
        score += 0.10

    score = float(np.clip(score, 0.0, 1.0))
    fall_detected = bool(score >= 0.60 and peak_g >= 2.3 and (tilt_deg >= 35.0 or min_g <= 0.65))
    return {
        "fall_detected": fall_detected,
        "fall_probability": round(score, 4),
        "peak_g": round(peak_g, 4),
        "min_g": round(min_g, 4),
        "tilt_change_deg": round(tilt_deg, 2),
        "post_peak_std": round(post_peak_std, 4),
    }
