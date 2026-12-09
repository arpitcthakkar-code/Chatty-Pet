"""Simple, explainable acoustic measurements of a clean 16 kHz clip.

Complements the AST fingerprint with things a behaviorist would look at: pitch level and
movement, loudness, length, brightness, and voice timbre (MFCCs).
"""

import librosa
import numpy as np

from chattypet.audio import TARGET_SR

F0_MIN, F0_MAX = 150.0, 2000.0  # Hz: covers cat meows and most dog whines
N_MFCC = 20


def _stats(x: np.ndarray) -> list[float]:
    x = x[np.isfinite(x)]
    if x.size == 0:
        return [0.0, 0.0, 0.0, 0.0]
    return [float(np.mean(x)), float(np.std(x)), float(np.min(x)), float(np.max(x))]


def acoustic_features(y: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    duration = len(y) / sr

    f0, voiced, _ = librosa.pyin(y, fmin=F0_MIN, fmax=F0_MAX, sr=sr, frame_length=1024)
    f0_voiced = f0[voiced] if voiced is not None else np.array([])
    voiced_frac = float(np.mean(voiced)) if voiced is not None and voiced.size else 0.0
    if f0_voiced.size >= 2:
        t = np.linspace(0, 1, f0_voiced.size)
        f0_slope = float(np.polyfit(t, np.log2(f0_voiced), 1)[0])  # octaves over the call: rising > 0
    else:
        f0_slope = 0.0

    rms = librosa.feature.rms(y=y)[0]
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    flatness = librosa.feature.spectral_flatness(y=y)[0]
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)

    feats = [duration, voiced_frac, f0_slope]
    feats += _stats(f0_voiced)
    feats += _stats(rms) + _stats(centroid) + _stats(flatness)
    feats += mfcc.mean(axis=1).tolist() + mfcc.std(axis=1).tolist()
    return np.asarray(feats, dtype=np.float32)


FEATURE_NAMES = (
    ["duration_s", "voiced_frac", "f0_slope_oct"]
    + [f"f0_{s}" for s in ("mean", "std", "min", "max")]
    + [f"{n}_{s}" for n in ("rms", "centroid", "flatness") for s in ("mean", "std", "min", "max")]
    + [f"mfcc{i}_mean" for i in range(N_MFCC)]
    + [f"mfcc{i}_std" for i in range(N_MFCC)]
)
