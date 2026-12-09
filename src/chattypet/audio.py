"""Shared audio loading/cleanup. Used by preprocessing now and by the API later,
so training and inference see audio prepared exactly the same way."""

from pathlib import Path

import librosa
import numpy as np

TARGET_SR = 16_000          # what pretrained audio models (YAMNet, AST, BEATs) expect
TRIM_TOP_DB = 40            # silence threshold for trimming
MIN_SECONDS = 0.3           # never trim a clip shorter than this
MAX_SECONDS = 10.0          # cap very long clips


def load_clean(path: str | Path, sr: int = TARGET_SR) -> np.ndarray:
    """Load any audio file as mono float32 at `sr`, trim silence, peak-normalize."""
    y, _ = librosa.load(str(path), sr=sr, mono=True)
    if y.size == 0:
        return y.astype(np.float32)

    trimmed, _ = librosa.effects.trim(y, top_db=TRIM_TOP_DB)
    if trimmed.size >= int(MIN_SECONDS * sr):
        y = trimmed

    y = y[: int(MAX_SECONDS * sr)]

    peak = float(np.max(np.abs(y)))
    if peak > 0:
        y = 0.95 * y / peak
    return y.astype(np.float32)
