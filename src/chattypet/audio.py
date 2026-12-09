"""Shared audio loading/cleanup. Used by preprocessing now and by the API later,
so training and inference see audio prepared exactly the same way."""

import io
import shutil
import subprocess
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

TARGET_SR = 16_000          # what pretrained audio models (YAMNet, AST, BEATs) expect
TRIM_TOP_DB = 40            # silence threshold for trimming
MIN_SECONDS = 0.3           # never trim a clip shorter than this
MAX_SECONDS = 10.0          # cap very long clips


class AudioDecodeError(ValueError):
    pass


def decode_bytes(data: bytes, sr: int = TARGET_SR) -> np.ndarray:
    """Decode an uploaded file (wav/flac/ogg/mp3 natively; m4a/webm/aac via ffmpeg) to mono at `sr`."""
    try:
        y, file_sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        if file_sr != sr:
            y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)
        return y
    except (sf.LibsndfileError, RuntimeError, TypeError):
        pass

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise AudioDecodeError(
            "Unsupported audio format. Send WAV, MP3, FLAC or OGG "
            "(M4A/WebM need ffmpeg installed on the server)."
        )
    proc = subprocess.run(
        [ffmpeg, "-v", "error", "-i", "pipe:0", "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1"],
        input=data,
        capture_output=True,
        timeout=30,
    )
    if proc.returncode != 0 or not proc.stdout:
        raise AudioDecodeError("Could not decode audio file.")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def clean(y: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """Trim silence, cap length, peak-normalize a mono clip already at `sr`."""
    y = np.asarray(y, dtype=np.float32)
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


def load_clean(path: str | Path, sr: int = TARGET_SR) -> np.ndarray:
    """Load an audio file from disk and clean it (same steps as uploads)."""
    return clean(decode_bytes(Path(path).read_bytes(), sr), sr)
