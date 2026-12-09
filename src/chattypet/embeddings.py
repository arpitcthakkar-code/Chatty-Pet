"""Pretrained audio encoder: turns a clean 16 kHz clip into a 768-number "sound fingerprint".

We use AST (Audio Spectrogram Transformer) pretrained on AudioSet (2M YouTube clips, 527 sound
classes; weights BSD-3-Clause). It is frozen: we only train small classifiers on its output.
Training and the API must use this same encoder so fingerprints match.
"""

from functools import lru_cache

import numpy as np
import torch
from transformers import ASTModel, AutoFeatureExtractor
from transformers.utils import logging as hf_logging

from chattypet.audio import TARGET_SR

ENCODER_NAME = "MIT/ast-finetuned-audioset-10-10-0.4593"
EMBED_DIM = 768


def best_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


@lru_cache(maxsize=1)
def _load(device: str):
    hf_logging.set_verbosity_error()  # AST checkpoint has an AudioSet head we don't load; silence that notice
    fe = AutoFeatureExtractor.from_pretrained(ENCODER_NAME)
    model = ASTModel.from_pretrained(ENCODER_NAME).eval().to(device)
    return fe, model


@torch.no_grad()
def embed(clips: list[np.ndarray], device: str | None = None) -> np.ndarray:
    """Clean 16 kHz mono clips (see audio.load_clean) -> (n, 768) float32 fingerprints."""
    device = device or best_device()
    fe, model = _load(device)
    inputs = fe(clips, sampling_rate=TARGET_SR, return_tensors="pt").to(device)
    return model(**inputs).pooler_output.float().cpu().numpy()
