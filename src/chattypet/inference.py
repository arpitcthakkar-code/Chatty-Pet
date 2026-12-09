"""Runs both models on one clean clip. Framework-free so it can back the API, scripts or tests."""

import threading
from dataclasses import dataclass, field

import joblib
import numpy as np

from chattypet.acoustic import FEATURE_NAMES, acoustic_features
from chattypet.audio import TARGET_SR
from chattypet.embeddings import ENCODER_NAME, embed
from chattypet.paths import MODELS_DIR

UNSURE_BELOW = 0.60           # below this top probability we say "not sure"
CALIBRATE_AFTER = 5           # earlier recordings of a pet needed before using its voice profile

CONTEXT_INFO = {
    "food": {"display": "Food time", "mood_hint": "hungry / anticipating"},
    "brushing": {"display": "Being brushed or handled", "mood_hint": "attention / mild discomfort"},
    "isolation": {"display": "Alone or in an unfamiliar place", "mood_hint": "lonely / unsure"},
}


@dataclass
class Prediction:
    label: str
    confidence: float
    probabilities: dict[str, float]
    not_sure: bool


@dataclass
class Analysis:
    animal: Prediction
    context: Prediction | None
    context_mode: str | None              # "first_recording" | "calibrated" | None
    context_unavailable_reason: str | None
    acoustics: dict[str, float]
    duration_s: float
    embedding: np.ndarray = field(repr=False)


def _prediction(model, X: np.ndarray) -> Prediction:
    p = model.predict_proba(X)[0]
    probs = {str(c): round(float(v), 4) for c, v in zip(model.classes_, p)}
    label = max(probs, key=probs.get)
    return Prediction(label, probs[label], probs, probs[label] < UNSURE_BELOW)


class Analyzer:
    def __init__(self, models_dir=MODELS_DIR):
        m1 = joblib.load(models_dir / "model1_animal.joblib")
        m2 = joblib.load(models_dir / "model2_cat_context.joblib")
        for name, b in (("model1", m1), ("model2", m2)):
            if b["encoder"] != ENCODER_NAME:
                raise RuntimeError(f"{name} was trained with encoder {b['encoder']}, runtime uses {ENCODER_NAME}")
        if m2["acoustic_features"] != FEATURE_NAMES:
            raise RuntimeError("model2 acoustic feature list differs from runtime; retrain model2")
        self.animal_model = m1["model"]
        self.context_models = m2["models"]
        self._lock = threading.Lock()  # one GPU, one encoder: serialize inference

    def warmup(self) -> None:
        self.analyze(np.zeros(TARGET_SR, dtype=np.float32) + 1e-3)

    def analyze(self, y: np.ndarray, pet_history: tuple[np.ndarray, int] | None = None) -> Analysis:
        """`y`: clean 16 kHz clip. `pet_history`: (sum of earlier cat embeddings, count) for this pet."""
        with self._lock:
            emb = embed([y])[0].astype(np.float64)
        ac = acoustic_features(y).astype(np.float64)

        animal = _prediction(self.animal_model, emb[None, :])

        context, mode, reason = None, None, None
        if animal.label != "cat":
            reason = (
                "Situation reading is available for cats only so far."
                if animal.label == "dog"
                else "No pet sound detected."
            )
        else:
            feats = {"ast": emb, "acoustic": ac}
            n_prev = pet_history[1] if pet_history else 0
            mode = "calibrated" if n_prev >= CALIBRATE_AFTER else "first_recording"
            cfg = self.context_models[mode]
            parts = []
            for name in cfg["features"].split("+"):
                x = feats[name]
                if cfg["calibrate"]:
                    if name != "ast":
                        raise RuntimeError("calibrated model expects only AST features")
                    total, n = pet_history
                    x = x - (total + x) / (n + 1)  # pet's average voice incl. this clip, as in training
                parts.append(x)
            context = _prediction(cfg["model"], np.hstack(parts)[None, :])

        acoustics = dict(zip(FEATURE_NAMES, ac.tolist()))
        summary = {
            "duration_s": round(acoustics["duration_s"], 2),
            "pitch_hz_mean": round(acoustics["f0_mean"], 1),
            "pitch_trend_octaves": round(acoustics["f0_slope_oct"], 3),
            "voiced_fraction": round(acoustics["voiced_frac"], 2),
            "loudness_rms_mean": round(acoustics["rms_mean"], 4),
        }
        return Analysis(animal, context, mode, reason, summary, len(y) / TARGET_SR, emb.astype(np.float32))
