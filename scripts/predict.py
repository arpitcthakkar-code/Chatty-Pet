"""Try Model 1 on your own recordings.

Usage:
    uv run python scripts/predict.py path/to/clip.m4a [more files...]

Accepts any format ffmpeg/libsndfile can read (wav, mp3, m4a, ogg, flac).
"""

import sys
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chattypet.audio import load_clean  # noqa: E402
from chattypet.embeddings import ENCODER_NAME, embed  # noqa: E402
from chattypet.paths import MODELS_DIR  # noqa: E402

UNSURE_BELOW = 0.6


def main() -> None:
    files = sys.argv[1:]
    if not files:
        raise SystemExit(__doc__)
    bundle = joblib.load(MODELS_DIR / "model1_animal.joblib")
    if bundle["encoder"] != ENCODER_NAME:
        raise SystemExit("Model was trained with a different encoder; retrain it.")

    clips = [load_clean(f) for f in files]
    probs = bundle["model"].predict_proba(embed(clips))
    for f, p in zip(files, probs):
        ranked = sorted(zip(bundle["labels"], p), key=lambda t: -t[1])
        top, conf = ranked[0]
        verdict = top if conf >= UNSURE_BELOW else f"not sure (maybe {top})"
        detail = ", ".join(f"{l} {v:.0%}" for l, v in ranked)
        print(f"{Path(f).name}: {verdict}   [{detail}]")


if __name__ == "__main__":
    main()
