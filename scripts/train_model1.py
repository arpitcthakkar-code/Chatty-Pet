"""Train Model 1: who is making the sound? (dog / cat / other)

Fingerprints (scripts/extract_embeddings.py) -> standardize -> logistic regression with
balanced class weights. Regularization is picked on the validation set, then the final
model is refit on train+val and scored once on the untouched test set.

Saves:
    models/model1_animal.joblib       the trained classifier (+ labels, encoder name)
    models/model1_animal_metrics.json test scores, per-class and per-dataset breakdowns

Usage:
    uv run python scripts/train_model1.py
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chattypet.embeddings import ENCODER_NAME  # noqa: E402
from chattypet.paths import DATA_DIR, MODELS_DIR, PROCESSED_MANIFEST_PATH, PROJECT_ROOT  # noqa: E402

TARGET = "animal"
LABELS = ["dog", "cat", "other"]
C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
OUT = MODELS_DIR / "model1_animal.joblib"


def load_xy() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED_MANIFEST_PATH)
    z = np.load(DATA_DIR / "embeddings" / "ast.npz", allow_pickle=False)
    if str(z["encoder"]) != ENCODER_NAME:
        raise SystemExit("Embeddings were made with a different encoder; re-run extract_embeddings.py")
    emb = dict(zip(z["clip_ids"].tolist(), z["X"]))
    missing = (~df["clip_id"].isin(emb.keys())).sum()
    if missing:
        raise SystemExit(f"{missing} clips have no embedding; run scripts/extract_embeddings.py")
    df["x"] = df["clip_id"].map(emb)
    return df


def make_model(C: float):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=C, class_weight="balanced", max_iter=5000),
    )


def stack(d: pd.DataFrame) -> np.ndarray:
    return np.stack(d["x"].to_numpy())


def main() -> None:
    df = load_xy()
    tr, va, te = (df[df["split"] == s] for s in ("train", "val", "test"))
    print("Clips per split:\n", pd.crosstab(df[TARGET], df["split"]), "\n")

    # 1) choose regularization on validation (macro-F1 so dog/cat count as much as "other")
    scores = {}
    for C in C_GRID:
        m = make_model(C).fit(stack(tr), tr[TARGET])
        scores[C] = f1_score(va[TARGET], m.predict(stack(va)), average="macro")
        print(f"  C={C:<6} val macro-F1 = {scores[C]:.3f}")
    best_C = max(scores, key=scores.get)
    print(f"-> best C = {best_C}\n")

    # 2) refit on train+val, evaluate once on test
    trva = pd.concat([tr, va])
    model = make_model(best_C).fit(stack(trva), trva[TARGET])
    pred = model.predict(stack(te))
    proba = model.predict_proba(stack(te))

    report = classification_report(te[TARGET], pred, labels=LABELS, output_dict=True, zero_division=0)
    cm = confusion_matrix(te[TARGET], pred, labels=LABELS)
    per_source = (
        te.assign(correct=(pred == te[TARGET].to_numpy()))
        .groupby(["source", TARGET])["correct"]
        .agg(["mean", "size"])
        .rename(columns={"mean": "accuracy", "size": "clips"})
    )

    print("TEST RESULTS (pets and recordings never seen in training)")
    print(classification_report(te[TARGET], pred, labels=LABELS, digits=3, zero_division=0))
    print("Confusion matrix (rows = true, cols = predicted):")
    print(pd.DataFrame(cm, index=[f"true {l}" for l in LABELS], columns=[f"pred {l}" for l in LABELS]), "\n")
    print("Accuracy by dataset:\n", per_source.round(3), "\n")

    conf = proba.max(axis=1)
    for thr in (0.6, 0.8):
        keep = conf >= thr
        acc = (pred[keep] == te[TARGET].to_numpy()[keep]).mean()
        print(f"Confidence >= {thr}: answers {keep.mean():.0%} of clips, accuracy {acc:.1%} on those")

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "labels": list(model.classes_), "encoder": ENCODER_NAME, "target": TARGET}, OUT)
    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "encoder": ENCODER_NAME,
        "C": best_C,
        "val_macro_f1_by_C": scores,
        "test_clips": len(te),
        "test_accuracy": report["accuracy"],
        "test_balanced_accuracy": balanced_accuracy_score(te[TARGET], pred),
        "test_macro_f1": report["macro avg"]["f1-score"],
        "per_class": {l: report[l] for l in LABELS},
        "confusion_matrix": {"labels": LABELS, "rows_true_cols_pred": cm.tolist()},
        "train_val_counts": trva[TARGET].value_counts().to_dict(),
        "datasets": sorted(df["source"].unique().tolist()),
    }
    OUT.with_name("model1_animal_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nSaved model -> {OUT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
