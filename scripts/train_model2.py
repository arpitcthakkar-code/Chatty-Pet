"""Train Model 2: what situation is the cat in? (food / brushing / isolation)

Data: CatMeows (440 meows, 21 cats). With so few cats, configurations are compared by
5-fold cross-validation grouped by cat on train+val (every fold tests on unseen cats);
the winner is refit on train+val and scored once on the held-out test cats.

Configurations compared:
    features: ast (768-d fingerprint), acoustic (pitch/loudness/MFCC stats), ast+acoustic
    per-cat calibration: off, or subtract that cat's average (needs a few recordings of the
                         pet, which the app has after onboarding; labels are never used)

Saves models/model2_cat_context.joblib (+ _metrics.json).

Usage:
    uv run python scripts/train_model2.py
"""

import json
import sys
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chattypet.acoustic import FEATURE_NAMES, acoustic_features  # noqa: E402
from chattypet.embeddings import ENCODER_NAME  # noqa: E402
from chattypet.paths import DATA_DIR, MODELS_DIR, PROCESSED_MANIFEST_PATH, PROJECT_ROOT  # noqa: E402

TARGET = "context"
LABELS = ["food", "brushing", "isolation"]
C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
FEATURE_SETS = ["ast", "acoustic", "ast+acoustic"]
CALIBRATION = [False, True]
ACOUSTIC_CACHE = DATA_DIR / "embeddings" / "acoustic.npz"
OUT = MODELS_DIR / "model2_cat_context.joblib"
SEED = 42


def load_data() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED_MANIFEST_PATH)
    df = df[(df["source"] == "catmeows") & df[TARGET].isin(LABELS)].reset_index(drop=True)

    z = np.load(DATA_DIR / "embeddings" / "ast.npz", allow_pickle=False)
    if str(z["encoder"]) != ENCODER_NAME:
        raise SystemExit("Embeddings were made with a different encoder; re-run extract_embeddings.py")
    emb = dict(zip(z["clip_ids"].tolist(), z["X"]))
    df["ast"] = df["clip_id"].map(emb)
    if df["ast"].isna().any():
        raise SystemExit("Some CatMeows clips have no embedding; run scripts/extract_embeddings.py")

    cache = {}
    if ACOUSTIC_CACHE.exists():
        a = np.load(ACOUSTIC_CACHE, allow_pickle=False)
        if a["X"].shape[1] == len(FEATURE_NAMES):
            cache = dict(zip(a["clip_ids"].tolist(), a["X"]))
    todo = df[~df["clip_id"].isin(cache.keys())]
    for cid, p in tqdm(zip(todo["clip_id"], todo["processed_path"]), total=len(todo), desc="acoustic features"):
        cache[cid] = acoustic_features(sf.read(PROJECT_ROOT / p, dtype="float32")[0])
    if len(todo):
        np.savez(ACOUSTIC_CACHE, clip_ids=np.array(list(cache)), X=np.stack(list(cache.values())))
    df["acoustic"] = df["clip_id"].map(cache)
    return df


def features(df: pd.DataFrame, feature_set: str, calibrate: bool) -> np.ndarray:
    parts = []
    for name in feature_set.split("+"):
        X = np.stack(df[name].to_numpy()).astype(np.float64)
        if calibrate:  # subtract each cat's own average (unsupervised: uses no context labels)
            means = pd.DataFrame(X).groupby(df["group"].to_numpy()).transform("mean").to_numpy()
            X = X - means
        parts.append(X)
    return np.hstack(parts)


def make_model(C: float):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))


def main() -> None:
    df = load_data()
    trva = df[df["split"].isin(["train", "val"])].reset_index(drop=True)
    te = df[df["split"] == "test"].reset_index(drop=True)
    print(
        f"train+val: {len(trva)} clips / {trva['group'].nunique()} cats   "
        f"test: {len(te)} clips / {te['group'].nunique()} cats   (chance = 33.3%)\n"
    )

    # 1) cross-validate every configuration on train+val, grouped by cat
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(cv.split(trva, trva[TARGET], trva["group"]))
    results = []
    for fs, cal in product(FEATURE_SETS, CALIBRATION):
        X = features(trva, fs, cal)
        y = trva[TARGET].to_numpy()
        for C in C_GRID:
            scores = [
                balanced_accuracy_score(y[v], make_model(C).fit(X[t], y[t]).predict(X[v])) for t, v in folds
            ]
            results.append(dict(features=fs, calibrate=cal, C=C, cv_mean=np.mean(scores), cv_std=np.std(scores)))
    res = pd.DataFrame(results)
    best_per_cfg = res.loc[res.groupby(["features", "calibrate"])["cv_mean"].idxmax()].sort_values(
        "cv_mean", ascending=False
    )
    print("Cross-validation (balanced accuracy on unseen cats), best C per configuration:")
    print(best_per_cfg.round(3).to_string(index=False), "\n")

    # Pick the best calibrated AND uncalibrated configs: the app needs the uncalibrated one
    # for a pet's first few recordings, then switches once it knows the pet's voice.
    chosen = {}
    for cal in CALIBRATION:
        row = best_per_cfg[best_per_cfg["calibrate"] == cal].iloc[0]
        chosen[cal] = dict(features=row["features"], C=float(row["C"]), cv_mean=float(row["cv_mean"]))

    # 2) refit on train+val, evaluate once on test cats
    bundle = {"encoder": ENCODER_NAME, "labels": LABELS, "acoustic_features": FEATURE_NAMES, "models": {}}
    metrics = {"trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "configs": {}}
    for cal, cfg in chosen.items():
        key = "calibrated" if cal else "first_recording"
        model = make_model(cfg["C"]).fit(features(trva, cfg["features"], cal), trva[TARGET])
        pred = model.predict(features(te, cfg["features"], cal))
        bal = balanced_accuracy_score(te[TARGET], pred)
        cm = confusion_matrix(te[TARGET], pred, labels=LABELS)
        per_cat = te.assign(ok=pred == te[TARGET].to_numpy()).groupby("group")["ok"].mean()

        print(f"=== TEST: {key} (features={cfg['features']}, C={cfg['C']}) ===")
        print(f"balanced accuracy {bal:.1%}   (CV estimate was {cfg['cv_mean']:.1%}, chance 33.3%)")
        print(classification_report(te[TARGET], pred, labels=LABELS, digits=3, zero_division=0))
        print(pd.DataFrame(cm, index=[f"true {l}" for l in LABELS], columns=[f"pred {l}" for l in LABELS]))
        print("Accuracy per test cat:", per_cat.round(2).to_dict(), "\n")

        bundle["models"][key] = {"model": model, "features": cfg["features"], "calibrate": cal}
        metrics["configs"][key] = {
            **cfg,
            "test_balanced_accuracy": bal,
            "per_class": classification_report(te[TARGET], pred, labels=LABELS, output_dict=True, zero_division=0),
            "confusion_matrix": {"labels": LABELS, "rows_true_cols_pred": cm.tolist()},
            "per_test_cat_accuracy": per_cat.to_dict(),
        }
    metrics["cv_table"] = best_per_cfg.to_dict(orient="records")
    metrics["counts"] = {"train_val": trva[TARGET].value_counts().to_dict(), "test": te[TARGET].value_counts().to_dict()}

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(bundle, OUT)
    OUT.with_name("model2_cat_context_metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    print(f"Saved -> {OUT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
