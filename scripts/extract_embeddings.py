"""Compute the AST fingerprint for every clip in data/manifest_processed.csv.

Saves data/embeddings/ast.npz (clip_ids + matrix). Incremental: clips already embedded are
skipped, so adding a dataset later only processes the new clips.

Usage:
    uv run python scripts/extract_embeddings.py [--batch-size 16]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chattypet.embeddings import EMBED_DIM, ENCODER_NAME, best_device, embed  # noqa: E402
from chattypet.paths import DATA_DIR, PROCESSED_MANIFEST_PATH, PROJECT_ROOT  # noqa: E402

EMB_PATH = DATA_DIR / "embeddings" / "ast.npz"
SAVE_EVERY = 50  # batches


def load_cache() -> dict[str, np.ndarray]:
    if not EMB_PATH.exists():
        return {}
    z = np.load(EMB_PATH, allow_pickle=False)
    if str(z["encoder"]) != ENCODER_NAME:
        print("Encoder changed -> recomputing all embeddings")
        return {}
    return dict(zip(z["clip_ids"].tolist(), z["X"]))


def save_cache(cache: dict[str, np.ndarray]) -> None:
    EMB_PATH.parent.mkdir(parents=True, exist_ok=True)
    ids = np.array(list(cache.keys()))
    X = np.stack(list(cache.values())).astype(np.float32) if cache else np.zeros((0, EMBED_DIM), np.float32)
    tmp = EMB_PATH.with_suffix(".tmp.npz")
    np.savez(tmp, clip_ids=ids, X=X, encoder=np.array(ENCODER_NAME))
    tmp.replace(EMB_PATH)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()

    df = pd.read_csv(PROCESSED_MANIFEST_PATH)
    cache = load_cache()
    todo = df[~df["clip_id"].isin(cache.keys())]
    print(f"{len(df)} clips, {len(cache)} cached, {len(todo)} to embed on {best_device()}")

    batches = [todo.iloc[i : i + args.batch_size] for i in range(0, len(todo), args.batch_size)]
    for n, batch in enumerate(tqdm(batches, desc="embedding"), 1):
        clips = [sf.read(PROJECT_ROOT / p, dtype="float32")[0] for p in batch["processed_path"]]
        for cid, vec in zip(batch["clip_id"], embed(clips)):
            cache[cid] = vec
        if n % SAVE_EVERY == 0:
            save_cache(cache)
    save_cache(cache)
    print(f"Saved {len(cache)} embeddings -> {EMB_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
