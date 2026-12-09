"""Convert every clip in data/manifest.csv to clean 16 kHz mono WAV in data/processed/
and write data/manifest_processed.csv (same rows + processed_path + clean_duration_s).

Cleaning (see src/chattypet/audio.py): mono, resample to 16 kHz, trim silence, cap at 10 s,
peak-normalize. The API will use the same function at inference time.

Usage:
    uv run python scripts/preprocess.py            # skips files already processed
    uv run python scripts/preprocess.py --force
"""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import soundfile as sf
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chattypet.audio import TARGET_SR, load_clean  # noqa: E402
from chattypet.paths import (  # noqa: E402
    MANIFEST_PATH,
    PROCESSED_DIR,
    PROCESSED_MANIFEST_PATH,
    PROJECT_ROOT,
)


def process_one(args: tuple[str, str, bool]) -> tuple[str, float | None, str | None]:
    src, dst, force = args
    dst_path = PROJECT_ROOT / dst
    try:
        if dst_path.exists() and not force:
            return dst, sf.info(dst_path).duration, None
        y = load_clean(PROJECT_ROOT / src)
        if y.size == 0:
            return dst, None, "empty audio"
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(dst_path, y, TARGET_SR, subtype="PCM_16")
        return dst, len(y) / TARGET_SR, None
    except Exception as e:
        return dst, None, str(e)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true", help="re-process files that already exist")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = p.parse_args()

    if not MANIFEST_PATH.exists():
        raise SystemExit("No manifest. Run: uv run python scripts/build_manifest.py")
    df = pd.read_csv(MANIFEST_PATH)

    df["processed_path"] = [
        str((PROCESSED_DIR / f"{cid}.wav").relative_to(PROJECT_ROOT)) for cid in df["clip_id"]
    ]
    jobs = [(s, d, args.force) for s, d in zip(df["path"], df["processed_path"])]

    results = {}
    errors = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for dst, dur, err in tqdm(ex.map(process_one, jobs, chunksize=16), total=len(jobs), desc="preprocess"):
            results[dst] = dur
            if err:
                errors.append((dst, err))

    df["clean_duration_s"] = df["processed_path"].map(results)
    bad = df["clean_duration_s"].isna()
    if bad.any():
        print(f"\n{bad.sum()} clips failed and were dropped, e.g.:")
        for dst, err in errors[:5]:
            print(f"  {dst}: {err}")
    df = df[~bad].reset_index(drop=True)
    df.to_csv(PROCESSED_MANIFEST_PATH, index=False)

    print(f"\nWrote {len(df)} clean clips -> {PROCESSED_MANIFEST_PATH.relative_to(PROJECT_ROOT)}")
    print(
        f"Clean duration: mean {df['clean_duration_s'].mean():.2f}s, "
        f"min {df['clean_duration_s'].min():.2f}s, max {df['clean_duration_s'].max():.2f}s"
    )


if __name__ == "__main__":
    main()
