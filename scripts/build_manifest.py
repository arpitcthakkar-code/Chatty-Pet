"""Scan downloaded datasets and write one unified label file: data/manifest.csv

Columns:
    clip_id, path, source, animal, sound_type, context, group, split, duration_s, sample_rate

`group` identifies the individual animal or source recording; all clips of a group land
in the same split, so the model is tested on animals/recordings it has never heard.

Usage:
    uv run python scripts/build_manifest.py
"""

import hashlib
import random
import sys
from pathlib import Path

import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chattypet.paths import MANIFEST_PATH, PROJECT_ROOT, RAW_DIR, load_labels  # noqa: E402

LABELS = load_labels()
SPLITS = LABELS["splits"]


def rel(p: Path) -> str:
    return str(p.relative_to(PROJECT_ROOT))


def fold_split(fold: int, folds_cfg: dict) -> str:
    for split, folds in folds_cfg.items():
        if fold in folds:
            return split
    raise ValueError(f"fold {fold} not assigned in config")


def group_split(groups: pd.Series, strata: pd.Series | None = None, tries: int = 2000) -> pd.Series:
    """Assign whole groups to train/val/test, approximating the configured clip ratios.

    With `strata` (e.g. context labels), tries many shuffles and keeps the one whose
    per-label split ratios are closest to target, so every label is present in val/test.
    """
    if strata is None:
        return _group_split_once(groups, SPLITS["seed"])

    ratios = SPLITS["ratios"]
    best, best_err = None, float("inf")
    for i in range(tries):
        split = _group_split_once(groups, SPLITS["seed"] + i)
        table = pd.crosstab(strata, split, normalize="index")
        err = sum(
            (table.get(s, pd.Series(0, index=table.index)) - r).abs().sum() for s, r in ratios.items()
        )
        if err < best_err:
            best, best_err = split, err
    return best


def _group_split_once(groups: pd.Series, seed: int) -> pd.Series:
    counts = groups.value_counts()
    keys = sorted(counts.index)
    random.Random(seed).shuffle(keys)

    ratios = SPLITS["ratios"]
    total = counts.sum()
    targets = {"test": ratios["test"] * total, "val": ratios["val"] * total}
    filled = {"test": 0, "val": 0}
    assign = {}
    for k in keys:
        for split in ("test", "val"):
            if filled[split] + counts[k] / 2 <= targets[split]:
                assign[k] = split
                filled[split] += counts[k]
                break
        else:
            assign[k] = "train"
    return groups.map(assign)


# ---------------------------------------------------------------- dataset readers

def read_catmeows() -> pd.DataFrame:
    root = RAW_DIR / "catmeows"
    if not (root / ".done").exists():
        return pd.DataFrame()

    code_to_context = {v["source_code"]: k for k, v in LABELS["contexts"]["cat"].items()}
    rows = []
    for wav in sorted(root.rglob("*.wav")):
        if wav.name.startswith("._"):  # macOS resource-fork junk inside some zips
            continue
        # Filename: <context>_<catID>_<breed>_<sex>_<ownerID>_<session+counter>.wav  e.g. F_MAG01_EU_FN_FED01_101.wav
        parts = wav.stem.split("_")
        context = code_to_context.get(parts[0])
        if context is None or len(parts) < 2:
            print(f"  ! skipping unrecognized CatMeows file: {wav.name}")
            continue
        rows.append(
            dict(
                clip_id=f"catmeows/{wav.stem}",
                path=rel(wav),
                source="catmeows",
                animal="cat",
                sound_type="cat_meow",
                context=context,
                group=f"catmeows/{parts[1]}",  # individual cat
            )
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df["split"] = group_split(df["group"], strata=df["context"])
    return df


def read_esc50() -> pd.DataFrame:
    root = RAW_DIR / "esc50"
    meta = next(root.rglob("meta/esc50.csv"), None) if (root / ".done").exists() else None
    if meta is None:
        return pd.DataFrame()

    audio_dir = meta.parent.parent / "audio"
    m = pd.read_csv(meta)
    # A few source recordings span two official folds; keep each recording in one split
    # (its lowest fold) so test audio is never heard in training.
    m["fold"] = m.groupby("src_file")["fold"].transform("min")
    animal = m["category"].map({"dog": "dog", "cat": "cat"}).fillna("other")
    sound_type = animal.map({"dog": "dog_vocal", "cat": "cat_vocal", "other": "background"})
    return pd.DataFrame(
        dict(
            clip_id="esc50/" + m["filename"].str.removesuffix(".wav"),
            path=[rel(audio_dir / f) for f in m["filename"]],
            source="esc50",
            animal=animal,
            sound_type=sound_type,
            context="unknown",
            group="esc50/" + m["src_file"].astype(str),  # same Freesound recording
            split=[fold_split(int(f), SPLITS["esc50_folds"]) for f in m["fold"]],
            esc50_category=m["category"],
        )
    )


def read_urbansound8k() -> pd.DataFrame:
    root = RAW_DIR / "urbansound8k"
    meta = next(root.rglob("metadata/UrbanSound8K.csv"), None) if (root / ".done").exists() else None
    if meta is None:
        return pd.DataFrame()

    audio_dir = meta.parent.parent / "audio"
    m = pd.read_csv(meta)
    is_dog = m["class"] == "dog_bark"
    return pd.DataFrame(
        dict(
            clip_id="urbansound8k/" + m["slice_file_name"].str.removesuffix(".wav"),
            path=[rel(audio_dir / f"fold{fo}" / fn) for fo, fn in zip(m["fold"], m["slice_file_name"])],
            source="urbansound8k",
            animal=is_dog.map({True: "dog", False: "other"}),
            sound_type=is_dog.map({True: "dog_bark", False: "background"}),
            context="unknown",
            group="urbansound8k/" + m["fsID"].astype(str),
            split=[fold_split(int(f), SPLITS["urbansound8k_folds"]) for f in m["fold"]],
        )
    )


# ---------------------------------------------------------------- main

def add_audio_info(df: pd.DataFrame) -> pd.DataFrame:
    durations, rates = [], []
    for p in df["path"]:
        try:
            info = sf.info(PROJECT_ROOT / p)
            durations.append(round(info.duration, 3))
            rates.append(info.samplerate)
        except Exception as e:  # unreadable file -> keep row visible, flag it
            print(f"  ! cannot read {p}: {e}")
            durations.append(None)
            rates.append(None)
    df["duration_s"] = durations
    df["sample_rate"] = rates
    return df


def check_no_leakage(df: pd.DataFrame) -> None:
    per_group = df.groupby("group")["split"].nunique()
    leaked = per_group[per_group > 1]
    if len(leaked):
        raise SystemExit(f"Split leakage: {len(leaked)} groups appear in >1 split, e.g. {list(leaked.index[:5])}")


def main() -> None:
    readers = {"catmeows": read_catmeows, "esc50": read_esc50, "urbansound8k": read_urbansound8k}
    frames = []
    for name, reader in readers.items():
        df = reader()
        print(f"{name:13s} {len(df):6d} clips" + ("" if len(df) else "  (not downloaded)"))
        if len(df):
            frames.append(df)
    if not frames:
        raise SystemExit("No datasets found. Run: uv run python scripts/download_data.py")

    df = pd.concat(frames, ignore_index=True)
    df = add_audio_info(df)
    df = df[df["duration_s"].notna()].reset_index(drop=True)
    check_no_leakage(df)

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(MANIFEST_PATH, index=False)

    digest = hashlib.sha1(pd.util.hash_pandas_object(df[["clip_id", "split"]]).values).hexdigest()[:10]
    print(f"\nWrote {len(df)} clips -> {rel(MANIFEST_PATH)}  (split fingerprint {digest})\n")

    pd.set_option("display.width", 120)
    print("Clips per animal x split:")
    print(pd.crosstab(df["animal"], df["split"], margins=True), "\n")
    print("Clips per sound_type x split:")
    print(pd.crosstab(df["sound_type"], df["split"], margins=True), "\n")
    ctx = df[df["context"] != "unknown"]
    if len(ctx):
        print("Context-labeled clips (Model 2) per context x split:")
        print(pd.crosstab(ctx["context"], ctx["split"], margins=True), "\n")
    print(f"Total audio: {df['duration_s'].sum() / 3600:.2f} h")


if __name__ == "__main__":
    main()
