"""Download and extract the public datasets used to train ChattyPet.

Usage:
    uv run python scripts/download_data.py                 # CatMeows + ESC-50 (~620 MB)
    uv run python scripts/download_data.py --urbansound    # also UrbanSound8K (+6 GB, adds dog barks)
    uv run python scripts/download_data.py --only catmeows

Downloads resume if interrupted. Re-running skips anything already extracted.
"""

import argparse
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chattypet.paths import DOWNLOADS_DIR, RAW_DIR  # noqa: E402

DATASETS = {
    "catmeows": {
        "desc": "CatMeows - 440 cat meows in 3 contexts (food / brushing / isolation)",
        "url": "https://zenodo.org/api/records/4008297/files/dataset.zip/content",
        "file": "catmeows.zip",
        "size": 8_861_099,
        "license": "CC BY 4.0",
        "default": True,
    },
    "esc50": {
        "desc": "ESC-50 - 2,000 environmental clips incl. dog, cat + 48 other classes",
        "url": "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip",
        "file": "esc50.zip",
        "size": None,  # GitHub archive, size not advertised
        "license": "CC BY-NC 3.0 (non-commercial!)",
        "default": True,
    },
    "urbansound8k": {
        "desc": "UrbanSound8K - 8,732 urban clips incl. ~1,000 dog barks",
        "url": "https://zenodo.org/api/records/1203745/files/UrbanSound8K.tar.gz/content",
        "file": "UrbanSound8K.tar.gz",
        "size": 6_023_741_708,
        "license": "CC BY-NC 3.0 (non-commercial!)",
        "default": False,
    },
}

USER_AGENT = "chattypet-data-downloader/0.1"


def download(url: str, dest: Path, expected_size: int | None) -> None:
    """Stream `url` to `dest`, resuming from a .part file if present."""
    part = dest.with_suffix(dest.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0

    headers = {"User-Agent": USER_AGENT}
    if have:
        headers["Range"] = f"bytes={have}-"
    req = urllib.request.Request(url, headers=headers)

    with urllib.request.urlopen(req, timeout=60) as resp:
        if have and resp.status != 206:  # server ignored Range -> start over
            have = 0
        mode = "ab" if have else "wb"
        length = resp.headers.get("Content-Length")
        total = (int(length) + have) if length else expected_size
        with open(part, mode) as f, tqdm(
            total=total, initial=have, unit="B", unit_scale=True, desc=dest.name
        ) as bar:
            while chunk := resp.read(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))

    if expected_size is not None and part.stat().st_size != expected_size:
        raise RuntimeError(
            f"{dest.name}: got {part.stat().st_size} bytes, expected {expected_size}. "
            "Re-run to resume, or delete the .part file to start over."
        )
    part.rename(dest)


def extract(archive: Path, out_dir: Path) -> None:
    tmp = out_dir.with_name(out_dir.name + ".extracting")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    print(f"  extracting {archive.name} -> {out_dir.relative_to(out_dir.parents[2])}")
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            z.extractall(tmp)
    else:
        with tarfile.open(archive) as t:
            t.extractall(tmp, filter="data")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp.rename(out_dir)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--urbansound", action="store_true", help="also download UrbanSound8K (6 GB)")
    p.add_argument("--only", choices=DATASETS, nargs="+", help="download only these datasets")
    p.add_argument("--keep-archives", action="store_true", help="keep .zip/.tar.gz after extracting")
    args = p.parse_args()

    if args.only:
        names = args.only
    else:
        names = [n for n, d in DATASETS.items() if d["default"] or (n == "urbansound8k" and args.urbansound)]

    DOWNLOADS_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    for name in names:
        ds = DATASETS[name]
        out_dir = RAW_DIR / name
        print(f"\n[{name}] {ds['desc']}\n  license: {ds['license']}")
        if (out_dir / ".done").exists():
            print("  already downloaded, skipping")
            continue

        archive = DOWNLOADS_DIR / ds["file"]
        if not archive.exists():
            download(ds["url"], archive, ds["size"])
        extract(archive, out_dir)
        (out_dir / ".done").touch()
        if not args.keep_archives:
            archive.unlink()
        print("  done")

    print("\nAll requested datasets ready in data/raw/. Next: uv run python scripts/build_manifest.py")


if __name__ == "__main__":
    main()
