"""Project paths and config loading."""

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"
DATA_DIR = PROJECT_ROOT / "data"
DOWNLOADS_DIR = DATA_DIR / "downloads"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

MANIFEST_PATH = DATA_DIR / "manifest.csv"
PROCESSED_MANIFEST_PATH = DATA_DIR / "manifest_processed.csv"


def load_labels() -> dict:
    with open(CONFIG_DIR / "labels.yaml") as f:
        return yaml.safe_load(f)
