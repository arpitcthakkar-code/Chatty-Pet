"""SQLite storage for pet voice profiles, analyses and user feedback (the data flywheel).

Stores fingerprints (768 numbers, cannot be turned back into audio), never raw audio unless
the owner opted in for that recording.
"""

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS pets (
    pet_id      TEXT PRIMARY KEY,
    species     TEXT,
    emb_sum     BLOB,
    emb_count   INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS analyses (
    analysis_id TEXT PRIMARY KEY,
    pet_id      TEXT,
    created_at  TEXT NOT NULL,
    result      TEXT NOT NULL,
    embedding   BLOB NOT NULL,
    audio_path  TEXT
);
CREATE TABLE IF NOT EXISTS feedback (
    feedback_id TEXT PRIMARY KEY,
    analysis_id TEXT NOT NULL REFERENCES analyses(analysis_id),
    animal      TEXT,
    context     TEXT,
    note        TEXT,
    created_at  TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(db_path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(SCHEMA)
        self._lock = threading.Lock()

    def pet_history(self, pet_id: str) -> tuple[np.ndarray, int] | None:
        row = self._db.execute("SELECT emb_sum, emb_count FROM pets WHERE pet_id = ?", (pet_id,)).fetchone()
        if row is None or row["emb_count"] == 0:
            return None
        return np.frombuffer(row["emb_sum"], dtype=np.float64).copy(), row["emb_count"]

    def pet_info(self, pet_id: str) -> dict | None:
        row = self._db.execute("SELECT pet_id, species, emb_count, created_at FROM pets WHERE pet_id = ?", (pet_id,)).fetchone()
        return dict(row) if row else None

    def add_to_profile(self, pet_id: str, species: str, emb: np.ndarray) -> int:
        emb = emb.astype(np.float64)
        with self._lock, self._db:
            row = self._db.execute("SELECT emb_sum, emb_count FROM pets WHERE pet_id = ?", (pet_id,)).fetchone()
            if row is None:
                self._db.execute(
                    "INSERT INTO pets VALUES (?, ?, ?, 1, ?)", (pet_id, species, emb.tobytes(), _now())
                )
                return 1
            total = (np.frombuffer(row["emb_sum"], dtype=np.float64) if row["emb_sum"] else 0) + emb
            n = row["emb_count"] + 1
            self._db.execute(
                "UPDATE pets SET emb_sum = ?, emb_count = ?, species = COALESCE(species, ?) WHERE pet_id = ?",
                (total.tobytes(), n, species, pet_id),
            )
            return n

    def save_analysis(self, pet_id: str | None, result: dict, emb: np.ndarray, audio_path: str | None) -> str:
        analysis_id = uuid.uuid4().hex
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO analyses VALUES (?, ?, ?, ?, ?, ?)",
                (analysis_id, pet_id, _now(), json.dumps(result), emb.astype(np.float32).tobytes(), audio_path),
            )
        return analysis_id

    def set_audio_path(self, analysis_id: str, audio_path: str) -> None:
        with self._lock, self._db:
            self._db.execute("UPDATE analyses SET audio_path = ? WHERE analysis_id = ?", (audio_path, analysis_id))

    def analysis_exists(self, analysis_id: str) -> bool:
        return self._db.execute("SELECT 1 FROM analyses WHERE analysis_id = ?", (analysis_id,)).fetchone() is not None

    def save_feedback(self, analysis_id: str, animal: str | None, context: str | None, note: str | None) -> str:
        fid = uuid.uuid4().hex
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO feedback VALUES (?, ?, ?, ?, ?, ?)", (fid, analysis_id, animal, context, note, _now())
            )
        return fid

    def stats(self) -> dict:
        q = lambda sql: self._db.execute(sql).fetchone()[0]  # noqa: E731
        return {
            "pets": q("SELECT COUNT(*) FROM pets"),
            "analyses": q("SELECT COUNT(*) FROM analyses"),
            "feedback": q("SELECT COUNT(*) FROM feedback"),
        }
