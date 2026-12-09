"""End-to-end API tests on real held-out clips. Needs data + trained models (steps 1-3)."""

import io
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "manifest_processed.csv"
MODELS = [ROOT / "models" / "model1_animal.joblib", ROOT / "models" / "model2_cat_context.joblib"]

pytestmark = pytest.mark.skipif(
    not MANIFEST.exists() or not all(m.exists() for m in MODELS), reason="needs data + trained models"
)


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("app")
    os.environ["CHATTYPET_DB"] = str(tmp / "test.db")
    os.environ["CHATTYPET_AUDIO_DIR"] = str(tmp / "audio")
    from fastapi.testclient import TestClient

    from chattypet import api

    api.DB_PATH = Path(os.environ["CHATTYPET_DB"])
    api.USER_AUDIO_DIR = Path(os.environ["CHATTYPET_AUDIO_DIR"])
    with TestClient(api.app) as c:
        yield c


@pytest.fixture(scope="module")
def test_clips() -> pd.DataFrame:
    df = pd.read_csv(MANIFEST)
    return df[df["split"] == "test"]


def _upload(client, path, **form):
    with open(ROOT / path, "rb") as f:
        return client.post("/v1/analyze", files={"file": (Path(path).name, f, "audio/wav")}, data=form)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_cat_clip_gets_context(client, test_clips):
    clip = test_clips[test_clips["source"] == "catmeows"].iloc[0]
    r = _upload(client, clip["processed_path"])
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["animal"]["label"] == "cat"
    assert body["context"]["label"] in {"food", "brushing", "isolation"}
    assert body["context"]["mode"] == "first_recording"
    assert abs(sum(body["context"]["probabilities"].values()) - 1) < 1e-3
    assert body["audio_saved"] is False


def test_dog_clip_has_no_context(client, test_clips):
    clip = test_clips[test_clips["animal"] == "dog"].iloc[0]
    body = _upload(client, clip["processed_path"]).json()
    assert body["animal"]["label"] == "dog"
    assert body["context"] is None
    assert "cats only" in body["context_unavailable_reason"]


def test_pet_profile_switches_to_calibrated(client, test_clips):
    cat = test_clips[test_clips["source"] == "catmeows"]
    group = cat["group"].value_counts().index[0]
    clips = cat[cat["group"] == group]["processed_path"].tolist()[:7]
    modes, counts = [], []
    for p in clips:
        body = _upload(client, p, pet_id="test-cat").json()
        modes.append(body["context"]["mode"])
        counts.append(body["pet_profile_recordings"])
    assert modes[0] == "first_recording"
    assert modes[-1] == "calibrated"
    assert counts == sorted(counts) and counts[-1] >= 5
    info = client.get("/v1/pets/test-cat").json()
    assert info["calibrated"] is True


def test_feedback_roundtrip(client, test_clips):
    clip = test_clips[test_clips["source"] == "catmeows"].iloc[1]
    aid = _upload(client, clip["processed_path"]).json()["analysis_id"]
    r = client.post("/v1/feedback", json={"analysis_id": aid, "context": "food"})
    assert r.status_code == 200 and r.json()["feedback_id"]
    assert client.post("/v1/feedback", json={"analysis_id": "nope", "context": "food"}).status_code == 404
    assert client.post("/v1/feedback", json={"analysis_id": aid}).status_code == 422


def test_save_audio_only_with_consent(client, test_clips):
    clip = test_clips[test_clips["source"] == "catmeows"].iloc[2]
    body = _upload(client, clip["processed_path"], save_audio="true").json()
    assert body["audio_saved"] is True
    from chattypet import api

    assert (api.USER_AUDIO_DIR / f"{body['analysis_id']}.wav").exists()


def test_rejects_bad_input(client):
    files = lambda data: {"file": ("x.wav", data, "audio/wav")}  # noqa: E731
    assert client.post("/v1/analyze", files=files(b"")).status_code == 422
    assert client.post("/v1/analyze", files=files(b"not audio at all" * 10)).status_code in (415, 422)
    silent = io.BytesIO()
    sf.write(silent, np.zeros(16000, dtype=np.float32), 16000, format="WAV")
    assert client.post("/v1/analyze", files=files(silent.getvalue())).status_code == 422
    r = client.post("/v1/analyze", files=files(b"x"), data={"pet_id": "bad id!"})
    assert r.status_code == 422


def test_mp3_upload(client, test_clips):
    clip = test_clips[test_clips["source"] == "catmeows"].iloc[3]
    y, sr = sf.read(ROOT / clip["processed_path"])
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="MP3")
    r = client.post("/v1/analyze", files={"file": ("meow.mp3", buf.getvalue(), "audio/mpeg")})
    assert r.status_code == 200, r.text
    assert r.json()["animal"]["label"] == "cat"
