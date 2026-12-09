"""ChattyPet HTTP API.

Run:
    uv run uvicorn chattypet.api:app --reload
Docs:
    http://127.0.0.1:8000/docs
"""

import json
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from chattypet import __version__
from chattypet.audio import MIN_SECONDS, TARGET_SR, AudioDecodeError, clean, decode_bytes
from chattypet.inference import CALIBRATE_AFTER, CONTEXT_INFO, Analyzer
from chattypet.paths import DATA_DIR, MODELS_DIR
from chattypet.store import Store

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
PET_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
DB_PATH = Path(os.environ.get("CHATTYPET_DB", DATA_DIR / "app" / "chattypet.db"))
USER_AUDIO_DIR = Path(os.environ.get("CHATTYPET_AUDIO_DIR", DATA_DIR / "app" / "user_audio"))
CORS_ORIGINS = [o for o in os.environ.get("CHATTYPET_CORS_ORIGINS", "http://localhost:3000").split(",") if o]


# ------------------------------------------------------------------ response schemas

class PredictionOut(BaseModel):
    label: str
    confidence: float = Field(description="Probability of the top label, 0-1")
    probabilities: dict[str, float]
    not_sure: bool = Field(description="True when confidence is below the 60% threshold")


class ContextOut(PredictionOut):
    display: str
    mood_hint: str
    mode: Literal["first_recording", "calibrated"] = Field(
        description=f"'calibrated' once the pet has {CALIBRATE_AFTER}+ earlier cat recordings"
    )


class AnalyzeOut(BaseModel):
    analysis_id: str
    pet_id: str | None
    animal: PredictionOut
    context: ContextOut | None
    context_unavailable_reason: str | None
    acoustics: dict[str, float]
    pet_profile_recordings: int | None = Field(description="Cat recordings in this pet's voice profile")
    audio_saved: bool
    disclaimer: str = "AI interpretation for fun and insight; not a substitute for a vet or behaviorist."


class FeedbackIn(BaseModel):
    analysis_id: str
    animal: Literal["dog", "cat", "other"] | None = None
    context: Literal["food", "brushing", "isolation", "play", "greeting", "other"] | None = None
    note: str | None = Field(default=None, max_length=500)


class FeedbackOut(BaseModel):
    feedback_id: str


# ------------------------------------------------------------------ app

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.analyzer = Analyzer(MODELS_DIR)
    app.state.analyzer.warmup()
    app.state.store = Store(DB_PATH)
    yield


app = FastAPI(title="ChattyPet API", version=__version__, lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["GET", "POST"], allow_headers=["*"])


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__, **app.state.store.stats()}


@app.post("/v1/analyze", response_model=AnalyzeOut)
async def analyze(
    file: UploadFile = File(description="Recording: wav, mp3, flac, ogg (m4a/webm need ffmpeg)"),
    pet_id: str | None = Form(default=None, description="Your id for this pet; enables its voice profile"),
    save_audio: bool = Form(default=False, description="Owner consents to keeping this audio for training"),
) -> AnalyzeOut:
    if pet_id is not None and not PET_ID_RE.match(pet_id):
        raise HTTPException(422, "pet_id: 1-64 letters, digits, '-' or '_'")

    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File too large (max 10 MB).")
    if not data:
        raise HTTPException(422, "Empty file.")

    try:
        y = await run_in_threadpool(lambda: clean(decode_bytes(data)))
    except AudioDecodeError as e:
        raise HTTPException(415, str(e)) from e
    if len(y) < MIN_SECONDS * TARGET_SR or float(np.max(np.abs(y))) == 0.0:
        raise HTTPException(422, f"Recording too short or silent (need at least {MIN_SECONDS}s of sound).")

    store: Store = app.state.store
    history = store.pet_history(pet_id) if pet_id else None
    result = await run_in_threadpool(app.state.analyzer.analyze, y, history)

    # Grow the pet's voice profile only with confident cat sounds (keeps the profile clean).
    profile_count = history[1] if history else (0 if pet_id else None)
    if pet_id and result.animal.label == "cat" and not result.animal.not_sure:
        profile_count = store.add_to_profile(pet_id, "cat", result.embedding)

    context_out = None
    if result.context is not None:
        context_out = ContextOut(
            **vars(result.context), **CONTEXT_INFO[result.context.label], mode=result.context_mode
        )

    payload = dict(
        pet_id=pet_id,
        animal=PredictionOut(**vars(result.animal)),
        context=context_out,
        context_unavailable_reason=result.context_unavailable_reason,
        acoustics=result.acoustics,
        pet_profile_recordings=profile_count,
    )

    record = json.loads(json.dumps(payload, default=lambda o: o.model_dump()))
    analysis_id = store.save_analysis(pet_id, record, result.embedding, audio_path=None)

    audio_path = None
    if save_audio:  # only with the owner's explicit consent
        USER_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
        audio_path = USER_AUDIO_DIR / f"{analysis_id}.wav"
        sf.write(audio_path, y, TARGET_SR, subtype="PCM_16")
        store.set_audio_path(analysis_id, str(audio_path))

    return AnalyzeOut(analysis_id=analysis_id, audio_saved=audio_path is not None, **payload)


@app.post("/v1/feedback", response_model=FeedbackOut)
def feedback(body: FeedbackIn) -> FeedbackOut:
    store: Store = app.state.store
    if not store.analysis_exists(body.analysis_id):
        raise HTTPException(404, "Unknown analysis_id.")
    if body.animal is None and body.context is None and not body.note:
        raise HTTPException(422, "Provide at least one of animal, context, note.")
    return FeedbackOut(feedback_id=store.save_feedback(body.analysis_id, body.animal, body.context, body.note))


@app.get("/v1/pets/{pet_id}")
def pet(pet_id: str) -> dict:
    info = app.state.store.pet_info(pet_id)
    if info is None:
        raise HTTPException(404, "Unknown pet_id.")
    info["calibrated"] = info["emb_count"] >= CALIBRATE_AFTER
    info["recordings_until_calibrated"] = max(0, CALIBRATE_AFTER - info["emb_count"])
    return info
