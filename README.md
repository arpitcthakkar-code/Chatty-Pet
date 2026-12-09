# ChattyPet AI

Pet vocalization AI for dogs and cats. Our own trained models, not just a chatbot:

| Model | Predicts | Status |
|---|---|---|
| **1 – Sound type** | who (dog / cat / other) and what (bark, whine, meow, purr…) | data ready (step 1) |
| **2 – Context / emotion** | situation, e.g. food time, handling, alone | cat data ready (step 1) |
| Text layer | turns model output into a friendly sentence | later |

## Setup

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 is installed automatically.

```bash
uv sync
uv run python scripts/download_data.py        # CatMeows + ESC-50 (~620 MB)
uv run python scripts/build_manifest.py       # -> data/manifest.csv (labels + splits)
uv run python scripts/preprocess.py           # -> data/processed/ (16 kHz mono, trimmed)
uv run python scripts/extract_embeddings.py   # -> data/embeddings/ast.npz (AST fingerprints)
uv run python scripts/train_model1.py         # -> models/model1_animal.joblib + metrics
uv run python scripts/predict.py my_pet.wav   # try it on your own recording
```

Model 1 uses a frozen, pretrained [AST](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593)
encoder (AudioSet, BSD-3-Clause) that turns each clip into a 768-number fingerprint, plus a small logistic
regression on top. Predictions under 60% confidence are reported as "not sure".
`.m4a` input needs ffmpeg (`brew install ffmpeg`).

Optional: `--urbansound` on the download step adds about 1,000 dog barks (6 GB).

## API

```bash
uv run uvicorn chattypet.api:app --reload    # http://127.0.0.1:8000/docs
uv run pytest                                # end-to-end tests on held-out clips
```

| Endpoint | What it does |
|---|---|
| `POST /v1/analyze` | upload a recording (+ optional `pet_id`, `save_audio`) → animal, cat situation, confidence, acoustics |
| `POST /v1/feedback` | owner tags what really happened → training data for the next model |
| `GET /v1/pets/{pet_id}` | voice-profile status (calibrated after 5 confident cat recordings) |
| `GET /health` | status + counts |

- Results under 60% confidence are flagged `not_sure`; the app should say so rather than guess.
- With a `pet_id`, each confident cat recording updates that pet's average voice. After 5 recordings the
  calibrated Model 2 is used (61% vs 53% on test cats).
- Stores fingerprints (cannot be turned back into audio) and results in SQLite (`data/app/`). Raw audio is
  kept **only** when `save_audio=true`, i.e. the owner opted in.
- Accepts WAV, MP3, FLAC and OGG. M4A (iPhone) and WebM (Chrome recorder) need `ffmpeg` on the server.
- About 0.2 s per clip on an Apple M4.
- Not production-ready yet: no auth or rate limiting; SQLite is single-server.

## Project layout

```
configs/labels.yaml      label taxonomy (animal / sound_type / context) + split rules
src/chattypet/audio.py   audio cleanup shared by training AND the future API
src/chattypet/paths.py   paths + config loader
src/chattypet/embeddings.py  pretrained AST encoder (shared by training and the API)
src/chattypet/acoustic.py    explainable measurements: pitch, loudness, duration, MFCCs
src/chattypet/inference.py   runs both models on a clip (+ pet calibration)
src/chattypet/store.py       SQLite: pet voice profiles, analyses, feedback
src/chattypet/api.py         FastAPI app
tests/                   end-to-end API tests
scripts/                 download -> manifest -> preprocess -> embeddings -> train -> predict
data/                    (git-ignored) raw downloads, processed clips, manifests
models/                  (git-ignored) trained model files
```

## Data

| Dataset | Clips | Gives us | License |
|---|---|---|---|
| [CatMeows](https://zenodo.org/records/4008297) | 440 | cat meows × 3 contexts (food / brushing / isolation), 21 cats | CC BY 4.0 ✅ |
| [ESC-50](https://github.com/karolpiczak/ESC-50) | 2,000 | 40 dog + 40 cat + 1,920 "other" sounds | CC BY-NC ⚠️ |
| [UrbanSound8K](https://zenodo.org/records/1203745) (optional) | 8,732 | ~1,000 dog barks + street noise | CC BY-NC ⚠️ |

**Splits are leak-free:** each individual cat (CatMeows) or source recording (ESC-50/US8K) appears in only one
of train/val/test, so test scores reflect pets and recordings the model has never heard.

### Known gaps
- **Dog data is thin** (40 clips without UrbanSound8K; barks only with it). We need whine/growl/howl
  and context-labeled dog audio. Plan: AudioSet subsets plus recordings collected in the app.
- **Licenses:** ESC-50 and UrbanSound8K are **non-commercial**. Fine for research and prototyping, but a
  paid product must retrain on commercially licensed or self-collected data before launch.
- Model 2 has **cat context only**. Dog context comes from user-tagged recordings collected in the app.

## Roadmap
1. ✅ Project setup + data pipeline
2. 🔄 Train Model 1 (dog / cat / other): first version trained; retraining with UrbanSound8K dog barks
3. ✅ Train Model 2 (cat context: food / brushing / isolation), `scripts/train_model2.py`.
   Test on 6 unseen cats, chance = 33%: **53%** balanced accuracy on a pet's first recordings,
   **61%** with per-cat calibration (compares each meow with that cat's own average voice).
   Small test set, so treat these as rough estimates. More user-tagged data is the main lever.
4. ✅ Serve via API (FastAPI): upload audio → prediction + confidence, pet profiles, feedback
5. App: record, results, mood history, user tagging (data flywheel)
