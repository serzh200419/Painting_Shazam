"""
FastAPI deployment service for Painting Shazam.

Endpoints
---------
GET  /health   Liveness probe — confirms the service is up.
POST /predict  Upload a painting image → JSON identification result.

Model lifecycle
---------------
All heavy objects (DINOv2, Armenian index, style classifier) are loaded
exactly once during application startup via the lifespan context manager
and stored on app.state.  No model is reloaded per request.

The Armenian index is cached to disk after the first build so that
subsequent startups are fast (load from .npy / .pkl instead of re-embedding).

Startup sequence
----------------
1. Load DINOv2 into the embeddings.py module-level singleton.
2. Load (or build + cache) the Armenian identity index.
3. Load the style classifier if already trained.
4. Assemble PaintingPipeline and store on app.state.pipeline.

Running locally
---------------
    python src/api.py
    # or
    uvicorn src.api:app --reload --port 8000
"""

from __future__ import annotations

import logging
import pickle
import sys
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

sys.path.insert(0, str(Path(__file__).parent))
from dataset import load_armenian_dataset            # noqa: E402
from embeddings import build_armenian_index, load_dino_model  # noqa: E402
from pipeline import PaintingPipeline, PipelineConfig  # noqa: E402
from style_model import DEFAULT_CLF_PATH, load_style_model  # noqa: E402

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
# Set pipeline internals to DEBUG only when needed; keep request log at INFO
logging.getLogger("pipeline").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_FILE_BYTES: int = 10 * 1024 * 1024          # 10 MB hard limit
ALLOWED_SUFFIXES: frozenset[str] = frozenset({".jpg", ".jpeg", ".png"})

_REPO_ROOT  = Path(__file__).parent.parent
_MODEL_DIR  = _REPO_ROOT / "models"
_EMB_CACHE  = _MODEL_DIR / "armenian_embeddings.npy"
_META_CACHE = _MODEL_DIR / "armenian_metadata.pkl"

# ---------------------------------------------------------------------------
# Lifespan — load all models once at startup, nothing per-request
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown hook.

    Runs once when the server starts.  All expensive work happens here so
    that predict() only does a numpy dot-product + sklearn inference.
    """
    logger.info("=== Painting Shazam startup ===")

    # 1. DINOv2 ── loads into the module-level singleton in embeddings.py
    logger.info("Loading DINOv2 …")
    load_dino_model()
    logger.info("DINOv2 ready.")

    # 2. Armenian identity index ── build once, cache to disk afterwards
    if _EMB_CACHE.exists() and _META_CACHE.exists():
        logger.info("Loading cached Armenian index from %s …", _MODEL_DIR)
        armenian_embeddings = np.load(str(_EMB_CACHE))
        with open(_META_CACHE, "rb") as fh:
            armenian_metadata = pickle.load(fh)
    else:
        logger.info("Building Armenian index (first run — will cache to %s) …", _MODEL_DIR)
        _MODEL_DIR.mkdir(parents=True, exist_ok=True)
        df = load_armenian_dataset()
        armenian_embeddings, armenian_metadata = build_armenian_index(df)
        np.save(str(_EMB_CACHE), armenian_embeddings)
        with open(_META_CACHE, "wb") as fh:
            pickle.dump(armenian_metadata, fh)
        logger.info("Index cached.")

    n_paintings = len({m["painting_id"] for m in armenian_metadata})
    logger.info(
        "Armenian index ready: %d paintings × %d views.",
        n_paintings, len(armenian_embeddings),
    )

    # 3. Style classifier ── optional; NO_MATCH still works without it
    style_clf = style_encoder = None
    if DEFAULT_CLF_PATH.exists():
        style_clf, style_encoder = load_style_model()
        logger.info("Style classifier ready.")
    else:
        logger.warning(
            "Style classifier not found at %s. "
            "NO_MATCH results will have no style prediction. "
            "Run src/style_model.py to train.",
            DEFAULT_CLF_PATH,
        )

    # 4. Assemble pipeline singleton
    pipeline = PaintingPipeline(PipelineConfig())
    pipeline.load_armenian_index(armenian_embeddings, armenian_metadata)
    if style_clf is not None:
        pipeline.load_style_classifier(style_clf, style_encoder)

    app.state.pipeline = pipeline
    logger.info("=== Service ready ===")

    yield  # ── serve requests ──────────────────────────────────────────────

    logger.info("=== Painting Shazam shutdown ===")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Painting Shazam",
    description=(
        "Upload a painting photograph to identify it against the Armenian "
        "collection or predict its art style."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", summary="Liveness probe")
def health() -> dict:
    """Returns 200 OK when the service is up and models are loaded."""
    return {"status": "ok"}


@app.post(
    "/predict",
    summary="Identify a painting from an uploaded image",
    response_description="Decision, identity match, style prediction, and scores",
)
async def predict_endpoint(file: UploadFile = File(...)) -> JSONResponse:
    """Upload a JPEG or PNG painting image and receive a structured prediction.

    The pipeline runs in two stages:
    - **Stage 1 — Identity**: compares against the Armenian collection.
      Returns CONFIDENT_MATCH, UNCERTAIN_MATCH, or NO_MATCH.
    - **Stage 2 — Style** (NO_MATCH only): predicts the art-historical style
      using a WikiArt-trained classifier.

    Request
    -------
    Content-Type: multipart/form-data
    Field name:   file
    Formats:      .jpg / .jpeg / .png
    Max size:     10 MB

    Response
    --------
    ```json
    {
        "decision":  "CONFIDENT_MATCH",
        "identity":  {"title": "...", "painter": "...", "year": "...", ...},
        "style":     null,
        "scores":    {"best": 0.9812, "second_best": 0.7231, "margin": 0.2581},
        "warning":   null
    }
    ```

    Errors
    ------
    400 — unsupported format, empty file, or corrupt image
    413 — file exceeds 10 MB
    500 — unexpected inference failure
    """
    # ── Format validation ────────────────────────────────────────────────────
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file type {suffix!r}. "
                f"Accepted: {sorted(ALLOWED_SUFFIXES)}"
            ),
        )

    # ── Size validation (read fully, then check) ─────────────────────────────
    contents = await file.read()

    if len(contents) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if len(contents) > MAX_FILE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=(
                f"File too large ({len(contents) / 1_048_576:.1f} MB). "
                f"Maximum: {MAX_FILE_BYTES // 1_048_576} MB."
            ),
        )

    # ── Temp file → inference → guaranteed cleanup ───────────────────────────
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix,
            dir=tempfile.gettempdir(),
        ) as tmp:
            tmp.write(contents)
            tmp_path = Path(tmp.name)

        logger.info(
            "POST /predict  filename=%s  size=%d B",
            file.filename, len(contents),
        )

        result: dict = app.state.pipeline.predict(str(tmp_path))

        logger.info(
            "decision=%s  best=%.4f  margin=%.4f",
            result["decision"],
            result["scores"]["best"],
            result["scores"]["margin"],
        )

        return JSONResponse(content=result)

    except ValueError as exc:
        # preprocess_image raises ValueError for unreadable / corrupt images
        logger.warning("Image decode failed for %s: %s", file.filename, exc)
        raise HTTPException(status_code=400, detail=str(exc))

    except RuntimeError as exc:
        # pipeline.predict raises RuntimeError if index was not loaded
        logger.error("Pipeline not ready: %s", exc)
        raise HTTPException(status_code=500, detail="Pipeline not initialised.")

    except Exception as exc:
        logger.exception("Unexpected inference error for %s: %s", file.filename, exc)
        raise HTTPException(status_code=500, detail="Internal inference error.")

    finally:
        if tmp_path and tmp_path.exists():
            tmp_path.unlink()


# ---------------------------------------------------------------------------
# Dev entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=False,   # reload=True is fine for development but unsafe with lifespan caching
        log_level="info",
    )
