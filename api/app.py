"""
api/app.py
===========
FastAPI application factory with lifespan management.

The recognizer is built once at startup and stored in ``app.state``.
All routes read it from ``request.app.state.recognizer``.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

import yaml
from cryptography.fernet import Fernet
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

from api.rate_limit import limiter
from api.routes import identities, recognize

logger = logging.getLogger(__name__)

# Recognition imports at module level so they can be patched in tests.
# These are optional — the API will fail at startup if they are missing,
# which gives a clear error rather than an obscure AttributeError.
try:
    from recognition.embedder import FaceEmbedder
    from recognition.identity_store import IdentityStore
    from recognition.consent_store import ConsentStore
    from recognition.recognizer import FaceRecognizer
except ImportError as _rec_import_err:  # pragma: no cover
    logger.warning("Recognition modules unavailable: %s", _rec_import_err)
    FaceEmbedder = IdentityStore = ConsentStore = FaceRecognizer = None  # type: ignore


_CONFIG_PATH = Path("config.yaml")


def _load_config() -> dict:
    if _CONFIG_PATH.exists():
        with open(_CONFIG_PATH) as f:
            return yaml.safe_load(f) or {}
    return {}


def _get(cfg: dict, *keys, default=None):
    node = cfg
    for k in keys:
        if not isinstance(node, dict):
            return default
        node = node.get(k, default)
        if node is default:
            return default
    return node


def _get_or_create_encryption_key(key_path: Path) -> bytes:
    """Load or generate a Fernet encryption key for the identity store."""
    if key_path.exists():
        return key_path.read_bytes().strip()
    key = Fernet.generate_key()
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_bytes(key)
    logger.info("Generated new encryption key at %s — keep this file safe!", key_path)
    return key


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: build recognizer. Shutdown: save stores."""
    cfg = _load_config()
    rec_cfg = _get(cfg, "recognition") or {}

    data_dir = Path(rec_cfg.get("data_dir", "data"))
    model_name = rec_cfg.get("model", "buffalo_sc")
    threshold = float(rec_cfg.get("threshold", 0.45))

    key_path = data_dir / ".enc_key"
    enc_key = _get_or_create_encryption_key(key_path)

    logger.info("Loading embedder (model=%s)…", model_name)
    embedder = FaceEmbedder(model_name=model_name)


    identity_store = IdentityStore(
        index_path=data_dir / "identities.faiss.enc",
        meta_path=data_dir / "identities.meta.enc",
        encryption_key=enc_key,
    )
    consent_store = ConsentStore(db_path=data_dir / "consent.db")

    recognizer = FaceRecognizer(
        embedder=embedder,
        identity_store=identity_store,
        consent_store=consent_store,
        threshold=threshold,
    )

    app.state.recognizer = recognizer
    logger.info("Recognition service ready (threshold=%.2f)", threshold)

    yield  # ─── Application runs ───

    logger.info("Saving identity store…")
    identity_store.save()
    logger.info("Shutdown complete.")


def create_app() -> FastAPI:
    app = FastAPI(
        title="Face Recognition API",
        description=(
            "Enrollment and recognition service for the AI Face Tracker.\n\n"
            "All endpoints require an `X-API-Key` header.  "
            "Admin keys can enroll/delete/export; user keys can recognize only."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    # Rate limiting
    app.state.limiter = limiter
    app.add_middleware(SlowAPIMiddleware)

    @app.exception_handler(RateLimitExceeded)
    async def rate_limit_handler(request: Request, exc: RateLimitExceeded):
        return JSONResponse(
            status_code=429,
            content={"detail": f"Rate limit exceeded: {exc.detail}"},
        )

    @app.exception_handler(404)
    async def not_found_handler(request: Request, exc):
        return JSONResponse(status_code=404, content={"detail": "Not found."})

    @app.exception_handler(500)
    async def server_error_handler(request: Request, exc):
        logger.exception("Unhandled server error")
        return JSONResponse(status_code=500, content={"detail": "Internal server error."})

    # Routers
    app.include_router(identities.router)
    app.include_router(recognize.router)

    @app.get("/health", tags=["health"])
    async def health():
        """Health check endpoint."""
        return {"status": "ok"}

    return app
