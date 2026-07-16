"""
recognition/embedder.py
========================
InsightFace ArcFace wrapper for generating 512-dim face embeddings.

The embedder uses InsightFace's buffalo_sc model (Apache 2.0 license),
which runs ArcFace inference via ONNX Runtime. It outputs L2-normalised
512-dimensional vectors suitable for cosine similarity search via FAISS.

Usage
-----
    embedder = FaceEmbedder()
    embedding = embedder.embed(face_crop_bgr)          # single crop
    avg_emb   = embedder.embed_batch([crop1, crop2])   # up to 5 crops
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)

_INSIGHTFACE_HOME = Path.home() / ".insightface"


class FaceEmbedder:
    """
    ArcFace embedding generator backed by InsightFace buffalo_sc.

    Parameters
    ----------
    model_name:
        InsightFace model pack name. ``'buffalo_sc'`` is the smallest/fastest
        option; ``'buffalo_l'`` gives higher accuracy at ~3x inference cost.
    det_size:
        Detection resolution used by the internal face analyser.  Larger
        values catch smaller faces but are slower.
    device:
        ``'cpu'`` or ``'cuda'``.  Defaults to CPU for broadest compatibility.
    """

    def __init__(
        self,
        model_name: str = "buffalo_sc",
        det_size: tuple = (320, 320),
        device: str = "cpu",
    ) -> None:
        self.model_name = model_name
        self.det_size = det_size
        self.device = device
        self._app = self._load_model()
        self._dim: Optional[int] = None  # resolved on first embed
        logger.info("FaceEmbedder ready (model=%s, device=%s)", model_name, device)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed(self, face_crop: np.ndarray) -> Optional[np.ndarray]:
        """
        Generate a normalised 512-dim embedding from a BGR face crop.

        Parameters
        ----------
        face_crop:
            BGR image array.  Should be a tightly-cropped face; background
            pixels reduce accuracy but don't cause errors.

        Returns
        -------
        Normalised embedding as ``np.ndarray`` of shape ``(512,)``, or
        ``None`` if no face is detected in the crop.
        """
        if face_crop is None or face_crop.size == 0:
            return None

        # InsightFace expects BGR (same as OpenCV) — no conversion needed
        try:
            faces = self._app.get(face_crop)
        except Exception as exc:
            logger.debug("InsightFace.get() failed: %s", exc)
            return None

        if not faces:
            return None

        # Pick the face with the highest detection score
        best = max(faces, key=lambda f: f.det_score)
        emb = best.normed_embedding  # already L2-normalised by InsightFace
        if emb is None:
            return None

        emb = np.array(emb, dtype=np.float32)
        if self._dim is None:
            self._dim = emb.shape[0]
        return emb

    def embed_batch(self, face_crops: List[np.ndarray]) -> Optional[np.ndarray]:
        """
        Embed up to 5 crops and return their average embedding.

        Averaging multiple reference images of the same person improves
        recognition robustness across lighting / pose variations.

        Returns ``None`` if no embedding could be extracted from any crop.
        """
        crops = face_crops[:5]  # cap at 5 per PRD
        embeddings = [self.embed(c) for c in crops]
        valid = [e for e in embeddings if e is not None]
        if not valid:
            logger.warning("embed_batch: no faces detected in any of the %d crops", len(crops))
            return None
        avg = np.mean(valid, axis=0).astype(np.float32)
        # Re-normalise after averaging
        norm = np.linalg.norm(avg)
        if norm > 0:
            avg = avg / norm
        return avg

    @property
    def embedding_dim(self) -> int:
        """Dimensionality of embeddings; resolved on first call."""
        if self._dim is None:
            # Trigger a dummy embed to resolve dim
            dummy = np.zeros((112, 112, 3), dtype=np.uint8)
            self.embed(dummy)
            if self._dim is None:
                self._dim = 512  # ArcFace default
        return self._dim

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _load_model(self):
        """Load InsightFace FaceAnalysis app."""
        try:
            import insightface
            from insightface.app import FaceAnalysis
        except ImportError as exc:
            raise ImportError(
                "insightface is not installed. Run: pip install insightface onnxruntime"
            ) from exc

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if self.device == "cuda" \
            else ["CPUExecutionProvider"]

        app = FaceAnalysis(
            name=self.model_name,
            root=str(_INSIGHTFACE_HOME),
            providers=providers,
            allowed_modules=["detection", "recognition"],
        )
        app.prepare(ctx_id=0 if self.device == "cuda" else -1, det_size=self.det_size)
        return app
