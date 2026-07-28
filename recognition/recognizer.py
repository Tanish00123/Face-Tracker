"""
recognition/recognizer.py
==========================
High-level face recognition: enrollment, recognition, deletion, and export.

All biometric operations require a prior consent record.
Audit events are logged for every action (enroll/recognize/delete/export).
"""

from __future__ import annotations

import logging
import uuid
from typing import Dict, List, Optional

import numpy as np

from recognition.embedder import FaceEmbedder
from recognition.identity_store import IdentityStore
from recognition.consent_store import ConsentStore

logger = logging.getLogger(__name__)


class FaceRecognizer:
    """
    Orchestrates embedding → identity matching with consent tracking.

    Parameters
    ----------
    embedder:
        A ``FaceEmbedder`` instance for generating ArcFace embeddings.
    identity_store:
        A ``IdentityStore`` for FAISS-backed identity lookup.
    consent_store:
        A ``ConsentStore`` for consent records and audit logs.
    threshold:
        Cosine similarity threshold [0, 1].  Scores above this value are
        considered a match.  Default 0.45 balances FAR vs. FRR.
    top_k_debug:
        If > 1, the ``recognize`` result includes top-k candidates for
        debugging.  Set to 1 for production.
    """

    def __init__(
        self,
        embedder: FaceEmbedder,
        identity_store: IdentityStore,
        consent_store: ConsentStore,
        threshold: float = 0.45,
        top_k_debug: int = 1,
    ) -> None:
        self.embedder = embedder
        self.identity_store = identity_store
        self.consent_store = consent_store
        self.threshold = threshold
        self.top_k_debug = top_k_debug

    # ------------------------------------------------------------------
    # Enrollment
    # ------------------------------------------------------------------

    def enroll(
        self,
        name: str,
        face_crops: List[np.ndarray],
        purpose: str,
        retention_days: int,
        enrolled_by: str = "admin",
        age: Optional[int] = None,
    ) -> str:
        """
        Enroll a new identity.

        Consent is recorded *before* any embedding is stored.
        Accepts 1–5 BGR face crops; their embeddings are averaged for
        improved robustness.

        Returns
        -------
        The new ``identity_id`` (UUID string).

        Raises
        ------
        ValueError:
            If no face is detected in any of the provided crops.
        """
        if not face_crops:
            raise ValueError("At least one face crop is required for enrollment.")

        # Generate embedding first (before touching any store)
        embedding = self.embedder.embed_batch(face_crops)
        if embedding is None:
            raise ValueError(
                "No face detected in any of the provided crops. "
                "Please provide clearer images with a visible face."
            )

        # Record consent BEFORE storing anything
        identity_id = str(uuid.uuid4())
        consent_id = self.consent_store.record_consent(
            identity_id=identity_id,
            name=name,
            purpose=purpose,
            retention_days=retention_days,
            enrolled_by=enrolled_by,
        )

        # Now store the embedding
        self.identity_store.add(
            identity_id=identity_id,
            name=name,
            embedding=embedding,
            consent_id=consent_id,
            age=age,
        )
        self.identity_store.save()

        self.consent_store.log_action(
            action="enroll",
            identity_id=identity_id,
            queried_by=enrolled_by,
            result_summary=f"Enrolled '{name}' with {len(face_crops)} image(s)",
            metadata={"embedding_count": len(face_crops), "consent_id": consent_id},
        )
        logger.info("Enrolled '%s' (id=%s, crops=%d)", name, identity_id, len(face_crops))
        return identity_id

    # ------------------------------------------------------------------
    # Recognition
    # ------------------------------------------------------------------

    def recognize(
        self,
        face_crop: np.ndarray,
        queried_by: str = "api",
    ) -> dict:
        """
        Recognize a face crop against enrolled identities.

        Parameters
        ----------
        face_crop:
            BGR image array of a face region.
        queried_by:
            API key name or source, for the audit log.

        Returns
        -------
        dict with keys:
            - ``matched`` (bool)
            - ``identity_id`` (str | None)
            - ``name`` (str)  — ``"unknown"`` if no match
            - ``score`` (float)  — cosine similarity [0, 1]
            - ``candidates`` (list)  — top-k results if top_k_debug > 1
        """
        embedding = self.embedder.embed(face_crop)
        if embedding is None:
            self.consent_store.log_action(
                action="recognize",
                identity_id=None,
                queried_by=queried_by,
                result_summary="No face detected in crop",
            )
            return self._unknown_result()

        candidates = self.identity_store.search(embedding, top_k=self.top_k_debug)
        if not candidates:
            self.consent_store.log_action(
                action="recognize",
                identity_id=None,
                queried_by=queried_by,
                result_summary="No identities enrolled",
            )
            return self._unknown_result(candidates=candidates)

        best = candidates[0]
        matched = best["score"] >= self.threshold

        # Check if matched identity's consent is still valid
        if matched and self.consent_store.is_expired(best["identity_id"]):
            logger.warning(
                "Recognition matched expired identity %s — returning unknown",
                best["identity_id"],
            )
            matched = False

        result_identity = best["identity_id"] if matched else None
        result_name = best["name"] if matched else "unknown"

        self.consent_store.log_action(
            action="recognize",
            identity_id=result_identity,
            queried_by=queried_by,
            result_summary=f"{'Match' if matched else 'No match'}: score={best['score']:.3f}",
            metadata={"score": best["score"], "threshold": self.threshold, "matched": matched},
        )

        return {
            "matched": matched,
            "identity_id": result_identity,
            "name": result_name,
            "age": best.get("age") if matched else None,
            "score": best["score"],
            "candidates": candidates if self.top_k_debug > 1 else [],
        }

    # ------------------------------------------------------------------
    # Identity management
    # ------------------------------------------------------------------

    def delete_identity(self, identity_id: str, deleted_by: str = "admin") -> bool:
        """
        Delete an identity from both the vector store and consent store.

        Returns True if the identity existed and was deleted.
        """
        deleted_vec = self.identity_store.delete(identity_id)
        if deleted_vec:
            self.identity_store.save()
        deleted_consent = self.consent_store.delete_identity(identity_id)

        self.consent_store.log_action(
            action="delete",
            identity_id=identity_id,
            queried_by=deleted_by,
            result_summary=f"Deleted: vec_store={deleted_vec}, consent_rows={deleted_consent}",
        )
        return deleted_vec

    def update_identity(
        self,
        identity_id: str,
        name: Optional[str] = None,
        face_crops: Optional[List[np.ndarray]] = None,
        updated_by: str = "admin",
    ) -> bool:
        """
        Update name and/or re-enroll embedding for an existing identity.

        Returns True if the identity was found and updated.
        """
        new_embedding = None
        if face_crops:
            new_embedding = self.embedder.embed_batch(face_crops)
            if new_embedding is None:
                raise ValueError("No face detected in the provided crops.")

        updated = self.identity_store.update(identity_id, name=name, embedding=new_embedding)
        if updated:
            self.identity_store.save()
            self.consent_store.log_action(
                action="update",
                identity_id=identity_id,
                queried_by=updated_by,
                result_summary=f"Updated: name={'yes' if name else 'no'}, embedding={'yes' if face_crops else 'no'}",
            )
        return updated

    def export_identity(self, identity_id: str, exported_by: str = "admin") -> dict:
        """Return all stored data for a given identity (DSAR support)."""
        info = self.identity_store.get_info(identity_id)
        export = self.consent_store.get_export(identity_id)

        # Strip the embedding itself — do not expose raw biometric data via API
        if info:
            export["identity_info"] = {k: v for k, v in info.items() if k != "embedding"}

        self.consent_store.log_action(
            action="export",
            identity_id=identity_id,
            queried_by=exported_by,
            result_summary="DSAR export",
        )
        return export

    def get_identity_info(self, identity_id: str) -> Optional[dict]:
        """Return metadata for a given identity_id."""
        return self.identity_store.get_info(identity_id)

    def list_identities(self) -> List[dict]:
        """Return all enrolled identities (metadata only, no embeddings)."""
        return self.identity_store.list_identities()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _unknown_result(candidates: list = None) -> dict:
        return {
            "matched": False,
            "identity_id": None,
            "name": "unknown",
            "score": 0.0,
            "candidates": candidates or [],
        }
