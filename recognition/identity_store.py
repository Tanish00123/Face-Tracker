"""
recognition/identity_store.py
==============================
FAISS-backed identity vector store with Fernet encryption at rest.

Security properties
-------------------
- Raw embeddings are stored only in memory; on-disk files are AES-128-CBC
  encrypted via ``cryptography.Fernet`` before writing.
- Thread-safe via ``threading.RLock`` — safe to call from multiple threads
  (e.g. the recognition worker pool and the API server).
- Deletion rebuilds the FAISS index to prevent partial data leakage.
"""

from __future__ import annotations

import io
import logging
import pickle
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

_FAISS_DIM = 512


def _load_faiss():
    try:
        import faiss
        return faiss
    except ImportError as exc:
        raise ImportError("faiss-cpu is not installed. Run: pip install faiss-cpu") from exc


def _get_fernet(key: bytes):
    try:
        from cryptography.fernet import Fernet
        return Fernet(key)
    except ImportError as exc:
        raise ImportError("cryptography is not installed. Run: pip install cryptography") from exc


class IdentityStore:
    """
    Thread-safe FAISS identity store with Fernet encryption at rest.

    The FAISS index holds L2-normalised 512-dim ArcFace embeddings.
    Inner-product similarity on normalised vectors equals cosine similarity.

    Parameters
    ----------
    index_path:
        Path where the encrypted FAISS index is persisted (``*.faiss.enc``).
    meta_path:
        Path where the encrypted metadata pickle is persisted (``*.meta.enc``).
    encryption_key:
        32-byte Fernet key (base64-urlsafe encoded).  Generate once with
        ``cryptography.fernet.Fernet.generate_key()`` and store securely.
    """

    def __init__(
        self,
        index_path: str | Path,
        meta_path: str | Path,
        encryption_key: bytes,
    ) -> None:
        self._index_path = Path(index_path)
        self._meta_path = Path(meta_path)
        self._fernet = _get_fernet(encryption_key)
        self._lock = threading.RLock()

        faiss = _load_faiss()
        self._faiss = faiss

        # {faiss_row_index -> {identity_id, name, consent_id, created_at}}
        self._meta: Dict[int, dict] = {}
        # reverse map: identity_id -> faiss_row_index
        self._id_to_row: Dict[str, int] = {}

        # Try to load existing store; otherwise create empty index
        if self._index_path.exists() and self._meta_path.exists():
            self._load()
        else:
            self._index = faiss.IndexFlatIP(_FAISS_DIM)
            logger.info("IdentityStore: created new empty FAISS index (dim=%d)", _FAISS_DIM)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add(
        self,
        identity_id: str,
        name: str,
        embedding: np.ndarray,
        consent_id: str,
        age: Optional[int] = None,
    ) -> None:
        """
        Add a new identity embedding to the store.

        Raises ``ValueError`` if ``identity_id`` already exists
        (use ``update`` to change an existing identity).
        """
        with self._lock:
            if identity_id in self._id_to_row:
                raise ValueError(f"Identity '{identity_id}' already exists. Use update() instead.")
            emb = self._normalise(embedding)
            row = self._index.ntotal
            self._index.add(emb.reshape(1, -1))
            self._meta[row] = {
                "identity_id": identity_id,
                "name": name,
                "age": age,
                "consent_id": consent_id,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            self._id_to_row[identity_id] = row
            logger.info("IdentityStore: added identity '%s' (id=%s, row=%d)", name, identity_id, row)

    def search(
        self,
        embedding: np.ndarray,
        top_k: int = 1,
    ) -> List[dict]:
        """
        Find the closest identity/identities to *embedding*.

        Returns
        -------
        List of dicts ``{identity_id, name, score}`` sorted by score desc.
        Returns an empty list if the store is empty.
        """
        with self._lock:
            if self._index.ntotal == 0:
                return []
            emb = self._normalise(embedding).reshape(1, -1)
            k = min(top_k, self._index.ntotal)
            scores, indices = self._index.search(emb, k)
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0:
                    continue
                meta = self._meta.get(idx)
                if meta is None:
                    continue
                results.append({
                    "identity_id": meta["identity_id"],
                    "name": meta["name"],
                    "age": meta.get("age"),
                    "score": float(score),
                })
            return results

    def delete(self, identity_id: str) -> bool:
        """
        Remove an identity and rebuild the FAISS index without it.

        Returns ``True`` if found and deleted, ``False`` if not found.
        """
        with self._lock:
            if identity_id not in self._id_to_row:
                logger.warning("IdentityStore.delete: identity '%s' not found", identity_id)
                return False

            # Rebuild index excluding the deleted row
            row_to_delete = self._id_to_row[identity_id]
            new_meta = {}
            new_id_to_row = {}
            embeddings_to_keep = []
            new_row = 0
            for old_row in sorted(self._meta.keys()):
                if old_row == row_to_delete:
                    continue
                emb = self._get_embedding_at_row(old_row)
                embeddings_to_keep.append(emb)
                new_meta[new_row] = self._meta[old_row]
                new_id_to_row[self._meta[old_row]["identity_id"]] = new_row
                new_row += 1

            new_index = self._faiss.IndexFlatIP(_FAISS_DIM)
            if embeddings_to_keep:
                arr = np.vstack(embeddings_to_keep).astype(np.float32)
                new_index.add(arr)

            self._index = new_index
            self._meta = new_meta
            self._id_to_row = new_id_to_row
            logger.info("IdentityStore: deleted identity '%s', store now has %d entries",
                        identity_id, self._index.ntotal)
            return True

    def update(self, identity_id: str, name: str = None, embedding: np.ndarray = None) -> bool:
        """Update name and/or embedding for an existing identity."""
        with self._lock:
            if identity_id not in self._id_to_row:
                return False
            row = self._id_to_row[identity_id]
            if name is not None:
                self._meta[row]["name"] = name
            if embedding is not None:
                # Replace the vector in FAISS by rebuilding (FAISS doesn't support in-place update)
                self.delete(identity_id)
                meta_name = name or self._meta.get(row, {}).get("name", "")
                consent_id = self._meta.get(row, {}).get("consent_id", "")
                self.add(identity_id, meta_name, embedding, consent_id)
            return True

    def get_info(self, identity_id: str) -> Optional[dict]:
        """Return metadata for a given identity_id, or None if not found."""
        with self._lock:
            row = self._id_to_row.get(identity_id)
            if row is None:
                return None
            return dict(self._meta[row])

    def list_identities(self) -> List[dict]:
        """Return metadata for all enrolled identities."""
        with self._lock:
            return [dict(m) for m in self._meta.values()]

    def save(self) -> None:
        """Encrypt and persist the FAISS index + metadata to disk."""
        with self._lock:
            self._index_path.parent.mkdir(parents=True, exist_ok=True)
            self._meta_path.parent.mkdir(parents=True, exist_ok=True)

            # Serialise FAISS index to bytes
            buf = io.BytesIO()
            self._faiss.write_index(self._index, self._faiss.PyCallbackIOWriter(buf.write))
            encrypted_index = self._fernet.encrypt(buf.getvalue())
            self._index_path.write_bytes(encrypted_index)

            # Serialise metadata
            meta_bytes = pickle.dumps({"meta": self._meta, "id_to_row": self._id_to_row})
            encrypted_meta = self._fernet.encrypt(meta_bytes)
            self._meta_path.write_bytes(encrypted_meta)
            logger.debug("IdentityStore saved (%d identities)", self._index.ntotal)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _load(self) -> None:
        """Decrypt and load the FAISS index + metadata from disk."""
        try:
            enc_index = self._index_path.read_bytes()
            index_bytes = self._fernet.decrypt(enc_index)
            reader = self._faiss.PyCallbackIOReader(io.BytesIO(index_bytes).read)
            self._index = self._faiss.read_index(reader)

            enc_meta = self._meta_path.read_bytes()
            meta_bytes = self._fernet.decrypt(enc_meta)
            data = pickle.loads(meta_bytes)
            self._meta = data["meta"]
            self._id_to_row = data["id_to_row"]
            logger.info("IdentityStore loaded: %d identities", self._index.ntotal)
        except Exception as exc:
            logger.error("IdentityStore: failed to load from disk (%s). Starting fresh.", exc)
            self._index = self._faiss.IndexFlatIP(_FAISS_DIM)
            self._meta = {}
            self._id_to_row = {}

    def _get_embedding_at_row(self, row: int) -> np.ndarray:
        """Reconstruct the embedding vector at a given FAISS row index."""
        emb = np.zeros((1, _FAISS_DIM), dtype=np.float32)
        self._index.reconstruct(row, emb[0])
        return emb

    @staticmethod
    def _normalise(emb: np.ndarray) -> np.ndarray:
        emb = np.array(emb, dtype=np.float32).ravel()
        norm = np.linalg.norm(emb)
        if norm > 0:
            emb = emb / norm
        return emb
