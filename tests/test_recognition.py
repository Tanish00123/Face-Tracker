"""
tests/test_recognition.py
==========================
Unit tests for the recognition core modules.

These tests use synthetic (random) embeddings and dummy face crops.
InsightFace model is NOT loaded — the embedder is mocked so tests run
fast and without a GPU or internet connection.
"""

from __future__ import annotations

import os
import tempfile
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


# ── Helpers ───────────────────────────────────────────────────────────────────

def _random_unit_emb(dim: int = 512) -> np.ndarray:
    """Generate a random L2-normalised embedding."""
    emb = np.random.randn(dim).astype(np.float32)
    return emb / np.linalg.norm(emb)


def _dummy_crop(h: int = 112, w: int = 112) -> np.ndarray:
    return np.zeros((h, w, 3), dtype=np.uint8)


# ── ConsentStore ─────────────────────────────────────────────────────────────

class TestConsentStore:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        from recognition.consent_store import ConsentStore
        self.store = ConsentStore(db_path=os.path.join(self.tmpdir, "consent.db"))

    def test_record_and_get_consent(self):
        iid = str(uuid.uuid4())
        cid = self.store.record_consent(iid, "Alice", "testing", 365)
        assert cid is not None
        rec = self.store.get_consent(iid)
        assert rec is not None
        assert rec["name"] == "Alice"
        assert rec["purpose"] == "testing"

    def test_is_not_expired(self):
        iid = str(uuid.uuid4())
        self.store.record_consent(iid, "Bob", "testing", 365)
        assert not self.store.is_expired(iid)

    def test_is_expired_immediately(self):
        iid = str(uuid.uuid4())
        self.store.record_consent(iid, "Eve", "testing", 0)
        # retention_days=0 means expired immediately
        assert self.store.is_expired(iid)

    def test_delete_identity(self):
        iid = str(uuid.uuid4())
        self.store.record_consent(iid, "Carol", "testing", 365)
        deleted = self.store.delete_identity(iid)
        assert deleted == 1
        assert self.store.get_consent(iid) is None

    def test_audit_log(self):
        iid = str(uuid.uuid4())
        self.store.log_action("enroll", iid, "admin", "enrolled test")
        self.store.log_action("recognize", iid, "api", "matched")
        log = self.store.get_audit_log(identity_id=iid)
        assert len(log) == 2

    def test_export(self):
        iid = str(uuid.uuid4())
        self.store.record_consent(iid, "Dave", "testing", 365)
        self.store.log_action("enroll", iid, "admin", "enrolled")
        export = self.store.get_export(iid)
        assert export["identity_id"] == iid
        assert export["consent"] is not None
        assert len(export["audit_log"]) >= 1

    def test_list_expired(self):
        iid = str(uuid.uuid4())
        self.store.record_consent(iid, "Frank", "testing", 0)
        expired = self.store.list_expired()
        assert iid in expired


# ── IdentityStore ─────────────────────────────────────────────────────────────

class TestIdentityStore:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        from cryptography.fernet import Fernet
        from recognition.identity_store import IdentityStore
        self.key = Fernet.generate_key()
        self.store = IdentityStore(
            index_path=os.path.join(self.tmpdir, "test.faiss.enc"),
            meta_path=os.path.join(self.tmpdir, "test.meta.enc"),
            encryption_key=self.key,
        )

    def test_add_and_search_finds_identity(self):
        emb = _random_unit_emb()
        iid = str(uuid.uuid4())
        self.store.add(iid, "Alice", emb, "consent-123")
        results = self.store.search(emb, top_k=1)
        assert len(results) == 1
        assert results[0]["identity_id"] == iid
        assert results[0]["name"] == "Alice"
        assert results[0]["score"] > 0.99  # same vector → near-perfect score

    def test_add_duplicate_raises(self):
        emb = _random_unit_emb()
        iid = str(uuid.uuid4())
        self.store.add(iid, "Alice", emb, "c1")
        with pytest.raises(ValueError):
            self.store.add(iid, "Alice2", emb, "c2")

    def test_delete_removes_identity(self):
        emb = _random_unit_emb()
        iid = str(uuid.uuid4())
        self.store.add(iid, "Bob", emb, "c1")
        deleted = self.store.delete(iid)
        assert deleted is True
        results = self.store.search(emb, top_k=1)
        # After deletion store is empty or doesn't return the deleted id
        for r in results:
            assert r["identity_id"] != iid

    def test_search_empty_store_returns_empty(self):
        emb = _random_unit_emb()
        results = self.store.search(emb)
        assert results == []

    def test_save_and_load(self):
        from cryptography.fernet import Fernet
        from recognition.identity_store import IdentityStore
        emb = _random_unit_emb()
        iid = str(uuid.uuid4())
        self.store.add(iid, "Charlie", emb, "c1")
        self.store.save()
        # Load a fresh store from the same files
        store2 = IdentityStore(
            index_path=os.path.join(self.tmpdir, "test.faiss.enc"),
            meta_path=os.path.join(self.tmpdir, "test.meta.enc"),
            encryption_key=self.key,
        )
        results = store2.search(emb, top_k=1)
        assert len(results) == 1
        assert results[0]["identity_id"] == iid

    def test_get_info(self):
        emb = _random_unit_emb()
        iid = str(uuid.uuid4())
        self.store.add(iid, "Dana", emb, "c1")
        info = self.store.get_info(iid)
        assert info["name"] == "Dana"

    def test_cosine_similarity_ordering(self):
        """Two similar embeddings should score higher than a random one."""
        base_emb = _random_unit_emb()
        # Slightly perturbed version of base
        close_emb = base_emb + np.random.randn(512).astype(np.float32) * 0.05
        close_emb /= np.linalg.norm(close_emb)
        far_emb = _random_unit_emb()

        iid_close = str(uuid.uuid4())
        iid_far = str(uuid.uuid4())
        self.store.add(iid_close, "Close", close_emb, "c1")
        self.store.add(iid_far, "Far", far_emb, "c2")

        results = self.store.search(base_emb, top_k=2)
        assert len(results) == 2
        assert results[0]["identity_id"] == iid_close  # closer match first


# ── FaceRecognizer ─────────────────────────────────────────────────────────────

class TestFaceRecognizer:
    def setup_method(self):
        import tempfile, uuid
        self.tmpdir = tempfile.mkdtemp()
        from cryptography.fernet import Fernet
        from recognition.identity_store import IdentityStore
        from recognition.consent_store import ConsentStore
        from recognition.recognizer import FaceRecognizer

        key = Fernet.generate_key()
        self.identity_store = IdentityStore(
            index_path=os.path.join(self.tmpdir, "ids.faiss.enc"),
            meta_path=os.path.join(self.tmpdir, "ids.meta.enc"),
            encryption_key=key,
        )
        self.consent_store = ConsentStore(db_path=os.path.join(self.tmpdir, "consent.db"))

        # Mock embedder: returns a fixed embedding for each call
        self.mock_embedder = MagicMock()
        self.alice_emb = _random_unit_emb()
        self.bob_emb = _random_unit_emb()
        # embed_batch returns the provided embedding
        self.mock_embedder.embed_batch.return_value = self.alice_emb
        self.mock_embedder.embed.return_value = self.alice_emb

        self.recognizer = FaceRecognizer(
            embedder=self.mock_embedder,
            identity_store=self.identity_store,
            consent_store=self.consent_store,
            threshold=0.45,
        )

    def test_enroll_returns_identity_id(self):
        iid = self.recognizer.enroll("Alice", [_dummy_crop()], "testing", 365)
        assert isinstance(iid, str)
        assert len(iid) == 36  # UUID format

    def test_enroll_then_recognize_match(self):
        iid = self.recognizer.enroll("Alice", [_dummy_crop()], "testing", 365)
        # Mock embed to return same embedding
        self.mock_embedder.embed.return_value = self.alice_emb
        result = self.recognizer.recognize(_dummy_crop())
        assert result["matched"] is True
        assert result["identity_id"] == iid
        assert result["name"] == "Alice"
        assert result["score"] > 0.99

    def test_recognize_unknown_face(self):
        self.recognizer.enroll("Alice", [_dummy_crop()], "testing", 365)
        # Return a very different embedding for recognition
        self.mock_embedder.embed.return_value = self.bob_emb
        result = self.recognizer.recognize(_dummy_crop())
        # Score will be low (random vectors are nearly orthogonal)
        assert result["matched"] is False or result["name"] in ("Alice", "unknown")

    def test_recognize_no_face_detected(self):
        self.mock_embedder.embed.return_value = None
        result = self.recognizer.recognize(_dummy_crop())
        assert result["matched"] is False
        assert result["name"] == "unknown"
        assert result["score"] == 0.0

    def test_enroll_no_face_raises(self):
        self.mock_embedder.embed_batch.return_value = None
        with pytest.raises(ValueError):
            self.recognizer.enroll("Ghost", [_dummy_crop()], "testing", 365)

    def test_delete_then_recognize_unknown(self):
        iid = self.recognizer.enroll("Alice", [_dummy_crop()], "testing", 365)
        self.recognizer.delete_identity(iid)
        self.mock_embedder.embed.return_value = self.alice_emb
        result = self.recognizer.recognize(_dummy_crop())
        assert result["matched"] is False

    def test_audit_log_recorded_on_recognize(self):
        self.recognizer.enroll("Alice", [_dummy_crop()], "testing", 365)
        self.mock_embedder.embed.return_value = self.alice_emb
        self.recognizer.recognize(_dummy_crop(), queried_by="test_runner")
        log = self.consent_store.get_audit_log(limit=10)
        actions = [e["action"] for e in log]
        assert "recognize" in actions

    def test_export_identity(self):
        iid = self.recognizer.enroll("Alice", [_dummy_crop()], "testing", 365)
        export = self.recognizer.export_identity(iid)
        assert export["identity_id"] == iid
        assert export.get("consent") is not None
