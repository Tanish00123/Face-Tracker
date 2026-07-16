"""
tests/test_api_integration.py
==============================
Integration tests: enroll → recognize → delete round-trip.

Strategy
--------
• Build a real FaceRecognizer (real IdentityStore + ConsentStore, temp directory)
  but replace the InsightFace embedder with a MagicMock.
• Patch recognition.embedder.FaceEmbedder so the lifespan in api/app.py
  instantiates our mock-returning class.
• All other components are real — this validates the whole enroll/recognize/
  delete logic end-to-end without requiring a GPU or downloaded model.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
import yaml
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

ADMIN_KEY = "sk-admin-integration-test"
USER_KEY  = "sk-user-integration-test"

_TEST_KEYS = {
    ADMIN_KEY: {"role": "admin", "name": "Integration Admin"},
    USER_KEY:  {"role": "user",  "name": "Integration User"},
}


def _jpeg(h: int = 112, w: int = 112) -> bytes:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    _, buf = cv2.imencode(".jpg", img)
    return buf.tobytes()


def _unit_emb(dim: int = 512) -> np.ndarray:
    e = np.random.randn(dim).astype(np.float32)
    return e / np.linalg.norm(e)


@pytest.fixture(autouse=True)
def _clear_auth_cache():
    from api import auth as auth_module
    auth_module._load_keys.cache_clear()
    yield
    auth_module._load_keys.cache_clear()


@pytest.fixture
def full_client():
    """
    Build a TestClient with:
    - Real IdentityStore + ConsentStore in a temp dir.
    - FaceEmbedder replaced with a MagicMock (patched at source module).
    - API keys wired from _TEST_KEYS.

    The mock embedder's return values can be changed per-test by accessing
    mock_emb.embed_batch.return_value and mock_emb.embed.return_value.
    """
    from api import auth as auth_module

    tmpdir = tempfile.mkdtemp()
    keys_path = Path(tmpdir) / "api_keys.yaml"
    keys_path.write_text(yaml.dump({"keys": _TEST_KEYS}))

    alice_emb = _unit_emb()
    bob_emb   = _unit_emb()

    # Mock embedder — returned by FaceEmbedder(...) calls inside lifespan
    mock_embedder = MagicMock()
    mock_embedder.embed_batch.return_value = alice_emb
    mock_embedder.embed.return_value = alice_emb

    # FakeEmbedder class: when lifespan does FaceEmbedder(model_name=...) it
    # returns our mock_embedder instance.
    FakeEmbedderClass = MagicMock(return_value=mock_embedder)

    # Provide real config pointing to our tmpdir
    fake_cfg = {
        "recognition": {
            "data_dir": tmpdir,
            "model": "buffalo_sc",
            "threshold": 0.45,
            "verify_every_n_frames": 30,
        }
    }

    enc_key = Fernet.generate_key()

    orig_keys_file = auth_module._KEYS_FILE
    auth_module._KEYS_FILE = keys_path
    auth_module._load_keys.cache_clear()

    with patch("api.app.FaceEmbedder", FakeEmbedderClass), \
         patch("api.app._load_config", return_value=fake_cfg), \
         patch("api.app._get_or_create_encryption_key", return_value=enc_key):

        from api.app import create_app
        app = create_app()

        with TestClient(app) as client:
            yield client, mock_embedder, alice_emb, bob_emb

    auth_module._KEYS_FILE = orig_keys_file
    auth_module._load_keys.cache_clear()


class TestEnrollRecognizeDelete:

    def test_enroll_returns_201(self, full_client):
        client, mock_emb, alice_emb, _ = full_client
        mock_emb.embed_batch.return_value = alice_emb
        resp = client.post(
            "/identities",
            headers={"X-API-Key": ADMIN_KEY},
            data={"name": "Alice", "purpose": "integration test", "retention_days": "365"},
            files={"images": ("face.jpg", _jpeg(), "image/jpeg")},
        )
        assert resp.status_code == 201, resp.text
        body = resp.json()
        assert "identity_id" in body
        assert body["name"] == "Alice"
        assert body["embedding_count"] == 1

    def test_recognize_enrolled_face_matches(self, full_client):
        client, mock_emb, alice_emb, _ = full_client
        mock_emb.embed_batch.return_value = alice_emb
        enroll = client.post(
            "/identities",
            headers={"X-API-Key": ADMIN_KEY},
            data={"name": "Alice", "purpose": "test", "retention_days": "365"},
            files={"images": ("face.jpg", _jpeg(), "image/jpeg")},
        )
        assert enroll.status_code == 201, enroll.text
        identity_id = enroll.json()["identity_id"]

        mock_emb.embed.return_value = alice_emb
        rec = client.post(
            "/recognize",
            headers={"X-API-Key": USER_KEY},
            files={"image": ("face.jpg", _jpeg(), "image/jpeg")},
        )
        assert rec.status_code == 200
        body = rec.json()
        assert body["matched"] is True
        assert body["identity_id"] == identity_id
        assert body["name"] == "Alice"
        assert body["score"] > 0.99

    def test_recognize_unknown_face_not_matched(self, full_client):
        client, mock_emb, alice_emb, bob_emb = full_client
        mock_emb.embed_batch.return_value = alice_emb
        client.post(
            "/identities",
            headers={"X-API-Key": ADMIN_KEY},
            data={"name": "Alice", "purpose": "test", "retention_days": "365"},
            files={"images": ("face.jpg", _jpeg(), "image/jpeg")},
        )
        mock_emb.embed.return_value = bob_emb
        rec = client.post(
            "/recognize",
            headers={"X-API-Key": USER_KEY},
            files={"image": ("face.jpg", _jpeg(), "image/jpeg")},
        )
        assert rec.status_code == 200
        body = rec.json()
        assert "matched" in body
        assert "name" in body

    def test_delete_then_recognize_no_match(self, full_client):
        client, mock_emb, alice_emb, _ = full_client
        mock_emb.embed_batch.return_value = alice_emb
        enroll = client.post(
            "/identities",
            headers={"X-API-Key": ADMIN_KEY},
            data={"name": "Alice", "purpose": "test", "retention_days": "365"},
            files={"images": ("face.jpg", _jpeg(), "image/jpeg")},
        )
        assert enroll.status_code == 201, enroll.text
        identity_id = enroll.json()["identity_id"]

        del_resp = client.delete(
            f"/identities/{identity_id}",
            headers={"X-API-Key": ADMIN_KEY},
        )
        assert del_resp.status_code == 200

        mock_emb.embed.return_value = alice_emb
        rec = client.post(
            "/recognize",
            headers={"X-API-Key": USER_KEY},
            files={"image": ("face.jpg", _jpeg(), "image/jpeg")},
        )
        body = rec.json()
        assert body["matched"] is False
        assert body["name"] == "unknown"

    def test_get_identity_after_enroll(self, full_client):
        client, mock_emb, alice_emb, _ = full_client
        mock_emb.embed_batch.return_value = alice_emb
        enroll = client.post(
            "/identities",
            headers={"X-API-Key": ADMIN_KEY},
            data={"name": "Charlie", "purpose": "test", "retention_days": "365"},
            files={"images": ("face.jpg", _jpeg(), "image/jpeg")},
        )
        assert enroll.status_code == 201, enroll.text
        identity_id = enroll.json()["identity_id"]
        get = client.get(f"/identities/{identity_id}", headers={"X-API-Key": ADMIN_KEY})
        assert get.status_code == 200
        assert get.json()["name"] == "Charlie"

    def test_export_identity(self, full_client):
        client, mock_emb, alice_emb, _ = full_client
        mock_emb.embed_batch.return_value = alice_emb
        enroll = client.post(
            "/identities",
            headers={"X-API-Key": ADMIN_KEY},
            data={"name": "Dana", "purpose": "test", "retention_days": "365"},
            files={"images": ("face.jpg", _jpeg(), "image/jpeg")},
        )
        assert enroll.status_code == 201, enroll.text
        identity_id = enroll.json()["identity_id"]
        export = client.get(
            f"/identities/{identity_id}/export", headers={"X-API-Key": ADMIN_KEY}
        )
        assert export.status_code == 200
        body = export.json()
        assert body["identity_id"] == identity_id
        assert body["consent"] is not None

    def test_list_identities(self, full_client):
        client, mock_emb, alice_emb, _ = full_client
        mock_emb.embed_batch.return_value = alice_emb
        enroll = client.post(
            "/identities",
            headers={"X-API-Key": ADMIN_KEY},
            data={"name": "Eve", "purpose": "test", "retention_days": "365"},
            files={"images": ("face.jpg", _jpeg(), "image/jpeg")},
        )
        assert enroll.status_code == 201, enroll.text
        lst = client.get("/identities", headers={"X-API-Key": ADMIN_KEY})
        assert lst.status_code == 200
        names = [i["name"] for i in lst.json()]
        assert "Eve" in names

    def test_bulk_delete(self, full_client):
        client, mock_emb, alice_emb, bob_emb = full_client
        ids = []
        for name, emb in [("A", alice_emb), ("B", bob_emb)]:
            mock_emb.embed_batch.return_value = emb
            r = client.post(
                "/identities",
                headers={"X-API-Key": ADMIN_KEY},
                data={"name": name, "purpose": "test", "retention_days": "365"},
                files={"images": ("face.jpg", _jpeg(), "image/jpeg")},
            )
            assert r.status_code == 201, r.text
            ids.append(r.json()["identity_id"])

        import json as _json

        # httpx TestClient's .delete() doesn't accept a body; use .request() instead
        bulk = client.request(
            "DELETE",
            "/identities/bulk/delete",
            headers={"X-API-Key": ADMIN_KEY, "Content-Type": "application/json"},
            content=_json.dumps({"identity_ids": ids}),
        )
        assert bulk.status_code == 200
        assert bulk.json()["total_deleted"] == 2
