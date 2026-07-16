"""
tests/test_api_auth.py
=======================
Security tests: authentication and RBAC enforcement.
Uses FastAPI TestClient with a fully-mocked recognizer (no model loaded).
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

ADMIN_KEY = "sk-admin-testkey-admin123"
USER_KEY  = "sk-user-testkey-user456"

_TEST_KEYS = {
    ADMIN_KEY: {"role": "admin", "name": "Test Admin"},
    USER_KEY:  {"role": "user",  "name": "Test User"},
}


@pytest.fixture(autouse=True)
def _clear_auth_cache():
    """Clear lru_cache between tests so key files are re-read."""
    from api import auth as auth_module
    auth_module._load_keys.cache_clear()
    yield
    auth_module._load_keys.cache_clear()


@pytest.fixture
def client():
    """Create a TestClient with test API keys and a mock recognizer."""
    from api import auth as auth_module
    from api.app import create_app

    tmpdir = tempfile.mkdtemp()
    keys_path = Path(tmpdir) / "api_keys.yaml"
    keys_path.write_text(yaml.dump({"keys": _TEST_KEYS}))

    orig = auth_module._KEYS_FILE
    auth_module._KEYS_FILE = keys_path
    auth_module._load_keys.cache_clear()

    app = create_app()

    # Inject mock recognizer so no model is loaded
    mock_rec = MagicMock()
    mock_rec.list_identities.return_value = []
    mock_rec.recognize.return_value = {
        "matched": False, "identity_id": None,
        "name": "unknown", "score": 0.0, "candidates": [],
    }
    mock_rec.get_identity_info.return_value = None
    mock_rec.delete_identity.return_value = False
    app.state.recognizer = mock_rec

    with TestClient(app) as c:
        yield c

    auth_module._KEYS_FILE = orig
    auth_module._load_keys.cache_clear()


# ── Authentication ────────────────────────────────────────────────────────────

class TestAuthentication:
    def test_no_key_returns_401(self, client):
        assert client.get("/identities").status_code == 401

    def test_invalid_key_returns_401(self, client):
        assert client.get(
            "/identities", headers={"X-API-Key": "bad-key"}
        ).status_code == 401

    def test_admin_key_on_admin_endpoint_200(self, client):
        assert client.get(
            "/identities", headers={"X-API-Key": ADMIN_KEY}
        ).status_code == 200

    def test_user_key_on_admin_endpoint_403(self, client):
        assert client.get(
            "/identities", headers={"X-API-Key": USER_KEY}
        ).status_code == 403

    def test_user_key_on_recognize_200(self, client):
        img = np.zeros((10, 10, 3), dtype=np.uint8)
        _, buf = cv2.imencode(".jpg", img)
        resp = client.post(
            "/recognize",
            headers={"X-API-Key": USER_KEY},
            files={"image": ("face.jpg", buf.tobytes(), "image/jpeg")},
        )
        assert resp.status_code == 200

    def test_admin_key_on_recognize_200(self, client):
        img = np.zeros((10, 10, 3), dtype=np.uint8)
        _, buf = cv2.imencode(".jpg", img)
        resp = client.post(
            "/recognize",
            headers={"X-API-Key": ADMIN_KEY},
            files={"image": ("face.jpg", buf.tobytes(), "image/jpeg")},
        )
        assert resp.status_code == 200

    def test_health_no_auth_required(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"


# ── RBAC ─────────────────────────────────────────────────────────────────────

class TestRBAC:
    def test_user_cannot_delete_403(self, client):
        assert client.delete(
            "/identities/some-id", headers={"X-API-Key": USER_KEY}
        ).status_code == 403

    def test_user_cannot_export_403(self, client):
        assert client.get(
            "/identities/some-id/export", headers={"X-API-Key": USER_KEY}
        ).status_code == 403

    def test_admin_delete_nonexistent_404(self, client):
        assert client.delete(
            "/identities/nonexistent-id", headers={"X-API-Key": ADMIN_KEY}
        ).status_code == 404
