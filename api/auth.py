"""
api/auth.py
============
API key authentication and role-based access control (RBAC).

Keys are stored in ``api_keys.yaml`` (gitignored) with the format::

    keys:
      "sk-admin-your-secret-key":
        role: admin
        name: "Primary admin"
      "sk-user-your-secret-key":
        role: user
        name: "Read-only client"

Roles
-----
- ``admin``: can enroll, update, delete, export, and recognize
- ``user``:  can only recognize

Usage (in route handlers)
--------------------------
    from api.auth import require_role
    @router.post("/identities")
    async def enroll(principal=Depends(require_role("admin"))):
        ...
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Dict

import yaml
from fastapi import Depends, Header, HTTPException, status

logger = logging.getLogger(__name__)

_KEYS_FILE = Path("api_keys.yaml")


@lru_cache(maxsize=1)
def _load_keys() -> Dict[str, dict]:
    """Load and cache API keys from api_keys.yaml."""
    if not _KEYS_FILE.exists():
        logger.warning(
            "api_keys.yaml not found — creating default keys file. "
            "CHANGE THESE KEYS BEFORE ANY PRODUCTION USE."
        )
        _create_default_keys()
    with open(_KEYS_FILE, "r") as f:
        data = yaml.safe_load(f) or {}
    keys = data.get("keys", {})
    if not keys:
        raise RuntimeError("api_keys.yaml has no keys defined.")
    logger.info("Loaded %d API key(s)", len(keys))
    return keys


def _create_default_keys() -> None:
    """Write a template api_keys.yaml with randomly generated keys."""
    import secrets
    admin_key = "sk-admin-" + secrets.token_urlsafe(24)
    user_key = "sk-user-" + secrets.token_urlsafe(24)
    content = f"""# Face Recognition API Keys
# WARNING: This file is gitignored. Do NOT commit it.
# Rotate keys regularly and keep them secret.

keys:
  "{admin_key}":
    role: admin
    name: "Default admin"
  "{user_key}":
    role: user
    name: "Default user"
"""
    _KEYS_FILE.write_text(content, encoding="utf-8")
    logger.info("Generated default api_keys.yaml. Admin key: %s", admin_key)
    print(f"\n[AUTH] Generated API keys written to api_keys.yaml")
    print(f"[AUTH] Admin key: {admin_key}")
    print(f"[AUTH] User key:  {user_key}\n")


def _get_principal(x_api_key: str = Header(default=None, alias="X-API-Key")) -> dict:
    """FastAPI dependency: extract and validate the API key from the header."""
    if not x_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-API-Key header.",
        )
    keys = _load_keys()
    entry = keys.get(x_api_key)
    if entry is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key.",
        )
    return {"key": x_api_key, "role": entry.get("role", "user"), "name": entry.get("name", "")}


def require_role(required_role: str):
    """
    FastAPI dependency factory that enforces a minimum role.

    ``require_role("admin")`` → only admin keys pass.
    ``require_role("user")``  → both admin and user keys pass (admin > user).
    """
    role_hierarchy = {"user": 0, "admin": 1}

    def _check(principal: dict = Depends(_get_principal)) -> dict:
        caller_level = role_hierarchy.get(principal["role"], -1)
        required_level = role_hierarchy.get(required_role, 999)
        if caller_level < required_level:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Insufficient permissions. Required role: '{required_role}'.",
            )
        return principal

    return _check
