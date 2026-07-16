"""
recognition/consent_store.py
=============================
SQLite-backed consent records and audit log.

Tables
------
consents:
    One row per enrolled identity. Records who consented, when, for what
    purpose, and how long the data may be retained.

audit_log:
    Append-only log of every recognition, enrollment, deletion, and export
    action.  Does NOT store raw embeddings or face images.

Design notes
------------
- Stored in a separate SQLite file from the FAISS index so that the audit
  trail persists even if the vector store is purged or rotated.
- Thread-safe: every method opens its own connection with check_same_thread=False
  and uses WAL journal mode for concurrent read safety.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class ConsentStore:
    """
    Manages consent records and audit log in SQLite.

    Parameters
    ----------
    db_path:
        Path to the SQLite database file.  Created automatically if it
        does not exist.
    """

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()
        logger.info("ConsentStore ready at %s", self._db_path)

    # ------------------------------------------------------------------
    # Consent management
    # ------------------------------------------------------------------

    def record_consent(
        self,
        identity_id: str,
        name: str,
        purpose: str,
        retention_days: int,
        enrolled_by: str = "admin",
    ) -> str:
        """
        Record explicit consent before any biometric data is stored.

        Parameters
        ----------
        identity_id:
            The UUID of the identity being enrolled.
        name:
            Display name of the data subject.
        purpose:
            Plain-text description of why the face is being enrolled.
        retention_days:
            Number of days after which the data must be deleted.
        enrolled_by:
            API key name or username who performed the enrollment.

        Returns
        -------
        The consent record UUID (``consent_id``).
        """
        consent_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc)
        expires_at = now + timedelta(days=retention_days)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO consents
                    (id, identity_id, name, purpose, retention_days,
                     enrolled_by, consented_at, expires_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    consent_id, identity_id, name, purpose, retention_days,
                    enrolled_by,
                    now.isoformat(),
                    expires_at.isoformat(),
                ),
            )
        logger.info(
            "Consent recorded: identity=%s name='%s' retention=%d days",
            identity_id, name, retention_days,
        )
        return consent_id

    def is_expired(self, identity_id: str) -> bool:
        """Return True if this identity's retention period has elapsed."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT expires_at FROM consents WHERE identity_id = ? ORDER BY consented_at DESC LIMIT 1",
                (identity_id,),
            ).fetchone()
        if row is None:
            return True  # no consent record = treat as expired
        try:
            expires_at = datetime.fromisoformat(row[0])
            if expires_at.tzinfo is None:
                expires_at = expires_at.replace(tzinfo=timezone.utc)
            return datetime.now(timezone.utc) > expires_at
        except Exception:
            return True

    def get_consent(self, identity_id: str) -> Optional[dict]:
        """Return the most recent consent record for an identity."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, identity_id, name, purpose, retention_days,
                       enrolled_by, consented_at, expires_at
                FROM consents
                WHERE identity_id = ?
                ORDER BY consented_at DESC LIMIT 1
                """,
                (identity_id,),
            ).fetchone()
        if row is None:
            return None
        keys = ["consent_id", "identity_id", "name", "purpose", "retention_days",
                "enrolled_by", "consented_at", "expires_at"]
        return dict(zip(keys, row))

    def delete_identity(self, identity_id: str) -> int:
        """
        Remove all consent records for an identity.

        Returns the number of rows deleted.
        """
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM consents WHERE identity_id = ?", (identity_id,)
            )
            deleted = cursor.rowcount
        logger.info("ConsentStore: deleted %d consent row(s) for identity=%s", deleted, identity_id)
        return deleted

    def list_expired(self) -> List[str]:
        """Return a list of identity_ids whose retention period has elapsed."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT identity_id FROM consents WHERE expires_at < ?",
                (now,),
            ).fetchall()
        return [r[0] for r in rows]

    # ------------------------------------------------------------------
    # Audit log
    # ------------------------------------------------------------------

    def log_action(
        self,
        action: str,
        identity_id: Optional[str],
        queried_by: str,
        result_summary: str,
        metadata: Optional[dict] = None,
    ) -> None:
        """
        Append an audit log entry.

        Parameters
        ----------
        action:
            One of: ``enroll``, ``recognize``, ``delete``, ``export``,
            ``update``, ``bulk_delete``.
        identity_id:
            The identity involved (may be None for failed recognitions).
        queried_by:
            API key name or source identifier.
        result_summary:
            Human-readable outcome (no raw biometric data).
        metadata:
            Optional extra context (e.g. ``{"score": 0.87}``).
        """
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_log
                    (id, action, identity_id, queried_by, result_summary, metadata_json, ts)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    action,
                    identity_id,
                    queried_by,
                    result_summary,
                    json.dumps(metadata) if metadata else None,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )

    def get_audit_log(
        self,
        identity_id: Optional[str] = None,
        limit: int = 100,
    ) -> List[dict]:
        """Return recent audit log entries, optionally filtered by identity."""
        with self._connect() as conn:
            if identity_id:
                rows = conn.execute(
                    """
                    SELECT id, action, identity_id, queried_by, result_summary, metadata_json, ts
                    FROM audit_log
                    WHERE identity_id = ?
                    ORDER BY ts DESC LIMIT ?
                    """,
                    (identity_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, action, identity_id, queried_by, result_summary, metadata_json, ts
                    FROM audit_log ORDER BY ts DESC LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        keys = ["log_id", "action", "identity_id", "queried_by", "result_summary", "metadata", "ts"]
        return [dict(zip(keys, r)) for r in rows]

    # ------------------------------------------------------------------
    # DSAR export
    # ------------------------------------------------------------------

    def get_export(self, identity_id: str) -> dict:
        """
        Return all stored data for a given identity (DSAR support).

        Returns a dict with ``consent`` and ``audit_log`` keys.
        """
        consent = self.get_consent(identity_id)
        audit = self.get_audit_log(identity_id=identity_id, limit=1000)
        return {
            "identity_id": identity_id,
            "consent": consent,
            "audit_log": audit,
            "exported_at": datetime.now(timezone.utc).isoformat(),
        }

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS consents (
                    id            TEXT PRIMARY KEY,
                    identity_id   TEXT NOT NULL,
                    name          TEXT NOT NULL,
                    purpose       TEXT NOT NULL,
                    retention_days INTEGER NOT NULL,
                    enrolled_by   TEXT NOT NULL,
                    consented_at  TEXT NOT NULL,
                    expires_at    TEXT NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_consent_identity ON consents(identity_id)")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS audit_log (
                    id             TEXT PRIMARY KEY,
                    action         TEXT NOT NULL,
                    identity_id    TEXT,
                    queried_by     TEXT NOT NULL,
                    result_summary TEXT,
                    metadata_json  TEXT,
                    ts             TEXT NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_audit_identity ON audit_log(identity_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit_log(ts)")

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn
