"""
api/schemas.py
==============
Pydantic request/response models for the Face Recognition REST API.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ── Enrollment ────────────────────────────────────────────────────────────────

class EnrollResponse(BaseModel):
    identity_id: str
    name: str
    embedding_count: int
    consent_id: str
    message: str = "Identity enrolled successfully."


# ── Recognition ───────────────────────────────────────────────────────────────

class Candidate(BaseModel):
    identity_id: str
    name: str
    score: float


class RecognizeResponse(BaseModel):
    matched: bool
    identity_id: Optional[str] = None
    name: str = "unknown"
    score: float = 0.0
    candidates: List[Candidate] = Field(default_factory=list)


# ── Identity management ───────────────────────────────────────────────────────

class IdentityRecord(BaseModel):
    identity_id: str
    name: str
    consent_id: str
    created_at: str


class UpdateIdentityRequest(BaseModel):
    name: Optional[str] = None
    # New images are passed as multipart files, not JSON


class ExportResponse(BaseModel):
    identity_id: str
    consent: Optional[Dict[str, Any]] = None
    audit_log: List[Dict[str, Any]] = Field(default_factory=list)
    identity_info: Optional[Dict[str, Any]] = None
    exported_at: str


class BulkDeleteRequest(BaseModel):
    identity_ids: List[str] = Field(..., min_length=1)


class BulkDeleteResponse(BaseModel):
    deleted: List[str]
    not_found: List[str]
    total_deleted: int


# ── Error ─────────────────────────────────────────────────────────────────────

class ErrorResponse(BaseModel):
    detail: str
