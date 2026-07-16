"""
api/routes/identities.py
=========================
Identity management endpoints (admin-only).

POST   /identities              Enroll a new identity (multipart)
GET    /identities              List all enrolled identities
GET    /identities/{id}         Get identity info
PATCH  /identities/{id}         Update name / re-enroll
DELETE /identities/{id}         Delete identity (GDPR right-to-erasure)
GET    /identities/{id}/export  DSAR data export
DELETE /identities/bulk         Bulk delete
"""

from __future__ import annotations

import logging
from typing import List

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status

from api.auth import require_role
from api.rate_limit import limiter
from api.schemas import (
    BulkDeleteRequest,
    BulkDeleteResponse,
    EnrollResponse,
    ExportResponse,
    IdentityRecord,
    UpdateIdentityRequest,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/identities", tags=["identities"])


def _decode_image(file_bytes: bytes) -> np.ndarray:
    """Decode uploaded image bytes to BGR numpy array."""
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Could not decode image. Supported formats: JPEG, PNG, BMP.",
        )
    return img


def _get_recognizer(request: Request):
    rec = getattr(request.app.state, "recognizer", None)
    if rec is None:
        raise HTTPException(status_code=503, detail="Recognizer not initialised.")
    return rec


# ── Enroll ────────────────────────────────────────────────────────────────────

@router.post("", status_code=status.HTTP_201_CREATED, response_model=EnrollResponse)
@limiter.limit("10/minute")
async def enroll_identity(
    request: Request,
    name: str = Form(..., description="Display name of the person being enrolled."),
    purpose: str = Form(..., description="Why this face is being enrolled."),
    retention_days: int = Form(365, ge=1, le=3650, description="Data retention period in days."),
    images: List[UploadFile] = File(..., description="1–5 face images (JPEG/PNG)."),
    principal: dict = Depends(require_role("admin")),
):
    """
    Enroll a new identity with 1–5 reference face images.

    Consent is recorded BEFORE any embedding is stored.
    """
    if not 1 <= len(images) <= 5:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Provide between 1 and 5 face images.",
        )

    crops = []
    for upload in images:
        raw = await upload.read()
        crops.append(_decode_image(raw))

    recognizer = _get_recognizer(request)
    try:
        identity_id = recognizer.enroll(
            name=name,
            face_crops=crops,
            purpose=purpose,
            retention_days=retention_days,
            enrolled_by=principal["name"] or principal["key"][:12],
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))

    info = recognizer.get_identity_info(identity_id)
    return EnrollResponse(
        identity_id=identity_id,
        name=name,
        embedding_count=len(crops),
        consent_id=info.get("consent_id", "") if info else "",
    )


# ── List all ──────────────────────────────────────────────────────────────────

@router.get("", response_model=List[IdentityRecord])
async def list_identities(
    request: Request,
    principal: dict = Depends(require_role("admin")),
):
    """List all enrolled identities (metadata only, no embeddings)."""
    recognizer = _get_recognizer(request)
    identities = recognizer.list_identities()
    return [
        IdentityRecord(
            identity_id=i["identity_id"],
            name=i["name"],
            consent_id=i.get("consent_id", ""),
            created_at=i.get("created_at", ""),
        )
        for i in identities
    ]


# ── Get one ───────────────────────────────────────────────────────────────────

@router.get("/{identity_id}", response_model=IdentityRecord)
async def get_identity(
    identity_id: str,
    request: Request,
    principal: dict = Depends(require_role("admin")),
):
    recognizer = _get_recognizer(request)
    info = recognizer.get_identity_info(identity_id)
    if info is None:
        raise HTTPException(status_code=404, detail=f"Identity '{identity_id}' not found.")
    return IdentityRecord(
        identity_id=info["identity_id"],
        name=info["name"],
        consent_id=info.get("consent_id", ""),
        created_at=info.get("created_at", ""),
    )


# ── Update ────────────────────────────────────────────────────────────────────

@router.patch("/{identity_id}")
async def update_identity(
    identity_id: str,
    request: Request,
    name: str = Form(None),
    images: List[UploadFile] = File(None),
    principal: dict = Depends(require_role("admin")),
):
    """Update name and/or re-enroll face images for an existing identity."""
    crops = None
    if images:
        if len(images) > 5:
            raise HTTPException(status_code=422, detail="Maximum 5 images allowed.")
        crops = []
        for upload in images:
            raw = await upload.read()
            crops.append(_decode_image(raw))

    recognizer = _get_recognizer(request)
    try:
        updated = recognizer.update_identity(
            identity_id=identity_id,
            name=name,
            face_crops=crops,
            updated_by=principal["name"] or principal["key"][:12],
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    if not updated:
        raise HTTPException(status_code=404, detail=f"Identity '{identity_id}' not found.")
    return {"message": "Identity updated.", "identity_id": identity_id}


# ── Delete ────────────────────────────────────────────────────────────────────

@router.delete("/{identity_id}", status_code=status.HTTP_200_OK)
async def delete_identity(
    identity_id: str,
    request: Request,
    principal: dict = Depends(require_role("admin")),
):
    """
    Delete an identity from the vector store and consent store.

    Satisfies GDPR Article 17 (right to erasure) within a single request.
    """
    recognizer = _get_recognizer(request)
    deleted = recognizer.delete_identity(
        identity_id=identity_id,
        deleted_by=principal["name"] or principal["key"][:12],
    )
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Identity '{identity_id}' not found.")
    return {"message": "Identity deleted.", "identity_id": identity_id}


# ── DSAR Export ───────────────────────────────────────────────────────────────

@router.get("/{identity_id}/export", response_model=ExportResponse)
async def export_identity(
    identity_id: str,
    request: Request,
    principal: dict = Depends(require_role("admin")),
):
    """
    Data Subject Access Request (DSAR) export.

    Returns all data stored for this identity: consent record and audit log.
    Does NOT return raw embeddings.
    """
    recognizer = _get_recognizer(request)
    if recognizer.get_identity_info(identity_id) is None:
        raise HTTPException(status_code=404, detail=f"Identity '{identity_id}' not found.")
    export = recognizer.export_identity(
        identity_id=identity_id,
        exported_by=principal["name"] or principal["key"][:12],
    )
    return ExportResponse(
        identity_id=export["identity_id"],
        consent=export.get("consent"),
        audit_log=export.get("audit_log", []),
        identity_info=export.get("identity_info"),
        exported_at=export.get("exported_at", ""),
    )


# ── Bulk Delete ───────────────────────────────────────────────────────────────

@router.delete("/bulk/delete", response_model=BulkDeleteResponse)
async def bulk_delete(
    request: Request,
    body: BulkDeleteRequest,
    principal: dict = Depends(require_role("admin")),
):
    """Bulk delete a list of identities by ID."""
    recognizer = _get_recognizer(request)
    deleted = []
    not_found = []
    for identity_id in body.identity_ids:
        ok = recognizer.delete_identity(
            identity_id=identity_id,
            deleted_by=principal["name"] or principal["key"][:12],
        )
        (deleted if ok else not_found).append(identity_id)
    return BulkDeleteResponse(deleted=deleted, not_found=not_found, total_deleted=len(deleted))
