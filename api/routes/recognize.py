"""
api/routes/recognize.py
========================
POST /recognize — identify a face from an uploaded image.

Rate limited to 60 requests/minute per API key.
Accessible to both 'admin' and 'user' roles.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status

from api.auth import require_role
from api.rate_limit import limiter
from api.schemas import RecognizeResponse, Candidate

logger = logging.getLogger(__name__)
router = APIRouter(tags=["recognition"])


def _decode_image(file_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Could not decode image. Supported formats: JPEG, PNG, BMP.",
        )
    return img


@router.post("/recognize", response_model=RecognizeResponse)
@limiter.limit("60/minute")
async def recognize_face(
    request: Request,
    image: UploadFile = File(..., description="Face crop image (JPEG/PNG)."),
    principal: dict = Depends(require_role("user")),
):
    """
    Recognize a face from an uploaded image.

    Returns the matched identity name and confidence score, or 'unknown'
    if the face does not match any enrolled identity above the threshold.
    """
    raw = await image.read()
    crop = _decode_image(raw)

    recognizer = getattr(request.app.state, "recognizer", None)
    if recognizer is None:
        raise HTTPException(status_code=503, detail="Recognizer not initialised.")

    result = recognizer.recognize(
        face_crop=crop,
        queried_by=principal.get("name") or principal["key"][:12],
    )

    return RecognizeResponse(
        matched=result["matched"],
        identity_id=result.get("identity_id"),
        name=result.get("name", "unknown"),
        score=result.get("score", 0.0),
        candidates=[
            Candidate(**c) for c in result.get("candidates", [])
        ],
    )
