"""
detector/yolo_face_detector.py
==============================
YOLOv8-based face detection wrapper.

Supports any YOLO checkpoint: face-specific models (e.g. yolov8n-face.pt
from akanametov/yolov8-face) or standard COCO models falling back to the
"person" class as a proxy when a face model is unavailable.

The detector:
  - Runs warm-up inferences at startup to avoid first-call latency spikes.
  - Internally resizes frames to `input_width` for inference speed, then
    rescales bounding boxes back to the original frame resolution.
  - Supports device auto-selection (CUDA → MPS → CPU).

Output format
-------------
Each detection is a dict::

    {"bbox": [x1, y1, x2, y2], "confidence": float}

where coordinates are in *original frame pixels*.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


def _select_device(device: str) -> str:
    """Resolve 'auto' to the best available backend."""
    if device != "auto":
        return device
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


class YOLOFaceDetector:
    """
    Face / person detector backed by Ultralytics YOLO.

    Parameters
    ----------
    weights_path:
        Path to ``.pt`` weights file.  Downloaded automatically if a name
        like ``'yolov8n.pt'`` is supplied and the file doesn't exist yet.
    fallback_weights:
        If *weights_path* does not exist, try this path instead (then fall
        back to downloading ``yolov8n.pt``).
    conf_threshold:
        Detection confidence floor.
    iou_threshold:
        Non-maximum suppression IoU threshold.
    device:
        Inference device — ``'cpu'``, ``'cuda'``, ``'mps'``, or ``'auto'``.
    input_width:
        Width (px) to resize frames to before inference.  Smaller = faster.
    classes:
        Class IDs to keep from YOLO output.  ``None`` = all classes.
    warmup_runs:
        Number of dummy inferences at init to warm up the model.
    """

    def __init__(
        self,
        weights_path: str = "weights/yolov8n-face.pt",
        fallback_weights: str = "yolov8n.pt",
        conf_threshold: float = 0.45,
        iou_threshold: float = 0.45,
        device: str = "auto",
        input_width: int = 640,
        classes: Optional[List[int]] = None,
        warmup_runs: int = 2,
    ) -> None:
        from ultralytics import YOLO

        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.input_width = input_width
        self.classes = classes
        self.device = _select_device(device)

        # Resolve weights path
        resolved = self._resolve_weights(weights_path, fallback_weights)
        logger.info("Loading YOLO model from %s on device=%s", resolved, self.device)
        self.model = YOLO(str(resolved))

        # Warm-up passes to amortise first-call overhead
        if warmup_runs > 0:
            dummy = np.zeros((480, 640, 3), dtype=np.uint8)
            for _ in range(warmup_runs):
                self.model.predict(
                    dummy, conf=self.conf_threshold, device=self.device,
                    verbose=False, iou=self.iou_threshold,
                )
            logger.info("Warm-up complete (%d runs).", warmup_runs)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, frame: np.ndarray) -> List[Dict]:
        """
        Run inference on *frame* and return face detections.

        Parameters
        ----------
        frame:
            BGR image as a NumPy array (H × W × 3).

        Returns
        -------
        List of dicts ``{"bbox": [x1,y1,x2,y2], "confidence": float}``.
        Coordinates are in the *original* frame's pixel space.
        """
        orig_h, orig_w = frame.shape[:2]

        # Resize for faster inference
        infer_frame, scale_x, scale_y = self._prepare(frame)

        results = self.model.predict(
            infer_frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False,
            classes=self.classes,
        )[0]

        detections = []
        if results.boxes is None or len(results.boxes) == 0:
            return detections

        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            # Rescale back to original frame dimensions
            x1 = max(0.0, x1 / scale_x)
            y1 = max(0.0, y1 / scale_y)
            x2 = min(float(orig_w), x2 / scale_x)
            y2 = min(float(orig_h), y2 / scale_y)
            detections.append({"bbox": [x1, y1, x2, y2], "confidence": conf})

        return detections

    def set_conf_threshold(self, value: float) -> None:
        """Dynamically update the confidence threshold (e.g. via live key input)."""
        value = max(0.0, min(1.0, value))
        self.conf_threshold = value
        logger.debug("Confidence threshold updated to %.2f", value)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _prepare(self, frame: np.ndarray):
        """
        Resize frame to inference width.

        Returns
        -------
        (resized_frame, scale_x, scale_y)
        """
        h, w = frame.shape[:2]
        if w == self.input_width:
            return frame, 1.0, 1.0
        scale = self.input_width / w
        new_h = max(1, int(h * scale))
        resized = np.ascontiguousarray(
            __import__("cv2").resize(frame, (self.input_width, new_h),
                                    interpolation=__import__("cv2").INTER_LINEAR)
        )
        return resized, scale, scale

    @staticmethod
    def _resolve_weights(primary: str, fallback: str) -> Path:
        """
        Resolve the weights file to use.

        Priority:
        1. primary path if it exists
        2. fallback path if it exists (let Ultralytics download it)
        3. "yolov8n.pt" as last resort (always downloadable)
        """
        p = Path(primary)
        if p.exists():
            return p
        logger.warning(
            "Weights not found at %s. Checking fallback: %s", primary, fallback
        )
        fb = Path(fallback)
        if fb.exists():
            return fb
        logger.warning(
            "Fallback weights not found at %s. "
            "Ultralytics will attempt to download yolov8n.pt automatically.",
            fallback,
        )
        # Return something ultralytics can download from its hub
        return Path("yolov8n.pt")
