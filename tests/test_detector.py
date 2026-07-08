"""
tests/test_detector.py
=======================
Unit tests for the YOLOFaceDetector.

These tests do NOT require a GPU or a face-specific model — they rely on
the standard yolov8n.pt (COCO) which Ultralytics downloads automatically,
and use synthetic images to verify output format contracts.
"""

from __future__ import annotations

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_frame(height: int = 480, width: int = 640, fill: int = 128) -> np.ndarray:
    """Return a solid-colour BGR frame (no faces)."""
    return np.full((height, width, 3), fill, dtype=np.uint8)


def _make_face_frame() -> np.ndarray:
    """
    Return a frame with a simple pale oval that approximates a face region.
    This won't produce real detections but validates that the detector
    handles any frame without crashing.
    """
    import cv2
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # Draw a flesh-toned ellipse (very rough face proxy)
    cv2.ellipse(frame, (320, 240), (80, 100), 0, 0, 360, (140, 170, 210), -1)
    return frame


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestYOLOFaceDetectorFormat:
    """Validate the output *format* of the detector (not accuracy)."""

    @pytest.fixture(scope="class")
    def detector(self):
        """Create one detector instance shared across format tests."""
        from detector.yolo_face_detector import YOLOFaceDetector
        return YOLOFaceDetector(
            weights_path="weights/yolov8n-face.pt",
            fallback_weights="yolov8n.pt",
            conf_threshold=0.45,
            warmup_runs=1,
        )

    def test_returns_list(self, detector):
        frame = _make_frame()
        result = detector.detect(frame)
        assert isinstance(result, list), "detect() must return a list"

    def test_empty_frame_no_crash(self, detector):
        frame = _make_frame(fill=0)   # black frame — no faces
        result = detector.detect(frame)
        assert isinstance(result, list)

    def test_detection_dict_keys(self, detector):
        """Each detection must have 'bbox' and 'confidence' keys."""
        frame = _make_face_frame()
        result = detector.detect(frame)
        for det in result:
            assert "bbox" in det, "Detection missing 'bbox'"
            assert "confidence" in det, "Detection missing 'confidence'"

    def test_bbox_is_four_numbers(self, detector):
        frame = _make_face_frame()
        result = detector.detect(frame)
        for det in result:
            bbox = det["bbox"]
            assert len(bbox) == 4, f"bbox must have 4 elements, got {len(bbox)}"
            x1, y1, x2, y2 = bbox
            assert x2 > x1, "x2 must be > x1"
            assert y2 > y1, "y2 must be > y1"

    def test_confidence_in_range(self, detector):
        frame = _make_face_frame()
        result = detector.detect(frame)
        for det in result:
            c = det["confidence"]
            assert 0.0 <= c <= 1.0, f"confidence {c} out of range [0, 1]"

    def test_bbox_within_frame_bounds(self, detector):
        h, w = 480, 640
        frame = _make_face_frame()
        result = detector.detect(frame)
        for det in result:
            x1, y1, x2, y2 = det["bbox"]
            assert x1 >= 0 and y1 >= 0, "bbox x1/y1 must be >= 0"
            assert x2 <= w and y2 <= h, f"bbox ({x2},{y2}) out of frame ({w},{h})"

    def test_various_frame_sizes(self, detector):
        """Detector must handle non-standard frame sizes without crashing."""
        for h, w in [(240, 320), (720, 1280), (100, 200)]:
            frame = _make_frame(height=h, width=w)
            result = detector.detect(frame)
            assert isinstance(result, list)


class TestYOLOFaceDetectorConfig:
    """Test configuration and threshold mechanics."""

    def test_set_conf_threshold(self):
        from detector.yolo_face_detector import YOLOFaceDetector
        det = YOLOFaceDetector(conf_threshold=0.5, warmup_runs=0)
        det.set_conf_threshold(0.75)
        assert det.conf_threshold == pytest.approx(0.75)

    def test_conf_threshold_clamp_high(self):
        from detector.yolo_face_detector import YOLOFaceDetector
        det = YOLOFaceDetector(conf_threshold=0.5, warmup_runs=0)
        det.set_conf_threshold(1.5)  # above max
        assert det.conf_threshold <= 1.0

    def test_conf_threshold_clamp_low(self):
        from detector.yolo_face_detector import YOLOFaceDetector
        det = YOLOFaceDetector(conf_threshold=0.5, warmup_runs=0)
        det.set_conf_threshold(-0.1)  # below min
        assert det.conf_threshold >= 0.0

    def test_device_selection_auto(self):
        """Device selection should not raise."""
        from detector.yolo_face_detector import _select_device
        device = _select_device("auto")
        assert device in ("cpu", "cuda", "mps"), f"Unexpected device: {device}"

    def test_device_selection_explicit(self):
        from detector.yolo_face_detector import _select_device
        assert _select_device("cpu") == "cpu"
