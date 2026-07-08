"""
tests/test_integration.py
==========================
Integration tests for the full face tracking pipeline.

These tests wire all modules together and verify:
  - The full detect → track → visualize → log chain runs on a synthetic
    image sequence without crashing.
  - Log rows are written for each frame with track detections.
  - Visualizer produces a frame with the same shape as the input.
  - Pipeline handles an all-black (no-face) sequence gracefully.

Note: these tests use real model weights (downloaded automatically) so
they are slower than unit tests.  Mark them with -m integration if you
want to skip on CI without GPU.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _black_frame(h: int = 240, w: int = 320) -> np.ndarray:
    return np.zeros((h, w, 3), dtype=np.uint8)


def _noise_frame(h: int = 240, w: int = 320) -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.integers(0, 255, (h, w, 3), dtype=np.uint8)


def _make_synthetic_sequence(n: int = 10, h: int = 240, w: int = 320):
    """Generate a sequence of plain dark frames (no faces expected)."""
    return [_black_frame(h, w) for _ in range(n)]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def detector():
    from detector.yolo_face_detector import YOLOFaceDetector
    return YOLOFaceDetector(
        weights_path="weights/yolov8n-face.pt",
        fallback_weights="yolov8n.pt",
        conf_threshold=0.45,
        warmup_runs=1,
    )


@pytest.fixture(scope="module")
def tracker():
    from tracker.byte_tracker_wrapper import FaceTracker
    return FaceTracker(track_thresh=0.3, match_thresh=0.8)


@pytest.fixture(scope="module")
def visualizer():
    from visualizer.overlay import Visualizer
    return Visualizer(show_fps=False, corner_style=True)


@pytest.fixture()
def session_logger(tmp_path):
    from logger.session_logger import SessionLogger
    lg = SessionLogger(
        output_dir=str(tmp_path / "logs"),
        screenshots_dir=str(tmp_path / "screenshots"),
        flush_interval=5,
        enabled=True,
    ).start()
    yield lg
    lg.close()


# ---------------------------------------------------------------------------
# Integration Tests
# ---------------------------------------------------------------------------

class TestFullPipelineNoFaces:
    """Full pipeline on frames with no faces — verify no crashes."""

    def test_pipeline_runs_without_crash(self, detector, tracker, visualizer, session_logger):
        frames = _make_synthetic_sequence(n=10)
        for i, frame in enumerate(frames):
            dets = detector.detect(frame)
            tracks = tracker.update(dets, frame)
            visualizer.draw_tracks(frame, tracks)
            session_logger.log_frame(i, time.time(), tracks)
        # No assertion needed — reaching here means no crash

    def test_frame_shape_preserved(self, detector, tracker, visualizer, session_logger):
        """Visualizer must not change the frame dimensions."""
        frame = _black_frame(h=480, w=640)
        original_shape = frame.shape
        dets = detector.detect(frame)
        tracks = tracker.update(dets, frame)
        visualizer.draw_tracks(frame, tracks)
        assert frame.shape == original_shape

    def test_no_face_produces_empty_log(self, detector, tracker, session_logger):
        """With all-black frames, expect 0 or near-0 logged rows."""
        frames = _make_synthetic_sequence(n=5)
        for i, frame in enumerate(frames):
            dets = detector.detect(frame)
            tracks = tracker.update(dets, frame)
            session_logger.log_frame(i, time.time(), tracks)
        time.sleep(0.5)  # let writer thread flush
        # Rows should be 0 (no detections) — or very low if model has false positives
        assert session_logger.total_rows < 5, (
            f"Expected <5 log rows on blank frames, got {session_logger.total_rows}"
        )


class TestVisualizerIntegration:

    def test_draw_tracks_does_not_crash(self, visualizer):
        frame = _black_frame()
        fake_tracks = [
            {"track_id": 1, "bbox": [10.0, 10.0, 80.0, 90.0], "confidence": 0.85, "age": 3},
            {"track_id": 2, "bbox": [120.0, 50.0, 200.0, 150.0], "confidence": 0.72, "age": 1},
        ]
        result = visualizer.draw_tracks(frame, fake_tracks)
        assert result is frame  # in-place modification, same object

    def test_draw_detections_does_not_crash(self, visualizer):
        frame = _black_frame()
        fake_dets = [
            {"bbox": [30.0, 30.0, 100.0, 120.0], "confidence": 0.88},
        ]
        result = visualizer.draw_detections(frame, fake_dets)
        assert result is frame

    def test_hud_does_not_crash(self, visualizer):
        frame = _black_frame(h=480, w=640)
        visualizer.draw_hud(
            frame, fps=25.3, frame_id=100, track_count=2,
            conf_threshold=0.45, logging_active=True,
        )

    def test_out_of_bounds_bbox_clipped(self, visualizer):
        """BBoxes outside frame bounds should not raise."""
        frame = _black_frame(h=240, w=320)
        fake_tracks = [
            {"track_id": 1, "bbox": [-50.0, -50.0, 400.0, 300.0], "confidence": 0.9, "age": 1},
        ]
        visualizer.draw_tracks(frame, fake_tracks)  # must not crash


class TestLoggerIntegration:

    def test_log_rows_count_with_fake_tracks(self, session_logger):
        """2 tracks × 5 frames = 10 log rows."""
        fake_tracks = [
            {"track_id": 1, "bbox": [10.0, 10.0, 80.0, 90.0], "confidence": 0.9, "age": 1},
            {"track_id": 2, "bbox": [200.0, 10.0, 280.0, 90.0], "confidence": 0.8, "age": 1},
        ]
        for i in range(5):
            session_logger.log_frame(i, time.time(), fake_tracks)
        time.sleep(0.5)
        session_logger.close()
        assert session_logger.total_rows == 10

    def test_screenshot_saved_to_correct_dir(self, session_logger, tmp_path):
        frame = _black_frame(h=480, w=640)
        path = session_logger.save_screenshot(frame, frame_id=99)
        assert path is not None
        assert Path(path).exists()
        assert "screenshot" in Path(path).name
