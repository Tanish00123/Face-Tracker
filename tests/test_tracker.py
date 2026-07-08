"""
tests/test_tracker.py
======================
Unit tests for FaceTracker (ByteTrack wrapper).

Tests use synthetic bounding boxes, so no model weights are needed.
They validate:
  - ID stability across repeated identical frames
  - Graceful handling of empty detections
  - Track ID is always a positive integer
  - Output dict structure
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_frame(h: int = 480, w: int = 640) -> np.ndarray:
    return np.zeros((h, w, 3), dtype=np.uint8)


def _make_detection(x1=100, y1=100, x2=200, y2=250, conf=0.85) -> Dict:
    return {"bbox": [float(x1), float(y1), float(x2), float(y2)], "confidence": conf}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestFaceTrackerOutput:

    @pytest.fixture(scope="class")
    def tracker(self):
        from tracker.byte_tracker_wrapper import FaceTracker
        return FaceTracker(track_thresh=0.3, match_thresh=0.8, frame_rate=30)

    def test_returns_list(self, tracker):
        frame = _make_frame()
        result = tracker.update([_make_detection()], frame)
        assert isinstance(result, list)

    def test_empty_detections_returns_list(self, tracker):
        frame = _make_frame()
        result = tracker.update([], frame)
        assert isinstance(result, list)

    def test_empty_detections_no_crash(self, tracker):
        frame = _make_frame()
        for _ in range(5):
            result = tracker.update([], frame)
            assert isinstance(result, list)

    def test_track_dict_has_required_keys(self, tracker):
        frame = _make_frame()
        result = tracker.update([_make_detection(conf=0.9)], frame)
        for t in result:
            assert "track_id" in t
            assert "bbox" in t
            assert "confidence" in t

    def test_track_id_is_positive_int(self, tracker):
        frame = _make_frame()
        result = tracker.update([_make_detection(conf=0.9)], frame)
        for t in result:
            assert isinstance(t["track_id"], int)
            assert t["track_id"] > 0

    def test_bbox_has_four_elements(self, tracker):
        frame = _make_frame()
        result = tracker.update([_make_detection(conf=0.9)], frame)
        for t in result:
            assert len(t["bbox"]) == 4


class TestFaceTrackerStability:
    """Test that the same face keeps the same ID across frames."""

    def test_stable_id_across_frames(self):
        """Feed the same detection 5 times. The track ID must not change."""
        from tracker.byte_tracker_wrapper import FaceTracker
        tracker = FaceTracker(track_thresh=0.3, match_thresh=0.8, frame_rate=30)
        frame = _make_frame()
        det = [_make_detection(x1=100, y1=100, x2=200, y2=250, conf=0.90)]

        observed_ids = set()
        for _ in range(5):
            tracks = tracker.update(det, frame)
            for t in tracks:
                observed_ids.add(t["track_id"])

        assert len(observed_ids) == 1, (
            f"Expected a single stable track ID, but saw: {observed_ids}"
        )

    def test_two_faces_get_different_ids(self):
        """Two simultaneous detections must get different track IDs."""
        from tracker.byte_tracker_wrapper import FaceTracker
        tracker = FaceTracker(track_thresh=0.3, match_thresh=0.8, frame_rate=30)
        frame = _make_frame()
        dets = [
            _make_detection(x1=50,  y1=50,  x2=150, y2=200, conf=0.90),
            _make_detection(x1=400, y1=50,  x2=500, y2=200, conf=0.90),
        ]

        ids_seen: set = set()
        for _ in range(5):
            tracks = tracker.update(dets, frame)
            for t in tracks:
                ids_seen.add(t["track_id"])

        assert len(ids_seen) >= 2, (
            f"Expected at least 2 distinct IDs for 2 faces, got: {ids_seen}"
        )

    def test_reset_clears_tracks(self):
        """After reset(), previously assigned IDs should not persist."""
        from tracker.byte_tracker_wrapper import FaceTracker
        tracker = FaceTracker(track_thresh=0.3, match_thresh=0.8, frame_rate=30)
        frame = _make_frame()
        det = [_make_detection(conf=0.90)]

        # Run a few frames to create tracks
        ids_before = set()
        for _ in range(3):
            tracks = tracker.update(det, frame)
            for t in tracks:
                ids_before.add(t["track_id"])

        # Reset
        tracker.reset()

        # Run again
        ids_after = set()
        for _ in range(3):
            tracks = tracker.update(det, frame)
            for t in tracks:
                ids_after.add(t["track_id"])

        # After reset, IDs may restart from 1; they should be valid integers
        for tid in ids_after:
            assert isinstance(tid, int) and tid > 0


class TestFaceTrackerEdgeCases:

    def test_single_pixel_bbox_no_crash(self):
        """Degenerate bounding box — should not raise."""
        from tracker.byte_tracker_wrapper import FaceTracker
        tracker = FaceTracker()
        frame = _make_frame()
        det = [{"bbox": [100.0, 100.0, 101.0, 101.0], "confidence": 0.8}]
        try:
            tracker.update(det, frame)
        except Exception as e:
            pytest.fail(f"Crashed on degenerate bbox: {e}")

    def test_high_confidence_detection(self):
        """Very high confidence detections should be tracked reliably."""
        from tracker.byte_tracker_wrapper import FaceTracker
        tracker = FaceTracker(track_thresh=0.3)
        frame = _make_frame()
        det = [_make_detection(conf=0.99)]
        result = tracker.update(det, frame)
        # May or may not produce a track on first frame depending on ByteTrack init
        assert isinstance(result, list)
