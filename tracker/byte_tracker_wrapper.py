"""
tracker/byte_tracker_wrapper.py
================================
Multi-face tracking using ByteTrack via the `boxmot` library.

ByteTrack uses IoU-based matching with low/high confidence thresholds,
which avoids the overhead of a separate Re-ID embedding network while
still maintaining robust track associations.

boxmot provides a clean, unified interface to ByteTrack, BoTSORT,
StrongSORT, etc., making it easy to swap algorithms later.

Output format
-------------
Each tracked object is a dict::

    {
        "track_id":  int,          # stable ID across frames
        "bbox":      [x1,y1,x2,y2],
        "confidence": float,
        "age":       int,          # frames since tracker was started
    }

boxmot TrackResults columns (v19+):
    [x1, y1, x2, y2, track_id, confidence, class_id, index]
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class FaceTracker:
    """
    Wraps boxmot's ByteTrack algorithm for face tracking.

    Parameters
    ----------
    track_thresh:
        Minimum detection confidence to start / maintain a high-confidence track.
    match_thresh:
        IoU threshold for detection-to-track association.
    frame_rate:
        Expected input FPS (used by Kalman filter velocity model).
    lost_patience:
        Number of frames to keep a lost track alive before deleting it.
    """

    def __init__(
        self,
        track_thresh: float = 0.45,
        match_thresh: float = 0.80,
        frame_rate: int = 30,
        lost_patience: int = 30,
    ) -> None:
        self.track_thresh = track_thresh
        self.match_thresh = match_thresh
        self.frame_rate = frame_rate
        self.lost_patience = lost_patience

        self._tracker = self._build_tracker()
        self._frame_count = 0
        self.id_switch_count = 0  # incremented externally by caller if desired

        logger.info(
            "ByteTrack initialised: track_thresh=%.2f, match_thresh=%.2f, "
            "frame_rate=%d, lost_patience=%d",
            track_thresh, match_thresh, frame_rate, lost_patience,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(
        self,
        detections: List[Dict],
        frame: np.ndarray,
    ) -> List[Dict]:
        """
        Associate *detections* with existing tracks and return tracked faces.

        Parameters
        ----------
        detections:
            List of dicts ``{"bbox": [x1,y1,x2,y2], "confidence": float}``.
        frame:
            Current BGR frame (required by boxmot for shape/optional ReID).

        Returns
        -------
        List of dicts with ``track_id``, ``bbox``, ``confidence``, ``age``.
        """
        self._frame_count += 1

        if not detections:
            # Pass empty array to keep Kalman filters ticking
            dets_np = np.empty((0, 6), dtype=np.float32)
        else:
            # boxmot format: [x1, y1, x2, y2, confidence, class_id]
            dets_np = np.array(
                [[*d["bbox"], d["confidence"], 0.0] for d in detections],
                dtype=np.float32,
            )

        try:
            track_results = self._tracker.update(dets_np, frame)
        except Exception as exc:
            logger.warning("Tracker update failed (frame %d): %s", self._frame_count, exc)
            return []

        tracked: List[Dict] = []
        if track_results is None:
            return []

        # boxmot v19+ returns TrackResults (subclass of ndarray)
        # Shape: (N, 8) — [x1, y1, x2, y2, track_id, confidence, class_id, index]
        arr = np.asarray(track_results)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1) if arr.size > 0 else arr.reshape(0, 8)
        if arr.ndim == 2 and arr.shape[0] > 0:
            for row in arr:
                if len(row) < 5:
                    continue
                x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                track_id = int(row[4])
                conf = float(row[5]) if len(row) > 5 else 0.0
                tracked.append(
                    {
                        "track_id": track_id,
                        "bbox": [x1, y1, x2, y2],
                        "confidence": conf,
                        "age": self._frame_count,
                    }
                )

        return tracked

    def reset(self) -> None:
        """Re-initialise the tracker (clears all tracks and counters)."""
        self._tracker = self._build_tracker()
        self._frame_count = 0
        self.id_switch_count = 0
        logger.info("Tracker reset.")

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _build_tracker(self):
        """Instantiate the boxmot ByteTrack object."""
        try:
            # boxmot v19/21 path
            from boxmot.trackers.bbox.bytetrack.bytetrack import ByteTrack
            try:
                tracker = ByteTrack(
                    track_thresh=self.track_thresh,
                    match_thresh=self.match_thresh,
                    frame_rate=self.frame_rate,
                )
            except TypeError:
                # Fallback: older API without kwargs
                tracker = ByteTrack()
            return tracker
        except ImportError:
            pass

        # Legacy boxmot path (older versions)
        try:
            from boxmot import ByteTrack  # type: ignore
            return ByteTrack()
        except ImportError as exc:
            raise ImportError(
                "boxmot ByteTrack not found. "
                "Run: pip install boxmot"
            ) from exc
        except TypeError:
            # Older boxmot versions may not accept all kwargs; try minimal
            from boxmot import ByteTrack
            return ByteTrack()
