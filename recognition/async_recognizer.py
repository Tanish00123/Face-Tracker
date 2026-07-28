"""
recognition/async_recognizer.py
================================
Non-blocking recognition integration for the tracking pipeline.

The ``AsyncRecognizer`` wraps ``FaceRecognizer`` in a ``ThreadPoolExecutor``
so recognition never blocks the frame loop.  Results are cached per
``track_id`` and refreshed every ``verify_every_n_frames`` frames.

Design principles
-----------------
- **Non-blocking**: ``submit()`` returns immediately; results are fetched
  with ``get_result()`` from a local cache.
- **Graceful degradation**: if the recognizer raises an exception, the
  exception is logged and the track continues with its last known label.
- **Re-verification**: each track is re-verified periodically, not every
  frame, to keep CPU load low and avoid per-frame flicker.
"""

from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor, Future
from typing import Dict, Optional

import numpy as np

from recognition.recognizer import FaceRecognizer

logger = logging.getLogger(__name__)


class AsyncRecognizer:
    """
    Thread-pool-backed async wrapper around ``FaceRecognizer``.

    Parameters
    ----------
    recognizer:
        A fully initialised ``FaceRecognizer`` instance.
    verify_every_n_frames:
        Re-run recognition for a track after this many frames have elapsed
        since its last verification.  Larger = less CPU, more stale labels.
    max_workers:
        Size of the thread pool.  2 is sufficient for real-time use.
    """

    def __init__(
        self,
        recognizer: FaceRecognizer,
        verify_every_n_frames: int = 30,
        max_workers: int = 2,
    ) -> None:
        self.recognizer = recognizer
        self.verify_every_n_frames = verify_every_n_frames
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="recognizer")
        self._lock = threading.Lock()

        # {track_id: {"name": str, "score": float, "matched": bool, "last_frame": int}}
        self._cache: Dict[int, dict] = {}
        # {track_id: Future} — pending recognition futures
        self._pending: Dict[int, Future] = {}

        logger.info(
            "AsyncRecognizer ready (verify_every=%d frames, workers=%d)",
            verify_every_n_frames, max_workers,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def submit(
        self,
        track_id: int,
        face_crop: np.ndarray,
        frame_id: int,
        queried_by: str = "pipeline",
    ) -> None:
        """
        Non-blocking: submit a recognition task for ``track_id`` if due.

        A task is only submitted if:
        - This track has never been recognised before, OR
        - More than ``verify_every_n_frames`` have elapsed since the last
          verification and no task is currently pending for this track.

        Parameters
        ----------
        track_id:
            Stable ByteTrack ID.
        face_crop:
            BGR face crop from the current frame.
        frame_id:
            Current pipeline frame number.
        queried_by:
            Source label for the audit log.
        """
        with self._lock:
            cached = self._cache.get(track_id)
            last_frame = cached["last_frame"] if cached else -self.verify_every_n_frames
            frames_since = frame_id - last_frame
            has_pending = track_id in self._pending and not self._pending[track_id].done()

            if has_pending or frames_since < self.verify_every_n_frames:
                return  # not due yet

            # Copy the crop to avoid data races (the frame buffer may be overwritten)
            crop_copy = face_crop.copy()
            future = self._executor.submit(
                self._run_recognition, track_id, crop_copy, frame_id, queried_by
            )
            self._pending[track_id] = future

    def get_result(self, track_id: int) -> Optional[dict]:
        """
        Return the latest cached recognition result for ``track_id``.

        Polls and clears any completed future for this track.

        Returns
        -------
        dict with ``name``, ``score``, ``matched``, ``last_frame``, or
        ``None`` if no result is available yet.
        """
        with self._lock:
            future = self._pending.get(track_id)
            if future is not None and future.done():
                try:
                    result = future.result()
                    if result is not None:
                        self._cache[track_id] = result
                except Exception as exc:
                    logger.warning("AsyncRecognizer future error (track %d): %s", track_id, exc)
                del self._pending[track_id]
            return self._cache.get(track_id)

    def evict(self, track_id: int) -> None:
        """Remove the cached result for a track that has been lost/deleted."""
        with self._lock:
            self._cache.pop(track_id, None)
            future = self._pending.pop(track_id, None)
            if future is not None and not future.done():
                future.cancel()

    def shutdown(self) -> None:
        """Gracefully shut down the thread pool."""
        self._executor.shutdown(wait=True)
        logger.info("AsyncRecognizer shut down.")

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _run_recognition(
        self,
        track_id: int,
        face_crop: np.ndarray,
        frame_id: int,
        queried_by: str,
    ) -> Optional[dict]:
        """Worker function executed in the thread pool."""
        try:
            result = self.recognizer.recognize(face_crop, queried_by=queried_by)
            return {
                "name": result["name"],
                "age": result.get("age"),
                "score": result["score"],
                "matched": result["matched"],
                "identity_id": result.get("identity_id"),
                "last_frame": frame_id,
            }
        except Exception as exc:
            logger.warning("Recognition failed for track %d: %s", track_id, exc)
            return None
