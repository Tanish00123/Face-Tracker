"""
capture/video_source.py
=======================
Threaded frame acquisition from webcam, video file, or static image.

The producer thread reads frames independently of inference speed,
storing them in a bounded queue (maxsize=2 by default).  This prevents
buffer build-up / temporal lag while ensuring the inference thread
always gets the *latest* frame rather than a stale one.

Usage
-----
    src = VideoSource(source=0)          # webcam
    src = VideoSource(source="img.jpg")  # static image (yields once)
    src = VideoSource(source="vid.mp4")  # video file

    for frame, timestamp in src.frames():
        ...

    src.release()
"""

from __future__ import annotations

import logging
import platform
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Generator, Iterator, Tuple, Union

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Sentinel object that signals the reader thread to stop
_STOP_SENTINEL = object()

# Supported static image extensions
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


def _is_image(source: Union[int, str, Path]) -> bool:
    """Return True when *source* is a path to a static image file."""
    if isinstance(source, int):
        return False
    return Path(source).suffix.lower() in _IMAGE_EXTS


def _open_capture(source: Union[int, str], use_dshow: bool = True) -> cv2.VideoCapture:
    """
    Open a cv2.VideoCapture, using DirectShow backend on Windows
    for better compatibility with USB/built-in webcams.
    """
    on_windows = platform.system() == "Windows"
    if isinstance(source, int) and on_windows and use_dshow:
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        # Fallback: try again without DirectShow
        if isinstance(source, int) and on_windows and use_dshow:
            logger.warning(
                "DirectShow backend failed for camera %s, trying default backend.", source
            )
            cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video source: {source!r}")

    return cap


class VideoSource:
    """
    Thread-safe video frame provider.

    Parameters
    ----------
    source:
        ``int``  — webcam index (0, 1, …)
        ``str``  — path to image or video file
    target_width:
        Resize every frame to this width; height is scaled proportionally.
        Set to 0 or None to disable resizing.
    queue_maxsize:
        Depth of the inter-thread frame buffer.  Keep at 2 to minimise lag.
    use_dshow:
        Use DirectShow backend on Windows.  Recommended for webcams.
    """

    def __init__(
        self,
        source: Union[int, str, Path] = 0,
        target_width: int = 1280,
        queue_maxsize: int = 2,
        use_dshow: bool = True,
    ) -> None:
        self.source = source
        self.target_width = target_width
        self._use_dshow = use_dshow
        self._is_image = _is_image(source)

        if self._is_image:
            img = cv2.imread(str(source))
            if img is None:
                raise RuntimeError(f"Could not read image: {source!r}")
            self._static_frame: np.ndarray | None = self._resize(img)
            self._cap: cv2.VideoCapture | None = None
        else:
            self._cap = _open_capture(source, use_dshow)
            self._static_frame = None
            # Log camera properties
            fps = self._cap.get(cv2.CAP_PROP_FPS) or 30
            w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            logger.info("Camera opened: %dx%d @ %.1f FPS", w, h, fps)

        # Thread-safe frame queue (producer → consumer)
        self._queue: queue.Queue[Tuple[np.ndarray, float] | object] = queue.Queue(
            maxsize=queue_maxsize
        )
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def frames(self) -> Iterator[Tuple[np.ndarray, float]]:
        """
        Yield ``(frame_bgr, unix_timestamp)`` tuples.

        For a webcam/video, runs an internal reader thread and yields
        frames as they arrive.  For a static image, yields once.
        """
        if self._is_image:
            # Static image: single yield
            yield self._static_frame, time.time()
            return

        # Start producer thread
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._reader, daemon=True, name="FrameReader")
        self._thread.start()

        try:
            while True:
                item = self._queue.get(timeout=5.0)
                if item is _STOP_SENTINEL:
                    break
                yield item
        except queue.Empty:
            logger.warning("Frame queue timeout — source may have stalled.")
        finally:
            self._stop_event.set()

    def release(self) -> None:
        """Signal the reader thread to stop and release the capture device."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            # Drain queue so the producer thread isn't blocked on put()
            try:
                while True:
                    self._queue.get_nowait()
            except queue.Empty:
                pass
            self._thread.join(timeout=3.0)
        if self._cap is not None:
            self._cap.release()

    @property
    def is_image(self) -> bool:
        """True when source is a static image file."""
        return self._is_image

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _reader(self) -> None:
        """Producer thread: continuously read frames and push to queue."""
        assert self._cap is not None
        while not self._stop_event.is_set():
            ok, frame = self._cap.read()
            if not ok:
                # End of video file or camera error
                break
            frame = self._resize(frame)
            ts = time.time()
            # Block if queue is full (back-pressure) then try again
            while not self._stop_event.is_set():
                try:
                    self._queue.put((frame, ts), timeout=0.1)
                    break
                except queue.Full:
                    continue

        # Signal consumer that we're done
        try:
            self._queue.put(_STOP_SENTINEL, timeout=1.0)
        except queue.Full:
            pass

    def _resize(self, frame: np.ndarray) -> np.ndarray:
        """Resize frame to target_width, maintaining aspect ratio."""
        if not self.target_width:
            return frame
        h, w = frame.shape[:2]
        if w == self.target_width:
            return frame
        scale = self.target_width / w
        new_h = max(1, int(h * scale))
        return cv2.resize(frame, (self.target_width, new_h), interpolation=cv2.INTER_LINEAR)
