"""
logger/session_logger.py
========================
Async-buffered session logger for face tracking data.

Writes a CSV (or JSON-lines) file with per-frame detection/tracking data
without ever blocking the real-time inference loop.  Uses a background
daemon thread that drains a queue and batches disk writes.

CSV columns
-----------
    timestamp, frame_id, track_id, x1, y1, x2, y2, confidence

Screenshots are saved as timestamped PNGs to a dedicated folder.

Usage
-----
    log = SessionLogger(output_dir="output")
    log.start()

    # Inside the frame loop:
    log.log_frame(frame_id=42, timestamp=time.time(), tracks=tracked)
    log.save_screenshot(frame, frame_id=42)

    # On exit:
    log.close()
"""

from __future__ import annotations

import csv
import json
import logging
import os
import queue
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_SENTINEL = object()  # signals the writer thread to flush and exit


class SessionLogger:
    """
    Async-buffered logger for tracking sessions.

    Parameters
    ----------
    output_dir:
        Root directory for logs.
    screenshots_dir:
        Directory for screenshots (created if absent).
    log_format:
        ``'csv'`` or ``'json'``.
    flush_interval:
        Flush log rows to disk every N frames.
    session_id:
        String tag prepended to output filenames.  Auto-generated if None.
    enabled:
        Whether logging starts active.
    """

    def __init__(
        self,
        output_dir: str = "output",
        screenshots_dir: str = "output/screenshots",
        log_format: str = "csv",
        flush_interval: int = 30,
        session_id: Optional[str] = None,
        enabled: bool = True,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.screenshots_dir = Path(screenshots_dir)
        self.log_format = log_format.lower()
        self.flush_interval = flush_interval
        self.enabled = enabled
        self._frames_since_flush = 0
        self._screenshot_count = 0
        self._total_rows = 0

        # Session ID for filename prefix
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_id = session_id or ts

        # Create directories
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.screenshots_dir.mkdir(parents=True, exist_ok=True)

        # Log file path
        ext = "csv" if self.log_format == "csv" else "jsonl"
        self.log_path = self.output_dir / f"session_{self.session_id}.{ext}"

        # Async write queue
        self._queue: queue.Queue = queue.Queue(maxsize=1000)
        self._thread: Optional[threading.Thread] = None
        self._file = None
        self._writer = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> "SessionLogger":
        """Open the log file and start the background writer thread."""
        if self.log_format == "csv":
            self._file = open(self.log_path, "w", newline="", encoding="utf-8")
            self._writer = csv.writer(self._file)
            self._writer.writerow(
                ["timestamp", "frame_id", "track_id", "x1", "y1", "x2", "y2", "confidence"]
            )
        else:
            self._file = open(self.log_path, "w", encoding="utf-8")

        self._thread = threading.Thread(
            target=self._writer_loop, daemon=True, name="LogWriter"
        )
        self._thread.start()
        logger.info("Session log started: %s", self.log_path)
        return self

    def close(self) -> None:
        """Flush remaining rows, close file, and stop the writer thread."""
        self._queue.put(_SENTINEL)
        if self._thread is not None:
            self._thread.join(timeout=10.0)
        if self._file is not None:
            self._file.flush()
            self._file.close()
        logger.info(
            "Session log closed. Total rows: %d | Screenshots: %d",
            self._total_rows, self._screenshot_count,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def log_frame(
        self,
        frame_id: int,
        timestamp: float,
        tracks: List[Dict],
    ) -> None:
        """
        Enqueue tracking data for a single frame.

        This method never blocks — it drops rows if the queue is full
        (which indicates the writer thread can't keep up; very rare).
        """
        if not self.enabled:
            return
        for t in tracks:
            x1, y1, x2, y2 = t["bbox"]
            row = {
                "timestamp": round(timestamp, 4),
                "frame_id": frame_id,
                "track_id": t["track_id"],
                "x1": round(x1, 1),
                "y1": round(y1, 1),
                "x2": round(x2, 1),
                "y2": round(y2, 1),
                "confidence": round(t.get("confidence", 0.0), 4),
            }
            try:
                self._queue.put_nowait(row)
            except queue.Full:
                logger.debug("Log queue full — dropping row for frame %d", frame_id)

    def save_screenshot(self, frame: np.ndarray, frame_id: int) -> Optional[Path]:
        """
        Save a timestamped screenshot PNG synchronously.

        This is triggered by keypress, so blocking briefly is acceptable.
        Returns the saved path, or None on failure.
        """
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        filename = self.screenshots_dir / f"screenshot_{ts}_frame{frame_id}.png"
        success = cv2.imwrite(str(filename), frame)
        if success:
            self._screenshot_count += 1
            logger.info("Screenshot saved: %s", filename)
            return filename
        else:
            logger.error("Failed to save screenshot to %s", filename)
            return None

    def toggle(self) -> bool:
        """Toggle logging on/off. Returns new state."""
        self.enabled = not self.enabled
        logger.info("Logging %s.", "enabled" if self.enabled else "paused")
        return self.enabled

    @property
    def total_rows(self) -> int:
        return self._total_rows

    # ------------------------------------------------------------------
    # Writer thread
    # ------------------------------------------------------------------

    def _writer_loop(self) -> None:
        """Background thread: drain queue and write rows to disk."""
        pending: List[Dict] = []

        while True:
            try:
                item = self._queue.get(timeout=1.0)
            except queue.Empty:
                if pending:
                    self._flush(pending)
                    pending = []
                continue

            if item is _SENTINEL:
                if pending:
                    self._flush(pending)
                break

            pending.append(item)
            self._total_rows += 1

            if len(pending) >= self.flush_interval:
                self._flush(pending)
                pending = []

    def _flush(self, rows: List[Dict]) -> None:
        """Write a batch of rows to disk."""
        if not rows or self._file is None:
            return
        try:
            if self.log_format == "csv":
                for row in rows:
                    self._writer.writerow(list(row.values()))
            else:
                for row in rows:
                    self._file.write(json.dumps(row) + "\n")
            self._file.flush()
        except Exception as exc:
            logger.error("Log flush error: %s", exc)
