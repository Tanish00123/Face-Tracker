"""
tests/test_logger.py
=====================
Unit tests for SessionLogger.

These tests run entirely in temp directories and verify:
  - Log file is created and contains a header
  - Correct number of rows written for a given number of frames
  - Screenshot saving works (synthetic frame)
  - Toggle behaviour
  - Queue drops gracefully when logger is disabled
"""

from __future__ import annotations

import csv
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_tracks(n: int = 2, start_id: int = 1):
    return [
        {
            "track_id": start_id + i,
            "bbox": [float(10 + i * 50), 10.0, float(60 + i * 50), 80.0],
            "confidence": 0.8 + i * 0.05,
            "age": i + 1,
        }
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestSessionLoggerCSV:

    @pytest.fixture()
    def tmp_dirs(self, tmp_path):
        log_dir = tmp_path / "output"
        ss_dir = tmp_path / "screenshots"
        return str(log_dir), str(ss_dir)

    def _make_logger(self, log_dir, ss_dir, fmt="csv"):
        from logger.session_logger import SessionLogger
        logger = SessionLogger(
            output_dir=log_dir,
            screenshots_dir=ss_dir,
            log_format=fmt,
            flush_interval=5,
            enabled=True,
        )
        logger.start()
        return logger

    def test_log_file_created(self, tmp_dirs):
        log_dir, ss_dir = tmp_dirs
        logger = self._make_logger(log_dir, ss_dir)
        logger.close()
        csv_files = list(Path(log_dir).glob("*.csv"))
        assert len(csv_files) == 1, "Expected exactly one CSV log file"

    def test_csv_has_header(self, tmp_dirs):
        log_dir, ss_dir = tmp_dirs
        logger = self._make_logger(log_dir, ss_dir)
        logger.close()
        csv_file = list(Path(log_dir).glob("*.csv"))[0]
        with open(csv_file, newline="") as f:
            reader = csv.reader(f)
            header = next(reader)
        assert "timestamp" in header
        assert "track_id" in header
        assert "confidence" in header

    def test_row_count_matches_tracks(self, tmp_dirs):
        """3 frames × 2 tracks each = 6 data rows."""
        log_dir, ss_dir = tmp_dirs
        logger = self._make_logger(log_dir, ss_dir)
        for frame_id in range(3):
            logger.log_frame(frame_id, time.time(), _make_tracks(n=2))
        time.sleep(0.3)  # allow background thread to flush
        logger.close()

        csv_file = list(Path(log_dir).glob("*.csv"))[0]
        with open(csv_file, newline="") as f:
            rows = list(csv.reader(f))
        data_rows = rows[1:]  # skip header
        assert len(data_rows) == 6, f"Expected 6 rows, got {len(data_rows)}"

    def test_empty_tracks_writes_no_rows(self, tmp_dirs):
        log_dir, ss_dir = tmp_dirs
        logger = self._make_logger(log_dir, ss_dir)
        for frame_id in range(5):
            logger.log_frame(frame_id, time.time(), [])  # no detections
        time.sleep(0.3)
        logger.close()

        csv_file = list(Path(log_dir).glob("*.csv"))[0]
        with open(csv_file, newline="") as f:
            rows = list(csv.reader(f))
        data_rows = rows[1:]
        assert len(data_rows) == 0, f"Expected 0 data rows, got {len(data_rows)}"

    def test_total_rows_counter(self, tmp_dirs):
        log_dir, ss_dir = tmp_dirs
        logger = self._make_logger(log_dir, ss_dir)
        for frame_id in range(4):
            logger.log_frame(frame_id, time.time(), _make_tracks(n=3))
        time.sleep(0.3)
        logger.close()
        assert logger.total_rows == 12  # 4 frames × 3 tracks

    def test_json_format_creates_jsonl(self, tmp_dirs):
        log_dir, ss_dir = tmp_dirs
        logger = self._make_logger(log_dir, ss_dir, fmt="json")
        logger.log_frame(0, time.time(), _make_tracks(n=1))
        time.sleep(0.3)
        logger.close()
        jsonl_files = list(Path(log_dir).glob("*.jsonl"))
        assert len(jsonl_files) == 1


class TestSessionLoggerScreenshot:

    @pytest.fixture()
    def tmp_dirs(self, tmp_path):
        return str(tmp_path / "logs"), str(tmp_path / "screenshots")

    def _make_logger(self, log_dir, ss_dir):
        from logger.session_logger import SessionLogger
        return SessionLogger(
            output_dir=log_dir,
            screenshots_dir=ss_dir,
        ).start()

    def test_screenshot_file_created(self, tmp_dirs):
        log_dir, ss_dir = tmp_dirs
        logger = self._make_logger(log_dir, ss_dir)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        path = logger.save_screenshot(frame, frame_id=1)
        logger.close()
        assert path is not None
        assert Path(path).exists()
        assert Path(path).suffix == ".png"

    def test_screenshot_count_increments(self, tmp_dirs):
        log_dir, ss_dir = tmp_dirs
        logger = self._make_logger(log_dir, ss_dir)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        assert logger._screenshot_count == 0
        logger.save_screenshot(frame, frame_id=1)
        logger.save_screenshot(frame, frame_id=2)
        logger.close()
        assert logger._screenshot_count == 2


class TestSessionLoggerToggle:

    @pytest.fixture()
    def logger(self, tmp_path):
        from logger.session_logger import SessionLogger
        lg = SessionLogger(
            output_dir=str(tmp_path / "logs"),
            screenshots_dir=str(tmp_path / "screenshots"),
            enabled=True,
        ).start()
        yield lg
        lg.close()

    def test_initial_state_enabled(self, logger):
        assert logger.enabled is True

    def test_toggle_disables(self, logger):
        state = logger.toggle()
        assert state is False
        assert logger.enabled is False

    def test_toggle_twice_re_enables(self, logger):
        logger.toggle()
        state = logger.toggle()
        assert state is True
        assert logger.enabled is True

    def test_disabled_logger_writes_no_rows(self, tmp_path):
        from logger.session_logger import SessionLogger
        lg = SessionLogger(
            output_dir=str(tmp_path / "logs"),
            screenshots_dir=str(tmp_path / "screenshots"),
            enabled=False,
        ).start()
        for i in range(5):
            lg.log_frame(i, time.time(), _make_tracks(n=2))
        time.sleep(0.3)
        lg.close()
        assert lg.total_rows == 0
