"""
visualizer/overlay.py
======================
Rendering utilities for face tracking overlays.

Draws:
  - Per-track bounding boxes with deterministic HSV-based colours.
  - Track ID + confidence label above each box.
  - Optional corner-accent style (premium look) instead of plain rectangles.
  - HUD panel showing FPS, frame ID, face count, confidence threshold.
  - Detection-only mode (no tracking IDs) for image mode.

Uses pure OpenCV drawing; no PIL dependency required.
"""

from __future__ import annotations

import colorsys
import logging
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------

def _id_to_bgr(track_id: int) -> Tuple[int, int, int]:
    """
    Map a track ID to a distinct, visually pleasing BGR colour.
    Uses the golden angle to spread hues evenly.
    """
    hue = (track_id * 137.508) % 360  # golden angle in degrees
    r, g, b = colorsys.hsv_to_rgb(hue / 360.0, 0.85, 0.95)
    return int(b * 255), int(g * 255), int(r * 255)


def _luminance(bgr: Tuple[int, int, int]) -> float:
    b, g, r = bgr
    return 0.299 * r + 0.587 * g + 0.114 * b


# ---------------------------------------------------------------------------
# Drawing primitives
# ---------------------------------------------------------------------------

def _draw_corner_rect(
    frame: np.ndarray,
    x1: int, y1: int, x2: int, y2: int,
    color: Tuple[int, int, int],
    thickness: int = 2,
    corner_len_ratio: float = 0.25,
) -> None:
    """
    Draw a corner-accent bounding box (premium look):
    only the corners of the rectangle are drawn, not the full outline.
    """
    w = x2 - x1
    h = y2 - y1
    cl = int(min(w, h) * corner_len_ratio)
    t = thickness

    corners = [
        # top-left
        [(x1, y1), (x1 + cl, y1)],
        [(x1, y1), (x1, y1 + cl)],
        # top-right
        [(x2, y1), (x2 - cl, y1)],
        [(x2, y1), (x2, y1 + cl)],
        # bottom-left
        [(x1, y2), (x1 + cl, y2)],
        [(x1, y2), (x1, y2 - cl)],
        # bottom-right
        [(x2, y2), (x2 - cl, y2)],
        [(x2, y2), (x2, y2 - cl)],
    ]
    for start, end in corners:
        cv2.line(frame, start, end, color, t, cv2.LINE_AA)


def _draw_label(
    frame: np.ndarray,
    text: str,
    x1: int, y1: int,
    bg_color: Tuple[int, int, int],
    font_scale: float = 0.5,
    thickness: int = 1,
) -> None:
    """Draw a filled-background label above (x1, y1)."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad = 4
    lx1 = x1
    ly1 = max(0, y1 - th - pad * 2)
    lx2 = x1 + tw + pad * 2
    ly2 = y1

    # Semi-transparent background via weighted blend
    roi = frame[ly1:ly2, lx1:lx2]
    if roi.size > 0:
        bg = np.full_like(roi, bg_color, dtype=np.uint8)
        cv2.addWeighted(bg, 0.75, roi, 0.25, 0, roi)
        frame[ly1:ly2, lx1:lx2] = roi

    text_color = (0, 0, 0) if _luminance(bg_color) > 128 else (255, 255, 255)
    cv2.putText(
        frame, text,
        (lx1 + pad, ly2 - pad),
        font, font_scale, text_color, thickness, cv2.LINE_AA,
    )


# ---------------------------------------------------------------------------
# Main Visualizer class
# ---------------------------------------------------------------------------

class Visualizer:
    """
    Draws tracking overlays and HUD information onto frames.

    Parameters
    ----------
    show_fps:
        Display FPS in the HUD.
    show_conf:
        Display confidence in track labels.
    font_scale:
        Base font scale for all labels.
    box_thickness:
        Line thickness for bounding box corners.
    corner_style:
        If True, draw corner-accent boxes.  If False, draw full rectangles.
    """

    def __init__(
        self,
        show_fps: bool = True,
        show_conf: bool = True,
        font_scale: float = 0.55,
        box_thickness: int = 2,
        corner_style: bool = True,
    ) -> None:
        self.show_fps = show_fps
        self.show_conf = show_conf
        self.font_scale = font_scale
        self.box_thickness = box_thickness
        self.corner_style = corner_style

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    def draw_tracks(
        self,
        frame: np.ndarray,
        tracks: List[Dict],
        recognition_results: Optional[Dict[int, dict]] = None,
    ) -> np.ndarray:
        """
        Draw bounding boxes and IDs for all tracked faces.

        Parameters
        ----------
        frame:
            BGR frame to draw on (modified *in place*).
        tracks:
            List of dicts from FaceTracker.update().
        recognition_results:
            Optional dict mapping track_id -> recognition result dict
            (with keys: name, score, matched).  When provided, a name
            label is drawn below the ID label.

        Returns
        -------
        The annotated frame (same object as *frame*).
        """
        for t in tracks:
            x1, y1, x2, y2 = [int(v) for v in t["bbox"]]
            tid = t["track_id"]
            conf = t.get("confidence", 0.0)
            color = _id_to_bgr(tid)

            # Clamp to frame bounds
            fh, fw = frame.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(fw - 1, x2), min(fh - 1, y2)

            if x2 <= x1 or y2 <= y1:
                continue

            # Bounding box
            if self.corner_style:
                _draw_corner_rect(frame, x1, y1, x2, y2, color, self.box_thickness)
                # Subtle full-rect overlay at low alpha
                overlay = frame.copy()
                cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 1)
                cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
            else:
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, self.box_thickness)

            # ── Label logic ─────────────────────────────────────────────────────
            # recognition_results=None  → recognition not active, show tracker ID
            # recognition_results={}   → recognition active (results may be pending)
            # recognition_results[tid] → result available for this track
            if recognition_results is None:
                # Recognition not running — show tracker ID + confidence
                label = f"ID {tid}"
                if self.show_conf:
                    label += f"  {conf:.2f}"
                label_color = color

            elif tid in recognition_results:
                rec = recognition_results[tid]
                if rec.get("matched"):
                    # Known identity — show Name [, Age] + score
                    name = rec.get("name", "?")
                    age  = rec.get("age")
                    score = rec.get("score", 0.0)
                    label = name
                    if age is not None:
                        label += f", {age}"
                    if self.show_conf:
                        label += f"  {score:.2f}"
                    label_color = (0, 200, 80)   # green
                else:
                    # Recognition ran but no match
                    label = "Unknown"
                    label_color = (0, 140, 255)  # amber-orange

            else:
                # Recognition active but result not yet available for this track
                label = f"ID {tid}"
                if self.show_conf:
                    label += f"  {conf:.2f}"
                label_color = color

            _draw_label(frame, label, x1, y1, label_color, self.font_scale, 1)

        return frame

    def draw_detections(self, frame: np.ndarray, detections: List[Dict]) -> np.ndarray:
        """
        Draw detection boxes without tracking IDs (image-mode / no-track mode).
        """
        det_color = (0, 220, 255)  # cyan-yellow
        for i, d in enumerate(detections):
            x1, y1, x2, y2 = [int(v) for v in d["bbox"]]
            conf = d.get("confidence", 0.0)
            fh, fw = frame.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(fw - 1, x2), min(fh - 1, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            if self.corner_style:
                _draw_corner_rect(frame, x1, y1, x2, y2, det_color, self.box_thickness)
            else:
                cv2.rectangle(frame, (x1, y1), (x2, y2), det_color, self.box_thickness)
            label = f"Face {i + 1}  {conf:.2f}"
            _draw_label(frame, label, x1, y1, det_color, self.font_scale, 1)
        return frame

    def draw_hud(
        self,
        frame: np.ndarray,
        fps: float,
        frame_id: int,
        track_count: int,
        conf_threshold: float,
        logging_active: bool = False,
    ) -> np.ndarray:
        """
        Render a semi-transparent HUD panel in the top-left corner.
        """
        lines = []
        if self.show_fps:
            lines.append(f"FPS: {fps:5.1f}")
        lines.append(f"Frame: {frame_id:6d}")
        lines.append(f"Faces: {track_count:3d}")
        lines.append(f"Conf:  {conf_threshold:.2f}")
        if logging_active:
            lines.append(" REC")

        font = cv2.FONT_HERSHEY_SIMPLEX
        fs = self.font_scale * 0.9
        line_h = int(cv2.getTextSize("Ay", font, fs, 1)[0][1] * 2.0)
        pad = 8
        panel_w = 160
        panel_h = len(lines) * line_h + pad * 2

        # Dark semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

        for i, line in enumerate(lines):
            y = pad + (i + 1) * line_h - 4
            color = (0, 255, 120) if "REC" in line else (220, 220, 220)
            cv2.putText(frame, line, (pad, y), font, fs, color, 1, cv2.LINE_AA)

        return frame

    def draw_no_signal(self, frame: np.ndarray) -> np.ndarray:
        """Overlay a 'NO SIGNAL' banner when no frames are received."""
        h, w = frame.shape[:2]
        cv2.putText(
            frame, "NO SIGNAL",
            (w // 2 - 100, h // 2),
            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 220), 3, cv2.LINE_AA,
        )
        return frame
