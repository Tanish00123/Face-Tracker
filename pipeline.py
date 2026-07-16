"""
pipeline.py
============
Main entry point for the AI Face Tracker.

Modes
-----
    python pipeline.py                          # live webcam (default)
    python pipeline.py --source 1               # webcam index 1
    python pipeline.py --source photo.jpg       # static image
    python pipeline.py --source video.mp4       # video file
    python pipeline.py --no-track               # detection only (no tracker)
    python pipeline.py --config custom.yaml     # alternate config

Live Controls
-------------
    q         : quit
    s         : save screenshot
    l         : toggle logging on/off
    d         : toggle detection-only mode
    +  / =    : raise confidence threshold (+0.05)
    -         : lower confidence threshold (-0.05)
    r         : reset tracker (clears all track IDs)
    ?  / h    : print help to console

Architecture
------------
  VideoSource (threaded producer)
    → YOLOFaceDetector (every N frames, configurable)
    → FaceTracker (ByteTrack, every frame)
    → Visualizer (in-place drawing)
    → SessionLogger (async CSV, background thread)
    → cv2.imshow / cv2.imwrite
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import yaml

# ── local imports ──────────────────────────────────────────────────────────────
from capture.video_source import VideoSource
from detector.yolo_face_detector import YOLOFaceDetector
from logger.session_logger import SessionLogger
from tracker.byte_tracker_wrapper import FaceTracker
from visualizer.overlay import Visualizer


# ── logging setup ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
root_logger = logging.getLogger()


# ── config helpers ─────────────────────────────────────────────────────────────

def _load_config(path: str = "config.yaml") -> dict:
    p = Path(path)
    if not p.exists():
        logging.warning("config.yaml not found, using built-in defaults.")
        return {}
    with open(p, "r") as f:
        return yaml.safe_load(f) or {}


def _get(cfg: dict, *keys, default=None):
    """Safely navigate nested dict keys."""
    node = cfg
    for k in keys:
        if not isinstance(node, dict):
            return default
        node = node.get(k, default)
        if node is default:
            return default
    return node


# ── banner ─────────────────────────────────────────────────────────────────────

_BANNER = r"""
  +=======================================+
  |        AI FACE TRACKER  v1.1          |
  |  YOLOv8  +  ByteTrack  +  ArcFace   |
  +=======================================+

  Controls:
    q          Quit
    s          Screenshot
    l          Toggle logging
    d          Toggle detect-only mode
    n          Toggle recognition overlay (if --recognize)
    + / -      Adjust confidence (+-0.05)
    r          Reset tracker
    h / ?      Print this help
"""

_HELP = """
Face Tracker Controls
---------------------
  q          : Quit the application
  s          : Save a timestamped screenshot
  l          : Toggle session logging on/off
  d          : Toggle detection-only mode (hide track IDs)
  n          : Toggle recognition overlay on/off (requires --recognize)
  + or =     : Increase confidence threshold by 0.05
  -          : Decrease confidence threshold by 0.05
  r          : Reset tracker (clear all IDs)
  h or ?     : Print this help
"""



# ── main pipeline ──────────────────────────────────────────────────────────────

def run(
    source=0,
    config_path: str = "config.yaml",
    no_track: bool = False,
    verbose: bool = False,
    recognize: bool = False,
) -> None:
    """
    Run the face tracking pipeline.

    Parameters
    ----------
    source:
        int (camera index) or str (file path).
    config_path:
        Path to config.yaml.
    no_track:
        If True, skip the tracker and only draw detections.
    verbose:
        If True, set log level to DEBUG.
    recognize:
        If True, load the ArcFace recognizer and overlay identity names.
    """
    if verbose:
        root_logger.setLevel(logging.DEBUG)

    print(_BANNER)

    cfg = _load_config(config_path)

    # ── Build components ────────────────────────────────────────────────────────
    logging.info("Initialising detector …")
    detector = YOLOFaceDetector(
        weights_path=_get(cfg, "detector", "weights", default="weights/yolov8n-face.pt"),
        fallback_weights=_get(cfg, "detector", "fallback_weights", default="yolov8n.pt"),
        conf_threshold=_get(cfg, "detector", "conf_threshold", default=0.45),
        iou_threshold=_get(cfg, "detector", "iou_threshold", default=0.45),
        device=_get(cfg, "detector", "device", default="auto"),
        input_width=_get(cfg, "detector", "input_width", default=640),
        classes=_get(cfg, "detector", "classes", default=None),
        warmup_runs=_get(cfg, "detector", "warmup_runs", default=2),
    )

    tracker: Optional[FaceTracker] = None
    if not no_track:
        logging.info("Initialising tracker …")
        tracker = FaceTracker(
            track_thresh=_get(cfg, "tracker", "track_thresh", default=0.45),
            match_thresh=_get(cfg, "tracker", "match_thresh", default=0.80),
            frame_rate=_get(cfg, "tracker", "frame_rate", default=30),
            lost_patience=_get(cfg, "tracker", "lost_patience", default=30),
        )

    visualizer = Visualizer(
        show_fps=_get(cfg, "pipeline", "show_fps", default=True),
        show_conf=True,
        font_scale=_get(cfg, "pipeline", "font_scale", default=0.55),
        box_thickness=_get(cfg, "pipeline", "box_thickness", default=2),
    )

    log_enabled_default = _get(cfg, "logger", "enabled_by_default", default=True)
    session_log = SessionLogger(
        output_dir=_get(cfg, "logger", "output_dir", default="output"),
        screenshots_dir=_get(cfg, "logger", "screenshots_dir", default="output/screenshots"),
        log_format=_get(cfg, "logger", "log_format", default="csv"),
        flush_interval=_get(cfg, "logger", "flush_interval", default=30),
        enabled=log_enabled_default,
    ).start()

    target_width = _get(cfg, "capture", "target_width", default=1280)
    use_dshow = _get(cfg, "capture", "use_dshow", default=True)
    detect_every = _get(cfg, "pipeline", "detect_every_n_frames", default=1)
    show_hud = _get(cfg, "pipeline", "show_hud", default=True)

    logging.info("Opening video source: %s", source)
    video = VideoSource(
        source=source,
        target_width=target_width,
        queue_maxsize=_get(cfg, "capture", "queue_maxsize", default=2),
        use_dshow=use_dshow,
    )

    # ── Recognition (optional) ──────────────────────────────────────────────────
    async_recognizer = None
    if recognize and not no_track:
        try:
            from pathlib import Path as _Path
            from cryptography.fernet import Fernet as _Fernet
            from recognition.embedder import FaceEmbedder
            from recognition.identity_store import IdentityStore
            from recognition.consent_store import ConsentStore
            from recognition.recognizer import FaceRecognizer
            from recognition.async_recognizer import AsyncRecognizer

            rec_cfg = _get(cfg, "recognition") or {}
            data_dir = _Path(rec_cfg.get("data_dir", "data"))
            key_path = data_dir / ".enc_key"
            if not key_path.exists():
                logging.warning(
                    "Recognition key not found at %s. "
                    "Start the API server first ('python serve.py') to generate keys.",
                    key_path,
                )
                recognize = False
            else:
                enc_key = key_path.read_bytes().strip()
                embedder = FaceEmbedder(model_name=rec_cfg.get("model", "buffalo_sc"))
                identity_store = IdentityStore(
                    index_path=data_dir / "identities.faiss.enc",
                    meta_path=data_dir / "identities.meta.enc",
                    encryption_key=enc_key,
                )
                consent_store = ConsentStore(db_path=data_dir / "consent.db")
                recognizer_obj = FaceRecognizer(
                    embedder=embedder,
                    identity_store=identity_store,
                    consent_store=consent_store,
                    threshold=float(rec_cfg.get("threshold", 0.45)),
                )
                async_recognizer = AsyncRecognizer(
                    recognizer=recognizer_obj,
                    verify_every_n_frames=int(rec_cfg.get("verify_every_n_frames", 30)),
                )
                logging.info("Recognition overlay active (threshold=%.2f)",
                             float(rec_cfg.get("threshold", 0.45)))
        except ImportError as exc:
            logging.warning("Recognition disabled (import failed): %s", exc)
            recognize = False


    # ── State ───────────────────────────────────────────────────────────────────
    frame_id = 0
    fps = 0.0
    detect_only = no_track
    last_detections = []
    last_tracks = []
    t_prev = time.perf_counter()
    show_recognition = recognize  # toggled by 'n' key


    window_name = "AI Face Tracker"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)

    logging.info("Pipeline running — press 'h' for controls.")

    # ── Frame loop ──────────────────────────────────────────────────────────────
    try:
        for frame, timestamp in video.frames():
            frame_id += 1

            # Run detector (every N frames; tracker interpolates in between)
            if frame_id % detect_every == 0:
                last_detections = detector.detect(frame)

            # Track or detect-only
            if detect_only or tracker is None:
                last_tracks = []
                visualizer.draw_detections(frame, last_detections)
            else:
                last_tracks = tracker.update(last_detections, frame)

                # ── Async recognition ─────────────────────────────────────────
                recognition_results = {}
                if async_recognizer is not None and show_recognition:
                    fh, fw = frame.shape[:2]
                    for t in last_tracks:
                        tid = t["track_id"]
                        x1, y1, x2, y2 = [int(v) for v in t["bbox"]]
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(fw, x2), min(fh, y2)
                        if x2 > x1 and y2 > y1:
                            crop = frame[y1:y2, x1:x2]
                            async_recognizer.submit(tid, crop, frame_id)
                        result = async_recognizer.get_result(tid)
                        if result:
                            recognition_results[tid] = result

                visualizer.draw_tracks(frame, last_tracks, recognition_results)


            # Log
            session_log.log_frame(frame_id, timestamp, last_tracks)

            # FPS
            t_now = time.perf_counter()
            dt = t_now - t_prev
            fps = 1.0 / dt if dt > 0 else fps
            t_prev = t_now

            # HUD
            if show_hud:
                visualizer.draw_hud(
                    frame, fps, frame_id,
                    len(last_tracks) if not detect_only else len(last_detections),
                    detector.conf_threshold,
                    session_log.enabled,
                )

            # Display
            cv2.imshow(window_name, frame)

            # If static image, wait for keypress before continuing
            wait_ms = 0 if video.is_image else 1
            key = cv2.waitKey(wait_ms) & 0xFF

            if key == ord("q"):
                logging.info("Quit requested.")
                break
            elif key == ord("s"):
                session_log.save_screenshot(frame, frame_id)
            elif key == ord("l"):
                state = session_log.toggle()
                logging.info("Logging: %s", "ON" if state else "OFF")
            elif key == ord("d"):
                detect_only = not detect_only
                mode = "detection-only" if detect_only else "tracking"
                logging.info("Switched to %s mode.", mode)
            elif key in (ord("+"), ord("=")):
                new_t = min(0.99, detector.conf_threshold + 0.05)
                detector.set_conf_threshold(new_t)
                logging.info("Confidence threshold: %.2f", new_t)
            elif key == ord("-"):
                new_t = max(0.05, detector.conf_threshold - 0.05)
                detector.set_conf_threshold(new_t)
                logging.info("Confidence threshold: %.2f", new_t)
            elif key == ord("r") and tracker is not None:
                tracker.reset()
                if async_recognizer is not None:
                    # Evict all cached recognition results when tracks reset
                    for t in last_tracks:
                        async_recognizer.evict(t["track_id"])
                logging.info("Tracker reset.")
            elif key == ord("n"):
                if async_recognizer is not None:
                    show_recognition = not show_recognition
                    logging.info("Recognition overlay: %s", "ON" if show_recognition else "OFF")
                else:
                    logging.info("Recognition not active (start with --recognize).")
            elif key in (ord("h"), ord("?")):
                print(_HELP)

            elif key == 27:  # ESC
                break

            # For static images: press any key to quit
            if video.is_image:
                break

    except KeyboardInterrupt:
        logging.info("Interrupted by user.")
    finally:
        logging.info(
            "Session ended. Frames: %d | FPS (last): %.1f | Log rows: %d",
            frame_id, fps, session_log.total_rows,
        )
        video.release()
        session_log.close()
        if async_recognizer is not None:
            async_recognizer.shutdown()
        cv2.destroyAllWindows()



# ── CLI ─────────────────────────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pipeline",
        description="AI Face Tracker — YOLOv8 + ByteTrack",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_HELP,
    )
    p.add_argument(
        "--source", "-s",
        default="0",
        help=(
            "Input source. Use 0,1,… for webcam index, "
            "or a path to an image/video file. (default: 0)"
        ),
    )
    p.add_argument(
        "--config", "-c",
        default="config.yaml",
        help="Path to config.yaml (default: config.yaml)",
    )
    p.add_argument(
        "--no-track",
        action="store_true",
        help="Disable tracker; show detections only.",
    )
    p.add_argument(
        "--recognize", "-R",
        action="store_true",
        help="Enable face recognition overlay (requires API server keys).",
    )
    p.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable DEBUG logging.",
    )
    return p



def _parse_source(raw: str):
    """Convert CLI source string to int (camera) or str (file path)."""
    try:
        return int(raw)
    except ValueError:
        return raw


if __name__ == "__main__":
    parser = _build_parser()
    args = parser.parse_args()
    source = _parse_source(args.source)
    run(
        source=source,
        config_path=args.config,
        no_track=args.no_track,
        verbose=args.verbose,
        recognize=args.recognize,
    )

