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
    python pipeline.py --recognize              # pre-load recognition at startup

Live Controls
-------------
    q         : quit
    c         : capture & enroll the current face (name + age prompt in terminal)
    s         : save screenshot
    l         : toggle logging on/off
    d         : toggle detection-only mode
    n         : toggle recognition name overlay on/off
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
import threading
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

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


# ── geometry helpers ───────────────────────────────────────────────────────────

def _iou(a, b) -> float:
    """Intersection-over-Union of two (x1,y1,x2,y2) boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


# ── background recognition thread ─────────────────────────────────────────────

class _FrameRecognizer:
    """
    Runs ArcFace recognition on full video frames in a background thread.

    Strategy
    --------
    1.  Every ``run_every`` frames, the pipeline hands us a full BGR frame
        and the current track list via ``submit()``.
    2.  We run ``FaceAnalysis.get(frame)`` on the full frame so InsightFace can
        do proper landmark alignment (giving the highest accuracy embeddings).
    3.  Each InsightFace detection is matched to the closest YOLO/ByteTrack box
        by IoU.  The matched embedding is searched against the FAISS store.
    4.  Results are cached in ``_cache`` (track_id -> result dict) and read back
        by the pipeline via ``get_results()``.
    """

    def __init__(self, recognizer_obj, run_every: int = 25):
        self.recognizer = recognizer_obj
        self.run_every = run_every
        self._cache: Dict[int, dict] = {}   # track_id -> result
        self._lock = threading.Lock()
        self._running = False                # True while thread is active
        self._next_run_frame = 0            # pipeline frame_id of next allowed run

    # ------------------------------------------------------------------
    def submit(self, frame: np.ndarray, tracks: list, frame_id: int) -> None:
        """Non-blocking: launch a recognition pass if one is not already running."""
        if frame_id < self._next_run_frame:
            return
        with self._lock:
            if self._running:
                return   # previous pass still in progress
            self._running = True
            self._next_run_frame = frame_id + self.run_every

        frame_copy  = frame.copy()
        tracks_copy = list(tracks)   # shallow copy of the list is enough
        t = threading.Thread(
            target=self._worker,
            args=(frame_copy, tracks_copy),
            daemon=True,
        )
        t.start()

    # ------------------------------------------------------------------
    def get_results(self) -> Dict[int, dict]:
        """Return the latest cached recognition results (thread-safe snapshot)."""
        with self._lock:
            return dict(self._cache)

    def evict(self, track_id: int) -> None:
        """Remove a stale track from the cache."""
        with self._lock:
            self._cache.pop(track_id, None)

    # ------------------------------------------------------------------
    def _worker(self, frame: np.ndarray, tracks: list) -> None:
        """Background worker: full-frame InsightFace + FAISS search."""
        try:
            # Run InsightFace on the FULL frame for best landmark alignment
            insight_faces = self.recognizer.embedder._app.get(frame)
            if not insight_faces:
                return

            new_results: Dict[int, dict] = {}
            for t in tracks:
                tid = t["track_id"]
                tb  = t["bbox"]   # (x1,y1,x2,y2)

                # Match InsightFace detection to this track by IoU
                best_face = None
                best_iou  = 0.25   # minimum IoU to consider a match
                for face in insight_faces:
                    iou = _iou(tb, face.bbox.tolist())
                    if iou > best_iou:
                        best_iou  = iou
                        best_face = face

                if best_face is None or best_face.normed_embedding is None:
                    continue

                emb = np.array(best_face.normed_embedding, dtype=np.float32)
                candidates = self.recognizer.identity_store.search(emb, top_k=1)
                if not candidates:
                    continue

                c       = candidates[0]
                matched = c["score"] >= self.recognizer.threshold
                new_results[tid] = {
                    "matched": matched,
                    "name":    c["name"] if matched else "Unknown",
                    "age":     c.get("age") if matched else None,
                    "score":   c["score"],
                }

            with self._lock:
                self._cache.update(new_results)

        except Exception as exc:
            logging.debug("_FrameRecognizer worker error: %s", exc)
        finally:
            with self._lock:
                self._running = False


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
    c          Capture & enroll face (name + age)
    s          Screenshot
    l          Toggle logging
    d          Toggle detect-only mode
    n          Toggle recognition overlay
    + / -      Adjust confidence (+-0.05)
    r          Reset tracker
    h / ?      Print this help
"""

_HELP = """
Face Tracker Controls
---------------------
  q          : Quit the application
  c          : Capture current face and enroll it (prompts for name + age)
  s          : Save a timestamped screenshot
  l          : Toggle session logging on/off
  d          : Toggle detection-only mode (hide track IDs)
  n          : Toggle recognition overlay on/off
  + or =     : Increase confidence threshold by 0.05
  -          : Decrease confidence threshold by 0.05
  r          : Reset tracker (clear all IDs)
  h or ?     : Print this help
"""


# ── recognition init ───────────────────────────────────────────────────────────

def _init_recognition(cfg: dict):
    """
    Initialise all face recognition components.

    Auto-creates ``data/`` directory and encryption key if they don't exist,
    so the user never has to run ``serve.py`` just to enroll a face.

    Returns
    -------
    (recognizer_obj, async_recognizer)  — fully initialised and ready.
    """
    from recognition.embedder import FaceEmbedder
    from recognition.identity_store import IdentityStore
    from recognition.consent_store import ConsentStore
    from recognition.recognizer import FaceRecognizer
    from recognition.async_recognizer import AsyncRecognizer
    from cryptography.fernet import Fernet

    rec_cfg = _get(cfg, "recognition") or {}
    data_dir = Path(rec_cfg.get("data_dir", "data"))
    key_path = data_dir / ".enc_key"

    # Auto-generate encryption key on first use
    if not key_path.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        enc_key = Fernet.generate_key()
        key_path.write_bytes(enc_key)
        logging.info("Generated new recognition encryption key: %s", key_path)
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
    async_rec = AsyncRecognizer(
        recognizer=recognizer_obj,
        verify_every_n_frames=int(rec_cfg.get("verify_every_n_frames", 30)),
    )
    logging.info(
        "Recognition ready (model=%s, threshold=%.2f)",
        rec_cfg.get("model", "buffalo_sc"),
        float(rec_cfg.get("threshold", 0.45)),
    )
    return recognizer_obj, async_rec


# ── enrollment overlay helpers ─────────────────────────────────────────────────

def _draw_status_bar(
    frame: np.ndarray,
    text: str,
    color: Tuple[int, int, int],
) -> None:
    """Draw a semi-transparent status bar at the bottom of the frame."""
    h, w = frame.shape[:2]
    bar_h = 40
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - bar_h), (w, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.70, frame, 0.30, 0, frame)
    cv2.putText(
        frame, text,
        (12, h - 12),
        cv2.FONT_HERSHEY_SIMPLEX, 0.60, color, 1, cv2.LINE_AA,
    )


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
        If True, pre-load the ArcFace recognizer at startup.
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

    # -- Recognition components -----------------------------------------------
    recognizer_obj  = None   # FaceRecognizer (needed for enroll)
    frame_recognizer = None  # _FrameRecognizer (background thread)
    show_recognition = False

    def _try_init_recognition():
        nonlocal recognizer_obj, frame_recognizer, show_recognition
        rec_obj, _ = _init_recognition(cfg)
        recognizer_obj  = rec_obj
        frame_recognizer = _FrameRecognizer(
            recognizer_obj,
            run_every=int(_get(cfg, "recognition", "verify_every_n_frames", default=25)),
        )
        show_recognition = True
        return True

    if recognize and not no_track:
        try:
            _try_init_recognition()
        except Exception as exc:
            logging.warning("Recognition disabled (import failed): %s", exc)

    # Auto-load recognition if saved identities exist on disk
    if not no_track and frame_recognizer is None:
        _data_dir = Path(_get(cfg, "recognition", "data_dir", default="data"))
        if (_data_dir / ".enc_key").exists() and (_data_dir / "identities.faiss.enc").exists():
            try:
                print("[Recognition] Saved identities found - loading recognition...")
                _try_init_recognition()
                print("[Recognition] Ready. Enrolled faces will be labelled automatically.")
            except Exception as exc:
                logging.warning("Could not auto-load recognition: %s", exc)

    # ── Enrollment state machine ────────────────────────────────────────────────
    # When user presses 'c':
    #   Phase 1 — auto-capture 3 face crops over ~30 frames
    #   Phase 2 — prompt for name + age in terminal
    #   Phase 3 — call recognizer.enroll() and show confirmation
    enroll = {
        "active": False,
        "crops": [],
        "next_frame": 0,
    }
    status_msg       = ""
    status_msg_until = 0
    recognition_cache: Dict[int, dict] = {}   # last known results, shown every frame

    # ── State ───────────────────────────────────────────────────────────────────
    frame_id = 0
    fps = 0.0
    detect_only = no_track
    last_detections: list = []
    last_tracks: list = []
    t_prev = time.perf_counter()

    window_name = "AI Face Tracker"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)

    logging.info("Pipeline running — press 'h' for controls.")

    # ── Frame loop ──────────────────────────────────────────────────────────────
    try:
        for frame, timestamp in video.frames():
            frame_id += 1
            fh, fw = frame.shape[:2]

            # ── Detection (every N frames) ──────────────────────────────────────
            if frame_id % detect_every == 0:
                last_detections = detector.detect(frame)

            # ── Tracking / detection-only ───────────────────────────────────────
            if detect_only or tracker is None:
                last_tracks = []
                visualizer.draw_detections(frame, last_detections)
            else:
                last_tracks = tracker.update(last_detections, frame)

            # ── Enrollment capture (Phase 1) ────────────────────────────────────
            if enroll["active"]:
                if last_detections and frame_id >= enroll["next_frame"]:
                    # Pick the largest detected face (most likely the enrolling person)
                    best = max(
                        last_detections,
                        key=lambda d: (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]),
                    )
                    x1 = max(0, int(best["bbox"][0]))
                    y1 = max(0, int(best["bbox"][1]))
                    x2 = min(fw, int(best["bbox"][2]))
                    y2 = min(fh, int(best["bbox"][3]))
                    if x2 > x1 and y2 > y1:
                        enroll["crops"].append(frame[y1:y2, x1:x2].copy())
                        enroll["next_frame"] = frame_id + 10  # next crop in ~10 frames

                n_caps = len(enroll["crops"])

                if n_caps >= 3:
                    # Phase 2 — terminal input (briefly pauses display)
                    enroll["active"] = False
                    print(f"\n[Enroll] 3 photos captured.")
                    try:
                        name = input("[Enroll] Enter name: ").strip()
                        age_raw = input("[Enroll] Enter age:  ").strip()
                        age = int(age_raw) if age_raw.isdigit() else None

                        if not name:
                            status_msg = "Enrollment cancelled (no name entered)"
                            print("[Enroll] Cancelled — no name given.")
                        else:
                            # Ensure recognition components are ready
                            if recognizer_obj is None:
                                _try_init_recognition()

                            recognizer_obj.enroll(
                                name=name,
                                face_crops=enroll["crops"],
                                purpose="live_enrollment",
                                retention_days=365,
                                enrolled_by="pipeline",
                                age=age,
                            )
                            age_str = f", {age}" if age is not None else ""
                            label = f"Enrolled: {name}{age_str}"
                            status_msg = f"✔  {label}"
                            print(f"[Enroll] {label}")

                            # Enable recognition overlay automatically
                            show_recognition = True

                    except ValueError as exc:
                        status_msg = f"Enrollment failed: {exc}"
                        logging.error("Enrollment error: %s", exc)
                    except Exception as exc:
                        status_msg = "Enrollment failed — see console"
                        logging.error("Enrollment error: %s", exc)

                    enroll["crops"] = []
                    status_msg_until = frame_id + 120  # show for ~4 s at 30 fps

            # -- Recognition (full-frame, background thread) -------------------
            recognition_results = None   # None = recognition off
            if frame_recognizer is not None and show_recognition and not detect_only and last_tracks:
                # Submit this frame for recognition (non-blocking; skipped if thread busy)
                frame_recognizer.submit(frame, last_tracks, frame_id)
                # Merge latest results into persistent cache
                for tid, res in frame_recognizer.get_results().items():
                    recognition_cache[tid] = res
                # Evict IDs no longer being tracked
                live_ids = {t["track_id"] for t in last_tracks}
                for stale in list(recognition_cache.keys()):
                    if stale not in live_ids:
                        del recognition_cache[stale]
                        frame_recognizer.evict(stale)
                recognition_results = recognition_cache

            # ── Draw tracked faces ──────────────────────────────────────────────
            if not detect_only and tracker is not None:
                visualizer.draw_tracks(frame, last_tracks, recognition_results)

            # ── Log ─────────────────────────────────────────────────────────────
            session_log.log_frame(frame_id, timestamp, last_tracks)

            # ── FPS ─────────────────────────────────────────────────────────────
            t_now = time.perf_counter()
            dt = t_now - t_prev
            fps = 1.0 / dt if dt > 0 else fps
            t_prev = t_now

            # ── HUD ─────────────────────────────────────────────────────────────
            if show_hud:
                visualizer.draw_hud(
                    frame, fps, frame_id,
                    len(last_tracks) if not detect_only else len(last_detections),
                    detector.conf_threshold,
                    session_log.enabled,
                )

            # ── Enrollment status bar ───────────────────────────────────────────
            if enroll["active"]:
                n_caps = len(enroll["crops"])
                _draw_status_bar(
                    frame,
                    f"[c]  Hold still — capturing photo {n_caps + 1}/3 ...",
                    (0, 220, 255),
                )
            elif status_msg and frame_id <= status_msg_until:
                color = (0, 200, 80) if status_msg.startswith("✔") else (0, 100, 255)
                _draw_status_bar(frame, status_msg, color)

            # ── Display ─────────────────────────────────────────────────────────
            cv2.imshow(window_name, frame)

            # Static image: wait for keypress before continuing
            wait_ms = 0 if video.is_image else 1
            key = cv2.waitKey(wait_ms) & 0xFF

            # ── Key handling ────────────────────────────────────────────────────
            if key == ord("q") or key == 27:  # q or ESC
                logging.info("Quit requested.")
                break

            elif key == ord("c"):
                # ── Enroll current face ─────────────────────────────────────────
                if detect_only or tracker is None:
                    print("[Enroll] Enable tracking mode (remove --no-track) to enroll.")
                elif enroll["active"]:
                    print("[Enroll] Already capturing — please wait.")
                elif not last_detections:
                    status_msg = "No face detected — face the camera and try again"
                    status_msg_until = frame_id + 90
                    print("[Enroll] No face visible. Look at the camera and press 'c' again.")
                else:
                    enroll["active"] = True
                    enroll["crops"] = []
                    enroll["next_frame"] = frame_id  # capture first crop immediately
                    print("[Enroll] Starting capture — hold still...")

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
                    for t in last_tracks:
                        async_recognizer.evict(t["track_id"])
                logging.info("Tracker reset.")

            elif key == ord("n"):
                if frame_recognizer is not None:
                    show_recognition = not show_recognition
                    logging.info("Recognition overlay: %s", "ON" if show_recognition else "OFF")
                else:
                    # Lazy-init recognition (loads any previously enrolled faces)
                    try:
                        print("[Recognition] Loading...")
                        _try_init_recognition()
                        print("[Recognition] Ready.")
                    except Exception as exc:
                        logging.warning("Could not load recognition: %s", exc)
                        print("[Recognition] No saved faces found - press 'c' to enroll first.")

            elif key in (ord("h"), ord("?")):
                print(_HELP)

            # Static image: any key quits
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
        help="Pre-load face recognition at startup (otherwise loaded on first 'c' press).",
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
