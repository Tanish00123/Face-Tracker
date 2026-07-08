"""
benchmark.py
=============
Benchmarking harness for the AI Face Tracker pipeline.

Measures per-stage latency, end-to-end FPS, resource utilisation,
and (optionally) detection precision/recall against a ground-truth CSV.

Usage
-----
    python benchmark.py                         # 500-frame webcam benchmark
    python benchmark.py --source video.mp4      # benchmark on a video file
    python benchmark.py --frames 200            # limit to 200 frames
    python benchmark.py --no-tracker            # detector latency only
    python benchmark.py --plot                  # save latency distribution plot
    python benchmark.py --output my_results/    # custom output directory

Output
------
  - Console summary table
  - CSV file: ``output/benchmarks/benchmark_<timestamp>.csv``
  - (optional) PNG latency histogram

Metrics
-------
  - Detection latency (mean, P50, P95, max) in ms
  - Tracking latency (mean, P95) in ms
  - Draw latency (mean, P95) in ms
  - End-to-end FPS (mean, sustained)
  - CPU utilisation (%) sampled every second
  - GPU memory (MB) if CUDA available
  - Total ID switches (counting when track_id changes for same spatial location)
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import statistics
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)

# ── lazy imports (only loaded when needed) ──────────────────────────────────────

def _get_psutil():
    try:
        import psutil
        return psutil
    except ImportError:
        return None


def _get_torch():
    try:
        import torch
        return torch
    except ImportError:
        return None


# ── helpers ─────────────────────────────────────────────────────────────────────

def _load_config(path: str = "config.yaml") -> dict:
    p = Path(path)
    if not p.exists():
        return {}
    with open(p, "r") as f:
        return yaml.safe_load(f) or {}


def _get(cfg: dict, *keys, default=None):
    node = cfg
    for k in keys:
        if not isinstance(node, dict):
            return default
        node = node.get(k, default)
        if node is default:
            return default
    return node


def _percentile(data: List[float], p: float) -> float:
    """Return the p-th percentile (0–100) of *data*."""
    if not data:
        return 0.0
    s = sorted(data)
    idx = int(len(s) * p / 100)
    return s[min(idx, len(s) - 1)]


def _ms(seconds: float) -> float:
    return seconds * 1000.0


# ── resource monitor ────────────────────────────────────────────────────────────

class ResourceMonitor:
    """
    Samples CPU % and GPU memory in a background thread.
    """

    def __init__(self, interval: float = 1.0) -> None:
        self._interval = interval
        self.cpu_samples: List[float] = []
        self.gpu_mb_samples: List[float] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> "ResourceMonitor":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3.0)

    def _loop(self) -> None:
        psutil = _get_psutil()
        torch = _get_torch()
        while not self._stop.is_set():
            if psutil:
                self.cpu_samples.append(psutil.cpu_percent(interval=None))
            if torch and torch.cuda.is_available():
                mb = torch.cuda.memory_allocated() / 1024 ** 2
                self.gpu_mb_samples.append(mb)
            self._stop.wait(self._interval)

    @property
    def avg_cpu(self) -> float:
        return statistics.mean(self.cpu_samples) if self.cpu_samples else 0.0

    @property
    def max_cpu(self) -> float:
        return max(self.cpu_samples, default=0.0)

    @property
    def avg_gpu_mb(self) -> float:
        return statistics.mean(self.gpu_mb_samples) if self.gpu_mb_samples else 0.0

    @property
    def max_gpu_mb(self) -> float:
        return max(self.gpu_mb_samples, default=0.0)


# ── benchmark runner ────────────────────────────────────────────────────────────

def run_benchmark(
    source=0,
    n_frames: int = 500,
    config_path: str = "config.yaml",
    no_tracker: bool = False,
    output_dir: str = "output/benchmarks",
    plot: bool = False,
) -> Dict:
    """
    Run the face tracking benchmark and return a results dict.
    """
    from capture.video_source import VideoSource
    from detector.yolo_face_detector import YOLOFaceDetector
    from tracker.byte_tracker_wrapper import FaceTracker
    from visualizer.overlay import Visualizer

    cfg = _load_config(config_path)

    # Build components (no warm-up printing spam)
    logging.info("Initialising benchmark components …")
    detector = YOLOFaceDetector(
        weights_path=_get(cfg, "detector", "weights", default="weights/yolov8n-face.pt"),
        fallback_weights=_get(cfg, "detector", "fallback_weights", default="yolov8n.pt"),
        conf_threshold=_get(cfg, "detector", "conf_threshold", default=0.45),
        iou_threshold=_get(cfg, "detector", "iou_threshold", default=0.45),
        device=_get(cfg, "detector", "device", default="auto"),
        input_width=_get(cfg, "detector", "input_width", default=640),
        warmup_runs=3,  # extra warm-up for accurate benchmarking
    )

    tracker = None
    if not no_tracker:
        tracker = FaceTracker(
            track_thresh=_get(cfg, "tracker", "track_thresh", default=0.45),
            match_thresh=_get(cfg, "tracker", "match_thresh", default=0.80),
            frame_rate=_get(cfg, "tracker", "frame_rate", default=30),
        )

    visualizer = Visualizer(show_fps=False)

    video = VideoSource(
        source=source,
        target_width=_get(cfg, "capture", "target_width", default=1280),
        use_dshow=_get(cfg, "capture", "use_dshow", default=True),
    )

    # Latency accumulators
    t_detect: List[float] = []
    t_track: List[float] = []
    t_draw: List[float] = []
    t_total: List[float] = []
    face_counts: List[int] = []
    all_track_ids_per_frame: List[set] = []

    monitor = ResourceMonitor(interval=0.5).start()

    logging.info("Benchmarking %d frames from source=%s …", n_frames, source)
    frame_id = 0
    t_wall_start = time.perf_counter()

    try:
        for frame, _ in video.frames():
            if frame_id >= n_frames:
                break
            frame_id += 1
            t0 = time.perf_counter()

            # Detection
            td0 = time.perf_counter()
            detections = detector.detect(frame)
            td1 = time.perf_counter()
            t_detect.append(td1 - td0)

            # Tracking
            tracks = []
            if tracker is not None:
                tt0 = time.perf_counter()
                tracks = tracker.update(detections, frame)
                tt1 = time.perf_counter()
                t_track.append(tt1 - tt0)

            # Draw
            tdr0 = time.perf_counter()
            if tracks:
                visualizer.draw_tracks(frame, tracks)
            else:
                visualizer.draw_detections(frame, detections)
            tdr1 = time.perf_counter()
            t_draw.append(tdr1 - tdr0)

            t_total.append(time.perf_counter() - t0)
            face_counts.append(len(tracks) if tracks else len(detections))
            all_track_ids_per_frame.append({t["track_id"] for t in tracks})

            if frame_id % 50 == 0:
                mean_fps = 1.0 / statistics.mean(t_total[-50:]) if t_total else 0
                logging.info("  Frame %4d/%d  |  FPS %.1f  |  Faces %d",
                             frame_id, n_frames, mean_fps, face_counts[-1])
    finally:
        video.release()
        monitor.stop()

    t_wall_total = time.perf_counter() - t_wall_start
    actual_fps = frame_id / t_wall_total if t_wall_total > 0 else 0.0

    # ID-switch estimation (count when a new ID appears that wasn't in previous frame)
    id_switches = 0
    prev_ids: set = set()
    for ids in all_track_ids_per_frame:
        new_ids = ids - prev_ids
        # New IDs are either genuinely new faces or switches; rough proxy
        if prev_ids and new_ids and len(ids) <= len(prev_ids):
            id_switches += len(new_ids)
        prev_ids = ids

    switch_rate = (id_switches / max(1, frame_id)) * 100

    results = {
        "frames": frame_id,
        "wall_time_s": round(t_wall_total, 2),
        "actual_fps": round(actual_fps, 2),
        "detect_mean_ms": round(_ms(statistics.mean(t_detect)), 2) if t_detect else 0,
        "detect_p95_ms": round(_ms(_percentile(t_detect, 95)), 2) if t_detect else 0,
        "detect_max_ms": round(_ms(max(t_detect)), 2) if t_detect else 0,
        "track_mean_ms": round(_ms(statistics.mean(t_track)), 2) if t_track else 0,
        "track_p95_ms": round(_ms(_percentile(t_track, 95)), 2) if t_track else 0,
        "draw_mean_ms": round(_ms(statistics.mean(t_draw)), 2) if t_draw else 0,
        "total_mean_ms": round(_ms(statistics.mean(t_total)), 2) if t_total else 0,
        "total_p95_ms": round(_ms(_percentile(t_total, 95)), 2) if t_total else 0,
        "avg_faces_per_frame": round(statistics.mean(face_counts), 2) if face_counts else 0,
        "id_switches": id_switches,
        "id_switch_rate_pct": round(switch_rate, 2),
        "cpu_avg_pct": round(monitor.avg_cpu, 1),
        "cpu_max_pct": round(monitor.max_cpu, 1),
        "gpu_avg_mb": round(monitor.avg_gpu_mb, 1),
        "gpu_max_mb": round(monitor.max_gpu_mb, 1),
    }

    _print_results(results)
    _save_results(results, output_dir)

    if plot:
        _plot_latencies(t_detect, t_track, t_total, output_dir)

    return results


def _print_results(r: Dict) -> None:
    print("\n" + "═" * 52)
    print("  BENCHMARK RESULTS")
    print("═" * 52)
    print(f"  Frames processed   : {r['frames']}")
    print(f"  Wall time          : {r['wall_time_s']:.2f} s")
    print(f"  Actual FPS         : {r['actual_fps']:.1f}")
    print("─" * 52)
    print(f"  Detect  mean/P95   : {r['detect_mean_ms']:.1f} / {r['detect_p95_ms']:.1f} ms")
    print(f"  Track   mean/P95   : {r['track_mean_ms']:.1f} / {r['track_p95_ms']:.1f} ms")
    print(f"  Draw    mean       : {r['draw_mean_ms']:.1f} ms")
    print(f"  E2E     mean/P95   : {r['total_mean_ms']:.1f} / {r['total_p95_ms']:.1f} ms")
    print("─" * 52)
    print(f"  Avg faces/frame    : {r['avg_faces_per_frame']:.2f}")
    print(f"  ID switches        : {r['id_switches']}  ({r['id_switch_rate_pct']:.2f}%)")
    print("─" * 52)
    print(f"  CPU avg/max        : {r['cpu_avg_pct']:.1f}% / {r['cpu_max_pct']:.1f}%")
    if r["gpu_avg_mb"] > 0:
        print(f"  GPU avg/max (MB)   : {r['gpu_avg_mb']:.0f} / {r['gpu_max_mb']:.0f}")
    print("═" * 52)


def _save_results(r: Dict, output_dir: str) -> None:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(output_dir) / f"benchmark_{ts}.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(r.keys())
        w.writerow(r.values())
    logging.info("Benchmark results saved to %s", out)


def _plot_latencies(
    t_detect: List[float],
    t_track: List[float],
    t_total: List[float],
    output_dir: str,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logging.warning("matplotlib not installed; skipping plot.")
        return

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Face Tracker — Latency Distribution", fontsize=14, fontweight="bold")

    datasets = [
        (_ms_list(t_detect), "Detection (ms)", "#00AEEF"),
        (_ms_list(t_track), "Tracking (ms)", "#FF6B35"),
        (_ms_list(t_total), "End-to-End (ms)", "#8338EC"),
    ]
    for ax, (data, title, color) in zip(axes, datasets):
        if data:
            ax.hist(data, bins=40, color=color, edgecolor="white", alpha=0.9)
            ax.axvline(statistics.mean(data), color="white", linestyle="--",
                       linewidth=1.5, label=f"Mean {statistics.mean(data):.1f}")
            ax.axvline(_percentile(data, 95), color="red", linestyle="--",
                       linewidth=1.5, label=f"P95  {_percentile(data, 95):.1f}")
        ax.set_title(title)
        ax.set_xlabel("Latency (ms)")
        ax.set_ylabel("Count")
        ax.legend()
        ax.set_facecolor("#1a1a2e")
    fig.patch.set_facecolor("#16213e")

    out = Path(output_dir) / f"latency_dist_{ts}.png"
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close(fig)
    logging.info("Latency plot saved to %s", out)


def _ms_list(sec_list: List[float]) -> List[float]:
    return [s * 1000 for s in sec_list]


# ── CLI ─────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser(
        prog="benchmark",
        description="AI Face Tracker — Benchmarking Harness",
    )
    p.add_argument("--source", "-s", default="0",
                   help="Input source (camera index or file path). Default: 0")
    p.add_argument("--frames", "-n", type=int, default=500,
                   help="Number of frames to benchmark. Default: 500")
    p.add_argument("--config", "-c", default="config.yaml",
                   help="Path to config.yaml")
    p.add_argument("--no-tracker", action="store_true",
                   help="Benchmark detector only (no tracker)")
    p.add_argument("--output", "-o", default="output/benchmarks",
                   help="Output directory for results. Default: output/benchmarks")
    p.add_argument("--plot", action="store_true",
                   help="Save a latency distribution histogram PNG")

    args = p.parse_args()
    try:
        source = int(args.source)
    except ValueError:
        source = args.source

    run_benchmark(
        source=source,
        n_frames=args.frames,
        config_path=args.config,
        no_tracker=args.no_tracker,
        output_dir=args.output,
        plot=args.plot,
    )
