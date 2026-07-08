# AI Face Tracker

A production-quality, real-time face detection and tracking system built with **YOLOv8**, **ByteTrack**, and **OpenCV**.

```
 ┌─────────────┐   ┌──────────────┐   ┌────────────┐   ┌─────────────┐   ┌──────────────┐
 │ Camera/Image │→  │Frame Grabber │→  │  Detector  │→  │   Tracker   │→  │  Visualizer  │
 │    Input     │   │ (threaded Q) │   │(YOLOv8-face)│  │ (ByteTrack) │   │ (bbox+ID+HUD)│
 └─────────────┘   └──────────────┘   └────────────┘   └─────────────┘   └──────┬───────┘
                                                                                   │
                                                          ┌────────────────────────┤
                                                          ↓                        ↓
                                                   ┌──────────────┐       ┌──────────────┐
                                                   │ Session Logger│      │  CV2 Window  │
                                                   │ (async CSV)  │      │  / imwrite   │
                                                   └──────────────┘      └──────────────┘
```

---

## Features

- **F1** — Detect faces in static images (JPEG/PNG)
- **F2** — Real-time webcam detection at ≥ 20 FPS (CPU)
- **F3** — Multi-face tracking with stable IDs across frames (ByteTrack)
- **F4** — Corner-accent bounding boxes with per-ID colours + confidence labels
- **F5** — Timestamped screenshot saving + async CSV/JSON-L session logs
- **Benchmark harness** — per-stage latency, FPS, ID-switch rate, CPU/GPU usage

---

## Requirements

| Requirement | Version |
|---|---|
| Python | 3.9 – 3.12 |
| RAM | ≥ 4 GB (8 GB recommended) |
| Webcam | Any USB/built-in, 720p capable |
| GPU | Optional (CUDA or MPS) — CPU works fine |

---

## Installation

```bash
# 1. Clone the repository
git clone <your-repo-url> face_tracker
cd face_tracker

# 2. Create a virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Model Weights

The tracker uses a **YOLOv8 face-detection model**.

### Option A — YOLOv8-face (recommended, most accurate)

Download from the community model hub:

```bash
# Using wget / curl (or download manually)
# Source: https://github.com/akanametov/yolov8-face (WIDER FACE trained)
# Place the .pt file in the weights/ directory:

curl -L -o weights/yolov8n-face.pt \
  https://github.com/akanametov/yolov8-face/releases/download/v0.0.0/yolov8n-face.pt
```

Verify the file exists: `weights/yolov8n-face.pt`

### Option B — Standard YOLOv8 (auto-download, no setup)

If no weights are found in `weights/`, the system automatically downloads `yolov8n.pt` (COCO-trained, detects "person" class). This works but is less accurate on small/angled faces.

No action needed — just run the pipeline and it will download on first launch.

---

## Usage

### Live Webcam (default)

```bash
python pipeline.py
```

### Specific Camera Index

```bash
python pipeline.py --source 1
```

### Static Image

```bash
python pipeline.py --source path/to/photo.jpg
```

### Video File

```bash
python pipeline.py --source path/to/video.mp4
```

### Detection Only (no tracking)

```bash
python pipeline.py --no-track
```

### Custom Config

```bash
python pipeline.py --config my_config.yaml
```

---

## Live Controls

| Key | Action |
|---|---|
| `q` | Quit |
| `s` | Save screenshot |
| `l` | Toggle session logging on/off |
| `d` | Toggle detect-only mode (hide IDs) |
| `+` / `=` | Increase confidence threshold +0.05 |
| `-` | Decrease confidence threshold -0.05 |
| `r` | Reset tracker (clear all IDs) |
| `h` / `?` | Print help |

---

## Benchmarking

```bash
# 500-frame webcam benchmark (default)
python benchmark.py

# Custom source and frame count
python benchmark.py --source video.mp4 --frames 200

# Save latency distribution plot
python benchmark.py --plot

# Detector only (no tracker overhead)
python benchmark.py --no-tracker
```

**Sample output:**

```
════════════════════════════════════════════════════
  BENCHMARK RESULTS
════════════════════════════════════════════════════
  Frames processed   : 500
  Wall time          : 23.14 s
  Actual FPS         : 21.6
────────────────────────────────────────────────────
  Detect  mean/P95   : 38.2 / 52.1 ms
  Track   mean/P95   : 1.3 / 2.5 ms
  Draw    mean       : 0.8 ms
  E2E     mean/P95   : 40.3 / 55.4 ms
────────────────────────────────────────────────────
  Avg faces/frame    : 1.42
  ID switches        : 4  (0.80%)
  CPU avg/max        : 42.3% / 78.0%
════════════════════════════════════════════════════
```

Results are saved to `output/benchmarks/benchmark_<timestamp>.csv`.

---

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run only unit tests (fast — no model download needed for logger/visualizer)
pytest tests/test_logger.py tests/test_tracker.py -v

# Run integration tests (requires model weights)
pytest tests/test_integration.py tests/test_detector.py -v
```

---

## Configuration

All tuneable parameters live in [`config.yaml`](config.yaml).

Key settings:

```yaml
detector:
  weights: "weights/yolov8n-face.pt"
  conf_threshold: 0.45        # raise for fewer false positives
  device: "auto"              # "cpu", "cuda", "mps", or "auto"
  input_width: 640            # reduce for faster inference

tracker:
  track_thresh: 0.45
  lost_patience: 30           # frames to keep a lost track alive

pipeline:
  detect_every_n_frames: 1    # set to 2-3 for significant FPS boost
```

---

## Project Structure

```
face_tracker/
├── capture/              # Threaded frame acquisition
│   └── video_source.py
├── detector/             # YOLOv8 face detection
│   └── yolo_face_detector.py
├── tracker/              # ByteTrack multi-face tracking
│   └── byte_tracker_wrapper.py
├── visualizer/           # Overlay rendering (bbox, HUD, labels)
│   └── overlay.py
├── logger/               # Async CSV/JSON logging + screenshots
│   └── session_logger.py
├── tests/                # pytest unit + integration tests
│   ├── test_detector.py
│   ├── test_tracker.py
│   ├── test_logger.py
│   └── test_integration.py
├── weights/              # Model checkpoints (git-ignored)
├── output/               # Logs and screenshots (git-ignored)
├── pipeline.py           # Main entry point
├── benchmark.py          # Benchmarking harness
├── config.yaml           # Runtime configuration
└── requirements.txt      # Pinned dependencies
```

---

## Performance Targets (MVP)

| Metric | Target | Notes |
|---|---|---|
| FPS | ≥ 20 (CPU, 720p) | Achievable with `detect_every_n_frames: 2` |
| Detection latency | < 50 ms/frame | yolov8n at 640px input |
| ID switch rate | < 5% / 500 frames | ByteTrack default config |
| Startup time | < 5 s | Includes model load + 2 warm-up runs |

---

## Tuning Tips

- **Faster FPS**: Set `detect_every_n_frames: 2` or `3` — the tracker interpolates between frames.
- **Higher accuracy**: Use `yolov8s-face.pt` (small) instead of nano, or lower `conf_threshold` to `0.35`.
- **GPU acceleration**: Install `torch` with CUDA support and set `device: "cuda"`.
- **Reduce memory**: Use `input_width: 480` for inference.

---

## License

This project is provided for research and educational use.
YOLOv8 is licensed under AGPL-3.0 (see [Ultralytics](https://github.com/ultralytics/ultralytics)).
YOLOv8-face weights (if used) are from [akanametov/yolov8-face](https://github.com/akanametov/yolov8-face).

---

*Built for the AI Face Tracker summer project.*

Running commands-
1. open terminal in folder and type-  .\venv\Scripts\activate
2. Then to run the tracker type - python pipeline.py
