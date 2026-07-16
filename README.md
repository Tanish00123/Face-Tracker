# AI Face Tracker v1.1

A production-quality, real-time face detection, tracking, and **recognition** system built with **YOLOv8**, **ByteTrack**, **InsightFace ArcFace**, and **FastAPI**.

```
 Camera/Image → Frame Grabber → Detector → Tracker → Visualizer
                                           (ByteTrack) (bbox+ID+name+HUD)
                                                            │
                             ┌──────────────────────────────┤
                             ↓                              ↓
                      AsyncRecognizer               Session Logger
                    (InsightFace ArcFace)           (async CSV)
                       FAISS + Fernet
```

---

## Features

- **Detection** — YOLOv8-face (WIDER FACE trained) in real-time at ≥ 20 FPS on CPU
- **Tracking** — ByteTrack multi-face tracking with stable IDs across frames
- **Recognition** — InsightFace ArcFace identity matching with FAISS vector search
- **Security** — AES-128 encryption at rest, API-key RBAC, SQLite audit log, consent records
- **REST API** — FastAPI with `/identities` (CRUD, DSAR export) and `/recognize` endpoints
- **Logging** — Async CSV/JSON session logs + timestamped screenshots
- **Benchmarks** — Per-stage latency, FPS, ID-switch rate, CPU/GPU usage

---

## Requirements

| Requirement | Version |
|---|---|
| Python | 3.9 – 3.13 |
| RAM | ≥ 4 GB (8 GB recommended) |
| Webcam | Any USB/built-in, 720p capable |
| GPU | Optional (CUDA or MPS) — CPU works fine |

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/Tanish00123/Face-Tracker.git face_tracker
cd face_tracker

# 2. Create and activate virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS / Linux

# 3. Install all dependencies
pip install -r requirements.txt
```

---

## Model Weights

Download the YOLOv8 face model and place it in `weights/`:

```bash
# Source: https://github.com/akanametov/yolov8-face
# Place at: weights/yolov8n-face.pt
```

The InsightFace `buffalo_sc` model (~85 MB) downloads automatically on first run.

---

## Usage

### Live Webcam

```bash
python pipeline.py
```

### With Face Recognition Overlay

```bash
# Step 1 — start the recognition API server (first time generates keys)
python serve.py

# Step 2 — enroll a face via the API docs at http://localhost:8000/docs
#           (POST /identities with your name + face photo)

# Step 3 — run the tracker with recognition overlay
python pipeline.py --recognize
```

### Other Modes

```bash
python pipeline.py --source 1          # second webcam
python pipeline.py --source photo.jpg  # static image
python pipeline.py --source video.mp4  # video file
python pipeline.py --no-track          # detection only
```

---

## Live Controls

| Key | Action |
|---|---|
| `q` | Quit |
| `s` | Save screenshot |
| `l` | Toggle session logging on/off |
| `d` | Toggle detect-only mode |
| `n` | Toggle recognition name overlay on/off |
| `+` / `=` | Increase confidence threshold +0.05 |
| `-` | Decrease confidence threshold -0.05 |
| `r` | Reset tracker (clear all IDs) |
| `h` / `?` | Print help |

---

## Recognition API

Start the server:
```bash
python serve.py          # http://localhost:8000/docs
python serve.py --port 9000 --host 0.0.0.0
```

### Endpoints

| Method | Endpoint | Role | Description |
|---|---|---|---|
| `POST` | `/identities` | admin | Enroll a new identity (1–5 face images) |
| `GET` | `/identities` | admin | List all enrolled identities |
| `GET` | `/identities/{id}` | admin | Get identity info |
| `PATCH` | `/identities/{id}` | admin | Update name or re-enroll |
| `DELETE` | `/identities/{id}` | admin | Delete identity (GDPR erasure) |
| `GET` | `/identities/{id}/export` | admin | DSAR data export |
| `DELETE` | `/identities/bulk/delete` | admin | Bulk delete |
| `POST` | `/recognize` | user | Recognize a face from image |
| `GET` | `/health` | — | Health check |

### API Keys

Generated automatically in `api_keys.yaml` on first server start (gitignored).
Pass as `X-API-Key` header.

### Security

| Control | Implementation |
|---|---|
| Embeddings encrypted at rest | Fernet (AES-128-CBC) |
| Raw images not stored | In-memory only during enrollment |
| API authentication | `X-API-Key` header |
| Role-based access | `admin` (enroll/delete/export) vs `user` (recognize) |
| Audit log | Every action logged to `data/consent.db` |
| Consent required | Logged before any biometric data is stored |
| Rate limiting | 60/min recognize, 10/min enroll |

> ⚠️ **Known limitation**: No liveness detection. A photo held up to the camera may fool the system. Recommend liveness detection before any production/security use.

---

## Benchmarking

```bash
python benchmark.py                    # 500-frame webcam benchmark
python benchmark.py --source video.mp4 --frames 200
```

---

## Testing

```bash
# All tests
pytest tests/ -v

# Recognition tests only (fast — mocked embedder, no model needed)
pytest tests/test_recognition.py tests/test_api_auth.py tests/test_api_integration.py -v
```

---

## Configuration

Edit [`config.yaml`](config.yaml):

```yaml
detector:
  weights: "weights/yolov8n-face.pt"
  conf_threshold: 0.45
  device: "auto"             # cpu | cuda | mps | auto

pipeline:
  detect_every_n_frames: 1   # set to 2-3 for faster FPS

recognition:
  model: "buffalo_sc"        # buffalo_sc (fast) or buffalo_l (accurate)
  threshold: 0.45            # cosine similarity threshold
  verify_every_n_frames: 30  # re-verify each track every N frames
  data_dir: "data"           # encrypted store directory
```

---

## Project Structure

```
face_tracker/
├── capture/              Threaded frame acquisition
├── detector/             YOLOv8 face detection
├── tracker/              ByteTrack multi-face tracking
├── visualizer/           Overlay rendering (bbox, HUD, recognition labels)
├── logger/               Async CSV/JSON logging + screenshots
├── recognition/          Face recognition module
│   ├── embedder.py         InsightFace ArcFace embeddings
│   ├── identity_store.py   FAISS + Fernet encrypted store
│   ├── consent_store.py    SQLite consent records + audit log
│   ├── recognizer.py       Enroll / recognize / delete / export
│   └── async_recognizer.py ThreadPool wrapper for pipeline
├── api/                  FastAPI REST service
│   ├── app.py              App factory + lifespan
│   ├── auth.py             API key RBAC
│   ├── rate_limit.py       slowapi rate limiting
│   ├── schemas.py          Pydantic models
│   └── routes/             identities.py, recognize.py
├── tests/                Unit + integration + security tests
├── data/                 Encrypted store (gitignored)
├── weights/              Model checkpoints (gitignored)
├── output/               Logs and screenshots (gitignored)
├── pipeline.py           Main tracker entry point
├── serve.py              Recognition API server entry point
├── benchmark.py          Benchmarking harness
├── config.yaml           Runtime configuration
└── requirements.txt      Dependencies
```

---

## Quick Start (copy-paste)

```powershell
cd T:\Tanish\Projects\FaceTracker\face_tracker
.\venv\Scripts\activate

# Terminal 1 — start recognition API
python serve.py

# Terminal 2 — run tracker with recognition
python pipeline.py --recognize
```

---

## License

Research and educational use.
- YOLOv8: AGPL-3.0 ([Ultralytics](https://github.com/ultralytics/ultralytics))
- InsightFace: Apache 2.0
- ByteTrack via boxmot: MIT

*Built for the AI Face Tracker project.*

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
1. Open terminal in folder and type-  .\venv\Scripts\activate
2. Then to run the tracker type - python pipeline.py
