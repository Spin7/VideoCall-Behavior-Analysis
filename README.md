# Multi-Person Real-Time Behavioral Tracking System

![Main Preview](2_Multimedia/VideloCall_main.png)

> Real-time behavioral analysis of video-call participants using **YOLO face detection**, **MediaPipe** landmark models, and **multi-region LBPH** face recognition — all running locally with no cloud dependency.

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Project Structure](#project-structure)
- [Architecture](#architecture)
- [Dependencies](#dependencies)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Gallery Setup Modes](#gallery-setup-modes)
- [Configuration Reference](#configuration-reference)
- [Modules](#modules)
- [Models](#models)
- [Known Limitations](#known-limitations)

---

## Overview

VideoCall Behavior Analysis captures a live stream (webcam, video file, or screen capture) and for each detected participant it computes:

| Signal | Method |
|---|---|
| Eye state (Open / Closed) | MediaPipe Face Landmarker + EAR ratio |
| Mouth state (Open / Closed) | MediaPipe Face Landmarker + MAR ratio |
| Facial expression (Neutral / Smile / Grimace) | Lip curvature in square-normalised space |
| Yawn detection | Sustained mouth-open threshold over N frames |
| Gaze / Focus | Iris displacement relative to eye centre |
| Hand gesture (Thumbs Up / Victory / Detected) | MediaPipe Hand Landmarker |
| Identity | Multi-region LBPH descriptor + SVD subspace matching |

Results are shown as a **9-tile mosaic** (up to 9 participants) overlaid with a per-person status panel.

---

## Key Features

- **Multi-person support** — tracks up to 9 participants simultaneously in a grid mosaic.
- **Screen capture mode** — can analyse any running video-call application without a physical camera.
- **Three gallery enrollment modes** — folder-based, live multi-frame, or quick single-frame.
- **ONNX runtime inference** — custom YOLO face detector runs on CPU with no GPU/PyTorch requirement at inference time.
- **EMA smoothing** — all metrics use Exponential Moving Average filters to reduce flicker.
- **Fully configurable** — all thresholds and hyperparameters are centralised in `config.py`.

---

## Project Structure

```
VideoCall_Behavior_Analysis_Project/
|
+-- 1_VideoCall_Proyect/               # Main application package
|   +-- VideoCall_Behavior_Analysis.py # Entry point - input selection + main loop
|   +-- PersonTracking.py              # YOLO detection, identity matching, mosaic rendering
|   +-- FaceExpressions.py             # Eye / mouth / smile / yawn / gaze detection
|   +-- HandExpressions.py             # Hand gesture classification
|   +-- config.py                      # All tunable parameters (edit here, not in modules)
|   +-- gallery_builder.py            # Face Gallery generation (folder / live / single-frame)
|   |
|   +-- Face Gallery/                  # Default folder for image-based enrollment
|   |   +-- <PersonName>/              # One subfolder per person
|   |       +-- *.jpg / *.png
|   |
|   +-- test_files/                    # Sample assets for development
|   |   +-- meet_base_Trim.mp4         # Example video
|   |   +-- frame_faces.jpg
|   |
|   +-- utils/                         # Models, inference helpers & model assets
|       +-- caritas.onnx               # Custom YOLOv8 face detector (ONNX, CPU)
|       +-- caritas.pt                 # Original PyTorch weights (reference only)
|       +-- face_landmarker.task       # MediaPipe Face Landmarker model
|       +-- hand_landmarker.task       # MediaPipe Hand Landmarker model
|       +-- face_gallery2.pkl          # Persisted face gallery (auto-generated at runtime)
|       +-- Mediapipe_face_mesh.jpg    # Face mesh landmark reference diagram
|       +-- Mediapipe_hand_mesh.png    # Hand mesh landmark reference diagram
|       +-- Yolo_onnx_inference_test.py # Stand-alone ONNX inference sanity check
|
+-- 2_Multimedia/                      # Screenshots / demo captures
    +-- Capture1.png
    +-- Capture2.png
    +-- Capture3.png
```

---

## Architecture

```
VideoCall_Behavior_Analysis.py
|
+-- select_input_source()          <- Camera | Video file | Screen capture (mss)
|
+-- PersonTracker (PersonTracking.py)
|   +-- detect_faces()             <- caritas.onnx via ONNX Runtime
|   +-- compute_embedding()        <- Multi-region LBPH + HSV descriptor
|   +-- match_embedding()          <- Cosine (centroid + top-K) + SVD residual fallback
|   +-- expand_bbox()              <- Edge-detection / color expansion for call tile
|   +-- create_mosaic()            <- 9-tile display grid
|
+-- GalleryBuilder (gallery_builder.py)
|   +-- load_gallery_from_folder() <- Mode A: static images
|   +-- enroll_live_multiframe()   <- Mode B: interactive live enrollment
|   +-- initialize_targets()       <- Mode C: quick single-frame labeling
|
+-- FaceExpressions.py
|   +-- detect_eyes()
|   +-- detect_mouth()
|   +-- detect_smile_grimace_status()
|   +-- detect_yawn_status()
|   +-- detect_focus()
|
+-- HandExpressions.py
    +-- detect_thumbs_up()
    +-- detect_victory()
    +-- hand_expression()
```

---

## Dependencies

| Package | Purpose |
|---|---|
| `opencv-python` | Frame capture, drawing, display |
| `mediapipe` | Face & hand landmark inference |
| `numpy` | Numerical operations |
| `onnxruntime` | CPU-only YOLO face detection |
| `mss` | Cross-platform screen capture |

> **Python version:** 3.9 - 3.11 recommended (MediaPipe compatibility).

---

## Installation

```bash
# 1. Clone the repository
git clone <repo-url>
cd VideoCall_Behavior_Analysis_Project/1_VideoCall_Proyect

# 2. Create and activate a virtual environment (optional but recommended)
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux / macOS:
source venv/bin/activate

# 3. Install dependencies
pip install opencv-python mediapipe numpy onnxruntime mss
```

> The model files (`caritas.onnx`, `face_landmarker.task`, `hand_landmarker.task`) are already included in `utils/`. No additional downloads are required.

---

## Quick Start

```bash
cd 1_VideoCall_Proyect
python VideoCall_Behavior_Analysis.py
```

On launch you will be prompted twice:

1. **Select input source**
   ```
   1. Real-time Camera
   2. Video File
   3. Screen Capture
   ```

2. **Gallery setup** - choose how to register participants (see next section).

Press **ESC** at any time to exit.

---

## Gallery Setup Modes

The Face Gallery stores per-person embeddings used for identity matching across frames.

### Mode A - Load from image folder *(recommended for best accuracy)*

Organise photos in a subfolder per person under `Face Gallery/`:

```
Face Gallery/
    Lucas/
        photo1.jpg
        photo2.jpg
    Maria/
        front.png
```

Or place flat images named after the person:

```
Face Gallery/
    Lucas.jpg
    Maria.png
```

Select **A** at the gallery prompt. The system detects a face in each image, extracts an embedding, and builds an SVD subspace per person.

### Mode B - Live multi-frame enrollment *(best for real-time sources)*

Select **B** to open a live preview window.
Controls:

| Key | Action |
|---|---|
| `N` | Type a new person name in the terminal |
| `R` | Record 30 frames for the current person |
| `Q` | Finish enrollment and start the session |

### Mode C - Quick single-frame labeling *(legacy / fastest)*

Select **C** to grab a single frame, detect all faces, and assign names via console prompts.

### Mode S - Skip

If a gallery was already persisted from a previous session, select **S** to reuse it.

> The gallery is saved automatically after each enrollment and loaded at startup from `utils/face_gallery2.pkl`.

---

## Configuration Reference

All tunable parameters live in `config.py`. Edit only this file to adjust the system - no module code changes needed.

### Section 1 - YOLO Face Detection

| Parameter | Default | Description |
|---|---|---|
| `YOLO_CONF` | `0.6` | Minimum detection confidence |
| `YOLO_NMS_IOU` | `0.45` | IoU threshold for NMS |
| `YOLO_IMGSZ` | `256` | ONNX model input resolution (do not change) |

### Section 2 - Identity Matching

| Parameter | Default | Description |
|---|---|---|
| `COSINE_THRESH` | `0.72` | Minimum cosine similarity to accept a match |
| `EMBED_TOP_K_MATCH` | `3` | Top-K individual embeddings averaged for scoring |
| `RESIDUAL_THRESH` | `0.20` | SVD residual fallback threshold |
| `MAX_EMBS_PER_PERSON` | `50` | Maximum stored embeddings per person |
| `BBOX_ALPHA` | `0.10` | EMA factor for bounding-box smoothing |

### Section 3 - Eye Detection

| Parameter | Default | Description |
|---|---|---|
| `EYE_DIST_CLOSE` | `0.14` | Eye-aspect ratio below which eye is Closed |
| `EYE_DIST_OPEN` | `0.14` | Eye-aspect ratio above which eye is Open |
| `ALPHA_EYE` | `0.45` | EMA smoothing for eye ratio |

### Section 4 - Mouth / Smile / Grimace

| Parameter | Default | Description |
|---|---|---|
| `MOUTH_DIST_OPEN` | `0.05` | Mouth-aspect ratio threshold for Open state |
| `K_MAG_THRESH` | `0.08` | Curvature magnitude to trigger Smile/Grimace |
| `HYST_ON` / `HYST_OFF` | `1.05` / `0.95` | Hysteresis multipliers to reduce flickering |

### Section 5 - Yawn Detection

| Parameter | Default | Description |
|---|---|---|
| `YAWN_THRESH` | `0.25` | Mouth-open ratio that starts the yawn counter |
| `YAWN_MIN_FRAMES` | `10` | Consecutive frames above threshold to confirm yawn |

### Section 6 - Gaze / Focus

| Parameter | Default | Description |
|---|---|---|
| `DX_THRESH` | `0.16` | Max horizontal iris displacement for centred |
| `DY_THRESH` | `0.16` | Max vertical iris displacement for centred |
| `VERGENCE_THRESH` | `0.03` | Max iris-nose distance for vergence check |
| `ALPHA_GAZE` | `0.50` | EMA smoothing for iris position |

### Section 7 - Embedding Descriptor

| Parameter | Default | Description |
|---|---|---|
| `EMBED_FACE_SIZE` | `96` | Face crop size before descriptor extraction |
| `EMBED_GRID_ROWS/COLS` | `6 x 6` | Spatial grid for multi-region LBP |
| `EMBED_LBP_BINS` | `32` | Histogram bins per LBP cell |
| `EMBED_LBP_WEIGHT` | `0.80` | LBP texture weight in final descriptor |
| `EMBED_COLOR_WEIGHT` | `0.20` | HSV color weight in final descriptor |

---

## Modules

### VideoCall_Behavior_Analysis.py
Entry point. Handles input source selection, initialises all detectors, runs the main capture loop, and renders the mosaic + FPS overlay.

### PersonTracking.py
Contains the `PersonTracker` class:
- **ONNX inference** - letterboxing, NMS, bounding-box decoding.
- **Embedding** - multi-region LBPH + HSV descriptor.
- **Matching** - two-stage cosine + SVD residual matcher.
- **Bbox expansion** - detects call-window tile via Canny edges or sustained color change.
- **Mosaic rendering** - assembles per-person tiles into a display grid.

Gallery creation is **delegated** to `gallery_builder.py`.

### gallery_builder.py
Centralised face gallery utilities (lives at the root of `1_VideoCall_Proyect/`):
- `GalleryBuilder` class - wraps all enrollment modes.
- `gallery_setup_menu()` - interactive CLI menu (called by the main script).

### FaceExpressions.py
Stateful facial expression analysis using MediaPipe Face Landmarker (478 landmarks):
- Eyes (EAR-based), mouth, smile/grimace (lip curvature), yawn, iris-based focus.

### HandExpressions.py
Hand gesture detection using MediaPipe Hand Landmarker (21 landmarks):
- Thumbs Up, Victory (Peace sign), generic hand detection.

### config.py
Single source of truth for all numeric thresholds and hyperparameters.

---

## Models

| File | Size | Description |
|---|---|---|
| `utils/caritas.onnx` | ~44 MB | Custom YOLOv8 face detector exported to ONNX (256x256 input) |
| `utils/caritas.pt` | ~22 MB | Original PyTorch weights (training / fine-tuning reference) |
| `utils/face_landmarker.task` | ~3.6 MB | MediaPipe Face Landmarker (478 points + iris) |
| `utils/hand_landmarker.task` | ~7.8 MB | MediaPipe Hand Landmarker (21 points, up to 2 hands) |

---

## Known Limitations

- **Single-person face expressions** - MediaPipe Face Landmarker is initialised with `num_faces=1`. Only the dominant face in each cropped tile is analysed.
- **Identity matching is appearance-based** - significant lighting changes, occlusion, or very similar-looking people can cause mismatches. Adding more enrollment images improves robustness.
- **Screen capture latency** - `mss` introduces 1-3 frames of additional latency compared to direct camera capture.
- **No GPU acceleration** - ONNX Runtime is configured for CPU only. Inference is fast (~5-15 ms/face) but scales linearly with participant count.
- **Gallery persistence** - embeddings are stored as a pickle file. Deleting `utils/face_gallery2.pkl` resets the gallery to empty.

---

## Demo Video

[![Real-Time Video Call Behavior Analysis | YOLO + MediaPipe + LBPH Face Recognition](https://img.youtube.com/vi/Uhewsx7fz2M/maxresdefault.jpg)](https://youtu.be/Uhewsx7fz2M)

▶️ [Watch on YouTube](https://youtu.be/Uhewsx7fz2M)

