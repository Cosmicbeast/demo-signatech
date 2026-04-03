# SignaTech Demo — Real-Time ISL Gesture Recognition

A simplified, self-contained version of SignaTech for project demos.
Runs the core vision + gesture recognition pipeline **without NLP, TTS, or WebSocket dependencies**.

---

## Quick Start

```bash
# 1. Install dependencies (only 4 packages)
pip install -r requirements.txt

# 2. Run
python run_simple.py
```

---

## What It Does

1. **Opens your webcam** and runs MediaPipe hand tracking (21 keypoints)
2. **Preprocesses landmarks** — wrist-centering + scale normalization → 63-float vector
3. **Classifies gestures** using ONNX model (if model file is present)
4. **Temporal smoothing** — sliding window + majority vote + cooldown filtering
5. **Maps gestures → words** from 20-word ISL vocabulary
6. **Builds sentences** with pause-based completion detection
7. **Displays everything** on a live OpenCV HUD overlay

> **Note:** If `gesture_model/isl_gesture_model.onnx` is not present, the app still runs with hand tracking and HUD — gesture classification is gracefully disabled.

---

## Keyboard Shortcuts

| Key | Action |
|-----|--------|
| **Q** | Quit |
| **R** | Reset sentence buffer + smoother |
| **F** | Force complete current sentence |
| **S** | Print pipeline stats to console |

---

## ISL Gesture Vocabulary (20 words)

| ID | Word       | ID | Word       |
|----|------------|----|------------|
| 0  | YES        | 10 | GO         |
| 1  | NO         | 11 | NAME       |
| 2  | PLEASE     | 12 | STOP       |
| 3  | WATER      | 13 | I          |
| 4  | THANK YOU  | 14 | YOU        |
| 5  | HELP       | 15 | SORRY      |
| 6  | EAT        | 16 | GOOD       |
| 7  | HELLO      | 17 | BAD        |
| 8  | SLEEP      | 18 | MORE       |
| 9  | COME       | 19 | LESS       |

---

## Project Structure

```
signatech-demo/
├── run_simple.py            ← Entry point (run this)
├── requirements.txt         ← Minimal dependencies
├── gesture_map.json         ← Gesture ID → word mapping
├── hand_landmarker.task     ← MediaPipe hand model (7.4 MB)
│
├── vision/
│   ├── mediapipe_tracker.py ← Webcam + MediaPipe hand detection
│   └── preprocess.py        ← Landmark preprocessing (63-float vector)
│
├── gesture_model/
│   └── inference.py         ← ONNX/TFLite model inference
│
├── pipeline/
│   ├── smoothing.py         ← Temporal smoothing (5-layer filter)
│   ├── command_mapper.py    ← Gesture ID → word lookup
│   └── sentence_builder.py  ← Pause-based sentence completion
│
└── utils/
    └── config.py            ← Centralized configuration
```

---

## Pipeline Architecture

```
Webcam → MediaPipe Hand Tracking → Landmark Preprocessing
    → Gesture Classification → Temporal Smoothing
    → Word Mapping → Sentence Builder → OpenCV HUD Display
```

---

## Dependencies

- **opencv-python** — Webcam capture + HUD overlay
- **mediapipe** — Hand landmark detection (21 keypoints)
- **numpy** — Array operations
- **onnxruntime** — ML model inference

**NOT needed:** transformers, torch, pyttsx3, gtts, websockets

---

## Contributors

- Navneet – Vision & Gesture Recognition
- Anjishnu – Backend, NLP, Speech, Integration
