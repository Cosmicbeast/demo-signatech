"""
collect_and_train.py
---------------------
Data collection + training tool for adding new gestures.

Usage:
    python collect_and_train.py

Workflow:
    1. A window opens showing your webcam with hand landmarks.
    2. Type the gesture label in the terminal and press Enter.
    3. Hold your gesture in front of the camera.
    4. Press C to start capturing frames (default: 100 frames).
    5. Press S to stop early.
    6. Repeat for more gestures, or press Q to quit and retrain.

After quitting, the classifier is retrained from all CSVs and a
summary is printed. Run run_simple.py to use the updated model.

Keyboard shortcuts (OpenCV window):
    C  — start capturing frames for current label
    S  — stop capturing early
    Q  — quit and retrain
    R  — change label (prompts in terminal)
"""

import cv2
import csv
import sys
import time
import logging
import os
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from vision.mediapipe_tracker import VisionCapture
from gesture_model.csv_classifier import CSVClassifier, build_feature_vector, CSV_FEATURE_SIZE

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
logger = logging.getLogger("collect_and_train")

# ── Config ─────────────────────────────────────────────────────────────────
CSV_DIR        = Path("csv")
FRAMES_TARGET  = 100       # frames to capture per session
FONT           = cv2.FONT_HERSHEY_SIMPLEX

# Colors (BGR)
GREEN  = (0, 220, 100)
RED    = (60,  60, 220)
AMBER  = (0,  180, 255)
WHITE  = (255, 255, 255)
GRAY   = (160, 160, 160)
BG     = (20,  20,  20)


# ── CSV helpers ─────────────────────────────────────────────────────────────

def _csv_path(label: str) -> Path:
    """Return the CSV file path for a given label."""
    safe = label.strip().replace(" ", "_").replace("/", "-")
    return CSV_DIR / f"{safe}.csv"


def _write_header(path: Path) -> None:
    """Write the 126-column header to a new CSV file."""
    cols = []
    for side in ("LEFT", "RIGHT"):
        for i in range(21):
            cols += [f"{side}_x{i}", f"{side}_y{i}", f"{side}_z{i}"]
    cols.append("class")
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(cols)


def _append_row(path: Path, features: list, label: str) -> None:
    """Append one data row to the CSV."""
    with open(path, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(features + [label])


def _count_rows(path: Path) -> int:
    """Count data rows (excluding header) in a CSV."""
    if not path.exists():
        return 0
    with open(path, "r", encoding="utf-8") as f:
        return max(0, sum(1 for _ in f) - 1)


# ── HUD drawing ─────────────────────────────────────────────────────────────

def _draw_hud(frame, label: str, state: str, captured: int, target: int,
              hand_ok: bool, fps: float, total_per_label: dict):
    h, w = frame.shape[:2]

    # Top bar
    cv2.rectangle(frame, (0, 0), (w, 40), BG, -1)
    cv2.rectangle(frame, (0, 0), (w, 40), GRAY, 1)

    # Hand indicator
    dot_color = GREEN if hand_ok else RED
    cv2.circle(frame, (20, 20), 8, dot_color, -1)
    cv2.putText(frame, "Hand OK" if hand_ok else "No hand",
                (36, 26), FONT, 0.55, dot_color, 1, cv2.LINE_AA)

    # FPS
    cv2.putText(frame, f"FPS:{fps:.0f}", (w - 80, 26),
                FONT, 0.50, GRAY, 1, cv2.LINE_AA)

    # Current label
    cv2.putText(frame, f"Label: {label if label else '(none - press R)'}",
                (14, 75), FONT, 0.80, WHITE, 2, cv2.LINE_AA)

    # State + progress
    state_color = RED if state == "CAPTURING" else AMBER
    cv2.putText(frame, state, (14, 110), FONT, 0.70, state_color, 2, cv2.LINE_AA)

    if state == "CAPTURING":
        bar_w = w - 28
        cv2.rectangle(frame, (14, 118), (14 + bar_w, 130), GRAY, -1)
        fill = int(bar_w * min(1.0, captured / max(1, target)))
        cv2.rectangle(frame, (14, 118), (14 + fill, 130), GREEN, -1)
        cv2.putText(frame, f"{captured}/{target} frames",
                    (14, 148), FONT, 0.60, GREEN, 1, cv2.LINE_AA)

    # Collected summary (bottom)
    y = h - 10 - len(total_per_label) * 22
    cv2.rectangle(frame, (0, y - 14), (w, h), BG, -1)
    cv2.putText(frame, "Collected so far:", (10, y),
                FONT, 0.45, GRAY, 1, cv2.LINE_AA)
    for lbl, cnt in sorted(total_per_label.items()):
        y += 20
        cv2.putText(frame, f"  {lbl}: {cnt} frames",
                    (10, y), FONT, 0.45, WHITE, 1, cv2.LINE_AA)

    # Bottom controls
    cv2.rectangle(frame, (0, h - 28), (w, h), BG, -1)
    cv2.putText(frame, "C:capture  S:stop  R:change label  Q:quit+retrain",
                (8, h - 10), FONT, 0.38, GRAY, 1, cv2.LINE_AA)


# ── Retrain ─────────────────────────────────────────────────────────────────

def retrain():
    """Reload all CSVs and print a summary of the updated classifier."""
    print("\n" + "=" * 55)
    print("  Retraining classifier from all CSVs...")
    print("=" * 55)
    try:
        clf = CSVClassifier(str(CSV_DIR))
        clf.load()
        print(f"  Samples : {len(clf._X)}")
        print(f"  Classes : {clf.num_classes}")
        for i, lbl in enumerate(clf.labels):
            count = int((clf._y == i).sum())
            print(f"    [{i:>2}] {lbl:<25} {count} samples")
        print("=" * 55)
        print("  Done. Run run_simple.py to use the updated model.")
        print("=" * 55)
    except Exception as e:
        print(f"  Retrain failed: {e}")


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    CSV_DIR.mkdir(exist_ok=True)

    print("=" * 55)
    print("  SignaTech — Data Collection Tool")
    print("=" * 55)
    print("  Steps:")
    print("  1. Press R in the video window to set a gesture label")
    print("  2. Hold the gesture in front of the camera")
    print("  3. Press C to capture 100 frames")
    print("  4. Repeat for more gestures")
    print("  5. Press Q to quit and retrain")
    print("=" * 55)

    # Ask for initial label
    label = input("\nEnter gesture label to start (e.g. 'Hello'): ").strip()

    capture = VisionCapture(
        camera_index=0,
        frame_width=640,
        frame_height=480,
        max_hands=2,
        detection_confidence=0.70,
        tracking_confidence=0.50,
    )
    capture.open()

    # Track totals per label across the session
    total_per_label: dict = {}
    for csv_file in CSV_DIR.glob("*.csv"):
        lbl = csv_file.stem.replace("_", " ")
        total_per_label[lbl] = _count_rows(csv_file)

    state       = "READY"   # READY | CAPTURING
    captured    = 0
    fps_counter = 0
    fps_timer   = time.time()
    current_fps = 0.0

    print(f"\n  Label set to: '{label}'")
    print("  Press C in the video window to start capturing.\n")

    try:
        for frame, landmarks, both_hands in capture.stream():
            now = time.time()
            fps_counter += 1
            if now - fps_timer >= 1.0:
                current_fps = fps_counter / (now - fps_timer)
                fps_counter = 0
                fps_timer   = now

            hand_ok = landmarks is not None

            # ── Capture frame ──
            if state == "CAPTURING" and label:
                fv = build_feature_vector(both_hands["Left"], both_hands["Right"])
                path = _csv_path(label)
                if not path.exists():
                    _write_header(path)
                _append_row(path, fv, label)
                captured += 1
                total_per_label[label] = total_per_label.get(label, 0) + 1

                if captured >= FRAMES_TARGET:
                    state = "READY"
                    logger.info("Captured %d frames for '%s'", captured, label)
                    print(f"\n  [DONE] {captured} frames saved for '{label}'.")
                    print("  Press C to capture more, R to change label, Q to quit.\n")
                    captured = 0

            # ── Draw landmarks on frame ──
            _draw_hud(frame, label, state, captured, FRAMES_TARGET,
                      hand_ok, current_fps, total_per_label)

            cv2.imshow("SignaTech - Data Collection", frame)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q")):
                break

            elif key in (ord("c"), ord("C")):
                if not label:
                    print("  No label set. Press R to set a label first.")
                elif state == "READY":
                    state    = "CAPTURING"
                    captured = 0
                    logger.info("Capturing started for label: '%s'", label)
                    print(f"\n  Capturing for '{label}'... (press S to stop early)")

            elif key in (ord("s"), ord("S")):
                if state == "CAPTURING":
                    state = "READY"
                    logger.info("Capture stopped early at %d frames for '%s'",
                                captured, label)
                    print(f"\n  Stopped early. {captured} frames saved for '{label}'.")
                    captured = 0

            elif key in (ord("r"), ord("R")):
                # Pause capture and ask for new label in terminal
                was_capturing = (state == "CAPTURING")
                state = "READY"
                if was_capturing:
                    print(f"\n  Capture paused ({captured} frames saved so far).")
                    captured = 0
                cv2.destroyAllWindows()
                new_label = input("\nEnter new gesture label: ").strip()
                if new_label:
                    label = new_label
                    print(f"  Label changed to: '{label}'")
                    print("  Press C to start capturing.\n")
                cv2.imshow("SignaTech - Data Collection", frame)

    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        capture.release()

    # Print session summary
    print("\n" + "=" * 55)
    print("  Session Summary")
    print("=" * 55)
    for lbl, cnt in sorted(total_per_label.items()):
        print(f"  {lbl:<30} {cnt} frames")
    print("=" * 55)

    retrain()


if __name__ == "__main__":
    main()
