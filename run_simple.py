"""
run_simple.py
--------------
Simplified SignaTech — No NLP, No TTS, No WebSocket

Run:
    python run_simple.py

Keyboard shortcuts (OpenCV window must be focused):
    Q  — quit
    R  — reset sentence builder + smoother
    F  — force complete current sentence
    S  — print stats snapshot to console
"""

import cv2
import time
import sys
import logging
import signal

from vision.mediapipe_tracker import VisionCapture
from vision.preprocess import preprocess
from gesture_model.inference import GestureModel
from gesture_model.csv_classifier import CSVClassifier, build_feature_vector
from pipeline.smoothing import TemporalSmoother
from pipeline.command_mapper import CommandMapper
from pipeline.sentence_builder import SentenceBuilder

# -- Logging ----------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)-25s | %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
logging.getLogger("mediapipe").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)

logger = logging.getLogger("run_simple")


# -- HUD --------------------------------------------------------------------

class SimpleHUD:
    WHITE = (255, 255, 255)
    GREEN = (0, 220, 100)
    AMBER = (0, 180, 255)
    RED   = (60, 60, 220)
    BLUE  = (220, 150, 60)
    GRAY  = (160, 160, 160)
    BG    = (20, 20, 20)
    FONT  = cv2.FONT_HERSHEY_SIMPLEX

    def __init__(self):
        self.gesture      = ""
        self.confidence   = 0.0
        self.word_buffer  = []
        self.raw_sentence = ""
        self.pause_pct    = 0.0
        self.fps          = 0.0
        self.hand_ok      = False
        self.state_label  = "IDLE"

    def draw(self, frame):
        h, w = frame.shape[:2]

        cv2.rectangle(frame, (0, 0), (w, 36), self.BG, -1)
        cv2.rectangle(frame, (0, 0), (w, 36), self.GRAY, 1)
        cv2.putText(frame, f"FPS: {self.fps:.1f}", (w - 110, 24),
                    self.FONT, 0.55, self.GRAY, 1, cv2.LINE_AA)

        color = self.GREEN if self.hand_ok else self.RED
        cv2.circle(frame, (20, 18), 7, color, -1)
        cv2.putText(frame, "Hand detected" if self.hand_ok else "No hand",
                    (34, 24), self.FONT, 0.55, color, 1, cv2.LINE_AA)
        cv2.putText(frame, self.state_label, (w // 2 - 30, 24),
                    self.FONT, 0.55, self.AMBER, 1, cv2.LINE_AA)

        if self.gesture:
            cv2.putText(frame, f"Gesture:  {self.gesture}", (14, 70),
                        self.FONT, 0.90, self.GREEN, 2, cv2.LINE_AA)
            bar_x, bar_y, bar_w, bar_h = 14, 82, 200, 10
            cv2.rectangle(frame, (bar_x, bar_y),
                          (bar_x + bar_w, bar_y + bar_h), self.GRAY, -1)
            fill = int(bar_w * max(0.0, min(1.0, self.confidence)))
            fill_c = self.GREEN if self.confidence >= 0.85 else self.AMBER
            cv2.rectangle(frame, (bar_x, bar_y),
                          (bar_x + fill, bar_y + bar_h), fill_c, -1)
            cv2.putText(frame, f"{self.confidence * 100:.0f}%",
                        (bar_x + bar_w + 8, bar_y + bar_h),
                        self.FONT, 0.55, fill_c, 1, cv2.LINE_AA)

        buf = " ".join(self.word_buffer) if self.word_buffer else "-"
        cv2.putText(frame, "Building:", (14, 120),
                    self.FONT, 0.55, self.GRAY, 1, cv2.LINE_AA)
        cv2.putText(frame, buf[:60], (14, 142),
                    self.FONT, 0.70, self.WHITE, 1, cv2.LINE_AA)

        if self.pause_pct > 0:
            px, py, pw, ph = 14, 152, 300, 6
            cv2.rectangle(frame, (px, py), (px + pw, py + ph), self.GRAY, -1)
            pf = int(pw * min(1.0, self.pause_pct))
            cv2.rectangle(frame, (px, py), (px + pf, py + ph), self.AMBER, -1)

        if self.raw_sentence:
            cv2.putText(frame, "Sentence:", (14, 185),
                        self.FONT, 0.55, self.GRAY, 1, cv2.LINE_AA)
            cv2.putText(frame, self.raw_sentence[:60], (14, 207),
                        self.FONT, 0.70, self.BLUE, 1, cv2.LINE_AA)

        cv2.rectangle(frame, (0, h - 28), (w, h), self.BG, -1)
        cv2.putText(frame, "Q:quit  R:reset  F:force  S:stats", (10, h - 10),
                    self.FONT, 0.42, self.GRAY, 1, cv2.LINE_AA)


# -- Main -------------------------------------------------------------------

def main():
    print("=" * 60)
    print("  SignaTech - Simplified (No NLP / No TTS)")
    print("=" * 60)

    # 1. Load gesture model (ONNX preferred, CSV classifier as fallback)
    model = GestureModel()
    csv_clf = None
    use_csv = False

    try:
        model.load("gesture_model/isl_gesture_model.onnx")
        logger.info("Gesture model loaded | classes=%d", model.num_classes)
    except FileNotFoundError:
        logger.warning("ONNX model not found - trying CSV classifier...")
        model = None
        try:
            csv_clf = CSVClassifier("csv")
            csv_clf.load()
            use_csv = True
            logger.info(
                "CSV classifier ready | classes=%d | labels=%s",
                csv_clf.num_classes, csv_clf.labels
            )
        except Exception as e:
            logger.warning("CSV classifier failed: %s - inference DISABLED.", e)

    # 2. Load gesture vocabulary
    mapper = CommandMapper("gesture_map.json")
    mapper.load()
    print(mapper.summary())

    # Extend mapper with CSV labels (IDs 1000+) to avoid collisions
    if use_csv and csv_clf:
        for gid, label in enumerate(csv_clf.labels):
            if not mapper.contains_word(label):
                csv_id = 1000 + gid
                mapper._id_to_word[csv_id] = label.upper()
                mapper._word_to_id[label.upper()] = csv_id
                logger.info("CSV label registered: id=%d -> '%s'", csv_id, label)

    # 3. Initialize pipeline components
    smoother = TemporalSmoother(
        window_size=15,
        min_confidence=0.80,
        stability_ratio=0.70,
        cooldown_seconds=1.5,
    )
    builder = SentenceBuilder(
        pause_timeout=2.0,
        max_words=15,
        min_words=1,
    )
    hud = SimpleHUD()

    # 4. Open webcam
    capture = VisionCapture(
        camera_index=0,
        frame_width=640,
        frame_height=480,
        max_hands=2,
        detection_confidence=0.70,
        tracking_confidence=0.50,
    )
    capture.open()
    logger.info("Webcam opened. Resolution: %s", capture.get_frame_size())

    # Runtime state
    running = True
    total_frames = 0
    fps_counter = 0
    fps_timer = time.time()
    current_fps = 0.0
    last_word = ""
    last_conf = 0.0
    last_sentence = ""
    sentence_history = []

    def print_stats():
        div = "-" * 60
        print(f"\n{div}")
        print("  SignaTech Pipeline Stats")
        print(div)
        print(f"  Total frames:   {total_frames}")
        print(f"  Current FPS:    {current_fps:.1f}")
        print(f"  Smoother:       {smoother.stats()}")
        print(f"  Builder:        {builder.stats()}")
        print(f"  Sentences:      {len(sentence_history)}")
        for i, s in enumerate(sentence_history, 1):
            print(f"    [{i}] '{s}'")
        print(div)

    def on_sigint(signum, frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, on_sigint)

    print("=" * 60)
    print("  Ready - press Q in the video window to quit.")
    print("=" * 60)

    # 5. Frame loop
    try:
        for frame, landmarks, both_hands in capture.stream():
            if not running:
                break

            now = time.time()
            total_frames += 1
            fps_counter += 1

            if now - fps_timer >= 1.0:
                current_fps = fps_counter / (now - fps_timer)
                fps_counter = 0
                fps_timer = now

            hand_detected = landmarks is not None
            stable_word = None

            # Vision pipeline
            if use_csv and csv_clf:
                fv = build_feature_vector(both_hands['Left'], both_hands['Right'])
                try:
                    raw_id, confidence = csv_clf.predict(fv)
                    last_conf = confidence
                    label = csv_clf.label_for(raw_id)
                    if label:
                        csv_mapper_id = mapper._word_to_id.get(label.upper())
                        if csv_mapper_id is not None:
                            stable_id = smoother.update(csv_mapper_id, confidence, now)
                            if stable_id is not None:
                                word = mapper.get_word(stable_id)
                                if word:
                                    stable_word = word
                                    last_word = word
                                    logger.info("Stable: '%s' (conf=%.3f)", word, confidence)
                except Exception as e:
                    logger.error("CSV inference error: %s", e)

            elif landmarks is not None:
                feature_vector = preprocess(landmarks)
                if feature_vector is not None and model is not None:
                    try:
                        gesture_id, confidence = model.predict(feature_vector)
                        last_conf = confidence
                        stable_id = smoother.update(gesture_id, confidence, now)
                        if stable_id is not None:
                            word = mapper.get_word(stable_id)
                            if word:
                                stable_word = word
                                last_word = word
                                logger.info("Stable: '%s' (id=%d, conf=%.3f)",
                                            word, stable_id, confidence)
                    except Exception as e:
                        logger.error("Inference error: %s", e)

            # Sentence builder
            if stable_word:
                builder.add_word(stable_word, timestamp=now)

            sentence_done = builder.check_timeout(timestamp=now)
            if sentence_done:
                raw = builder.consume()
                if raw:
                    last_sentence = raw
                    sentence_history.append(raw)
                    logger.info("Sentence complete: '%s'", raw)
                    print(f"\n  >>> SENTENCE: {raw}\n")

            # Update HUD
            hud.gesture      = last_word
            hud.confidence   = last_conf
            hud.word_buffer  = builder.current_words
            hud.raw_sentence = last_sentence
            hud.pause_pct    = builder.pause_progress(now)
            hud.fps          = current_fps
            hud.hand_ok      = hand_detected
            hud.state_label  = builder.state.name

            hud.draw(frame)
            cv2.imshow("SignaTech - ISL Recognition (Simple)", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            elif key in (ord("r"), ord("R")):
                builder.reset()
                smoother.reset()
                last_word = ""
                last_sentence = ""
            elif key in (ord("f"), ord("F")):
                if builder.is_building:
                    builder.force_complete()
                    raw = builder.consume()
                    if raw:
                        last_sentence = raw
                        sentence_history.append(raw)
                        print(f"\n  >>> SENTENCE (forced): {raw}\n")
            elif key in (ord("s"), ord("S")):
                print_stats()

    except Exception as e:
        logger.critical("Unrecoverable error: %s", e, exc_info=True)

    finally:
        cv2.destroyAllWindows()
        capture.release()
        print("\n" + "=" * 60)
        print("  Session Summary")
        print("=" * 60)
        print(f"  Total frames: {total_frames}")
        print(f"  Final FPS:    {current_fps:.1f}")
        print(f"  Sentences:    {len(sentence_history)}")
        for i, s in enumerate(sentence_history, 1):
            print(f"    [{i}] {s}")
        print("=" * 60)
        print("  SignaTech shutdown complete.")


if __name__ == "__main__":
    main()
