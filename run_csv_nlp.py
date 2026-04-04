"""
run_csv_nlp.py
--------------
CSV Classifier with NLP-Enhanced Sentence Formation

Uses the working CSV classifier (7 gestures) with intelligent NLP formatting.
"""

import cv2
import time
import sys
import logging
import signal

from vision.mediapipe_tracker import VisionCapture
from vision.preprocess import preprocess
from gesture_model.csv_classifier import CSVClassifier, build_feature_vector
from pipeline.smoothing import TemporalSmoother
from pipeline.command_mapper import CommandMapper
from pipeline.sentence_builder import SentenceBuilder
from nlp.sentence_formatter import SentenceFormatter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)-25s | %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
logging.getLogger("mediapipe").setLevel(logging.WARNING)

logger = logging.getLogger("csv_nlp")


class NLPEnhancedHUD:
    WHITE = (255, 255, 255)
    GREEN = (0, 220, 100)
    AMBER = (0, 180, 255)
    RED   = (60, 60, 220)
    BLUE  = (220, 150, 60)
    PURPLE = (220, 100, 220)
    GRAY  = (160, 160, 160)
    BG    = (20, 20, 20)
    FONT  = cv2.FONT_HERSHEY_SIMPLEX

    def __init__(self):
        self.gesture = ""
        self.confidence = 0.0
        self.word_buffer = []
        self.raw_sentence = ""
        self.nlp_sentence = ""
        self.fps = 0.0
        self.hand_ok = False
        self.state_label = "IDLE"

    def draw(self, frame):
        h, w = frame.shape[:2]

        # Top bar
        cv2.rectangle(frame, (0, 0), (w, 36), self.BG, -1)
        cv2.rectangle(frame, (0, 0), (w, 36), self.GRAY, 1)
        cv2.putText(frame, f"FPS: {self.fps:.1f}", (w - 110, 24),
                    self.FONT, 0.55, self.GRAY, 1, cv2.LINE_AA)

        color = self.GREEN if self.hand_ok else self.RED
        cv2.circle(frame, (20, 18), 7, color, -1)
        cv2.putText(frame, "Hand" if self.hand_ok else "No hand",
                    (34, 24), self.FONT, 0.55, color, 1, cv2.LINE_AA)
        
        # NLP indicator
        cv2.putText(frame, "NLP: ON", (w // 2 - 40, 24),
                    self.FONT, 0.55, self.PURPLE, 1, cv2.LINE_AA)

        # Current gesture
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

        # Word buffer
        buf = " ".join(self.word_buffer) if self.word_buffer else "-"
        cv2.putText(frame, "Words:", (14, 120),
                    self.FONT, 0.55, self.GRAY, 1, cv2.LINE_AA)
        cv2.putText(frame, buf[:60], (14, 142),
                    self.FONT, 0.70, self.WHITE, 1, cv2.LINE_AA)

        # Raw sentence
        if self.raw_sentence:
            cv2.putText(frame, "Raw:", (14, 175),
                        self.FONT, 0.50, self.GRAY, 1, cv2.LINE_AA)
            cv2.putText(frame, self.raw_sentence[:50], (14, 195),
                        self.FONT, 0.60, self.AMBER, 1, cv2.LINE_AA)

        # NLP formatted sentence
        if self.nlp_sentence:
            cv2.putText(frame, "NLP Formatted:", (14, 225),
                        self.FONT, 0.55, self.PURPLE, 1, cv2.LINE_AA)
            cv2.putText(frame, self.nlp_sentence[:50], (14, 250),
                        self.FONT, 0.80, self.BLUE, 2, cv2.LINE_AA)

        # Controls
        cv2.rectangle(frame, (0, h - 28), (w, h), self.BG, -1)
        cv2.putText(frame, "Q:quit  R:reset  F:force  S:stats", (10, h - 10),
                    self.FONT, 0.42, self.GRAY, 1, cv2.LINE_AA)


def main():
    print("=" * 60)
    print("  SignaTech CSV + NLP - Intelligent Sentences")
    print("=" * 60)

    # Load CSV classifier
    csv_clf = CSVClassifier("csv")
    csv_clf.load()
    logger.info("CSV classifier ready | classes=%d | gestures=%s", 
                csv_clf.num_classes, csv_clf.labels)

    # Load vocabulary
    mapper = CommandMapper("gesture_map.json")
    mapper.load()

    # Register CSV labels
    for gid, label in enumerate(csv_clf.labels):
        if not mapper.contains_word(label):
            csv_id = 1000 + gid
            mapper._id_to_word[csv_id] = label.upper()
            mapper._word_to_id[label.upper()] = csv_id

    # Initialize pipeline
    smoother = TemporalSmoother(
        window_size=15,
        min_confidence=0.80,
        stability_ratio=0.70,
        cooldown_seconds=1.5,
    )
    builder = SentenceBuilder(pause_timeout=2.0, max_words=15, min_words=1)
    
    # Initialize NLP formatter
    nlp_formatter = SentenceFormatter()
    logger.info("NLP SentenceFormatter initialized")
    
    hud = NLPEnhancedHUD()

    # Open webcam
    capture = VisionCapture(
        camera_index=0,
        frame_width=640,
        frame_height=480,
        max_hands=2,
        detection_confidence=0.70,
        tracking_confidence=0.50,
    )
    capture.open()

    running = True
    total_frames = 0
    fps_counter = 0
    fps_timer = time.time()
    current_fps = 0.0
    last_word = ""
    last_conf = 0.0
    last_raw_sentence = ""
    last_nlp_sentence = ""
    sentence_history = []

    def on_sigint(signum, frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, on_sigint)

    print("=" * 60)
    print("  Ready - CSV Classifier + NLP enabled!")
    print("  7 Gestures: Good morning, sorry, Stop, Thumbs up,")
    print("              Victory, Warn, with")
    print("=" * 60)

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

            # Gesture recognition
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
                logger.error("Inference error: %s", e)

            # Sentence building
            if stable_word:
                builder.add_word(stable_word, timestamp=now)

            sentence_done = builder.check_timeout(timestamp=now)
            if sentence_done:
                raw = builder.consume()
                if raw:
                    last_raw_sentence = raw
                    
                    # Apply NLP formatting
                    words = raw.split()
                    last_nlp_sentence = nlp_formatter.format(words)
                    
                    sentence_history.append({
                        'raw': raw,
                        'nlp': last_nlp_sentence
                    })
                    
                    logger.info("="*60)
                    logger.info("Raw sentence: '%s'", raw)
                    logger.info("NLP formatted: '%s'", last_nlp_sentence)
                    logger.info("="*60)
                    print(f"\n  >>> RAW: {raw}")
                    print(f"  >>> NLP: {last_nlp_sentence}\n")

            # Update HUD
            hud.gesture = last_word
            hud.confidence = last_conf
            hud.word_buffer = builder.current_words
            hud.raw_sentence = last_raw_sentence
            hud.nlp_sentence = last_nlp_sentence
            hud.fps = current_fps
            hud.hand_ok = hand_detected
            hud.state_label = builder.state.name

            hud.draw(frame)
            cv2.imshow("SignaTech CSV + NLP", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            elif key in (ord("r"), ord("R")):
                builder.reset()
                smoother.reset()
                last_word = ""
                last_raw_sentence = ""
                last_nlp_sentence = ""
                logger.info("Reset")
            elif key in (ord("f"), ord("F")):
                if builder.is_building:
                    builder.force_complete()
                    raw = builder.consume()
                    if raw:
                        last_raw_sentence = raw
                        words = raw.split()
                        last_nlp_sentence = nlp_formatter.format(words)
                        sentence_history.append({
                            'raw': raw,
                            'nlp': last_nlp_sentence
                        })
                        print(f"\n  >>> RAW (forced): {raw}")
                        print(f"  >>> NLP (forced): {last_nlp_sentence}\n")
            elif key in (ord("s"), ord("S")):
                print("\n" + "=" * 60)
                print("  NLP Sentence History")
                print("=" * 60)
                for i, s in enumerate(sentence_history, 1):
                    print(f"  [{i}] Raw: {s['raw']}")
                    print(f"      NLP: {s['nlp']}")
                print("=" * 60)

    finally:
        cv2.destroyAllWindows()
        capture.release()
        
        print("\n" + "=" * 60)
        print("  Session Summary with NLP")
        print("=" * 60)
        print(f"  Total frames: {total_frames}")
        print(f"  Final FPS:    {current_fps:.1f}")
        print(f"  Sentences:    {len(sentence_history)}")
        for i, s in enumerate(sentence_history, 1):
            print(f"    [{i}] Raw: {s['raw']}")
            print(f"        NLP: {s['nlp']}")
        print("=" * 60)


if __name__ == "__main__":
    main()
