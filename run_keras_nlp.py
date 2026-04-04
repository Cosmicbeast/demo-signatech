"""
run_keras_nlp.py
----------------
Keras Model with NLP-Enhanced Sentence Formation

Combines Keras gesture recognition with intelligent NLP formatting.
"""

import cv2
import numpy as np
import logging
import sys
import time
from collections import deque

from nlp.sentence_formatter import SentenceFormatter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("keras_nlp")

np.set_printoptions(suppress=True)


class GestureSmoother:
    """Temporal smoothing for stable predictions."""
    
    def __init__(self, window_size=10, min_confidence=0.75, cooldown=1.5):
        self.window_size = window_size
        self.min_confidence = min_confidence
        self.cooldown = cooldown
        self.predictions = deque(maxlen=window_size)
        self.last_stable_gesture = None
        self.last_stable_time = 0
        
    def update(self, gesture_label, confidence):
        current_time = time.time()
        
        if confidence < self.min_confidence:
            return None, 0.0
        
        self.predictions.append((gesture_label, confidence))
        
        if len(self.predictions) < self.window_size // 2:
            return None, 0.0
        
        if current_time - self.last_stable_time < self.cooldown:
            return self.last_stable_gesture, confidence
        
        gesture_counts = {}
        total_confidence = {}
        
        for label, conf in self.predictions:
            gesture_counts[label] = gesture_counts.get(label, 0) + 1
            total_confidence[label] = total_confidence.get(label, 0) + conf
        
        if not gesture_counts:
            return None, 0.0
        
        most_common = max(gesture_counts.items(), key=lambda x: x[1])
        gesture_label, count = most_common
        
        stability = count / len(self.predictions)
        
        if stability >= 0.6:
            avg_confidence = total_confidence[gesture_label] / count
            
            if gesture_label != self.last_stable_gesture:
                self.last_stable_gesture = gesture_label
                self.last_stable_time = current_time
                return gesture_label, avg_confidence
            
            return gesture_label, avg_confidence
        
        return None, 0.0
    
    def reset(self):
        self.predictions.clear()
        self.last_stable_gesture = None


class SentenceBuffer:
    """Manages word buffer and sentence completion."""
    
    def __init__(self, pause_timeout=2.5):
        self.words = []
        self.pause_timeout = pause_timeout
        self.last_word_time = 0
        
    def add_word(self, word):
        """Add word to buffer."""
        self.words.append(word)
        self.last_word_time = time.time()
        logger.info("Word added: %s | Buffer: %s", word, self.words)
    
    def check_timeout(self):
        """Check if pause timeout reached."""
        if not self.words:
            return False
        
        elapsed = time.time() - self.last_word_time
        return elapsed >= self.pause_timeout
    
    def get_sentence(self):
        """Get current sentence and clear buffer."""
        sentence = self.words.copy()
        self.words.clear()
        return sentence
    
    def reset(self):
        """Clear buffer."""
        self.words.clear()
        self.last_word_time = 0


def main():
    from gesture_model.keras_classifier import KerasClassifier
    
    logger.info("Starting Keras + NLP Demo")
    
    # Load Keras model
    clf = KerasClassifier(
        model_path="gesture_model/keras_Model.h5",
        labels_path="gesture_model/labels.txt"
    )
    
    try:
        clf.load()
        logger.info("Keras model loaded: %d classes", clf.num_classes)
    except Exception as e:
        logger.error("Failed to load model: %s", e)
        return
    
    # Initialize NLP formatter
    nlp_formatter = SentenceFormatter()
    logger.info("NLP formatter initialized")
    
    # Initialize smoother and sentence buffer
    smoother = GestureSmoother(
        window_size=15,
        min_confidence=0.75,
        cooldown=1.5
    )
    sentence_buffer = SentenceBuffer(pause_timeout=2.5)
    
    # Open webcam
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        logger.error("Cannot open webcam")
        return
    
    logger.info("Keras + NLP ready!")
    logger.info("Controls:")
    logger.info("  ESC - Quit")
    logger.info("  R   - Reset")
    logger.info("  F   - Force complete sentence")
    
    current_gesture = None
    current_confidence = 0.0
    current_raw_sentence = ""
    current_nlp_sentence = ""
    sentence_history = []
    
    frame_count = 0
    fps_start = time.time()
    fps = 0
    
    try:
        while True:
            ret, frame = camera.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Calculate FPS
            if frame_count % 30 == 0:
                fps = 30 / (time.time() - fps_start)
                fps_start = time.time()
            
            # Resize to 224x224 for model
            image_224 = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA)
            
            # Predict
            try:
                gesture_id, raw_confidence = clf.predict(image_224)
                gesture_label = clf.label_for(gesture_id)
                
                if gesture_label:
                    # Apply temporal smoothing
                    stable_label, stable_conf = smoother.update(gesture_label, raw_confidence)
                    
                    if stable_label:
                        current_gesture = stable_label
                        current_confidence = stable_conf
                        
                        # Add to sentence buffer
                        sentence_buffer.add_word(stable_label.lower())
                        logger.info("STABLE: %s | Confidence: %.1f%%", 
                                  current_gesture, stable_conf * 100)
            
            except Exception as e:
                logger.error("Prediction error: %s", e)
            
            # Check for sentence completion
            if sentence_buffer.check_timeout():
                words = sentence_buffer.get_sentence()
                if words:
                    current_raw_sentence = " ".join(words)
                    current_nlp_sentence = nlp_formatter.format(words)
                    
                    sentence_history.append({
                        'raw': current_raw_sentence,
                        'nlp': current_nlp_sentence
                    })
                    
                    logger.info("="*60)
                    logger.info("RAW: %s", current_raw_sentence)
                    logger.info("NLP: %s", current_nlp_sentence)
                    logger.info("="*60)
            
            # Display
            h, w = frame.shape[:2]
            
            # Background for text
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, 280), (40, 40, 40), -1)
            cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
            
            # Title
            cv2.putText(frame, "Keras + NLP", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            # Current gesture
            if current_gesture:
                cv2.putText(frame, f"Gesture: {current_gesture}", (10, 70),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                
                # Confidence bar
                bar_width = int(current_confidence * 300)
                cv2.rectangle(frame, (10, 85), (10 + bar_width, 100), (0, 255, 0), -1)
                cv2.rectangle(frame, (10, 85), (310, 100), (255, 255, 255), 2)
                
                conf_text = f"{current_confidence*100:.1f}%"
                cv2.putText(frame, conf_text, (320, 97),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Word buffer
            buffer_text = " ".join(sentence_buffer.words) if sentence_buffer.words else "..."
            cv2.putText(frame, f"Words: {buffer_text[:40]}", (10, 130),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            
            # Raw sentence
            if current_raw_sentence:
                cv2.putText(frame, "Raw:", (10, 160),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
                cv2.putText(frame, current_raw_sentence[:45], (10, 185),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 1)
            
            # NLP formatted sentence
            if current_nlp_sentence:
                cv2.putText(frame, "NLP:", (10, 215),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 100, 220), 1)
                cv2.putText(frame, current_nlp_sentence[:45], (10, 245),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 150, 255), 2)
            
            # FPS
            cv2.putText(frame, f"FPS: {fps:.1f}", (w - 100, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            
            # Controls
            cv2.rectangle(frame, (0, h - 30), (w, h), (40, 40, 40), -1)
            cv2.putText(frame, "ESC:Quit  R:Reset  F:Force", (10, h - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            
            cv2.imshow("Keras + NLP Gesture Recognition", frame)
            
            # Handle keyboard
            key = cv2.waitKey(1) & 0xFF
            
            if key == 27:  # ESC
                break
            elif key == ord('r') or key == ord('R'):
                smoother.reset()
                sentence_buffer.reset()
                current_gesture = None
                current_raw_sentence = ""
                current_nlp_sentence = ""
                logger.info("Reset")
            elif key == ord('f') or key == ord('F'):
                words = sentence_buffer.get_sentence()
                if words:
                    current_raw_sentence = " ".join(words)
                    current_nlp_sentence = nlp_formatter.format(words)
                    
                    sentence_history.append({
                        'raw': current_raw_sentence,
                        'nlp': current_nlp_sentence
                    })
                    
                    logger.info("FORCED COMPLETION:")
                    logger.info("RAW: %s", current_raw_sentence)
                    logger.info("NLP: %s", current_nlp_sentence)
    
    finally:
        camera.release()
        cv2.destroyAllWindows()
        
        # Print summary
        logger.info("\n" + "="*60)
        logger.info("Session Summary")
        logger.info("="*60)
        logger.info("Total sentences: %d", len(sentence_history))
        for i, s in enumerate(sentence_history, 1):
            logger.info("[%d] Raw: %s", i, s['raw'])
            logger.info("    NLP: %s", i, s['nlp'])
        logger.info("="*60)


if __name__ == "__main__":
    main()
