"""
run_csv_demo.py
---------------
Use the working CSV classifier with hand landmarks

This classifier works properly with all 7 gestures:
- Good morning, sorry, Stop, Thumbs up, Victory, Warn, with

Press ESC to quit.
"""

import cv2
import numpy as np
import logging
import sys
import time
from collections import deque

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("run_csv")

class GestureSmoother:
    """Temporal smoothing for stable predictions."""
    
    def __init__(self, window_size=10, min_confidence=0.70, cooldown=1.5):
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
        
        # Count occurrences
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


def main():
    from vision.mediapipe_tracker import VisionCapture
    from vision.preprocess import preprocess
    from gesture_model.csv_classifier import CSVClassifier
    
    # Load CSV classifier
    clf = CSVClassifier("csv")
    
    try:
        clf.load()
        logger.info("CSV Classifier loaded: %d classes", clf.num_classes)
        logger.info("Gestures: %s", clf.labels)
    except Exception as e:
        logger.error("Failed to load CSV classifier: %s", e)
        return
    
    # Initialize MediaPipe hand tracker
    tracker = VisionCapture(camera_index=0, frame_width=640, frame_height=480)
    
    try:
        tracker.open()
        logger.info("Camera opened successfully")
    except Exception as e:
        logger.error("Failed to open camera: %s", e)
        return
    
    # Initialize smoother
    smoother = GestureSmoother(
        window_size=15,
        min_confidence=0.75,
        cooldown=1.5
    )
    
    logger.info("CSV Classifier Demo Ready!")
    logger.info("Controls:")
    logger.info("  ESC - Quit")
    logger.info("  R   - Reset smoother")
    
    current_gesture = None
    current_confidence = 0.0
    frame_count = 0
    fps_start = time.time()
    fps = 0
    
    try:
        while True:
            for frame, landmarks, both_hands in tracker.stream():
                frame_count += 1
            
            # Calculate FPS
            if frame_count % 30 == 0:
                fps = 30 / (time.time() - fps_start)
                fps_start = time.time()
            
            hand_detected = landmarks is not None
            
            # Predict if hand detected
            if hand_detected:
                # Preprocess landmarks
                feature_vector = preprocess(landmarks)
                
                if feature_vector is not None:
                    try:
                        # CSV classifier expects 126 features (both hands)
                        # Duplicate single hand for now
                        fv_126 = feature_vector + feature_vector
                        fv_126 = fv_126[:126]
                        
                        gesture_id, raw_confidence = clf.predict(fv_126)
                        gesture_label = clf.label_for(gesture_id)
                        
                        if gesture_label:
                            # Apply temporal smoothing
                            stable_label, stable_conf = smoother.update(gesture_label, raw_confidence)
                            
                            if stable_label:
                                current_gesture = stable_label
                                current_confidence = stable_conf
                                logger.info("STABLE: %s | Confidence: %.1f%%", 
                                          current_gesture, stable_conf * 100)
                    
                    except Exception as e:
                        logger.error("Prediction error: %s", e)
            
            # Display
            if current_gesture:
                # Main gesture text
                cv2.putText(
                    frame, current_gesture, (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3
                )
                
                # Confidence bar
                bar_width = int(current_confidence * 300)
                cv2.rectangle(frame, (10, 70), (10 + bar_width, 90), (0, 255, 0), -1)
                cv2.rectangle(frame, (10, 70), (310, 90), (255, 255, 255), 2)
                
                conf_text = f"{current_confidence*100:.1f}%"
                cv2.putText(
                    frame, conf_text, (320, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
                )
            else:
                status_text = "No hand detected" if not hand_detected else "No stable gesture"
                cv2.putText(
                    frame, status_text, (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2
                )
            
            # Show FPS
            fps_text = f"FPS: {fps:.1f}"
            cv2.putText(
                frame, fps_text, (10, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1
            )
            
            # Show hand status
            hand_text = "Hand: YES" if hand_detected else "Hand: NO"
            hand_color = (0, 255, 0) if hand_detected else (0, 0, 255)
            cv2.putText(
                frame, hand_text, (frame.shape[1] - 150, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, hand_color, 1
            )
            
            cv2.imshow("CSV Gesture Recognition (Working!)", frame)
            
                # Handle keyboard
                key = cv2.waitKey(1) & 0xFF
                
                if key == 27:  # ESC
                    break
                elif key == ord('r') or key == ord('R'):
                    smoother.reset()
                    current_gesture = None
                    logger.info("Smoother reset")
    
    finally:
        tracker.close()
        cv2.destroyAllWindows()
        logger.info("Stopped.")


if __name__ == "__main__":
    main()
