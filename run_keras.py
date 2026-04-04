"""
run_keras.py
------------
Standalone Keras model demo with webcam

Runs the Keras gesture model with confidence filtering and temporal smoothing.
Press ESC to quit.

Requirements:
  - keras_Model.h5 in gesture_model/
  - labels.txt in gesture_model/
  - pip install tensorflow opencv-python numpy
"""

import cv2
import numpy as np
import logging
import sys
from collections import deque
import time

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("run_keras")

# Disable scientific notation
np.set_printoptions(suppress=True)

class GestureSmoother:
    """Temporal smoothing to reduce flickering and false predictions."""
    
    def __init__(self, window_size=10, min_confidence=0.70, stability_threshold=0.6):
        self.window_size = window_size
        self.min_confidence = min_confidence
        self.stability_threshold = stability_threshold
        self.predictions = deque(maxlen=window_size)
        self.last_stable_gesture = None
        self.last_stable_time = 0
        self.cooldown = 1.5  # seconds
        
    def update(self, gesture_id, confidence):
        """
        Update with new prediction and return stable gesture if confident enough.
        
        Returns:
            tuple: (gesture_id, confidence) if stable, else (None, 0.0)
        """
        current_time = time.time()
        
        # Only accept predictions above minimum confidence
        if confidence < self.min_confidence:
            return None, 0.0
        
        # Add to window
        self.predictions.append((gesture_id, confidence))
        
        # Need enough samples
        if len(self.predictions) < self.window_size // 2:
            return None, 0.0
        
        # Check if cooldown period has passed
        if current_time - self.last_stable_time < self.cooldown:
            return self.last_stable_gesture, confidence
        
        # Count occurrences of each gesture in window
        gesture_counts = {}
        total_confidence = {}
        
        for gid, conf in self.predictions:
            gesture_counts[gid] = gesture_counts.get(gid, 0) + 1
            total_confidence[gid] = total_confidence.get(gid, 0) + conf
        
        # Find most common gesture
        if not gesture_counts:
            return None, 0.0
        
        most_common = max(gesture_counts.items(), key=lambda x: x[1])
        gesture_id, count = most_common
        
        # Check stability (percentage of window)
        stability = count / len(self.predictions)
        
        if stability >= self.stability_threshold:
            avg_confidence = total_confidence[gesture_id] / count
            
            # Only update if different from last stable gesture
            if gesture_id != self.last_stable_gesture:
                self.last_stable_gesture = gesture_id
                self.last_stable_time = current_time
                return gesture_id, avg_confidence
            
            return gesture_id, avg_confidence
        
        return None, 0.0
    
    def reset(self):
        """Clear the prediction window."""
        self.predictions.clear()
        self.last_stable_gesture = None


def main():
    from gesture_model.keras_classifier import KerasClassifier
    
    # Load model
    clf = KerasClassifier(
        model_path="gesture_model/keras_Model.h5",
        labels_path="gesture_model/labels.txt"
    )
    
    try:
        clf.load()
    except Exception as e:
        logger.error("Failed to load model: %s", e)
        logger.info("Make sure keras_Model.h5 and labels.txt are in gesture_model/")
        return
    
    # Initialize smoother
    smoother = GestureSmoother(
        window_size=15,           # Look at last 15 frames
        min_confidence=0.75,      # Only accept predictions above 75%
        stability_threshold=0.65  # 65% of frames must agree
    )
    
    # Open webcam
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        logger.error("Cannot open webcam")
        return
    
    logger.info("Keras model ready with temporal smoothing.")
    logger.info("Controls:")
    logger.info("  ESC - Quit")
    logger.info("  R   - Reset smoother")
    logger.info("  +   - Increase confidence threshold")
    logger.info("  -   - Decrease confidence threshold")
    
    current_gesture = None
    current_confidence = 0.0
    frame_count = 0
    fps_start = time.time()
    fps = 0
    
    try:
        while True:
            ret, frame = camera.read()
            if not ret:
                logger.warning("Failed to grab frame")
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
                
                # Apply temporal smoothing
                stable_id, stable_conf = smoother.update(gesture_id, raw_confidence)
                
                if stable_id is not None:
                    current_gesture = clf.label_for(stable_id)
                    current_confidence = stable_conf
                    logger.info("STABLE: %s | Confidence: %.1f%%", current_gesture, stable_conf * 100)
                
                # Display current stable gesture
                if current_gesture:
                    # Main gesture text
                    text = f"{current_gesture}"
                    cv2.putText(
                        frame, text, (10, 50),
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
                    cv2.putText(
                        frame, "No stable gesture", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2
                    )
                
                # Show raw prediction (smaller, for debugging)
                raw_label = clf.label_for(gesture_id)
                debug_text = f"Raw: {raw_label} ({raw_confidence*100:.0f}%)"
                cv2.putText(
                    frame, debug_text, (10, frame.shape[0] - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1
                )
                
                # Show FPS
                fps_text = f"FPS: {fps:.1f}"
                cv2.putText(
                    frame, fps_text, (10, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1
                )
                
                # Show threshold
                threshold_text = f"Min Conf: {smoother.min_confidence*100:.0f}%"
                cv2.putText(
                    frame, threshold_text, (frame.shape[1] - 200, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1
                )
                
            except Exception as e:
                logger.error("Prediction error: %s", e)
            
            # Show frame
            cv2.imshow("Keras Gesture Recognition (Filtered)", frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == 27:  # ESC
                break
            elif key == ord('r') or key == ord('R'):
                smoother.reset()
                current_gesture = None
                logger.info("Smoother reset")
            elif key == ord('+') or key == ord('='):
                smoother.min_confidence = min(0.95, smoother.min_confidence + 0.05)
                logger.info("Min confidence: %.0f%%", smoother.min_confidence * 100)
            elif key == ord('-') or key == ord('_'):
                smoother.min_confidence = max(0.50, smoother.min_confidence - 0.05)
                logger.info("Min confidence: %.0f%%", smoother.min_confidence * 100)
                
    finally:
        camera.release()
        cv2.destroyAllWindows()
        logger.info("Stopped.")

if __name__ == "__main__":
    main()
