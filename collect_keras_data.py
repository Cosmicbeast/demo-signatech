"""
collect_keras_data.py
---------------------
Data Collection Tool for Keras Model Training

Captures webcam images for each gesture class to retrain your model.
Saves images in organized folders for easy upload to Teachable Machine.

Usage:
    python collect_keras_data.py

Controls:
    1-7     - Select gesture class to collect
    SPACE   - Capture image
    D       - Toggle auto-capture mode (captures every 0.5s)
    C       - Clear current class data
    Q       - Quit
"""

import cv2
import os
import time
import json
from datetime import datetime
import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("collect_keras")

# Gesture classes
GESTURE_CLASSES = {
    '1': 'wait',
    '2': 'where',
    '3': 'i_need_help',
    '4': 'stop',
    '5': 'hungry',
    '6': 'please',
    '7': 'sick'
}

class DataCollector:
    def __init__(self, output_dir="training_data"):
        self.output_dir = output_dir
        self.current_class = None
        self.auto_capture = False
        self.last_capture_time = 0
        self.capture_interval = 0.5  # seconds
        self.counts = {}
        
        # Create output directory structure
        os.makedirs(output_dir, exist_ok=True)
        for gesture in GESTURE_CLASSES.values():
            class_dir = os.path.join(output_dir, gesture)
            os.makedirs(class_dir, exist_ok=True)
            self.counts[gesture] = self._count_existing_images(class_dir)
        
        logger.info("Data collector initialized")
        logger.info("Output directory: %s", os.path.abspath(output_dir))
        self._print_counts()
    
    def _count_existing_images(self, class_dir):
        """Count existing images in a class directory."""
        if not os.path.exists(class_dir):
            return 0
        return len([f for f in os.listdir(class_dir) if f.endswith(('.jpg', '.png'))])
    
    def _print_counts(self):
        """Print current image counts for all classes."""
        logger.info("Current image counts:")
        for gesture, count in self.counts.items():
            logger.info("  %s: %d images", gesture, count)
    
    def set_class(self, class_key):
        """Set the current gesture class to collect."""
        if class_key in GESTURE_CLASSES:
            self.current_class = GESTURE_CLASSES[class_key]
            logger.info("Selected class: %s", self.current_class)
            return True
        return False
    
    def capture_image(self, frame):
        """Save the current frame as training data."""
        if self.current_class is None:
            logger.warning("No class selected! Press 1-7 to select a class.")
            return False
        
        # Generate filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"{self.current_class}_{timestamp}.jpg"
        filepath = os.path.join(self.output_dir, self.current_class, filename)
        
        # Resize to 224x224 (Teachable Machine format)
        resized = cv2.resize(frame, (224, 224))
        
        # Save image
        cv2.imwrite(filepath, resized)
        self.counts[self.current_class] += 1
        
        logger.info("Captured: %s (total: %d)", filename, self.counts[self.current_class])
        return True
    
    def clear_class_data(self):
        """Delete all images for the current class."""
        if self.current_class is None:
            logger.warning("No class selected!")
            return False
        
        class_dir = os.path.join(self.output_dir, self.current_class)
        count = 0
        
        for filename in os.listdir(class_dir):
            if filename.endswith(('.jpg', '.png')):
                os.remove(os.path.join(class_dir, filename))
                count += 1
        
        self.counts[self.current_class] = 0
        logger.info("Cleared %d images from class: %s", count, self.current_class)
        return True
    
    def toggle_auto_capture(self):
        """Toggle automatic capture mode."""
        self.auto_capture = not self.auto_capture
        logger.info("Auto-capture: %s", "ON" if self.auto_capture else "OFF")
        return self.auto_capture
    
    def should_auto_capture(self):
        """Check if it's time for auto-capture."""
        if not self.auto_capture or self.current_class is None:
            return False
        
        current_time = time.time()
        if current_time - self.last_capture_time >= self.capture_interval:
            self.last_capture_time = current_time
            return True
        return False
    
    def save_metadata(self):
        """Save collection metadata."""
        metadata = {
            'collection_date': datetime.now().isoformat(),
            'total_images': sum(self.counts.values()),
            'classes': self.counts,
            'output_dir': self.output_dir
        }
        
        metadata_file = os.path.join(self.output_dir, 'metadata.json')
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info("Metadata saved to: %s", metadata_file)


def draw_ui(frame, collector):
    """Draw UI overlay on frame."""
    h, w = frame.shape[:2]
    
    # Semi-transparent overlay
    overlay = frame.copy()
    
    # Top bar
    cv2.rectangle(overlay, (0, 0), (w, 120), (40, 40, 40), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    
    # Title
    cv2.putText(frame, "Keras Data Collection Tool", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    # Current class
    if collector.current_class:
        class_text = f"Class: {collector.current_class}"
        count_text = f"({collector.counts[collector.current_class]} images)"
        cv2.putText(frame, class_text, (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, count_text, (10, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    else:
        cv2.putText(frame, "No class selected - Press 1-7", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    
    # Auto-capture indicator
    if collector.auto_capture:
        cv2.putText(frame, "AUTO-CAPTURE ON", (10, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
    
    # Bottom bar - Controls
    cv2.rectangle(frame, (0, h - 150), (w, h), (40, 40, 40), -1)
    
    y_offset = h - 130
    controls = [
        "1-7: Select Class",
        "SPACE: Capture Image",
        "D: Auto-Capture",
        "C: Clear Class",
        "Q: Quit"
    ]
    
    for i, control in enumerate(controls):
        cv2.putText(frame, control, (10, y_offset + i * 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    # Class list on right side
    x_offset = w - 200
    y_offset = h - 130
    cv2.putText(frame, "Classes:", (x_offset, y_offset - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    for i, (key, name) in enumerate(GESTURE_CLASSES.items()):
        count = collector.counts[name]
        text = f"{key}: {name} ({count})"
        color = (0, 255, 0) if name == collector.current_class else (200, 200, 200)
        cv2.putText(frame, text, (x_offset, y_offset + i * 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)


def main():
    logger.info("Starting Keras Data Collection Tool")
    
    # Initialize collector
    collector = DataCollector("training_data")
    
    # Open webcam
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        logger.error("Cannot open webcam")
        return
    
    logger.info("Webcam opened successfully")
    logger.info("\nInstructions:")
    logger.info("1. Press 1-7 to select a gesture class")
    logger.info("2. Perform the gesture in front of camera")
    logger.info("3. Press SPACE to capture (or D for auto-capture)")
    logger.info("4. Collect 100-200 images per class for best results")
    logger.info("5. Press Q when done\n")
    
    try:
        while True:
            ret, frame = camera.read()
            if not ret:
                logger.warning("Failed to grab frame")
                break
            
            # Mirror frame for better UX
            frame = cv2.flip(frame, 1)
            
            # Auto-capture if enabled
            if collector.should_auto_capture():
                collector.capture_image(frame)
                # Flash effect
                flash = frame.copy()
                cv2.rectangle(flash, (0, 0), (frame.shape[1], frame.shape[0]), 
                            (255, 255, 255), 10)
                cv2.imshow("Data Collection", flash)
                cv2.waitKey(100)
            
            # Draw UI
            draw_ui(frame, collector)
            
            # Show frame
            cv2.imshow("Data Collection", frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q') or key == ord('Q'):
                break
            elif key in [ord(str(i)) for i in range(1, 8)]:
                collector.set_class(chr(key))
            elif key == ord(' '):
                if collector.capture_image(frame):
                    # Flash effect
                    flash = frame.copy()
                    cv2.rectangle(flash, (0, 0), (frame.shape[1], frame.shape[0]), 
                                (0, 255, 0), 10)
                    cv2.imshow("Data Collection", flash)
                    cv2.waitKey(100)
            elif key == ord('d') or key == ord('D'):
                collector.toggle_auto_capture()
            elif key == ord('c') or key == ord('C'):
                collector.clear_class_data()
    
    finally:
        camera.release()
        cv2.destroyAllWindows()
        
        # Save metadata
        collector.save_metadata()
        
        # Print summary
        logger.info("\n" + "="*60)
        logger.info("Collection Summary")
        logger.info("="*60)
        total = sum(collector.counts.values())
        logger.info("Total images collected: %d", total)
        for gesture, count in collector.counts.items():
            logger.info("  %s: %d images", gesture, count)
        logger.info("="*60)
        logger.info("\nNext steps:")
        logger.info("1. Go to https://teachablemachine.withgoogle.com")
        logger.info("2. Create a new Image Project")
        logger.info("3. Upload images from: %s", os.path.abspath(collector.output_dir))
        logger.info("4. Train the model")
        logger.info("5. Export as Keras (.h5) format")
        logger.info("6. Replace gesture_model/keras_Model.h5")
        logger.info("="*60)


if __name__ == "__main__":
    main()
