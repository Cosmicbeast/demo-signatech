"""
diagnose_keras.py
-----------------
Diagnostic tool to check Keras model predictions for all classes

Shows probability distribution across all 7 gestures to identify bias.
"""

import cv2
import numpy as np
import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("diagnose")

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
        return
    
    # Open webcam
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        logger.error("Cannot open webcam")
        return
    
    logger.info("Diagnostic mode - showing all class probabilities")
    logger.info("Press ESC to quit")
    
    try:
        while True:
            ret, frame = camera.read()
            if not ret:
                break
            
            # Resize to 224x224
            image_224 = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA)
            
            # Get raw prediction
            img = np.asarray(image_224, dtype=np.float32).reshape(1, 224, 224, 3)
            img = (img / 127.5) - 1
            
            # Get all probabilities
            prediction = clf.model.predict(img, verbose=0)
            probabilities = prediction[0]
            
            # Sort by probability
            sorted_indices = np.argsort(probabilities)[::-1]
            
            # Display frame
            y_offset = 30
            cv2.putText(frame, "ALL CLASS PROBABILITIES:", (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            y_offset += 40
            
            # Show all classes with their probabilities
            for idx in sorted_indices:
                label = clf.label_for(idx)
                prob = probabilities[idx]
                
                # Color based on probability
                if prob > 0.5:
                    color = (0, 255, 0)  # Green - high
                elif prob > 0.2:
                    color = (0, 255, 255)  # Yellow - medium
                else:
                    color = (0, 0, 255)  # Red - low
                
                text = f"{label}: {prob*100:.1f}%"
                cv2.putText(frame, text, (10, y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                
                # Draw probability bar
                bar_width = int(prob * 400)
                cv2.rectangle(frame, (250, y_offset-15), (250 + bar_width, y_offset-5), color, -1)
                
                y_offset += 35
            
            # Show top prediction
            top_idx = sorted_indices[0]
            top_label = clf.label_for(top_idx)
            top_prob = probabilities[top_idx]
            
            cv2.putText(frame, f"TOP: {top_label} ({top_prob*100:.1f}%)", 
                       (10, frame.shape[0] - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            
            cv2.imshow("Keras Model Diagnosis", frame)
            
            # Print to console
            print("\n" + "="*50)
            for idx in sorted_indices:
                label = clf.label_for(idx)
                prob = probabilities[idx]
                print(f"{label:15s}: {prob*100:5.1f}%")
            
            if cv2.waitKey(1) == 27:
                break
                
    finally:
        camera.release()
        cv2.destroyAllWindows()
        logger.info("Stopped.")

if __name__ == "__main__":
    main()
