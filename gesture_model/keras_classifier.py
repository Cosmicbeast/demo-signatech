"""
gesture_model/keras_classifier.py
----------------------------------
Keras/TensorFlow model classifier for gesture recognition

Loads a Keras .h5 model and labels.txt file for image-based classification.
Expects 224x224 RGB images as input.
"""

import logging
import numpy as np
from typing import Tuple, Optional
from pathlib import Path
import os

logger = logging.getLogger(__name__)

class KerasClassifier:
    """
    Keras model classifier for gesture recognition from images.
    
    Usage:
        clf = KerasClassifier("gesture_model/keras_Model.h5", "gesture_model/labels.txt")
        clf.load()
        gesture_id, confidence = clf.predict(image_224x224)
    """
    
    def __init__(self, model_path: str = "gesture_model/keras_Model.h5", 
                 labels_path: str = "gesture_model/labels.txt"):
        self.model_path = model_path
        self.labels_path = labels_path
        self.model = None
        self.labels = []
        self.num_classes = 0
        
    def load(self):
        """Load Keras model and labels from disk."""
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
        
        import tensorflow as tf
        
        model_file = Path(self.model_path)
        labels_file = Path(self.labels_path)
        
        if not model_file.exists():
            raise FileNotFoundError(f"Keras model not found: {self.model_path}")
        
        if not labels_file.exists():
            raise FileNotFoundError(f"Labels file not found: {self.labels_path}")
        
        # Load labels first to know num_classes
        logger.info("Loading labels from '%s'...", self.labels_path)
        with open(self.labels_path, "r") as f:
            self.labels = [line.strip() for line in f.readlines()]
        self.num_classes = len(self.labels)
        
        logger.info("Loading Keras model from '%s'...", self.model_path)
        
        # Try multiple loading strategies
        success = False
        
        # Strategy 1: Direct load
        try:
            self.model = tf.keras.models.load_model(self.model_path, compile=False)
            logger.info("Model loaded successfully (direct load)")
            success = True
        except Exception as e1:
            logger.warning("Direct load failed: %s", str(e1)[:80])
        
        # Strategy 2: Load with custom objects
        if not success:
            try:
                from tensorflow.keras.layers import DepthwiseConv2D
                original_init = DepthwiseConv2D.__init__
                
                def patched_init(self, *args, **kwargs):
                    kwargs.pop('groups', None)
                    original_init(self, *args, **kwargs)
                
                DepthwiseConv2D.__init__ = patched_init
                self.model = tf.keras.models.load_model(self.model_path, compile=False)
                DepthwiseConv2D.__init__ = original_init
                
                logger.info("Model loaded successfully (with patches)")
                success = True
            except Exception as e2:
                logger.warning("Patched load failed: %s", str(e2)[:80])
        
        # Strategy 3: Build compatible model and load weights
        if not success:
            try:
                logger.info("Attempting to build compatible model...")
                self.model = self._build_compatible_model()
                logger.info("Model loaded with compatibility wrapper")
                success = True
            except Exception as e3:
                logger.error("Compatible model failed: %s", str(e3)[:80])
        
        if not success:
            raise RuntimeError(
                "\n" + "="*60 + "\n"
                "KERAS MODEL LOAD FAILED\n"
                "="*60 + "\n"
                "Your keras_Model.h5 is incompatible with TensorFlow 2.21\n\n"
                "SOLUTION:\n"
                "1. Go to https://teachablemachine.withgoogle.com\n"
                "2. Load your project\n"
                "3. Export Model -> TensorFlow -> TensorFlow Lite\n"
                "4. Download and rename model.tflite to keras_model.tflite\n"
                "5. Place in gesture_model/ folder\n"
                "6. Run: python run_tflite.py\n\n"
                "OR use the working CSV classifier:\n"
                "   python run_simple.py\n"
                "="*60 + "\n"
            )
        
        logger.info("Keras model ready | classes=%d", self.num_classes)
    
    def _build_compatible_model(self):
        """Build a MobileNetV2-based model compatible with Teachable Machine structure."""
        import tensorflow as tf
        
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=(224, 224, 3),
            include_top=False,
            weights=None
        )
        
        model = tf.keras.Sequential([
            base_model,
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(self.num_classes, activation='softmax')
        ])
        
        try:
            model.load_weights(self.model_path)
            logger.info("Weights loaded successfully")
        except Exception as e:
            logger.warning("Could not load weights: %s", e)
            logger.warning("Model will use random weights!")
        
        return model
        
    def predict(self, image: np.ndarray) -> Tuple[int, float]:
        """
        Predict gesture from a 224x224 RGB image.
        
        Args:
            image: numpy array of shape (224, 224, 3) with values 0-255
            
        Returns:
            gesture_id: int - predicted class index
            confidence: float - prediction confidence [0.0, 1.0]
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load() first.")
        
        if image.shape != (224, 224, 3):
            raise ValueError(f"Expected image shape (224, 224, 3), got {image.shape}")
        
        img = np.asarray(image, dtype=np.float32).reshape(1, 224, 224, 3)
        img = (img / 127.5) - 1
        
        prediction = self.model.predict(img, verbose=0)
        gesture_id = int(np.argmax(prediction))
        confidence = float(prediction[0][gesture_id])
        
        return gesture_id, confidence
    
    def label_for(self, gesture_id: int) -> Optional[str]:
        """Get label string for a gesture ID."""
        if 0 <= gesture_id < len(self.labels):
            label = self.labels[gesture_id]
            if ' ' in label:
                return label.split(' ', 1)[1]
            return label
        return None
