"""
gesture_model/inference.py
---------------------------
Phase 3 — Gesture Model Inference

Responsibilities:
  - Load a trained gesture classification model (ONNX or TFLite format)
  - Accept a 63-float feature vector from Phase 2
  - Run inference and return (gesture_id, confidence)

Supported model formats:
  - .onnx  — via onnxruntime (preferred, faster on CPU)
  - .tflite — via tflite_runtime or tensorflow.lite interpreter

Design:
  - GestureModel is a class (stateful: holds the loaded model session)
  - load() is called once at startup — heavy, not per-frame
  - predict() is called every frame — must be fast and side-effect-free
  - All numpy operations use float32 — matches model training dtype
  - CPU-only by design; no CUDA/GPU dependency

Input (from Phase 2):
    feature_vector: List[float] — 63 floats, wrist-centered & normalized

Output (to Phase 4 — temporal smoothing):
    gesture_id:  int   — predicted class index (0–19 for 20-gesture vocab)
    confidence:  float — softmax probability of top-1 class [0.0, 1.0]
"""

import logging
import numpy as np
from typing import Tuple, List
from pathlib import Path

logger = logging.getLogger(__name__)

# Expected input shape: batch of 1, 63 features
EXPECTED_INPUT_SHAPE = (1, 63)
EXPECTED_VECTOR_SIZE = 63


# ---------------------------------------------------------------------------
# Custom exceptions — give callers precise failure reasons
# ---------------------------------------------------------------------------

class ModelNotLoadedError(RuntimeError):
    """Raised when predict() is called before load()."""
    pass


class InvalidFeatureVectorError(ValueError):
    """Raised when the feature vector has wrong shape or contains bad values."""
    pass


class UnsupportedModelFormatError(ValueError):
    """Raised when the model file extension is not .onnx or .tflite."""
    pass


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class GestureModel:
    """
    Loads and runs a gesture classification model for ISL recognition.

    Supports ONNX and TFLite formats — auto-detected from file extension.
    Designed as a singleton: instantiate once, call predict() per frame.

    Usage:
        model = GestureModel()
        model.load("gesture_model/isl_gesture_model.onnx")

        gesture_id, confidence = model.predict(feature_vector)

    Or use as a context manager:
        with GestureModel() as model:
            model.load("path/to/model.onnx")
            gesture_id, confidence = model.predict(vector)
    """

    SUPPORTED_FORMATS = {".onnx", ".tflite"}

    def __init__(self):
        self._format: str = None          # "onnx" or "tflite"
        self._onnx_session = None         # onnxruntime.InferenceSession
        self._tflite_interp = None        # tflite Interpreter
        self._tflite_input_idx: int = 0   # TFLite input tensor index
        self._tflite_output_idx: int = 0  # TFLite output tensor index
        self._num_classes: int = 0        # Inferred from model output shape
        self._model_path: str = None

        logger.info("GestureModel instance created (not loaded yet).")

    # ------------------------------------------------------------------
    # Context manager support
    # ------------------------------------------------------------------

    def __enter__(self) -> "GestureModel":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.unload()
        return False

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def load(self, model_path: str) -> None:
        """
        Load a gesture model from disk. Auto-detects format from extension.

        Args:
            model_path: Absolute or relative path to .onnx or .tflite file.

        Raises:
            FileNotFoundError:          Model file does not exist.
            UnsupportedModelFormatError: Extension is not .onnx or .tflite.
            ImportError:                Required runtime library not installed.
            RuntimeError:               Model file is corrupt or incompatible.
        """
        path = Path(model_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Model file not found: '{model_path}'. "
                "Ensure the path is correct and the file is present."
            )

        suffix = path.suffix.lower()

        if suffix not in self.SUPPORTED_FORMATS:
            raise UnsupportedModelFormatError(
                f"Unsupported model format: '{suffix}'. "
                f"Expected one of: {self.SUPPORTED_FORMATS}"
            )

        logger.info("Loading model from '%s' (format: %s)...", model_path, suffix)

        if suffix == ".onnx":
            self._load_onnx(str(path))
        elif suffix == ".tflite":
            self._load_tflite(str(path))

        self._model_path = str(path)
        logger.info(
            "Model loaded successfully. Classes: %d | Format: %s",
            self._num_classes, self._format
        )

    def _load_onnx(self, model_path: str) -> None:
        """Initialize an ONNX Runtime inference session (CPU provider only)."""
        try:
            import onnxruntime as ort
        except ImportError:
            raise ImportError(
                "onnxruntime is not installed. "
                "Run: pip install onnxruntime"
            )

        # Force CPU execution — no GPU dependency
        session_options = ort.SessionOptions()
        session_options.inter_op_num_threads = 1
        session_options.intra_op_num_threads = 2  # Slight parallelism on CPU

        self._onnx_session = ort.InferenceSession(
            model_path,
            sess_options=session_options,
            providers=["CPUExecutionProvider"],
        )

        # Infer number of output classes from model metadata
        output_shape = self._onnx_session.get_outputs()[0].shape
        self._num_classes = output_shape[-1]  # Last dim is class count
        self._format = "onnx"

        logger.debug(
            "ONNX session created. Input name: '%s' | Output shape: %s",
            self._onnx_session.get_inputs()[0].name,
            output_shape,
        )

    def _load_tflite(self, model_path: str) -> None:
        """Initialize a TFLite Interpreter."""
        try:
            # Try tflite_runtime first (lighter package)
            import tflite_runtime.interpreter as tflite
        except ImportError:
            try:
                # Fallback to full TensorFlow
                import tensorflow.lite as tflite
            except ImportError:
                raise ImportError(
                    "Neither tflite_runtime nor tensorflow is installed. "
                    "Run: pip install tflite-runtime  OR  pip install tensorflow"
                )

        self._tflite_interp = tflite.Interpreter(model_path=model_path)
        self._tflite_interp.allocate_tensors()

        input_details = self._tflite_interp.get_input_details()
        output_details = self._tflite_interp.get_output_details()

        self._tflite_input_idx = input_details[0]["index"]
        self._tflite_output_idx = output_details[0]["index"]

        # Infer class count from output shape
        self._num_classes = output_details[0]["shape"][-1]
        self._format = "tflite"

        logger.debug(
            "TFLite Interpreter ready. Input index: %d | Output index: %d | Classes: %d",
            self._tflite_input_idx,
            self._tflite_output_idx,
            self._num_classes,
        )

    def unload(self) -> None:
        """
        Release model resources. Safe to call even if load() was never called.
        """
        self._onnx_session = None
        self._tflite_interp = None
        self._format = None
        self._num_classes = 0
        logger.info("Model unloaded.")

    @property
    def is_loaded(self) -> bool:
        """True if a model is currently loaded and ready for inference."""
        return self._format is not None

    @property
    def num_classes(self) -> int:
        """Number of gesture classes the model was trained on."""
        return self._num_classes

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(
        self, feature_vector: List[float]
    ) -> Tuple[int, float]:
        """
        Run inference on a single feature vector and return the top prediction.

        This is the hot path — called every frame. Kept lean intentionally.

        Args:
            feature_vector: List of 63 floats from Phase 2 preprocess().

        Returns:
            Tuple of:
              gesture_id  (int)   — Predicted class index (e.g. 0 = YES, 1 = NO)
              confidence  (float) — Softmax probability [0.0, 1.0]

        Raises:
            ModelNotLoadedError:       load() has not been called.
            InvalidFeatureVectorError: Input has wrong length or bad values.
        """
        if not self.is_loaded:
            raise ModelNotLoadedError(
                "No model is loaded. Call load(model_path) before predict()."
            )

        # Validate and convert input
        input_tensor = self._prepare_input(feature_vector)

        # Run backend-specific inference
        raw_output = self._run_inference(input_tensor)

        # Convert raw logits/scores → probability distribution → top-1
        gesture_id, confidence = self._decode_output(raw_output)

        logger.debug(
            "Prediction: gesture_id=%d | confidence=%.4f | model=%s",
            gesture_id, confidence, self._format
        )

        return gesture_id, confidence

    def _prepare_input(self, feature_vector: List[float]) -> np.ndarray:
        """
        Validate and reshape the feature vector into a model-ready numpy array.

        Args:
            feature_vector: Raw 63-float list from Phase 2.

        Returns:
            numpy array of shape (1, 63) and dtype float32.

        Raises:
            InvalidFeatureVectorError: On wrong length or non-finite values.
        """
        if feature_vector is None or len(feature_vector) == 0:
            raise InvalidFeatureVectorError(
                "Feature vector is None or empty."
            )

        if len(feature_vector) != EXPECTED_VECTOR_SIZE:
            raise InvalidFeatureVectorError(
                f"Feature vector length mismatch: "
                f"expected {EXPECTED_VECTOR_SIZE}, got {len(feature_vector)}."
            )

        arr = np.array(feature_vector, dtype=np.float32)

        if not np.all(np.isfinite(arr)):
            raise InvalidFeatureVectorError(
                "Feature vector contains NaN or Inf values. "
                "Check Phase 2 normalization output."
            )

        # Reshape to (1, 63) — batch dimension of 1
        return arr.reshape(EXPECTED_INPUT_SHAPE)

    def _run_inference(self, input_tensor: np.ndarray) -> np.ndarray:
        """
        Dispatch inference to the correct backend (ONNX or TFLite).

        Args:
            input_tensor: numpy array of shape (1, 63), dtype float32.

        Returns:
            Raw model output array of shape (1, num_classes).
        """
        if self._format == "onnx":
            return self._infer_onnx(input_tensor)
        elif self._format == "tflite":
            return self._infer_tflite(input_tensor)
        else:
            raise ModelNotLoadedError(f"Unknown model format: '{self._format}'")

    def _infer_onnx(self, input_tensor: np.ndarray) -> np.ndarray:
        """Run ONNX Runtime inference."""
        input_name = self._onnx_session.get_inputs()[0].name
        outputs = self._onnx_session.run(
            None,   # None = return all outputs
            {input_name: input_tensor}
        )
        return outputs[0]  # Shape: (1, num_classes)

    def _infer_tflite(self, input_tensor: np.ndarray) -> np.ndarray:
        """Run TFLite interpreter inference."""
        self._tflite_interp.set_tensor(self._tflite_input_idx, input_tensor)
        self._tflite_interp.invoke()
        output = self._tflite_interp.get_tensor(self._tflite_output_idx)
        return output  # Shape: (1, num_classes)

    def _decode_output(
        self, raw_output: np.ndarray
    ) -> Tuple[int, float]:
        """
        Convert raw model output logits into (gesture_id, confidence).

        If the model already outputs softmax probabilities (sum ≈ 1),
        softmax is a no-op and we get the same result. Applying it to
        raw logits converts them to probabilities — safe in both cases.

        Args:
            raw_output: numpy array of shape (1, num_classes).

        Returns:
            gesture_id:  Index of the highest-confidence class.
            confidence:  Softmax probability of that class [0.0, 1.0].
        """
        logits = raw_output[0]  # Shape: (num_classes,)

        # Numerically stable softmax: subtract max before exp
        shifted = logits - np.max(logits)
        exp_vals = np.exp(shifted)
        probabilities = exp_vals / np.sum(exp_vals)

        gesture_id = int(np.argmax(probabilities))
        confidence = float(probabilities[gesture_id])

        return gesture_id, confidence

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def get_top_k(
        self, feature_vector: List[float], k: int = 3
    ) -> List[Tuple[int, float]]:
        """
        Return the top-k predictions sorted by confidence (highest first).

        Useful for debugging ambiguous gestures. Not used in the main pipeline.

        Args:
            feature_vector: 63-float input from Phase 2.
            k:              Number of top predictions to return.

        Returns:
            List of (gesture_id, confidence) tuples, length min(k, num_classes).
        """
        if not self.is_loaded:
            raise ModelNotLoadedError("No model loaded.")

        input_tensor = self._prepare_input(feature_vector)
        raw_output = self._run_inference(input_tensor)
        logits = raw_output[0]

        shifted = logits - np.max(logits)
        exp_vals = np.exp(shifted)
        probabilities = exp_vals / np.sum(exp_vals)

        top_k_indices = np.argsort(probabilities)[::-1][:k]

        return [
            (int(idx), float(probabilities[idx]))
            for idx in top_k_indices
        ]

    def __repr__(self) -> str:
        status = (
            f"loaded | format={self._format} | classes={self._num_classes}"
            if self.is_loaded
            else "not loaded"
        )
        return f"GestureModel({status})"