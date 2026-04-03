"""
utils/config.py
----------------
Global configuration for the SignaTech pipeline.

All tunable parameters live here. Every module imports from this file
rather than hardcoding values. Environment variable overrides are
supported for CI, deployment, and demo customization without code changes.

Usage:
    from utils.config import Config
    cfg = Config()
    print(cfg.WEBCAM_INDEX)        # → 0
    print(cfg.NLP_BACKEND)         # → "mock"

Environment variable overrides (all optional):
    SIGNATECH_WEBCAM_INDEX         int
    SIGNATECH_MODEL_PATH           str
    SIGNATECH_GESTURE_MAP_PATH     str
    SIGNATECH_NLP_BACKEND          str  (local | colab | mock)
    SIGNATECH_COLAB_URL            str
    SIGNATECH_TTS_BACKEND          str  (pyttsx3 | gtts | mock)
    SIGNATECH_WS_HOST              str
    SIGNATECH_WS_PORT              int
    SIGNATECH_LOG_LEVEL            str  (DEBUG | INFO | WARNING | ERROR)
"""

import os
import logging

logger = logging.getLogger(__name__)


def _env_str(key: str, default: str) -> str:
    """Read a string environment variable with a fallback default."""
    value = os.environ.get(key, default)
    if value != default:
        logger.info("Config override: %s = '%s'", key, value)
    return value


def _env_int(key: str, default: int) -> int:
    """Read an integer environment variable with a fallback default."""
    raw = os.environ.get(key)
    if raw is None:
        return default
    try:
        value = int(raw)
        logger.info("Config override: %s = %d", key, value)
        return value
    except ValueError:
        logger.warning(
            "Invalid value for %s: '%s'. Using default %d.", key, raw, default
        )
        return default


def _env_float(key: str, default: float) -> float:
    """Read a float environment variable with a fallback default."""
    raw = os.environ.get(key)
    if raw is None:
        return default
    try:
        value = float(raw)
        logger.info("Config override: %s = %.3f", key, value)
        return value
    except ValueError:
        logger.warning(
            "Invalid value for %s: '%s'. Using default %.3f.",
            key, raw, default
        )
        return default


class Config:
    """
    Central configuration object for the SignaTech pipeline.

    Instantiate once in app.py and pass to components that need it,
    or import the module-level DEFAULT_CONFIG singleton.

    All values are resolved at construction time from defaults +
    environment variable overrides.
    """

    def __init__(self):

        # ------------------------------------------------------------------
        # Vision (Phase 1)
        # ------------------------------------------------------------------

        # OpenCV camera device index
        self.WEBCAM_INDEX: int = _env_int(
            "SIGNATECH_WEBCAM_INDEX", 0
        )
        # Capture resolution
        self.FRAME_WIDTH:  int = 640
        self.FRAME_HEIGHT: int = 480

        # MediaPipe Hands configuration
        self.MAX_HANDS:              int   = 1
        self.DETECTION_CONFIDENCE:   float = 0.70
        self.TRACKING_CONFIDENCE:    float = 0.50

        # ------------------------------------------------------------------
        # Preprocessing (Phase 2)
        # ------------------------------------------------------------------

        self.LANDMARK_COUNT:     int = 21
        self.FEATURE_VECTOR_SIZE: int = 63   # 21 × 3

        # ------------------------------------------------------------------
        # Gesture model (Phase 3)
        # ------------------------------------------------------------------

        self.MODEL_PATH: str = _env_str(
            "SIGNATECH_MODEL_PATH",
            "gesture_model/isl_gesture_model.onnx"
        )
        # Set to "tflite" for TFLite model support
        self.MODEL_FORMAT: str = "onnx"

        # ------------------------------------------------------------------
        # Temporal smoothing (Phase 4)
        # ------------------------------------------------------------------

        # Number of frames in the sliding window buffer
        self.SMOOTHING_WINDOW_SIZE: int = 15
        # Per-frame confidence required to enter the vote
        self.MIN_CONFIDENCE:        float = 0.80
        # Fraction of window the majority must occupy to emit
        self.STABILITY_RATIO:       float = 0.70
        # Seconds before the same gesture can fire again
        self.COOLDOWN_SECONDS:      float = 1.5

        # ------------------------------------------------------------------
        # Gesture vocabulary (Phase 5)
        # ------------------------------------------------------------------

        self.GESTURE_MAP_PATH: str = _env_str(
            "SIGNATECH_GESTURE_MAP_PATH",
            "gesture_map.json"
        )

        # ------------------------------------------------------------------
        # Sentence builder (Phase 6)
        # ------------------------------------------------------------------

        # Seconds of silence before sentence is finalized
        self.PAUSE_TIMEOUT:  float = 2.0
        # Hard cap on words per sentence
        self.MAX_WORDS:      int   = 15
        # Minimum words needed for a sentence to be emitted
        self.MIN_WORDS:      int   = 1

        # ------------------------------------------------------------------
        # NLP client (Phase 7)
        # ------------------------------------------------------------------

        # "local" | "colab" | "mock"
        self.NLP_BACKEND: str = _env_str(
            "SIGNATECH_NLP_BACKEND", "mock"
        )
        # T5 model name for local backend
        self.NLP_MODEL_NAME: str = "google/flan-t5-small"
        # Optional cache directory for HuggingFace weights
        self.NLP_CACHE_DIR: str = _env_str(
            "SIGNATECH_NLP_CACHE_DIR", ""
        ) or None
        # Colab server URL (required when NLP_BACKEND == "colab")
        self.COLAB_URL: str = _env_str(
            "SIGNATECH_COLAB_URL", ""
        ) or None

        # ------------------------------------------------------------------
        # Text-to-Speech (Phase 8)
        # ------------------------------------------------------------------

        # "pyttsx3" | "gtts" | "mock"
        self.TTS_BACKEND: str = _env_str(
            "SIGNATECH_TTS_BACKEND", "mock"
        )
        # pyttsx3 speech rate (words per minute)
        self.TTS_RATE:   int   = 175
        # pyttsx3 volume [0.0, 1.0]
        self.TTS_VOLUME: float = 1.0
        # gTTS language code
        self.TTS_LANG:   str   = "en"
        # Maximum sentences held in the TTS queue
        self.TTS_QUEUE_SIZE: int = 5

        # ------------------------------------------------------------------
        # WebSocket server (Phase 9)
        # ------------------------------------------------------------------

        self.WS_HOST: str = _env_str("SIGNATECH_WS_HOST", "localhost")
        self.WS_PORT: int = _env_int("SIGNATECH_WS_PORT", 8765)

        # ------------------------------------------------------------------
        # OpenCV overlay display
        # ------------------------------------------------------------------

        # Window name shown in the OS title bar
        self.WINDOW_NAME: str = "SignaTech — ISL Recognition"
        # Show the FPS counter in the overlay
        self.SHOW_FPS:    bool = True
        # Show the confidence bar in the overlay
        self.SHOW_CONFIDENCE: bool = True

        # ------------------------------------------------------------------
        # Logging
        # ------------------------------------------------------------------

        self.LOG_LEVEL: str = _env_str(
            "SIGNATECH_LOG_LEVEL", "INFO"
        )
        self.LOG_FORMAT: str = (
            "%(asctime)s | %(levelname)-8s | %(name)-30s | %(message)s"
        )
        self.LOG_DATE_FORMAT: str = "%H:%M:%S"

    def validate(self) -> None:
        """
        Validate critical configuration values before startup.

        Raises:
            ValueError: A required value is missing or invalid.
        """
        if self.NLP_BACKEND == "colab" and not self.COLAB_URL:
            raise ValueError(
                "NLP_BACKEND is set to 'colab' but COLAB_URL is not set.\n"
                "Set environment variable: SIGNATECH_COLAB_URL=https://..."
            )

        if self.MIN_WORDS > self.MAX_WORDS:
            raise ValueError(
                f"MIN_WORDS ({self.MIN_WORDS}) cannot exceed "
                f"MAX_WORDS ({self.MAX_WORDS})."
            )

        if not (0.0 < self.MIN_CONFIDENCE <= 1.0):
            raise ValueError(
                f"MIN_CONFIDENCE must be in (0, 1], got {self.MIN_CONFIDENCE}."
            )

        if not (0.0 < self.STABILITY_RATIO <= 1.0):
            raise ValueError(
                f"STABILITY_RATIO must be in (0, 1], got {self.STABILITY_RATIO}."
            )

        logger.info("Config validated successfully.")

    def summary(self) -> str:
        """Return a human-readable config summary for startup logging."""
        return (
            f"\n{'='*60}\n"
            f"  SignaTech Configuration\n"
            f"{'='*60}\n"
            f"  Webcam index:       {self.WEBCAM_INDEX}\n"
            f"  Model path:         {self.MODEL_PATH}\n"
            f"  Gesture map:        {self.GESTURE_MAP_PATH}\n"
            f"  NLP backend:        {self.NLP_BACKEND}"
            f"{' ← ' + self.COLAB_URL if self.COLAB_URL else ''}\n"
            f"  TTS backend:        {self.TTS_BACKEND}\n"
            f"  WebSocket:          ws://{self.WS_HOST}:{self.WS_PORT}\n"
            f"  Smoothing window:   {self.SMOOTHING_WINDOW_SIZE} frames\n"
            f"  Min confidence:     {self.MIN_CONFIDENCE}\n"
            f"  Pause timeout:      {self.PAUSE_TIMEOUT}s\n"
            f"  Max words:          {self.MAX_WORDS}\n"
            f"  Log level:          {self.LOG_LEVEL}\n"
            f"{'='*60}"
        )


# Module-level singleton — import this for quick access
DEFAULT_CONFIG = Config()