"""
vision/mediapipe_tracker.py
----------------------------
Phase 1 - Vision Module (updated for mediapipe >= 0.10)

Uses the new mediapipe Tasks API (HandLandmarker) instead of the
removed mp.solutions.hands API.

Requires: hand_landmarker.task model file.
Download: https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
Place at: backend/hand_landmarker.task  (or set MEDIAPIPE_MODEL_PATH env var)
"""

import cv2
import os
import logging
import urllib.request
from typing import Optional, Generator, Tuple
import numpy as np

logger = logging.getLogger(__name__)

# Default path for the hand landmarker model
_DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(__file__), "..", "hand_landmarker.task"
)
_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)

LANDMARK_COUNT = 21


def _ensure_model(model_path: str) -> str:
    """Download the hand landmarker model if not present."""
    path = os.path.abspath(model_path)
    if not os.path.exists(path):
        logger.info(
            "Hand landmarker model not found at '%s'. Downloading...", path
        )
        try:
            urllib.request.urlretrieve(_MODEL_URL, path)
            logger.info("Model downloaded to '%s'.", path)
        except Exception as e:
            raise RuntimeError(
                f"Failed to download hand landmarker model: {e}\n"
                f"Download manually from:\n  {_MODEL_URL}\n"
                f"and place at: {path}"
            ) from e
    return path


class VisionCapture:
    """
    Manages webcam capture and MediaPipe HandLandmarker detection.
    Compatible with mediapipe >= 0.10 (Tasks API).
    """

    def __init__(
        self,
        camera_index: int = 0,
        frame_width: int = 640,
        frame_height: int = 480,
        max_hands: int = 1,
        detection_confidence: float = 0.7,
        tracking_confidence: float = 0.5,
        model_path: str = None,
    ):
        self.camera_index = camera_index
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.max_hands = max_hands
        self.detection_confidence = detection_confidence
        self.tracking_confidence = tracking_confidence
        self.model_path = model_path or _DEFAULT_MODEL_PATH

        self._cap: Optional[cv2.VideoCapture] = None
        self._landmarker = None

        logger.info(
            "VisionCapture initialized | camera=%d | resolution=%dx%d",
            camera_index, frame_width, frame_height
        )

    def open(self) -> None:
        """Open webcam and initialize HandLandmarker."""
        from mediapipe.tasks.python import vision as mp_vision
        from mediapipe.tasks.python.core import base_options as mp_base

        model_path = _ensure_model(self.model_path)

        logger.info("Opening webcam (index=%d)...", self.camera_index)
        self._cap = cv2.VideoCapture(self.camera_index)

        if not self._cap.isOpened():
            raise RuntimeError(
                f"Failed to open webcam at index {self.camera_index}."
            )

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)

        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_base.BaseOptions(model_asset_path=model_path),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_hands=self.max_hands,
            min_hand_detection_confidence=self.detection_confidence,
            min_hand_presence_confidence=self.detection_confidence,
            min_tracking_confidence=self.tracking_confidence,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
        logger.info("Webcam opened. HandLandmarker initialized.")

    def release(self) -> None:
        """Release webcam and HandLandmarker resources."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            logger.info("Webcam released.")
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
            logger.info("HandLandmarker closed.")

    def __enter__(self) -> "VisionCapture":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
        return False

    def stream(self) -> Generator[Tuple[np.ndarray, Optional[list]], None, None]:
        """Yield (frame, landmarks, both_hands) for each captured frame.

        both_hands: dict {'Left': [...] or None, 'Right': [...] or None}
        """
        if self._cap is None or self._landmarker is None:
            raise RuntimeError("Call open() before stream().")

        logger.info("Starting frame capture loop...")

        while True:
            ret, frame = self._cap.read()
            if not ret:
                logger.warning("Failed to read frame. Stopping stream.")
                break

            landmarks, both_hands = self._process_frame(frame)
            yield frame, landmarks, both_hands

    def _process_frame(self, frame: np.ndarray):
        """Run HandLandmarker on a single BGR frame.

        Returns:
            (first_hand_landmarks, both_hands_dict)
            both_hands_dict: {'Left': [...] or None, 'Right': [...] or None}
        """
        import mediapipe as mp

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        result = self._landmarker.detect(mp_image)

        both_hands = {'Left': None, 'Right': None}

        if not result.hand_landmarks:
            return None, both_hands

        # Populate both_hands using handedness labels
        for i, hand in enumerate(result.hand_landmarks):
            if len(hand) != LANDMARK_COUNT:
                continue
            lm_list = [(lm.x, lm.y, lm.z) for lm in hand]
            if result.handedness and i < len(result.handedness):
                side = result.handedness[i][0].display_name  # 'Left' or 'Right'
                both_hands[side] = lm_list
            # First hand always goes to the primary slot
            if i == 0 and both_hands['Left'] is None and both_hands['Right'] is None:
                both_hands['Left'] = lm_list

        # Return first hand for single-hand pipeline compatibility
        first = result.hand_landmarks[0]
        if len(first) != LANDMARK_COUNT:
            return None, both_hands

        return [(lm.x, lm.y, lm.z) for lm in first], both_hands

    def get_frame_size(self) -> Tuple[int, int]:
        """Return actual capture resolution as (width, height)."""
        if self._cap is None:
            return (self.frame_width, self.frame_height)
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (w, h)

    def draw_landmarks(self, frame: np.ndarray, result) -> np.ndarray:
        """Draw hand skeleton overlay for debug/demo. Pass the raw result object."""
        if result is None or not result.hand_landmarks:
            return frame

        from mediapipe.tasks.python.vision import drawing_utils, HandLandmarksConnections
        from mediapipe.tasks.python.vision.drawing_utils import DrawingSpec

        annotated = frame.copy()
        for hand_landmarks in result.hand_landmarks:
            drawing_utils.draw_landmarks(
                annotated,
                hand_landmarks,
                HandLandmarksConnections.HAND_CONNECTIONS,
                DrawingSpec(color=(0, 220, 100), thickness=2, circle_radius=3),
                DrawingSpec(color=(255, 255, 255), thickness=2),
            )
        return annotated
