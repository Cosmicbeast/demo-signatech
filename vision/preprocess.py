"""
vision/preprocess.py
---------------------
Phase 2 — Landmark Preprocessing

Responsibilities:
  - Validate raw landmark input from Phase 1
  - Center landmarks relative to the wrist (landmark 0)
  - Normalize scale using the maximum distance from the wrist
  - Flatten 21 (x, y, z) tuples into a 63-float feature vector

Design decisions:
  - All functions are pure and stateless — no class needed here.
  - Wrist (landmark index 0) is used as the anchor point, matching
    MediaPipe's landmark ordering.
  - We normalize by the max distance from the wrist rather than by
    bounding box, which is more robust to partial hand occlusions.
  - Z (depth) is included in the feature vector — it carries useful
    information about finger curl and hand orientation.

Input (from Phase 1):
    landmarks: List[Tuple[float, float, float]]
    — 21 points, MediaPipe normalized coords [0.0, 1.0]

Output (to Phase 3 — gesture model):
    feature_vector: List[float]
    — 63 floats, wrist-centered and scale-normalized
"""

import logging
import math
from typing import List, Tuple, Optional

logger = logging.getLogger(__name__)

# Expected landmark count from MediaPipe Hands
LANDMARK_COUNT = 21

# Wrist is always landmark index 0 in MediaPipe's hand model
WRIST_INDEX = 0

# Output vector length: 21 landmarks × 3 coordinates (x, y, z)
FEATURE_VECTOR_SIZE = LANDMARK_COUNT * 3  # = 63


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def preprocess(
    landmarks: List[Tuple[float, float, float]]
) -> Optional[List[float]]:
    """
    Full preprocessing pipeline: validate → center → normalize → flatten.

    This is the single entry point for Phase 2. Call this with the raw
    landmark list from VisionCapture and pass the result directly to the
    gesture model.

    Args:
        landmarks: 21 (x, y, z) tuples from MediaPipe, normalized [0, 1].

    Returns:
        List of 63 floats ready for model inference,
        or None if input is invalid or degenerate (e.g. all points at wrist).

    Example:
        >>> raw = [(0.5, 0.8, 0.0), (0.52, 0.76, 0.01), ...]  # 21 points
        >>> vector = preprocess(raw)
        >>> len(vector)
        63
    """
    if not _validate(landmarks):
        return None

    centered = _center_on_wrist(landmarks)
    normalized = _normalize_scale(centered)

    if normalized is None:
        # Degenerate case: all landmarks collapsed to the same point
        return None

    vector = _flatten(normalized)
    return vector


# ---------------------------------------------------------------------------
# Step 1 — Validation
# ---------------------------------------------------------------------------

def _validate(landmarks: List[Tuple[float, float, float]]) -> bool:
    """
    Sanity-check the raw landmark list before any processing.

    Checks:
      - Not None or empty
      - Exactly 21 landmarks
      - Each landmark is a 3-element sequence of finite floats

    Args:
        landmarks: Raw output from VisionCapture.

    Returns:
        True if the input is safe to process, False otherwise.
    """
    if not landmarks:
        logger.debug("Validation failed: landmarks is None or empty.")
        return False

    if len(landmarks) != LANDMARK_COUNT:
        logger.warning(
            "Validation failed: expected %d landmarks, received %d.",
            LANDMARK_COUNT, len(landmarks)
        )
        return False

    for i, point in enumerate(landmarks):
        if len(point) != 3:
            logger.warning(
                "Validation failed: landmark %d has %d coordinates (expected 3).",
                i, len(point)
            )
            return False

        x, y, z = point
        if not all(math.isfinite(v) for v in (x, y, z)):
            logger.warning(
                "Validation failed: landmark %d contains non-finite value: %s.",
                i, point
            )
            return False

    return True


# ---------------------------------------------------------------------------
# Step 2 — Wrist centering
# ---------------------------------------------------------------------------

def _center_on_wrist(
    landmarks: List[Tuple[float, float, float]]
) -> List[Tuple[float, float, float]]:
    """
    Translate all landmarks so that the wrist sits at the origin (0, 0, 0).

    Why the wrist?
      - It is always the most stable and reliably detected landmark.
      - Centering on it removes absolute position from the feature space,
        so a gesture means the same thing whether the hand is at the left
        or right side of the frame.

    Args:
        landmarks: 21 validated (x, y, z) tuples.

    Returns:
        21 translated (x, y, z) tuples with wrist at (0, 0, 0).
    """
    wrist_x, wrist_y, wrist_z = landmarks[WRIST_INDEX]

    centered = [
        (x - wrist_x, y - wrist_y, z - wrist_z)
        for x, y, z in landmarks
    ]

    logger.debug(
        "Wrist centering applied. Wrist was at (%.4f, %.4f, %.4f).",
        wrist_x, wrist_y, wrist_z
    )

    return centered


# ---------------------------------------------------------------------------
# Step 3 — Scale normalization
# ---------------------------------------------------------------------------

def _normalize_scale(
    centered: List[Tuple[float, float, float]]
) -> Optional[List[Tuple[float, float, float]]]:
    """
    Scale all landmarks so that the maximum distance from the wrist is 1.0.

    Why max-distance normalization?
      - Dividing by the bounding box can produce unstable results when a
        finger is occluded (making the box artificially small).
      - Using the furthest landmark from the wrist (usually the middle
        fingertip) gives a stable, gesture-relevant scale reference.

    Args:
        centered: 21 wrist-centered (x, y, z) tuples.

    Returns:
        21 scale-normalized (x, y, z) tuples,
        or None if all points are at the origin (degenerate input).
    """
    # Find the maximum Euclidean distance from the wrist (which is at origin)
    max_distance = max(
        math.sqrt(x * x + y * y + z * z)
        for x, y, z in centered
    )

    if max_distance < 1e-6:
        # All landmarks are essentially at the same point — cannot normalize.
        # This can happen if MediaPipe returns garbage data for a heavily
        # occluded or very distant hand.
        logger.warning(
            "Scale normalization failed: max distance from wrist is near zero (%.8f). "
            "Skipping frame.",
            max_distance
        )
        return None

    normalized = [
        (x / max_distance, y / max_distance, z / max_distance)
        for x, y, z in centered
    ]

    logger.debug(
        "Scale normalization applied. Max distance was %.4f.", max_distance
    )

    return normalized


# ---------------------------------------------------------------------------
# Step 4 — Flatten to feature vector
# ---------------------------------------------------------------------------

def _flatten(
    normalized: List[Tuple[float, float, float]]
) -> List[float]:
    """
    Flatten 21 (x, y, z) tuples into a single 63-float list.

    Ordering: [p0_x, p0_y, p0_z, p1_x, p1_y, p1_z, ..., p20_x, p20_y, p20_z]

    This matches the expected input layout of the ONNX/TFLite gesture model
    defined in Phase 3. The ordering must stay consistent between training
    and inference — do not change this without retraining the model.

    Args:
        normalized: 21 scale-normalized (x, y, z) tuples.

    Returns:
        Flat list of 63 floats.
    """
    vector = [coord for point in normalized for coord in point]

    assert len(vector) == FEATURE_VECTOR_SIZE, (
        f"Feature vector length mismatch: expected {FEATURE_VECTOR_SIZE}, "
        f"got {len(vector)}."
    )

    logger.debug("Feature vector created. Length: %d.", len(vector))

    return vector


# ---------------------------------------------------------------------------
# Utility — expose shape info for downstream validation
# ---------------------------------------------------------------------------

def expected_vector_size() -> int:
    """Return the expected feature vector length (63). For use by Phase 3."""
    return FEATURE_VECTOR_SIZE