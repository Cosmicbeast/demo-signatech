"""
gesture_model/csv_classifier.py
---------------------------------
CSV-based gesture classifier using K-Nearest Neighbours.

Loads all CSVs from the csv/ folder at startup, trains a KNN classifier,
and exposes the same predict(feature_vector) interface as GestureModel.

CSV format (per row):
    LEFT_x0, LEFT_y0, LEFT_z0, ..., LEFT_x20, LEFT_y20, LEFT_z20,   (63 floats)
    RIGHT_x0, RIGHT_y0, RIGHT_z0, ..., RIGHT_x20, RIGHT_y20, RIGHT_z20, (63 floats)
    class  (string label)

Input to predict():
    feature_vector: List[float] — 126 floats [left_63 + right_63]
    Built by calling build_feature_vector(left_landmarks, right_landmarks).

Output:
    (gesture_id: int, confidence: float)
    gesture_id is the index into the sorted label list (matches gesture_map.json
    entries added for CSV gestures).
"""

import logging
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Dict

logger = logging.getLogger(__name__)

CSV_FEATURE_SIZE = 126  # 63 left + 63 right


class CSVClassifier:
    """
    KNN gesture classifier trained from CSV files.

    Usage:
        clf = CSVClassifier("csv/")
        clf.load()
        gesture_id, confidence = clf.predict(feature_vector)
        label = clf.label_for(gesture_id)
    """

    def __init__(self, csv_dir: str = "csv", k: int = 5):
        self._csv_dir = Path(csv_dir)
        self._k = k
        self._X: Optional[np.ndarray] = None   # (N, 126)
        self._y: Optional[np.ndarray] = None   # (N,) int labels
        self._labels: List[str] = []            # index → class name
        self._is_loaded = False

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Load all CSVs from csv_dir and fit the KNN index."""
        csv_files = sorted(self._csv_dir.glob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(
                f"No CSV files found in '{self._csv_dir}'. "
                "Ensure the csv/ folder contains gesture CSV files."
            )

        all_X, all_y = [], []
        label_map: Dict[str, int] = {}

        for csv_path in csv_files:
            rows = self._parse_csv(csv_path)
            if not rows:
                logger.warning("Skipping empty CSV: %s", csv_path.name)
                continue

            for features, label in rows:
                if label not in label_map:
                    label_map[label] = len(label_map)
                all_X.append(features)
                all_y.append(label_map[label])

        if not all_X:
            raise ValueError("All CSV files were empty or unparseable.")

        self._X = np.array(all_X, dtype=np.float32)
        self._y = np.array(all_y, dtype=np.int32)
        # Sort labels by their assigned index for consistent ordering
        self._labels = [k for k, _ in sorted(label_map.items(), key=lambda x: x[1])]
        self._is_loaded = True

        logger.info(
            "CSVClassifier loaded: %d samples | %d classes | k=%d",
            len(self._X), len(self._labels), self._k
        )
        logger.info("Classes: %s", self._labels)

    def _parse_csv(self, path: Path) -> List[Tuple[List[float], str]]:
        """Parse a single CSV file. Returns list of (features, label)."""
        rows = []
        try:
            with open(path, "r", encoding="utf-8") as f:
                lines = f.read().splitlines()
        except OSError as e:
            logger.error("Cannot read %s: %s", path.name, e)
            return rows

        if not lines:
            return rows

        # Skip header row
        header = lines[0].split(",")
        if not header[-1].strip().lstrip('"').rstrip('"').lstrip("'").rstrip("'").replace(" ", "").isdigit():
            lines = lines[1:]  # has header

        for line in lines:
            if not line.strip():
                continue
            parts = line.split(",")
            if len(parts) < CSV_FEATURE_SIZE + 1:
                continue
            try:
                features = [float(p) for p in parts[:CSV_FEATURE_SIZE]]
                label = parts[CSV_FEATURE_SIZE].strip().strip('"').strip("'")
                if label:
                    rows.append((features, label))
            except ValueError:
                continue

        return rows

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, feature_vector: List[float]) -> Tuple[int, float]:
        """
        KNN prediction on a 126-float feature vector.

        Returns:
            (gesture_id, confidence) where confidence is fraction of
            k neighbours that voted for the winning class.
        """
        if not self._is_loaded:
            raise RuntimeError("CSVClassifier.predict() called before load().")

        if len(feature_vector) != CSV_FEATURE_SIZE:
            raise ValueError(
                f"Expected {CSV_FEATURE_SIZE} features, got {len(feature_vector)}."
            )

        query = np.array(feature_vector, dtype=np.float32)

        # Skip all-zero rows (no hand detected) — return low-confidence result
        if np.all(query == 0):
            return 0, 0.0

        # Euclidean distances to all training samples
        diffs = self._X - query
        dists = np.sqrt((diffs * diffs).sum(axis=1))

        k = min(self._k, len(dists))
        nn_indices = np.argpartition(dists, k - 1)[:k]
        nn_labels = self._y[nn_indices]

        # Majority vote
        counts = np.bincount(nn_labels, minlength=len(self._labels))
        best_id = int(counts.argmax())
        confidence = float(counts[best_id]) / k

        return best_id, confidence

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def label_for(self, gesture_id: int) -> Optional[str]:
        """Return the string label for a gesture_id."""
        if 0 <= gesture_id < len(self._labels):
            return self._labels[gesture_id]
        return None

    @property
    def labels(self) -> List[str]:
        return list(self._labels)

    @property
    def num_classes(self) -> int:
        return len(self._labels)

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded


# ------------------------------------------------------------------
# Feature vector builder
# ------------------------------------------------------------------

def build_feature_vector(
    left_landmarks,   # List[Tuple[float,float,float]] or None
    right_landmarks,  # List[Tuple[float,float,float]] or None
) -> List[float]:
    """
    Build a 126-float feature vector from left + right hand landmarks.
    Missing hands are represented as 63 zeros.
    """
    def flatten(lm):
        if lm is None:
            return [0.0] * 63
        return [coord for pt in lm for coord in pt]

    return flatten(left_landmarks) + flatten(right_landmarks)
