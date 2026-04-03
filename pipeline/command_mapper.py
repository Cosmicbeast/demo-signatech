"""
pipeline/command_mapper.py
---------------------------
Phase 5 — Gesture to Word Mapping

Responsibilities:
  - Load gesture vocabulary from gesture_map.json at startup
  - Map gesture_id (int) → word (str) for the main pipeline
  - Map word (str) → gesture_id (int) for training tools and debugging
  - Handle unknown gesture IDs gracefully without crashing the pipeline
  - Support hot-reload of the vocabulary file at runtime
  - Expose vocabulary introspection methods for UI and NLP modules

Design:
  - CommandMapper is a class that owns the loaded vocabulary state
  - JSON file has a '_metadata' block (ignored during lookup) and
    a 'gestures' block (the actual id → word mapping)
  - All integer keys are stored as int internally after loading
    (JSON forces string keys, so we convert on load)
  - Bidirectional maps are built once at load time for O(1) lookups

Input  (from Phase 4 — smoothing.py):   gesture_id: int
Output (to Phase 6 — sentence_builder): word: str  OR  None
"""

import json
import logging
from pathlib import Path
from typing import Optional, Dict, List, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------------------------

class VocabularyLoadError(RuntimeError):
    """Raised when gesture_map.json cannot be loaded or is malformed."""
    pass


class VocabularyNotLoadedError(RuntimeError):
    """Raised when lookup is attempted before vocabulary is loaded."""
    pass


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class CommandMapper:
    """
    Bidirectional gesture vocabulary manager.

    Loads gesture_map.json and provides fast O(1) lookups in both
    directions:  gesture_id → word  and  word → gesture_id.

    Usage:
        mapper = CommandMapper("gesture_map.json")
        mapper.load()

        word = mapper.get_word(7)          # → "HELLO"
        gid  = mapper.get_id("HELLO")      # → 7
        all_words = mapper.vocabulary()    # → ["YES", "NO", ...]

    Or use as a context manager:
        with CommandMapper("gesture_map.json") as mapper:
            word = mapper.get_word(7)
    """

    # Key names inside the JSON file
    _GESTURES_KEY  = "gestures"
    _METADATA_KEY  = "_metadata"

    def __init__(self, map_path: str = "gesture_map.json"):
        """
        Args:
            map_path: Path to gesture_map.json.
                      Relative paths are resolved from the current
                      working directory (i.e. backend/).
        """
        self._map_path: Path = Path(map_path)

        # Forward map: gesture_id (int) → word (str)
        self._id_to_word: Dict[int, str] = {}

        # Reverse map: word (str, uppercase) → gesture_id (int)
        self._word_to_id: Dict[str, int] = {}

        # Metadata block from JSON (informational only)
        self._metadata: dict = {}

        self._is_loaded: bool = False

        logger.info(
            "CommandMapper created. Vocabulary path: '%s'", self._map_path
        )

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> "CommandMapper":
        self.load()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        # Nothing to release — JSON is loaded into memory
        return False

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load(self) -> None:
        """
        Load and parse gesture_map.json into memory.

        Builds both the forward (id → word) and reverse (word → id)
        lookup dictionaries for O(1) access in both directions.

        Raises:
            VocabularyLoadError: File not found, invalid JSON,
                                 missing 'gestures' key, or empty vocabulary.
        """
        logger.info("Loading vocabulary from '%s'...", self._map_path)

        # --- Existence check ---
        if not self._map_path.exists():
            raise VocabularyLoadError(
                f"Vocabulary file not found: '{self._map_path}'. "
                "Ensure gesture_map.json is in the backend/ directory."
            )

        # --- Parse JSON ---
        try:
            with open(self._map_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
        except json.JSONDecodeError as e:
            raise VocabularyLoadError(
                f"gesture_map.json is not valid JSON: {e}"
            )
        except OSError as e:
            raise VocabularyLoadError(
                f"Could not read gesture_map.json: {e}"
            )

        # --- Extract metadata (optional block) ---
        self._metadata = raw.get(self._METADATA_KEY, {})

        # --- Extract gestures block ---
        if self._GESTURES_KEY not in raw:
            raise VocabularyLoadError(
                f"gesture_map.json is missing the '{self._GESTURES_KEY}' key. "
                "Expected format: { \"gestures\": { \"0\": \"YES\", ... } }"
            )

        gestures_raw: dict = raw[self._GESTURES_KEY]

        if not gestures_raw:
            raise VocabularyLoadError(
                "gesture_map.json has an empty 'gestures' block. "
                "At least one gesture mapping is required."
            )

        # --- Build lookup tables ---
        # JSON forces all keys to be strings — convert to int for the
        # pipeline which works with integer gesture IDs from Phase 3.
        id_to_word: Dict[int, str] = {}
        word_to_id: Dict[str, int] = {}
        duplicate_warnings: List[str] = []

        for str_key, word in gestures_raw.items():

            # Validate that the key is a valid integer
            try:
                gesture_id = int(str_key)
            except ValueError:
                raise VocabularyLoadError(
                    f"Non-integer gesture key found: '{str_key}'. "
                    "All keys in 'gestures' must be integer strings like \"0\", \"1\"."
                )

            # Validate that the word is a non-empty string
            if not isinstance(word, str) or not word.strip():
                raise VocabularyLoadError(
                    f"Invalid word for gesture_id {gesture_id}: '{word}'. "
                    "All values must be non-empty strings."
                )

            clean_word = word.strip().upper()

            # Warn about duplicate gesture IDs
            if gesture_id in id_to_word:
                duplicate_warnings.append(
                    f"Duplicate gesture_id {gesture_id} — "
                    f"'{id_to_word[gesture_id]}' overwritten by '{clean_word}'"
                )

            # Warn about duplicate words
            if clean_word in word_to_id:
                duplicate_warnings.append(
                    f"Duplicate word '{clean_word}' — "
                    f"mapped to both {word_to_id[clean_word]} and {gesture_id}"
                )

            id_to_word[gesture_id] = clean_word
            word_to_id[clean_word] = gesture_id

        # Log any duplicates found
        for warning in duplicate_warnings:
            logger.warning("Vocabulary warning: %s", warning)

        # Commit to instance state
        self._id_to_word = id_to_word
        self._word_to_id = word_to_id
        self._is_loaded = True

        logger.info(
            "Vocabulary loaded: %d gestures | version: %s | path: '%s'",
            len(self._id_to_word),
            self._metadata.get("version", "unknown"),
            self._map_path,
        )

    def reload(self) -> None:
        """
        Hot-reload the vocabulary from disk without restarting the pipeline.

        Useful when gesture_map.json is updated during a demo session
        to add new gestures. Atomically swaps the old vocabulary with
        the new one — if loading fails, the old vocabulary stays intact.

        Raises:
            VocabularyLoadError: If the new file is invalid.
                                 Old vocabulary remains active on failure.
        """
        logger.info("Hot-reloading vocabulary...")

        # Save current state in case the reload fails
        old_id_to_word = self._id_to_word.copy()
        old_word_to_id = self._word_to_id.copy()
        old_metadata   = self._metadata.copy()
        old_loaded     = self._is_loaded

        try:
            # Temporarily mark as not loaded so load() runs fresh
            self._is_loaded = False
            self._id_to_word = {}
            self._word_to_id = {}
            self.load()
            logger.info("Hot-reload successful.")

        except VocabularyLoadError as e:
            # Rollback to previous state
            self._id_to_word = old_id_to_word
            self._word_to_id = old_word_to_id
            self._metadata   = old_metadata
            self._is_loaded  = old_loaded
            logger.error(
                "Hot-reload failed — old vocabulary kept active. Error: %s", e
            )
            raise

    # ------------------------------------------------------------------
    # Core lookups
    # ------------------------------------------------------------------

    def get_word(self, gesture_id: int) -> Optional[str]:
        """
        Look up the word for a given gesture ID.

        This is the main method called by the pipeline on every stable
        gesture emission from Phase 4.

        Args:
            gesture_id: Integer class index from the gesture model (0–19).

        Returns:
            The corresponding word string (e.g. "HELLO"),
            or None if the gesture_id has no mapping in the vocabulary.

        Raises:
            VocabularyNotLoadedError: If load() has not been called.
        """
        self._assert_loaded("get_word")

        word = self._id_to_word.get(gesture_id)

        if word is None:
            logger.warning(
                "Unknown gesture_id: %d — no mapping in vocabulary. "
                "Check gesture_map.json or retrain the model.",
                gesture_id
            )
        else:
            logger.debug("Mapped gesture_id=%d → '%s'", gesture_id, word)

        return word

    def get_id(self, word: str) -> Optional[int]:
        """
        Reverse lookup: word → gesture_id.

        Used by training tools, tests, and debugging overlays.
        Case-insensitive: "hello", "HELLO", "Hello" all return 7.

        Args:
            word: The gesture label string (e.g. "HELLO").

        Returns:
            The corresponding gesture_id (int),
            or None if the word is not in the vocabulary.

        Raises:
            VocabularyNotLoadedError: If load() has not been called.
        """
        self._assert_loaded("get_id")

        if not word or not word.strip():
            logger.warning("get_id called with empty or None word.")
            return None

        gesture_id = self._word_to_id.get(word.strip().upper())

        if gesture_id is None:
            logger.warning(
                "Unknown word: '%s' — no gesture_id mapping found.", word
            )

        return gesture_id

    # ------------------------------------------------------------------
    # Vocabulary introspection
    # ------------------------------------------------------------------

    def vocabulary(self) -> List[str]:
        """
        Return all words in the vocabulary, sorted alphabetically.

        Used by the NLP module to know the valid word set, and by the
        UI to build autocomplete or display gesture lists.

        Returns:
            Sorted list of word strings (e.g. ["BAD", "COME", "EAT", ...]).
        """
        self._assert_loaded("vocabulary")
        return sorted(self._id_to_word.values())

    def all_mappings(self) -> List[Tuple[int, str]]:
        """
        Return all (gesture_id, word) pairs sorted by gesture_id.

        Useful for logging the full vocabulary on startup, building
        training data manifests, or rendering a gesture reference card.

        Returns:
            List of (int, str) tuples sorted by gesture_id ascending.
        """
        self._assert_loaded("all_mappings")
        return sorted(self._id_to_word.items())

    def contains_id(self, gesture_id: int) -> bool:
        """
        Check if a gesture_id exists in the vocabulary.

        Args:
            gesture_id: Integer class index to check.

        Returns:
            True if the gesture_id has a mapping, False otherwise.
        """
        self._assert_loaded("contains_id")
        return gesture_id in self._id_to_word

    def contains_word(self, word: str) -> bool:
        """
        Check if a word exists in the vocabulary (case-insensitive).

        Args:
            word: The word string to check.

        Returns:
            True if the word is in the vocabulary, False otherwise.
        """
        self._assert_loaded("contains_word")
        if not word:
            return False
        return word.strip().upper() in self._word_to_id

    @property
    def size(self) -> int:
        """Number of gesture mappings currently loaded."""
        return len(self._id_to_word)

    @property
    def is_loaded(self) -> bool:
        """True if the vocabulary has been loaded from disk."""
        return self._is_loaded

    @property
    def metadata(self) -> dict:
        """
        Return a copy of the metadata block from gesture_map.json.
        Contains version, language, description fields.
        """
        return self._metadata.copy()

    def valid_id_range(self) -> Tuple[int, int]:
        """
        Return the (min_id, max_id) range present in the vocabulary.

        Useful for validating that the model's output class count
        matches the vocabulary size.

        Returns:
            Tuple of (min_gesture_id, max_gesture_id).

        Raises:
            VocabularyNotLoadedError: If load() has not been called.
        """
        self._assert_loaded("valid_id_range")
        ids = list(self._id_to_word.keys())
        return (min(ids), max(ids))

    def summary(self) -> str:
        """
        Return a human-readable summary string for logging at startup.

        Example output:
            Vocabulary: 20 gestures | IDs 0–19 | version 1.0
            Words: BAD, COME, EAT, EGO, GO, GOOD, HELLO, HELP, I,
                   LESS, MORE, NAME, NO, PLEASE, SLEEP, SORRY,
                   STOP, THANK YOU, WATER, YES
        """
        if not self._is_loaded:
            return "Vocabulary: not loaded"

        min_id, max_id = self.valid_id_range()
        words_str = ", ".join(self.vocabulary())
        version = self._metadata.get("version", "unknown")

        return (
            f"Vocabulary: {self.size} gestures | "
            f"IDs {min_id}–{max_id} | version {version}\n"
            f"Words: {words_str}"
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _assert_loaded(self, method_name: str) -> None:
        """
        Guard: raise if vocabulary is not loaded.
        Called at the top of every public method that needs the data.
        """
        if not self._is_loaded:
            raise VocabularyNotLoadedError(
                f"CommandMapper.{method_name}() called before load(). "
                "Call mapper.load() or use as a context manager."
            )

    def __repr__(self) -> str:
        status = (
            f"loaded | {self.size} gestures"
            if self._is_loaded
            else "not loaded"
        )
        return f"CommandMapper(path='{self._map_path}', {status})"

    def __len__(self) -> int:
        """Allow len(mapper) to return the vocabulary size."""
        return self.size