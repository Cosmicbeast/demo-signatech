"""
pipeline/sentence_builder.py
-----------------------------
Phase 6 — Sentence Builder

Responsibilities:
  - Accept words one at a time from Phase 5 (command_mapper)
  - Filter consecutive duplicate words (same word signed twice)
  - Detect sentence completion via configurable pause timeout
  - Enforce a maximum word count per sentence
  - Maintain a complete session history of all emitted sentences
  - Expose a clean state machine so the pipeline knows when to trigger NLP

State machine:
    IDLE      → No words yet. Waiting for first word.
    BUILDING  → At least one word received. Accumulating words.
    COMPLETE  → Pause timeout exceeded OR max length reached.
                Sentence is ready to be consumed by Phase 7.

    IDLE     --[word received]-->  BUILDING
    BUILDING --[word received]-->  BUILDING  (buffer grows)
    BUILDING --[pause / max len]-> COMPLETE
    COMPLETE --[reset() called]--> IDLE

The caller is responsible for polling check_timeout() regularly
(e.g. every frame in the main loop) so that the BUILDING → COMPLETE
transition fires even when the user stops signing mid-sentence.

Input  (from Phase 5 — command_mapper.py): word: str
Output (to Phase 7 — nlp_api_client.py):  sentence: str  (on COMPLETE)
"""

import time
import logging
from enum import Enum, auto
from typing import Optional, List
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# State enum
# ---------------------------------------------------------------------------

class BuilderState(Enum):
    """
    The three states of the sentence builder state machine.
    """
    IDLE     = auto()   # No words buffered — waiting
    BUILDING = auto()   # Words are accumulating — pause timer running
    COMPLETE = auto()   # Sentence ready — waiting for Phase 7 to consume it


# ---------------------------------------------------------------------------
# Sentence record (history entry)
# ---------------------------------------------------------------------------

@dataclass
class SentenceRecord:
    """
    Immutable record of a completed sentence stored in session history.

    Attributes:
        raw_sentence:   The joined word string before NLP  (e.g. "I GO SCHOOL")
        nlp_sentence:   The corrected sentence after NLP   (filled by Phase 7)
        word_count:     Number of words in the sentence
        completed_at:   Unix timestamp when the sentence was finalized
        trigger:        What caused completion: "pause" or "max_length"
    """
    raw_sentence:  str
    word_count:    int
    completed_at:  float
    trigger:       str              # "pause" | "max_length"
    nlp_sentence:  str = ""         # Filled in by Phase 7 after NLP correction


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class SentenceBuilder:
    """
    Stateful sentence accumulator with pause-based completion detection.

    The builder operates as a state machine. Call add_word() whenever
    Phase 5 emits a stable word. Call check_timeout() every frame to
    trigger the BUILDING → COMPLETE transition when the user pauses.
    Call consume() to retrieve the completed sentence and reset to IDLE.

    Usage:
        builder = SentenceBuilder(pause_timeout=2.0, max_words=12)

        # In the main loop:
        word = mapper.get_word(stable_id)
        if word:
            builder.add_word(word)

        # Every frame — detects silence:
        if builder.check_timeout():
            sentence = builder.consume()
            nlp_client.send(sentence)

        # OR — force completion manually:
        builder.force_complete()
        sentence = builder.consume()
    """

    def __init__(
        self,
        pause_timeout: float = 2.0,
        max_words: int = 15,
        min_words: int = 1,
    ):
        """
        Args:
            pause_timeout:
                Seconds of silence (no new word) before the sentence is
                considered complete. Recommended: 1.5–3.0 seconds.
                Shorter = more responsive but cuts off slow signers.

            max_words:
                Maximum words per sentence. If this is reached the sentence
                is immediately marked COMPLETE regardless of pause timeout.
                Prevents runaway sentences during continuous signing.

            min_words:
                Minimum words required for a sentence to be emitted.
                Sentences shorter than this are discarded on timeout.
                Default 1 — single-word utterances like "HELP" are valid.
        """
        if pause_timeout <= 0:
            raise ValueError(
                f"pause_timeout must be positive, got {pause_timeout}."
            )
        if max_words < 1:
            raise ValueError(
                f"max_words must be >= 1, got {max_words}."
            )
        if min_words < 1:
            raise ValueError(
                f"min_words must be >= 1, got {min_words}."
            )
        if min_words > max_words:
            raise ValueError(
                f"min_words ({min_words}) cannot exceed max_words ({max_words})."
            )

        self.pause_timeout = pause_timeout
        self.max_words     = max_words
        self.min_words     = min_words

        # Core buffer and state
        self._words:        List[str]    = []
        self._state:        BuilderState = BuilderState.IDLE
        self._last_word_time: float      = 0.0
        self._completion_trigger: str    = ""

        # Session history — every completed sentence is recorded here
        self._history: List[SentenceRecord] = []

        # Counters for diagnostics
        self._total_words_received: int  = 0
        self._total_duplicates_dropped: int = 0
        self._total_sentences_built: int = 0
        self._total_sentences_discarded: int = 0

        logger.info(
            "SentenceBuilder initialized | pause=%.1fs | max_words=%d | min_words=%d",
            pause_timeout, max_words, min_words
        )

    # ------------------------------------------------------------------
    # Primary interface — called from the main pipeline loop
    # ------------------------------------------------------------------

    def add_word(
        self,
        word: str,
        timestamp: Optional[float] = None
    ) -> bool:
        """
        Add a recognized word to the current sentence buffer.

        Applies consecutive deduplication — if the word is the same as
        the last word in the buffer, it is silently dropped. This handles
        the case where the user holds a gesture steady and Phase 4's
        cooldown hasn't fully suppressed it yet.

        If the builder is in COMPLETE state (sentence not yet consumed),
        the word is queued by resetting and starting a new sentence.
        This ensures no words are lost even if Phase 7 is slow to consume.

        Args:
            word:      The recognized word string from Phase 5 (e.g. "HELLO").
            timestamp: Injection point for testability. Defaults to time.time().

        Returns:
            True  if the word was accepted into the buffer.
            False if the word was rejected (duplicate or empty).
        """
        if timestamp is None:
            timestamp = time.time()

        # --- Input sanitization ---
        if not word or not word.strip():
            logger.warning("add_word called with empty or None word — ignored.")
            return False

        clean_word = word.strip().upper()
        self._total_words_received += 1

        # --- If COMPLETE and unconsumed, auto-consume and start fresh ---
        # This prevents word loss if Phase 7 is delayed.
        if self._state == BuilderState.COMPLETE:
            logger.warning(
                "add_word('%s') called while state=COMPLETE. "
                "Previous sentence not consumed yet — auto-resetting.",
                clean_word
            )
            self._reset_buffer()

        # --- Consecutive duplicate filter ---
        if self._words and self._words[-1] == clean_word:
            self._total_duplicates_dropped += 1
            logger.debug(
                "Duplicate word dropped: '%s' (already last in buffer).",
                clean_word
            )
            return False

        # --- Accept the word ---
        self._words.append(clean_word)
        self._last_word_time = timestamp

        # Transition IDLE → BUILDING on first word
        if self._state == BuilderState.IDLE:
            self._state = BuilderState.BUILDING
            logger.info("State: IDLE -> BUILDING | first word: '%s'", clean_word)
        else:
            logger.info(
                "Word added: '%s' | buffer: %s | state: BUILDING",
                clean_word, self._words
            )

        # --- Check if max length has been reached ---
        if len(self._words) >= self.max_words:
            self._complete(trigger="max_length", timestamp=timestamp)

        return True

    def check_timeout(
        self,
        timestamp: Optional[float] = None
    ) -> bool:
        """
        Check if the pause timeout has elapsed since the last word.

        Must be called regularly from the main loop (every frame) so
        that the BUILDING → COMPLETE transition fires even when the
        user stops signing without reaching max_words.

        Does nothing if the builder is IDLE or already COMPLETE.

        Args:
            timestamp: Current time for timeout comparison. Defaults to time.time().

        Returns:
            True  if the sentence just transitioned to COMPLETE this call.
            False otherwise (not building, or timeout not yet reached).
        """
        if timestamp is None:
            timestamp = time.time()

        if self._state != BuilderState.BUILDING:
            return False

        elapsed = timestamp - self._last_word_time

        if elapsed >= self.pause_timeout:
            # Check minimum word count before completing
            if len(self._words) < self.min_words:
                logger.info(
                    "Pause detected but sentence too short "
                    "(%d words < min %d) — discarding.",
                    len(self._words), self.min_words
                )
                self._total_sentences_discarded += 1
                self._reset_buffer()
                return False

            logger.info(
                "Pause timeout reached (%.2fs >= %.2fs). "
                "Completing sentence: %s",
                elapsed, self.pause_timeout, self._words
            )
            self._complete(trigger="pause", timestamp=timestamp)
            return True

        return False

    def force_complete(
        self,
        timestamp: Optional[float] = None
    ) -> bool:
        """
        Manually force the current buffer into COMPLETE state immediately.

        Use this for:
          - "Submit" button in the UI
          - End-of-session flush
          - Testing

        Args:
            timestamp: Completion timestamp. Defaults to time.time().

        Returns:
            True  if a sentence was completed (had words and met min_words).
            False if the buffer was empty or too short.
        """
        if timestamp is None:
            timestamp = time.time()

        if self._state == BuilderState.IDLE or not self._words:
            logger.debug("force_complete called but buffer is empty — no-op.")
            return False

        if self._state == BuilderState.COMPLETE:
            logger.debug("force_complete called but already COMPLETE — no-op.")
            return False

        if len(self._words) < self.min_words:
            logger.info(
                "force_complete: sentence too short (%d < %d) — discarding.",
                len(self._words), self.min_words
            )
            self._total_sentences_discarded += 1
            self._reset_buffer()
            return False

        self._complete(trigger="forced", timestamp=timestamp)
        return True

    def consume(self) -> Optional[str]:
        """
        Retrieve the completed sentence and reset the builder to IDLE.

        This is the hand-off to Phase 7. After calling consume(), the
        builder is ready to accept a new sentence immediately.

        Returns:
            The raw sentence string (e.g. "I GO SCHOOL") if state is COMPLETE,
            or None if the sentence is not yet complete.
        """
        if self._state != BuilderState.COMPLETE:
            logger.debug(
                "consume() called but state is %s — returning None.",
                self._state.name
            )
            return None

        sentence = " ".join(self._words)
        logger.info("Sentence consumed: '%s'", sentence)

        self._reset_buffer()
        return sentence

    # ------------------------------------------------------------------
    # State inspection
    # ------------------------------------------------------------------

    @property
    def state(self) -> BuilderState:
        """Current state of the builder state machine."""
        return self._state

    @property
    def is_idle(self) -> bool:
        """True if no words have been received since last reset."""
        return self._state == BuilderState.IDLE

    @property
    def is_building(self) -> bool:
        """True if words are being collected."""
        return self._state == BuilderState.BUILDING

    @property
    def is_complete(self) -> bool:
        """True if sentence is ready to be consumed by Phase 7."""
        return self._state == BuilderState.COMPLETE

    @property
    def current_words(self) -> List[str]:
        """
        A snapshot of the current word buffer (read-only copy).
        Useful for live UI overlays showing the in-progress sentence.
        """
        return list(self._words)

    @property
    def current_sentence(self) -> str:
        """
        The current buffer joined as a string. Empty string if no words.
        Does NOT change state — safe to call at any time for display.
        """
        return " ".join(self._words)

    @property
    def word_count(self) -> int:
        """Number of words currently in the buffer."""
        return len(self._words)

    def time_since_last_word(
        self,
        timestamp: Optional[float] = None
    ) -> float:
        """
        Seconds elapsed since the last word was added.
        Returns 0.0 if the buffer is empty.

        Useful for driving a visual pause countdown in the UI.
        """
        if not self._last_word_time:
            return 0.0
        if timestamp is None:
            timestamp = time.time()
        return max(0.0, timestamp - self._last_word_time)

    def pause_progress(
        self,
        timestamp: Optional[float] = None
    ) -> float:
        """
        Fraction of the pause timeout that has elapsed [0.0, 1.0].
        Returns 0.0 if IDLE or just received a word.
        Returns 1.0 (or more) when timeout is reached.

        Useful for a progress bar / timer ring in the UI.
        """
        if self._state != BuilderState.BUILDING:
            return 0.0
        elapsed = self.time_since_last_word(timestamp)
        return min(elapsed / self.pause_timeout, 1.0)

    # ------------------------------------------------------------------
    # Session history
    # ------------------------------------------------------------------

    @property
    def history(self) -> List[SentenceRecord]:
        """
        All sentences completed in this session (read-only copy).
        Each entry is a SentenceRecord with raw_sentence, timestamps, etc.
        """
        return list(self._history)

    def last_sentence(self) -> Optional[SentenceRecord]:
        """
        Return the most recently completed SentenceRecord,
        or None if no sentence has been completed yet.
        """
        if not self._history:
            return None
        return self._history[-1]

    def update_nlp_result(self, nlp_sentence: str) -> None:
        """
        After Phase 7 returns the corrected sentence, store it back
        into the most recent history record.

        Args:
            nlp_sentence: Grammar-corrected sentence from the NLP model.
        """
        if not self._history:
            logger.warning(
                "update_nlp_result called but history is empty."
            )
            return

        self._history[-1].nlp_sentence = nlp_sentence
        logger.info(
            "NLP result stored in history: '%s' → '%s'",
            self._history[-1].raw_sentence, nlp_sentence
        )

    def full_session_text(self, use_nlp: bool = True) -> str:
        """
        Return all sentences in this session joined as a paragraph.

        Args:
            use_nlp: If True, use NLP-corrected sentences where available,
                     falling back to raw sentences where NLP hasn't run yet.
                     If False, always use raw sentences.

        Returns:
            Full session text as a single string.
        """
        parts = []
        for record in self._history:
            if use_nlp and record.nlp_sentence:
                parts.append(record.nlp_sentence)
            else:
                parts.append(record.raw_sentence)
        return " ".join(parts)

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def stats(self) -> dict:
        """
        Runtime statistics snapshot for logging and debugging.

        Returns dict with keys:
          state                    — current BuilderState name
          current_word_count       — words in buffer right now
          total_words_received     — all add_word() calls (including dupes)
          total_duplicates_dropped — consecutive duplicates filtered
          total_sentences_built    — successfully completed sentences
          total_sentences_discarded— sentences dropped (too short)
          session_sentence_count   — sentences in history
          pause_progress_pct       — current pause progress 0–100%
        """
        return {
            "state":                    self._state.name,
            "current_word_count":       self.word_count,
            "total_words_received":     self._total_words_received,
            "total_duplicates_dropped": self._total_duplicates_dropped,
            "total_sentences_built":    self._total_sentences_built,
            "total_sentences_discarded":self._total_sentences_discarded,
            "session_sentence_count":   len(self._history),
            "pause_progress_pct":       round(self.pause_progress() * 100, 1),
        }

    def reset(self) -> None:
        """
        Fully reset the builder — clears buffer and returns to IDLE.
        Does NOT clear session history.

        Use when:
          - The hand leaves the frame for an extended period
          - Starting a new conversation turn
          - After an error in Phase 7
        """
        self._reset_buffer()
        logger.info("SentenceBuilder manually reset to IDLE.")

    def clear_history(self) -> None:
        """
        Clear the session history. Use at the start of a new session.
        Does NOT reset the current buffer state.
        """
        self._history.clear()
        logger.info("Session history cleared.")

    def __repr__(self) -> str:
        return (
            f"SentenceBuilder("
            f"state={self._state.name}, "
            f"words={self._words}, "
            f"pause={self.pause_timeout}s, "
            f"max={self.max_words})"
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _complete(self, trigger: str, timestamp: float) -> None:
        """
        Transition the builder to COMPLETE state and record the sentence
        in session history.

        Args:
            trigger:   What caused completion: "pause", "max_length", "forced"
            timestamp: The completion timestamp.
        """
        sentence = " ".join(self._words)
        self._completion_trigger = trigger

        # Record in history
        record = SentenceRecord(
            raw_sentence = sentence,
            word_count   = len(self._words),
            completed_at = timestamp,
            trigger      = trigger,
        )
        self._history.append(record)
        self._total_sentences_built += 1

        self._state = BuilderState.COMPLETE

        logger.info(
            "State: BUILDING -> COMPLETE | trigger='%s' | sentence='%s' "
            "| words=%d | total_built=%d",
            trigger, sentence, len(self._words), self._total_sentences_built
        )

    def _reset_buffer(self) -> None:
        """
        Clear the word buffer and return to IDLE.
        Called by consume(), reset(), and auto-reset on COMPLETE.
        """
        self._words.clear()
        self._state            = BuilderState.IDLE
        self._last_word_time   = 0.0
        self._completion_trigger = ""
        logger.debug("Buffer cleared. State → IDLE.")