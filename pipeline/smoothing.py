"""
pipeline/smoothing.py
----------------------
Phase 4 — Temporal Smoothing

Problem this solves:
    Raw per-frame predictions from Phase 3 are noisy. Even for a held
    gesture, the model may flicker between several classes due to motion
    blur, lighting changes, or partial occlusion. Passing every raw
    prediction to the sentence builder would produce garbage.

Solution — five-layer filtering:
    1. Sliding window buffer  — fixed-size deque of recent predictions
    2. Minimum confidence gate — discard low-confidence frames before voting
    3. Majority voting        — the class with the most votes in the window wins
    4. Stability ratio check  — winner must occupy >= stability_ratio of window
    5. Cooldown / hold        — once emitted, the same gesture is suppressed
                                for `cooldown_seconds` to prevent repeat firing

Only when all five conditions are met does update() return a gesture_id.
Otherwise it returns None, and the pipeline moves to the next frame.

Input  (from Phase 3):   gesture_id: int, confidence: float, timestamp: float
Output (to Phase 5):     stable_gesture_id: int  OR  None
"""

import time
import logging
from collections import deque, Counter
from typing import Optional, Deque, Tuple

logger = logging.getLogger(__name__)


class TemporalSmoother:
    """
    Sliding-window temporal smoother with majority vote and cooldown.

    All tunable parameters are exposed in __init__ so they can be
    adjusted from config.py without touching this file.

    Typical usage (called once per frame inside the main loop):

        smoother = TemporalSmoother()

        gesture_id, confidence = model.predict(feature_vector)
        timestamp = time.time()

        stable_id = smoother.update(gesture_id, confidence, timestamp)

        if stable_id is not None:
            word = gesture_map[stable_id]
            sentence_builder.add_word(word)
    """

    def __init__(
        self,
        window_size: int = 15,
        min_confidence: float = 0.80,
        stability_ratio: float = 0.70,
        cooldown_seconds: float = 1.5,
    ):
        """
        Args:
            window_size:
                Number of recent frames to keep in the buffer.
                Larger = more stable but more latency.
                Recommended: 10–20 for ~30fps webcams.

            min_confidence:
                Per-frame confidence threshold. Frames below this are
                discarded before voting. Prevents ambiguous frames from
                polluting the vote.
                Recommended: 0.75–0.90.

            stability_ratio:
                Fraction of the window the majority class must occupy
                before a gesture is considered stable.
                0.70 = 70% agreement required.
                Recommended: 0.65–0.80.

            cooldown_seconds:
                After emitting a stable gesture, suppress that same
                gesture for this many seconds to prevent repeat firing
                while the hand is still held.
                Recommended: 1.0–2.0 seconds.
        """
        self.window_size = window_size
        self.min_confidence = min_confidence
        self.stability_ratio = stability_ratio
        self.cooldown_seconds = cooldown_seconds

        # The sliding window: stores (gesture_id, confidence) tuples
        # maxlen enforces automatic eviction of oldest frames
        self._buffer: Deque[Tuple[int, float]] = deque(maxlen=window_size)

        # Cooldown state: (last_emitted_gesture_id, emit_timestamp)
        self._last_emitted_id: Optional[int] = None
        self._last_emit_time: float = 0.0

        # Statistics for diagnostics / logging
        self._total_frames: int = 0
        self._discarded_low_conf: int = 0
        self._total_emissions: int = 0
        self._suppressed_cooldown: int = 0

        logger.info(
            "TemporalSmoother initialized | window=%d | min_conf=%.2f | "
            "stability=%.0f%% | cooldown=%.1fs",
            window_size, min_confidence,
            stability_ratio * 100, cooldown_seconds
        )

    # ------------------------------------------------------------------
    # Main update — called once per frame
    # ------------------------------------------------------------------

    def update(
        self,
        gesture_id: int,
        confidence: float,
        timestamp: Optional[float] = None,
    ) -> Optional[int]:
        """
        Feed one frame's prediction into the smoother.

        This is the only method the pipeline needs to call. Everything
        else is internal.

        Args:
            gesture_id:  Predicted class index from Phase 3 (e.g. 7 = HELLO).
            confidence:  Softmax confidence from Phase 3 [0.0, 1.0].
            timestamp:   Current time as float (default: time.time()).
                         Injected for testability — tests pass fake timestamps.

        Returns:
            The stable gesture_id (int) if all five conditions are met,
            or None if the gesture is not yet stable / in cooldown.
        """
        if timestamp is None:
            timestamp = time.time()

        self._total_frames += 1

        # --- Layer 1: Confidence gate ---
        # Discard frames the model is not sure about before they enter
        # the buffer and corrupt the vote.
        if confidence < self.min_confidence:
            self._discarded_low_conf += 1
            logger.debug(
                "Frame discarded: confidence %.3f < threshold %.3f",
                confidence, self.min_confidence
            )
            # Still push the frame so the window doesn't stall,
            # but mark it with a sentinel gesture_id of -1 so it
            # cannot win the majority vote.
            self._buffer.append((-1, confidence))
            return None

        # --- Layer 2: Add to sliding window ---
        self._buffer.append((gesture_id, confidence))
        logger.debug(
            "Buffer updated: gesture_id=%d | conf=%.3f | buffer_size=%d",
            gesture_id, confidence, len(self._buffer)
        )

        # --- Layer 3: Wait for buffer to fill ---
        # Don't vote until we have a full window of observations.
        # Partial windows cause false positives at startup.
        if len(self._buffer) < self.window_size:
            logger.debug(
                "Buffer warming up: %d / %d frames",
                len(self._buffer), self.window_size
            )
            return None

        # --- Layer 4: Majority vote ---
        winner_id, vote_count = self._majority_vote()

        # Sentinel -1 (low-confidence discard) can never win
        if winner_id == -1:
            return None

        # --- Layer 5: Stability ratio check ---
        ratio = vote_count / self.window_size
        if ratio < self.stability_ratio:
            logger.debug(
                "Stability check failed: '%d' has %.1f%% (need %.1f%%)",
                winner_id, ratio * 100, self.stability_ratio * 100
            )
            return None

        # --- Layer 6: Cooldown gate ---
        # If the winner is the same gesture we just emitted, and we're
        # still within the cooldown window, suppress it.
        if self._in_cooldown(winner_id, timestamp):
            self._suppressed_cooldown += 1
            logger.debug(
                "Gesture %d suppressed (cooldown active, %.2fs remaining).",
                winner_id,
                self.cooldown_seconds - (timestamp - self._last_emit_time)
            )
            return None

        # ✅ All conditions met — emit the stable gesture
        self._emit(winner_id, timestamp)
        return winner_id

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _majority_vote(self) -> Tuple[int, int]:
        """
        Count votes in the current buffer and return the winner.

        Only gesture_ids (not confidence values) participate in voting.
        Sentinel value -1 (low-confidence frames) can appear but will
        lose to any real gesture class that has enough votes.

        Returns:
            Tuple of (winning_gesture_id, vote_count).
        """
        # Extract only the gesture IDs from the buffer
        ids = [gid for gid, _ in self._buffer]
        counts = Counter(ids)

        # most_common(1) returns [(id, count)] — always non-empty
        winner_id, vote_count = counts.most_common(1)[0]

        logger.debug(
            "Vote result: winner=%d | votes=%d/%d | counts=%s",
            winner_id, vote_count, self.window_size, dict(counts)
        )

        return winner_id, vote_count

    def _in_cooldown(self, gesture_id: int, timestamp: float) -> bool:
        """
        Check whether the given gesture is currently in its cooldown period.

        A gesture enters cooldown the moment it is emitted and stays
        suppressed until cooldown_seconds have elapsed.

        Args:
            gesture_id: The gesture we're about to emit.
            timestamp:  Current time.

        Returns:
            True if the gesture should be suppressed, False if it's safe to emit.
        """
        if self._last_emitted_id != gesture_id:
            # Different gesture — never in cooldown regardless of time
            return False

        elapsed = timestamp - self._last_emit_time
        return elapsed < self.cooldown_seconds

    def _emit(self, gesture_id: int, timestamp: float) -> None:
        """
        Record an emission and reset the buffer so we don't fire the
        same gesture again immediately on the next frame.

        Resetting the buffer after emission is important: without it,
        the window still contains the winning frames and would immediately
        re-emit on the very next call to update().
        """
        self._last_emitted_id = gesture_id
        self._last_emit_time = timestamp
        self._total_emissions += 1

        # Clear the buffer so the next gesture starts fresh
        self._buffer.clear()

        logger.info(
            "Stable gesture emitted: gesture_id=%d | total_emissions=%d",
            gesture_id, self._total_emissions
        )

    # ------------------------------------------------------------------
    # State inspection
    # ------------------------------------------------------------------

    def is_in_cooldown(self, gesture_id: int) -> bool:
        """
        Public wrapper: check if a gesture is currently in cooldown.
        Useful for UI overlays that want to show a cooldown indicator.
        """
        return self._in_cooldown(gesture_id, time.time())

    def current_vote_state(self) -> Optional[Tuple[int, float]]:
        """
        Return the current leader in the vote and its stability ratio
        without emitting anything. Useful for live UI debug overlays.

        Returns:
            (leading_gesture_id, stability_ratio) or None if buffer is empty.
        """
        if not self._buffer:
            return None

        ids = [gid for gid, _ in self._buffer]
        counts = Counter(ids)
        winner_id, vote_count = counts.most_common(1)[0]
        ratio = vote_count / self.window_size

        return winner_id, ratio

    def buffer_fill(self) -> float:
        """
        How full the window is as a fraction [0.0, 1.0].
        Useful for showing a "warming up" progress bar in the UI.
        """
        return len(self._buffer) / self.window_size

    def reset(self) -> None:
        """
        Fully reset the smoother state.
        Call this when the camera loses the hand for an extended period,
        or when transitioning between pipeline runs.
        """
        self._buffer.clear()
        self._last_emitted_id = None
        self._last_emit_time = 0.0
        logger.info("TemporalSmoother reset.")

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def stats(self) -> dict:
        """
        Return a snapshot of runtime statistics for logging and debugging.

        Returns:
            Dict with keys:
              total_frames         — total calls to update()
              discarded_low_conf   — frames dropped by confidence gate
              total_emissions      — successful gesture emissions
              suppressed_cooldown  — emissions blocked by cooldown
              buffer_fill_pct      — current buffer fill percentage
              last_emitted_id      — last successfully emitted gesture
        """
        return {
            "total_frames": self._total_frames,
            "discarded_low_conf": self._discarded_low_conf,
            "total_emissions": self._total_emissions,
            "suppressed_cooldown": self._suppressed_cooldown,
            "buffer_fill_pct": round(self.buffer_fill() * 100, 1),
            "last_emitted_id": self._last_emitted_id,
        }

    def __repr__(self) -> str:
        return (
            f"TemporalSmoother("
            f"window={self.window_size}, "
            f"min_conf={self.min_confidence}, "
            f"stability={self.stability_ratio}, "
            f"cooldown={self.cooldown_seconds}s, "
            f"buffer={len(self._buffer)}/{self.window_size})"
        )