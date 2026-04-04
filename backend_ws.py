"""
backend_ws.py
--------------
SignaTech WebSocket Backend Server

Runs the full gesture detection pipeline and broadcasts live data
to the React frontend over WebSocket on ws://localhost:8765

Messages sent to frontend (JSON):
  { type: "state",
    gesture: str, confidence: float, word_buffer: [str],
    sentence: str, fps: float, hand_ok: bool,
    builder_state: str, pause_pct: float }

  { type: "sentence", text: str, time: str }

Messages received from frontend:
  { action: "start" }   — begin detection
  { action: "stop"  }   — pause detection
  { action: "reset" }   — reset builder + smoother

Run:
    python backend_ws.py
Then start the React frontend:
    cd Frontend && npm run dev
"""

import asyncio
import json
import logging
import sys
import time
import threading
from datetime import datetime

import cv2

from vision.mediapipe_tracker import VisionCapture
from vision.preprocess import preprocess
from gesture_model.inference import GestureModel
from gesture_model.csv_classifier import CSVClassifier, build_feature_vector
from pipeline.smoothing import TemporalSmoother
from pipeline.command_mapper import CommandMapper
from pipeline.sentence_builder import SentenceBuilder

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
logging.getLogger("mediapipe").setLevel(logging.WARNING)
logging.getLogger("websockets").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)

logger = logging.getLogger("backend_ws")

WS_HOST = "localhost"
WS_PORT = 8766


# ---------------------------------------------------------------------------
# Shared pipeline state (written by pipeline thread, read by WS coroutines)
# ---------------------------------------------------------------------------

class PipelineState:
    def __init__(self):
        self.running      = False   # detection active
        self.gesture      = ""
        self.confidence   = 0.0
        self.word_buffer  = []
        self.sentence     = ""
        self.fps          = 0.0
        self.hand_ok      = False
        self.builder_state = "IDLE"
        self.pause_pct    = 0.0
        self.sentence_history = []  # list of {text, time}
        self.lock         = threading.Lock()
        # Commands from frontend -> pipeline thread
        self.cmd_queue    = []

    def snapshot(self):
        with self.lock:
            return {
                "type":          "state",
                "gesture":       self.gesture,
                "confidence":    round(self.confidence, 3),
                "word_buffer":   list(self.word_buffer),
                "sentence":      self.sentence,
                "fps":           round(self.fps, 1),
                "hand_ok":       self.hand_ok,
                "builder_state": self.builder_state,
                "pause_pct":     round(self.pause_pct, 3),
            }

    def push_cmd(self, cmd):
        with self.lock:
            self.cmd_queue.append(cmd)

    def pop_cmds(self):
        with self.lock:
            cmds = list(self.cmd_queue)
            self.cmd_queue.clear()
            return cmds


state = PipelineState()
# All connected WebSocket clients
clients: set = set()


# ---------------------------------------------------------------------------
# Pipeline thread — runs gesture detection, updates PipelineState
# ---------------------------------------------------------------------------

def pipeline_thread():
    logger.info("Pipeline thread starting...")

    # Load model
    model = GestureModel()
    csv_clf = None
    use_csv = False

    try:
        model.load("gesture_model/isl_gesture_model.onnx")
        logger.info("ONNX model loaded | classes=%d", model.num_classes)
    except FileNotFoundError:
        model = None
        try:
            csv_clf = CSVClassifier("csv")
            csv_clf.load()
            use_csv = True
            logger.info("CSV classifier ready | classes=%d", csv_clf.num_classes)
        except Exception as e:
            logger.warning("No model available: %s", e)

    # Load vocabulary
    mapper = CommandMapper("gesture_map.json")
    mapper.load()
    if use_csv and csv_clf:
        for gid, label in enumerate(csv_clf.labels):
            if not mapper.contains_word(label):
                csv_id = 1000 + gid
                mapper._id_to_word[csv_id] = label.upper()
                mapper._word_to_id[label.upper()] = csv_id

    smoother = TemporalSmoother(
        window_size=15, min_confidence=0.80,
        stability_ratio=0.70, cooldown_seconds=1.5,
    )
    builder = SentenceBuilder(pause_timeout=2.0, max_words=15, min_words=1)

    logger.info("Pipeline ready (no camera - waiting for frontend landmarks)")

    fps_counter = 0
    fps_timer   = time.time()
    last_word   = ""
    last_conf   = 0.0
    last_sentence = ""
    current_landmarks = None

    try:
        while True:
            now = time.time()
            fps_counter += 1
            if now - fps_timer >= 1.0:
                with state.lock:
                    state.fps = fps_counter / (now - fps_timer)
                fps_counter = 0
                fps_timer   = now

            # Process commands from frontend
            for cmd in state.pop_cmds():
                if cmd == "start":
                    with state.lock:
                        state.running = True
                    logger.info("Detection STARTED by frontend")
                elif cmd == "stop":
                    with state.lock:
                        state.running = False
                    logger.info("Detection STOPPED by frontend")
                elif cmd == "reset":
                    builder.reset()
                    smoother.reset()
                    last_word = ""
                    last_sentence = ""
                    with state.lock:
                        state.gesture = ""
                        state.word_buffer = []
                        state.sentence = ""
                    logger.info("Pipeline RESET by frontend")
                elif isinstance(cmd, dict) and 'landmarks' in cmd:
                    current_landmarks = cmd['landmarks']

            hand_detected = current_landmarks is not None
            stable_word   = None

            # Only run inference when frontend says "start" and has landmarks
            if state.running and current_landmarks:
                if use_csv and csv_clf:
                    # CSV classifier expects 126 floats (left + right hand)
                    # For now, use single hand twice as placeholder
                    fv = [coord for pt in current_landmarks for coord in [pt['x'], pt['y'], pt['z']]] * 2
                    fv = fv[:126]  # Truncate to 126
                    try:
                        raw_id, confidence = csv_clf.predict(fv)
                        last_conf = confidence
                        label = csv_clf.label_for(raw_id)
                        if label:
                            csv_mapper_id = mapper._word_to_id.get(label.upper())
                            if csv_mapper_id is not None:
                                stable_id = smoother.update(csv_mapper_id, confidence, now)
                                if stable_id is not None:
                                    word = mapper.get_word(stable_id)
                                    if word:
                                        stable_word = word
                                        last_word   = word
                    except Exception as e:
                        logger.error("CSV inference error: %s", e)

                elif model is not None:
                    # Preprocess landmarks for ONNX model
                    from vision.preprocess import preprocess
                    # Convert dict landmarks to tuple format
                    lm_tuples = [(pt['x'], pt['y'], pt['z']) for pt in current_landmarks]
                    fv = preprocess(lm_tuples)
                    if fv is not None:
                        try:
                            gesture_id, confidence = model.predict(fv)
                            last_conf = confidence
                            stable_id = smoother.update(gesture_id, confidence, now)
                            if stable_id is not None:
                                word = mapper.get_word(stable_id)
                                if word:
                                    stable_word = word
                                    last_word   = word
                        except Exception as e:
                            logger.error("Inference error: %s", e)

            if stable_word:
                builder.add_word(stable_word, timestamp=now)

            sentence_done = builder.check_timeout(timestamp=now)
            new_sentence_event = None
            if sentence_done:
                raw = builder.consume()
                if raw:
                    last_sentence = raw
                    t = datetime.now().strftime("%H:%M:%S")
                    entry = {"text": raw, "time": t}
                    with state.lock:
                        state.sentence_history.append(entry)
                    new_sentence_event = entry
                    logger.info("Sentence: '%s'", raw)

            # Update shared state
            with state.lock:
                state.gesture       = last_word if state.running else ""
                state.confidence    = last_conf if state.running else 0.0
                state.word_buffer   = builder.current_words
                state.sentence      = last_sentence
                state.hand_ok       = hand_detected
                state.builder_state = builder.state.name
                state.pause_pct     = builder.pause_progress(now)

            # Broadcast to all WS clients
            snap = state.snapshot()
            _broadcast_nowait(snap)
            if new_sentence_event:
                _broadcast_nowait({"type": "sentence", **new_sentence_event})

            # Small sleep to avoid busy loop
            time.sleep(0.01)

    finally:
        logger.info("Pipeline thread stopped.")


# ---------------------------------------------------------------------------
# Async broadcast helper (called from pipeline thread into asyncio loop)
# ---------------------------------------------------------------------------

_loop: asyncio.AbstractEventLoop = None


def _broadcast_nowait(msg: dict):
    """Thread-safe fire-and-forget broadcast to all WS clients."""
    if _loop is None or not clients:
        return
    data = json.dumps(msg)
    asyncio.run_coroutine_threadsafe(_broadcast(data), _loop)


async def _broadcast(data: str):
    dead = set()
    for ws in list(clients):
        try:
            await ws.send(data)
        except Exception:
            dead.add(ws)
    clients.difference_update(dead)


# ---------------------------------------------------------------------------
# WebSocket handler
# ---------------------------------------------------------------------------

async def ws_handler(websocket):
    clients.add(websocket)
    remote = websocket.remote_address
    logger.info("Client connected: %s", remote)

    # Send current history on connect
    with state.lock:
        history = list(state.sentence_history)
    await websocket.send(json.dumps({"type": "history", "items": history}))

    try:
        async for raw in websocket:
            try:
                msg = json.loads(raw)
                action = msg.get("action", "")
                if action in ("start", "stop", "reset"):
                    state.push_cmd(action)
                    logger.info("Command from frontend: %s", action)
                elif action == "landmarks":
                    # Receive landmarks from frontend
                    state.push_cmd(msg)
            except json.JSONDecodeError:
                pass
    except Exception:
        pass
    finally:
        clients.discard(websocket)
        logger.info("Client disconnected: %s", remote)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main():
    global _loop
    _loop = asyncio.get_running_loop()

    # Start pipeline in background thread
    t = threading.Thread(target=pipeline_thread, daemon=True)
    t.start()

    import websockets
    logger.info("WebSocket server starting on ws://%s:%d", WS_HOST, WS_PORT)
    async with websockets.serve(ws_handler, WS_HOST, WS_PORT):
        logger.info("Ready. Open the React frontend and click Start Detection.")
        await asyncio.Future()  # run forever


if __name__ == "__main__":
    asyncio.run(main())
