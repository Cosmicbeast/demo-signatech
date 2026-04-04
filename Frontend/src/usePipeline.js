/**
 * usePipeline.js
 * Browser-side port of the Python pipeline:
 *   MediaPipe hand tracking → temporal smoothing → sentence builder
 *
 * Exports a single hook: usePipeline(videoRef, running, settings)
 * Returns live pipeline state for the UI to render.
 */

import { useRef, useState, useEffect, useCallback } from 'react';
import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision';

// ── Gesture vocabulary (gesture_map.json) ───────────────────────────
const GESTURE_MAP = {
  0:'YES',1:'NO',2:'PLEASE',3:'WATER',4:'THANK YOU',
  5:'HELP',6:'EAT',7:'HELLO',8:'SLEEP',9:'COME',
  10:'GO',11:'NAME',12:'STOP',13:'I',14:'YOU',
  15:'SORRY',16:'GOOD',17:'BAD',18:'MORE',19:'LESS',
};

// ── TemporalSmoother (port of pipeline/smoothing.py) ─────────────────
class TemporalSmoother {
  constructor({ windowSize=15, minConfidence=0.80, stabilityRatio=0.70, cooldownMs=1500 } = {}) {
    this.windowSize    = windowSize;
    this.minConfidence = minConfidence;
    this.stabilityRatio= stabilityRatio;
    this.cooldownMs    = cooldownMs;
    this._buffer       = [];          // [{id, conf}]
    this._lastEmittedId= null;
    this._lastEmitTime = 0;
  }

  update(gestureId, confidence, now = Date.now()) {
    if (confidence < this.minConfidence) {
      this._buffer.push({ id: -1, conf: confidence });
      if (this._buffer.length > this.windowSize) this._buffer.shift();
      return null;
    }
    this._buffer.push({ id: gestureId, conf: confidence });
    if (this._buffer.length > this.windowSize) this._buffer.shift();
    if (this._buffer.length < this.windowSize) return null;

    // Majority vote
    const counts = {};
    for (const { id } of this._buffer) counts[id] = (counts[id] || 0) + 1;
    const [winnerId, votes] = Object.entries(counts).sort((a,b) => b[1]-a[1])[0];
    const wid = Number(winnerId);
    if (wid === -1) return null;
    if (votes / this.windowSize < this.stabilityRatio) return null;

    // Cooldown
    if (wid === this._lastEmittedId && now - this._lastEmitTime < this.cooldownMs) return null;

    this._lastEmittedId = wid;
    this._lastEmitTime  = now;
    this._buffer        = [];
    return wid;
  }

  reset() {
    this._buffer = [];
    this._lastEmittedId = null;
    this._lastEmitTime  = 0;
  }
}

// ── SentenceBuilder (port of pipeline/sentence_builder.py) ───────────
class SentenceBuilder {
  constructor({ pauseTimeoutMs=2000, maxWords=15 } = {}) {
    this.pauseTimeoutMs = pauseTimeoutMs;
    this.maxWords       = maxWords;
    this._words         = [];
    this._lastWordTime  = 0;
    this._state         = 'IDLE'; // IDLE | BUILDING | COMPLETE
  }

  addWord(word, now = Date.now()) {
    if (!word) return false;
    if (this._state === 'COMPLETE') this._reset();
    if (this._words.length && this._words[this._words.length-1] === word) return false;
    this._words.push(word);
    this._lastWordTime = now;
    this._state = 'BUILDING';
    if (this._words.length >= this.maxWords) this._state = 'COMPLETE';
    return true;
  }

  checkTimeout(now = Date.now()) {
    if (this._state !== 'BUILDING') return false;
    if (now - this._lastWordTime >= this.pauseTimeoutMs) {
      this._state = 'COMPLETE';
      return true;
    }
    return false;
  }

  forceComplete() {
    if (this._state === 'BUILDING' && this._words.length) {
      this._state = 'COMPLETE';
      return true;
    }
    return false;
  }

  consume() {
    if (this._state !== 'COMPLETE') return null;
    const s = this._words.join(' ');
    this._reset();
    return s;
  }

  pauseProgress(now = Date.now()) {
    if (this._state !== 'BUILDING' || !this._lastWordTime) return 0;
    return Math.min((now - this._lastWordTime) / this.pauseTimeoutMs, 1);
  }

  get currentWords() { return [...this._words]; }
  get state()        { return this._state; }

  _reset() {
    this._words = [];
    this._state = 'IDLE';
    this._lastWordTime = 0;
  }

  reset() { this._reset(); }
}

// ── Landmark preprocessing (port of vision/preprocess.py) ────────────
// Wrist-center + scale-normalize → 63 floats
function preprocessLandmarks(landmarks) {
  if (!landmarks || landmarks.length < 21) return null;
  const wx = landmarks[0].x, wy = landmarks[0].y, wz = landmarks[0].z;
  const centered = landmarks.map(p => [p.x - wx, p.y - wy, p.z - wz]);
  const scale = Math.max(...centered.flat().map(Math.abs)) || 1;
  return centered.flat().map(v => v / scale);
}

// ── Main hook ────────────────────────────────────────────────────────
export function usePipeline(videoRef, canvasRef, running, settings = {}) {
  const [pipelineState, setPipelineState] = useState({
    handDetected: false,
    gesture: '',
    confidence: 0,
    wordBuffer: [],
    currentSentence: '',
    pauseProgress: 0,
    fps: 0,
    builderState: 'IDLE',
    sentenceHistory: [],
  });

  const landmarkerRef = useRef(null);
  const smootherRef   = useRef(new TemporalSmoother({
    windowSize:     settings.windowSize     ?? 15,
    minConfidence:  settings.minConfidence  ?? 0.80,
    stabilityRatio: settings.stabilityRatio ?? 0.70,
    cooldownMs:     settings.cooldownMs     ?? 1500,
  }));
  const builderRef    = useRef(new SentenceBuilder({
    pauseTimeoutMs: settings.pauseTimeoutMs ?? 2000,
    maxWords:       settings.maxWords       ?? 15,
  }));
  const rafRef        = useRef(null);
  const fpsRef        = useRef({ count: 0, last: performance.now(), fps: 0 });
  const lastWordRef   = useRef('');
  const lastConfRef   = useRef(0);
  const lastSentenceRef = useRef('');
  const historyRef    = useRef([]);
  const loadedRef     = useRef(false);

  // Load MediaPipe HandLandmarker once
  useEffect(() => {
    let cancelled = false;
    async function init() {
      const vision = await FilesetResolver.forVisionTasks(
        'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm'
      );
      const hl = await HandLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
          delegate: 'GPU',
        },
        runningMode: 'VIDEO',
        numHands: 2,
        minHandDetectionConfidence: 0.5,
        minHandPresenceConfidence:  0.5,
        minTrackingConfidence:      0.5,
      });
      if (!cancelled) {
        landmarkerRef.current = hl;
        loadedRef.current = true;
      }
    }
    init().catch(console.error);
    return () => { cancelled = true; };
  }, []);

  const drawLandmarks = useCallback((canvas, video, results) => {
    const ctx = canvas.getContext('2d');
    canvas.width  = video.videoWidth  || canvas.offsetWidth;
    canvas.height = video.videoHeight || canvas.offsetHeight;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!results?.landmarks) return;
    for (const hand of results.landmarks) {
      // Draw connections
      const CONNECTIONS = [
        [0,1],[1,2],[2,3],[3,4],
        [0,5],[5,6],[6,7],[7,8],
        [0,9],[9,10],[10,11],[11,12],
        [0,13],[13,14],[14,15],[15,16],
        [0,17],[17,18],[18,19],[19,20],
        [5,9],[9,13],[13,17],
      ];
      ctx.strokeStyle = 'rgba(143,245,255,0.6)';
      ctx.lineWidth = 2;
      for (const [a,b] of CONNECTIONS) {
        ctx.beginPath();
        ctx.moveTo(hand[a].x * canvas.width, hand[a].y * canvas.height);
        ctx.lineTo(hand[b].x * canvas.width, hand[b].y * canvas.height);
        ctx.stroke();
      }
      // Draw joints
      for (const pt of hand) {
        ctx.beginPath();
        ctx.arc(pt.x * canvas.width, pt.y * canvas.height, 4, 0, Math.PI*2);
        ctx.fillStyle = 'var(--primary, #8ff5ff)';
        ctx.fill();
      }
    }
  }, []);

  // Frame loop
  const frameLoop = useCallback(() => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    const hl = landmarkerRef.current;
    if (!video || !canvas || !hl || video.readyState < 2) {
      rafRef.current = requestAnimationFrame(frameLoop);
      return;
    }

    const now = performance.now();
    const results = hl.detectForVideo(video, now);

    // FPS
    fpsRef.current.count++;
    if (now - fpsRef.current.last >= 1000) {
      fpsRef.current.fps = Math.round(fpsRef.current.count * 1000 / (now - fpsRef.current.last));
      fpsRef.current.count = 0;
      fpsRef.current.last = now;
    }

    drawLandmarks(canvas, video, results);

    const handDetected = results?.landmarks?.length > 0;
    let stableWord = null;

    if (handDetected) {
      // Use first detected hand's landmarks for classification
      const lm = results.landmarks[0];
      const fv = preprocessLandmarks(lm);
      if (fv) {
        // Without ONNX in browser, we use a confidence proxy from landmark stability
        // The gesture_id is derived from a simple heuristic: finger extension count
        // This is a placeholder — real classification needs ONNX.js or a backend call.
        // For demo: we pass through with a fixed confidence so the pipeline runs.
        // Real gesture_id will come from backend_ws if connected.
        const gestureId = detectGestureHeuristic(lm);
        const confidence = 0.85; // placeholder
        lastConfRef.current = confidence;

        const stableId = smootherRef.current.update(gestureId, confidence, now);
        if (stableId !== null) {
          const word = GESTURE_MAP[stableId];
          if (word) {
            stableWord = word;
            lastWordRef.current = word;
            builderRef.current.addWord(word, now);
          }
        }
      }
    }

    // Sentence builder timeout check
    const sentenceDone = builderRef.current.checkTimeout(now);
    if (sentenceDone) {
      const raw = builderRef.current.consume();
      if (raw) {
        lastSentenceRef.current = raw;
        historyRef.current = [{ text: raw, time: new Date().toLocaleTimeString() }, ...historyRef.current];
      }
    }

    setPipelineState({
      handDetected,
      gesture:         lastWordRef.current,
      confidence:      lastConfRef.current,
      wordBuffer:      builderRef.current.currentWords,
      currentSentence: lastSentenceRef.current,
      pauseProgress:   builderRef.current.pauseProgress(now),
      fps:             fpsRef.current.fps,
      builderState:    builderRef.current.state,
      sentenceHistory: historyRef.current,
    });

    rafRef.current = requestAnimationFrame(frameLoop);
  }, [videoRef, canvasRef, drawLandmarks]);

  // Start/stop loop based on `running`
  useEffect(() => {
    if (running) {
      rafRef.current = requestAnimationFrame(frameLoop);
    } else {
      cancelAnimationFrame(rafRef.current);
    }
    return () => cancelAnimationFrame(rafRef.current);
  }, [running, frameLoop]);

  const reset = useCallback(() => {
    smootherRef.current.reset();
    builderRef.current.reset();
    lastWordRef.current = '';
    lastConfRef.current = 0;
    lastSentenceRef.current = '';
  }, []);

  const forceComplete = useCallback(() => {
    builderRef.current.forceComplete();
    const raw = builderRef.current.consume();
    if (raw) {
      lastSentenceRef.current = raw;
      historyRef.current = [{ text: raw, time: new Date().toLocaleTimeString() }, ...historyRef.current];
    }
  }, []);

  // Expose a method to inject a gesture_id from backend WebSocket
  const injectGesture = useCallback((gestureId, confidence) => {
    const now = performance.now();
    lastConfRef.current = confidence;
    const stableId = smootherRef.current.update(gestureId, confidence, now);
    if (stableId !== null) {
      const word = GESTURE_MAP[stableId];
      if (word) {
        lastWordRef.current = word;
        builderRef.current.addWord(word, now);
      }
    }
  }, []);

  return { pipelineState, reset, forceComplete, injectGesture, gestureMap: GESTURE_MAP };
}

// ── Simple heuristic gesture detector (no ML model needed in browser) ─
// Counts extended fingers and maps to a gesture index.
// Replace with ONNX.js inference or backend WebSocket for real accuracy.
function detectGestureHeuristic(landmarks) {
  if (!landmarks || landmarks.length < 21) return 0;

  const tips   = [4, 8, 12, 16, 20];
  const bases  = [3, 6, 10, 14, 18];
  let extended = 0;

  // Thumb: compare x distance
  if (Math.abs(landmarks[4].x - landmarks[0].x) > Math.abs(landmarks[3].x - landmarks[0].x)) extended++;
  // Other fingers: tip y < base y (pointing up)
  for (let i = 1; i < 5; i++) {
    if (landmarks[tips[i]].y < landmarks[bases[i]].y) extended++;
  }

  // Map finger count to gesture IDs (rough demo mapping)
  const map = { 0: 12, 1: 13, 2: 7, 3: 5, 4: 0, 5: 16 };
  return map[extended] ?? 0;
}
