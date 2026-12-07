"""Real-time recognition over a webcam frame stream (used by the WebSocket /stream endpoint).

Each incoming frame is passed through MediaPipe once; every `stride` frames the last `window` frames are
classified. Probabilities are smoothed with an exponential moving average; below `threshold` the
recognizer reports "no gesture". A word is emitted once and is not repeated until the prediction
changes or a "no gesture" gap of at least `reset_gap` steps occurs.
"""

import time
from collections import deque

import numpy as np

from rsl.data.landmarks.hands import assign_hand_slots
from rsl.data.landmarks.mediapipe_extractor import HandLandmarkExtractor
from rsl.data.video import letterbox
from rsl.inference.predictor import MODES, Mode, SignPredictor


class StreamRecognizer:
    def __init__(
        self,
        predictor: SignPredictor,
        mode: Mode = "fast",
        window: int = 64,
        min_frames: int = 16,
        stride: int = 8,
        threshold: float = 0.5,
        ema: float = 0.5,
        reset_gap: int = 2,
        min_hand_frames: float = 0.2,
        top_k: int = 5,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode == "accurate" and not predictor.has_rgb:
            mode = "fast"
        self.predictor = predictor
        self.mode = mode
        self.window = window
        self.min_frames = min_frames
        self.stride = stride
        self.threshold = threshold
        self.ema = ema
        self.reset_gap = reset_gap
        self.min_hand_frames = min_hand_frames
        self.top_k = top_k
        self.extractor = HandLandmarkExtractor(predictor.hand_landmarker_path, video_mode=True)
        rgb_pre = predictor.rgb_cfg["preprocess"] if predictor.rgb_cfg else {}
        self.rgb_size = rgb_pre.get("size", 224)
        self.rgb_pad = rgb_pre.get("pad_value", 114)
        self.reset()

    def reset(self) -> None:
        self.hands: deque[list[np.ndarray]] = deque(maxlen=self.window)
        self.frames: deque[np.ndarray] = deque(maxlen=self.window)
        self.frame_size: tuple[int, int] | None = None
        self.smoothed: np.ndarray | None = None
        self.last_word: str | None = None
        self.no_gesture_steps = 0
        self.frame_count = 0
        self.extractor.reset()

    def push(self, frame_rgb: np.ndarray, timestamp_ms: int | None = None) -> dict | None:
        """Add one RGB frame; returns a recognition state every `stride` frames, otherwise None."""
        h, w = frame_rgb.shape[:2]
        self.frame_size = (w, h)
        self.hands.append(self.extractor.detect(frame_rgb, timestamp_ms))
        if self.mode == "accurate":
            self.frames.append(letterbox(frame_rgb, self.rgb_size, self.rgb_pad))
        self.frame_count += 1
        if self.frame_count % self.stride != 0 or len(self.hands) < self.min_frames:
            return None
        return self._step()

    def _step(self) -> dict:
        start = time.perf_counter()
        hand_frames = sum(1 for h in self.hands if h) / len(self.hands)
        if hand_frames < self.min_hand_frames:
            self.smoothed = None
            return self._state(None, start)
        points, mask = assign_hand_slots(list(self.hands))
        probs = self.predictor.skeleton_probs(points, mask, self.frame_size)
        if self.mode == "accurate":
            probs = self.predictor.combine(probs, self.predictor.rgb_probs(np.stack(self.frames)))
        self.smoothed = probs if self.smoothed is None else self.ema * self.smoothed + (1 - self.ema) * probs
        return self._state(self.smoothed, start)

    def _state(self, probs: np.ndarray | None, start: float) -> dict:
        latency = round((time.perf_counter() - start) * 1000, 1)
        if probs is None or float(probs.max()) < self.threshold:
            self.no_gesture_steps += 1
            if self.no_gesture_steps >= self.reset_gap:
                self.last_word = None
            top = self.predictor.top(probs, self.top_k) if probs is not None else []
            return {
                "status": "no_gesture",
                "word": None,
                "new_word": False,
                "top_k": top,
                "latency_ms": latency,
            }
        self.no_gesture_steps = 0
        top = self.predictor.top(probs, self.top_k)
        word = top[0]["word"]
        new_word = word != self.last_word
        self.last_word = word
        return {
            "status": "gesture",
            "word": word,
            "prob": top[0]["prob"],
            "new_word": new_word,
            "top_k": top,
            "latency_ms": latency,
        }

    def close(self) -> None:
        self.extractor.close()
