"""MediaPipe Hand Landmarker wrapper used both for offline extraction and for the online service."""

import urllib.request
from collections.abc import Iterable
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from rsl.data.landmarks.hands import NUM_HANDS, assign_hand_slots

HAND_LANDMARKER_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"


def download_hand_landmarker(path: str | Path, url: str = HAND_LANDMARKER_URL) -> Path:
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path


class HandLandmarkExtractor:
    """Per-frame hand landmark detection. In video mode frames must arrive with increasing timestamps."""

    def __init__(
        self,
        model_path: str | Path,
        video_mode: bool = True,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self.model_path = str(model_path)
        self.video_mode = video_mode
        self._options = dict(
            num_hands=NUM_HANDS,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = None
        self._last_ts = -1
        self.reset()

    def reset(self) -> None:
        """Start a new video: video-mode tracking state is dropped."""
        self.close()
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=self.model_path),
            running_mode=vision.RunningMode.VIDEO if self.video_mode else vision.RunningMode.IMAGE,
            **self._options,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ts = -1

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> "HandLandmarkExtractor":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def detect(self, frame_rgb: np.ndarray, timestamp_ms: int | None = None) -> list[np.ndarray]:
        """Return the detected hands of one RGB uint8 frame as a list of [21, 3] arrays."""
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame_rgb))
        if self.video_mode:
            ts = self._last_ts + 1 if timestamp_ms is None else max(int(timestamp_ms), self._last_ts + 1)
            self._last_ts = ts
            result = self._landmarker.detect_for_video(image, ts)
        else:
            result = self._landmarker.detect(image)
        return [
            np.asarray([[lm.x, lm.y, lm.z] for lm in hand], dtype=np.float32)
            for hand in result.hand_landmarks
        ]

    def extract(self, frames: Iterable[np.ndarray], fps: float = 30.0) -> tuple[np.ndarray, np.ndarray]:
        """Landmarks of a whole clip: [T, 42, 3] points and [T, 42] mask."""
        self.reset()
        step_ms = 1000.0 / (fps or 30.0)
        per_frame = [self.detect(frame, int(i * step_ms)) for i, frame in enumerate(frames)]
        return assign_hand_slots(per_frame)
