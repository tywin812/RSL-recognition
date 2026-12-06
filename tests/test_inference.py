import numpy as np
import pytest

from rsl.inference.stream import StreamRecognizer


class FakePredictor:
    """Stands in for SignPredictor: returns a fixed distribution, needs no models."""

    def __init__(self, hand_landmarker_path, probs):
        self.hand_landmarker_path = str(hand_landmarker_path)
        self.rgb_cfg = None
        self.has_rgb = False
        self.probs = probs
        self.classes = [f"w{i}" for i in range(len(probs))]

    def skeleton_probs(self, points, mask, frame_size):
        return self.probs

    def top(self, probs, k):
        idx = np.argsort(-probs)[:k]
        return [{"word": self.classes[i], "prob": float(probs[i])} for i in idx]


def test_stream_reports_no_gesture_without_hands(hand_landmarker_path):
    if hand_landmarker_path is None:
        pytest.skip("MediaPipe hand_landmarker.task not available")
    predictor = FakePredictor(hand_landmarker_path, np.array([0.9, 0.05, 0.05]))
    stream = StreamRecognizer(predictor, window=16, min_frames=8, stride=4)
    states = [stream.push(np.zeros((120, 160, 3), np.uint8)) for _ in range(16)]
    states = [s for s in states if s is not None]
    assert states and all(s["status"] == "no_gesture" for s in states)
    stream.close()


def test_stream_word_is_emitted_once(hand_landmarker_path):
    if hand_landmarker_path is None:
        pytest.skip("MediaPipe hand_landmarker.task not available")
    predictor = FakePredictor(hand_landmarker_path, np.array([0.9, 0.05, 0.05]))
    stream = StreamRecognizer(predictor, window=16, min_frames=8, stride=4, min_hand_frames=0.0)
    states = [stream.push(np.zeros((120, 160, 3), np.uint8)) for _ in range(24)]
    states = [s for s in states if s is not None]
    assert all(s["word"] == "w0" for s in states)
    assert [s["new_word"] for s in states] == [True] + [False] * (len(states) - 1)
    stream.close()
