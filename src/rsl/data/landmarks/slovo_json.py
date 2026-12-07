"""Streaming reader for Slovo `slovo_mediapipe.json`.

Layout reported for the file: {attachment_id: [frame, ...]}, where a frame is a dict
{"hand 1": [21 points], "hand 2": [21 points]} (rarely a spurious "hand 3", which is ignored) and a point
is {"x": .., "y": .., "z": ..}. The parser also accepts points given as [x, y, z] lists, frames given
as lists of hands and frame containers given as dicts keyed by frame index.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import ijson
import numpy as np

from rsl.data.landmarks.hands import NUM_COORDS, NUM_HAND_POINTS, NUM_HANDS


def _point_to_xyz(point: Any) -> list[float]:
    if isinstance(point, dict):
        return [float(point.get("x", np.nan)), float(point.get("y", np.nan)), float(point.get("z", 0.0))]
    values = [float(v) for v in point][:NUM_COORDS]
    return values + [0.0] * (NUM_COORDS - len(values))


def parse_hand(hand: Any) -> np.ndarray | None:
    if isinstance(hand, dict):
        hand = hand.get("landmarks") or hand.get("points") or list(hand.values())
    if not hand:
        return None
    pts = np.asarray([_point_to_xyz(p) for p in hand], dtype=np.float32)
    if pts.shape != (NUM_HAND_POINTS, NUM_COORDS) or not np.isfinite(pts[:, :2]).all():
        return None
    return pts


def _hand_key_order(key: str) -> tuple[int, str]:
    digits = "".join(ch for ch in key if ch.isdigit())
    return (int(digits) if digits else 0, key)


def parse_frame(frame: Any) -> list[np.ndarray]:
    if not frame:
        return []
    if isinstance(frame, dict):
        keys = sorted((k for k in frame if str(k).lower().startswith("hand")), key=_hand_key_order)
        raw_hands = [frame[k] for k in keys]
    else:
        raw_hands = list(frame)
    hands = [h for h in (parse_hand(raw) for raw in raw_hands) if h is not None]
    return hands[:NUM_HANDS]


def parse_video(frames: Any) -> list[list[np.ndarray]]:
    if isinstance(frames, dict):
        frames = [frames[k] for k in sorted(frames, key=lambda k: int(k) if str(k).isdigit() else str(k))]
    return [parse_frame(f) for f in frames or []]


def iter_slovo_landmarks(path: str | Path) -> Iterator[tuple[str, list[list[np.ndarray]]]]:
    """Yield (attachment_id, frames) without loading the whole ~1.2 GB JSON into memory."""
    with Path(path).open("rb") as f:
        for attachment_id, frames in ijson.kvitems(f, "", use_float=True):
            yield str(attachment_id), parse_video(frames)
