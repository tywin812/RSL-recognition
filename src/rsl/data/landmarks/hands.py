"""Hand layout shared by the dataset landmarks, MediaPipe extraction and the models.

A frame is described by 42 points: 21 MediaPipe hand landmarks for each of two hand slots.
Slots are assigned by position, not by MediaPipe handedness: slot 0 is the hand that is further left
in the image, slot 1 the one further right. With a single visible hand the slot is chosen by tracking
the nearest wrist from previous frames, falling back to the image half. The same rule is used for the
Slovo JSON and for live MediaPipe output, so training and serving see identical layouts.
"""

from collections.abc import Sequence

import numpy as np

NUM_HAND_POINTS = 21
NUM_HANDS = 2
NUM_POINTS = NUM_HAND_POINTS * NUM_HANDS
NUM_COORDS = 3
WRIST = 0
MIDDLE_MCP = 9
FINGERTIPS = (4, 8, 12, 16, 20)
TRACK_MAX_DIST = 0.25


def _choose_single_slot(hand: np.ndarray, prev_wrists: list[np.ndarray | None]) -> int:
    wrist = hand[WRIST, :2]
    dists = [np.linalg.norm(wrist - p) if p is not None else np.inf for p in prev_wrists]
    best = int(np.argmin(dists))
    if np.isfinite(dists[best]) and dists[best] < TRACK_MAX_DIST:
        return best
    return 0 if float(hand[:, 0].mean()) < 0.5 else 1


def assign_hand_slots(frames: Sequence[Sequence[np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Convert per-frame lists of detected hands ([21, 3] arrays) into [T, 42, 3] points and a [T, 42] mask."""
    num_frames = len(frames)
    points = np.zeros((num_frames, NUM_POINTS, NUM_COORDS), dtype=np.float32)
    mask = np.zeros((num_frames, NUM_POINTS), dtype=bool)
    prev_wrists: list[np.ndarray | None] = [None, None]

    for t, hands in enumerate(frames):
        hands = [np.asarray(h, dtype=np.float32)[:, :NUM_COORDS] for h in hands][:NUM_HANDS]
        if not hands:
            continue
        if len(hands) == 2:
            order = np.argsort([float(h[:, 0].mean()) for h in hands])
            slots = {int(order[0]): 0, int(order[1]): 1}
        else:
            slots = {0: _choose_single_slot(hands[0], prev_wrists)}
        for hand_idx, slot in slots.items():
            hand = hands[hand_idx]
            sl = slice(slot * NUM_HAND_POINTS, (slot + 1) * NUM_HAND_POINTS)
            points[t, sl, : hand.shape[1]] = hand
            mask[t, sl] = np.isfinite(hand).all(axis=1)
            prev_wrists[slot] = hand[WRIST, :2].copy()
    points[~mask] = 0.0
    return points, mask


def mirror_slot_permutation() -> np.ndarray:
    """Index permutation that swaps the two hand slots (used together with x -> -x for mirroring)."""
    return np.concatenate([np.arange(NUM_HAND_POINTS, NUM_POINTS), np.arange(0, NUM_HAND_POINTS)])
