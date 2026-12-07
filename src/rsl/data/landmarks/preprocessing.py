"""Landmark preprocessing shared by training, evaluation and the inference service.

raw points [L, 42, 3] (MediaPipe normalized image coordinates) + mask [L, 42]
  -> aspect correction (x, y in pixels / max side)
  -> temporal resampling / padding to a fixed number of frames T
  -> per-clip centering and isotropic scaling
  -> model input [T, 42, 3] float32 and mask [T, 42] float32
"""

import numpy as np

EPS = 1e-6


def correct_aspect(points: np.ndarray, frame_size: tuple[int, int] | None) -> np.ndarray:
    """MediaPipe x and y are normalized by width and height separately; restore a common scale."""
    if not frame_size or min(frame_size) <= 0:
        return points
    w, h = frame_size
    scale = np.asarray([w / max(w, h), h / max(w, h), w / max(w, h)], dtype=np.float32)
    return points * scale


def resample_indices(length: int, num_frames: int) -> np.ndarray:
    if length <= num_frames:
        return np.arange(length)
    return np.linspace(0, length - 1, num_frames).round().astype(np.int64)


def fit_length(points: np.ndarray, mask: np.ndarray, num_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """Uniformly subsample long clips; zero-pad short ones at the end (padding is masked out)."""
    idx = resample_indices(len(points), num_frames)
    points, mask = points[idx], mask[idx]
    if len(points) < num_frames:
        pad = num_frames - len(points)
        points = np.concatenate([points, np.zeros((pad, *points.shape[1:]), points.dtype)])
        mask = np.concatenate([mask, np.zeros((pad, mask.shape[1]), mask.dtype)])
    return points, mask


def normalize_clip(points: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Center on the mean of all visible points of the clip and divide by their xy spread."""
    valid = mask.astype(bool)
    out = np.zeros_like(points, dtype=np.float32)
    if not valid.any():
        return out
    visible = points[valid]
    center = visible.mean(axis=0)
    scale = float(visible[:, :2].std()) + EPS
    out[valid] = (visible - center) / scale
    return out


def preprocess_landmarks(
    points: np.ndarray,
    mask: np.ndarray,
    num_frames: int,
    frame_size: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    points = correct_aspect(np.asarray(points, np.float32), frame_size)
    mask = np.asarray(mask, bool)
    points, mask = fit_length(points, mask, num_frames)
    points = normalize_clip(points, mask)
    return points.astype(np.float32), mask.astype(np.float32)
