"""Video decoding and RGB frame preprocessing shared by training and the inference service."""

from pathlib import Path

import cv2
import numpy as np

KINETICS_MEAN = (0.45, 0.45, 0.45)
KINETICS_STD = (0.225, 0.225, 0.225)


def read_video(path: str | Path, max_side: int | None = None) -> tuple[np.ndarray, float]:
    """Decode a whole clip into RGB uint8 frames [N, H, W, 3]; optionally downscale so that max(H, W) <= max_side."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"Cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if max_side:
            frame = resize_max_side(frame, max_side)
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise OSError(f"No frames decoded from {path}")
    return np.stack(frames), float(fps)


def resize_max_side(frame: np.ndarray, max_side: int) -> np.ndarray:
    h, w = frame.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1.0:
        return frame
    return cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def write_video(path: str | Path, frames_rgb: np.ndarray, fps: float) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_rgb.shape[1:3]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for frame in frames_rgb:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()


def sample_frame_indices(
    num_total: int,
    num_frames: int,
    interval: int,
    train: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Pick `num_frames` indices with stride `interval`; short clips are covered uniformly instead.

    Eval: the window is centered. Train: the window start (or the uniform grid) is jittered.
    """
    rng = rng or np.random.default_rng()
    span = num_frames * interval
    if num_total >= span:
        max_start = num_total - span
        start = int(rng.integers(0, max_start + 1)) if train else max_start // 2
        return start + np.arange(num_frames) * interval
    grid = np.linspace(0, num_total - 1, num_frames)
    if train and num_total > 1:
        grid = grid + rng.uniform(-0.5, 0.5, size=num_frames) * (num_total - 1) / num_frames
    return np.clip(grid.round(), 0, num_total - 1).astype(np.int64)


def letterbox(frame: np.ndarray, size: int, pad_value: int = 114) -> np.ndarray:
    """Resize keeping aspect ratio so the longer side equals `size`, then pad to a square."""
    h, w = frame.shape[:2]
    scale = size / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    out = np.full((size, size, 3), pad_value, dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top : top + nh, left : left + nw] = resized
    return out


def normalize_clip(
    frames: np.ndarray,
    mean: tuple[float, ...] = KINETICS_MEAN,
    std: tuple[float, ...] = KINETICS_STD,
) -> np.ndarray:
    """uint8 [T, H, W, 3] -> float32 [3, T, H, W] normalized as for Kinetics-pretrained torchvision models."""
    x = frames.astype(np.float32) / 255.0
    x = (x - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return np.ascontiguousarray(x.transpose(3, 0, 1, 2))


def preprocess_rgb_clip(
    frames: np.ndarray,
    num_frames: int,
    interval: int,
    size: int,
    mean: tuple[float, ...] = KINETICS_MEAN,
    std: tuple[float, ...] = KINETICS_STD,
    pad_value: int = 114,
) -> np.ndarray:
    """Inference-time RGB preprocessing: frames [N, H, W, 3] RGB uint8 -> [3, T, size, size] float32."""
    idx = sample_frame_indices(len(frames), num_frames, interval, train=False)
    clip = np.stack([letterbox(frames[i], size, pad_value) for i in idx])
    return normalize_clip(clip, mean, std)
