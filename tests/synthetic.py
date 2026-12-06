"""Tiny synthetic Slovo-like dataset: annotations.csv, slovo_mediapipe.json and short videos."""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HAND_TEMPLATE = np.stack(
    [np.array([0.0, 0.0])]
    + [
        np.array([np.cos(a), -np.sin(a)]) * r
        for a in np.linspace(0.3, 2.8, 5)
        for r in (0.03, 0.05, 0.07, 0.09)
    ]
)


def hand_points(cx: float, cy: float, rng: np.random.Generator) -> np.ndarray:
    xy = HAND_TEMPLATE + [cx, cy] + rng.normal(0, 0.002, HAND_TEMPLATE.shape)
    z = rng.normal(0, 0.01, (21, 1))
    return np.concatenate([xy, z], axis=1)


def class_track(label: int, num_classes: int, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    angle = 2 * np.pi * label / num_classes
    return 0.5 + 0.25 * np.cos(angle) * t, 0.5 + 0.25 * np.sin(angle) * t


def make_synthetic_slovo(
    root: Path,
    num_classes: int = 6,
    train_users: int = 12,
    test_users: int = 4,
    num_frames: int = 24,
    video_size: tuple[int, int] = (96, 72),
    seed: int = 0,
) -> dict[str, Path]:
    rng = np.random.default_rng(seed)
    slovo_dir = root / "data" / "raw" / "slovo"
    (slovo_dir / "train").mkdir(parents=True, exist_ok=True)
    (slovo_dir / "test").mkdir(parents=True, exist_ok=True)
    classes = [f"слово_{i}" for i in range(num_classes)]
    rows, landmarks = [], {}
    w, h = video_size
    for u in range(train_users + test_users):
        is_train = u < train_users
        for label, text in enumerate(classes):
            vid = f"{u:03d}-{label:03d}-{rng.integers(1e9):09d}"
            t = np.linspace(0, 1, num_frames)
            xs, ys = class_track(label, num_classes, t)
            frames_json, frames_rgb = [], []
            for i in range(num_frames):
                frame = {}
                if rng.random() > 0.1:
                    pts = hand_points(xs[i], ys[i], rng)
                    frame["hand 1"] = [{"x": float(a), "y": float(b), "z": float(c)} for a, b, c in pts]
                    if label % 2 == 0:
                        pts2 = hand_points(1 - xs[i], ys[i], rng)
                        frame["hand 2"] = [{"x": float(a), "y": float(b), "z": float(c)} for a, b, c in pts2]
                frames_json.append(frame)
                img = np.full((h, w, 3), 40, np.uint8)
                color = tuple(int(c) for c in (np.array([60, 120, 200]) * (1 + label) % 255))
                cx, cy = int(xs[i] * w), int(ys[i] * h)
                cv2.rectangle(img, (cx - 6, cy - 6), (cx + 6, cy + 6), color, -1)
                frames_rgb.append(img)
            landmarks[vid] = frames_json
            path = slovo_dir / ("train" if is_train else "test") / f"{vid}.mp4"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
            for img in frames_rgb:
                writer.write(img)
            writer.release()
            rows.append(
                {
                    "attachment_id": vid,
                    "user_id": f"user{u:03d}",
                    "width": w,
                    "height": h,
                    "length": num_frames,
                    "text": text,
                    "train": is_train,
                    "begin": 0,
                    "end": num_frames - 1,
                }
            )
    rows.append(
        {
            "attachment_id": "noevent-000",
            "user_id": "user000",
            "width": w,
            "height": h,
            "length": 10,
            "text": "no_event",
            "train": True,
            "begin": 0,
            "end": 9,
        }
    )
    ann_path = slovo_dir / "annotations.csv"
    pd.DataFrame(rows).to_csv(ann_path, sep="\t", index=False)
    json_path = root / "data" / "raw" / "slovo_mediapipe.json"
    json_path.write_text(json.dumps(landmarks))
    return {"annotations": ann_path, "landmarks_json": json_path, "slovo_dir": slovo_dir}
