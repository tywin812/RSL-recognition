import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from rsl.data.augment.skeleton import SkeletonAugment
from rsl.data.augment.video import VideoAugment
from rsl.data.landmarks.preprocessing import correct_aspect, fit_length, normalize_clip
from rsl.data.landmarks.store import LandmarkStore
from rsl.data.video import KINETICS_MEAN, KINETICS_STD, letterbox, read_video, sample_frame_indices
from rsl.data.video import normalize_clip as normalize_rgb


def _rng() -> np.random.Generator:
    return np.random.default_rng(torch.randint(0, 2**31 - 1, ()).item())


class LandmarkDataset(Dataset):
    """Items: {'x': [T, 42, 3], 'mask': [T, 42], 'label': int, 'id': str}."""

    _stores: dict[str, LandmarkStore] = {}

    def __init__(
        self,
        records: pd.DataFrame,
        landmarks_path: str,
        num_frames: int = 64,
        train: bool = False,
        augment: SkeletonAugment | None = None,
        use_frame_size: bool = True,
    ) -> None:
        self.ids = records["attachment_id"].tolist()
        self.labels = records["label"].astype(int).tolist()
        self.landmarks_path = str(landmarks_path)
        self.num_frames = num_frames
        self.train = train
        self.augment = augment if train else None
        self.use_frame_size = use_frame_size
        _ = self.store  # load in the main process so DataLoader workers share it copy-on-write
        self.annotated_sizes = {}
        if {"width", "height"} <= set(records.columns):
            self.annotated_sizes = dict(
                zip(self.ids, zip(records["width"], records["height"], strict=True), strict=True)
            )

    @property
    def store(self) -> LandmarkStore:
        if self.landmarks_path not in self._stores:
            self._stores[self.landmarks_path] = LandmarkStore(self.landmarks_path)
        return self._stores[self.landmarks_path]

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> dict:
        vid = self.ids[index]
        points, mask, stored_size = self.store.get(vid)
        size = stored_size if min(stored_size) > 0 else self.annotated_sizes.get(vid)
        points = correct_aspect(points, size if self.use_frame_size else None)
        rng = _rng() if self.augment else None
        if self.augment:
            points, mask = self.augment.temporal(points, mask, rng)
        points, mask = fit_length(points, mask, self.num_frames)
        points = normalize_clip(points, mask)
        if self.augment:
            points, mask = self.augment.spatial(points, mask, rng)
        return {
            "x": torch.from_numpy(points.astype(np.float32)),
            "mask": torch.from_numpy(mask.astype(np.float32)),
            "label": self.labels[index],
            "id": vid,
        }


class VideoDataset(Dataset):
    """Items: {'video': [3, T, S, S], 'label': int, 'id': str}. Videos are read from `{video_dir}/{id}{ext}`."""

    def __init__(
        self,
        records: pd.DataFrame,
        video_dir: str,
        num_frames: int = 32,
        interval: int = 2,
        size: int = 224,
        mean: tuple[float, ...] = KINETICS_MEAN,
        std: tuple[float, ...] = KINETICS_STD,
        pad_value: int = 114,
        extension: str = ".mp4",
        train: bool = False,
        augment: VideoAugment | None = None,
    ) -> None:
        self.ids = records["attachment_id"].tolist()
        self.labels = records["label"].astype(int).tolist()
        self.video_dir = str(video_dir)
        self.num_frames = num_frames
        self.interval = interval
        self.size = size
        self.mean = tuple(mean)
        self.std = tuple(std)
        self.pad_value = pad_value
        self.extension = extension
        self.train = train
        self.augment = augment if train else None

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> dict:
        vid = self.ids[index]
        frames, _ = read_video(f"{self.video_dir}/{vid}{self.extension}")
        rng = _rng()
        idx = sample_frame_indices(len(frames), self.num_frames, self.interval, train=self.train, rng=rng)
        clip = np.stack([letterbox(frames[i], self.size, self.pad_value) for i in idx])
        if self.augment:
            clip = self.augment(clip, rng)
        return {
            "video": torch.from_numpy(normalize_rgb(clip, self.mean, self.std)),
            "label": self.labels[index],
            "id": vid,
        }
