"""Compact on-disk storage for variable-length landmark sequences of many videos (one .npz file)."""

from pathlib import Path

import numpy as np

from rsl.data.landmarks.hands import NUM_COORDS, NUM_POINTS


class LandmarkStoreWriter:
    def __init__(self) -> None:
        self._ids: list[str] = []
        self._points: list[np.ndarray] = []
        self._masks: list[np.ndarray] = []
        self._sizes: list[tuple[int, int]] = []

    def add(
        self, attachment_id: str, points: np.ndarray, mask: np.ndarray, frame_size: tuple[int, int] = (0, 0)
    ) -> None:
        self._ids.append(attachment_id)
        self._points.append(points.astype(np.float32))
        self._masks.append(mask.astype(bool))
        self._sizes.append(frame_size)

    def __len__(self) -> int:
        return len(self._ids)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        lengths = np.asarray([len(p) for p in self._points], dtype=np.int64)
        offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
        empty_p = np.zeros((0, NUM_POINTS, NUM_COORDS), np.float32)
        empty_m = np.zeros((0, NUM_POINTS), bool)
        np.savez(
            path,
            ids=np.asarray(self._ids, dtype=str),
            offsets=offsets,
            points=np.concatenate(self._points) if self._points else empty_p,
            mask=np.concatenate(self._masks) if self._masks else empty_m,
            frame_size=np.asarray(self._sizes, dtype=np.int32).reshape(-1, 2),
        )


class LandmarkStore:
    """Read-only, fully in-memory access to landmarks by attachment_id."""

    def __init__(self, path: str | Path) -> None:
        with np.load(path, allow_pickle=False) as data:
            ids = data["ids"].tolist()
            self.offsets = data["offsets"]
            self.points = data["points"]
            self.mask = data["mask"]
            self.frame_size = data["frame_size"]
        self.index = {vid: i for i, vid in enumerate(ids)}

    def __contains__(self, attachment_id: str) -> bool:
        return attachment_id in self.index

    def __len__(self) -> int:
        return len(self.index)

    def get(self, attachment_id: str) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
        i = self.index.get(attachment_id)
        if i is None:
            return (
                np.zeros((1, NUM_POINTS, NUM_COORDS), np.float32),
                np.zeros((1, NUM_POINTS), bool),
                (0, 0),
            )
        start, end = self.offsets[i], self.offsets[i + 1]
        w, h = self.frame_size[i]
        return self.points[start:end], self.mask[start:end], (int(w), int(h))
