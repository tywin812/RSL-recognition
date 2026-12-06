"""Saved predictions: probabilities of one branch on one split, aligned by attachment_id."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Predictions:
    ids: np.ndarray
    labels: np.ndarray
    probs: np.ndarray
    class_names: list[str]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            ids=self.ids.astype(str),
            labels=self.labels,
            probs=self.probs.astype(np.float32),
            class_names=np.asarray(self.class_names, dtype=str),
        )

    @classmethod
    def load(cls, path: str | Path) -> "Predictions":
        with np.load(path, allow_pickle=False) as d:
            return cls(d["ids"], d["labels"], d["probs"], d["class_names"].tolist())

    def aligned_to(self, other: "Predictions") -> "Predictions":
        if self.class_names != other.class_names:
            raise ValueError("Predictions use different label maps")
        index = {vid: i for i, vid in enumerate(self.ids.tolist())}
        missing = [vid for vid in other.ids.tolist() if vid not in index]
        if missing:
            raise ValueError(f"{len(missing)} ids are missing, e.g. {missing[:5]}")
        order = np.asarray([index[vid] for vid in other.ids.tolist()])
        return Predictions(self.ids[order], self.labels[order], self.probs[order], self.class_names)
