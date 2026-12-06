from collections.abc import Callable

import lightning as L
import pandas as pd
from torch.utils.data import DataLoader, Dataset

from rsl.data.annotations import load_records
from rsl.utils.seed import worker_init_fn


class SlovoDataModule(L.LightningDataModule):
    """Builds train/val/test datasets of any kind (landmarks, RGB, ...) from the same split and label map."""

    def __init__(
        self,
        dataset: Callable[..., Dataset],
        annotations: str,
        split_file: str,
        classes_file: str,
        exclude_classes: list[str] | None = None,
        num_classes_subset: int | None = None,
        subset_seed: int = 0,
        batch_size: int = 64,
        eval_batch_size: int | None = None,
        num_workers: int = 8,
        pin_memory: bool = True,
        limit_per_split: int | None = None,
    ) -> None:
        super().__init__()
        self.dataset_factory = dataset
        self.batch_size = batch_size
        self.eval_batch_size = eval_batch_size or batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.records, self.class_names = load_records(
            annotations,
            split_file,
            classes_file,
            exclude_classes=exclude_classes or [],
            num_classes_subset=num_classes_subset,
            subset_seed=subset_seed,
        )
        if limit_per_split:
            self.records = {k: v.head(limit_per_split) for k, v in self.records.items()}

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    def build(self, split: str) -> Dataset:
        return self.dataset_factory(records=self.records[split], train=split == "train")

    def records_for(self, split: str) -> pd.DataFrame:
        return self.records[split]

    def _loader(self, split: str, shuffle: bool, batch_size: int) -> DataLoader:
        return DataLoader(
            self.build(split),
            batch_size=batch_size,
            shuffle=shuffle,
            drop_last=shuffle,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.num_workers > 0,
            worker_init_fn=worker_init_fn,
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader("train", True, self.batch_size)

    def val_dataloader(self) -> DataLoader:
        return self._loader("val", False, self.eval_batch_size)

    def test_dataloader(self) -> DataLoader:
        return self._loader("test", False, self.eval_batch_size)

    def loader(self, split: str) -> DataLoader:
        return self._loader(split, False, self.eval_batch_size)
