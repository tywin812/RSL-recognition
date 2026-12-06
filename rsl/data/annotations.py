from pathlib import Path

import numpy as np
import pandas as pd

from rsl.utils.io import read_lines

REQUIRED_COLUMNS = ("attachment_id", "user_id", "text", "train")


def _detect_separator(path: Path) -> str:
    with path.open("r", encoding="utf-8") as f:
        header = f.readline()
    return "\t" if header.count("\t") > header.count(",") else ","


def _to_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "train"})


def load_annotations(path: str | Path, exclude_classes: list[str] | tuple[str, ...] = ()) -> pd.DataFrame:
    """Load Slovo annotations.csv (tab or comma separated) and drop excluded classes such as no_event."""
    path = Path(path)
    df = pd.read_csv(path, sep=_detect_separator(path))
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}, found {list(df.columns)}")
    df["attachment_id"] = df["attachment_id"].astype(str)
    df["user_id"] = df["user_id"].astype(str)
    df["text"] = df["text"].astype(str).str.strip()
    df["train"] = _to_bool(df["train"])
    if exclude_classes:
        df = df[~df["text"].isin(set(exclude_classes))]
    return df.reset_index(drop=True)


def class_names_from_annotations(df: pd.DataFrame) -> list[str]:
    return sorted(df["text"].unique().tolist())


def select_class_subset(classes: list[str], num_classes: int | None, seed: int) -> list[str]:
    """Deterministic subset of classes for fast debugging runs (e.g. 100 of 1000)."""
    if not num_classes or num_classes >= len(classes):
        return list(classes)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(classes), size=num_classes, replace=False)
    return [classes[i] for i in sorted(chosen)]


def load_records(
    annotations_path: str | Path,
    split_path: str | Path,
    classes_path: str | Path,
    exclude_classes: list[str] | tuple[str, ...] = (),
    num_classes_subset: int | None = None,
    subset_seed: int = 0,
) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Return {'train','val','test'} dataframes with an integer `label` column and the ordered class names."""
    ann = load_annotations(annotations_path, exclude_classes)
    split = pd.read_csv(split_path, dtype={"attachment_id": str})
    classes = select_class_subset(read_lines(classes_path), num_classes_subset, subset_seed)
    label_of = {name: i for i, name in enumerate(classes)}

    ann = ann.merge(split[["attachment_id", "split"]], on="attachment_id", how="left")
    ann.loc[~ann["train"], "split"] = "test"
    ann = ann[ann["text"].isin(label_of)].copy()
    ann["label"] = ann["text"].map(label_of).astype(int)

    records = {name: ann[ann["split"] == name].reset_index(drop=True) for name in ("train", "val", "test")}
    return records, classes
