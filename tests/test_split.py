import numpy as np
import pandas as pd

from rsl.data.annotations import load_annotations, load_records, select_class_subset
from rsl.data.split import make_group_split, split_report


def _fake_train(num_users=60, num_classes=200, per_class=15, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(num_classes):
        for u in rng.choice(num_users, size=per_class, replace=False):
            rows.append({"attachment_id": f"{c}-{u}", "user_id": f"u{u}", "text": f"c{c}"})
    return pd.DataFrame(rows)


def test_group_split_properties():
    df = _fake_train()
    split = make_group_split(df, 0.15, seed=1)
    report = split_report(split)
    assert report["user_overlap"] == 0
    assert report["val_classes"] == report["classes"] == report["train_classes"]
    assert 0.12 <= report["val_fraction"] <= 0.35


def test_group_split_is_deterministic():
    df = _fake_train()
    a = make_group_split(df, 0.15, seed=3)
    b = make_group_split(df, 0.15, seed=3)
    pd.testing.assert_frame_equal(a, b)


def test_class_subset_deterministic():
    classes = [f"c{i}" for i in range(1000)]
    a = select_class_subset(classes, 100, seed=0)
    assert a == select_class_subset(classes, 100, seed=0) and len(a) == 100
    assert select_class_subset(classes, None, 0) == classes


def test_annotations_and_records(synthetic_root, tmp_path):
    ann = load_annotations(synthetic_root / "data/raw/slovo/annotations.csv", ["no_event"])
    assert "no_event" not in set(ann["text"]) and ann["train"].dtype == bool
    split = make_group_split(ann[ann["train"]], 0.15, seed=0)
    split.to_csv(tmp_path / "split.csv", index=False)
    (tmp_path / "classes.txt").write_text("\n".join(sorted(ann["text"].unique())))
    records, classes = load_records(
        synthetic_root / "data/raw/slovo/annotations.csv",
        tmp_path / "split.csv",
        tmp_path / "classes.txt",
        ["no_event"],
    )
    assert set(records) == {"train", "val", "test"}
    assert sum(len(r) for r in records.values()) == len(ann)
    assert set(records["train"]["user_id"]).isdisjoint(records["val"]["user_id"])
