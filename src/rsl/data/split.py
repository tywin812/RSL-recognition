import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def make_group_split(
    train_df: pd.DataFrame,
    val_fraction: float = 0.15,
    seed: int = 42,
    require_all_classes: bool = True,
    group_col: str = "user_id",
    class_col: str = "text",
) -> pd.DataFrame:
    """Split the official train part into train/val by user so that no signer is in both parts.

    Users are first added greedily (with seeded random tie-breaking) to cover every class in validation,
    then random users are added until the validation share reaches `val_fraction`.
    A user is never moved to validation if that would remove the last training example of some class.
    """
    rng = np.random.default_rng(seed)
    users = np.asarray(sorted(train_df[group_col].astype(str).unique()), dtype=object)
    rng.shuffle(users)
    user_classes = train_df.groupby(group_col)[class_col].agg(set).to_dict()
    user_sizes = train_df.groupby(group_col).size().to_dict()
    class_train_users = train_df.groupby(class_col)[group_col].agg(set).to_dict()
    all_classes = set(class_train_users)
    target = val_fraction * len(train_df)

    val_users: list[str] = []
    val_size = 0
    covered: set[str] = set()
    remaining_users = {c: set(u) for c, u in class_train_users.items()}

    def can_move(user: str) -> bool:
        return all(len(remaining_users[c] - {user}) > 0 for c in user_classes[user])

    def move(user: str) -> None:
        nonlocal val_size
        val_users.append(user)
        val_size += user_sizes[user]
        covered.update(user_classes[user])
        for c in user_classes[user]:
            remaining_users[c].discard(user)

    candidates = list(users)
    if require_all_classes:
        while covered != all_classes:
            gains = [
                (len(user_classes[u] - covered), u) for u in candidates if u not in val_users and can_move(u)
            ]
            gains = [g for g in gains if g[0] > 0]
            if not gains:
                break
            best_gain = max(g for g, _ in gains)
            best = [u for g, u in gains if g == best_gain]
            move(best[int(rng.integers(len(best)))])

    for user in candidates:
        if val_size >= target:
            break
        if user not in val_users and can_move(user):
            move(user)

    missing = all_classes - covered
    if require_all_classes and missing:
        log.warning("Validation is missing %d classes: %s", len(missing), sorted(missing)[:20])

    val_set = set(val_users)
    out = train_df[["attachment_id", group_col, class_col]].copy()
    out["split"] = np.where(out[group_col].isin(val_set), "val", "train")
    return out.sort_values("attachment_id").reset_index(drop=True)


def split_report(split_df: pd.DataFrame, group_col: str = "user_id", class_col: str = "text") -> dict:
    train = split_df[split_df["split"] == "train"]
    val = split_df[split_df["split"] == "val"]
    return {
        "train_videos": len(train),
        "val_videos": len(val),
        "val_fraction": round(len(val) / max(len(split_df), 1), 4),
        "train_users": train[group_col].nunique(),
        "val_users": val[group_col].nunique(),
        "user_overlap": len(set(train[group_col]) & set(val[group_col])),
        "classes": split_df[class_col].nunique(),
        "val_classes": val[class_col].nunique(),
        "train_classes": train[class_col].nunique(),
    }
