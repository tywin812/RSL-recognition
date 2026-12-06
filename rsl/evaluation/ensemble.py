import numpy as np

from rsl.evaluation.metrics import classification_metrics


def blend(p_skeleton: np.ndarray, p_rgb: np.ndarray, w: float) -> np.ndarray:
    """Weighted average of probabilities: w * skeleton + (1 - w) * rgb."""
    return w * p_skeleton + (1.0 - w) * p_rgb


def fit_weight(
    p_skeleton: np.ndarray,
    p_rgb: np.ndarray,
    labels: np.ndarray,
    grid_step: float = 0.05,
    metric: str = "top1",
) -> tuple[float, list[dict]]:
    grid = np.round(np.arange(0.0, 1.0 + 1e-9, grid_step), 4)
    curve = []
    for w in grid:
        m = classification_metrics(blend(p_skeleton, p_rgb, float(w)), labels)
        curve.append({"w": float(w), **m})
    best = max(curve, key=lambda r: (r[metric], r["top5"], -abs(r["w"] - 0.5)))
    return best["w"], curve
