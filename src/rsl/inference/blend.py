import numpy as np


def blend(p_skeleton: np.ndarray, p_rgb: np.ndarray, w: float) -> np.ndarray:
    """Weighted average of probabilities: w * skeleton + (1 - w) * rgb."""
    return w * p_skeleton + (1.0 - w) * p_rgb
