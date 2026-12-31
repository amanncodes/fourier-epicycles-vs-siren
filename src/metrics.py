"""Error measures. v1 reports RMSE; Chamfer and Hausdorff arrive in v2."""
import numpy as np


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    """Root mean squared point-to-point distance between matched samples."""
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))
