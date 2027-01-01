"""Error measures. v1 reports RMSE; RMSE compares matched samples; Chamfer and Hausdorff compare the two curves as sets."""
import numpy as np


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    """Root mean squared point-to-point distance between matched samples."""
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))


def _nearest(a: np.ndarray, b: np.ndarray):
    """Distance from each point to the closest point of the other set, both ways."""
    d2 = (a**2).sum(1)[:, None] + (b**2).sum(1)[None, :] - 2 * a @ b.T
    d = np.sqrt(np.maximum(d2, 0))
    return d.min(axis=1), d.min(axis=0)


def chamfer(a: np.ndarray, b: np.ndarray) -> float:
    """Mean nearest-point distance, averaged over both directions."""
    ab, ba = _nearest(a, b)
    return float((ab.mean() + ba.mean()) / 2)


def hausdorff(a: np.ndarray, b: np.ndarray) -> float:
    """The worst nearest-point distance in either direction."""
    ab, ba = _nearest(a, b)
    return float(max(ab.max(), ba.max()))
