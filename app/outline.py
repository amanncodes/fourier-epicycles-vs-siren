"""Drawing-stroke and epicycle helpers that need no PyTorch."""
import numpy as np

from src import fourier, metrics
from src.contour import normalise, resample

N = 512


def prepare(stroke) -> np.ndarray:
    """Turn a screen-space stroke [(x, y), ...] into a normalised closed outline."""
    pts = np.asarray(stroke, dtype=float)
    if len(pts) < 8 or np.ptp(pts, axis=0).max() < 30:
        raise ValueError("Draw a bigger shape")
    pts = pts * [1, -1]  # screen y points down
    return normalise(resample(pts, N))


class Epicycles:
    def __init__(self, points):
        self.points = points
        self.freqs, self.coeffs = fourier.decompose(points)

    def curve(self, k):
        return fourier.reconstruct(self.freqs, self.coeffs, np.arange(N) / N, k)

    def joints(self, t, k):
        """Centres of the first k circles at time t, ending at the pen."""
        z = self.coeffs[:k] * np.exp(2j * np.pi * self.freqs[:k] * t)
        z = np.concatenate([[0], np.cumsum(z)])
        return np.column_stack([z.real, z.imag])

    def error(self, k):
        return metrics.rmse(self.points, self.curve(k))
