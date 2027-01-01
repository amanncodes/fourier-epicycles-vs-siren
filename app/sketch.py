"""Logic behind the drawing app, kept free of any window code so it can be tested."""
import numpy as np
import torch

from src import fourier, metrics, siren
from src.contour import normalise, resample

N = 512
HIDDEN = 8
OMEGA0 = 12.0
STEPS = 3000
BUDGET = siren.n_parameters(HIDDEN)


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


class LiveSiren:
    """A SIREN trained a few steps at a time, so the window stays responsive."""

    def __init__(self, points, steps=STEPS, seed=0):
        torch.manual_seed(seed)
        self.points, self.total, self.done = points, steps, 0
        self.x = siren.time_inputs(np.arange(N) / N)
        self.y = torch.as_tensor(points, dtype=torch.float32)
        self.model = siren.Siren(HIDDEN, OMEGA0)
        self.optim = torch.optim.Adam(self.model.parameters(), lr=1e-2)
        self.schedule = torch.optim.lr_scheduler.CosineAnnealingLR(self.optim, steps, eta_min=1e-4)

    def step(self, n):
        for _ in range(min(n, self.total - self.done)):
            self.optim.zero_grad()
            ((self.model(self.x) - self.y) ** 2).mean().backward()
            self.optim.step()
            self.schedule.step()
            self.done += 1

    def curve(self):
        with torch.no_grad():
            return self.model(self.x).numpy().astype(float)

    def error(self):
        return metrics.rmse(self.points, self.curve())


def to_svg(points) -> str:
    """Save an outline in a form that run.py can read back."""
    xy = points * [45, -45] + 50
    d = "M" + " L".join(f"{x:.3f} {y:.3f}" for x, y in xy) + " Z"
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
            f'<path fill="none" stroke="black" d="{d}"/></svg>\n')
