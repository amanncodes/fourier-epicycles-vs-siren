"""Logic behind the drawing app, kept free of any window code so it can be tested."""
import numpy as np
import torch

from app.outline import N, Epicycles, prepare  # noqa: F401  (re-exported)
from src import metrics, siren

HIDDEN = 8
OMEGA0 = 12.0
STEPS = 3000
BUDGET = siren.n_parameters(HIDDEN)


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
