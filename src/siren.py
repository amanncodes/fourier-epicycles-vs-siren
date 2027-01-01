"""A small 2-h-h-2 SIREN (Sitzmann et al., 2020) that maps time to a point."""
import numpy as np
import torch
from torch import nn


def n_parameters(hidden: int) -> int:
    return hidden**2 + 6 * hidden + 2


def time_inputs(t: np.ndarray) -> torch.Tensor:
    """(cos 2πt, sin 2πt), so that the curve is closed by construction."""
    angle = 2 * np.pi * torch.as_tensor(t, dtype=torch.float32)
    return torch.stack([torch.cos(angle), torch.sin(angle)], dim=1)


class Siren(nn.Module):
    def __init__(self, hidden: int = 8, omega0: float = 8.0):
        super().__init__()
        self.omega0 = omega0
        self.first = nn.Linear(2, hidden)
        self.second = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, 2)
        # Initialisation from the paper.
        bound = np.sqrt(6 / hidden) / omega0
        with torch.no_grad():
            self.first.weight.uniform_(-1 / 2, 1 / 2)
            self.second.weight.uniform_(-bound, bound)
            self.out.weight.uniform_(-bound, bound)

    def forward(self, x):
        x = torch.sin(self.omega0 * self.first(x))
        x = torch.sin(self.omega0 * self.second(x))
        return self.out(x)


def rmse(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b) ** 2).sum(dim=1).mean().sqrt().item()


def train(points, hidden=8, omega0=8.0, steps=4000, lr=1e-2, seed=0, n_snapshots=120):
    """Fit the outline and record the curve at regular points during training.

    Snapshots are spaced quadratically, because the curve changes fastest early on.
    Returns a dict with snapshot_steps, snapshots (S, n, 2) and snapshot_rmse.
    """
    torch.manual_seed(seed)
    n = len(points)
    x = time_inputs(np.arange(n) / n)
    y = torch.as_tensor(points, dtype=torch.float32)

    model = Siren(hidden, omega0)
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, steps, eta_min=lr / 100)

    wanted = set(np.rint(np.linspace(0, 1, n_snapshots) ** 2 * steps).astype(int).tolist())
    snap_steps, snaps, errors = [], [], []

    for step in range(steps + 1):
        if step in wanted:
            with torch.no_grad():
                pred = model(x)
            snap_steps.append(step)
            snaps.append(pred.numpy().copy())
            errors.append(rmse(pred, y))
        if step == steps:
            break
        optim.zero_grad()
        loss = ((model(x) - y) ** 2).mean()
        loss.backward()
        optim.step()
        schedule.step()

    return {
        "snapshot_steps": np.array(snap_steps),
        "snapshots": np.array(snaps),
        "snapshot_rmse": np.array(errors),
    }


def fit(t, points, hidden=8, omega0=12.0, steps=4000, lr=1e-2, seed=0) -> Siren:
    """Train on samples at any times t and return the model (no snapshots)."""
    torch.manual_seed(seed)
    x = time_inputs(t)
    y = torch.as_tensor(points, dtype=torch.float32)
    model = Siren(hidden, omega0)
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, steps, eta_min=lr / 100)
    for _ in range(steps):
        optim.zero_grad()
        ((model(x) - y) ** 2).mean().backward()
        optim.step()
        schedule.step()
    return model


def predict(model: Siren, t) -> np.ndarray:
    with torch.no_grad():
        return model(time_inputs(t)).numpy().astype(float)


def fit_batch(ts, points, t_eval, hidden=8, omega0=12.0, steps=4000, lr=1e-2, seed=0):
    """Train many independent SIRENs at once, much faster than one at a time.

    ts: (B, n) sample times. points: (B, n, 2). Returns (B, len(t_eval), 2).
    Every network starts from the same weights that fit() would use.
    """
    torch.manual_seed(seed)
    start = Siren(hidden, omega0)
    batch = len(ts)
    weights = [p.detach().expand(batch, *p.shape).clone().requires_grad_() for p in start.parameters()]
    w1, b1, w2, b2, w3, b3 = weights

    def forward(x):
        x = torch.sin(omega0 * (x @ w1.transpose(1, 2) + b1[:, None, :]))
        x = torch.sin(omega0 * (x @ w2.transpose(1, 2) + b2[:, None, :]))
        return x @ w3.transpose(1, 2) + b3[:, None, :]

    x = torch.stack([time_inputs(t) for t in ts])
    y = torch.as_tensor(np.asarray(points), dtype=torch.float32)
    optim = torch.optim.Adam(weights, lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, steps, eta_min=lr / 100)
    for _ in range(steps):
        optim.zero_grad()
        # Mean within each shape, summed over shapes, so the fits stay independent.
        ((forward(x) - y) ** 2).mean(dim=(1, 2)).sum().backward()
        optim.step()
        schedule.step()
    with torch.no_grad():
        return forward(time_inputs(t_eval).expand(batch, -1, -1)).numpy().astype(float)
