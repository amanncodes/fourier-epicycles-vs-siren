"""ReLU and Fourier-feature networks, trained in batches like siren.fit_batch.

ReLU:             2-8-8-2                              114 trained values
Fourier features: 4 random frequencies, then 8-6-6-2   110 trained values

The random frequency matrix is regenerated from the seed and never trained,
so it is not counted.
"""
import numpy as np
import torch
from torch import nn

from src.siren import time_inputs

SHAPES = {"relu": (None, 8), "fourier_features": (4, 6)}


def n_parameters(kind: str) -> int:
    features, h = SHAPES[kind]
    inputs = 2 if features is None else 2 * features
    return (inputs * h + h) + (h * h + h) + (2 * h + 2)


def fit_batch(kind, ts, points, t_eval, sigma=1.0, lr=1e-2, steps=4000, seed=0, on_step=None):
    """Train one network per shape. Returns (B, len(t_eval), 2).

    sigma scales the random frequencies (Fourier features only).
    on_step(step, curves_function), if given, is called before every step.
    """
    features, h = SHAPES[kind]
    torch.manual_seed(seed)
    b_matrix = None if features is None else sigma * torch.randn(features, 2)
    inputs = 2 if features is None else 2 * features
    layers = [nn.Linear(inputs, h), nn.Linear(h, h), nn.Linear(h, 2)]
    batch = len(ts)
    weights = [p.detach().expand(batch, *p.shape).clone().requires_grad_()
               for layer in layers for p in layer.parameters()]
    w1, b1, w2, b2, w3, b3 = weights

    def embed(t):
        x = time_inputs(t)
        if b_matrix is None:
            return x
        angle = 2 * np.pi * x @ b_matrix.T
        return torch.cat([torch.cos(angle), torch.sin(angle)], dim=1)

    def forward(x):
        x = torch.relu(x @ w1.transpose(1, 2) + b1[:, None, :])
        x = torch.relu(x @ w2.transpose(1, 2) + b2[:, None, :])
        return x @ w3.transpose(1, 2) + b3[:, None, :]

    x = torch.stack([embed(t) for t in ts])
    x_eval = embed(t_eval).expand(batch, -1, -1)
    y = torch.as_tensor(np.asarray(points), dtype=torch.float32)

    def curves():
        with torch.no_grad():
            return forward(x_eval).numpy().astype(float)

    optim = torch.optim.Adam(weights, lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, steps, eta_min=lr / 100)
    for step in range(steps):
        if on_step:
            on_step(step, curves)
        optim.zero_grad()
        ((forward(x) - y) ** 2).mean(dim=(1, 2)).sum().backward()
        optim.step()
        schedule.step()
    return curves()
