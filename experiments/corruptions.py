"""Damage a clean outline. Each function returns (t, points) for fitting.

t is the arc-length position on the ORIGINAL outline, so both methods are told
where each sample belongs, including how long a gap is.
"""
import numpy as np


def clean(points, rng):
    n = len(points)
    return np.arange(n) / n, points


def gap(points, rng, fraction):
    """Remove one contiguous stretch at a random position."""
    n = len(points)
    start = rng.integers(n)
    keep = (np.arange(n) - start) % n >= int(round(fraction * n))
    return np.arange(n)[keep] / n, points[keep]


def noise(points, rng, sigma):
    t, p = clean(points, rng)
    return t, p + rng.normal(0, sigma, p.shape)


def uneven(points, rng, n_samples=256, strength=0.9):
    """Sample densely on one side of the loop and sparsely on the other."""
    n = len(points)
    phase = rng.random()
    weight = 1 + strength * np.cos(2 * np.pi * (np.arange(n) / n - phase))
    idx = np.sort(rng.choice(n, n_samples, replace=False, p=weight / weight.sum()))
    return idx / n, points[idx]


CONDITIONS = {
    "clean": (clean, {}),
    "gap30": (gap, {"fraction": 0.3}),
    "gap60": (gap, {"fraction": 0.6}),
    "noise02": (noise, {"sigma": 0.02}),
    "noise05": (noise, {"sigma": 0.05}),
    "uneven": (uneven, {}),
}
