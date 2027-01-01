"""Corner test: error near the star's sharp corners compared with elsewhere.

    python -m experiments.corners
"""
import numpy as np
import torch

from src import fourier, networks, siren
from src.contour import load_outline

from experiments.stress import HIDDEN, K, N, ROOT, T, VALUES


def main():
    torch.set_num_threads(1)
    p = load_outline(ROOT / "shapes" / "star.svg", N)
    # A corner is where the outline turns sharply over a short stretch.
    before, after = p - np.roll(p, 4, axis=0), np.roll(p, -4, axis=0) - p
    cos = (before * after).sum(1) / (np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1))
    sharp = np.flatnonzero(cos < np.cos(np.radians(30)))
    offset = np.abs(np.arange(N)[:, None] - sharp[None, :])
    near = np.minimum(offset, N - offset).min(axis=1) <= 10

    freqs, coeffs = fourier.decompose(p)
    curves = {
        f"epicycles (largest {VALUES // 3})": fourier.reconstruct(freqs, coeffs, T, VALUES // 3),
        f"low-pass ({K} lowest)": fourier.reconstruct(*fourier.lstsq_fit(T, p, K), T, K),
        "siren": siren.predict(siren.fit(T, p, HIDDEN, 12), T),
    }
    for name, kind, cfg in (("relu", "relu", {"lr": 0.04}),
                            ("fourier features", "fourier_features", {"sigma": 0.25})):
        curves[name] = networks.fit_batch(kind, T[None], p[None], T, **cfg)[0]
    print("| Method | RMSE near corners | RMSE elsewhere | Worst point |\n|---|---|---|---|")
    for name, curve in curves.items():
        err = np.linalg.norm(curve - p, axis=1)
        print(f"| {name} | {np.sqrt((err[near] ** 2).mean()):.4f} | "
              f"{np.sqrt((err[~near] ** 2).mean()):.4f} | {err.max():.4f} |")


if __name__ == "__main__":
    main()
