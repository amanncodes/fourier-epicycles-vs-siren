"""v2 stress tests: gaps, noise, uneven sampling and corners.

    python -m experiments.stress

Settings (SIREN omega0, ridge strength) are picked per condition on generated
tuning shapes, then applied unchanged to the shapes in shapes/.
All errors are measured against the clean outline.
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch

from experiments.corruptions import CONDITIONS
from src import fourier, metrics, siren
from src.contour import load_outline, normalise, resample

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "stress"
N = 1024
HIDDEN = 8
VALUES = siren.n_parameters(HIDDEN)
K = VALUES // 2  # fixed frequencies need no storage: 2 values per circle
T = np.arange(N) / N
OMEGAS = (2, 3, 5, 8, 12)
RIDGES = (1e-10, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3)


def tuning_shapes():
    """Three generated shapes that are never used for the reported results."""
    a = 2 * np.pi * np.linspace(0, 1, 2000, endpoint=False)
    shapes = []
    for seed in (101, 102):
        rng = np.random.default_rng(seed)
        r = 1 + sum(rng.normal(0, 0.25 / m) * np.cos(m * a + rng.random() * 6.3) for m in range(2, 8))
        shapes.append(np.column_stack([r * np.cos(a), r * np.sin(a)]))
    shapes.append(np.array([[0, 0], [3, 0], [3, 1], [1, 1], [1, 2], [0, 2]], float))
    return [normalise(resample(s, N)) for s in shapes]


def damage(points, name, seed):
    fn, kwargs = CONDITIONS[name]
    return fn(points, np.random.default_rng(seed), **kwargs)


def run_fourier(t, p, ridge):
    return fourier.reconstruct(*fourier.lstsq_fit(t, p, K, ridge), T, K)


def run_siren(t, p, omega0, seed, steps):
    return siren.predict(siren.fit(t, p, HIDDEN, omega0, steps, seed=seed), T)


def tune(name, steps):
    data = [(s, *damage(s, name, i)) for i, s in enumerate(tuning_shapes())]
    omega = min(OMEGAS, key=lambda w: np.mean(
        [metrics.rmse(s, run_siren(t, p, w, 0, steps)) for s, t, p in data]))
    ridge = min(RIDGES, key=lambda r: np.mean(
        [metrics.rmse(s, run_fourier(t, p, r)) for s, t, p in data]))
    return omega, ridge


def missing_mask(t):
    mask = np.ones(N, bool)
    mask[np.rint(t * N).astype(int)] = False
    return mask


def draw(path, truth, t, p, fits):
    """One panel per method: truth in grey, training data in black, fit in colour."""
    size = 420
    panels = []
    for title, curve, colour in fits:
        img = np.full((size, size, 3), 255, np.uint8)

        def px(xy):
            out = xy * [1, -1] * size * 0.38 + size / 2
            return np.clip(out, -size, 2 * size).astype(np.int32)

        cv2.polylines(img, [px(truth)], True, (200, 200, 200), 6, cv2.LINE_AA)
        for point in px(p):
            cv2.circle(img, point.tolist(), 1, (0, 0, 0), -1)
        cv2.polylines(img, [px(curve)], True, colour, 2, cv2.LINE_AA)
        cv2.putText(img, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        panels.append(img)
    cv2.imwrite(str(path), np.hstack(panels))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--only", choices=list(CONDITIONS), help="run one condition (resumable)")
    args = ap.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)

    shapes = {f.stem: load_outline(f, N) for f in sorted((ROOT / "shapes").glob("*.svg"))}
    for name in [args.only] if args.only else CONDITIONS:
        rows = []
        omega, ridge = tune(name, args.steps)
        print(f"{name}: omega0={omega}, ridge={ridge:g}", flush=True)
        for shape, truth in shapes.items():
            for seed in range(args.seeds):
                t, p = damage(truth, name, seed)
                fits = {
                    "fourier_ls": run_fourier(t, p, 0.0),
                    "fourier_ridge": run_fourier(t, p, ridge),
                    "siren": run_siren(t, p, omega, seed, args.steps),
                }
                gone = missing_mask(t) if name.startswith("gap") else None
                for method, curve in fits.items():
                    rows.append({
                        "condition": name, "shape": shape, "seed": seed, "method": method,
                        "rmse": metrics.rmse(truth, curve),
                        "gap_rmse": "" if gone is None else metrics.rmse(truth[gone], curve[gone]),
                    })
                if seed == 0 and name in ("gap30", "noise05"):
                    draw(OUT / f"{name}_{shape}.png", truth, t, p, [
                        ("Fourier LS", fits["fourier_ls"], (0, 0, 220)),
                        ("Fourier ridge", fits["fourier_ridge"], (200, 120, 0)),
                        ("SIREN", fits["siren"], (0, 130, 240)),
                    ])

        with open(OUT / f"results_{name}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    summarise()


def summarise():
    rows = []
    for f in sorted(OUT.glob("results_*.csv")):
        with open(f, newline="") as handle:
            rows += [r | {"rmse": float(r["rmse"])} for r in csv.DictReader(handle)]

    # Median over shapes and seeds: one blow-up would swamp a mean.
    methods = ("fourier_ls", "fourier_ridge", "siren")
    lines = ["| Condition | " + " | ".join(methods) + " |", "|---|---|---|---|"]
    for name in [c for c in CONDITIONS if any(r["condition"] == c for r in rows)]:
        med = [np.median([r["rmse"] for r in rows if r["condition"] == name and r["method"] == m])
               for m in methods]
        lines.append(f"| {name} | " + " | ".join(f"{v:.4g}" for v in med) + " |")
    table = "\n".join(lines) + "\n"
    (OUT / "summary.md").write_text(table)
    print(f"\nMedian RMSE, {VALUES} values each\n{table}")


if __name__ == "__main__":
    main()
