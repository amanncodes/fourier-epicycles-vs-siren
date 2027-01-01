# The 100-shape run: every condition, several seeds, three error measures.

#     python -m experiments.dataset      # once
#     python -m experiments.benchmark    # long; safe to stop and restart

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from experiments.corruptions import CONDITIONS
from experiments.dataset import FOLDER
from experiments.stress import HIDDEN, K, N, ROOT, T, VALUES, damage, tune
from src import fourier, metrics, siren
from src.contour import load_outline

OUT = ROOT / "outputs" / "benchmark"
MEASURES = ("rmse", "chamfer", "hausdorff")
METHODS = ("epicycles", "fourier_ls", "fourier_ridge", "siren")


def settings_for(condition: str, steps: int):
    """Tune once per condition on the generated shapes, then reuse."""
    path = OUT / f"settings_{condition}_{steps}.json"
    if not path.exists():
        omega, ridge = tune(condition, steps)
        path.write_text(json.dumps({"omega0": omega, "ridge": ridge}))
    return json.loads(path.read_text())


def run(condition, seed, shapes, steps):
    cfg = settings_for(condition, steps)
    # A different random damage for every shape and seed.
    data = [damage(p, condition, 1000 * seed + i) for i, p in enumerate(shapes.values())]
    nets = siren.fit_batch(
        np.stack([t for t, _ in data]), np.stack([p for _, p in data]), T,
        HIDDEN, cfg["omega0"], steps, seed=seed,
    )
    rows = []
    for (name, truth), (t, p), net in zip(shapes.items(), data, nets):
        curves = {"siren": net}
        for method, ridge in (("fourier_ls", 0.0), ("fourier_ridge", cfg["ridge"])):
            curves[method] = fourier.reconstruct(*fourier.lstsq_fit(t, p, K, ridge), T, K)
        # Top-K epicycles come from an FFT, so they need a complete, even outline.
        if condition == "clean" or condition.startswith("noise"):
            curves["epicycles"] = fourier.reconstruct(*fourier.decompose(p), T, VALUES // 3)
        for method, curve in curves.items():
            rows.append({"condition": condition, "shape": name, "seed": seed, "method": method,
                         **{m: getattr(metrics, m)(truth, curve) for m in MEASURES}})
    return rows


def summarise():
    rows = []
    for f in sorted(OUT.glob("*_seed*.csv")):
        with open(f, newline="") as handle:
            rows += list(csv.DictReader(handle))
    # Average seeds within a shape first, so each shape counts once.
    values = {}
    for r in rows:
        for m in MEASURES:
            values.setdefault((r["condition"], r["method"], m, r["shape"]), []).append(float(r[m]))
    per_shape = {}
    for (condition, method, measure, shape), v in values.items():
        per_shape.setdefault((condition, method, measure), {})[shape] = np.mean(v)

    text = []
    for measure in MEASURES:
        text += [f"### Median {measure}", "",
                 "| Condition | " + " | ".join(METHODS) + " | SIREN beats ridge |",
                 "|" + "---|" * (len(METHODS) + 2)]
        for c in CONDITIONS:
            ridge, net = per_shape.get((c, "fourier_ridge", measure)), per_shape.get((c, "siren", measure))
            if not ridge:
                continue
            cells = []
            for method in METHODS:
                v = per_shape.get((c, method, measure))
                cells.append(f"{np.median(list(v.values())):.4g}" if v else "n/a")
            wins = sum(net[s] < ridge[s] for s in ridge)
            text.append(f"| {c} | " + " | ".join(cells) + f" | {wins} of {len(ridge)} |")
        text.append("")
    (OUT / "summary.md").write_text("\n".join(text))
    print("\n".join(text))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", type=Path, default=FOLDER, help="folder of SVGs or silhouettes")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--only", choices=list(CONDITIONS))
    args = ap.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)

    files = sorted(f for f in args.shapes.glob("*") if f.is_file())
    if not files:
        ap.error(f"no shapes in {args.shapes}; run: python -m experiments.dataset")
    shapes = {f.stem: load_outline(f, N) for f in files}

    for condition in [args.only] if args.only else CONDITIONS:
        for seed in range(args.seeds):
            path = OUT / f"{condition}_seed{seed}.csv"
            if path.exists():
                continue
            rows = run(condition, seed, shapes, args.steps)
            with open(path, "w", newline="") as f:
                writer = csv.DictWriter(f, ["condition", "shape", "seed", "method", *MEASURES],
                                        restval="")
                writer.writeheader()
                writer.writerows(rows)
            print(f"done {condition} seed {seed}", flush=True)
    summarise()


if __name__ == "__main__":
    main()
