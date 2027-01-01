"""ReLU and Fourier features against SIREN and ridge Fourier on the 100 shapes.

    python -m experiments.benchmark          # first, for the SIREN and ridge numbers
    python -m experiments.compare_networks   # long; safe to stop and restart
"""
import csv
import json

import numpy as np
import torch

from experiments import benchmark
from experiments.corruptions import CONDITIONS
from experiments.dataset import FOLDER
from experiments.stress import N, ROOT, T, damage, tuning_shapes
from src import metrics, networks
from src.contour import load_outline

OUT = ROOT / "outputs" / "networks"
# Five or six settings each, about the same search size as SIREN's omega0.
GRIDS = {
    "relu": [{"lr": v} for v in (0.01, 0.02, 0.04, 0.08, 0.16)],
    "fourier_features": [{"sigma": v} for v in (0.06, 0.125, 0.25, 0.5, 1.0, 2.0)],
}
SEEDS = 3


def settings_for(kind, condition):
    path = OUT / f"settings_{kind}_{condition}.json"
    if not path.exists():
        shapes = tuning_shapes()
        data = [damage(s, condition, i) for i, s in enumerate(shapes)]
        ts, ps = np.stack([t for t, _ in data]), np.stack([p for _, p in data])

        def score(cfg):
            curves = networks.fit_batch(kind, ts, ps, T, **cfg)
            return np.mean([metrics.rmse(s, c) for s, c in zip(shapes, curves)])

        path.write_text(json.dumps(min(GRIDS[kind], key=score)))
    return json.loads(path.read_text())


def summarise():
    rows = []
    for f in [*OUT.glob("*_seed*.csv"), *benchmark.OUT.glob("*_seed*.csv")]:
        with open(f, newline="") as handle:
            rows += list(csv.DictReader(handle))
    methods = ("fourier_ridge", "siren", "relu", "fourier_features")
    text = []
    for measure in benchmark.MEASURES:
        per_shape = {}
        for r in rows:
            if r["method"] in methods:
                key = (r["condition"], r["method"])
                per_shape.setdefault(key, {}).setdefault(r["shape"], []).append(float(r[measure]))
        text += [f"### Median {measure}", "",
                 "| Condition | " + " | ".join(methods) + " |", "|" + "---|" * 5]
        for c in CONDITIONS:
            cells = []
            for m in methods:
                v = per_shape.get((c, m))
                cells.append(f"{np.median([np.mean(x) for x in v.values()]):.4g}" if v else "n/a")
            text.append(f"| {c} | " + " | ".join(cells) + " |")
        text.append("")
    (OUT / "summary.md").write_text("\n".join(text))
    print("\n".join(text))


def main():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(FOLDER.glob("*.svg"))
    if not files:
        raise SystemExit("No shapes; run: python -m experiments.dataset")
    shapes = [(f.stem, load_outline(f, N)) for f in files]
    for condition in CONDITIONS:
        for seed in range(SEEDS):
            for kind in GRIDS:
                path = OUT / f"{kind}_{condition}_seed{seed}.csv"
                if path.exists():
                    continue
                cfg = settings_for(kind, condition)
                # Same damage as the benchmark, so the comparison is paired.
                data = [damage(p, condition, 1000 * seed + i) for i, (_, p) in enumerate(shapes)]
                curves = networks.fit_batch(
                    kind, np.stack([t for t, _ in data]), np.stack([p for _, p in data]),
                    T, seed=seed, **cfg)
                with open(path, "w", newline="") as f:
                    writer = csv.DictWriter(
                        f, ["condition", "shape", "seed", "method", *benchmark.MEASURES])
                    writer.writeheader()
                    for (name, truth), curve in zip(shapes, curves):
                        writer.writerow(
                            {"condition": condition, "shape": name, "seed": seed, "method": kind,
                             **{m: getattr(metrics, m)(truth, curve) for m in benchmark.MEASURES}})
                print(f"done {kind} {condition} seed {seed}", flush=True)
    summarise()


if __name__ == "__main__":
    main()
