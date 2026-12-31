#!/usr/bin/env python3
"""One command: shape file in, comparison video out.

    python run.py shapes/heart.svg
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from src import fourier, metrics, siren
from src.contour import load_outline

ROOT = Path(__file__).resolve().parent


def compute(args, out_dir: Path) -> Path:
    """Fit both methods and save everything the renderer needs."""
    points = load_outline(args.shape, args.points)
    n_values = siren.n_parameters(args.hidden)
    k = min(fourier.circles_for_budget(n_values), len(points))
    t = np.arange(len(points)) / len(points)

    freqs, coeffs = fourier.decompose(points)
    full = fourier.reconstruct(freqs, coeffs, t, len(points))
    assert metrics.rmse(points, full) < 1e-8, "full reconstruction should be exact"
    epi_rmse = metrics.rmse(points, fourier.reconstruct(freqs, coeffs, t, k))

    print(f"Training a 2-{args.hidden}-{args.hidden}-2 SIREN ({n_values} values)...")
    result = siren.train(points, args.hidden, args.omega0, args.steps, seed=args.seed)

    summary = {
        "shape": Path(args.shape).name,
        "points": len(points),
        "hidden": args.hidden,
        "siren_values": n_values,
        "circles": k,
        "epicycle_values": k * fourier.VALUES_PER_CIRCLE,
        "omega0": args.omega0,
        "steps": args.steps,
        "seed": args.seed,
        "epicycle_rmse": epi_rmse,
        "siren_rmse": float(result["snapshot_rmse"][-1]),
    }
    path = out_dir / "results.npz"
    np.savez_compressed(
        path, points=points, freqs=freqs, coeffs=coeffs,
        summary=json.dumps(summary), **result,
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"RMSE  epicycles ({k} circles): {epi_rmse:.5f}")
    print(f"RMSE  SIREN: {summary['siren_rmse']:.5f}")
    return path


def render(results: Path, out_dir: Path, quality: str) -> Path:
    env = os.environ | {"RESULTS_NPZ": str(results.resolve())}
    media = out_dir / "media"
    subprocess.run(
        [sys.executable, "-m", "manim", "render", f"-q{quality}",
         "--media_dir", str(media), "--disable_caching",
         "-o", "comparison", str(ROOT / "scenes" / "comparison.py"), "Comparison"],
        check=True, env=env, cwd=ROOT,
    )
    video = max(media.rglob("comparison.mp4"), key=lambda p: p.stat().st_mtime)
    target = out_dir / "comparison.mp4"
    shutil.copy(video, target)
    return target


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shape", help="SVG or silhouette image")
    ap.add_argument("--hidden", type=int, default=8, help="SIREN width h (default 8)")
    ap.add_argument("--omega0", type=float, default=12.0, help="SIREN frequency (default 12)")
    ap.add_argument("--steps", type=int, default=4000, help="training steps")
    ap.add_argument("--points", type=int, default=1024, help="samples along the outline")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quality", choices="lmh", default="m", help="l=480p, m=720p, h=1080p")
    ap.add_argument("--no-render", action="store_true", help="fit only, skip the video")
    args = ap.parse_args()
    if args.hidden < 1 or args.steps < 1 or args.points < 16:
        ap.error("need --hidden >= 1, --steps >= 1 and --points >= 16")

    out_dir = ROOT / "outputs" / Path(args.shape).stem
    out_dir.mkdir(parents=True, exist_ok=True)
    results = compute(args, out_dir)
    if not args.no_render:
        print(f"Video: {render(results, out_dir, args.quality)}")


if __name__ == "__main__":
    main()
