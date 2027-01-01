"""Which frequencies does each network learn first?

    python -m experiments.frequency_view [shape.svg]

For each training step and frequency f, shows the network's error in the Fourier
terms at +f and -f relative to the size of those terms in the true outline.
Dark means learned, bright means still missing. Grey rows are frequencies the
shape barely contains. The time axis stretches out the early steps.
"""
import sys

import cv2
import numpy as np
import torch

from experiments.stress import HIDDEN, N, ROOT, T
from src import networks, siren
from src.contour import load_outline

MAX_F, STEPS, FRAMES = 30, 4000, 120


def spectrum(curve):
    return np.fft.fft(curve[:, 0] + 1j * curve[:, 1]) / len(curve)


def relative_error(curve, truth):
    diff, ref = np.abs(spectrum(curve) - truth) ** 2, np.abs(truth) ** 2
    f = np.arange(1, MAX_F + 1)
    return np.sqrt((diff[f] + diff[-f]) / (ref[f] + ref[-f] + 1e-12))


def main():
    torch.set_num_threads(1)
    path = sys.argv[1] if len(sys.argv) > 1 else ROOT / "shapes" / "star.svg"
    points = load_outline(path, N)
    truth = spectrum(points)
    wanted = np.unique(np.rint(np.linspace(0, 1, FRAMES) ** 2 * (STEPS - 1)).astype(int))

    history = {}

    # SIREN already records snapshots; the other two use the step hook.
    snaps = siren.train(points, HIDDEN, 12.0, STEPS, n_snapshots=FRAMES)["snapshots"]
    history["SIREN"] = [relative_error(c, truth) for c in snaps]

    for title, kind, cfg in (("ReLU", "relu", {"lr": 0.04}),
                             ("Fourier features", "fourier_features", {"sigma": 0.25})):
        rows = history[title] = []

        def record(step, curves, rows=rows):
            if step in wanted:
                rows.append(relative_error(curves()[0], truth))

        networks.fit_batch(kind, T[None], points[None], T, steps=STEPS, on_step=record, **cfg)

    panels = []
    for title, rows in history.items():
        grid = np.clip(np.array(rows).T[::-1], 0, 1)  # low frequencies at the bottom
        img = cv2.applyColorMap((grid * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        img = cv2.resize(img, (360, 360), interpolation=cv2.INTER_NEAREST)
        size = np.sqrt(np.abs(truth[1:MAX_F + 1]) ** 2 + np.abs(truth[-1:-MAX_F - 1:-1]) ** 2)
        absent = np.flatnonzero(size < 1e-3)
        cell = 360 / MAX_F
        for i in absent:  # row 0 of the array is drawn at the bottom
            top = int(round(360 - (i + 1) * cell))
            img[top:int(round(360 - i * cell))] = 160
        panel = np.full((420, 400, 3), 255, np.uint8)
        panel[30:390, 30:390] = img
        for text, at in ((title, (30, 20)), ("training ->", (160, 410)),
                         (str(MAX_F), (5, 42)), ("1", (14, 390)), ("f", (10, 215))):
            cv2.putText(panel, text, at, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        panels.append(panel)
    out = ROOT / "outputs" / "frequency_view.png"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), np.hstack(panels))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
