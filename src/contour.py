"""Load an outline from an SVG or image and resample it evenly by arc length."""
from pathlib import Path

import cv2
import numpy as np
from svgpathtools import Document

IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def _svg_outline(path: Path, samples_per_segment: int = 100) -> np.ndarray:
    """Return the longest continuous subpath in the SVG as a dense polyline."""
    subpaths = [
        sub
        for p in Document(str(path)).paths()
        if len(p)
        for sub in p.continuous_subpaths()
        if sub.length() > 0
    ]
    if not subpaths:
        raise ValueError(f"No drawable path found in {path}")
    outline = max(subpaths, key=lambda s: s.length())
    ts = np.linspace(0, 1, samples_per_segment, endpoint=False)
    z = np.array([seg.point(t) for seg in outline for t in ts])
    # SVG's y axis points down, so flip it.
    return np.column_stack([z.real, -z.imag])


def _image_outline(path: Path) -> np.ndarray:
    """Return the largest contour in a silhouette image."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Could not read image {path}")
    if img.ndim == 3 and img.shape[2] == 4 and img[..., 3].min() < 255:
        mask = (img[..., 3] > 127).astype(np.uint8) * 255
    else:
        gray = img if img.ndim == 2 else cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # The background is whatever dominates the border; make it black.
        border = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
        if border.mean() > 127:
            mask = 255 - mask
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError(f"No outline found in {path}")
    pts = max(contours, key=cv2.contourArea)[:, 0, :].astype(float)
    pts[:, 1] *= -1
    return pts


def resample(points: np.ndarray, n: int) -> np.ndarray:
    """Place n points at equal arc-length steps around the closed polyline."""
    closed = np.vstack([points, points[:1]])
    step = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    keep = np.concatenate([[True], step > 0])
    closed = closed[keep]
    s = np.concatenate([[0], np.cumsum(step[step > 0])])
    if len(closed) < 4:
        raise ValueError("Outline is too short to resample")
    target = np.linspace(0, s[-1], n, endpoint=False)
    return np.column_stack([np.interp(target, s, closed[:, i]) for i in range(2)])


def normalise(points: np.ndarray) -> np.ndarray:
    """Centre on the origin and scale so the farthest point is at radius 1."""
    centred = points - points.mean(axis=0)
    return centred / np.linalg.norm(centred, axis=1).max()


def load_outline(path, n: int = 1024) -> np.ndarray:
    """Load a shape file and return an (n, 2) array of normalised points."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    if suffix == ".svg":
        raw = _svg_outline(path)
    elif suffix in IMAGE_TYPES:
        raw = _image_outline(path)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")
    return normalise(resample(raw, n))
