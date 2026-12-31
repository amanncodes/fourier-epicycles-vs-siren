import numpy as np
import pytest
import torch

from src import fourier, metrics, siren
from src.contour import load_outline, resample

SVG = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">{}</svg>'


@pytest.fixture
def square_svg(tmp_path):
    f = tmp_path / "square.svg"
    f.write_text(SVG.format('<path d="M10 10 H90 V90 H10 Z"/>'))
    return f


def test_resample_is_even():
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    out = resample(square, 40)
    gaps = np.linalg.norm(np.diff(np.vstack([out, out[:1]]), axis=0), axis=1)
    assert np.allclose(gaps, 0.1)


def test_loaded_outline_is_normalised(square_svg):
    p = load_outline(square_svg, 256)
    assert p.shape == (256, 2)
    assert np.allclose(p.mean(axis=0), 0, atol=1e-9)
    assert np.linalg.norm(p, axis=1).max() == pytest.approx(1)


@pytest.mark.parametrize("element", [
    '<circle cx="50" cy="50" r="30"/>',
    '<rect x="10" y="20" width="60" height="40"/>',
    '<polygon points="10,10 90,20 50,90"/>',
])
def test_basic_svg_elements_load(tmp_path, element):
    f = tmp_path / "shape.svg"
    f.write_text(SVG.format(element))
    assert np.isfinite(load_outline(f, 128)).all()


def test_image_outline(tmp_path):
    import cv2

    img = np.full((200, 200), 255, np.uint8)
    cv2.circle(img, (100, 100), 60, 0, -1)
    f = tmp_path / "disc.png"
    cv2.imwrite(str(f), img)
    radii = np.linalg.norm(load_outline(f, 256), axis=1)
    assert radii.min() > 0.95


def test_all_terms_reconstruct_exactly(square_svg):
    p = load_outline(square_svg, 256)
    freqs, coeffs = fourier.decompose(p)
    t = np.arange(256) / 256
    assert metrics.rmse(p, fourier.reconstruct(freqs, coeffs, t, 256)) < 1e-10


def test_more_circles_never_hurt(square_svg):
    p = load_outline(square_svg, 256)
    freqs, coeffs = fourier.decompose(p)
    t = np.arange(256) / 256
    errors = [metrics.rmse(p, fourier.reconstruct(freqs, coeffs, t, k)) for k in (1, 4, 16, 64)]
    assert errors == sorted(errors, reverse=True)


@pytest.mark.parametrize("hidden, values, circles", [(8, 114, 38), (16, 354, 118)])
def test_equal_budget(hidden, values, circles):
    model = siren.Siren(hidden)
    assert sum(w.numel() for w in model.parameters()) == values == siren.n_parameters(hidden)
    assert fourier.circles_for_budget(values) == circles


def test_training_reduces_error():
    t = np.arange(128) / 128
    circle = np.column_stack([np.cos(2 * np.pi * t), np.sin(2 * np.pi * t)])
    torch.set_num_threads(1)
    out = siren.train(circle, hidden=8, steps=200, n_snapshots=10)
    assert out["snapshot_rmse"][-1] < 0.2 * out["snapshot_rmse"][0]
