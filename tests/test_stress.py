import numpy as np
import pytest
import torch

from experiments import corruptions
from src import fourier, metrics, siren


def circle(n=256):
    a = 2 * np.pi * np.arange(n) / n
    return np.column_stack([np.cos(a), np.sin(a)])


def test_lowest_frequencies():
    assert fourier.lowest_frequencies(5).tolist() == [0, 1, -1, 2, -2]


def test_lstsq_recovers_circle_from_partial_data():
    p = circle()
    t = np.arange(256) / 256
    freqs, coeffs = fourier.lstsq_fit(t[:180], p[:180], 5)
    assert np.allclose(fourier.reconstruct(freqs, coeffs, t, 5), p)


def test_gap_removes_requested_fraction():
    t, p = corruptions.gap(circle(), np.random.default_rng(0), 0.3)
    assert len(t) == len(p) == 256 - 77


def test_uneven_samples_are_unique_and_sorted():
    t, _ = corruptions.uneven(circle(1024), np.random.default_rng(0))
    assert len(t) == 256 and np.all(np.diff(t) > 0)


def test_curve_distances():
    a = circle()
    assert metrics.chamfer(a, a) < 1e-6
    assert metrics.hausdorff(a, a * 1.5) == pytest.approx(0.5, abs=1e-3)


def test_batched_training_matches_single():
    torch.set_num_threads(1)
    t = np.arange(64) / 64
    shapes = [circle(64), circle(64) * [1, 0.5]]
    batched = siren.fit_batch(np.stack([t, t]), np.stack(shapes), t, steps=50)
    for shape, out in zip(shapes, batched):
        assert np.allclose(siren.predict(siren.fit(t, shape, steps=50), t), out, atol=1e-3)
