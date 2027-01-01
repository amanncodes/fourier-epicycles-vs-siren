import numpy as np
import pytest
import torch

from src import networks


@pytest.mark.parametrize("kind, values", [("relu", 114), ("fourier_features", 110)])
def test_sizes_and_training(kind, values):
    torch.set_num_threads(1)
    assert networks.n_parameters(kind) == values
    t = np.arange(64) / 64
    circle = np.column_stack([np.cos(2 * np.pi * t), np.sin(2 * np.pi * t)])
    out = networks.fit_batch(kind, t[None], circle[None], t, sigma=0.5, steps=600)
    assert out.shape == (1, 64, 2)
    assert np.sqrt(((out[0] - circle) ** 2).sum(1).mean()) < 0.2
