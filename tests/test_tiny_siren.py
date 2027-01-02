import numpy as np
import torch

from app import sketch
from src import siren
from web.tiny_siren import TinySiren


def test_matches_pytorch_from_the_same_weights():
    torch.set_num_threads(1)
    t = np.arange(128) / 128
    shape = np.column_stack([np.cos(2 * np.pi * t), 0.5 * np.sin(4 * np.pi * t)])
    ref = sketch.LiveSiren(shape, steps=100)
    ref.x = siren.time_inputs(t)
    ref.model.double()
    ref.x, ref.y = ref.x.double(), torch.as_tensor(shape)
    ours = TinySiren(shape, steps=100)
    ours.x = ref.x.numpy()
    ours.params = [p.detach().numpy().copy() for p in ref.model.parameters()]
    for _ in range(40):
        ref.optim.zero_grad()
        ((ref.model(ref.x) - ref.y) ** 2).mean().backward()
        ref.optim.step()
        ref.schedule.step()
    ours.step(40)
    with torch.no_grad():
        assert np.allclose(ours.curve(), ref.model(ref.x).numpy(), atol=1e-6)
