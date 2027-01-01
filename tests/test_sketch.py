import numpy as np
import pytest

from app import sketch
from src.contour import load_outline


def stroke():
    a = np.linspace(0, 2 * np.pi, 80, endpoint=False)
    return list(zip(200 + 120 * np.cos(a), 200 + 60 * np.sin(a)))


def test_prepare_normalises():
    p = sketch.prepare(stroke())
    assert p.shape == (sketch.N, 2)
    assert np.linalg.norm(p, axis=1).max() == pytest.approx(1)


def test_tiny_scribble_rejected():
    with pytest.raises(ValueError):
        sketch.prepare([(1, 1)] * 20)


def test_live_siren_stops_at_total():
    net = sketch.LiveSiren(sketch.prepare(stroke()), steps=50)
    before = net.error()
    net.step(40)
    net.step(40)
    assert net.done == 50 and net.error() < before


def test_saved_svg_loads_back(tmp_path):
    p = sketch.prepare(stroke())
    f = tmp_path / "s.svg"
    f.write_text(sketch.to_svg(p))
    again = load_outline(f, sketch.N)
    assert np.abs(again - p).max() < 0.03
