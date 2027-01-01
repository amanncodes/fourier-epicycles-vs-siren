import numpy as np

from src import mars


def test_distance_stays_within_known_range():
    _, points = mars.load(512)
    r = np.linalg.norm(points, axis=1)
    assert 0.3 < r.min() < 0.45 and 2.5 < r.max() < 2.7


def test_two_largest_circles_are_the_two_orbits():
    _, points = mars.load(2048)
    freqs, coeffs = mars.fit(points)
    assert sorted(freqs[:2].tolist()) == [17, 32]
    radius = dict(zip(freqs[:2].tolist(), np.abs(coeffs[:2])))
    assert 1.4 < radius[17] < 1.6 and 0.9 < radius[32] < 1.1
