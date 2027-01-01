"""Where Mars is relative to Earth, from JPL's DE421 ephemeris (1900 to 2050)."""
import de421
import numpy as np
from jplephem import Ephemeris

from src import fourier

YEAR = 365.25
J2000 = 2451545.0
OBLIQUITY = np.radians(23.43928)
END = 2461406.5  # 1 January 2027


def geocentric_mars(jd: np.ndarray) -> np.ndarray:
    """(n, 2) positions in AU, projected onto the ecliptic plane, Earth at (0, 0)."""
    eph = Ephemeris(de421)
    earth = eph.position("earthmoon", jd) - eph.position("moon", jd) / (1 + eph.EMRAT)
    rel = (eph.position("mars", jd) - earth) / eph.AU  # equatorial x, y, z
    x = rel[0]
    y = rel[1] * np.cos(OBLIQUITY) + rel[2] * np.sin(OBLIQUITY)
    return np.column_stack([x, y])


def best_window(end: float = END, years=(31.5, 32.5)) -> float:
    """Length in days that brings the path closest to closing on itself.

    The FFT treats the samples as one loop, so a smaller jump means less ringing.
    Near 32 years Mars has made about 17 orbits and Earth 32.
    """
    lengths = np.arange(years[0] * YEAR, years[1] * YEAR, 1.0)
    gaps = np.linalg.norm(geocentric_mars(end - lengths) - geocentric_mars(np.array([end])), axis=1)
    return float(lengths[np.argmin(gaps)])


def load(n: int = 4096):
    """Return (julian_dates, points), evenly spaced in TIME, not arc length."""
    days = best_window()
    jd = END - days + days * np.arange(n) / n
    return jd, geocentric_mars(jd)


def fit(points):
    return fourier.decompose(points)


def year_of(jd: float) -> float:
    return 2000 + (jd - J2000) / YEAR
