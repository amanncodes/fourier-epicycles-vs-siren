"""Fourier epicycles: FFT of the outline, keeping the largest terms."""
import numpy as np

VALUES_PER_CIRCLE = 3  # frequency, plus the real and imaginary parts


def decompose(points: np.ndarray):
    """Return (frequencies, coefficients), sorted by circle radius, largest first."""
    z = points[:, 0] + 1j * points[:, 1]
    coeffs = np.fft.fft(z) / len(z)
    freqs = np.rint(np.fft.fftfreq(len(z), d=1 / len(z))).astype(int)
    order = np.argsort(-np.abs(coeffs), kind="stable")
    return freqs[order], coeffs[order]


def reconstruct(freqs, coeffs, t: np.ndarray, k: int) -> np.ndarray:
    """Evaluate the first k circles at times t (in [0, 1))."""
    z = np.exp(2j * np.pi * np.outer(t, freqs[:k])) @ coeffs[:k]
    return np.column_stack([z.real, z.imag])


def circles_for_budget(n_values: int) -> int:
    """How many circles fit in the same number of stored values."""
    return max(1, n_values // VALUES_PER_CIRCLE)
