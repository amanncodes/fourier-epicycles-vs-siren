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


def lowest_frequencies(k: int) -> np.ndarray:
    """0, 1, -1, 2, -2, ... (k of them)."""
    n = np.arange(k)
    return np.where(n % 2 == 1, (n + 1) // 2, -(n // 2))


def lstsq_fit(t: np.ndarray, points: np.ndarray, k: int, ridge: float = 0.0):
    """Least-squares fit of the k lowest frequencies to samples at any times t.

    ridge > 0 penalises high frequencies by f**4 (a curvature penalty), which
    stops the curve swinging wildly where there is no data.
    Returns (frequencies, coefficients) for use with reconstruct().
    """
    freqs = lowest_frequencies(k)
    a = np.exp(2j * np.pi * np.outer(t, freqs))
    z = points[:, 0] + 1j * points[:, 1]
    if ridge > 0:
        penalty = np.sqrt(ridge * len(t)) * np.diag(freqs.astype(float) ** 2)
        a = np.vstack([a, penalty])
        z = np.concatenate([z, np.zeros(k)])
    coeffs = np.linalg.lstsq(a, z, rcond=None)[0]
    return freqs, coeffs
