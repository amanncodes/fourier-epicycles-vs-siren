"""The 2-8-8-2 SIREN in plain NumPy, so the website does not need PyTorch.

Same maths as src/siren.py: sine layers, mean squared error, Adam and a cosine
learning-rate schedule. Gradients are written out by hand.
"""
import numpy as np

HIDDEN, OMEGA0, LR = 8, 12.0, 1e-2
BUDGET = HIDDEN**2 + 6 * HIDDEN + 2


class TinySiren:
    def __init__(self, points, steps=2000, seed=0):
        n = len(points)
        angle = 2 * np.pi * np.arange(n) / n
        self.x = np.column_stack([np.cos(angle), np.sin(angle)])
        self.y = np.asarray(points, dtype=float)
        self.total, self.done = steps, 0
        rng = np.random.default_rng(seed)
        u = lambda bound, *shape: rng.uniform(-bound, bound, shape)
        h, b = HIDDEN, np.sqrt(6 / HIDDEN) / OMEGA0
        # Weights and biases in the order W1, b1, W2, b2, W3, b3.
        self.params = [u(0.5, h, 2), u(0.7, h), u(b, h, h), u(0.35, h), u(b, 2, h), u(0.35, 2)]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]

    def _forward(self):
        w1, b1, w2, b2, w3, b3 = self.params
        z1 = self.x @ w1.T + b1
        a1 = np.sin(OMEGA0 * z1)
        z2 = a1 @ w2.T + b2
        a2 = np.sin(OMEGA0 * z2)
        return z1, a1, z2, a2, a2 @ w3.T + b3

    def gradients(self):
        _, _, w2, _, w3, _ = self.params
        z1, a1, z2, a2, out = self._forward()
        d_out = 2 * (out - self.y) / out.size
        d2 = (d_out @ w3) * OMEGA0 * np.cos(OMEGA0 * z2)
        d1 = (d2 @ w2) * OMEGA0 * np.cos(OMEGA0 * z1)
        return [d1.T @ self.x, d1.sum(0), d2.T @ a1, d2.sum(0), d_out.T @ a2, d_out.sum(0)]

    def step(self, count):
        for _ in range(min(count, self.total - self.done)):
            grads = self.gradients()
            low = LR / 100
            lr = low + (LR - low) * (1 + np.cos(np.pi * self.done / self.total)) / 2
            self.done += 1
            for p, g, m, v in zip(self.params, grads, self.m, self.v):
                m += 0.1 * (g - m)
                v += 0.001 * (g * g - v)
                p -= lr * (m / (1 - 0.9**self.done)) / (np.sqrt(v / (1 - 0.999**self.done)) + 1e-8)

    def curve(self):
        return self._forward()[-1]

    def error(self):
        return float(np.sqrt(((self.curve() - self.y) ** 2).sum(1).mean()))
