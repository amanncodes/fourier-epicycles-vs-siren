<div align="center">

# Fourier Epicycles vs SIREN

**Circles riding on circles, or a small neural network: which redraws a shape better with the same storage?**

### [▶ Try the live demo](https://fourier-vs-siren.onrender.com/)

![Both methods tracing a fish](docs/demo.gif)

</div>

> The demo runs on a free server. It sleeps when idle, so the first visit can take a while.

## Contents

[Answer](#the-answer) · [Demo](#the-demo) · [How it works](#how-it-works) · [Theory](#theory) · [Results](#results) · [Mars](#mars-where-epicycles-came-from) · [Glossary](#glossary) · [Run](#run-it-yourself) · [Deploy](#deploy) · [Limits](#limits-and-next-steps)

## The answer

At **114 stored numbers**, a sensibly fitted Fourier series matched or beat SIREN on median RMSE in every condition tested (100 icons, 3 seeds). Noise was the closest contest.

## The demo

| Start: you choose | Preset |
|---|---|
| ![Start screen](docs/start.png) | ![Fish preset](docs/preset.png) |
| **Draw your own** | **How it works** |
| ![A drawn shape](docs/draw.png) | ![Formulae panel](docs/how.png) |

- Draw a loop, describe a shape for Google Gemini, or pick a preset.
- The slider changes the number of circles. 38 is the fair comparison.
- A console shows what is happening, and a status light shows whether Gemini is reachable.

## How it works

```mermaid
flowchart LR
  subgraph Input
    P[Preset or SVG]
    D[Drawing]
    G[Text prompt → Gemini → SVG path]
  end
  Input --> R[Resample by arc length, centre, scale]
  R --> F[FFT: keep the K largest circles]
  R --> S[Train SIREN by gradient descent]
  F --> C[Reconstruct, measure error, animate]
  S --> C
```

On the website:

```mermaid
sequenceDiagram
  Browser->>FastAPI: POST /api/fit
  FastAPI-->>Browser: progress messages (streamed)
  opt text prompt
    FastAPI->>Gemini: describe the outline
    Gemini-->>FastAPI: SVG path, validated
  end
  FastAPI-->>Browser: circles and training snapshots
  Browser->>Browser: animate on canvas
```

The Gemini key stays on the server. The site trains the network in NumPy ([web/tiny_siren.py](web/tiny_siren.py)), tested against PyTorch, so the server needs no PyTorch. Presets are precomputed.

## Theory

### The outline
$N$ points are placed at equal arc-length steps, centred, and scaled so the farthest is at radius 1. Each is a complex number $z_n = x_n + i y_n$, visited at time $t_n = n/N$.

### Fourier epicycles

$$c_f = \frac{1}{N}\sum_{n=0}^{N-1} z_n\, e^{-2\pi i f n/N}, \qquad \hat z(t) = \sum_{f\in S_K} c_f\, e^{2\pi i f t}$$

Each term is a circle of radius $|c_f|$, starting angle $\arg c_f$, turning $f$ times per loop. $S_K$ holds the $K$ largest.

**Why largest first?** By Parseval's theorem, the squared error equals the sum of what you drop:

$$\frac1N\sum_n |z_n-\hat z(t_n)|^2 = \sum_{f\notin S_K} |c_f|^2$$

So this is the best $K$-term Fourier sum. It says nothing about neural networks, which is why the comparison is worth running.

### SIREN
A network with sine activations (Sitzmann et al., 2020). Its input $u=(\cos 2\pi t, \sin 2\pi t)$ makes the curve close by itself.

$$h_1=\sin\!\big(\omega_0(W_1u+b_1)\big),\quad h_2=\sin\!\big(\omega_0(W_2h_1+b_2)\big),\quad \hat p = W_3h_2+b_3$$

It minimises $\mathcal L = \frac{1}{2N}\sum_n \lVert \hat p_n - p_n\rVert^2$ with the Adam optimiser and a cosine learning-rate schedule.

### A fair budget

| Model | Stored numbers |
|---|---|
| $K$ epicycles | $3K$ (frequency, real part, imaginary part) |
| 2-h-h-2 SIREN | $h^2+6h+2$ |

With $h=8$ both come to 114 ($K=38$).

### Gaps and uneven samples
A plain FFT needs even samples, so the Fourier side is fitted by least squares with a curvature penalty over $M$ samples:

$$\min_c \sum_{j=1}^{M}\Big|z_j-\sum_f c_f e^{2\pi i f t_j}\Big|^2 + \lambda M\sum_f f^4|c_f|^2$$

These fits use the 57 lowest frequencies, which need no stored frequency (2 numbers each).

### Error measures
- **RMSE:** $\sqrt{\frac1N\sum_n\lVert\hat p_n-p_n\rVert^2}$, matched point to point.
- **Chamfer:** mean distance to the nearest point on the other curve, both ways.
- **Hausdorff:** the worst such distance.

## Results

Median RMSE over 100 icons (lower is better). Full tables and caveats are in [FINDINGS.md](FINDINGS.md).

| Condition | Best Fourier | SIREN | ReLU | Fourier features |
|---|---|---|---|---|
| Clean | **0.0044** | 0.0062 | 0.032 | 0.027 |
| 30% gap | **0.158** | 0.276 | 0.242 | 0.264 |
| 60% gap | **0.438** | 0.605 | 0.552 | 0.661 |
| Noise σ=0.02 | **0.0080** | 0.0088 | 0.032 | 0.026 |
| Noise σ=0.05 | **0.0149** | 0.0157 | 0.037 | 0.029 |
| Uneven sampling | **0.0115** | 0.083 | 0.048 | 0.042 |

- Sine activations matter on clean and noisy outlines, but not with gaps or uneven samples.
- Plain least squares diverges on damaged data. Using it as the only baseline would have shown a false SIREN win.
- "Best Fourier" is whichever of plain or penalised least squares did better in that row.

## Mars: where epicycles came from

Seen from Earth, Mars sometimes loops backwards. Two circles, turning 17 and 32 times in 32 years, already give the pattern: they are the orbits of Mars and Earth. Data: JPL DE421.

![Mars drawn by epicycles](docs/mars.gif)

[Full video](web/static/mars.mp4)

## Glossary

| Term | Plain meaning |
|---|---|
| Epicycle | A circle whose centre rides on another circle |
| Fourier transform | Splits a signal into rotations of different speeds |
| FFT | A fast way to compute it |
| Frequency | Turns per loop; the sign gives the direction |
| Neural network | Layers of adjustable weights and simple non-linear functions |
| SIREN | A network that uses sine as that function |
| ω₀ | SIREN's frequency scale: higher gives finer detail and more wiggle |
| Gradient descent, Adam | Repeatedly nudging weights to reduce the error |
| Regularisation (ridge) | A penalty that discourages wild curves |
| Overfitting | Copying the noise along with the shape |
| Gibbs effect | Ripples near sharp corners when the series is cut short |
| Seed | A number that fixes the random choices |

## Run it yourself

Python 3.10+. Manim also needs Cairo and Pango on Linux and macOS.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

| Command | What it does |
|---|---|
| `uvicorn web.server:app` | Website at http://127.0.0.1:8000 |
| `python run.py shapes/heart.svg` | Comparison video |
| `python -m app.draw` | Desktop drawing app |
| `python -m app.text "a teapot"` | Text to drawing (needs `GEMINI_API_KEY`) |
| `python run_mars.py` | Mars video |
| `python -m experiments.dataset` | Download the 100 icons |
| `python -m experiments.benchmark` | 100-shape benchmark |
| `python -m experiments.compare_networks` | ReLU and Fourier-feature comparison |
| `python -m experiments.frequency_view` | Which frequencies each network learns |
| `python -m pytest` | Tests |

### Layout

```text
src/          outline loading, Fourier, SIREN, networks, metrics, Mars
scenes/       Manim animations
experiments/  benchmarks and stress tests
app/          desktop drawing and text-to-drawing
web/          FastAPI demo
```

## Deploy

1. Push to GitHub.
2. On Render choose **New > Blueprint** and pick the repo; it reads `render.yaml`.
3. Enter `GEMINI_API_KEY`.

Prompts are limited to 5 per visitor per 10 minutes and 100 per day (`DAILY_PROMPTS`). The counters reset on restart.

## Limits and next steps

- The benchmark uses one model size and mostly simple icons.
- Both methods are told where each sample sits on the outline, including gap lengths.
- SIREN had a small tuning search (ω₀ only).
- Ideas: a shape classifier on Fourier coefficients, shape morphing, a hypernetwork that predicts SIREN weights.

## Credits

[Material Design Icons](https://pictogrammers.com/library/mdi/) · JPL DE421 · Sitzmann et al., *Implicit Neural Representations with Periodic Activation Functions* (2020)

<div align="center">

Made by [amanncodes](https://github.com/amanncodes) <img src="https://github.com/amanncodes.png?size=48" width="24" alt="">

</div>
