# Fourier Epicycles vs SIREN

Draws one outline two ways, with Fourier epicycles and with a SIREN, at the same
number of stored values, and renders a Manim video comparing them.

## Setup

Python 3.10+, plus ffmpeg, Cairo and Pango for Manim. LaTeX is not needed.

    # Ubuntu:  sudo apt install ffmpeg libcairo2-dev libpango1.0-dev pkg-config python3-dev
    # macOS:   brew install ffmpeg cairo pango pkg-config
    python -m venv .venv
    source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

## Run

    python run.py shapes/heart.svg

The video is written to `outputs/heart/comparison.mp4`, with the numbers in
`summary.json` beside it. Any SVG or silhouette image works. For SVGs with several
paths, the longest continuous one is used.

| Option | Default | Meaning |
|---|---|---|
| `--hidden` | 8 | SIREN width. 8 gives 114 values (38 circles), 16 gives 354 (118) |
| `--omega0` | 12 | SIREN frequency |
| `--steps` | 4000 | Training steps |
| `--quality` | m | `l` 480p draft, `m` 720p, `h` 1080p |
| `--no-render` | off | Fit and report only |

## Results so far (RMSE, shape scaled to radius 1, seed 0)

| Shape | Values | Epicycles | SIREN |
|---|---|---|---|
| heart | 114 | 0.0022 | 0.0035 |
| star | 114 | 0.0025 | 0.0078 |
| fish | 114 | 0.0054 | 0.0059 |
| heart | 354 | 0.0004 | 0.0014 |
| star | 354 | 0.0008 | 0.0036 |
| fish | 354 | 0.0010 | 0.0027 |

Caveats:

- ω₀ = 12 was picked by trying 3, 5, 8, 12 and 30 on these three shapes, so it is
  tuned on the test data. At 354 values, `--omega0 30` did better than 12 on the
  star and fish, though still behind epicycles.
- One seed only. v2 should use several.
- Keeping the largest K terms is optimal among K-term Fourier sums. That does not
  by itself prove epicycles must beat a SIREN, so the comparison is still a test.

## Tests

    python -m pytest
