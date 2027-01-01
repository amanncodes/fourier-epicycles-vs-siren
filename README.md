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

## v2: stress tests (first pass)

    python -m experiments.stress            # takes several minutes
    python -m experiments.stress --only gap30
    python -m experiments.corners

Median RMSE against the clean outline, 114 values each, 3 shapes x 3 seeds.
Fourier fits here use the 57 lowest frequencies, so only coefficients are stored.

| Condition | Fourier, plain least squares | Fourier, ridge | SIREN |
|---|---|---|---|
| clean | 0.0038 | 0.0038 | 0.0058 |
| 30% gap | diverges | 0.107 | 0.157 |
| 60% gap | diverges | 0.320 | 0.497 |
| noise 0.02 | 0.0072 | 0.0084 | 0.0076 |
| noise 0.05 | 0.0157 | 0.0135 | 0.0142 |
| uneven sampling | diverges | 0.0066 | 0.0234 |

Corners (star, clean):

| Method | RMSE near corners | RMSE elsewhere | Worst point |
|---|---|---|---|
| epicycles (largest 38) | 0.0043 | 0.0015 | 0.0153 |
| low-pass (57 lowest) | 0.0077 | 0.0028 | 0.0237 |
| SIREN | 0.0118 | 0.0059 | 0.0347 |

Reading these:

- Plain least squares is unusable when samples are missing or very uneven. The
  ridge (curvature) penalty fixes that and is the fair opponent.
- Ridge Fourier is ahead on gaps and uneven sampling. Under noise the three are
  close, and no method wins at both noise levels.
- Both methods are told each sample's position on the original outline, including
  the length of a gap. A real broken outline would not give this.
- omega0 and ridge strength are tuned per condition on generated shapes.
- Three shapes are too few for a general claim. The 100-shape run is still to do.

Results of the 100-shape run are in [FINDINGS.md](FINDINGS.md).

## v3: draw your own

    python -m app.draw

Drag in the first box to draw one closed shape. Epicycles appear at once, and the
SIREN trains while you watch. The slider changes the number of circles (38 matches
the SIREN's 114 values). "Save shape as SVG" lets you render a video of your
drawing with `python run.py <file>`. Needs Tkinter, included with the python.org
installers (on Ubuntu: `sudo apt install python3-tk`).

## v3: Mars scene

    python run_mars.py                # video in outputs/mars/mars.mp4

Draws the path of Mars as seen from Earth over the 32 years to January 2027, using
JPL's DE421 ephemeris (installed by `requirements.txt`, no download at run time).
Positions are projected onto the ecliptic plane and sampled evenly in time. The two
largest circles turn 17 and 32 times: the orbits of Mars and Earth. The path does
not close exactly (about 0.11 AU), which causes a little ringing at the ends.

## v3: text to drawing

    # PowerShell, once per window
    $env:GEMINI_API_KEY="your key"
    python -m app.text "a running horse"
    python -m app.text "a teapot" --compare

Gemini writes one closed SVG outline, saved in `shapes/generated/`, and epicycles
draw it. The default model is `gemini-3.8-flash`; change it with `--model` or the
`GEMINI_MODEL` variable. Free-tier prompts may be used by Google to improve its
products. Never commit your key.

## Web demo

    uvicorn web.server:app

Open http://127.0.0.1:8000. Set `GEMINI_API_KEY` first to enable prompts. Do not expose it publicly without rate limits: visitors would use your quota.
