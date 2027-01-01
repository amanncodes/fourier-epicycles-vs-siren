# Findings (v2, first benchmark)

## Short answer

At 114 stored values, a Fourier fit matched or beat SIREN on typical (median) RMSE
in every condition tested, provided the Fourier side was fitted sensibly.

- **Clean outlines:** Fourier wins clearly. Ridge Fourier had lower RMSE than SIREN
  on 98 of 100 shapes.
- **Gaps:** ridge Fourier is usually better (87 of 100 shapes at 30%, 74 at 60%).
  At 60% both reconstructions are poor.
- **Uneven sampling:** ridge Fourier wins on all 100 shapes by RMSE.
- **Noise:** close. At sigma 0.02 SIREN beats ridge on 73 shapes, but plain least
  squares has a lower median RMSE than both. At sigma 0.05 ridge is best by a
  small margin.
- **Plain least squares fails** with gaps or uneven samples. Comparing SIREN only
  against it would have suggested a SIREN win that is not real.

## Setup

100 single-outline icons from Material Design Icons 7.4.47 (Pictogrammers), 3 seeds,
1024 samples per outline, shapes scaled to radius 1. Errors are against the clean
outline. Seeds are averaged per shape before taking medians. SIREN is 2-8-8-2,
4000 Adam steps. Least-squares Fourier uses the 57 lowest frequencies; epicycles
are the 38 largest FFT terms. omega0 and ridge strength were tuned per condition
on three generated shapes.

## Limits

- One size only (114 values). The 354-value size is untested here.
- Icons are mostly smooth, simple shapes. Natural outlines may behave differently.
- Both methods are told where each sample sits on the original outline, including
  gap lengths.
- SIREN got a small tuning search (omega0 only). Learning rate, steps and depth
  were fixed.
- Three tuning shapes is a small set.
- ReLU and Fourier-feature networks are not yet compared.

## Results

### Median rmse

| Condition | epicycles | fourier_ls | fourier_ridge | siren | SIREN beats ridge |
|---|---|---|---|---|---|
| clean | 0.004949 | 0.004445 | 0.004445 | 0.006189 | 2 of 100 |
| gap30 | n/a | 8.863e+07 | 0.158 | 0.2758 | 13 of 100 |
| gap60 | n/a | 1.302e+09 | 0.438 | 0.6049 | 26 of 100 |
| noise02 | 0.01011 | 0.007957 | 0.009827 | 0.008836 | 73 of 100 |
| noise05 | 0.02515 | 0.01744 | 0.01489 | 0.01574 | 22 of 100 |
| uneven | n/a | 9.28 | 0.01148 | 0.08322 | 0 of 100 |

### Median chamfer

| Condition | epicycles | fourier_ls | fourier_ridge | siren | SIREN beats ridge |
|---|---|---|---|---|---|
| clean | 0.003419 | 0.00272 | 0.002719 | 0.003984 | 1 of 100 |
| gap30 | n/a | 1.398e+07 | 0.03576 | 0.05617 | 11 of 100 |
| gap60 | n/a | 3.863e+08 | 0.1173 | 0.1269 | 39 of 100 |
| noise02 | 0.005894 | 0.005133 | 0.00601 | 0.005541 | 61 of 100 |
| noise05 | 0.01164 | 0.01018 | 0.009062 | 0.009305 | 28 of 100 |
| uneven | n/a | 1.265 | 0.004618 | 0.01101 | 1 of 100 |

### Median hausdorff

| Condition | epicycles | fourier_ls | fourier_ridge | siren | SIREN beats ridge |
|---|---|---|---|---|---|
| clean | 0.02119 | 0.02011 | 0.02011 | 0.02811 | 1 of 100 |
| gap30 | n/a | 3.945e+08 | 0.3365 | 0.4476 | 19 of 100 |
| gap60 | n/a | 4.114e+09 | 0.6273 | 0.7158 | 41 of 100 |
| noise02 | 0.02628 | 0.02619 | 0.04059 | 0.0316 | 98 of 100 |
| noise05 | 0.05752 | 0.0395 | 0.04814 | 0.04433 | 73 of 100 |
| uneven | n/a | 50.03 | 0.06044 | 0.1767 | 3 of 100 |

## Reproduce

    python -m experiments.dataset
    python -m experiments.benchmark
