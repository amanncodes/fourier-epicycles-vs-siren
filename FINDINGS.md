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

## Network comparison

Does SIREN do well because of its sine activations? Partly.

- **Clean and noisy outlines:** yes. SIREN's median RMSE is far lower than ReLU's
  or Fourier features' (clean: 0.0062 against 0.032 and 0.027).
- **Gaps and uneven sampling:** no. ReLU had lower median RMSE than SIREN at both
  gap sizes, and both other networks beat SIREN on uneven samples. Ridge Fourier
  still beat all three.
- **Frequencies (star):** all three networks learn low frequencies first. SIREN
  goes on to fit more of the low and middle range. Run
  `python -m experiments.frequency_view` for the picture.

Sizes: ReLU 2-8-8-2 (114 values); Fourier features with 4 random frequencies and
8-6-6-2 (110 values, the random matrix regenerated from the seed). Tuned per
condition on the same three generated shapes: learning rate for ReLU, frequency
scale for Fourier features, omega0 for SIREN. For gaps, Fourier features and
SIREN both chose the smallest setting searched, so a wider search might help them.

Corners (star, clean):

| Method | RMSE near corners | RMSE elsewhere | Worst point |
|---|---|---|---|
| epicycles (largest 38) | 0.0043 | 0.0015 | 0.0153 |
| low-pass (57 lowest) | 0.0077 | 0.0028 | 0.0237 |
| SIREN | 0.0118 | 0.0059 | 0.0347 |
| ReLU | 0.0143 | 0.0073 | 0.0335 |
| Fourier features | 0.0160 | 0.0103 | 0.0563 |

### Median rmse

| Condition | fourier_ridge | siren | relu | fourier_features |
|---|---|---|---|---|
| clean | 0.004445 | 0.006189 | 0.03213 | 0.02723 |
| gap30 | 0.158 | 0.2758 | 0.2416 | 0.2641 |
| gap60 | 0.438 | 0.6049 | 0.5523 | 0.6609 |
| noise02 | 0.009827 | 0.008836 | 0.03247 | 0.02627 |
| noise05 | 0.01489 | 0.01574 | 0.03738 | 0.02941 |
| uneven | 0.01148 | 0.08322 | 0.04755 | 0.0424 |

### Median chamfer

| Condition | fourier_ridge | siren | relu | fourier_features |
|---|---|---|---|---|
| clean | 0.002719 | 0.003984 | 0.01825 | 0.0153 |
| gap30 | 0.03576 | 0.05617 | 0.05821 | 0.08016 |
| gap60 | 0.1173 | 0.1269 | 0.1696 | 0.2183 |
| noise02 | 0.00601 | 0.005541 | 0.01893 | 0.01536 |
| noise05 | 0.009062 | 0.009305 | 0.02161 | 0.01703 |
| uneven | 0.004618 | 0.01101 | 0.02336 | 0.02048 |

### Median hausdorff

| Condition | fourier_ridge | siren | relu | fourier_features |
|---|---|---|---|---|
| clean | 0.02011 | 0.02811 | 0.09687 | 0.08743 |
| gap30 | 0.3365 | 0.4476 | 0.4486 | 0.4673 |
| gap60 | 0.6273 | 0.7158 | 0.817 | 0.9919 |
| noise02 | 0.04059 | 0.0316 | 0.1058 | 0.08906 |
| noise05 | 0.04814 | 0.04433 | 0.1091 | 0.08999 |
| uneven | 0.06044 | 0.1767 | 0.1428 | 0.1335 |

## Reproduce

    python -m experiments.dataset
    python -m experiments.benchmark
    python -m experiments.compare_networks
