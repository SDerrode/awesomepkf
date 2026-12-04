# awesomepkf

[![PyPI](https://img.shields.io/pypi/v/awesomepkf)](https://pypi.org/project/awesomepkf/)
[![Python](https://img.shields.io/pypi/pyversions/awesomepkf)](https://pypi.org/project/awesomepkf/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23081320.svg)](https://doi.org/10.5281/zenodo.23081320)
[![License: AGPL v3+](https://img.shields.io/badge/license-AGPL--3.0--or--later-blue)](https://github.com/SDerrode/awesomepkf/blob/main/LICENSE)

**awesomepkf** is a Python library for state estimation on **Gaussian pairwise Markov models**,
where the couple \((X_n, Y_n)\) — hidden state and observation — is jointly Markov. This is
strictly more general than the classical hidden Markov / state-space model (Markov in \(X\)
alone): the observation may drive the state (*back-action*) and may have memory.

The library provides:

| Family | Linear | Nonlinear |
|---|---|---|
| **Pairwise filters** | PKF (exact) | EPKF (extended), UPKF (unscented, four sigma-point sets), PPF (particle) |
| **Classical baselines** | — | UKF, bootstrap PF |
| **Pairwise smoothers** | PKS in six equivalent variants (RTS, BF, MBF, MF/2F, DWY, VAR) | EPKS, UPKS, PPS |
| **Learning** | method of moments (scalar PMM), partial EM for the noise, partial EM for the couple dynamics + back-action likelihood-ratio test | — |

plus a [catalogue of ready-to-use models](models.md), [command-line tools](cli.md) and the
[scripts that reproduce the companion papers](reproducibility.md).

!!! info "Approximations"
    In the linear-Gaussian case PKF and PKS are exact. In the general nonlinear case the optimal
    filter and smoother have no closed form: EPKF, UPKF, PPF and their smoothers are
    approximations (linearisation, sigma points, particles).

## Where to start

- [Installation](installation.md) — `pip install awesomepkf` (Python 3.10–3.14).
- [Quick start](quickstart.md) — simulate a pairwise model, filter it with EPKF / UPKF / PPF, smooth it.
- [Filters and smoothers](guide/filters.md) — what each estimator does and how to choose.
- [API reference](api/index.md) — generated from the docstrings.
- [Citation](citation.md) — how to cite the software and the papers.

## Part of a family of libraries

awesomepkf is one of four libraries on pairwise and triplet Markov chains by the same
authors: **pmmforecast** (forecasting a real continuous series with a pairwise Markov model),
**awesomePKF** (multivariate and nonlinear pairwise filtering and smoothing — this library),
**awesomePMC** (discrete-state pairwise Markov chains, copulas, classification) and
**awesomeTMC** (triplet / jump Markov systems, regime switching).

## License

Copyright © 2025-2026 Stéphane Derrode. Distributed under the
[GNU Affero General Public License v3.0 or later](https://github.com/SDerrode/awesomepkf/blob/main/LICENSE).
