# AwesomePKF

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23081320.svg)](https://doi.org/10.5281/zenodo.23081320)

This repository contains a set of programs illustrating the **Pairwise Kalman Filter (PKF)**, a generalization of the classical Kalman Filter, extended to non-linear models. It includes several variants of non-linear filters:

- **Extended Pairwise Kalman Filter (EPKF)**
- **Unscented Pairwise Kalman Filter (UPKF)**, with multiple variants depending on the choice of sigma points
- **Pairwise Particle Filter (PPF)**

together with the classic (non-pairwise) **Unscented Kalman Filter (UKF)** and **Particle Filter (PF)** as baselines.

For offline post-processing it provides the **Linear Pairwise Kalman Smoother (PKS)** — a backward pass on the joint `(X, Y)` Markov chain, available in **six equivalent variants** selectable via `method=`: `RTS` (default), `BF` (Bryson-Frazier), `MBF` (Modified Bryson-Frazier), `MF` (Mayne-Fraser two-filter, alias `2F`), `DWY` (Desai-Weinert-Yusypchuk backward filter) and `VAR` (variational / lifted block-tridiagonal). All return the same estimate on the linear-Gaussian model (Geng et al., 2023); `VAR` additionally exposes the lag-one cross-covariance `Mk_smooth`.

---

## Papers

This library is the reference implementation for two companion papers on Gaussian pairwise Markov models:

1. **Smoothing, Learning, and Testing the Gaussian Pairwise Markov Model** — the six equivalent linear smoothers, learning the couple coefficients (back-action `A_xy`, observation memory `A_yy`) by partial EM, and a likelihood-ratio test for measurement back-action. *Reproduce it with* [`experiments/`](experiments/) (Figs. 1–11, Tables I–V) and tutorials [`07`](notebooks/tutorial_07_smoothers.ipynb), [`09`](notebooks/tutorial_09_linear_smoothers.ipynb), [`10`](notebooks/tutorial_10_learning_and_testing.ipynb).
2. **Nonlinear Extensions of the Gaussian Pairwise Kalman Filter** (EPKF / UPKF; [hal-05645741](https://hal.science/hal-05645741)). *Reproduce it with* the scripts of [`experiments/paper_tsp/`](experiments/paper_tsp/) (Sections 4–5, Appendix E) and tutorials [`02`](notebooks/tutorial_02_nonlinear_models.ipynb), [`05`](notebooks/tutorial_05_new_model_lotkavolterra.ipynb).

See [`experiments/README.md`](experiments/README.md) for exact commands, expected numbers, and runtimes.

---

## Documentation

**Full documentation: <https://sderrode.github.io/awesomepkf/>** — installation, quick start, the
[filters and smoothers](https://sderrode.github.io/awesomepkf/guide/filters/), [parameter learning](https://sderrode.github.io/awesomepkf/guide/learning/),
the [model catalogue](https://sderrode.github.io/awesomepkf/models/), the [command-line tools](https://sderrode.github.io/awesomepkf/cli/),
[paper reproduction](https://sderrode.github.io/awesomepkf/reproducibility/) and the [API reference](https://sderrode.github.io/awesomepkf/api/).
Its sources are in [`apidoc/`](apidoc/) (build locally with `pip install -e ".[docs]"` and `mkdocs serve`).

---

## Installation

```bash
pip install awesomepkf
```

Python >= 3.10 (tested on 3.10 to 3.14). The package is imported as `awesomepkf`
(`from awesomepkf import Linear_PKF`). Before 2.18.0 it was imported as `prg`: that name still
works, with a deprecation warning, and will be removed in 3.0.

From source, with the test dependencies:

```bash
git clone https://github.com/SDerrode/awesomepkf.git
cd awesomepkf
pip install -e ".[dev]"
```

---

## Quick Start

```python
from awesomepkf import ModelFactoryNonLinear, NonLinear_UPKF, ParamNonLinear

model = ModelFactoryNonLinear.create("model_x1_y1_pairwise")
p = model.get_params().copy()
dim_x, dim_y = p.pop("dim_x"), p.pop("dim_y")
param = ParamNonLinear(0, dim_x, dim_y, **p)

results = NonLinear_UPKF(param, sigmaSet="wan2000", sKey=42).process_N_data(N=1000)
# each tuple: (k, x_true, y_obs, X_predict, X_update)
```

Or with the command-line tools installed with the package:

```bash
awesomepkf-simulate --N 2000 --linear-model-name "model_x1_y1_AQ_pairwise" --data-filename "testL.csv" --s-key 303
awesomepkf-pkf      --linear-model-name "model_x1_y1_AQ_pairwise" --data-filename "testL.csv" --plot
```

See the [quick start](https://sderrode.github.io/awesomepkf/quickstart/) for simulation, EPKF / UPKF / PPF filtering and
smoothing step by step.

---

## Tutorials

Ten Jupyter notebooks in [`notebooks/`](notebooks/), from a first linear filter
([`01`](notebooks/tutorial_01_getting_started.ipynb)) to nonlinear models, sigma points,
particle filters, smoothers and learning and testing the couple structure
([`10`](notebooks/tutorial_10_learning_and_testing.ipynb)); they are listed in the
[documentation](https://sderrode.github.io/awesomepkf/tutorials/).

---

## Paper reproduction

The reproduction scripts live in [`experiments/`](experiments/), outside the installed
package: [`experiments/paper_tsp/`](experiments/paper_tsp/) for the nonlinear-extensions paper
(Sections 4 and 5, Appendix E), and the top level of `experiments/` for the smoothing / learning
/ testing works. See [`experiments/README.md`](experiments/README.md) and the
[documentation](https://sderrode.github.io/awesomepkf/reproducibility/).

The simulation experiments of Section 4 and the experiment of the smoothing letter can also be rerun from an
AI agent through [markov-ts](https://github.com/SDerrode/markov-ts) (`pkf_reproduce_tsp`, `pkf_reproduce_spl`).

---

## Use with an AI agent

[markov-ts](https://github.com/SDerrode/markov-ts) is an MCP server that lets an AI agent (Claude, or any MCP
client) drive awesomePKF in natural language: simulate a pairwise model, compare filters over several seeds,
smooth, test for measurement back-action, and reproduce the experiments of the papers, with figures.

```bash
pip install "markov-ts[pkf]"
claude mcp add markov-ts -- markov-ts
```

With Claude Code, also copy [`CLAUDE.md`](https://github.com/SDerrode/markov-ts/blob/main/examples/CLAUDE.md)
into the folder you work from, so that questions on the papers go to markov-ts rather than to local files or
the web.

Example questions:

- *"Compare EPKF, UPKF and PPF on the Lotka-Volterra pairwise model over 5 seeds."*
- *"Is there a back-action of the observation on the state in this series?"*
- *"Reproduce the back-action experiment (coupling b) of the TSP paper."*

See the [markov-ts README](https://github.com/SDerrode/markov-ts#readme) for the full list of capabilities.

---

## Citation

Please cite the software (concept DOI [10.5281/zenodo.23081320](https://doi.org/10.5281/zenodo.23081320),
or the DOI of the version you used) and the companion paper; see [`CITATION.cff`](CITATION.cff)
and the [citation page](https://sderrode.github.io/awesomepkf/citation/).

---

## License

Copyright © 2025-2026 Stéphane Derrode.

Distributed under the **GNU Affero General Public License v3.0 or later** (AGPL-3.0-or-later): you can
redistribute it and/or modify it under the terms of the AGPL as published by the Free Software Foundation,
either version 3 of the License, or (at your option) any later version. See [`LICENSE`](LICENSE).
