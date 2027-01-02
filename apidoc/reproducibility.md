# Paper reproduction

awesomepkf is the reference implementation of several papers on Gaussian pairwise Markov models.
Their reproduction scripts live in the
[`experiments/`](https://github.com/SDerrode/awesomepkf/tree/main/experiments) directory of the
repository, **outside the installed package**: run them from a clone, from the repository root.

```bash
git clone https://github.com/SDerrode/awesomepkf.git
cd awesomepkf
pip install -e .
```

The scripts import only the public library and are deterministic; their default parameters are
the published ones, except for the TSP scripts (see the note below).

## Nonlinear extensions of the Gaussian pairwise Kalman filter (TSP)

C. Fernandes, Z. Bouyahia, S. Derrode, *Nonlinear extensions of the Gaussian pairwise Kalman
filter*, preprint submitted to IEEE Transactions on Signal Processing,
[hal-05645741](https://hal.science/hal-05645741). Scripts in
[`experiments/paper_tsp/`](https://github.com/SDerrode/awesomepkf/tree/main/experiments/paper_tsp);
all figures are written to `papier_NonLinearPKF/figures/`.

Since version 2.20.1 these scripts no longer print the UPKF values of the preprint, for two reasons. The UPKF
and the UKF run with `alpha = 1` (every sigma-point weight is then zero or positive) instead of 0.25, and the
Section 5 filters start from the training mean instead of the first test pair. On the S&P 500 data, the MSE of
the UPKF is 1.2299 instead of 1.4034. The tag `v2.18.1` gives the tables of the preprint.

### Section 4 — simulation results

| Script | Reproduces |
|---|---|
| `run_paper_section4.py` | Tables 1 and 2 (MSE / MAE / NEES / NIS of EPKF, UPKF, PPF; augmented EKF / UKF) and the four `*_x1_y1_Retroactions.png` figures |
| `run_paper_section4_backaction.py` | `backaction_mse_nees_vs_b.png`: sweep of the back-action strength, pairwise filters vs a naive EKF that ignores it |
| `run_paper_section4_multip.py` | `multip_mse_nees_vs_sigma.png`: multiplicative observation noise, EPKF / UPKF / augmented UKF |
| `run_paper_section4_sensitivity.py` | console output: MSE mean ± standard deviation over 30 seeds |

```bash
python experiments/paper_tsp/run_paper_section4.py
python experiments/paper_tsp/run_paper_section4_backaction.py
python experiments/paper_tsp/run_paper_section4_multip.py
python experiments/paper_tsp/run_paper_section4_sensitivity.py
```

### Section 5 — real data (S&P 500 stochastic volatility)

| Script | Reproduces |
|---|---|
| `run_paper_section5.py` | `nn_gx_gy_sv.png`, `epkf_sv.png`, `upkf_sv.png`, `ppf_sv.png`: a neural network learns \((g_x, g_y)\), then EPKF / UPKF / PPF filter the test period |
| `run_paper_section5_enso.py` | archived ENSO experiment (Niño 3.4 / SOI), kept for reference |
| `check_alpha_training.py` | console output: UPKF with `alpha` = 0.25, 0.5 and 1 on the training records only (run the two scripts above first) |

```bash
pip install "awesomepkf[nn]" yfinance      # torch for the network, yfinance for the data
python experiments/paper_tsp/run_paper_section5.py
```

### Appendix E — complementary pairwise models

For `model_x2_y1_pairwise` and `model_x2_y2_pairwise` (see the [catalogue](models.md)):
MSE / MAE / NEES / NIS tables of EPKF, UPKF, PPF on one shared trajectory (seed 42), MSE mean ±
standard deviation over seeds 0–29, and the figures `appendix_e_x2y1_state.png`,
`appendix_e_x2y2_state.png`.

```bash
python experiments/paper_tsp/run_paper_appendix_e.py             # tables, 30-seed sweeps, figures
python experiments/paper_tsp/run_paper_appendix_e.py --no-sweep  # seed-42 tables and figures only
```

## Smoothing, learning and testing the Gaussian pairwise Markov model

The six equivalent linear smoothers, partial-EM learning of the couple coefficients and the
back-action likelihood-ratio test; also the smoothing letter *Six smoothers for Gaussian
pairwise Markov chains, and how to choose one* and the back-action paper *When the observation
drives the state* (both in preparation). Their scripts are at the top level of `experiments/`,
for instance:

| Script | Reproduces (full paper) | Runtime |
|---|---|---|
| `discriminating_models.py` | Fig. 2 and the conditioning table | ~20 s |
| `bench_smoothers.py` | Fig. 3 (time / memory of the six smoothers) | ~5 min |
| `classical_vs_couple.py` | Fig. 4 | ~9 min |
| `em_identification.py` | Fig. 5 (partial-EM recovery of \(A^{xy}\), \(A^{yy}\)) | ~40 min |
| `em_lrt.py` | Fig. 6 (size and power of the back-action test) | ~6 min |
| `em_realdata.py` | Fig. 7, Table V (real data) | < 1 min |

The "one estimate" check (Table III, the six smoothers agree to round-off) is part of the package:

```bash
python -m awesomepkf.run_dwy_equivalence --N 500 --seeds 20
```

The complete mapping — every figure and table of the three works, exact commands, runtimes and
the numbers a run should print — is maintained in
[`experiments/README.md`](https://github.com/SDerrode/awesomepkf/blob/main/experiments/README.md).
