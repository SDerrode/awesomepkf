# Paper experiments

Self-contained scripts that regenerate the figures and tables of two companion papers:

- the full paper *Smoothing, Learning, and Testing the Gaussian Pairwise Markov Model*
  (figure/table numbers in the main table below);
- the smoothing letter *Six Smoothers for Gaussian Pairwise Markov Chains, and How to
  Choose One* (in preparation; see [the letter's mapping](#smoothing-letter)).
- the paper *When the Observation Drives the State: Learning and Testing Back-Action in
  Gaussian Pairwise Markov Chains* (in preparation; see [its mapping](#back-action-paper)).

They import **only** the public library and are fully deterministic.

## Setup

From a clone of this repository:

```bash
python -m venv .venv && source .venv/bin/activate    # or use the shipped .venv
pip install -e .                                     # installs awesomepkf + deps
```

Run everything **from the repository root** (so `awesomepkf` is importable). The
`classical_vs_couple*`, `em_identification`, `lrt_vector`, `bench_smoothers` and
`discriminating_models` scripts import `awesomepkf`; `em_realdata` locates the datasets under
`data/` (override the root with the `AWESOMEPKF_ROOT` environment variable); `em_lrt.py`
is fully self-contained.

## Scripts, figures, and how to reproduce them

**The default parameters of each script are exactly the ones used for the published
figures** — run with no flags to reproduce them; pass the flags only to trade runtime
for precision.

| Script | Reproduces | Command (published settings) | Runtime |
|---|---|---|---|
| `pmm_schematic.py` | Fig. 1 (model schematic) | `python experiments/pmm_schematic.py` | ~2 s (matplotlib diagram) |
| `discriminating_models.py` | Fig. 2 + conditioning table (MBF safety) | `python experiments/discriminating_models.py` | ~20 s (drives the six library smoothers; also prints the q=2 check) |
| `bench_smoothers.py` | Fig. 3 (timing/memory) | `python experiments/bench_smoothers.py` | ~5 min (six smoothers, N up to 1.6e4) |
| `classical_vs_couple.py` | Fig. 4 | `python experiments/classical_vs_couple.py` | ~9 min (200 seeds × 9 couplings; `--replot` re-renders from the cache instantly) |
| `classical_vs_couple_multi.py` | Table IV | `python experiments/classical_vs_couple_multi.py` | ~5 min |
| `em_identification.py` | Fig. 5 | `python experiments/em_identification.py` | **~40 min** (50 seeds × 100 iters, N=2000; the E-step is the library smoother, not a hand-rolled one) |
| `em_lrt.py` | Fig. 6 | `python experiments/em_lrt.py` | ~6 min (direct-MLE null + power) |
| `em_realdata.py` | Fig. 7, Table V | `python experiments/em_realdata.py` | < 1 min (chemostat data versioned; S&P data: run `experiments/paper_tsp/run_paper_section5.py` first, it downloads them with `yfinance`; the paper uses the `sp500_ohlcv.csv` of 6037 rows whose SHA-256 is `1fb945b131b456c004602fafe074914890b8dfec5703b6c91a57e6caf50ead3a`, a later download can differ) |
| `lrt_vector.py` | Remark 3 (vector `chi2_pq`) | `python experiments/lrt_vector.py` | ~35 min (two cases, each record by direct maximisation and by the library's EM; `x2y1` or `x2y2` runs one case) |
| `backaction_oscillator.py` | Fig. 8 (fitted poles) | `python experiments/backaction_oscillator.py` | ~15 min (40 realizations × 4 MLE fits × 2 systems); `... 8` for a quick look |
| `backaction_tradeoff.py` | Fig. 9 | `python experiments/backaction_tradeoff.py` | ~10 s (self-contained) |
| `petetin_kl_comparison.py` | Fig. 10 (estimability vs. testability, cf. Petetin–Desbouvries 2014) | `python experiments/petetin_kl_comparison.py` | ~5 s (self-contained) |
| `rmse_vs_lrt.py` | Fig. 11 (RMSE comparison vs. the test) | `python experiments/rmse_vs_lrt.py` | ~8 min (MC, 4 decision rules) |
| `missing_obs_ablation.py` | CHANGELOG numbers (missing-observation ablation: exact marginalisation vs the classical blkdiag recipe) | `python experiments/missing_obs_ablation.py` | ~3 min (600 runs: 200 couples × 3 gap rates, N=400) |

The "one estimate" check (Table III — all six smoothers agree to round-off) is reproduced
by `python -m awesomepkf.run_dwy_equivalence` (defaults `--N 500 --seeds 20`), with a shorter-horizon
walkthrough in `notebooks/tutorial_09_linear_smoothers.ipynb`; the learning/testing story of Figs. 5-6
is walked through in `notebooks/tutorial_10_learning_and_testing.ipynb`.

<a id="smoothing-letter"></a>
### Smoothing letter

The letter's scripts (added in 2.16.0; `conditioning_exact_classical.py` in 2.16.2;
`conditioning_exact_joseph.py`, `bench_letter.py` and `schematic_elimination.py` in 2.16.4)
write a JSON with every number next to the script and their figures under `figures/` (both
git-ignored); `check_elimination_full.py` only prints its table of residuals.

| Letter | Command | Runtime |
|---|---|---|
| Fig. 1 (the three block-elimination orders, schematic) | `python experiments/schematic_elimination.py` | ~2 s |
| Fig. 2 (accuracy of the six smoothers against a 60-digit reference, four stress regimes, 80 random models each) and the "Fails in" column of Table I | `python experiments/conditioning_exact.py --letter-fig` (2x2 panels at 80 % of the page width, maximum over the models only; `--letter-scale 1` for full width, `--letter-stat both` to add the median, `--letter-layout 1x4` or `2x2` for the other layouts) | ~25 min on 10 cores (`--quick` ~1.5 min; `--from-json --letter-fig --no-figure` redraws instantly) |
| Sec. IV, classical models (the same study on 80 textbook models y = Hx + v per regime; same ranking and choice rule) | `python experiments/conditioning_exact_classical.py` (prints a side-by-side comparison if `conditioning_exact.py` was run first) | ~25 min on 10 cores (`--quick` ~1 min) |
| Sec. IV, Joseph-form 2F (library backward filter + Joseph-form fusion: same failures as 2F) | `python experiments/conditioning_exact_joseph.py` | ~30 min on 10 cores (`--quick` ~1.5 min) |
| Table I, "Time" column (run time of the smoothing pass relative to RTS, (p,q)=(10,5), N=1000) | `python experiments/bench_letter.py` | ~3 min (single core; absolute times are machine-dependent, the ratios are quoted) |
| Proposition 1 (three elimination orders; identities to round-off and to 1e-49 in 50-digit arithmetic, time-varying models) | `python experiments/check_elimination_full.py` | ~7 s (exit code 1 if an identity fails) |

`classical_vs_pairwise_exact.py` (cost of ignoring back-action, exact MSE/NEES) belonged to an
earlier version of the letter; it is kept for the companion work (`--no-oracle --no-mc
--no-capacity`: ~20 s).

The letter's 2F/DWY results require **2.16.0 or later**: earlier versions did not
symmetrise the backward filter that 2F and DWY share, and aborted (or returned wrong
results) under strongly correlated noise. The classical-model study requires **2.16.2 or
later**: earlier versions declared any covariance with condition number >= 1e12 invalid,
refused 26 of its models and regularised the filter covariances in place under the
broadest prior (spurious O(1) RTS errors).

<a id="back-action-paper"></a>
### Back-action paper (learning and testing)

The paper reuses several scripts of the full paper and adds (in 2.16.5; updated in 2.16.6) `unified_backaction_cost.py`,
`backaction_oscillator_classC.py`, `capacity_counterexample.py` and `estimability_petetin.py`
(they import `classical_vs_pairwise_exact.py`, `backaction_oscillator.py` and
`petetin_kl_comparison.py` from this directory). JSONs are written next to the scripts,
figures under `figures/` (both git-ignored).

| Paper | Command | Runtime | Key numbers |
|---|---|---|---|
| Fig. 1 (cost of ignoring back-action and LRT power on one scalar model, exact) | `python experiments/unified_backaction_cost.py` (`--from-json` redraws) | ~20 s | from A^xy = 0.1 to 0.5: ablated **3.4 → 158 %**, likelihood (KL) fit **0.8 → 18.6 %**, frozen-best **0.3 → 7.0 %**, best-in-class **0**; LRT power (N=400) **0.17 → 1.0** |
| Table I (cost, scalar and vector models, exact) | `python experiments/classical_vs_pairwise_exact.py` | ~30 min on 8 workers | — (all numbers in `classical_vs_pairwise_results.json`) |
| Sec. III, capacity counterexamples (300 random scalar models) | `python experiments/capacity_counterexample.py` | ~4 min | **194** stationary exact member / **54** non-stationary / **52** none; best stable classical penalty on the 12 searched draws **0.03–166 %** (median **11.7 %**) |
| Theorem 1, restart check | `python experiments/identifiability_frozen.py` | ~30 s | observable cases: **1** distinct exact fit; (2,1) unobservable: **96/96** distinct |
| Fig. 2 (partial EM recovery) | `python experiments/em_identification.py` | ~40 min | `A^xy = 0.395 ± 0.041`, `A^yy = 0.403 ± 0.022` |
| Table II (EM spread over initializations, observable vs. not) | `python experiments/em_observability.py --Ns 500 --inits 5 --iters 60` (then `250`, `1000`) | ~2 / 7 / 30 min | observable **0.436 / 0.249 / 0.027**, unobservable **0.656** throughout |
| Fig. 3 (LRT size and power) | `python experiments/em_lrt.py` | ~6 min | size **0.037**, mean Λ **0.985**, power → **1.0** |
| Sec. VI, vector LRT | `python experiments/lrt_vector.py` | ~35 min | exact statistic: x2y2 mean **3.79**, var **7.37**, size **0.040**, KS p **0.36**; x2y1 mean **1.97**, var **3.48**, size **0.047**, KS p **0.95**; EM alone (x2y1): mean **0.95**, size **0.013**, median **21** iterations (requires 2.16.6) |
| Fig. 4 (oscillator vs. the classical class with R^xy free) | `python experiments/backaction_oscillator_classC.py` (`--replot` redraws) | ~22 min | held-out gain of pairwise over C(p=1) **5.4 %** (DM t ≈ 9); C(p=2) beats pairwise by **11.0 %**; complex poles **40/40** (pairwise), **0/40** (C, p=1), **40/40** (C, p=2); in-class control: **−0.3 %** (n.s.); AIC and BIC (identifiable dimensions 4, 4, 6) prefer C(p=2) in **40/40** realizations |
| Sec. VII, comparison with R^xy = 0 | `python experiments/backaction_oscillator.py` | ~15 min | ~35 % (vs. the R^xy = 0 class, not the paper's class C) |
| Fig. 5 (Petetin–Desbouvries model) | `python experiments/petetin_kl_comparison.py` | ~5 s | Petetin Eq. (71) **0.47** at R/Q=20, KL_rate ≈ **1e-31** |
| Sec. VII, state-MSE penalties on that model | `python experiments/estimability_petetin.py` | ~1.5 min | over R/Q = 0.05 → 20: ablated **15704 → 16 %**, likelihood fit **7–130 %**, best stable classical **1180 → 1.2 %** |
| Table III, Fig. 6 (real data) | `python experiments/em_realdata.py` | < 1 min | as in the full paper |

Runtimes measured on a laptop from a clone (`pip install -e .`, Python 3.14).

## Expected results (to verify a run)

| Script | Key numbers you should see |
|---|---|
| `bench_smoothers.py` | all six **O(N)** (slopes 0.99–1.01), 2F slowest in runtime (about **1.5×** RTS since 2.19.0, which made the shared forward filter faster; **~24 %** above it before), RTS, BF and MBF close to each other; peak memory MBF ~33 MB (lightest) to DWY ~60 MB |
| `classical_vs_couple.py` | at ρ=1: complete-data likelihood (KL) fit of the classical model, MSE **+77 %** (not the smallest error of its class: see `classical_vs_pairwise_exact.py`), naive ablation **+138 %**; pairwise NEES ≈ 0.99, refit ≈ 0.87 |
| `classical_vs_couple_multi.py` | at ρ=1, ΔMSE(refit) in **37–123 %** across (p,q) and noise (ablated up to **277 %**; x2y1 ×4: 70 %/160 %, NEES abl. 2.38); couple stays calibrated |
| `em_identification.py` | `A^xy = 0.395 ± 0.041`, `A^yy = 0.403 ± 0.022` (true 0.4/0.4); monotone log-likelihood |
| `em_lrt.py` | empirical size **0.037** at α=0.05, mean Λ ≈ 0.985 (χ²₁ mean 1); power rising to **1.0** by A^xy=0.45; predicted χ²₁(λ) curve overlays the empirical power |
| `em_realdata.py` | chemostat Λ **70.6/102.1**, S&P **95.2/280.5**, wind **3.3 (keep) / 13.5**, negative control (circularly shifted driver) **0.74 (keep)**; the verdict column tests all the lags of a VAR of order BIC + 1, and gives the same seven answers as the lag-1 surrogate test of the paper; at that order, a residual bootstrap and a Wald test robust to heteroskedasticity agree with it (S&P Wald p = **5.8e-4 / 3.4e-64**); learned A^xy CI ≈ **[−0.54, −0.32]**, held-out **+10.3 %** vs classical (Clark–West t=2.90, p=0.002; plain DM is *not* significant) |
| `lrt_vector.py` | exact (directly maximised) Λ: x2y2 (q=p=2) mean ≈ 3.8 (dof pq=4), size ≈ 0.04 — tracks χ²₄; x2y1 (q=1<p, observable but ill-conditioned) mean ≈ 2.0, size ≈ 0.05 — tracks χ²₂. The EM-only column (x2y1) has mean ≈ 1, size ≈ 0.01: EM stops before the maximum along the weak direction |
| `backaction_oscillator.py` | out-of-class oscillator: pairwise lowers held-out error **~35 %** (Diebold–Mariano p<1e-20), complex poles in **40/40** runs vs classical real **0/40**; in-class control (A^xy=0 truth): **≈0 %** (n.s.) |
| `backaction_tradeoff.py` | LRT power saturates by A^xy≈0.4; the classical state-MSE penalty keeps rising, to **7.0 %** at A^xy=0.5 (testability ≠ estimability) |
| `petetin_kl_comparison.py` | Petetin Eq.(71) rises to **0.47** at R/Q=20 while the paper's KL_rate ≡ **0** on their A^yx=0 couple; KL_rate climbs **0→0.46** as A^yx opens a y-footprint |
| `rmse_vs_lrt.py` | H0 size: naive in-sample **1.00**, held-out **0.32**, DM **0.02**, LRT **0.04** (only DM/LRT calibrated); identity Λ≈N·log(MSE0/MSE1) corr **0.997** |
| `discriminating_models.py` | under noise starvation cond(P)→**5.9e9** (RTS), cond(Σ)→**3.3e7** (2F/DWY), cond(S)≡**1** (BF/MBF — but at q=1 that is a 1×1 tautology, not evidence), cond(R)≈1.5 (VAR); 2F/DWY smoothed-state error →**1.7e-6** (4.2e-7 before 2.16.0) while BF/MBF/VAR stay ≲**1e-12**. Block **R3** (p=q=2, where cond(S) is informative): cond(S) saturates near **8.7** while cond(P) reaches **1.2e7** at eps=1e-8. Before 2.16.0 the filter aborted there on a scale-dependent |det S_n| ≤ 1e-15 test, not on ill-conditioning (cond(S) ≈ 8.7) |
| `missing_obs_ablation.py` | naive blkdiag recipe vs exact marginalisation: median excess state RMSE **0.5–1.1 %** at 10–30 % gap rates, ninth decile **2.5–5.5 %**, worst couple **~80 %**; gap-step-only excess ≈ 0 (negative control — the damage lands on the steps *after* each gap); **0/200** diverged at every rate |

## Outputs

- `em_identification.py` → `figures/em_coupling.pdf` (+ `.png` preview)
- `em_lrt.py` → `figures/em_lrt.pdf` (+ `em_lrt_preview.png`)
- `classical_vs_couple.py` → `figures/classical_vs_couple.pdf` (+ `.png`; `--replot` re-renders from the cached `figures/classical_vs_couple_data.npz`)
- `classical_vs_couple_multi.py` → prints a table to stdout
- `lrt_vector.py` → `experiments/lrt_vector_<case>.json` (`both` by default; + prints the size table)
- `backaction_oscillator.py` → `figures/backaction_poles.pdf` (+ `.png`; caches `figures/backaction_oscillator_data.npz`, `--replot` re-renders from it)
- `backaction_tradeoff.py` → `figures/backaction_two_quantities.pdf` (+ `.png` preview)
- `petetin_kl_comparison.py` → `figures/petetin_kl_comparison.pdf` (+ `.png` preview; self-contained, numpy/scipy/matplotlib)
- `rmse_vs_lrt.py` → `figures/rmse_vs_lrt.pdf` (+ `.png` preview; self-contained, numpy/scipy/matplotlib)
- `pmm_schematic.py` → `figures/pmm_schematic.pdf` (+ `.png` preview; a matplotlib graphical-model diagram, no numbers)
- `bench_smoothers.py` → `figures/bench_smoothers.pdf` (+ `.png` preview)
- `em_realdata.py` → `figures/em_realdata.pdf` (+ `.png` preview)
- `discriminating_models.py` → `figures/discriminating.pdf` (+ `.png` preview; prints the conditioning table)

These generated files are git-ignored; only the scripts are versioned.

## Library entry points

The partial-EM learning and the back-action test are also packaged as a reusable
API — see `awesomepkf.learning.em_partial_dynamics` (`estimate_dynamics_em`,
`back_action_lrt`) and, for the noise block, `awesomepkf.learning.em_partial_noise`. The
scripts above are frozen paper-reproduction drivers that implement the same partial
EM directly.
