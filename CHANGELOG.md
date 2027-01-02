# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

## [2.21.0] - 2027-01-02

Results change only for the cases listed under "Fixed" and, at the rounding level, for the parts made faster. On the
shipped models, every output of every filter and smoother is the same to the last bit, except `NonLinear_PPS`: its
smoothed means move by less than 1e-11 standard deviation.

### Added
- `Linear_PKF.process_filter` and `process_N_data` take the control `u`, as the linear smoothers do.
- The RTS smoother stores `Mk_smooth`, the lag-one covariance `Cov(X_{n+1}, X_n | y)` that only the variational smoother
  gave, and the smoothed law of a missing observation: `Ykp1_smooth` and `PYYkp1_smooth`, on the gap steps only.

### Changed
- The partial EM (`estimate_noise_em`, `estimate_dynamics_em`) filters and smooths arrays instead of building a smoother
  at each iteration: about 10 times faster on 500 steps. On the shipped models the estimates agree with the previous
  ones to 1e-11. In `estimate_dynamics_em`, a very small observation noise gives more accurate smoothed variances
  (relative error 2e-16 instead of 1e-4 for a noise of 1e-12). `sKey`, which had no effect on the estimates, is not
  used any more. An infinite `y`, or a `y` of the wrong size, raises `ParamError`; a run that diverges raises
  `NumericalError`.
- `back_action_lrt` is 2 to 6 times faster. The statistic is the same to 1e-11; `A_xy`, where the optimiser stops, can
  move by about 1e-5 on coefficients that the data hardly determine.
- `NonLinear_PPS` runs 3 to 5 times faster with 300 particles, and its backward pass needs less memory.
- `NonLinear_EPKS`, `NonLinear_UPKS` and `NonLinear_UKS` keep the moments of the forward pass instead of computing them
  again: about 15 to 35 % faster, same results.
- The models given by `gx` and `gy` are evaluated with one call instead of two.
- GUI: the filter and its smoother run in one pass, 1.5 to 3 times faster, same results.

### Fixed
Results change for the cases below.
- `back_action_lrt` could return `stat = 0` and `p = 1` without a warning, on stable models with `dim_x` and `dim_y`
  of 2 or more: rounding errors grew along the record in its log-likelihood. On three such models with 200 steps, two
  gave 0 instead of 0.87 and 0.40. A result with `loglik_free = -1e300` in 2.20.1 or before is such a case.
- `Linear_PKF` on a model with a control matrix `G` ignored the control without a word. It now applies `u`, and warns
  when `G` is set and `u` is not given. The other filters still ignore it on a linear model, and now say so.
- `N` counts the steps, whatever their index. It was compared with the index given by the data: on records numbered from
  100, `N = 50` processed one step.
- The arrays given by a filter or a smoother are copies. Editing one changed the history and, for the EPKF, the UPKF and
  the UKF, the next estimates.
- With a control, the joint mean `Zkp1_joint` recorded by the linear smoothers on a gap step now includes the effect of
  the control, like the other means.
- With a control, the linear smoothers read `N + 1` records from the data. They read all of them first, so an endless
  generator never returned.
- `NNModel` picks the columns of its training file by name (`X...`, `Y...`). It took them by position: a file with `Y0`
  before `X0` trained a model with x and y exchanged. A file without these names is now refused.
- NEES and NIS count a step with a negative quadratic form (a covariance with a negative eigenvalue) as infinite. It
  lowered the mean.
- The particle filters and smoother check `n_particles`, `resample_threshold` and `resample_method` when they are built.
- `NonLinear_UKS` warns about correlated noises only when they are correlated.
- `Linear_PKF` and the linear smoothers refuse a nonlinear model with a clear `TypeError`; the documentation said that
  they accept it.
- `experiments/conditioning_exact.py` runs again: its copy of an internal check did not take an argument added in 2.20.0.

## [2.20.1] - 2027-01-02

Only scripts in `experiments/` change; the library gives the same results.

### Added
- `experiments/em_realdata.py` prints two checks of its verdict, at the same VAR order: a residual bootstrap and a Wald
  test robust to heteroskedasticity. Both agree with the seven verdicts. When the noise variance depends on the past, as
  it does for returns, only the Wald test stays close to its 5 % level. False alarms on 600 simulated series: 7 %
  against 15 % for the chi-squared test that gives the verdict (order 2, N = 400), and about 9 % against 45 % in the
  setting of the S&P 500 (order 7, N = 4024). On that series, read the Wald test.
- `experiments/paper_tsp/check_alpha_training.py` compares `alpha` = 0.25, 0.5 and 1 for the UPKF without the test
  period. `alpha = 1` has the lowest MSE on the last quarter of both training records, with a model fitted on the first
  three quarters (S&P 500: 1.1431, 0.9676, 0.9212; ENSO: 0.7334, 0.6272, 0.5719).

### Changed
- The scripts of `experiments/paper_tsp` run the UPKF and the UKF with `alpha = 1` instead of the library default 0.25.
  With `kappa = 0` and `beta = 2`, every sigma-point weight is then zero or positive, so the predicted covariances are
  positive semi-definite by construction; with 0.25 the central weights are -15 and about -12.06. MSE of the UPKF: S&P
  500 from 1.4041 to 1.2299, ENSO from 0.7628 to 0.6089. Against 2.20.0, which gave 1.4034 and
  0.7431, the UPKF goes from last of the three filters to second on the S&P 500 and to first on ENSO. Appendix E
  changes slightly (UPKF on `model_x2_y1_pairwise`: MSE 0.1450 to 0.1453, NEES 1.9243 to 1.9468), and the tables of
  Section 4 keep the same printed values. The library default does not change.

### Fixed
- `experiments/paper_tsp/run_paper_section5.py` and `run_paper_section5_enso.py` start the filters from the training
  mean. They started from the first test pair, so the filters were given the true first value of the state they have to
  estimate. S&P 500, before and after: MSE 1.2639 / 1.4034 / 1.2191 to 1.2639 / 1.4041 / 1.2206 (EPKF / UPKF / PPF).
  ENSO, a shorter test record: 0.7024 / 0.7431 / 0.6585 to 0.7102 / 0.7628 / 0.6548. This fix alone
  does not change the ranking of the filters.

### Documentation
- `experiments/README.md` gives 3.78, not 3.79, for the mean statistic of the x2y2 case of `lrt_vector.py` (3.7846,
  rounded twice). The usage lines of `em_observability.py` and `backaction_oscillator.py` name options that exist.

## [2.20.0] - 2027-01-01

Results change for the cases below. On the shipped models:
- The sigma-point filters on `model_x1_y1_LotkaVolterra_augmented` no longer stop on a covariance (up to 12 runs in
  30 did with N = 500), and their estimates can change visibly on long records. A run of 1000 steps can still stop
  when the simulated populations explode.
- The other augmented models change at the rounding level (below 1e-9 in relative terms), and so
  does `MF-info` with `joseph=True`. The partial-dynamics EM and the back-action LRT change by about
  1e-7, more on an `A_xy` that the data hardly determine.
- `NonLinear_EPKS` and `NonLinear_UPKS` now run on the augmented models.
- `NonLinear_UKS` changes on `model_x1_y1_LotkaVolterra_augmented` and `model_x1_y1_multiplicative_augmented`
  (smoothed RMSE over 15 runs: 0.0382 to 0.0378 on the first, 0.1619 unchanged on the second).
- `NonLinear_PPS` records a variance of 0 instead of 1e-8 at the few steps of `model_x1_y1_LotkaVolterra_pairwise`
  where a single particle is left.
- Every output of `NonLinear_PF`, `NonLinear_PPF` and `NonLinear_PPS` changes at a fixed seed, and every mean NIS is
  multiplied by (N + 1) / N (N: number of steps after the first).
- Every other output is the same bit for bit.

### Fixed
- **`NonLinear_PPF` resamples the parents, then draws one child for each.** It drew the children first and resampled
  them, so the cloud held copies, down to a single point when the observation is precise. Same law and same cost,
  smaller Monte-Carlo error when the observation is precise, little change otherwise (in `experiments/paper_tsp`, the
  MSE goes from 1.2235 to 1.2191 on the S&P 500 data and from 0.6651 to 0.6585 on the ENSO data, with one seed each).
  On `model_x1_y1_LotkaVolterra_pairwise`, whose multiplicative noise the PPF only approximates, it gets closer to its
  own limit, which is worse: MSE 0.0137 to 0.0145 (PPF) and 0.0129 to 0.0140 (PPS) over 60 runs.
- Particle filters: the particle generator is seeded with 128 bits instead of 32. Two values of `sKey` could give the
  same particles (14375 and 53572).
- Mean NIS: the filters have no innovation at the first step and record 0 with covariance `I`, which was counted as
  a perfect prediction. `compute_errors` leaves it out. The records do not change.
- `NonLinear_UKF` and `NonLinear_UKS` on a linear model whose transition block `F` is singular (e.g. a state
  that holds a lagged copy): they used `H F` instead of `H`, without a warning. They now match `Linear_PKF`.
  A linear model that has no classic form `x' = F x + w`, `y' = H x' + e` raises `ParamError`; it used to give
  estimates of another model.
- Particle filters: a particle that the model sends to NaN or Inf gets a zero weight and the run goes on
  (it stopped with `CovarianceError`); `NonLinear_PPS` gives it no successor. An error is raised when no finite
  particle is left.
- Data files: a file with Y columns only and a gap in the first rows could not be read (its header was taken for
  data), and values were written with 15 decimals, which lost the digits of small values. Values are now read
  back exactly, so a run from a file may move at the rounding level.
- Linear Sigma models: overriding `A`, `B` or `mQ`, which was ignored, raises `ParamError`; overriding a block
  (`sxx`, `syy`, `a` .. `e`) also updates `model.A` and `model.mQ`.
- Now refused with `ParamError`: an infinite observation (every later estimate was NaN), a control sequence
  shorter than the data in the linear smoothers (the end was taken as zero), and `mQ`, `mz0` or `Pz0` of the
  wrong size or not finite in `ParamNonLinear`. A flat `mz0` is accepted there.
- **Results that depended on the units of the variables**, because a threshold was absolute:
  - Sigma points: when the Cholesky of a covariance failed, `1e-12 * I` was added, which is large for a state in
    small units (error of 14 % on an augmented model scaled by 1e-5) and too small for one in large units, where
    the filter stopped. The factor of a singular covariance is now computed directly.
  - `Linear_PKS(method="MF-info", joseph=True)` ignored the future observations when the state was in large units.
  - Partial-dynamics EM and back-action LRT: `1e-9 * I` was added to `Q`, more than the variance of `y` when `y`
    is in small units. Each variance is now raised by 1e-9 of itself, and the smoothed means come from `RTS`, which
    stays accurate when a state has almost no noise.
  - Back-action LRT: the maximisation stopped short when `x` and `y` had units a thousand times apart and the state
    had two components or more. `estimate_dynamics_em` alone, and the LRT with `polish=False`, still stop at an
    iteration that depends on the units (`tol` is relative to the log-likelihood).
  - NEES and NIS were infinite, and `Linear_PKF` could stop, when two variables had units about 1e8 apart.
  - The UKF on non-additive noise dropped a noise of variance below 1e-12.
  - `Linear_PKS(method="VAR")` could refuse a regular noise covariance.
- **A singular covariance is valid**: a state without noise, fewer noise sources than variables, or a component
  known exactly. It was accepted or refused according to rounding, and regularised during the run, which could
  change the other variances. It now gives the status `WARNING`. If rounding alone made it indefinite, only the
  components at fault are repaired. What each method does then:
  - The filters are exact to rounding (`NonLinear_UKF` and `NonLinear_UPKF` can still stop with an error on a few
    models with fewer noise sources than variables), and all the smoothers except `2F`, `DWY` and `VAR` are when a component is
    known exactly.
  - `2F`, `DWY` and `VAR` raise `CovarianceError` when a matrix they invert is singular up to rounding. They
    sometimes returned wrong numbers.
  - `estimate_dynamics_em` and `back_action_lrt` raise `CovarianceError` when the noise covariance `B mQ B^T` is
    singular: EM cannot move the rows of `A` that have no noise.
  - The innovation covariance must still be invertible.
- **Smoothers that lose digits now say so**, once per run; the numbers are unchanged. The smoothed covariances can
  be wrong in two cases:
  - A combination of components is *nearly* known (fewer noise sources than variables): `RTS`, `MF-info`, `2F`,
    `DWY`, `NonLinear_EPKS`, `NonLinear_UPKS`, `NonLinear_UKS`. `MBF` is accurate there.
  - The prior is broad and the sensor accurate: `BF` and `MBF`, whose variances can be wrong by many orders of
    magnitude. `MF-info` is accurate there.
  - The check is a bound: it can warn on a result that is right, and it misses some cases. `2F` and `DWY` can be
    inaccurate without a warning when the noises have very different sizes.
  - `VAR` compares its last step with the filter, and warns when they differ. Its smoothed mean was off by up to 3
    standard deviations on a constant-acceleration model with a small process noise.
- `NonLinear_UKF` and `NonLinear_UKS` stopped, or refused the model, when the state was far from zero (offset of
  1e4 standard deviations) on an augmented model, or when a component was known exactly and the noises correlated.
- `NonLinear_PPF`: the noise of the proposal was slightly wrong when two observation noises were almost equal. The
  particle filters also accept observations whose units are 1e8 apart.
- A matrix that is not a covariance is refused whatever the units (up to 1e12 apart): negative variance, zero
  variance with a non-zero covariance, asymmetry, negative eigenvalue of the correlation matrix. Large units on
  another variable could hide the last two.
- `NonLinear_EPKS` and `NonLinear_UPKS` stopped during the backward pass of every augmented model.
- Detection of non-additive noise (UKF, PF, PPF): a small multiplicative noise, or one hidden by a sharp prior,
  was taken for additive. A test point where the model cannot be evaluated is skipped; if none can be, the UKF
  runs its augmented form, with a warning. The verdict no longer depends on the units or on their origin, as long
  as the noise is larger than the rounding of the model's output.
- Particle filters and smoothers: a covariance that is 0 because all the weight is on one particle was replaced by
  1e-8. It is now recorded as 0 (the NEES is then infinite), with a warning.
- `init_random_params` refused well-conditioned covariances when `val_max` is small and `dim_y` large (from `dim_y` = 4
  at `val_max` = 0.01).
- `estimate_dynamics_em` and `back_action_lrt` stopped with "A is not stable" when an iterate, or `A`
  with `A_xy = 0`, left the unit disc, which happens on short records of a model near the unit circle. They go on;
  the estimate itself may be unstable, and the docstrings say so.
- `NonLinear_UKS` on non-additive noise: the backward pass now uses the same points on `[x; noise]` as the filter.
  The entry of 2.19.0 below said that the smoother inherited the filter's fix; only its forward pass did.
- **GUI: what the window shows or saves is what was run** (no result changes):
  - Sensitivity: the ideal NEES line of an augmented model was drawn at the size of `(x, y)`. It is now at the size of
    `x`, on which the NEES is computed.
  - When a smoother fails, the result of its filter is kept and the error is shown. Both were lost. The headless
    runner prints the filter's metrics, then the error, and exits with code 2.
  - The results of the previous run are cleared when a run starts. They stayed on screen, under "Done.", when every
    filter failed or after a cancel.
  - The warnings of the library (for example a PPF on a model that it only approximates) are shown under the results.
    They only went to the terminal. A run that fails shows them with its error; the headless runner prints them too.
  - Loading a config says what the window could not take: unknown parameter, number of particles out of range, value
    with too many digits, smoother that the filter does not have. An unknown model or sigma-point set is refused; the
    previous one was kept silently. A key that the file does not give takes its default, not the last value used.
  - Sensitivity uses the parameters of the loaded config, and shows them. It ignored them.
  - Save Session also writes `run.json` (number of steps, seed, data file), and `metrics.csv` has all the digits and an
    empty cell for a missing value.
  - The name of the smoother and the axis of a sweep come from the run, not from the boxes edited since. "Save config"
    saves the Smoother tab when it is the one open.
  - An error in an action (for example saving to a read-only folder) shows a message; it closed the window. A sweep on
    a log scale without a single result no longer does either.
- `FilterRunner`: `n_particles=None` and `sigmaSet=None` take the default (300, `wan2000`); they stopped the run. In
  `from_file` mode the default file name follows the kind of the model, like the simulator's: a linear model with a
  nonlinear filter never found its file.
- A negative seed is refused with a clear message, and `awesomepkf-fit-pkf` lists the columns of the file when one is
  missing or not numeric, instead of a traceback.
- `FilterRunner` and the commands refused the old name `model_x1_y1_Gordon_classic`, which was announced as still
  accepted.

### Added
- Warnings when a result may be wrong: `NonLinear_PF` when the observation noise is not additive (attribute
  `additive_noise`, as in the PPF), the particle filters when `particle_clip` acts (once per run), and
  `estimate_pmm_params(standardise=False)` when a variance is more than 0.05 away from 1.
- `back_action_lrt` warns when some directions of `X` never reach `Y`: the p-value uses `dim_x * dim_y` degrees of
  freedom, which is then too many, so the test rejects too rarely. The degrees of freedom do not change.
- `estimate_noise_em` warns when `Y` does not fix all the parameters of `Q` (always the case of the full `Q`): the
  result then depends on `Q_init`.
- `read_unknown_file(..., has_header=None)`: say whether the first line holds the names instead of guessing.

### Changed
- `CovarianceTolerances`: `eigenvalue_warn` and `eigenvalue_fail` apply to the correlation matrix, and the default
  of `eigenvalue_fail` is `None` (100 n times the machine precision). The matrix fails below `-eigenvalue_fail`,
  which must not be negative. `diagonal_fail` is removed.
- `latex_model()`, and the model catalogue built from it, print the noise covariance `Q` with 4 significant
  digits instead of 2 decimals. The old rounding changed entries by up to 100 % (small ones were printed
  as 0), so a reader could not rebuild a model from its page. For classic and augmented models the Jacobian
  of `h` is now written with the same symbol as `h`.
- Faster, with the same outputs bit for bit on every shipped model: the simulator factors `mQ` once per run
  (a change of `param.mQ` in the middle of a simulation is no longer followed), resampling is vectorised, the
  per-step checks, copies and Cholesky solves of the filters and linear smoothers are lighter, the particle
  filters compute their debug figures only at DEBUG level, and sigma points are built in one operation.
- `save_pickle` stores the history by column: files are smaller and load faster. Files written by earlier
  versions can still be read; earlier versions cannot read the new files.
- The commands no longer import sympy and pandas before they need them.
- `awesomepkf-simulate` no longer accepts `--plot` and `--save-history`, which it ignored.

### Documentation
- Corrected statements that no longer matched the code: the UKF on non-additive noise (multiplicative
  models, UKF docstrings), the models each filter accepts, the allowed seeds, `lambda_`, when the filters read
  the model matrices, the identifiability of the noise EM with `block_diagonal=True`, the usage of
  `run_filter`, and the text cells of tutorials 01-05 and 07 (PF and PPF proposals, Lerner weights, sigma-point
  counts, Lotka-Volterra invariants, resampling).
- `experiments/`: the classical "refit" is described as the likelihood (KL) fit, not as the best member of its
  class; the back-action trade-off penalty is 7.0 % at A^xy = 0.5 (the README said ~20 %); run times of the
  six smoothers since 2.19.0; what the spread of `em_observability.py` and the `Axy_only` row of
  `backaction_oscillator.py` mean.
- `experiments/em_realdata.py` takes its verdict from a Granger test on all the lags of a VAR of order BIC + 1. The
  tests at lag 1 alone often find a link that does not exist when the truth is a VAR(2) (32 to 61 % of the records). The
  seven verdicts do not change. The text no longer says that chi2 rejects too often, nor that the surrogates protect
  from a wrong order.
- All the tutorials are executed again with this version, with their outputs.

### Tests
- `test_oracles.py` checks the filters, smoothers, sigma-point sets, particle weights, EM steps and metrics
  against independent computations (dense Gaussian conditioning, one step recomputed, hand values).
- `test_guards.py` checks the cases of **Fixed** and the new warnings.
- `test_scale_invariance.py` runs the filters, smoothers, EM, metrics and diagnostics in several units, and on
  singular covariances.

## [2.19.0] - 2026-12-12

Results change for some models and metrics: see **Fixed** (Lotka-Volterra models, scoring of augmented
models, NEES of a collapsed covariance, particle filters at the first step and with correlated noises,
UKF with non-additive noise, LERNER2002 sigma points, `pmm_to_linear_params`, partial EMs). New command
`awesomepkf-gui`; minimum versions `numpy>=1.25` and `sympy>=1.14`.

### Added
- `ParamLinear.from_model(model, verbose=0)` and `ParamNonLinear.from_model(model, verbose=0)` build the
  parameter object straight from a model instance, replacing the `get_params()` / `pop("dim_x")` /
  `pop("dim_y")` boilerplate. Scripts outside the test suite no longer need to import the test helpers
  `make_param_linear` / `make_param_nonlinear` from `awesomepkf.tests.conftest`; those helpers remain, as
  thin wrappers, for the tests. The scripts of `experiments/` (including `paper_tsp/`) use it wherever they
  built the parameters unchanged from the model; the few that modify them first keep the explicit form.
- `NonLinear_PPF` (and `NonLinear_PPS`, built on it) now check numerically, when the filter starts,
  that the noise is additive with identity input, `g(z, w) = g(z, 0) + w`. The proposal, the weights
  and the FFBSm backward kernel are closed-form only in that case. When the check fails
  (multiplicative or state-dependent noise as in `model_x1_y1_multiplicative` and
  `model_x1_y1_LotkaVolterra_pairwise`, noise entering through a nonlinearity as in the pairwise
  embedding of the "classic" models, or a linear model with `B != I`), the filter still runs — no
  result changes — but a warning says that the output is not the particle filter/smoother of the
  model, and the new attribute `additive_noise` is `False` (`True` when the check passes, `None`
  if `g` could not be evaluated). The check uses a private random generator: the filter's random
  stream is unchanged.
- Tests `TestPPFAdditiveNoiseCheck` in `awesomepkf/tests/test_particle_filters.py`.
- The PyQt6 graphical interface `awesomepkf.gui` (`python -m awesomepkf.gui`, extra `[gui]`) is now
  versioned and shipped with the package: single run, comparison, sensitivity sweep, smoother tabs,
  TOML presets (`awesomepkf/gui/presets/`), and the headless runner `awesomepkf.gui.headless`. Its
  `[model.overrides]` reach the model (see Fixed). Tests in `awesomepkf/gui/tests/` (pytest-qt).

### Fixed
- Lotka-Volterra models (`model_x1_y1_LotkaVolterra_pairwise` / `_augmented`). **Results change for these
  models.**
  - The constants are now the C1 set described in tutorial 05, with equilibrium (0.47, 26.7) and a cycle of
    about 20 steps. The code used another set, with a cycle of about 700 steps.
  - The noise variances drop from 0.40 / 0.44 to 0.01, so the cycle is no longer swamped by the noise.
  - The augmented model now uses the same Suris integrator as the pairwise one, instead of an explicit
    Euler scheme, which is unstable at these rates. It now describes the same process.
  - Over 5 seeds and 300 steps, the median NEES of EPKF/UPKF/UKF goes from 24 (EPKF) or inf (UPKF) to 1.03,
    and the augmented model no longer fails (2 failures out of 5 before).
  - A test checks that the augmented model reproduces the pairwise one.
Results change for the cases below; each fix comes with a test that failed before it.
- **PF, PPF and PPS ignored `y_0` when they started the particle cloud**: the particles were drawn
  from the prior `p(x_0)` with uniform weights, while `x_0` and `y_0` are correlated in `Pz0` for
  every shipped nonlinear model. They are now drawn from `p(x_0 | y_0)` — exact, `z_0` being
  Gaussian — as the first estimate already was. On `model_x1_y1_Sigma_pairwise` the PPS error
  against the exact smoother at k = 0 drops from 0.25 to Monte-Carlo level.
- **`pmm_to_linear_params` squared the noise covariance**: it returned `B = √mQ` together with
  `mQ`, and the library uses `B mQ Bᵀ`. It now returns `B = I`; the model built from it is
  stationary at `Pz0`, as intended. The test simulator used the same wrong convention.
- **`Linear_PKS(method="VAR")` could return a wrong trajectory without error** when `R = B Q Bᵀ`
  is singular but its Cholesky succeeds by rounding (`model_x3_y1_AQ_augmented`: error 0.28 against
  the exact smoother). It now raises `CovarianceError` (`matrix_name="BmQBT"`) as it already did
  when the Cholesky fails; use `MBF`, `BF` or `MF-info` on augmented models.
- **`NonLinear_PF` ignored the cross-covariance `M` between process and observation noise**, non-zero
  in every shipped "classic" model. Given the process noise it draws, the likelihood now uses
  `u | t ~ N(Mᵀ Q⁻¹ t, R − Mᵀ Q⁻¹ M)`. It now rejects `ParamLinear`, whose `h` acts on `x_n`
  (pairwise block `A_yx`), not on `x_{n+1}`: use `Linear_PKF` or `NonLinear_UKF`.
- **The LERNER2002 sigma-point set added Wan's corrective term `1 − α² + β` to `Wc[0]`**, which broke
  its exact second moments (Var(x²) = 4.94 instead of 2 for x ~ N(0, 1)). `Wc = Wm` now.
- **`NonLinear_UKF` treated every noise as additive**: it evaluated `f(σ, 0)` and added `Q` (and `R`
  after `h(σ, 0)`), which drops the factor `(1 + x²)` on the noise of `y` in
  `model_x1_y1_multiplicative_augmented` — predicted variance of `y` about 100× too small. The UKF now
  checks numerically, when it is built, whether `f(x, t) = f(x, 0) + t` and `h(x, u) = h(x, 0) + u`
  (new attribute `additive_noise`); when not, it runs the augmented UKF: sigma points on `[x; ξ]`,
  `[t; u] = L ξ` with `L Lᵀ = mQ`, `f` and `h` evaluated on the same points, no `Q`/`R` added (the
  cross-covariance `M` and a singular `mQ` are handled exactly). The Monte-Carlo / UKF ratio of the
  predicted variance goes from ~97 to 1.00 ± 0.01 (degree-5 sets) or 1.03 (wan2000, cpkf).
  Additive models keep the previous path and give identical results; `NonLinear_UKS` inherits the fix.
- **`BaseModelFxHx.jacobiens_g` hard-coded the noise Jacobian** `[[I, 0], [dh/dx, I]]`. It is now
  built from the symbolic `df/dt` and `dh/du`, which changes the EPKF/EPKS on non-additive models
  (`model_x1_y1_multiplicative_augmented`: `df/dt = diag(1, 1 + x²)`); additive models are unchanged
  except for `dh/du = 0` on noiseless observations, which multiplies a zero noise.
- **PF and PPF reported a prediction that was not one**: `Xkp1_predict` / `PXXkp1_predict` were the
  moments of the cloud *before* propagation, and the PPF ignored the weights. The PF now uses the
  propagated cloud with the current weights; the PPF uses `Σ w_i N(g_x(z_i), Q)`, i.e. mean
  `Σ w_i g_x(z_i)` and covariance spread + `Q`. Only the reported prediction changes: filtered
  estimates, and the PPS smoothed estimates, do not depend on it. On a scalar linear model the
  prediction error against the exact Kalman filter drops from 0.51 (PF) and 0.38 (PPF) to
  Monte-Carlo level.
- **PF and PPF revived dead particles**: the previous weights were floored at `EPS_ABS` before the log,
  so a particle of weight 0 got weight `≈ 1e-12 × likelihood` back. A zero weight now stays zero.
  Results change only when some weight underflowed to 0 between two resamplings.
- **`--config` overrides were ignored** (CLI, GUI single run, `awesomepkf.gui.headless`): the values of
  `[model.overrides]` were set on `runner.param` after the filter was built, where nothing read them.
  They are now passed to the model factory (`model_kwargs`), as the Sensitivity sweep already did;
  an unknown name raises `ParamError`. Shortcut: a scalar baked into the symbolic model at
  construction (`a`, `b`, `c`, `d` of `model_x1_y1_multiplicative`, `KAPPA`, `R_MIN` of
  `model_x2_y1_classic`…) still has no effect when overridden; constructor arguments (`q_y`…) do.
- **Data files were read by column position**: a time or index column, or Y written before X, shifted
  every value into the wrong slot (or raised a misleading "order" error). Columns are now picked by
  name (`X*`, `Y*`); other columns are ignored, the Y dimension is checked when the file has no X.
- **`InvertibleMatrix` refused matrices with condition number above 1e12**, which aborted runs whose
  `R` (or `Σ`) is ill-conditioned but invertible in float64. The FAIL threshold is now `1/eps ≈ 4.5e15`
  (the VAR guard uses the same bound); the inversion-residual check still catches a bad inverse.
  Runs that used to abort between the two thresholds now complete.
- **`back_action_lrt` could not see back-action carried by its `param`**: the restricted fit kept the
  `A_xy` block of `param` fixed, so passing the true model (with back-action) gave `Λ ≈ 0`, `p ≈ 1`
  ("no back-action") on data that have it. Both fits now start from `A_xy = 0`, whatever `param`
  carries. Unchanged when `param` has `A_xy = 0`, as the documentation asked.
- **The partial EMs ignored `param.B`**: `estimate_dynamics_em` held the noise fixed at `mQ` and
  `estimate_noise_em` started from `mQ`, while the library's process covariance is `B mQ Bᵀ`. On
  `model_x1_y1_AQ_classic` (`B ≠ I`) the dynamics EM found spurious couple blocks (`A_xy ≈ -0.18`,
  `A_yy ≈ -0.14` instead of 0). Both now use `B mQ Bᵀ`; models with `B = I` (the `*_AQ_pairwise`
  ones) are unchanged.
- **Augmented models scored their exact `y` part** (`utils.metrics.compute_errors`):
  - **The bug:** given the full augmented state `[x; y]`, MSE and MAE averaged in the `y` components,
    whose error is 0 by construction. MSE came out about `dim_x/(dim_x+dim_y)` too low (half on the
    x1_y1 models), so in the GUI and CLI an augmented UKF looked twice as good as the pairwise filters.
  - **Now:** MSE, MAE and NEES score `x` only. `list_mses_X_and_Y` / `list_maes_X_and_Y` are still
    reported. Callers that already pass `x` alone are unchanged.
- **NEES hid a collapsed covariance** (`compute_errors`):
  - **The bug:** a step whose covariance cannot be inverted (P = 0 after a PPF particle collapse) went
    through a pseudo-inverse and added 0 to NEES. A collapsed filter therefore looked conservative.
  - **Now:** that step gives `inf`. Steps with a non-finite covariance are still left out, but are counted
    in the new keys `nees_steps_dropped` and `nis_steps_dropped`.
- **Valid ill-conditioned matrices stopped the filter** (`InvertibleMatrix`):
  - **The bug:** the inversion residual `‖I − M M⁻¹‖` grows like cond·eps even for a stable inverse, so
    non-diagonal S, Σ or R matrices failed near cond 1e12. That is well below the 1/eps limit set above.
  - **Now:** the residual is relative (divided by `‖M‖‖M⁻¹‖`). Results change only for runs that used to
    stop with `InvertibilityError`.
- **Underflow was a fatal error** in nonlinear models: `exp(-800)` rounds to 0 harmlessly, but it raised
  `NumericalError`, and one extreme particle stopped the run (37 of 100 Lotka-Volterra runs). Underflow
  is now ignored; overflow, division by zero and invalid operations still raise.
- **Some parameter overrides did nothing** (`create(name, **overrides)`, GUI, TOML `[model.overrides]`):
  - **The bug:** a constant read by `symbolic_model` was compiled into `g`/`f`/`h` at construction, so a
    later override was set but had no effect. This hit `a`/`b`/`c`/`d` of `model_x1_y1_multiplicative`,
    `a`/`c`/`d` of `model_x1_y1_pairwise_param` and `KAPPA` of `model_x2_y1_classic`, and sensitivity
    sweeps over them were flat.
  - **Now:** the expressions are recompiled after an override. Results change for those overrides.
- **GUI**:
  - Cancel now frees the tab. Before, the Run button stayed grey until restart.
  - Closing the window during a run waits for it to stop. Before, the process aborted (SIGABRT).
  - PF and PPF show NIS as "—", in the tables and in headless mode. Before, a fake `0.0000` came from
    a placeholder innovation at k=0.
  - An untouched parameter panel no longer sends `R_MIN=0` on `model_x2_y1_classic`. The spinbox's
    6-decimal rounding of `1e-8` was read as a user change. Results change for that model in the GUI.
  - Sensitivity tab:
    - The NEES reference line is drawn at `dim_x`, the value a consistent filter reaches. It was at 1.
    - The failure popup gives how many runs failed per filter. Before, it always said "every run".
    - An `n_particles` sweep uses distinct integers ≥ 1 and refuses the filters it does not affect.
      Before, the default range gave 0 particles.
  - Loading a preset in the Comparison tab drops earlier parameter edits, even on the same model.
  - The headless runner (`--no-gui`) also runs the smoother and uses `joseph` when the config asks for
    them. It now reuses the tabs' worker.
  - "Save Session" writes the configuration of the run on screen, not the widgets edited since.
  - The Joseph checkbox is now labelled "Joseph form for the smoothed covariance". The filters always
    use the Joseph update, so the box only changes the smoother's backward covariance. Its tooltip
    implied it switched the filter's update.

### Removed
- `awesomepkf.utils.csv_to_parquet` (a standalone CSV → Parquet converter) and the model method
  `BaseModelNonLinear.plot_jacobian_dynamic`: nothing in the library, tests, notebooks or experiments
  used them. `pandas.read_csv(...).to_parquet(...)` does the conversion in one line.
- `utils.metrics.check_equality`, which nothing used.

### Dependencies
- `rich` and `chardet` are no longer required. Install the extras `[pretty]` (coloured tables) and
  `[encodings]` (detection of non-UTF-8 data files), or `[all]`. Without them, tables print as plain
  `key: value` lines and a data file that is not UTF-8 is read as latin-1.
- Minimum versions raised to what the code needs: `numpy>=1.25` (`np.exceptions`, used in 13 places,
  does not exist in 1.24) and `sympy>=1.14` (with 1.12 or 1.13, batch evaluation of
  `model_x1_y1_ExpSaturant_classic` fails).

### Changed
- Packaging:
  - New command `awesomepkf-gui`. Without PyQt6, the GUI now says to install `"awesomepkf[gui]"`
    instead of failing on a bare `ModuleNotFoundError`.
  - The `gui` extra no longer installs `pytest-qt`. The GUI tests use the new extra `gui-test`.
  - The `NNModel` install hint quotes `"awesomepkf[nn]"`, which zsh needs.
  - The CI build job runs `twine check` and smoke-tests the installed wheel.
  - A test keeps `__version__` equal to the package version.
  - The package ships a `py.typed` marker, so type checkers read its annotations.
  - Neither the wheel nor the sdist ships the tests anymore (also for `pip wheel .`), and the sdist
    no longer includes `experiments/README.md`.
  - `awesomepkf-simulate` prints known errors on one line, with their cause (e.g. the list of model
    names), instead of a traceback, like the filter commands. The filter commands also add the cause.
  - `apidoc/installation.md`: the GUI is shipped. `rich` and `chardet` are extras, now listed
    (`pretty`, `encodings`).
- CI runs the GUI tests (PyQt6, offscreen). The PyPI publish workflow now checks that the tag matches
  the package version and runs the tests before building. Only a separate job, after the build
  succeeds, holds the publishing token.
- `experiments/`, with no change in results:
  - TSP §4 scripts no longer truncate x̂ and P before `compute_errors`, and they exit with status 1 when
    a run fails. The tables still print on the successful seeds.
  - §5 imports `yfinance` only when there is no cache. It prints the sha256, date range and row count of
    the S&P 500 data, which Yahoo's terms keep out of the repository.
  - The ENSO data (NOAA, public domain) is versioned with a README giving its source.
  - `conditioning_exact.py` finds the failing library frame again after the `prg` → `awesomepkf`
    rename, and it asserts that the functions it replaces still exist.
  - `experiments/README.md`: corrected the confidence interval, the durations and the figure paths.
  - `em_identification`, `em_observability` and `lrt_vector` no longer change the caller's working
    directory when imported.
  - CI imports every `experiments/` script, so a library change that breaks one fails the build.
  - The chemostat series read by `em_realdata.py` is versioned, with a README citing its source
    (Blasius et al., figshare, doi:10.6084/m9.figshare.10045976).
  - Removed `schematic_smoothers.py`, which nothing referenced.
  - `reducibility_results.json` is no longer versioned, like the other results.
- `model_x1_y1_Gordon_classic` is renamed `model_x1_y1_GordonTI_classic`. Its forcing `8 cos(1.2 k)` is
  frozen at `k = dt`, so it is a time-invariant variant of the Gordon et al. (1993) benchmark, not the
  benchmark itself. The old name still works with a `DeprecationWarning` and is no longer listed.
Behaviour on bad input or in crash paths only; no numerical result changes.
- `N=None` without a `data_generator` raises `ParamError` (`simulate_N_data`, `process_N_data` and
  every filter's `process_filter`): the internal simulator never ends, so the call used to loop forever.
  `N=None` with an external generator is unchanged.
- The model factories (`ModelFactoryLinear.create`, `ModelFactoryNonLinear.create`, hence
  `FilterRunner(model_kwargs=…)`) raise `ParamError` on an override the model does not have, instead of
  ignoring it silently (`alpah=2.0` used to do nothing).
- `FilterRunner.run()` on a data file without X columns (real data) no longer crashes after filtering:
  the error computation, which needs the true states, is skipped.
- `FilterRunner.run()` with `verbose=0` no longer computes the error report, which only verbose > 0
  displays. Callers at `verbose=0` (GUI) compute their own metrics.
- `compute_errors` raises `ValueError` when its lists do not have one entry per step. Before, one extra
  covariance paired every step with the wrong `P`, and a short `x_true` was broadcast, both silently.
  The GUI now takes the innovations from the same steps as the states.
- New tests:
  - The augmented nonlinear models are pinned to their pairwise base: `g_aug([x; y; y]) = [g(x, y); y']`.
  - `NNModel` (TSP section 5): Jacobian against finite differences, batch evaluation, same seed giving
    the same network. These tests are skipped without torch.
- Speed, with identical results (histories bit for bit; NEES/NIS within the last digit). On a mixed
  PKF/EPKF/UPKF/UKF/PPF/PF run of 400 steps, total time drops from 2.09 s to 1.75 s:
  - `compute_errors` solves all well-conditioned steps at once. Only the other steps go through the full
    `InvertibleMatrix` diagnostics. This is about 20× faster at N=2e4.
  - `HistoryTracker.record` no longer deep-copies a step, since every filter already copies its arrays
    when it builds the step.
  - Plot preparation stacks each column once instead of building a `pd.Series` per row. This is about
    50× faster.
- Clean-up, with no change in results:
  - The two copies of `_init_random_params` and the five copies of the augmented prior are now
    `utils.generate_matrix_cov.init_random_params` and `augment_prior`. An explicit `seed` is now
    honoured; the default stays 9.
  - The two spec-model classes share one constructor.
  - `not report.is_ok and not report.is_valid` is now `not report.is_valid`.
  - Fixed the `model_x2_y2_augmented` docstring: dim_x = 4, dim_y = 2.
- GUI internals:
  - The sweep and headless runner reuse `FilterWorker.execute()` instead of their own copies of the
    smoother replay and of the metrics.
  - Removed dead code: `smoother_class_for`, `FILTER_SUPPORTS_SMOOTHER` (use `name in SMOOTHER_MAP`),
    and signals nothing listened to.
  - The GUI imports `awesomepkf.*` instead of the deprecated `prg.*`. It no longer warns at start-up.
  - The GUI shows the library version. It used to show a stale `2.9.0`.
- CLI `--data-filename`: a path that exists as given (absolute, or relative to the current directory) is
  used as is; otherwise the name is looked up in `data/datafile/` as before. A missing file now exits
  with `[FILE ERROR]` (code 2) instead of a traceback. NaN in the X columns of a data file is rejected
  with a clear message (it made every error NaN), and file-reading errors keep their cause in the
  `FilterError` message.
- `estimate_pmm_params` raises `ParamError` on NaN / Inf in the X or Y column, or on a constant
  column when standardising, instead of returning NaN parameters. The two partial EMs build their
  working parameters the same way (one shared helper).
- Removed an unreachable "underflow after exp" branch in the particle-filter weight normalisation
  (the largest normalised weight is 1, so the total cannot underflow).
- `Linear_PKS` on augmented models (`*_AQ_augmented`, where y is a function of x): the RTS pass
  crashed with `CovarianceError` because the joint prior is singular. When that prior is singular but
  positive semi-definite (augmented model, or `mQ = 0`) RTS now uses the pseudo-inverse gain, which is
  exact there, and agrees with BF to 1e-16; an indefinite prior still raises `CovarianceError`. The two-filter methods (2F/MF, DWY), which
  need the inverse of that prior, raise `ParamError` naming RTS, BF and MBF instead of a bare
  `LinAlgError: Singular matrix`; the VAR error says the same. Results of runs that used to complete
  are unchanged.
- Faster particle filters: the nonlinear models evaluate `g`, `f`, `h` and their Jacobians on a whole
  batch of particles in one call (they looped over the particles in Python). PF/PPF runs are 3 to 40
  times faster; results agree to round-off (≤ 2e-15 on the shipped models).
- Faster `Linear_PKF`: the per-step covariance and invertibility checks take an exact fast path when
  the matrix is clearly valid (same verdict as the full diagnostic report, which is still built
  otherwise). Results are bit-identical.
- Removed dead code: `awesomepkf/classes/history_tracker/_demo.py` and the unused private
  `_step_repr` of the step-aware exceptions.

---

## [2.18.1] - 2026-12-04

Documentation and maintenance release: no change in filtering or smoothing results.

### Added
- **`experiments/paper_tsp/run_paper_appendix_e.py`**: reproduces Appendix E of the TSP paper (models
  `model_x2_y1_pairwise` and `model_x2_y2_pairwise`: tables at seed 42, 30-seed MSE sweeps, state figures).
  The manuscript referred to a `prg.run_paper_appendix_e` module that was never committed.
- **Documentation site** (MkDocs Material + mkdocstrings, sources in `apidoc/`, `mkdocs.yml`): installation,
  quick start, filters and smoothers, learning, a model catalogue and a CLI reference both generated at build
  time from the code (`tools/mkdocs_hooks.py`), tutorials, paper reproduction, API reference, citation.
  New `docs` extra; `.github/workflows/docs.yml` builds it in strict mode on every push and deploys it to
  GitHub Pages on a published release (once the repository variable `PAGES_ENABLED` is `true`) or by hand.

### Changed
- CI tests Python 3.13 and 3.14 as well (3.10 to 3.14, as declared in the classifiers).
- README shortened: the details now live on the documentation site, which it links to.

### Fixed
- `LinearSigma.latex_model()` raised `AttributeError` (no `mQ`) for the three `*_Sigma_pairwise` models:
  `LinearSigma` now sets `mQ = Q1 - A Q2ᵀ`, the joint noise covariance `ParamLinear` already derived from
  `(sxx, syy, a, b, c, d, e)`. Filtering results are unchanged (filters read `mQ` from `ParamLinear`).
- `FilterRunner` docstring documented `verbose`, `plot`, `save_history`, `base_dir` instead of the
  `options` (`RunOptions`) and `model_kwargs` arguments.

## [2.18.0] - 2026-12-02

Packaging release: no change in results (full test suite unchanged, Table III of the TSP paper reproduced
identically from the moved script).

### Changed
- **Import package renamed `prg` → `awesomepkf`**, the name of the distribution. The generic name `prg` clashed
  with other libraries (pmmforecast shipped a `prg` package until 0.25). `import prg` and `import prg.<module>`
  keep working through a deprecated alias that returns the very same module objects as `awesomepkf.<module>`
  (same classes, so `isinstance` checks and monkeypatching behave as before), with a `DeprecationWarning`; the
  alias will be removed in 3.0. Console scripts, tests, notebooks, experiments and docs use `awesomepkf`.
- **`import awesomepkf` no longer loads matplotlib, pandas, sympy or rich** (≈ 1 ms instead of 0.8 s warm and
  several seconds on a first import): the public names are imported on first access (PEP 562) and those
  dependencies are imported when a feature needs them (`awesomepkf.utils.lazy.lazy_import`).
- **Importing awesomepkf no longer changes `matplotlib.rcParams`**: `awesomepkf.utils.plot_settings` only defines
  constants, and its new `apply_style()` is applied when awesomepkf itself first draws a figure. User figures
  keep their own style; awesomepkf's figures look as before.
- **Paper scripts moved out of the package**: `run_paper_section4*.py` and `run_paper_section5*.py` are now in
  `experiments/paper_tsp/` (run them from a clone: `python experiments/paper_tsp/run_paper_section4.py`). Run
  from an installed package they used to write a `papier_NonLinearPKF/` folder next to `site-packages`.
- **License: AGPL-3.0-or-later** (was AGPL-3.0-only), like pmmforecast, awesomePMC and awesomeTMC; README gains a
  License section.
- PyPI metadata: development status "5 - Production/Stable" (was "3 - Alpha"), Python 3.13 and 3.14 declared,
  links to the issues, changelog, citation file and paper.

### Added
- `codemeta.json` (CodeMeta 3.0), so that HAL can pre-fill software deposits.

## [2.17.0] - 2026-11-29

Library release: two fixes that change results (`NonLinear_UKF` with correlated
process/observation noise; `ParamLinear` whose callables could disagree with `A` / `B`)
and a new two-filter smoother with a backward likelihood filter in information form.

### Fixed
- `NonLinear_UKF`: for nonlinear models, the cross-covariance `M = mQ[:dim_x, dim_x:]`
  between the process noise and the observation noise (same instant) was ignored in
  the update step, although the simulator applies it. The update now adds `M` to
  `P_xy` and `H·M + (H·M)ᵀ` to `P_yy`, with `H` the statistical linearisation of `h`
  around the predicted law (`H = P_xyᵀ P_xx_pred⁻¹`; exact when `h` is linear). Models
  with independent noises (`M = 0`) follow exactly the previous code path. On the
  default "classic" nonlinear models (noise correlation 0.54–0.61) the UKF now matches
  the UPKF (e.g. `Cubique_classic`: filter NEES 0.52 → 0.99, MSE −7 %).

- `ParamLinear`: the callables `g`, `f`, `h` and `jacobiens_g` are now evaluated from the
  object's own `A` and `B` instead of being the bound methods of the *model* object
  (which keeps its own matrices). They could silently disagree with `param.A` /
  `param.B` — when `A` in the constructor kwargs was not the model's, or after the
  `A` / `B` setters — and `Linear_PKF` then predicted the mean with one matrix and the
  covariance with another (RTS and DWY differing by O(1)). The `g` / `f` / `h` /
  `jacobiens_g` kwargs are still accepted but no longer used. `Linear_PKF` also takes
  the predicted mean from the same snapshot of `A` as the predicted covariance.
  Results are unchanged whenever the callables and the matrices agreed.

### Changed
- `NonLinear_UKS` logs a warning at construction when the noises are correlated: the
  forward pass is corrected, but the classical RTS backward recursion in X alone is
  then not the exact smoother (use `NonLinear_UPKS` / `NonLinear_EPKS`).

### Added
- `Linear_PKS_MF(backward="information")` (facade keys `"MF-info"` / `"2F-info"`): the
  two-filter smoother with a backward *likelihood* filter in information form — the
  pairwise counterpart of the classical Mayne–Fraser backward filter. It runs on the
  reduced model (measurement differencing `ỹ_n = y_{n+1} − A^yy y_n`, decorrelated
  transition `Ã = A^xx − R^xy (R^yy)⁻¹ A^yx`), inverts neither `A` nor `Ã`, uses no
  prior moments (no Lyapunov pre-pass) and only requires `R^yy ≻ 0`. Each record gets
  `Thetak_backward`, the information of the future `Θ_n`. With `joseph=True` the fusion
  uses the square-root Joseph form, valid when `Θ_n` is singular. The default
  (`backward="posterior"`, keys `"MF"` / `"2F"`) is unchanged. Same estimate as RTS to
  machine precision; with a diffuse prior (`Pz0 = 1e8·I`) it stays within 1e-9 of the
  batch solution where the posterior pass drifts to 4e-4.
- Tests `TestLinearPKSMFInformation` in `prg/tests/test_linear_pks.py`.
- Tests `TestCorrelatedNoise` in `prg/tests/test_nonlinear_uks.py`.
- Tests `TestParamLinearSingleSourceOfTruth` in `prg/tests/test_linear_pkf.py`.

---

## [2.16.7] - 2026-10-15

Scripts of the back-action paper only (no change to the library code).

### Changed
- `experiments/em_realdata.py`: the real-data test adds a parametric bootstrap from the
  restricted VAR(1) fit (new `p_boot` column), the 95% quantile of the surrogate
  null, a BIC selection of the VAR order (`var_order_bic`), a pairs-block bootstrap
  for the chemostat `A_xy` confidence interval (transition pairs are resampled, so
  no junction transitions are created), and the distribution of `Λ` over ~110
  circular shifts of the driver as a negative control.
- `experiments/em_lrt.py`: the power intervals of Fig. 3(b) are Clopper–Pearson
  instead of Wald.
- `experiments/lrt_vector.py`: the exact-LRT optimiser polishes each BFGS end point
  with Nelder–Mead, so the optimum no longer depends on the BFGS convergence flag.

---

## [2.16.6] - 2026-10-10

Fixes to the partial-EM back-action estimator and test in `prg.learning`, and updated
scripts of the back-action paper.

### Fixed
- `prg.learning.em_partial_dynamics.estimate_dynamics_em`: when only one of `A_xy`,
  `A_yy` is learned (e.g. the `H0` fit `learn_back_action=False`), the M-step is now
  the restricted maximiser. The other row's residual is regressed out through `Q`
  (`Q_yx Q_xx^{-1}`, resp. `Q_xy Q_yy^{-1}`). The former row-wise OLS ignored
  `Q_xy != 0` and converged to a non-maximiser (`A_yy` off by up to 0.02 on a scalar
  model with `Q_xy = 0.05`).
- `back_action_lrt`: the EM end points now only seed a direct BFGS maximisation of
  the exact `y`-log-likelihood (new `polish=True` keyword; `polish=False` gives the
  EM-only statistic, with the corrected restricted M-step). EM's plateau stop left
  the free fit short of the maximum along weakly observable directions and biased
  `Λ` downward. On the p=2, q=1 null model of `experiments/lrt_vector.py`, Λ now
  equals the directly maximised statistic to < 1e-7 (EM alone: mean ≈ 1, size ≈
  0.01, instead of mean ≈ 2, size ≈ 0.05 under `χ²_2`).

### Changed
- `experiments/lrt_vector.py`: Λ is computed twice on every record, by direct BFGS
  maximisation of both exact `y`-log-likelihoods (the statistic the back-action paper
  reports) and by the library's EM alone (`back_action_lrt(..., polish=False)`, kept
  as a diagnostic).
- `experiments/backaction_oscillator_classC.py`: AIC/BIC count the identifiable
  dimension of each `y`-law (4, 4, 6) instead of the raw parameter counts, and report
  in how many realizations each model is preferred.
- `experiments/em_identification.py`, `experiments/unified_backaction_cost.py`: panel
  titles and legend labels only (same numbers).
- `notebooks/tutorial_10_learning_and_testing.ipynb`: the LRT section says that the EM
  end points are polished by direct maximisation.

---

## [2.16.5] - 2026-10-10

Paper-reproduction scripts only: **no change to `prg/`** apart from the version string,
so the installable package behaves exactly as 2.16.4.

### Added
- Scripts of the back-action paper (*When the Observation Drives the State: Learning and
  Testing Back-Action in Gaussian Pairwise Markov Chains*):
  - `experiments/unified_backaction_cost.py`: exact (N -> infinity) state-MSE cost of
    ignoring back-action for several classical competitors, and the power of the
    back-action LRT, on one scalar model as A^xy grows.
  - `experiments/backaction_oscillator_classC.py`: the out-of-class oscillator against
    the classical class with R^xy free, with one and two latent states (exact
    y-likelihood, fitted poles, held-out Diebold--Mariano tests, AIC/BIC).
  - `experiments/capacity_counterexample.py`: random scalar models for which no
    stationary classical model reproduces the pairwise smoother, and the best stable
    classical penalty on them.
  - `experiments/estimability_petetin.py`: state-MSE penalties on the
    Petetin--Desbouvries model, where the back-action test has no power.

### Changed
- `experiments/petetin_kl_comparison.py`: panel (a) title.
- `experiments/README.md`: mapping of the back-action paper's figures and tables to
  their commands, runtimes and expected numbers (Table II needs
  `em_observability.py --Ns 500 --inits 5 --iters 60|250|1000`).

---

## [2.16.4] - 2026-10-10

Paper-reproduction scripts only: **no change to `prg/`** apart from the version string,
so the installable package behaves exactly as 2.16.3.

### Added
- `experiments/schematic_elimination.py`: the smoothing letter's Fig. 1 (the three
  block-elimination orders of the block-tridiagonal matrix J).
- `experiments/conditioning_exact_joseph.py`: the accuracy study with an extra
  two-filter variant, the library's backward filter followed by a Joseph-form fusion.
  Its maxima and aborts are those of 2F in every regime (the failures arise in the
  prior-moment backward chain, not in the fusion).
- `experiments/bench_letter.py`: run time of the six smoothers (total, forward filter,
  smoothing pass) on random pairwise models up to (p,q) = (20,10).

### Changed
- `experiments/conditioning_exact.py`: "fails" is printed in bold above every panel of
  the letter figure (now Fig. 2); the compact random-family records also keep the
  cancellation factors (kappa).
- `experiments/README.md`: letter mapping updated (Fig. 1 schematic, Fig. 2 accuracy).

---

## [2.16.3] - 2026-10-10

Paper-reproduction script only: **no change to `prg/`** apart from the version string,
so the installable package behaves exactly as 2.16.2. Makes the printed figure of the
smoothing letter reproducible from a released version.

### Changed
- `experiments/conditioning_exact.py`: the letter figure (`--letter-fig`) now draws
  only the maximum over the models (`--letter-stat max`, the default; `both` restores
  the median and maximum curves), with 2x2 panels at 80 % of the page width and
  unchanged fonts (`--letter-scale 0.8`, the default; `1` for full width); the
  y-axis reads "maximum covariance error".

---

## [2.16.2] - 2026-10-09

A large condition number no longer invalidates a covariance. Found by running the
smoothing letter's accuracy study on classical (textbook) models.

### Fixed
- **Ill-conditioned covariances were altered or refused.** `CovarianceMatrix`
  declared any covariance with condition number >= 1e12 invalid, even when positive
  definite. Two consequences:
  - the filter (`PKF._check_covariance`) "regularised" such covariances in place by
    adding eps * I with eps = 10 * (lambda_max / 1e12 - lambda_min). Under a broad
    prior (P0 = 1e10 I) eps is about 0.1, which swamps the well-determined
    directions: on 11 of 80 random textbook models the RTS smoothed covariance was
    wrong by O(1) at the first steps (relative error up to 3.3 against a 60-digit
    reference; 1.4e-5 without the regularisation), and every smoother built on that
    filter was contaminated;
  - models with such a noise covariance or prior (e.g. nearly noiseless
    measurements) were refused at construction with a misleading "not positive
    semi-definite" message (26 of the 1920 sweep points of the classical study,
    25 of its 80 models at the smallest measurement noise).

  A large condition number now yields a WARNING only. Automatic regularisation
  (`CovarianceMatrix.regularize`) corrects only zero or negative eigenvalues, with a
  margin relative to the scale of the matrix instead of an absolute 1e-9 floor (kept
  only for a zero matrix); a positive definite matrix is never modified, whatever its
  scale or conditioning.
- The particle filters (`NonLinear_PF`, `NonLinear_PPF`) fall back to a minimal,
  scale-relative diagonal shift (`cholesky_eps`) when a positive definite but very
  ill-conditioned covariance does not factorise in float64.

### Changed
- Covariance-validation errors now name the matrix and the failed check
  (`DiagnosticReport.failure_messages`) instead of "not positive semi-definite".

### Added
- `prg/tests/test_covariance_conditioning.py` (5 tests; 3 fail on 2.16.1).
- `experiments/conditioning_exact_classical.py`: the letter's accuracy study on
  textbook models y = Hx + v (requires 2.16.2). The pairwise study
  (`conditioning_exact.py`) gives identical results with 2.16.1 and 2.16.2.
- `experiments/conditioning_exact.py`: the slow-mixing regime is labelled "U: poles
  near the unit circle" in the figures (stored key "M" unchanged).

---

## [2.16.1] - 2026-10-09

Paper-reproduction scripts only: **no change to `prg/`** apart from the version
string, so the installable package behaves exactly as 2.16.0. Makes the printed
figure of the companion smoothing letter reproducible from a released version.

### Changed
- `experiments/conditioning_exact.py`: the letter figure (`--letter-fig`) is now a
  full-page-width 2x2 grid by default (`--letter-layout 2x2wide`; `1x4` and the
  former one-column `2x2` remain available), with per-panel y-ranges, panel titles
  (a)-(d) naming the regimes, `log10(.)` axis labels, the median drawn with markers
  and the maximum as a thin line, larger abort/indefinite markers in the grey strips. `meta.library.dirty` is now a boolean.
- `experiments/check_elimination_full.py`: docstring maps its rows to Proposition 1.

---

## [2.16.0] - 2026-10-08

Three numerical-robustness fixes found while measuring the six linear smoothers
against a 60-digit reference for the companion smoothing letter, and the scripts
that reproduce that letter. Default behaviour is unchanged except where it was
wrong (2F/DWY divergence, spurious singularity aborts).

### Fixed
- **2F and DWY: backward-filter divergence.** The backward filter shared by
  `Linear_PKS_MF` (2F) and `Linear_PKS_DWY` (`_dwy_backward_filter`, `_cond_xy`)
  never re-symmetrised its covariances. A skew round-off error then grows by
  `rho(Mb_x - K Mb_y) * rho(Mb_x + K Mb_y)` per step; when that product exceeds 1
  (e.g. strongly correlated noise) `P^b` diverged (relative error up to 1e56) and
  2F/DWY aborted, or returned wrong results without an exception. `Sigma_n`,
  `Q^b_n`, the backward-predicted covariance and the conditioned covariance are
  now symmetrised at every step.
- **Scale-dependent singularity test.** `InvertibleMatrix` compared `|det M|` with
  an absolute threshold (1e-15), so any well-conditioned matrix of small scale
  (e.g. an innovation covariance when all noises are small) was declared
  singular and the filter aborted.

### Changed
- `InvertibleMatrix`'s determinant check now measures
  `(|det M| / prod_i ||row_i||_2) ** (1 / (n - 1))` (rows first divided by their
  max-abs entry), which lies in [0, 1], is invariant to scaling and to dimension,
  and is roughly `1 / cond`. `InvertibleTolerances.det_warn` / `det_fail` (values
  unchanged) now apply to this quantity, and the check is reported under the name
  "Normalised determinant (...)". It fails only on (numerically) exactly singular
  matrices; near-singularity is left to the rank and condition-number checks.
- `experiments/README.md`: expected values of `discriminating_models.py` updated
  (2F/DWY starvation error 1.7e-6; block R3 no longer aborts).

### Added
- `PKF.covariance_regularisations`: the in-place Tikhonov regularisations made by
  `PKF._check_covariance` during the last run (`step`, `name`, `eps`,
  `min_eig_before`, `min_eig_after`); previously they were only logged. The list
  is cleared at the start of each run (new `PKF._reset_run_state`).
- `PKF.strict_covariance` (default `False`): set it to `True` on an instance to make
  `_check_covariance` raise `CovarianceError` instead of regularising. Not applied
  to augmented models, to the sigma-point Cholesky jitter, or to the PF/PPF
  construction-time regularisation.
- `prg/tests/test_numerical_robustness.py`: 22 regression tests for the changes
  above (13 of them fail on 2.15.1).
- Reproduction scripts of the companion smoothing letter ("Six Smoothers for
  Gaussian Pairwise Markov Chains, and How to Choose One"), mapped in
  `experiments/README.md`: `conditioning_exact.py` (accuracy of the six smoothers
  against a 60-digit reference under four stress regimes, 80 random models each),
  `classical_vs_pairwise_exact.py` (exact MSE/NEES cost of ignoring back-action),
  `check_elimination_full.py` (the three elimination orders of the lifted system,
  checked to 1e-49 in 50-digit arithmetic on time-varying models).

---

## [2.15.1] - 2026-10-01

Documentation, packaging metadata and a paper-reproduction script only: **no
change to `prg/`**, so the installable package is byte-identical to 2.15.0
(hence a patch bump, not a minor one). Prepares the repository for citation
and archival (Zenodo).

### Added
- `experiments/exp_reducibility.py` — makes the companion paper's App. E ("When the
  back-action is a gauge") reproducible locally: enumerates the real solutions of the
  shear/NARE via A-invariant subspaces and reports, per (p,q), the fraction of models
  whose back-action is a removable gauge, the number of solutions, the least-norm shear
  quantiles, and the (zero) fraction reaching the strictly classical `Q^xy=0`. Anchor:
  0.70 = 1/sqrt(2) at p=q=1. Writes `reducibility_results.json`. numpy only.
- `CITATION.cff` — citation metadata (authors, ORCID, preferred paper citation)
  read by GitHub's "Cite this repository" and by Zenodo on archive.
- A Zenodo DOI badge in the README.

### Changed
- `pyproject.toml` now declares the license as the SPDX expression
  `AGPL-3.0-only` (PEP 639) instead of a classifier, matching current
  packaging guidance.

---

## [2.15.0] - 2026-08-16

Apart from the missing-observation support (first entry below), this batch is
documentation, paper-reproduction scripts and tutorials only. It follows a
cross-document consistency audit of the companion paper; every published number
is now produced by a released script.

### Added
- `Linear_PKF.process_filter` now supports **missing observations**: an all-NaN
  `y` marks a gap, the update is skipped and the **full joint covariance** is
  carried to the next prediction (exact marginalisation over the missing `y`).
  In a pairwise model `y` is a component of the Markov chain, so the classical
  "skip the update" recipe — rebuilding `blkdiag(P_xx, 0)` across the gap — is
  incorrect: measured on 200 random stable couples (p=4, q=2) by
  `experiments/missing_obs_ablation.py`, it costs a median 0.5–1.1 % excess
  state RMSE at 10–30 % gap rates, with a heavy tail across couples (ninth
  decile 2.5–5.5 %, worst case ~80 %); the damage lands on the steps *after*
  each gap (at the gap step itself both recipes return the prior). Gap steps are recorded in the history with
  `ikp1 = Skp1 = Kkp1 = None`. Partially-missing observations raise `ParamError`
  (marginalising a sub-vector is not yet supported), as does a missing first
  observation (the filter is initialised by conditioning on `y_0`). The no-gap
  path is numerically identical to the previous implementation.
  **Smoothing over gaps** is supported by the RTS pass, now carried at the
  joint `Z = (X, Y)` level: on observed steps the recursion reduces exactly
  to the historical X-marginal form (Y rows of the joint gain vanish), and on
  gap steps the full joint recorded by the forward pass (new
  `Zkp1_joint`/`PZZkp1_joint` step fields) propagates future information into
  the missing `y` as well. Validated against an independent batch smoother
  (one joint Gaussian over `Z_{1:N}` conditioned on the observed `Y`'s,
  atol 1e-8), in standard and Joseph forms. The five other variants
  (BF/MBF/2F/DWY/VAR) and both EM routines reject gapped data with an
  explicit error pointing to `method='RTS'`; runner NIS diagnostics are
  skipped when a run contains gaps. Observations are validated at the
  source: `None`, wrong-size or partially-NaN vectors raise `ParamError`;
  an empty data generator raises `FilterError`.
  New tests: `prg/tests/test_missing_obs.py` (validated against an independent
  exact joint-Gaussian recursion, atol 1e-10). Nonlinear filters
  (EPKF/UPKF/UKF/PPF/PF) do not yet handle gaps and now reject NaN
  observations with an explicit `ParamError` (previously a NaN silently
  propagated NaN means past the covariance checks).
- `experiments/identifiability_frozen.py` — checks that freezing `A^xx,A^yx,Q` restores
  identifiability of `(A^xy,A^yy)` iff `(A^xx,A^yx)` is observable (rank O = p), across
  (p,q) = (1,1),(2,2),(2,1); shows `A^yx != 0` alone is not enough when p > q.
- `experiments/em_observability.py` — partial-EM recovery on two p=2,q=1 couples sharing
  the same nonzero `A^yx`, differing only in observability rank.
- `experiments/em_realdata.py` — Diebold–Mariano and Clark–West held-out predictive tests
  (`dm_cw`, Newey–West SE), so the chemostat t-statistics (0.80 / 2.90 / 2.56) are computed,
  not quoted.
- `experiments/em_lrt.py` — caches the H0 null draws to `em_lrt_null.npz`.
- `notebooks/tutorial_10_learning_and_testing.ipynb` — enriched with the χ²_pq(λ)=2N·KL_rate
  law (cached MC null + analytic power curve) and a surrogate-calibrated real-data test;
  runs in ~25 s under nbmake. Bundled inputs in `notebooks/data/`.

### Fixed
- `experiments/backaction_tradeoff.py` — the estimability panel (Fig. 9b) is now recomputed
  from the spectra (state-optimal classical smoother) instead of hard-coded constants.
- `experiments/lrt_vector.py` — docstring corrected: the χ²_pq count is full under
  observability (rank O = p), not under q ≥ p.
- Figure legends/labels: 2F vs DWY made distinguishable (`discriminating_models.py`); NEES
  normalised to 1 (`classical_vs_couple.py`); shared α line and "DM conservative"
  (`rmse_vs_lrt.py`); "spectral KL_rate" axis label and no "gauge" for a frozen-block
  regime (`petetin_kl_comparison.py`); poles-figure legend moved off the true-pole marker
  (`backaction_oscillator.py`).

---

## [2.14.1] - 2026-07-20

Documentation and paper-reproduction scripts only: **no change to `prg/`**, so the
installable package is byte-identical to 2.14.0 (hence a patch bump, not a minor one).
The whole set stems from an audit of the companion paper; every number below was
re-derived rather than taken on trust.

### Added
- **Two paper-reproduction experiments (`experiments/`).**
  `petetin_kl_comparison.py` (Fig. 10) contrasts the estimability-side
  Kullback–Leibler divergence of Petetin–Desbouvries (IEEE TSP 62(14), 2014,
  Eq. 71) with the paper's spectral `KL_rate` testability gauge, and shows the
  back-action becomes testable only once a forward path `A_yx` opens a
  `Y`-footprint. `rmse_vs_lrt.py` (Fig. 11) shows that an *uncalibrated* RMSE
  comparison is not a valid back-action test — the nested couple wins the
  in-sample RMSE with probability 1 (held-out false-positive rate ≈ 0.32,
  ~6× nominal) — whereas a Diebold–Mariano / likelihood-ratio test is
  calibrated, with the identity `Λ ≈ N·log(MSE0/MSE1)` (corr. 0.997). Both are
  self-contained (numpy/scipy/matplotlib); `rmse_vs_lrt.py` caches its
  Monte-Carlo summary for a fast `--replot`.

### Changed
- **Experiment-figure polish.** `em_lrt.py` legend now reads `λ = 2N·KL_rate`
  (was `2N·KL`); `discriminating_models.py` labels the two-filter smoother `2F`
  (was `MF`), including its `Σ_n (2F/DWY)` legend; `pmm_schematic.py` draws the
  within-slice correlated-noise link `R_xy` at both time slices (the couple no
  longer appears to drop the vertical `X`–`Y` link). `experiments/README.md`
  renumbered and extended for Figs. 1–11.
- `.gitignore` now excludes the whole generated `figures/` directory (and
  `experiments/*.pdf`, `*.png`) rather than an enumerated list, so new
  experiment outputs are ignored automatically.

### Fixed
- **`em_identification.py` did not reproduce its own published figure.** The
  `--iters` default was 25, while the paper's coefficients
  (`A_xy = 0.395 ± 0.041`, `A_yy = 0.403 ± 0.022`) need 100 EM iterations; the
  bare command now reproduces them. Its runtime is documented honestly as
  **~40 min** (measured), not the "~3 min" previously claimed — the E-step is the
  library smoother, deliberately not replaced by a hand-rolled one.
- **`discriminating_models.py`: `cond(S_n) = 1` was a tautology.** With `q = 1`,
  `S_n` is a scalar, so that column carried no information. A new block **R3**
  reruns the starvation at `p = q = 2`, where `cond(S_n)` saturates near **8.7**
  while `cond(P)` reaches **1.2e6** — and where, below `eps = 1e-8`, the filter
  aborts on a singular `S_n`, showing MBF's advantage to be large but *bounded*.
- **`em_realdata.py`: the negative control promised in the docstring was never
  run.** It now is — circularly shifting the driver preserves each marginal and its
  autocorrelation while destroying the cross-coupling, giving `Λ = 0.74`
  (`p_surr = 0.53`, keep `H0`). The S&P rows are relabelled `return→volat.` /
  `volat.→return` to match the paper's table, and the per-system bar panel, which
  merely restated that table, was dropped.
- `petetin_kl_comparison.py` cited a hardcoded bibliography number in the figure
  legend, which went stale as soon as references were renumbered; it now cites by
  author. `backaction_tradeoff.py` writes `KL_rate`, not a bare `KL`.
- `experiments/README.md`: corrected three table numbers, both stale runtimes, and
  the pointer for the "one estimate" check (`prg.run_dwy_equivalence`).

---

## [2.14.0] - 2026-07-11

### Added
- **Partial EM for the couple dynamics + back-action test
  (`prg/learning/em_partial_dynamics.py`).** `estimate_dynamics_em` learns the two
  couple-defining transition blocks — the back-action `A_xy` (Y→X) and the
  observation memory `A_yy` (Y→Y) — by partial EM from the classical initialisation
  `A_xy = A_yy = 0`, with `A_xx`, `A_yx` and `Q` held **fixed** (the dynamics
  counterpart of the 2.12.0 noise estimator). `back_action_lrt` forms the
  likelihood-ratio statistic `Λ = 2[ℓ(A_xy free) − ℓ(A_xy = 0)]`, asymptotically
  `χ²` with `dim_x·dim_y` degrees of freedom, for testing `H0: A_xy = 0` (no
  back-action). Reproduces Figs. 2–3 of the companion paper; walked through in
  `notebooks/tutorial_10_learning_and_testing.ipynb`.
- **`'2F'` alias for the Mayne–Fraser two-filter smoother.** `Linear_PKS(param,
  method='2F')` is accepted as a synonym of `method='MF'`; both dispatch to the same
  two-filter backward pass.
- **Paper-reproduction scripts (`experiments/`).** Self-contained, deterministic
  drivers for the linear-smoothers paper — `classical_vs_couple.py` (Fig. 1),
  `em_identification.py` (Fig. 2), `em_lrt.py` (Fig. 3) and `lrt_vector.py`
  (vector-data `χ²_pq` check) — with `experiments/README.md` documenting the
  expected numbers, runtimes and outputs.

### Fixed
- Ruff lint on `prg/` (`F841` unused variable, `RUF022` unsorted `__all__`) and
  pinned `ruff==0.15.21` in CI so the lint job is reproducible across ruff releases.

---

## [2.13.0] - 2026-06-28

### Added
- **Deterministic control input (*consigne*) for the linear pairwise smoothers.**
  `ParamLinear` gains an optional control matrix `G` (shape `(dim_xy, dim_u)`);
  the couple then obeys `Z_{n+1} = A Z_n + G u_n + B W_n`. The control sequence
  `u` is passed to `Linear_PKF.simulate_N_data(N, u=...)` and
  `Linear_PKS.process_N_data_smoother(N, ..., u=...)`. A deterministic control
  shifts only the means (never the covariances), so it is applied by **exact
  mean-trajectory superposition** — uniform across all six backward passes
  (RTS/BF/MBF/MF/DWY/VAR), which stay equivalent to machine precision
  (~6e-15 with control). `u=None` / `G=None` is fully backward compatible
  (the autonomous model is unchanged). `prg/tests/test_linear_pks_control.py`
  (4 tests: cross-variant equivalence, control-is-used MSE check, covariance
  invariance, backward-compatibility).

---

## [2.12.0] - 2026-06-20

### Added
- **Partial EM noise estimator (`prg/learning/em_partial_noise.py`).**
  `estimate_noise_em` performs *partial* maximum-likelihood estimation by EM for
  the linear-Gaussian pairwise couple: the transition `A` is held **known**, and
  only the joint process-noise covariance `Q` is estimated. The E-step runs the
  variational smoother (`method="VAR"`, the only variant exposing the lag-one
  cross-covariance `Mk_smooth`); the M-step is the closed form
  `Q̂ = (1/T) Σ E[(Z_{n+1} − A Z_n)(Z_{n+1} − A Z_n)ᵀ | y_{1:N}]`, exploiting that
  the observed Y-block collapses the joint posterior onto the hidden X-block. A
  `block_diagonal=True` flag estimates the well-conditioned `Q_xy = 0` sub-model.
  Returns an `EMNoiseResult` (`Q`, per-iteration log-likelihood, `n_iter`,
  `converged`). `prg/tests/test_em_partial_noise.py`: 4 tests (block-diagonal
  recovery, full-joint likelihood maximisation, two validation cases).
- **Identifiability (documented + numerically verified).** Fixing `A` removes the
  EM *gauge* non-uniqueness but does **not** make the full joint `Q` identifiable:
  the cross-noise `Q_xy` is effectively non-identified from the hidden state (a
  near-flat likelihood ridge — the joint-`Q` Fisher information is numerically
  singular along it, and the EM endpoint tracks the initialisation rather than
  converging to the truth as `N` grows). Conditional on the diagonal blocks (or
  with X observed) `Q_xy` is sharply identified, and the `block_diagonal`
  sub-model recovers cleanly — hence the flag. The M-step algebra, the
  `Mk_smooth` transpose convention, the Y-collapse and the block-diagonal
  constraint were verified to machine precision by an independent adversarial
  review.

### Fixed
- **Particle-filter reproducibility.** `_BaseParticleFilter` now derives its
  particle RNG (initialisation / propagation / resampling) from `sKey` via an
  independent `numpy.SeedSequence` subsequence, so PF / PPF runs are
  reproducible at a fixed seed (previously a fresh `SeedGenerator()` made them
  non-reproducible even with `sKey`). The subsequence is decoupled from the
  trajectory-simulation RNG (no correlation between true-state noise and filter
  randomness); `sKey=None` keeps the non-reproducible draw for Monte-Carlo runs.

### Also shipped since 2.11.0 (previously committed, untagged)
- **Linear pairwise smoothers BF, MBF, MF** — complete the linear PKS family;
  each agrees with RTS to machine precision.
- **Variational (block-tridiagonal) pairwise smoother** (`method="VAR"`).
- **VAR lag-one cross-covariances `M_{n|N}`** (`Mk_smooth`) — the E-step input
  consumed by the partial EM above.
- **FFBSm backward-kernel fix** (pyproject `2.11.2`) — joint couple transition
  density, so PPS converges to PKS.

---

## [2.11.0] - 2026-05-29

### Added
- **Linear DWY smoother.** `prg/classes/linear_pks.py` is refactored into a
  multi-variant backward-smoother framework: `Linear_PKS` becomes a façade
  selecting the backward pass via `method=` (default `"RTS"` — fully backward
  compatible). The new `method="DWY"` runs the **Desai-Weinert-Yusypchuk**
  backward-filter recursion on the time-reversed complementary couple model
  (cf. Geng et al., 2023); on the linear-Gaussian model it returns the same
  smoothed mean and covariance as RTS to machine precision
  (`test_dwy_equals_rts`). Explicit `Linear_PKS_RTS` / `Linear_PKS_DWY`
  classes are exported, and the `_SMOOTHING_PASSES` registry is set up for
  further variants (BF / MBF / MF). `test_linear_pks.py`: 40 → 44 tests.

### Also shipped since 2.10.0 (previously committed but untagged)
- **`--config` CLI decoupled from the gitignored GUI** — `SessionConfig` +
  `load_config` / `save_config` moved to the tracked, PyQt-free
  `prg/utils/session.py` (`prg.gui.session` re-exports them), so
  `awesomepkf-<filter> --config foo.toml` works on a fresh clone / PyPI
  install. TOML read via stdlib `tomllib` (`tomli` fallback on 3.10).
- **nbmake notebook CI** (`pytest --nbmake notebooks/`) + a `notebooks`
  optional-dependency group.
- **SinCoupling demo** in tutorial_02; **tutorial_05** modernised to the
  `configs.py` registry API (it was broken); **tutorial_06** decoupled from
  `prg.gui`; notebook kernels normalised.

### Tests
- 321 tests pass (`prg/tests/`); ruff clean.

---

## [2.10.0] - 2026-05-29

### Added

- **`prg/learning/` — method-of-moments estimator for the 1D linear PMM.** Recovers the five parameters `(a, b, c, d, e)` from a two-column time series by computing the empirical 4×4 covariance of the lagged vector `(X_n, Y_n, X_{n+1}, Y_{n+1})`. `PMMParams` is a `NamedTuple` (iterable, hashable, immutable) with `as_hmm()` and `is_hmm()` helpers. `validate_pmm` enforces `|b|<1`, `|c|<1` and strict positive-definiteness on both Γ and the noise covariance `BBt`. `pmm_to_linear_params` returns `LinearAmQ`-compatible kwargs (`A`, `B`, `mQ`, `mz0`, `Pz0`) where `B` is the symmetric square root of `BBt` via eigendecomposition. Salvaged from the now-removed companion repository `KalmanApp`. Scope is intentionally limited to the linear scalar case — nonlinear identification for EPKF/UPKF needs a separate procedure (e.g. a neural network).
- **`awesomepkf-fit-pkf` CLI** (`prg/run_learn_pmm.py`) — fits the linear PMM on any CSV/TSV/Parquet/JSON/Excel file with `--x-col` and `--y-col` (positional index or column name). Optionally saves a `numpy.savez(..., allow_pickle=False)`-compatible `.npz` archive with the parameters, the resolved column names, and the two extracted series as a `float64` matrix.
- **Tutorial 08** — [`tutorial_08_real_data_pkf_learning.ipynb`](notebooks/tutorial_08_real_data_pkf_learning.ipynb): end-to-end on the WindFarms sample (load → fit → PMM vs HMM gap → convert to `LinearAmQ` kwargs).
- **WindFarms sample under [`data/samples/windfarms/`](data/samples/windfarms/)** — 586 hourly active-power and wind-speed readings (October 2022, one onshore site), shipped in both raw and standardised form. The complete dataset (BuildingTemp, SeattleTemp, multiple sites/granularities) stays outside the repository; the CLI's `--data-filename` accepts a path to any local copy.
- **`prg/tests/test_learning.py`** — 21 tests covering `PMMParams` unpacking, HMM projection, validation edge cases (`b = ±1`, `c = 1`), method-of-moments recovery on synthetic trajectories (`tol = 0.03` over 50 000 steps), DataFrame and ndarray inputs, symmetric square-root factorisation, real-CSV smoke test, and three CLI tests (happy path with `.npz` roundtrip, missing-file exit code, console-script registration).

---

## [2.9.0] - 2026-05-29

MINOR release: filter/smoother robustness hardening, a new nonlinear
model, and repository housekeeping on top of the v2.8.0 GUI milestone.
The gitignored PyQt6 GUI from v2.8.0 was re-verified against the hardened
filter layer and continues to work unchanged.

### Added
- **`model_x1_y1_SinCoupling_pairwise`** — a strongly-curved sinusoidal
  pairwise coupling model (bounded → stable, but with enough curvature
  over the filter spread that the unscented transform departs markedly
  from the first-order linearisation). Useful as an EPKF/UPKF (and
  EPKS/UPKS) divergence demonstration.
- **Sigma-set comparative guards** for the nonlinear unscented filters
  (UKF / UPKF), with dedicated tests.
- **`SCIENTIFIC_PRE_PUSH_CHECKLIST.md`** — pre-push checklist for
  numerically sensitive refactors.

### Changed / Hardened
- Hardened the sigma-point filter layer and harmonised runtime guards
  across the nonlinear and particle filters; refined the
  `matrix_diagnostics` package; completed Ruff hygiene.
- Added API-contract and finiteness / edge-case tests across the filter
  and smoother families. **Test count: 247 → 290, all passing.**
- Aligned `prg.__version__` with the packaged version (was stuck at
  `0.1.0`).

### Removed
- The auto-generated "Folders structure" tree in `README.md`, its
  `<!-- PROJECT_STRUCTURE_* -->` markers, the `update_readme_structure.sh`
  generator script, and the `pre-push` hook that regenerated it.

### Housekeeping
- Excluded `docs/` (local reference PDFs) from version control.
- The public filter / smoother API is unchanged; the gitignored GUI and
  its 5 smoother presets continue to work against the hardened base
  (verified headless).

---

## [2.8.0] - 2026-05-15

MINOR release: end-to-end GUI integration of the five smoothers shipped
in v2.2.0–v2.6.0. The PyQt6 GUI (kept under ``prg/gui/`` which is
gitignored — out-of-tree GUI surface for the project) now exposes every
smoother through a dedicated tab plus inline checkboxes in the existing
tabs. This release intentionally has **no committed source diff** in
``prg/`` proper: the smoother classes themselves were finalised in
2.2.0–2.6.3, the GUI wiring lives in the gitignored area, and the
tutorial / report were closed out in 2.6.3 / 2.7.0. The tag marks the
GUI completeness milestone.

### Added (gitignored ``prg/gui/`` tree — design summary only)

- **``prg/gui/smoother_mapping.py``** — pure-Python filter → smoother
  registry, with ``SMOOTHER_MAP``, ``SmootherSpec``, ``make_smoother``
  helper (dispatches per filter to the right constructor signature),
  ``supports_joseph``, and ``FILTER_SUPPORTS_SMOOTHER``. Imports the
  five smoother classes directly (``Linear_PKS``, ``NonLinear_EPKS``,
  ``NonLinear_UPKS``, ``NonLinear_UKS``, ``NonLinear_PPS``); ``pf`` is
  explicitly mapped to ``None`` and reports ``False`` in
  ``FILTER_SUPPORTS_SMOOTHER``.

- **``prg/gui/tabs/smoother.py``** — new dedicated **Smoother** tab.
  Filter dropdown is restricted to the five with smoothers
  (PKF → PKS, EPKF → EPKS, UPKF → UPKS, UKF → UKS, PPF → PPS). Joseph
  checkbox auto-disables for PPF. Always runs both passes and shows:
  - state-estimate plot overlaying filter and smoother traces with
    ±2σ envelopes,
  - posterior-covariance trace plot (``trace(P)``) side-by-side for
    both passes — the envelope shrinkage is visible at a glance,
  - metrics table comparing MSE / MAE / NEES / NIS for both passes,
  - **Save Session…** export — config, metrics CSV + LaTeX, history
    pickle, state and covariance plots.

- **``prg/gui/workers/filter_worker.py``** — extended ``FilterJob`` with
  ``smoother: bool`` + ``joseph: bool``. Worker now:
  - runs the forward filter via ``FilterRunner`` (unchanged),
  - if requested, instantiates the matching smoother through
    ``make_smoother(...)``, replays the *exact* forward trajectory
    via ``process_smoother(N=None, data_generator=replay())``,
  - merges ``Xkp1_smooth`` / ``PXXkp1_smooth`` / ``Gk_smooth`` /
    ``w_smooth`` into the forward history dicts so a single record
    stream feeds the plots,
  - emits a payload that includes ``smoother_used: bool`` plus
    ``smoother_metrics: {mse_total, mae_total, nees_mean, nis_mean}``.

- **``prg/gui/workers/sweep_worker.py``** — ``SweepJob`` extended with
  ``smoother`` / ``joseph`` flags. When set, each sweep run also fires
  the matching backward pass and the result dict gains
  ``mse_smooth_mean / mse_smooth_std / nees_smooth_mean /
  nees_smooth_std``. Added support for sweeping ``n_particles``
  directly (special-cased in ``_one_run``: passed to the runner
  constructor rather than as a model kwarg).

- **``prg/gui/widgets/filter_picker.py``** — two new checkboxes:
  *Also run smoother (backward pass)* (greyed out for PF, which has
  no smoother in this release) and *Joseph form (Kalman family only)*
  (greyed out for PF / PPF). ``also_smoother()`` and ``joseph_form()``
  accessors honour the enabled-state so callers never see a stale
  combination.

- **``prg/gui/session.py``** — ``SessionConfig`` extended with
  optional ``smoother: bool = False`` and ``joseph: bool = False``
  fields. Persisted to/from TOML under ``[filter].smoother`` /
  ``[filter].joseph`` so demo presets and saved sessions can pre-tick
  the smoother flow.

- **``prg/gui/tabs/single_run.py``** — propagates the new checkbox
  values into ``FilterJob``. When a smoother pass is included in the
  payload, the **State estimate** plot adds a green smoother trace +
  envelope alongside the orange filter trace, and the metrics table
  shows two columns (e.g. *PKF* + *PKS*).

- **``prg/gui/tabs/comparison.py``** — shared *Also run smoothers* +
  *Joseph form* toggles. PF jobs ignore the smoother flag gracefully
  (``FILTER_SUPPORTS_SMOOTHER`` gating). The metrics table reorders
  columns so each smoother sits next to its filter (PKF | PKS |
  EPKF | EPKS | …); the comparison plot uses dashed lines in the
  matching colour for smoother traces.

- **``prg/gui/tabs/sensitivity.py``** — same two checkboxes; sweepable
  parameters now include ``n_particles`` (integer) in addition to the
  three universal tuning knobs (alpha, beta, kappa); the MSE / NEES
  plots overlay dashed smoother curves alongside the solid filter ones.

- **``prg/gui/main_window.py``** — registers the new **Smoother** tab
  between *Single Run* and *Comparison*; ``Load config…`` now applies
  to all four downstream tabs; loading a preset with ``smoother=True``
  jumps to the Smoother tab instead of Single Run.

- **5 new demo presets** in ``prg/gui/presets/`` (auto-loaded by the
  Demo Gallery):
  - ``11_pks_linear_pairwise.toml`` — PKF + PKS reference run
    (linear pairwise model, paper §2.5).
  - ``12_epks_retroactions.toml`` — EPKF + EPKS on the retroactions
    pairwise model.
  - ``13_upks_retroactions.toml`` — UPKF + UPKS (Wan2000 sigma points)
    on the same model.
  - ``14_uks_multiplicative_augmented.toml`` — UKF + UKS on the
    augmented multiplicative model.
  - ``15_pps_retroactions.toml`` — PPF + PPS (FFBSm) on the
    retroactions model, 300 particles.

### Verification (headless, ``QT_QPA_PLATFORM=offscreen``)

- All six filter cases (PKF, EPKF, UPKF, UKF, PPF, PF) drive the worker
  cleanly with ``smoother=True``; PF gracefully reports
  ``smoother_used=False`` since no PF smoother is registered.
- PKF + PKS on a 50-step linear pairwise trajectory: filter MSE 0.0073,
  smoother MSE 0.0063 (≈ 13 % reduction — within the expected RTS
  envelope shrinkage).
- All 15 demo presets (10 legacy + 5 new) load through ``load_config``,
  apply to the SmootherTab, and route correctly through the
  ``MainWindow._apply_preset`` dispatch.
- Full ``MainWindow`` constructs with 5 tabs in the expected order.

### Tests

- No new tests (per user spec: "Sans tests" for the GUI surface).
- 247 ``prg/`` tests still pass; no code changes under ``prg/``
  proper (only under the gitignored ``prg/gui/`` subtree).

---

## [2.7.0] - 2026-05-15

MINOR release: adds the smoother tutorial and links it from the four
related forward-filter tutorials. Closes the documentation gap left
open by the v2.2.0–v2.6.3 sequence (5 smoothers shipped, 0 tutorials
until now).

### Added
- **`notebooks/tutorial_07_smoothers.ipynb`** — comprehensive
  walkthrough of the five smoothers, 28 cells (13 code + 15 markdown),
  ~5 MB executed with embedded plots. Sections:
  - The smoother family (summary table, shared API)
  - §1 Linear PKS on `model_x1_y1_AQ_pairwise` — exact RTS with ±2σ
    envelope shrinkage
  - §2 EPKS and UPKS on `model_x2_y1_pairwise` — mild non-linearity,
    overlay shows the two coincide
  - §3 UKS on `model_x1_y1_Sinus_classic` — strong non-linearity,
    structural `(p, p)` gain shape callout
  - §4 PPS (FFBSm) on `model_x2_y1_pairwise` — smoothed-particle
    cloud, effective sample size diagnostic
  - §5 Monte-Carlo convergence PPS → PKS on linear-Gaussian model
    (14-orders-of-magnitude separation log-log plot)
  - §6 Joseph form demonstration (standard vs Joseph agree to ~1e-15)
  - §7 Decision rule (which smoother for which scenario)
  - §8 Going Further (pointers to report Sections 2–7 and the
    `generate_comparison.py` reproducibility script)
- "Going Further" tables of tutorials 01, 02, 03, 04 now each carry a
  pointer to tutorial 07 with a one-line API hint
  (`from prg.classes.linear_pks import Linear_PKS`, etc.).
- README "Tutorials" table extended with row 07.

### Tests
- 247 tests still pass; no `prg/` code changes.

---

## [2.6.3] - 2026-05-15

PATCH release — documentation: adds a comparative analysis section
(Section 7) to the companion LaTeX report, with a single auto-running
reproducibility script.

### Added (report tree only — separate doc dir, not under git here)

- **Section 7 "Comparaison des cinq lisseurs"** in
  ``Report/NonLinearSmoothingReport/Sections/Section7_Comparison.tex``,
  ~5 PDF pages, covering:
  - §7.1 Applicability matrix per model class (linear-pairwise,
    NL-pairwise, NL-classical) explaining why no single experiment
    can run all 5 smoothers head-to-head.
  - §7.2 Cross-model × smoother MSE-ratio table averaged over 20 seeds.
  - §7.3 Single-trajectory overlay of the 4 smoothers applicable to
    a linear-pairwise model (PKS = EPKS = UPKS to 3 decimals;
    PPS within MC noise).
  - §7.4 Monte-Carlo convergence of PPS → PKS in log-log axes; EPKS
    and UPKS shown as horizontal reference lines at machine precision
    (~1e-16 to 1e-18). The 14-orders-of-magnitude separation between
    PPS and the Kalman family on linear-Gaussian models is the
    pedagogical highlight.
  - §7.5 Wall-clock timing table (forward / backward / total).
  - §7.6 Decision rule for choosing among the 5 smoothers.
  - §7.7 Reproducibility instructions.
- **`Report/.../Figures/generate_comparison.py`** — single 350-line
  script orchestrating the four experiments. Emits:
  - ``comparison_overlay.png``, ``comparison_mc_convergence.png``
  - ``comparison_cross_model.tex``, ``comparison_timing.tex`` —
    bare ``\begin{tabular}...\end{tabular}`` snippets to be
    ``\input``-ed in the section (the (β) strategy from the design
    proposal: numbers stay in sync with experiments automatically).
  - ``comparison_results.json`` for traceability across machines.
- All script outputs are parametrised via CLI arguments
  (``--N-overlay``, ``--N-mc``, ``--N-table``, ``--seed``,
  ``--n-seeds-table``, ``--n-particles``, ``--n-particles-list``,
  ``--n-reps-timing``). Defaults reproduce the numbers in the report.

### Validation
- 247 tests still pass; no code changes in ``prg/``.

---

## [2.6.2] - 2026-05-15

PATCH release: cross-cutting parity pass over the **5 smoothers** (the
v2.5.1 parity pass only covered the 4 Kalman-family classes; the PPS
added in v2.6.0 was outside its scope). Applies an audit punch list of
18 items — 4 HIGH, 8 MED, 6 LOW — against ``NonLinear_PPS`` and its
tests, plus one substantive robustness fix.

### Fixed (HIGH)
- **PSD safety check on the smoothed sample covariance** (`nonlinear_pps.py`
  ``_record_smoothed``). The PPS now calls ``self._check_covariance(cov,
  k, name="PXXkp1_smooth")`` before writing the result to the history,
  matching the four Kalman smoothers. A degenerate particle cloud
  (catastrophic ESS) producing a non-PSD weighted sample covariance is
  now caught (and Tikhonov-regularised if the parent's diagnostic
  decides to) rather than silently written.
- **``# NOTE:`` import block** on un-imported but re-raised exceptions,
  paritising the comment block present in the four Kalman smoothers.
- **``Raises`` section reformatted per-exception** in
  ``process_smoother`` (was a bundled one-line item). Now each of
  ``ParamError``, ``InvertibilityError``, ``CovarianceError``,
  ``StepValidationError``, ``NumericalError``, ``FilterError`` is
  listed with its trigger condition.
- **Terminal-step Rao-Blackwell caveat** explicitly documented in the
  class docstring (was only in the CHANGELOG): ``Xkp1_smooth[N]`` uses
  the raw cloud weighted by ``weights``, while PPF's ``Xkp1_update``
  uses ``Σ w_i μ'_x,i``. Both target the same posterior but differ by
  Monte-Carlo variance.

### Documentation (MED)
- ``Complexity`` heading renamed ``Cost`` for parity with UPKS / UKS
  docstrings.
- ``Numerical safeguards`` section added (LSE + degenerate-uniform
  fallback + PSD diagnostic now form a structured triple).
- ``verbose > 1`` ``rich_show_fields`` per-step display added, parallel
  to the four Kalman smoothers.
- ``process_N_data_smoother`` docstring expanded with the
  Exception-handling policy paragraph + ``Raises`` block (was a
  one-liner).
- ``History schema additions`` section now documents the ``particles``
  / ``weights`` keys added by the forward (PPF, with
  ``store_particles=True``), in addition to ``Xkp1_smooth``,
  ``PXXkp1_smooth``, ``w_smooth`` added by the backward.

### Tests
- **+3 tests in ``test_nonlinear_pps.py``**:
  - ``test_pkferror_root_catches_smoother_errors`` — name-paritised
    with the four Kalman smoothers.
  - ``test_singular_mQ_xx_raises_covariance_error`` — verifies the
    construction-time ``CovarianceError`` path with structured
    ``step=-1`` and ``matrix_name="mQ[:p,:p]"``.
  - ``test_degenerate_weight_fallback_logs_warning`` — monkeypatches
    ``logsumexp`` to force the weight-degeneracy fallback path and
    verifies the WARNING log + uniform-weights recovery.

### Code cleanup (LOW)
- Pairwise quadratic form in the backward kernel fused into a single
  ``np.einsum`` with ``optimize=True`` (was two sequential einsums).
- Per-iteration ``np.tile + np.concatenate`` hoisted into a
  pre-allocated ``z_buffer`` written by slice assignment.
- New ``_propagate_particles_at`` helper, paritising the
  ``_propagate_sigma_at`` / ``_propagate_sigma_f_at`` factoring of
  UPKS and UKS.
- Class docstring now cross-references
  ``Report/NonLinearSmoothingReport/Sections/Section6_PPS.tex``.
- ``ParamLinear`` / ``ParamNonLinear`` imports added for type hints
  (parity with the four Kalman smoothers; harmless previously, just
  inconsistent).
- ``test_nonlinear_pps.py`` gains a rationale comment explaining why
  the ``test_terminal_gain_is_zero_placeholder`` analog is absent
  (``Gk_smooth`` doesn't exist in particle smoothers — the
  ``w_smooth[N] == weights[N]`` invariant covers the equivalent
  boundary condition).

### Tests
- 247 tests pass (up from 244): +3 PPS exception-policy/logging tests,
  same parity invariants now enforced across all 5 smoothers.

---

## [2.6.1] - 2026-05-15

PATCH release: documentation-only. Audit pass over the companion
LaTeX report ``Report/NonLinearSmoothingReport/`` (separate doc tree,
not under git) which gained Section 6 (PPS / FFBSm) along with v2.6.0.

The report fixes do not touch any code or test; the audit caught a
LaTeX-vs-Markdown bug in Section 6.4 (the complexity table was written
in Markdown syntax inside a ``.tex`` file, rendering as literal ``|``
characters), a missing float wrapper on the Monte-Carlo convergence
table in Section 6.7, and several notation drift items across
Sections 2 / 4 / 5 / 6 (raw ``X, Y, Z, Q_x, W^x`` instead of the
project's ``\mX, \mY, \mZ, \QQ, \Vx{n}`` macros; raw
``\widehat{\mathbf{C}}_n`` instead of the ``\hmC_n`` macro; the
``Lisseur PPF particulaire`` title was renamed ``Lisseur PPS
particulaire`` to match the class name and all internal references).
Sections 6.2 in particular saw a math-notation overhaul: missing
``_{n+1}`` time-subscripts on ``\mB, \calQ`` were restored,
``\Sigma_{xx}`` is now explicitly defined as
``[\calQ_{n+1}]_{xx}`` rather than left implicit, and the bracket
projection convention is unified on lowercase ``_{xx}``.

This release exists solely to make the audit traceable from
``git log`` and to bump the version stamp.

### Tests
- Same as v2.6.0: 244 tests pass. No test changes.

---

## [2.6.0] - 2026-05-15

### Added

- **`NonLinear_PPS` — Pairwise Particle Smoother (FFBSm)** ([`prg/classes/nonlinear_pps.py`](prg/classes/nonlinear_pps.py)). Implements *Forward Filtering, Backward Smoothing* (Doucet et al. 2000) on top of the `NonLinear_PPF`. The forward pass runs the standard PPF with `store_particles=True` (forced internally); the backward pass reweights the forward particle cloud via a pairwise transition-density-based recursion. Complexity: O(N·n_p²) for the backward pass. The smoothed mean and covariance are weighted statistics of the forward cloud with the smoothed weights. Log-sum-exp normalisation guards against underflow when the forward and next-step clouds are far apart in state space; degenerate weight fallback follows the same `WARNING` pattern as the parent's `_safe_normalize_log_weights`.
- **`store_particles` flag on `_BaseParticleFilter`** (and propagated through `NonLinear_PPF.process_filter`). When `True`, the per-step particle cloud and weights are appended to each forward history record via the public `HistoryTracker.update_record` API. Default `False` (no history bloat for regular PF/PPF users); forced `True` by the PPS. Non-breaking additive change.
- **PPS report section** (`Report/NonLinearSmoothingReport/Sections/Section6_PPS.tex`) with FFBSm derivation for pairwise models, log-sum-exp stability discussion, complexity analysis, and the Monte-Carlo convergence table (PPS → PKS) on a linear-Gaussian pairwise model.
- **PPS figure generator** (`Report/.../Figures/generate_pps_figure.py`) parametrised by `--n-particles`.

### Caveats
- **No Joseph form** for the particle smoother — that is a Kalman-family numerical safeguard. The corresponding particle-smoother safeguard is the log-sum-exp normalisation, applied in the backward kernel.
- **No `Gk_smooth`** field in the history — particle smoothers don't have a gain matrix. Instead, a `w_smooth` field carries the smoothed weights (shape `(n_particles,)`).
- **Different terminal-step estimator from the PPF.** The PPS smoothed mean at step N uses the raw particle cloud weighted by `weights`, while the PPF `Xkp1_update` uses the Rao-Blackwellised estimator `Σ w_i μ'_x,i`. Both target the same posterior but differ by Monte-Carlo variance.

### Validation
- **Monte-Carlo convergence to PKS** measured on `model_x1_y1_AQ_pairwise` (linear-Gaussian pairwise model) at fixed seed: RMS deviation from the exact `Linear_PKS` shrinks from ~1.4e-2 (n_p=100) to ~6.7e-3 (n_p=2000), compatible with the standard `O(1/√n_p)` MC rate. Two pytest tests enforce the strict ordering and the absolute bound.

### Tests
- **+19 tests in `prg/tests/test_nonlinear_pps.py`**: shapes, weight normalisation, terminal `w_smooth = weights` boundary condition, Monte-Carlo convergence to `Linear_PKS` (two tests), edge cases (`N=1`, generator semantics, double-call, external `data_generator`, missing ground truth), exception policy, `caplog`-based logging, regression test on linear pairwise model.
- Total: 244 tests pass (up from 225).

---

## [2.5.1] - 2026-05-15

PATCH release: cross-cutting parity pass over the four smoother classes
(`Linear_PKS`, `NonLinear_EPKS`, `NonLinear_UPKS`, `NonLinear_UKS`)
following an independent code audit. No API changes, no math changes,
no behaviour changes — pure consistency cleanup.

### Documentation parity
- All four smoothers now have a uniform docstring structure: prose intro,
  ``Parameters`` section, ``Cost`` section (for UPKS/UKS, mentioning the
  per-step sigma-point regeneration overhead), and ``History schema
  additions`` section. Linear_PKS now exposes its ``Parameters``;
  UPKS and UKS now document the ``Xkp1_smooth / PXXkp1_smooth /
  Gk_smooth`` schema with their respective shapes — including the
  UKS-specific ``(dim_x, dim_x)`` gain shape (vs ``(dim_x, dim_xy)``
  for the pairwise variants) which is the defining structural difference.
- Joseph form precision claims aligned across all four docstrings to
  match the actual test tolerance (``~1e-10``) — previously claimed
  ``~1e-13`` / ``~1e-15`` machine precision, which was never enforced.
- UKS ``Raises`` section reformatted per-exception (one item per
  exception with a clear description), matching the PKS/EPKS/UPKS style.

### Test parity
- **+5 new tests across the three nonlinear smoothers** restoring
  feature parity with ``test_linear_pks.py``:
  - ``test_joseph_psd_shrinkage`` added to EPKS, UPKS, UKS (verifies that
    the Joseph form preserves the same PSD invariant as the standard form).
  - ``test_singular_predicted_covariance_raises`` added to UPKS and UKS
    via ``monkeypatch`` on ``cho_factor``: forces a backward Cholesky
    failure and verifies the structured ``CovarianceError`` (``matrix_name``,
    ``step``, chained ``__cause__``).
  - ``test_terminal_gain_is_zero_placeholder`` added to UKS (the pairwise
    smoothers already had it).
- Test name uniformisation: ``test_pkferror_base_class_catches_smoother_errors``
  renamed to ``test_pkferror_root_catches_smoother_errors`` in Linear_PKS
  to match the three nonlinear smoothers.

### Code cleanup
- Removed redundant ``Gn.copy()`` / ``Cn.copy()`` defensive calls in the
  four ``update_record(..., Gk_smooth=Gn)`` invocations — ``Gn`` is
  freshly produced by ``cho_solve`` at each iteration and never aliased
  back into the loop, so the copy was a no-op.
- UPKS ``_propagate_sigma_at`` no longer returns the unused ``Pa``
  augmented covariance (3-tuple → 2-tuple). Caller unpacks
  ``sigma_X, sigma_propag`` directly.
- UKS receives the missing ``# NOTE:`` comment block (parallel to the
  three other smoothers) documenting the exception types that propagate
  unwrapped from the forward but are not constructed locally.

### Tests
- 225 tests pass (up from 216): +9 tests for parity, no removed tests.

---

## [2.5.0] - 2026-05-15

### Added

- **`NonLinear_UKS` — Unscented Kalman Smoother (classical)** ([`prg/classes/nonlinear_uks.py`](prg/classes/nonlinear_uks.py)). Two-pass smoother extending `NonLinear_UKF`. Unlike the pairwise smoothers, the classical UKS operates on the X-only Markov chain (FxHx model): the smoothing gain is `(dim_x, dim_x)` (not `(dim_x, dim_xy)`) and sigma-points are generated in dimension `dim_x` only. Cross-covariance is estimated from sigma points regenerated at `(X_{n|n}, P^{xx}_{n|n})` and propagated through `f`; the predicted covariance is read from the forward record (already includes the additive `Q_x` term). Joseph form available via `joseph=True`. Compatible with all registered sigma-point sets.
- **UKS report section** (`Report/NonLinearSmoothingReport/Sections/Section5_UKS.tex`) with the classical RTS derivation in sigma-point form, comparison with the pairwise variants, and discussion of MSE sensitivity to the model's degree of nonlinearity (Sinus_classic vs x2y1_classic).
- **UKS figure generator** (`Report/.../Figures/generate_uks_figure.py`).

### Caveats
- **Pairwise models rejected.** The constructor inherited from `NonLinear_UKF` raises `FilterError` if `param.pairwiseModel=True`. Use the UPKS for pairwise models.
- **MSE improvement depends strongly on the curvature of `f` and `h`.** On `model_x1_y1_Sinus_classic` (strongly nonlinear), MSE ratio ≈ 0.91. On the milder `model_x2_y1_classic`, the ratio is ≈ 1.00 (trace ratio still ≈ 0.92, but the linearisation-bias on the empirical MSE absorbs the gain).

### Tests
- **+29 tests in `prg/tests/test_nonlinear_uks.py`**: shapes (including the dedicated test verifying `Gk_smooth` is `(dim_x, dim_x)`), terminal equality, PSD shrinkage, Joseph form equivalence, sigma-set parametric coverage, **pairwise-model guard**, edge cases, exception policy, `caplog`-based INFO/DEBUG emission, regression test on Sinus_classic (ratio < 0.97).
- Total: 216 tests pass (up from 187).

---

## [2.4.0] - 2026-05-15

### Added

- **`NonLinear_UPKS` — Unscented Pairwise Kalman Smoother** ([`prg/classes/nonlinear_upks.py`](prg/classes/nonlinear_upks.py)). Two-pass smoother extending `NonLinear_UPKF`. The backward pass regenerates sigma points at each step's filtered linearisation point `(X_{n|n}, y_n)` with augmented covariance `diag(P^{xx}_{n|n}, mQ)`, propagates them through `g` (with `y_n` inserted between state and noise blocks, mirroring the forward), and estimates the cross-covariance `Cov(X_n, Z_{n+1} | y_{1:n})` and the predicted joint covariance `P^{ZZ}_{n+1|n}` from the sample weighted moments (using `Wc` weights). Joseph form available via `joseph=True`. Compatible with all four registered sigma-point sets (`wan2000`, `cpkf`, `lerner2002`, `ito2000`).
- **UPKS report section** (`Report/NonLinearSmoothingReport/Sections/Section4_UPKS.tex`) with the sigma-point cross-covariance derivation, Joseph form, and §4.4 documenting the auto-consistency of the backward-recomputed `Zhat_{n+1|n}` and its alignment with the forward.
- **UPKS figure generator** (`Report/.../Figures/generate_upks_figure.py`) with the same auto-detected repo-root mechanism as the other smoothers; parametrised by `--sigma-set` to compare sigma-point variants.

### Caveats
- **Not suitable for augmented models.** Same rank-deficient predicted covariance issue as the EPKS.
- **Sigma-set invariance** on mildly nonlinear models: the three commonly-used sigma sets (`wan2000`, `cpkf`, `lerner2002`) produce numerically identical MSE statistics (3 significant digits) on `model_x2_y1_pairwise` and `model_x1_y1_pairwise`. Differences become observable on more strongly nonlinear transitions.

### Tests
- **+29 tests in `prg/tests/test_nonlinear_upks.py`**: shapes, terminal equality, PSD shrinkage on the sigma-point covariance, Joseph form equivalence, **sigma-set parametric coverage (3 sets)** including a `ParamError` on unknown set name, edge cases (`N=1`, generator semantics, double-call, external `data_generator`, missing ground truth), exception policy (`ParamError`, `PKFError` root), `caplog`-based INFO/DEBUG emission, and a regression test (UPKS MSE not significantly degrading vs UPKF, ratio < 1.02 on 20 seeds × N=300).
- Total: 187 tests pass (up from 158).

---

## [2.3.0] - 2026-05-15

### Added

- **`NonLinear_EPKS` — Extended Pairwise Kalman Smoother** ([`prg/classes/nonlinear_epks.py`](prg/classes/nonlinear_epks.py)). Two-pass smoother extending `NonLinear_EPKF`. The backward pass reuses the linear PKS recursion with the per-step Jacobian `F_{n+1}` (evaluated at the filtered point `(X_{n|n}, y_n)`) replacing the constant `A` matrix. Jacobians are recomputed in the backward pass rather than stored — adds one extra `param.jacobiens_g` call per step, but requires no API change on the parent `NonLinear_EPKF`. Joseph form available via the `joseph=True` flag, mathematically equivalent (~1e-16 in double precision) and more useful here than in the linear case (per-step Jacobians can be locally ill-conditioned).
- **EPKS report section** (`Report/NonLinearSmoothingReport/Sections/Section3_EPKS.tex`) with derivation, Joseph form, augmented-state EKF equivalence remark, and a dedicated §3.6 explaining why PSD shrinkage of the *linearised* covariance does not translate to systematic per-trajectory MSE reduction (linearisation bias).
- **EPKS figure generator** (`Report/.../Figures/generate_epks_figure.py`) with the same auto-detected repo-root mechanism as the linear PKS script.

### Caveats
- **Not suitable for augmented nonlinear models.** When `param.augmented=True`, the joint predicted covariance `P^{ZZ}_{n+1|n}` is structurally rank-deficient (Y is a noise-free function of X), and the backward Cholesky fails with `CovarianceError`. The EPKS in this release targets the pairwise (non-augmented) family. Documented in the §3.5 of the report.

### Tests
- **+25 tests in `prg/tests/test_nonlinear_epks.py`**: shapes, terminal equality, PSD shrinkage on linearised covariance, Joseph form equivalence and shrinkage, edge cases (N=1, generator semantics, double-call, external `data_generator`, missing ground truth), exception policy (`ParamError`, `PKFError` root), `caplog`-based INFO/DEBUG emission assertions, and a regression test that the EPKS MSE does not significantly degrade vs the EPKF (ratio < 1.02 on 20 seeds × N=300 of `model_x2_y1_pairwise`).
- Total: 158 tests pass (up from 133).

---

## [2.2.0] - 2026-05-15

### Added

- **`Linear_PKS` — linear pairwise Kalman smoother** ([`prg/classes/linear_pks.py`](prg/classes/linear_pks.py)). Two-pass RTS-style smoother extending `Linear_PKF`. The backward pass operates at the **joint** `(X, Y)` level: the pairwise model is Markov in `Z = (X, Y)` (not in `X` alone — the `A^{yx}` block couples `Y_{n+1}` directly to `X_n`), so the smoothing gain `G_n` is a `(dim_x, dim_xy)` matrix mapping the joint `Z`-residual to the `X`-correction. New API: `process_smoother(N, data_generator)` generator and `process_N_data_smoother(N, ...)` eager wrapper, both yielding `(k, x_true, y, X_predict, X_update, X_smooth)`.
- **Joseph form of the smoother covariance update** (`joseph=True` flag). Explicitly symmetric and PSD-preserving form `P^{xx}_{n|N} = (I, -G_n) Omega_n (I, -G_n)^T + G_n^x P^{xx}_{n+1|N} (G_n^x)^T`, analog of the paper's `PKFJoseph` proposition for the forward step. Agrees with the standard form to machine precision (`~1e-15`) on the linear case; becomes useful for the upcoming nonlinear extensions (EPKF / UPKF smoothers).
- **`HistoryTracker` public API for indexed access and in-place updates** — `__getitem__`, `__iter__`, `update_record(idx, **fields)`. Two-pass algorithms (smoothers) can now augment forward-pass records without touching the private `_history` list. Backward-compatible: existing callers using `record()` / `last()` / `as_dataframe()` are unaffected.
- **Linear smoother report** (in a separate doc tree, see `Report/NonLinearSmoothingReport/`) with derivation, Joseph form proof, and reproducibility script for the comparison figures.

### Logging & verbose
- Module logger `prg.classes.linear_pks` emits `INFO` at backward-pass entry/exit (with `N_records` and `joseph` mode) and `DEBUG` per step (gain norm + traces, gated by `isEnabledFor` to skip formatting cost when off).
- `verbose > 1` calls `rich_show_fields` on each smoothed record, mirroring the forward-pass display.

### Exception policy
- `CovarianceError` is raised with `(step, matrix_name)` attributes on backward Cholesky failure of `P^{ZZ}_{n+1|n}` or PSD violation of the smoothed covariance. The standard project taxonomy (`ParamError`, `InvertibilityError`, `NumericalError`, `StepValidationError`, `FilterError`) propagates unwrapped through `process_smoother` and `process_N_data_smoother`.

### Tests
- **+40 tests in `prg/tests/test_linear_pks.py`** covering shapes, terminal equality, PSD shrinkage of `P^{xx}_{n|n} - P^{xx}_{n|N}`, Joseph form equivalence and shrinkage, augmented-state RTS equivalence (with a standalone reference smoother implementation in the test file), MSE regression on `x1y1` and `x2y2` pairwise models, edge cases (`N=1`, generator semantics, double-call, external `data_generator`, missing ground truth, singular predicted covariance), `HistoryTracker` public-API contracts, full exception taxonomy (`PKFError` root, `ParamError` for invalid `N`), and `caplog`-based assertions on `INFO`/`DEBUG` log emission.
- Total: 133 tests pass (up from 93).

---

## [2.1.2] - 2026-05-05

### Fixed

- **CI lint** — replaced the ``zero_noise = {s: 0 for s in ...}`` dict comprehension introduced in v2.1.1 with ``dict.fromkeys(..., 0)`` (ruff C420).
- **CI tests on every Python version** — moved ``pytest-qt`` from the ``[dev]`` extras group to ``[gui]``. ``pytest-qt`` requires a Qt binding (PyQt6 / PySide6) at *import time*; with the binding only available under ``[gui]``, ``pip install -e .[dev]`` (used by CI) was triggering ``ERROR: pytest-qt requires either PySide6, PyQt5 or PyQt6 installed`` and aborting collection. ``[dev]`` is now self-sufficient for the public test suite; GUI test collection requires ``[gui,dev]`` (or ``[all]``).

---

## [2.1.1] - 2026-05-05

### Fixed

- **EPKF crash on `BaseModelFxHx` models with multiplicative noise** — the symbolic Jacobians ``df/dx`` and ``dh/dx`` were lambdified over state variables only. For additive-noise models the Jacobians contain no noise symbols, so this happened to work; for multiplicative-noise models such as ``model_x1_y1_multiplicative_augmented`` the noise symbols survived in the Jacobian and ``np.array(..., dtype=float)`` raised ``TypeError: Cannot convert expression to float`` at the first prediction step. The Jacobians are now substituted at the linearization point ``noise = 0`` (the noise mean) before lambdify, which is the correct linearization for the EKF/EPKF and a no-op for additive-noise models. **No paper result is impacted**: this combination is not exercised by any of the ``run_paper_section*.py`` scripts (UKF runs on the augmented model, sigma-point based; EPKF/UPKF run on the pairwise version which uses ``BaseModelGxGy``).

### Changed

- **Soft post-construction kwargs in both factories** — ``ModelFactoryLinear.create`` and ``ModelFactoryNonLinear.create`` no longer raise on extra kwargs. Class-based nonlinear models receive the constructor-accepted subset; everything else (including kwargs that survive on config-driven models) becomes a post-construction ``setattr`` for attributes that already exist on the instance. Lets the Sensitivity tab sweep universal UPKF / UKF tuning knobs (``alpha`` / ``beta`` / ``kappa``) on any model without surfacing the config/class distinction.

---

## [2.1.0] - 2026-05-05

### Added

- **`model_kwargs` on `FilterRunner`** — constructor-time scalar overrides forwarded to the model factory. Required for parameter sweeps to genuinely vary `q_x`, `q_y`, etc. (the previous post-construction `setattr` path was silently no-op for matrices already baked into `param.mQ`).
- **Factories accept `**kwargs`** — `ModelFactoryNonLinear.create(name, **kwargs)` forwards to class-discovered constructors; `ModelFactoryLinear.create(name, **kwargs)` raises if any are passed (linear models are config-driven).
- **Tutorial 06** — [`tutorial_06_filter_runner_and_config.ipynb`](notebooks/tutorial_06_filter_runner_and_config.ipynb): high-level orchestration with `FilterRunner` + `RunOptions`, parameter sweeps via `model_kwargs`, and TOML session-config replay through `awesomepkf-<filter> --config foo.toml`.

### Changed

- **`ipynb/` → `notebooks/`** — directory renamed to the conventional name. README, `pyproject.toml` (`tool.coverage.exclude`), and internal notebook references updated. Notebook `sys.path` insertions are unchanged (depth-relative).
- **Tutorials 01 and 02** "Going Further" tables list the unified dispatcher entry points (`awesomepkf-<filter> --config session.toml`, `python -m prg.run_<filter>`).
- **`.gitignore`** — added `/prg/gui` (no trailing slash) so symlinks pointing at the canonical GUI directory are also ignored across worktrees.

### Fixed

- **Tutorial 05** — `prg/models/nonLinear/` (camel-case path used as `Path(...).write_text` target) corrected to `prg/models/nonlinear/`. On case-sensitive filesystems the previous path silently created a parallel directory the factory never scanned.
- **Tutorials 02 and 04** — model name `model_x1_y1_gordon_classic` corrected to `model_x1_y1_Gordon_classic`.

---

## [0.4.0] - 2026-04-21

### Changed

- **Section 5 experiment replaced**: the real-data experiment (Section 5 of the paper) now uses S&P 500 stochastic volatility instead of ENSO climate data
  - Latent state: log-variance $x_n = \log(\mathrm{RV}_n^{\mathrm{Park}})$ (Parkinson range-based estimator)
  - Observation: log-squared return $\tilde{y}_n = \log r_n^2 - \mu_w$, with log-χ² noise (σ ≈ 2.22)
  - Training period: 2000–2015 (~4 000 daily observations); test period: 2016–2023 (~2 000 daily observations)
  - EPKF achieves MSE = 1.26 on test set, beating linear regression (MSE = 1.43) and the single-shot estimator (MSE = 6.53)
- **`run_paper_section5.py`** rewritten for the S&P 500 SV experiment (downloads data via `yfinance`, Parkinson estimator as ground-truth proxy, generates `nn_gx_gy_sv.png`, `epkf_sv.png`, `upkf_sv.png`, `ppf_sv.png`)
- **`run_paper_section5_enso.py`** — original ENSO script archived under this new name for reference

### Added

- **Bibliography entries** in the paper: `Parkinson1980` (Parkinson range-based variance estimator) and `Taylor1994SV` (Taylor stochastic volatility review)
- **New figures**: `nn_gx_gy_sv.png`, `epkf_sv.png`, `upkf_sv.png`, `ppf_sv.png` (generated by `run_paper_section5.py`)

---

## [0.3.0] - 2026-04-21

### Added

- **Paper reproducibility scripts** for the article "Non-linear extensions to Gaussian pairwise Kalman filter"
  - `run_paper_section4.py` — synthetic experiment (EPKF / UPKF / PPF / EKF-aug / UKF-aug) with timing
  - `run_paper_section5.py` — real ENSO data experiment (downloads data, trains NNModel, runs filters)
- **NNModel** (`prg/utils/nn_model.py`) — MLP-based transition model (2×64, tanh) for data-driven dynamics estimation; exposes `g()` and `jacobians_g()` via PyTorch autograd
- **`--list-models` flag** in `run_simulator.py` to print all available linear and nonlinear models then exit

### Fixed

- **UPKF lambda bug** (`SigmaPointsSet.py`): `lambda_` is now recomputed locally from the actual sigma-point dimension `dim` (= `2p+q` for UPKF, `p` for UKF) rather than read from `param.lambda_` which was always computed from `dim_x` alone — this caused incorrect sigma-point spreads and weight values when `p ≠ q`

---

## [0.2.0] - 2026-03-18

### Added

- **Lotka-Volterra nonlinear pairwise model** (`model_x1_y1_LotkaVolterra_pairwise`)
  - Symplectic Suris integrator for long-term stability
  - Additive noise formulation in both standard and augmented variants
  - New tutorial `tutorial_05` demonstrating PKF/EPKF/UPKF/PPF on a prey-predator system
- **Lotka-Volterra parameter estimation script** (`estimate_lotka_volterra.py`)
- **Real data pipeline** for Lotka-Volterra CSV files
  - Cleaned CSV output `*_clean_xy.csv` with columns `(t, X0, Y0)`
  - Glob restricted to `[Cc][0-9]*.csv` to avoid processing generated files
  - `realdata/` subdirectory preserved by `clean_dirs.sh`

### Fixed

- `latex_model()` now handles multiplicative noise correctly
- `NonLinear_PF` no longer crashes on pairwise models (tutorial_04)
- Augmented LV model: Q scaled by equilibrium² to prevent Cholesky failure
- Augmented LV model: Euler scheme used to prevent exp overflow

---

## [0.1.0] - 2026-03-16

### Added

- **Pairwise Kalman Filter (PKF)** for linear state-space models
  - Support for classic, augmented and pairwise model formulations
  - Linear models: `x1_y1`, `x2_y2`, `x3_y1` with `AQ` and `Sigma` parameterizations
- **Extended Pairwise Kalman Filter (EPKF)** for nonlinear models
- **Unscented Pairwise Kalman Filter (UPKF)** with multiple sigma-point sets
  - `wan2000` (Wan & Van der Merwe), `cubature`, and custom sets via `SigmaPointsSet`
- **Unscented Kalman Filter (UKF)** adapted for pairwise model parameterization
  - Correct noise extraction from `B @ mQ @ B^T`
  - H-recovery from pairwise `A` matrix (`H = A_yx @ inv(F)`)
  - Cross-covariance M correction in the update step
- **Pairwise Particle Filter (PPF)** and **Bootstrap Particle Filter (PF)**
  - Sequential importance resampling
  - Configurable number of particles
- **Data simulator** (`run_simulator.py`) for linear and nonlinear models
- **CLI entry points**: `awesomepkf-simulate`, `awesomepkf-pkf`, `awesomepkf-epkf`,
  `awesomepkf-upkf`, `awesomepkf-ukf`, `awesomepkf-ppf`, `awesomepkf-pf`
- NEES and NIS calibration metrics with history tracking
- Rich terminal output and matplotlib plots

[2.16.1]: https://github.com/sderrode/awesomepkf/compare/v2.16.0...v2.16.1
[2.16.0]: https://github.com/sderrode/awesomepkf/compare/v2.15.1...v2.16.0
[2.15.1]: https://github.com/sderrode/awesomepkf/compare/v2.15.0...v2.15.1
[2.15.0]: https://github.com/sderrode/awesomepkf/compare/v2.14.0...v2.15.0
[2.10.0]: https://github.com/sderrode/awesomepkf/compare/v2.9.0...v2.10.0
[0.4.0]: https://github.com/sderrode/awesomepkf/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/sderrode/awesomepkf/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/sderrode/awesomepkf/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/sderrode/awesomepkf/releases/tag/v0.1.0
