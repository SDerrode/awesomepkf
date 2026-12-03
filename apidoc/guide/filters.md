# Filters and smoothers

## The pairwise model

A pairwise Markov model only assumes that the couple \(Z_n = (X_n, Y_n)\) is a Markov chain.
In the linear-Gaussian case

$$
Z_{n+1} = A\, Z_n + B\, W_{n+1}, \qquad W_{n+1} \sim \mathcal N(0, Q),
$$

with \(A = \begin{pmatrix} A^{xx} & A^{xy} \\ A^{yx} & A^{yy} \end{pmatrix}\). The classical
state-space model is the special case \(A^{xy} = 0\) (no back-action of the observation on the
state) and \(A^{yy} = 0\) (no observation memory). In the nonlinear case the transition is
\(Z_{n+1} = g(Z_n, W_{n+1})\), written either as \((f, h)\) or as \((g_x, g_y)\) — see the
[model catalogue](../models.md).

## Filters

Every filter has the same interface: `process_N_data(N, data_generator=None)` returns one tuple
`(k, x_true, y_obs, X_predict, X_update)` per step and fills `filter.history`; called with `N`
and no generator it simulates the model first. The command-line equivalents are listed in
[Command-line tools](../cli.md).

| Filter | Class | Model | Approximation | Command |
|---|---|---|---|---|
| Pairwise Kalman Filter | `Linear_PKF` | linear pairwise | exact | `awesomepkf-pkf` |
| Extended PKF | `NonLinear_EPKF` | nonlinear pairwise | first-order linearisation (Jacobians) | `awesomepkf-epkf` |
| Unscented PKF | `NonLinear_UPKF` | nonlinear pairwise | sigma points (`sigmaSet=`: `wan2000`, `cpkf`, `lerner2002`, `ito2000`) | `awesomepkf-upkf` |
| Pairwise Particle Filter | `NonLinear_PPF` | nonlinear pairwise | sequential Monte Carlo (`n_particles=`) | `awesomepkf-ppf` |
| Unscented Kalman Filter | `NonLinear_UKF` | classical (Markov in \(X\)) | sigma points | `awesomepkf-ukf` |
| Particle Filter | `NonLinear_PF` | classical | bootstrap SMC | `awesomepkf-pf` |

UKF and PF are the classical (non-pairwise) baselines, for models Markov in \(X\) alone.

## Smoothers

Smoothers are **two-pass, offline** estimators conditioning on the entire observation
sequence: they return \(p(X_n \mid y_{0:N})\), at least as precise (in the PSD sense) as the
filtered \(p(X_n \mid y_{0:n})\) in the linear-Gaussian case. Their
`process_N_data_smoother(N, data_generator=None)` adds `X_smooth` to each tuple.

| Smoother | Class | Forward pass | Backward pass |
|---|---|---|---|
| Linear PKS | `Linear_PKS(param, method=...)` | PKF | six equivalent variants, below |
| Extended PKS | `NonLinear_EPKS` | EPKF | pairwise RTS on the per-step linearised dynamics |
| Unscented PKS | `NonLinear_UPKS` | UPKF | pairwise RTS with sigma-point cross-covariances |
| Pairwise particle smoother | `NonLinear_PPS` | PPF | forward-filtering backward-smoothing (FFBSm) on the joint couple kernel |

The Kalman-type smoothers (PKS, EPKS, UPKS) accept `joseph=True` for the explicitly PSD-preserving Joseph form
(mathematically equivalent at the optimal gain, useful when the problem is ill-conditioned).

### Linear Pairwise Kalman Smoother (PKS)

The linear PKS runs the PKF forward, then a backward recursion at the **joint** \((X, Y)\)
level. The pairwise model is Markov in \(Z = (X, Y)\), not in \(X\) alone, so the smoothing
gain \(G_n\) has shape `(dim_x, dim_x + dim_y)`. Equivalently, it is the classical RTS
smoother applied to the augmented state \(Z\) with the degenerate observation
\(Y_n = (0\;\; I)\, Z_n\).

`Linear_PKS` is a façade selecting the backward pass with `method=`. All variants return the
same smoothed mean and covariance as RTS to round-off on the linear-Gaussian model (Geng et
al., 2023); the explicit classes `Linear_PKS_RTS`, `Linear_PKS_BF`, `Linear_PKS_MBF`,
`Linear_PKS_MF`, `Linear_PKS_DWY` and `Linear_PKS_VAR` are also exported.

| `method=` | Smoother | Backward pass |
|---|---|---|
| `"RTS"` *(default)* | Rauch–Tung–Striebel | smoothing gain \(G_n\) coupling \(X_n\) to the whole couple \(Z_{n+1}\) |
| `"BF"` | Bryson–Frazier | adjoint smoother at the **couple** level |
| `"MBF"` | Modified Bryson–Frazier (Bierman) | adjoint smoother at the **filtered \(X\)** level |
| `"MF"` *(alias `"2F"`)* | Mayne–Fraser two-filter | fuses, in information form, the forward posterior with a backward information filter |
| `"MF-info"` *(alias `"2F-info"`)* | Mayne–Fraser, backward likelihood filter | same fusion, backward information filter of the reduced model: no prior moments, no transition inverse, only \(R^{yy} \succ 0\) |
| `"DWY"` | Desai–Weinert–Yusypchuk | backward pairwise filter on the time-reversed couple |
| `"VAR"` | Variational / lifted | one block-tridiagonal solve; the only variant exposing the lag-one cross-covariance `Mk_smooth` (used by the EM) |

```python
from awesomepkf import ModelFactoryLinear, ParamLinear
from awesomepkf.classes.linear_pks import Linear_PKS

model = ModelFactoryLinear.create("model_x1_y1_AQ_pairwise")
p = model.get_params().copy()
dim_x, dim_y = p.pop("dim_x"), p.pop("dim_y")
param = ParamLinear(0, dim_x, dim_y, **p)

pks = Linear_PKS(param, method="RTS", sKey=42)
results = pks.process_N_data_smoother(N=500)
# each tuple: (k, x_true, y_obs, X_predict, X_update, X_smooth)
```

`python -m awesomepkf.run_dwy_equivalence` checks numerically that the six variants agree
(Table III of the smoothing paper); [tutorial 09](../tutorials.md) walks through them.

#### Deterministic control

All six variants accept a known control input \(u_n\): the couple obeys
\(Z_{n+1} = A Z_n + G u_n + B W_{n+1}\). Pass `G` (shape `(dim_xy, dim_u)`) to
`ParamLinear(..., G=G)` and the control sequence to `simulate_N_data(N, u=u)` and
`process_N_data_smoother(N, ..., u=u)`. A deterministic control shifts only the means, never
the covariances; `u=None` / `G=None` keeps the autonomous model.

```python
import numpy as np

G = np.array([[0.6], [0.3]])                 # control on the (X, Y) couple
u = np.ones((500, 1))
param = ParamLinear(0, dim_x, dim_y, **p, G=G)
sim = Linear_PKS(param, sKey=42).simulate_N_data(500, u=u)
res = Linear_PKS(param, method="VAR").process_N_data_smoother(N=None, data_generator=iter(sim), u=u)
```

## Missing observations

`Linear_PKF` accepts **missing observations**: an all-`NaN` \(y_n\) marks a gap, the update is
skipped and the full joint covariance of the couple is carried to the next prediction (exact
marginalisation over the missing \(y_n\)). In a pairwise model \(y\) is a component of the Markov
chain, so the classical "skip the update" recipe is not correct here.

- Partially missing observations, and a missing first observation, raise `ParamError`.
- Smoothing over gaps is supported by `Linear_PKS(method="RTS")`; the other variants and
  the two EM routines reject gapped data with an explicit error.
