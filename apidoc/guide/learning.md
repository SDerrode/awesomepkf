# Parameter learning

The [`awesomepkf.learning`](../api/learning.md) module offers three estimators for the
**linear-Gaussian** case. Parameter identification for nonlinear EPKF / UPKF models is not
covered (it requires a separate procedure, e.g. a neural network as in the TSP paper's
real-data experiment).

| Estimator | Function | Learns | CLI |
|---|---|---|---|
| Method of moments | `estimate_pmm_params` | the five scalar PMM parameters \((a, b, c, d, e)\) | `awesomepkf-fit-pkf` |
| Partial EM, noise | `estimate_noise_em` | the joint noise covariance \(Q\), with \(A\) known | — |
| Partial EM, dynamics | `estimate_dynamics_em` | the couple blocks \(A^{xy}\) (back-action) and \(A^{yy}\) (observation memory) | — |
| Back-action test | `back_action_lrt` | likelihood-ratio test of \(H_0: A^{xy} = 0\) | — |

## Method of moments (scalar PMM)

For the linear scalar case (`dim_x = dim_y = 1`), the five PMM parameters are estimated from a
two-column time series:

```bash
awesomepkf-fit-pkf \
    --data-filename data/samples/windfarms/site1_202210_Month_586_norm.csv \
    --x-col ActivePower_KWh --y-col WindSpeed \
    --output learned_params.npz --verbose 1
```

On the WindFarms sample shipped in the repository the fit lands clearly outside the HMM
(classical Kalman) submanifold: the gap \(\Delta c \approx 0.53\) between the estimated \(c\)
and its HMM projection \(a b^2\) means that a pairwise model tracks the state more tightly than
the classical Kalman filter. `pmm_to_linear_params` converts the estimate into keyword
arguments for a linear model; [tutorial 08](../tutorials.md) shows the full
load → fit → compare → convert workflow.

## Partial EM for the noise covariance

With the transition \(A\) **known**, `estimate_noise_em` estimates only the joint process-noise
covariance \(Q\) (with \(B = I\)). The E-step is the variational smoother
(`Linear_PKS(method="VAR")`, the only one exposing the lag-one cross-covariance); the M-step is
closed-form, and the observed-data log-likelihood is non-decreasing.

```python
from awesomepkf.learning import estimate_noise_em

result = estimate_noise_em(param, data, block_diagonal=True)
result.Q          # estimated (dim_xy, dim_xy) joint noise covariance, PSD
result.loglik     # per-iteration observed-data log-likelihood
result.converged  # bool
```

!!! note "Identifiability"
    \(Y\) alone never fixes the full \(Q\): the likelihood is flat along \(d_x(d_x+1)/2\) directions, and
    the estimate depends on `Q_init`. With `block_diagonal=True` (fit with \(Q^{xy} = 0\)), \(Q\) is
    recovered when \(Y\) is large enough for \(X\), e.g. \((d_x, d_y)\) = (1, 1), (1, 2) or (2, 2), but not
    (2, 1) or (3, 1). `estimate_noise_em` counts the parameters that \(Y\) fixes and warns when some are not.

## Partial EM for the couple dynamics, and the back-action test

Dually, `estimate_dynamics_em` holds \(A^{xx}\), \(A^{yx}\) and \(Q\) fixed and learns the two
blocks that define a *couple* — the back-action \(A^{xy}\) (\(Y \to X\)) and the observation
memory \(A^{yy}\) (\(Y \to Y\)), both zero in a classical model — starting from the classical
initialisation \(A^{xy} = A^{yy} = 0\). Neither block is identifiable from \(y\) alone:
the change of state \(X \to TX + KY\) leaves the law of \(y\) unchanged and modifies both. Holding
\(A^{xx}\), \(A^{yx}\) and \(Q\) fixed pins them when \((A^{xx}, A^{yx})\) is observable. In practice
\(A^{yy}\) is recovered more tightly than \(A^{xy}\), which acts only through the latent state.

Whether back-action is present at all is a hypothesis test: `back_action_lrt` fits \(A^{xy}\)
free against \(A^{xy} = 0\) (with \(A^{yy}\) a free nuisance in both) and returns the
likelihood-ratio statistic, asymptotically \(\chi^2\) with `dim_x * dim_y` degrees of freedom
under \(H_0\).

```python
from awesomepkf.learning import back_action_lrt, estimate_dynamics_em

res = estimate_dynamics_em(classical_init_param, data)   # learns A_xy, A_yy
res.A_xy, res.A_yy, res.loglik, res.converged

lrt = back_action_lrt(classical_init_param, data)        # test H0: A_xy = 0
lrt.stat, lrt.dof, lrt.pvalue
```

See [tutorial 10](../tutorials.md) and the scripts `em_identification.py`, `em_lrt.py` of the
[paper reproduction](../reproducibility.md).
