# Quick start

This page walks through the typical workflow: pick a pairwise model, simulate the couple
\((X, Y)\), filter it with the three nonlinear pairwise filters, then smooth it offline.
The same steps are available [from the command line](#from-the-command-line).

## 1. Pick a model

Models are created by name from two registries (see the [model catalogue](models.md)), then
wrapped in a parameter object that the filters consume:

```python
from awesomepkf import (
    ModelFactoryNonLinear,
    NonLinear_EPKF,
    NonLinear_PPF,
    NonLinear_UPKF,
    ParamNonLinear,
)

model = ModelFactoryNonLinear.create("model_x1_y1_pairwise")
p = model.get_params().copy()
dim_x, dim_y = p.pop("dim_x"), p.pop("dim_y")
param = ParamNonLinear(0, dim_x, dim_y, **p)
```

`ModelFactoryNonLinear.list_models()` (and `ModelFactoryLinear.list_models()`) return the
available names.

## 2. Simulate the couple (X, Y)

Every filter can simulate its own model. Simulating once and feeding the same trajectory to
all the filters makes the comparison fair:

```python
N = 1000
sim = NonLinear_EPKF(param, sKey=42).simulate_N_data(N)   # list of (k, x_true, y_obs)
```

## 3. Filter with EPKF, UPKF and PPF

```python
import numpy as np

filters = {
    "EPKF": NonLinear_EPKF(param, sKey=42),
    "UPKF": NonLinear_UPKF(param, sigmaSet="wan2000", sKey=42),
    "PPF":  NonLinear_PPF(param, n_particles=500, sKey=42),
}

def mse(results, col):
    # each tuple: (k, x_true, y_obs, X_predict, X_update[, X_smooth])
    xt = np.array([r[1].ravel() for r in results if r[col] is not None])
    xe = np.array([r[col].ravel() for r in results if r[col] is not None])
    return float(np.mean((xt - xe) ** 2))

for name, flt in filters.items():
    res = flt.process_N_data(N=None, data_generator=iter(sim))
    print(f"{name}: MSE = {mse(res, 4):.4f}")
```

`process_N_data(N=...)` without a `data_generator` simulates and filters in one call. The
full step-by-step history (predicted / updated means and covariances, innovations…) is kept in
`flt.history` (`flt.history.as_dataframe()`), with error metrics (MSE, NEES, NIS) and plots.

The UPKF takes one of four sigma-point sets: `wan2000`, `cpkf`, `lerner2002`, `ito2000`.

## 4. Smooth

The smoothers condition on the *whole* observation sequence \(y_{0:N}\). They extend the
corresponding filter with a backward pass at the couple level:

```python
from awesomepkf.classes.nonlinear_upks import NonLinear_UPKS

upks = NonLinear_UPKS(param, sigmaSet="wan2000", sKey=42)
res = upks.process_N_data_smoother(N=None, data_generator=iter(sim))
print(f"UPKF: {mse(res, 4):.4f}   UPKS: {mse(res, 5):.4f}")
```

`NonLinear_EPKS` and `NonLinear_PPS` follow the same pattern; on linear models
`Linear_PKS(param, method=...)` offers six equivalent backward passes (see
[Filters and smoothers](guide/filters.md#linear-pairwise-kalman-smoother-pks)).

## Linear models

The linear pipeline is identical with `ModelFactoryLinear`, `ParamLinear` and `Linear_PKF`:

```python
from awesomepkf import Linear_PKF, ModelFactoryLinear, ParamLinear

model = ModelFactoryLinear.create("model_x1_y1_AQ_pairwise")
p = model.get_params().copy()
dim_x, dim_y = p.pop("dim_x"), p.pop("dim_y")
param = ParamLinear(0, dim_x, dim_y, **p)

results = Linear_PKF(param, sKey=42).process_N_data(N=500)
```

## From the command line

The same workflow with the [installed commands](cli.md):

```bash
awesomepkf-simulate --N 1000 --nonlinear-model-name model_x1_y1_pairwise --data-filename testNL.csv --s-key 42

awesomepkf-epkf --nonlinear-model-name model_x1_y1_pairwise --data-filename testNL.csv --plot
awesomepkf-upkf --nonlinear-model-name model_x1_y1_pairwise --data-filename testNL.csv --sigma-set wan2000 --plot
awesomepkf-ppf  --nonlinear-model-name model_x1_y1_pairwise --data-filename testNL.csv --n-particles 500 --plot
```

## Going further

- [Tutorial notebooks](tutorials.md), from a first linear filter to learning and testing the couple structure.
- [`FilterRunner`](api/runner.md) to orchestrate runs and parameter sweeps from a reproducible spec.
