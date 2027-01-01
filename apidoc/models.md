# Model catalogue

The library ships ready-to-use linear and nonlinear models, held in two registries and created
by name:

```python
from awesomepkf import ModelFactoryLinear, ModelFactoryNonLinear

ModelFactoryLinear.list_models()
model = ModelFactoryNonLinear.create("model_x1_y1_pairwise")
print(model.latex_model())      # the equations below
```

The name encodes the dimensions (`x2_y1`: `dim_x = 2`, `dim_y = 1`) and the kind of model:

- **classical** — Markov in \(X\) alone: \(X_{n+1} = f(X_n, V^x)\), \(Y_n = h(X_n, V^y)\)
  (linear: `AQ_classic`, built from \((F, C, H, D)\));
- **pairwise** — the couple \(Z = (X, Y)\) is Markov: \(X_{n+1} = g_x(X_n, Y_n, V^x)\),
  \(Y_{n+1} = g_y(X_n, Y_n, V^y)\) (linear: `AQ_pairwise` from the transition \(A\), or
  `Sigma_pairwise` from the scalar \((a, b, c, d, e)\) parametrisation);
- **augmented** — a pairwise model rewritten as an equivalent classical one on the augmented state \([x; y]\).

Noise covariances not set by a model are drawn once from a fixed seed. The equations show them
with 4 significant digits; the exact values are in `model.mQ`. New linear models and simple nonlinear ones are one registry entry
(`awesomepkf/models/linear/configs.py`, `awesomepkf/models/nonlinear/configs.py`);
[tutorial 05](tutorials.md) adds a Lotka–Volterra model step by step.

!!! note "Generated page"
    This catalogue is generated from the installed registries each time the documentation is built.

<!-- model-catalogue -->
