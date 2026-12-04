# API reference

Generated from the docstrings of the installed package.

The top-level namespace exposes the main entry points (imported lazily on first access):

```python
from awesomepkf import (
    Linear_PKF, NonLinear_EPKF, NonLinear_UPKF, NonLinear_PPF, NonLinear_UKF, NonLinear_PF,
    ParamLinear, ParamNonLinear,
    ModelFactoryLinear, ModelFactoryNonLinear,
)
```

Smoothers and learning functions are imported from their modules:

```python
from awesomepkf.classes.linear_pks import Linear_PKS
from awesomepkf.classes.nonlinear_epks import NonLinear_EPKS
from awesomepkf.classes.nonlinear_upks import NonLinear_UPKS
from awesomepkf.classes.nonlinear_pps import NonLinear_PPS
from awesomepkf.learning import estimate_noise_em, estimate_dynamics_em, back_action_lrt
```

| Page | Content |
|---|---|
| [Filters](filters.md) | `Linear_PKF`, `NonLinear_EPKF`, `NonLinear_UPKF`, `NonLinear_PPF`, `NonLinear_UKF`, `NonLinear_PF` |
| [Smoothers](smoothers.md) | `Linear_PKS` and its six variants, `NonLinear_EPKS`, `NonLinear_UPKS`, `NonLinear_PPS` |
| [Parameters](parameters.md) | `ParamLinear`, `ParamNonLinear`, `SigmaPointsSet` |
| [Models](models.md) | the model factories and base classes |
| [Learning](learning.md) | method of moments, partial EM, back-action test |
| [Orchestration](runner.md) | `FilterRunner`, `RunOptions`, session configuration |
