"""
AwesomePKF — Pairwise Kalman Filter and variants.

Public API
----------
Filters:
    Linear_PKF      — Linear Pairwise Kalman Filter
    NonLinear_EPKF  — Extended Pairwise Kalman Filter
    NonLinear_UPKF  — Unscented Pairwise Kalman Filter
    NonLinear_UKF   — Unscented Kalman Filter (adapted for pairwise models)
    NonLinear_PPF   — Pairwise Particle Filter
    NonLinear_PF    — Bootstrap Particle Filter

Parameters:
    ParamLinear     — Parameter object for linear models
    ParamNonLinear  — Parameter object for nonlinear models

Model factories:
    ModelFactoryLinear    — Discover and instantiate linear models by name
    ModelFactoryNonLinear — Discover and instantiate nonlinear models by name

Example
-------
>>> from awesomepkf import Linear_PKF, ParamLinear
>>> from awesomepkf.models.linear import ModelFactoryLinear
>>> model = ModelFactoryLinear.create("model_x1_y1_AQ_pairwise")
>>> params = model.get_params()
>>> dim_x, dim_y = params.pop("dim_x"), params.pop("dim_y")
>>> param = ParamLinear(0, dim_x, dim_y, **params)
>>> pkf = Linear_PKF(param, sKey=42)
>>> results = pkf.process_N_data(N=100)
"""

__version__ = "2.18.1"

# Public names are imported on first access (PEP 562): ``import awesomepkf`` stays fast, and only the parts
# actually used load their dependencies (sympy for the nonlinear models, matplotlib for plots...).
_LAZY = {
    "Linear_PKF": "awesomepkf.classes.linear_pkf",
    "NonLinear_EPKF": "awesomepkf.classes.nonlinear_epkf",
    "NonLinear_PF": "awesomepkf.classes.nonlinear_pf",
    "NonLinear_PPF": "awesomepkf.classes.nonlinear_ppf",
    "NonLinear_UKF": "awesomepkf.classes.nonlinear_ukf",
    "NonLinear_UPKF": "awesomepkf.classes.nonlinear_upkf",
    "ParamLinear": "awesomepkf.classes.param_linear",
    "ParamNonLinear": "awesomepkf.classes.param_nonlinear",
    "ModelFactoryLinear": "awesomepkf.models.linear",
    "ModelFactoryNonLinear": "awesomepkf.models.nonlinear",
}


def __getattr__(name):
    if name in _LAZY:
        import importlib

        value = getattr(importlib.import_module(_LAZY[name]), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'awesomepkf' has no attribute {name!r}")


def __dir__():
    return sorted([*globals(), *_LAZY])


__all__ = [
    # Filters
    "Linear_PKF",
    # Model factories
    "ModelFactoryLinear",
    "ModelFactoryNonLinear",
    "NonLinear_EPKF",
    "NonLinear_PF",
    "NonLinear_PPF",
    "NonLinear_UKF",
    "NonLinear_UPKF",
    # Parameters
    "ParamLinear",
    "ParamNonLinear",
    "__version__",
]
