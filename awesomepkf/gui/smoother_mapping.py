"""Filter → Smoother class mapping + compatibility / construction helpers.

Used by every smoother-aware GUI widget (Single Run, Smoother tab,
Comparison, Sensitivity, Demo Gallery). Kept in the GUI namespace
because no out-of-GUI code needs it.

Conventions
-----------
- The mapping is keyed by the filter short name (matching
  ``FILTER_SPECS``: ``pkf``, ``epkf``, ``upkf``, ``ukf``, ``pf``, ``ppf``).
- ``pf`` has no smoother implemented yet (the FFBSm in ``NonLinear_PPS``
  is pairwise-specific). It maps to ``None``.
- Each smoother is constructed from the *param* of its forward filter
  plus the same hyperparameters the filter uses (sigma-set, particle
  count) and an optional ``joseph`` flag for the four Kalman variants.

This module performs **no GUI** — it is a pure Python module so it
remains importable from headless tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from prg.classes.linear_pks import Linear_PKS
from prg.classes.nonlinear_epks import NonLinear_EPKS
from prg.classes.nonlinear_pps import NonLinear_PPS
from prg.classes.nonlinear_uks import NonLinear_UKS
from prg.classes.nonlinear_upks import NonLinear_UPKS

__all__ = [
    "FILTER_SUPPORTS_SMOOTHER",
    "SMOOTHER_MAP",
    "SmootherSpec",
    "make_smoother",
    "smoother_class_for",
    "supports_joseph",
]


@dataclass(frozen=True)
class SmootherSpec:
    """Static description of a smoother variant exposed by the GUI."""

    filter_name: str           # e.g. "pkf"
    smoother_acronym: str      # short label shown in tables (e.g. "PKS")
    smoother_class: type       # the class to instantiate
    supports_joseph: bool      # True for the four Kalman smoothers, False for PPS


# Mapping authoritative for the GUI. ``pf`` deliberately omitted — no
# classical particle smoother is implemented in this release.
SMOOTHER_MAP: dict[str, SmootherSpec] = {
    "pkf":  SmootherSpec("pkf",  "PKS",  Linear_PKS,      True),
    "epkf": SmootherSpec("epkf", "EPKS", NonLinear_EPKS,  True),
    "upkf": SmootherSpec("upkf", "UPKS", NonLinear_UPKS,  True),
    "ukf":  SmootherSpec("ukf",  "UKS",  NonLinear_UKS,   True),
    "ppf":  SmootherSpec("ppf",  "PPS",  NonLinear_PPS,   False),
}

#: Reverse-lookup convenience: True iff ``FILTER_SPECS[name]`` has a smoother.
FILTER_SUPPORTS_SMOOTHER: dict[str, bool] = {
    "pkf":  True,
    "epkf": True,
    "upkf": True,
    "ukf":  True,
    "pf":   False,   # no classical particle smoother
    "ppf":  True,
}


def smoother_class_for(filter_name: str) -> type | None:
    """Return the smoother class for ``filter_name`` or ``None``."""
    spec = SMOOTHER_MAP.get(filter_name)
    return spec.smoother_class if spec is not None else None


#: The filters (PKF / EPKF / UPKF / UKF) always update their covariance in Joseph form.
#: This option only selects the Joseph form of the smoothed (backward) covariance.
JOSEPH_LABEL = "Joseph form for the smoothed covariance"
JOSEPH_TOOLTIP = (
    "The filters (PKF / EPKF / UPKF / UKF) always use the Joseph form for their update. "
    "This box applies it to the smoother's backward covariance as well (PKS / EPKS / UPKS / UKS): "
    "it keeps that covariance PSD under heavy rounding. PPS has no Joseph form."
)


def supports_joseph(filter_name: str) -> bool:
    """True iff the smoother for ``filter_name`` accepts a ``joseph`` flag."""
    spec = SMOOTHER_MAP.get(filter_name)
    return bool(spec.supports_joseph) if spec is not None else False


def make_smoother(
    filter_name: str,
    *,
    param: Any,
    sKey: int | None = None,
    verbose: int = 0,
    sigma_set: str | None = None,
    n_particles: int | None = None,
    joseph: bool = False,
):
    """Instantiate the smoother matching ``filter_name``.

    Dispatch table — each branch passes only the constructor arguments
    its target class accepts, so the caller can pass *all* possible
    knobs without worrying about the per-class signature.

    Raises
    ------
    KeyError
        If ``filter_name`` has no associated smoother (currently only
        ``pf``).
    """
    spec = SMOOTHER_MAP.get(filter_name)
    if spec is None:
        raise KeyError(
            f"No smoother is registered for filter {filter_name!r}. "
            f"Supported: {sorted(SMOOTHER_MAP)}."
        )
    cls = spec.smoother_class
    common = {"sKey": sKey, "verbose": verbose}
    if filter_name == "pkf":
        return cls(param, **common, joseph=joseph)
    if filter_name == "epkf":
        return cls(param, **common, joseph=joseph)
    if filter_name == "upkf":
        return cls(param, sigmaSet=sigma_set or "wan2000", **common, joseph=joseph)
    if filter_name == "ukf":
        return cls(param, sigmaSet=sigma_set or "wan2000", **common, joseph=joseph)
    if filter_name == "ppf":
        return cls(param, n_particles=n_particles or 300, **common)
    raise AssertionError(f"unreachable: {filter_name!r}")
