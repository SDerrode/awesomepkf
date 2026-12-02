"""
Back-compat re-exports for the legacy ``base_model_linear`` module.

The implementation now lives in:
- :mod:`awesomepkf.models.linear._base`     — :class:`BaseModelLinear`
- :mod:`awesomepkf.models.linear._amq`      — :class:`LinearAmQ`
- :mod:`awesomepkf.models.linear._sigma`    — :class:`LinearSigma`
- :mod:`awesomepkf.models.linear._dynamics` — :class:`DynamicsMixin`
- :mod:`awesomepkf.models.linear._symbolic` — :class:`SymbolicMixin`
- :mod:`awesomepkf.models.linear._plotting` — :class:`PlottingMixin`

This thin shim is kept so existing imports
(``from awesomepkf.models.linear.base_model_linear import LinearAmQ``) keep
working.
"""

from awesomepkf.models.linear._amq import LinearAmQ
from awesomepkf.models.linear._base import BaseModelLinear
from awesomepkf.models.linear._sigma import LinearSigma

__all__ = ["BaseModelLinear", "LinearAmQ", "LinearSigma"]
