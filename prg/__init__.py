"""Deprecated alias of :mod:`awesomepkf`.

The import package of awesomepkf was renamed from ``prg`` to ``awesomepkf`` in 2.18.0: the generic name ``prg``
clashed with other libraries. ``import prg`` and ``import prg.<module>`` keep working and return the very same
module objects as ``awesomepkf`` / ``awesomepkf.<module>`` (same classes, so ``isinstance`` checks and
monkeypatching behave as before), with a :class:`DeprecationWarning`. This alias will be removed in 3.0.
"""

import importlib
import importlib.abc
import importlib.util
import sys
import warnings

warnings.warn(
    "The 'prg' package is deprecated: awesomepkf is now imported as 'awesomepkf' "
    "(e.g. 'from awesomepkf import Linear_PKF'). The 'prg' alias will be removed in 3.0.",
    DeprecationWarning,
    stacklevel=2,
)

import awesomepkf as _awesomepkf


class _AliasFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Resolve ``prg.<x>`` to the already-imported (or freshly imported) ``awesomepkf.<x>`` module."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith("prg."):
            return importlib.util.spec_from_loader(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        return importlib.import_module("awesomepkf" + spec.name[len("prg"):])

    def exec_module(self, module):  # the target module is already executed
        pass


if not any(isinstance(f, _AliasFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _AliasFinder())

sys.modules["prg"] = _awesomepkf
