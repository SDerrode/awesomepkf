"""The deprecated ``prg`` import package is an alias of ``awesomepkf`` (renamed in 2.18.0)."""

import importlib
import sys

import pytest


def test_prg_alias_returns_the_same_modules():
    with pytest.warns(DeprecationWarning, match="awesomepkf"):
        sys.modules.pop("prg", None)
        prg = importlib.import_module("prg")
    import awesomepkf
    import awesomepkf.classes.linear_pks as real

    alias = importlib.import_module("prg.classes.linear_pks")
    assert prg is awesomepkf
    assert alias is real
    assert alias.Linear_PKS_RTS is real.Linear_PKS_RTS
