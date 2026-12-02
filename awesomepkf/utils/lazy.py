"""Deferred imports of heavy optional-at-import-time modules (matplotlib, pandas, sympy, rich).

``plt = lazy_import("matplotlib.pyplot")`` returns a stand-in that imports the real module the first time one
of its attributes is used, so ``import awesomepkf`` stays fast and only the features actually used pay for
their dependencies.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from types import ModuleType
from typing import Any


class _LazyModule:
    __slots__ = ("_module", "_name", "_on_load")

    def __init__(self, name: str, on_load: Callable[[], None] | None = None) -> None:
        self._name = name
        self._module: ModuleType | None = None
        self._on_load = on_load

    def _load(self) -> ModuleType:
        if self._module is None:
            module = importlib.import_module(self._name)
            if self._on_load is not None:
                self._on_load()
            self._module = module
        return self._module

    def __getattr__(self, attr: str) -> Any:
        return getattr(self._load(), attr)

    def __repr__(self) -> str:
        state = "loaded" if self._module is not None else "not loaded yet"
        return f"<lazy module {self._name!r} ({state})>"


def lazy_import(name: str, on_load: Callable[[], None] | None = None) -> Any:
    """Module stand-in imported on first attribute access; ``on_load`` runs once, right after the import."""
    return _LazyModule(name, on_load)
