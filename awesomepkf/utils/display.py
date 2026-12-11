"""Pretty display helpers for dicts and dataclasses (rich if installed, plain text otherwise)."""

from __future__ import annotations

import math
import sys as _sys
from dataclasses import asdict, is_dataclass
from typing import Any

import numpy as np

__all__ = ["rich_show_fields"]  # `console` stays importable (lazy, see __getattr__)

# FIX: force_terminal=True removed — avoids spurious ANSI sequences in file/pipe logs
_console = None


def _get_console():
    """The shared rich console, created on first use (rich is imported lazily)."""
    global _console
    if _console is None:
        try:
            from rich.console import Console
        except ImportError:  # rich is optional: plain print
            return _PlainConsole()
        _console = Console(color_system="truecolor" if _sys.stdout.isatty() else None)
    return _console


class _PlainConsole:
    """Stand-in for ``rich.console.Console`` when rich is not installed."""

    @staticmethod
    def print(*objects, **_kwargs) -> None:
        print(*objects)


def __getattr__(name: str):
    # ``from awesomepkf.utils.display import console`` keeps working (module-level lazy attribute, PEP 562)
    if name == "console":
        return _get_console()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def rich_show_fields(
    d: dict | Any,
    fields: list[str] | None = None,
    title: str = "Data selection",
    decimals: int = 4,
    max_items: int = 10,
) -> None:
    """
    Display a dictionary or dataclass in a readable Rich table.

    Floats are rounded to ``decimals`` digits. NumPy booleans are cast to
    Python bools. Arrays longer than ``max_items`` are truncated. Nested
    dicts and lists are supported.

    Parameters
    ----------
    d : dict or dataclass
        Data to display. Dataclasses are converted via ``asdict``.
    fields : list of str, optional
        Subset of keys to display. If ``None``, all keys are shown.
    title : str, optional
        Title of the Rich table (default ``"Data selection"``).
    decimals : int, optional
        Number of decimal places for float formatting (default ``4``).
    max_items : int, optional
        Maximum number of items shown for arrays and lists (default ``10``).
    """
    data: dict[str, Any]
    if is_dataclass(d):
        data = asdict(d)
    else:
        data = d

    if fields is None:
        fields = list(data.keys())

    try:
        from rich.table import Table
        from rich.text import Text
    except ImportError:  # rich is optional: plain "key: value" lines
        Table = None

    table = Table(title=title) if Table is not None else None
    if table is not None:
        table.add_column("Field", no_wrap=True)
        table.add_column("Value", justify="left")

    def format_value(obj: Any) -> str:
        """Recursive formatter for scientific display."""
        if isinstance(obj, np.generic):
            obj = obj.item()
        if isinstance(obj, (np.bool_, bool)):
            return str(bool(obj))
        if isinstance(obj, float):
            if math.isinf(obj) or math.isnan(obj):
                return str(obj)
            return f"{obj:.{decimals}f}"
        if isinstance(obj, np.ndarray):
            return format_value(obj.tolist())
        if isinstance(obj, (list, tuple)):
            if len(obj) > max_items:
                displayed = [format_value(v) for v in obj[:max_items]]
                return "[" + ", ".join(displayed) + ", ...]"
            return "[" + ", ".join(format_value(v) for v in obj) + "]"
        if isinstance(obj, dict):
            items = [f"{k}: {format_value(v)}" for k, v in obj.items()]
            return "{ " + ", ".join(items) + " }"
        return str(obj)

    if table is None:
        print(title)
        for key in fields:
            if key in data:
                print(f"  {key}: {format_value(data[key])}")
        return

    for key in fields:
        if key in data:
            table.add_row(
                Text(key, style="cyan"),
                Text(format_value(data[key]), style="magenta"),
            )

    _get_console().print(table)
