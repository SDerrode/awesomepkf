"""HistoryTracker core — record / persist / inspect the recorded history.

The plotting and metrics methods live in two mixins:
- :class:`awesomepkf.classes.history_tracker._plot_mixin._PlotMixin`
- :class:`awesomepkf.classes.history_tracker._metrics_mixin._MetricsMixin`
"""

from __future__ import annotations

import pickle
from collections.abc import Iterator
from dataclasses import fields, is_dataclass
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from awesomepkf.classes.history_tracker._metrics_mixin import _MetricsMixin
from awesomepkf.classes.history_tracker._plot_mixin import _PlotMixin
from awesomepkf.utils.exceptions import ParamError
from awesomepkf.utils.lazy import lazy_import

pd = lazy_import("pandas")

__all__ = ["HistoryTracker"]


@cache
def _field_names(cls: type) -> tuple[str, ...]:
    """Field names of a step class (one look-up per class, not per step)."""
    return tuple(f.name for f in fields(cls))


def _pack(history: list[dict[str, Any]]) -> Any:
    """Stack each column of same-shape arrays into one array (one pickled object per column, not per step)."""
    keys = list(history[0]) if history else []
    if not keys or any(list(rec) != keys for rec in history):
        return history
    cols = {}
    for k in keys:
        vals = [rec[k] for rec in history]
        v0 = vals[0]
        # 0-d arrays stay as they are: iterating over a stack would return numpy scalars
        same = isinstance(v0, np.ndarray) and v0.ndim > 0 and all(
            isinstance(v, np.ndarray) and v.shape == v0.shape and v.dtype == v0.dtype for v in vals
        )
        cols[k] = np.stack(vals) if same else vals
    return {"__columns__": cols}


def _unpack(data: Any) -> Any:
    """Inverse of :func:`_pack`; a plain list (files written before the columnar format) is returned as is."""
    if isinstance(data, dict) and "__columns__" in data:
        cols = {k: (list(v) if isinstance(v, np.ndarray) else v) for k, v in data["__columns__"].items()}
        return [dict(zip(cols, row, strict=True)) for row in zip(*cols.values(), strict=True)]
    return data


class HistoryTracker(_PlotMixin, _MetricsMixin):
    """
    Records and visualises the evolution of quantities over iterations.

    This class is useful for tracking variables in simulations, filters
    (Kalman, particle, etc.) or any iterative algorithm. It allows:

    - Recording quantities at each iteration via `record()`.
    - Converting the history to a pandas DataFrame for analysis.
    - Computing and displaying errors via `compute_errors()`.
    - Plotting variables with covariances and ±2σ envelopes via `plot()`.
    - Saving/reloading the history via pickle.

    Attributes
    ----------
    _history : list[dict[str, Any]]
        List of records made via `record()`.
    verbose : int
        Verbosity level:
        0 = warnings only
        1 = main information
        2 = detailed debug
    """

    def __init__(self, verbose: int = 0):
        """
        Initialises an empty HistoryTracker.

        Parameters
        ----------
        verbose : int, optional
            Verbosity level (0, 1, 2). Default 0.

        Raises
        ------
        ParamError
            If ``verbose`` does not belong to ``{0, 1, 2}``.
        """
        if verbose not in (0, 1, 2):
            raise ParamError("verbose must be 0, 1 or 2.")
        self._history: list[dict[str, Any]] = []
        self.verbose = verbose

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def record(self, *args, **kwargs) -> None:
        """
        Records the current state.

        - If a dataclass (PKFStep) is passed, it is converted to a dict.
        - Otherwise, **kwargs are accepted as before.

        Raises
        ------
        TypeError
            If the keys of ``kwargs`` are not all strings.
        """
        if len(args) == 1 and is_dataclass(args[0]):
            # Shallow: every filter copies its arrays when it builds the step, and
            # no record is edited in place (smoothers reassign), so a deep copy
            # (``asdict``) only duplicated fresh arrays.
            step = args[0]
            self._history.append({name: getattr(step, name) for name in _field_names(type(step))})
        else:
            if not all(isinstance(k, str) for k in kwargs):
                raise TypeError("All keys must be strings.")
            self._history.append(kwargs.copy())

    def as_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self._history)

    def last(self) -> dict[str, Any] | None:
        return self._history[-1] if self._history else None

    def clear(self) -> None:
        self._history.clear()

    # ------------------------------------------------------------------
    # Indexed read / update access (public)
    # ------------------------------------------------------------------

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """
        Return the record at index ``idx`` (negative indices supported).

        The returned object is the live dict; callers that need a snapshot
        must call ``.copy()`` explicitly. Use :meth:`update_record` for
        in-place additions/overwrites that document intent.

        Raises
        ------
        IndexError
            If ``idx`` is out of range.
        TypeError
            If ``idx`` is not an integer.
        """
        if not isinstance(idx, int):
            raise TypeError(
                f"HistoryTracker indices must be integers, got "
                f"{type(idx).__name__}."
            )
        return self._history[idx]

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Iterate over records in chronological insertion order."""
        return iter(self._history)

    def update_record(self, idx: int, **fields: Any) -> None:
        """
        Add or overwrite fields on the record at index ``idx`` in place.

        Intended for two-pass algorithms (e.g. RTS smoothers) that augment
        each forward-filter record with derived quantities. Field keys must
        be strings; values are stored as-is (no copy — callers should pass
        copies if mutation downstream is a concern).

        Raises
        ------
        IndexError
            If ``idx`` is out of range.
        TypeError
            If any key is not a string.
        """
        if not all(isinstance(k, str) for k in fields):
            raise TypeError("All field names must be strings.")
        self._history[idx].update(fields)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_pickle(self, path: str) -> None:
        p = Path(path)
        if p.parent != Path():
            p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("wb") as f:
            pickle.dump(_pack(self._history), f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load_pickle(cls, path: str) -> HistoryTracker:
        """
        Reloads a HistoryTracker from a pickle file.

        .. warning::
           Uses ``pickle.load``, which executes arbitrary code on
           deserialisation. Only call this on files you produced
           yourself via ``save_pickle()``. Do not load history files
           from untrusted sources.

        Parameters
        ----------
        path : str
            Path to the pickle file.

        Returns
        -------
        HistoryTracker
            A HistoryTracker object containing the reloaded history.

        Raises
        ------
        FileNotFoundError
            If the file does not exist. — stdlib, intentional.
        TypeError
            If the file content is not a list. — stdlib, intentional.
        """
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"File not found: {path}")
        # pickle is intentional — caller responsibility (see docstring warning).
        with p.open("rb") as f:
            data = _unpack(pickle.load(f))
        if not isinstance(data, list):
            raise TypeError("The file does not contain a list of records.")
        tracker = cls()
        tracker._history = data

        return tracker

    # ------------------------------------------------------------------
    # Dunder
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._history)

    def __repr__(self) -> str:
        return f"<HistoryTracker n_records={len(self)} - address: {hex(id(self))}>"
