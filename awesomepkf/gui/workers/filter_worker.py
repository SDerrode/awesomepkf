"""Worker that runs a single filter — and optionally its smoother — on a
background thread.

Pattern: ``QObject`` moved to a ``QThread`` (preferred over subclassing
``QThread``). The worker exposes signals for progress / completion / error
and a cooperative ``cancel()`` method (a flag checked between filter steps).

The actual filter execution reuses :class:`awesomepkf.base_classes.filter_runner.FilterRunner`
so we don't fork the well-tested filter pipeline. When ``FilterJob.smoother``
is True, the worker additionally instantiates the smoother class matching
the chosen filter (cf. :mod:`awesomepkf.gui.smoother_mapping`) and runs its
backward pass on the same trajectory (replayed from the forward filter's
recorded ``(k, xkp1, ykp1)`` history). The resulting ``Xkp1_smooth`` /
``PXXkp1_smooth`` series is then merged into the forward history dicts
before being emitted via the ``finished`` signal.
"""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PyQt6.QtCore import QObject, pyqtSignal

from awesomepkf.base_classes.filter_runner import FilterRunner, RunOptions
from awesomepkf.gui.smoother_mapping import SMOOTHER_MAP, make_smoother
from awesomepkf.utils.metrics import compute_errors


@dataclass(frozen=True)
class FilterJob:
    """All inputs needed to execute one filter (+ optional smoother) run."""

    filter_name: str
    model_name: str
    mode: str                                  # "simulation" or "from_file"
    n_steps: int | None = None
    seed: int | None = None
    sigma_set: str | None = None
    n_particles: int | None = None
    data_path: Path | None = None
    overrides: dict[str, float] | None = None  # model scalars, set before the param is built
    smoother: bool = False                     # also run the matching smoother
    joseph: bool = False                       # Joseph form (Kalman family only)


class _WarningCollector(logging.Handler):
    """Keep the warnings that the library logs on the current thread, grouped by kind."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        # format string -> distinct texts without the class name: the smoother repeats the
        # forward pass, hence its warnings
        self._seen: dict[str, dict[str, str]] = {}
        self._thread_id = threading.get_ident()   # another tab can run at the same time

    def emit(self, record: logging.LogRecord) -> None:
        if record.thread == self._thread_id:
            text = record.getMessage()
            key = re.sub(r"^(Non)?Linear_\w+", "", text)
            self._seen.setdefault(str(record.msg), {}).setdefault(key, text)

    def messages(self) -> dict[str, str]:
        """``{kind: first text of this kind, and how many others}``."""
        out = {}
        for kind, texts in self._seen.items():
            first, *others = texts.values()
            out[kind] = f"{first} (and {len(others)} more like this)" if others else first
        return out


def _format_exception_chain(exc: BaseException) -> str:
    """Render an exception together with its ``raise ... from ...`` chain.

    The error popup in the Sensitivity / Comparison tabs shows only the
    outermost wrapper otherwise, which often hides the actual cause
    (e.g. a TypeError or NumericalError several frames deeper).
    """
    parts: list[str] = []
    cur: BaseException | None = exc
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        parts.append(f"{type(cur).__name__}: {cur}")
        cur = cur.__cause__ or cur.__context__
    return "  ←  ".join(parts)


def failure_text(exc: Exception) -> str:
    """The error of a failed run, with the warnings logged before it: they often explain it."""
    notes = [f"⚠ {text}" for text in getattr(exc, "library_warnings", {}).values()]
    return "\n".join([f"{type(exc).__name__}: {exc}", *notes])


class FilterWorker(QObject):
    """Run one :class:`FilterJob` and emit signals on the main thread."""

    finished = pyqtSignal(object)        # {"history": [...], "metrics": {...}}, or {"cancelled": True}
    failed   = pyqtSignal(Exception)
    progress = pyqtSignal(str)           # short status messages

    def __init__(self, job: FilterJob, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._job = job
        self._cancelled = False

    # ------------------------------------------------------------------
    # External control
    # ------------------------------------------------------------------

    def cancel(self) -> None:
        """Cooperative cancel — the running filter will not be killed mid-step,
        but the post-run plotting / saving will be skipped."""
        self._cancelled = True

    # ------------------------------------------------------------------
    # Slot to be invoked once the worker is on its target thread
    # ------------------------------------------------------------------

    def run(self) -> None:
        try:
            self.finished.emit(self.execute())
        except Exception as exc:
            self.failed.emit(exc)

    def execute(self) -> dict[str, Any]:
        """Run the job on the calling thread; return the payload, raise on error.

        Shared by :meth:`run`, the sweep worker and the headless runner. The payload holds
        the library's ``warnings`` (``{kind: text}``), and ``smoother_error`` (text or ``None``): a smoother that
        fails does not take the filter's result with it.
        """
        collector = _WarningCollector()
        library_logger = logging.getLogger("awesomepkf")
        library_logger.addHandler(collector)
        try:
            payload = self._execute()
        except Exception as exc:
            exc.library_warnings = collector.messages()
            raise
        finally:
            library_logger.removeHandler(collector)
        if not payload.get("cancelled"):
            payload["warnings"] = collector.messages()
        return payload

    def _execute(self) -> dict[str, Any]:
        self.progress.emit("Building filter…")
        runner = self._build_runner()
        if self._cancelled:
            return {"cancelled": True}

        self.progress.emit("Running filter…")
        history = runner.run()
        if self._cancelled:
            self.progress.emit("Cancelled.")
            return {"cancelled": True}

        self.progress.emit("Computing metrics…")
        hist = runner.runner_instance.history._history
        payload: dict[str, Any] = {
            "history": history,
            "metrics": _metrics(runner, hist, "Xkp1_update", "PXXkp1_update", innovations=True),
            "param": runner.param,
            "spec": runner.spec,
            "job": self._job,
            "smoother_used": False,
            "smoother_error": None,
        }

        if self._job.smoother:
            if self._job.filter_name not in SMOOTHER_MAP:
                logging.getLogger(__name__).warning(
                    "%s has no smoother: only the filter was run.", runner.spec.acronym,
                )
            else:
                self.progress.emit("Running backward smoother…")
                try:
                    self._run_smoother(runner)
                    self.progress.emit("Computing smoothed metrics…")
                    payload["smoother_metrics"] = _metrics(
                        runner, hist, "Xkp1_smooth", "PXXkp1_smooth", innovations=False,
                    )
                    payload["smoother_used"] = True
                except Exception as exc:
                    payload["smoother_error"] = _format_exception_chain(exc)
        if self._cancelled:
            return {"cancelled": True}
        return payload

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _build_runner(self) -> FilterRunner:
        opts = RunOptions(verbose=0, plot=False, save_history=False, base_dir=".")
        return FilterRunner(
            filter_name=self._job.filter_name,
            model_name=self._job.model_name,
            mode=self._job.mode,
            N=self._job.n_steps,
            sKey=self._job.seed,
            data_filename=str(self._job.data_path) if self._job.data_path else None,
            sigmaSet=self._job.sigma_set,
            n_particles=self._job.n_particles,
            options=opts,
            model_kwargs=self._job.overrides,
        )

    def _run_smoother(self, runner: FilterRunner) -> None:
        """Instantiate the smoother matching the job's filter and replay
        the forward trajectory through it. The resulting ``Xkp1_smooth``
        / ``PXXkp1_smooth`` / ``Gk_smooth`` (or ``w_smooth`` for PPS)
        fields are merged into the existing forward-pass history dicts
        so the SingleRunTab can plot them in the same record stream."""
        smoother = make_smoother(
            self._job.filter_name,
            param=runner.param,
            sKey=self._job.seed,
            verbose=0,
            sigma_set=self._job.sigma_set,
            n_particles=self._job.n_particles,
            joseph=self._job.joseph,
        )
        # Replay the EXACT trajectory the forward filter saw, so the
        # smoother re-runs forward+backward on identical data.
        fwd_history = runner.runner_instance.history._history

        def replay():
            for step in fwd_history:
                yield (
                    int(step["k"]),
                    step.get("xkp1"),
                    step.get("ykp1"),
                )

        # Drain the smoother — populates its OWN ``history`` with the
        # forward filter outputs PLUS the smoother fields.
        for _ in smoother.process_smoother(N=None, data_generator=replay()):
            pass

        # Merge the smoother fields into the FilterRunner's history dicts
        # so downstream consumers (the GUI plot / metrics) can pick them
        # up alongside Xkp1_update / PXXkp1_update.
        smoother_hist = smoother.history._history
        smoother_fields = ("Xkp1_smooth", "PXXkp1_smooth", "Gk_smooth", "w_smooth")
        for fwd_rec, sm_rec in zip(fwd_history, smoother_hist, strict=True):
            for field in smoother_fields:
                if field in sm_rec:
                    fwd_rec[field] = sm_rec[field]


def _metrics(
    runner: FilterRunner, hist: list[dict], x_key: str, P_key: str, *, innovations: bool,
) -> dict[str, Any]:
    """MSE / MAE / NEES (and NIS when ``innovations``) of ``x_key`` against the true state."""
    rows = [s for s in hist if s.get("xkp1") is not None and s.get(x_key) is not None]
    # Without ground truth we can't compute MSE / MAE / NEES.
    if not rows:
        return {"mse_total": None, "mae_total": None, "nees_mean": None, "nis_mean": None}
    # Same rule as the library: NIS only when every step has an innovation
    # (PF/PPF store a placeholder at k=0 only).
    innov = S_list = None
    if innovations and all(s.get("ikp1") is not None and s.get("Skp1") is not None for s in hist):
        innov = np.array([s["ikp1"].ravel() for s in rows])
        S_list = [s["Skp1"] for s in rows]
    return compute_errors(
        runner.runner_instance,
        [s["xkp1"] for s in rows], [s[x_key] for s in rows], [s.get(P_key) for s in rows],
        innov, S_list,
    )
