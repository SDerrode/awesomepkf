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

        Shared by :meth:`run`, the sweep worker and the headless runner.
        """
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
            "smoother_used": False,
        }

        if self._job.smoother:
            if self._job.filter_name not in SMOOTHER_MAP:
                self.progress.emit(
                    f"No smoother registered for {self._job.filter_name!r} — skipping."
                )
            else:
                self.progress.emit("Running backward smoother…")
                self._run_smoother(runner)
                payload["smoother_used"] = True
                self.progress.emit("Computing smoothed metrics…")
                payload["smoother_metrics"] = _metrics(
                    runner, hist, "Xkp1_smooth", "PXXkp1_smooth", innovations=False,
                )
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
