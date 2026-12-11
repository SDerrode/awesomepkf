"""Worker that runs a single filter — and optionally its smoother — on a
background thread.

Pattern: ``QObject`` moved to a ``QThread`` (preferred over subclassing
``QThread``). The worker exposes signals for progress / completion / error
and a cooperative ``cancel()`` method (a flag checked between filter steps).

The actual filter execution reuses :class:`prg.base_classes.filter_runner.FilterRunner`
so we don't fork the well-tested filter pipeline. When ``FilterJob.smoother``
is True, the worker additionally instantiates the smoother class matching
the chosen filter (cf. :mod:`prg.gui.smoother_mapping`) and runs its
backward pass on the same trajectory (replayed from the forward filter's
recorded ``(k, xkp1, ykp1)`` history). The resulting ``Xkp1_smooth`` /
``PXXkp1_smooth`` series is then merged into the forward history dicts
before being emitted via the ``finished`` signal.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from prg.base_classes.filter_runner import FilterRunner, RunOptions
from prg.gui.smoother_mapping import FILTER_SUPPORTS_SMOOTHER, make_smoother
from PyQt6.QtCore import QObject, pyqtSignal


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
            self.progress.emit("Building filter…")
            runner = self._build_runner()
            if self._cancelled:
                self.finished.emit({"cancelled": True})
                return

            self.progress.emit("Running filter…")
            history = runner.run()

            if self._cancelled:
                self.progress.emit("Cancelled.")
                self.finished.emit({"cancelled": True})
                return

            self.progress.emit("Computing metrics…")
            metrics = self._compute_metrics(runner)

            payload: dict[str, Any] = {
                "history": history,
                "metrics": metrics,
                "param": runner.param,
                "spec": runner.spec,
                "smoother_used": False,
            }

            if self._job.smoother:
                if not FILTER_SUPPORTS_SMOOTHER.get(self._job.filter_name, False):
                    self.progress.emit(
                        f"No smoother registered for {self._job.filter_name!r} — skipping."
                    )
                else:
                    self.progress.emit("Running backward smoother…")
                    self._run_smoother(runner)
                    payload["smoother_used"] = True
                    self.progress.emit("Computing smoothed metrics…")
                    payload["smoother_metrics"] = self._compute_smoother_metrics(runner)

            self.finished.emit(payload)
        except Exception as exc:
            self.failed.emit(exc)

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

    def _compute_smoother_metrics(self, runner: FilterRunner) -> dict[str, Any]:
        """Same as :meth:`_compute_metrics` but reading ``Xkp1_smooth``
        / ``PXXkp1_smooth`` (smoothed estimates) instead of the filtered
        values. Innovation / S are not relevant on the smoothed pass."""
        from prg.utils.metrics import compute_errors

        hist = runner.runner_instance.history._history
        x_true, x_hat, P_list = [], [], []
        for step in hist:
            if step.get("xkp1") is None:
                continue
            if step.get("Xkp1_smooth") is None:
                continue
            x_true.append(step["xkp1"])
            x_hat.append(step["Xkp1_smooth"])
            P_list.append(step.get("PXXkp1_smooth"))

        if not x_true:
            return {"mse_total": None, "mae_total": None, "nees_mean": None, "nis_mean": None}

        # No innovation under the smoother — pass empty arrays so NIS comes back as None.
        return compute_errors(
            runner.runner_instance, x_true, x_hat, P_list, None, None,
        )

    def _compute_metrics(self, runner: FilterRunner) -> dict[str, Any]:
        """Pull MSE / MAE / NEES / NIS from the recorded history."""
        from prg.utils.metrics import compute_errors

        hist = runner.runner_instance.history._history
        # Same rule as the library: NIS only when every step has an innovation
        # (PF/PPF store a placeholder at k=0 only).
        has_innov = all(s.get("ikp1") is not None and s.get("Skp1") is not None for s in hist)
        x_true, x_hat, P_list, innov, S_list = [], [], [], [], []
        for step in hist:
            if step.get("xkp1") is not None:
                x_true.append(step["xkp1"])
            if step.get("Xkp1_update") is not None:
                x_hat.append(step["Xkp1_update"])
            if step.get("PXXkp1_update") is not None:
                P_list.append(step["PXXkp1_update"])
            if has_innov:
                innov.append(step["ikp1"].ravel())
                S_list.append(step["Skp1"])

        # Without ground truth we can't compute MSE / MAE / NEES.
        if not x_true:
            return {"mse_total": None, "mae_total": None, "nees_mean": None, "nis_mean": None}

        # innov / S_list may be empty for particle filters.
        import numpy as np
        innov_arr = np.array(innov) if innov else None
        S_arg = S_list if S_list else None
        return compute_errors(
            runner.runner_instance, x_true, x_hat, P_list, innov_arr, S_arg,
        )
