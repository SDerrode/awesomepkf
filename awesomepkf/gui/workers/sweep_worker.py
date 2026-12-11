"""Worker that sweeps a single scalar parameter across multiple filters.

Each ``(filter, parameter_value, seed)`` triple is run sequentially; the
collected metrics are emitted at the end. Cancellation is checked between
runs (cooperative).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from prg.base_classes.filter_runner import FilterRunner, RunOptions
from prg.gui.smoother_mapping import FILTER_SUPPORTS_SMOOTHER, make_smoother
from prg.utils.metrics import compute_errors
from PyQt6.QtCore import QObject, pyqtSignal

# Sweep parameters that are NOT applied as model overrides but as
# direct constructor knobs on the FilterRunner. ``n_particles`` is the
# only one for now (PF / PPF particle count).
_RUNNER_LEVEL_PARAMS: frozenset[str] = frozenset({"n_particles"})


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


@dataclass(frozen=True)
class SweepJob:
    """All inputs needed to execute a parametric sweep."""

    filters: tuple[str, ...]
    model_name: str
    sweep_param: str
    sweep_values: tuple[float, ...]
    n_seeds: int
    n_steps: int
    sigma_set: str | None = None
    n_particles: int | None = None
    overrides: dict[str, float] = field(default_factory=dict)
    smoother: bool = False
    joseph: bool = False


class SweepWorker(QObject):
    """Run a SweepJob and emit per-point progress + final results."""

    finished = pyqtSignal(object)        # emits SweepResult dict
    failed   = pyqtSignal(Exception)
    progress = pyqtSignal(int, int, str)  # (done, total, message)

    def __init__(self, job: SweepJob, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._job = job
        self._cancelled = False
        self._dim_x: int | None = None   # for the NEES reference line (E[NEES] = dim_x)

    def cancel(self) -> None:
        self._cancelled = True

    # ------------------------------------------------------------------
    # Slot
    # ------------------------------------------------------------------

    def run(self) -> None:
        try:
            # Always emit: the tab frees its thread on finished/failed.
            self.finished.emit(self._run_sweep())
        except Exception as exc:
            self.failed.emit(exc)

    def _run_sweep(self) -> dict[str, Any]:
        job = self._job
        total = len(job.filters) * len(job.sweep_values) * job.n_seeds
        done = 0

        # results[filter][value] = {"mse_mean": ..., "mse_std": ..., "nees_mean": ..., "nees_std": ...}
        results: dict[str, dict[float, dict[str, float]]] = {f: {} for f in job.filters}
        # First exception encountered per filter (for surfacing to the UI).
        errors: dict[str, str] = {}
        n_failed: dict[str, int] = dict.fromkeys(job.filters, 0)
        runs_per_filter = len(job.sweep_values) * job.n_seeds

        for value in job.sweep_values:
            # Model-level overrides exclude the runner-level params
            # (n_particles is set on the runner directly, not on the model).
            if job.sweep_param in _RUNNER_LEVEL_PARAMS:
                overrides = dict(job.overrides)
            else:
                overrides = {**job.overrides, job.sweep_param: float(value)}
            for filt in job.filters:
                mses, neeses = [], []
                mses_sm, neeses_sm = [], []
                for seed in range(job.n_seeds):
                    if self._cancelled:
                        return {"results": results, "errors": self._summary(errors, n_failed, runs_per_filter),
                                "cancelled": True, "dim_x": self._dim_x}
                    done += 1
                    self.progress.emit(
                        done, total,
                        f"filter={filt}  {job.sweep_param}={value:g}  seed={seed}",
                    )
                    try:
                        m = self._one_run(filt, value, seed, overrides)
                    except Exception as exc:
                        m = {"mse_total": np.nan, "nees_mean": np.nan,
                             "mse_smooth": np.nan, "nees_smooth": np.nan}
                        errors.setdefault(filt, _format_exception_chain(exc))
                        n_failed[filt] += 1
                    mses.append(m.get("mse_total", np.nan))
                    neeses.append(m.get("nees_mean", np.nan))
                    mses_sm.append(m.get("mse_smooth", np.nan))
                    neeses_sm.append(m.get("nees_smooth", np.nan))
                # All-NaN slices are valid (every run failed) — propagate NaN
                # without the noisy numpy warnings.
                with np.errstate(invalid="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    results[filt][float(value)] = {
                        "mse_mean":  float(np.nanmean(mses)),
                        "mse_std":   float(np.nanstd(mses)),
                        "nees_mean": float(np.nanmean(neeses)),
                        "nees_std":  float(np.nanstd(neeses)),
                        "mse_smooth_mean":  float(np.nanmean(mses_sm)),
                        "mse_smooth_std":   float(np.nanstd(mses_sm)),
                        "nees_smooth_mean": float(np.nanmean(neeses_sm)),
                        "nees_smooth_std":  float(np.nanstd(neeses_sm)),
                    }
        return {"results": results, "errors": self._summary(errors, n_failed, runs_per_filter),
                "cancelled": False, "job": job, "dim_x": self._dim_x}

    @staticmethod
    def _summary(errors: dict[str, str], n_failed: dict[str, int], total: int) -> dict[str, str]:
        """``{filter: "k of n runs failed. First: <error>"}`` for filters with failures."""
        return {f: f"{n_failed[f]} of {total} runs failed. First: {msg}" for f, msg in errors.items()}

    def _one_run(
        self, filter_name: str, value: float, seed: int, overrides: dict[str, float],
    ) -> dict[str, Any]:
        # When sweeping n_particles, override the runner-level argument
        # instead of pushing the value into the model's constructor kwargs.
        if self._job.sweep_param == "n_particles":
            n_particles = int(value)
        else:
            n_particles = self._job.n_particles

        opts = RunOptions(verbose=0, plot=False, save_history=False, base_dir=".")
        runner = FilterRunner(
            filter_name=filter_name,
            model_name=self._job.model_name,
            mode="simulation",
            N=self._job.n_steps,
            sKey=seed,
            sigmaSet=self._job.sigma_set,
            n_particles=n_particles,
            options=opts,
            model_kwargs=overrides,
        )

        runner.run()
        self._dim_x = runner.param.dim_x
        hist = runner.runner_instance.history._history
        x_true = [s["xkp1"] for s in hist if s.get("xkp1") is not None]
        x_hat  = [s["Xkp1_update"] for s in hist if s.get("Xkp1_update") is not None]
        P_list = [s["PXXkp1_update"] for s in hist if s.get("PXXkp1_update") is not None]
        if not x_true:
            return {
                "mse_total": np.nan, "nees_mean": np.nan,
                "mse_smooth": np.nan, "nees_smooth": np.nan,
            }
        filt_metrics = compute_errors(runner.runner_instance, x_true, x_hat, P_list)
        out: dict[str, Any] = {**filt_metrics}

        # Optional smoother pass (same trajectory).
        out["mse_smooth"]  = np.nan
        out["nees_smooth"] = np.nan
        if self._job.smoother and FILTER_SUPPORTS_SMOOTHER.get(filter_name, False):
            smoother = make_smoother(
                filter_name,
                param=runner.param,
                sKey=seed,
                verbose=0,
                sigma_set=self._job.sigma_set,
                n_particles=n_particles,
                joseph=self._job.joseph,
            )
            fwd_hist = runner.runner_instance.history._history

            def replay():
                for step in fwd_hist:
                    yield (int(step["k"]), step.get("xkp1"), step.get("ykp1"))

            for _ in smoother.process_smoother(N=None, data_generator=replay()):
                pass

            sm_hist = smoother.history._history
            x_smooth, P_smooth, x_true_sm = [], [], []
            for fwd_rec, sm_rec in zip(fwd_hist, sm_hist, strict=True):
                if (
                    fwd_rec.get("xkp1") is None
                    or sm_rec.get("Xkp1_smooth") is None
                ):
                    continue
                x_true_sm.append(fwd_rec["xkp1"])
                x_smooth.append(sm_rec["Xkp1_smooth"])
                P_smooth.append(sm_rec.get("PXXkp1_smooth"))
            if x_true_sm:
                sm_metrics = compute_errors(
                    runner.runner_instance, x_true_sm, x_smooth, P_smooth,
                )
                out["mse_smooth"]  = sm_metrics.get("mse_total", np.nan)
                out["nees_smooth"] = sm_metrics.get("nees_mean", np.nan)
        return out
