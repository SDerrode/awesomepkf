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
from PyQt6.QtCore import QObject, pyqtSignal

from awesomepkf.gui.workers.filter_worker import FilterJob, FilterWorker, _format_exception_chain

# Sweep parameters that are NOT applied as model overrides but as
# direct constructor knobs on the FilterRunner. ``n_particles`` is the
# only one for now (PF / PPF particle count).
_RUNNER_LEVEL_PARAMS: frozenset[str] = frozenset({"n_particles"})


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
        self._dim_x: int | None = None   # size of the scored state: E[NEES] of a consistent filter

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
        n_failed: dict[str, int] = {}
        warned: dict[str, dict[str, str]] = {}      # filter -> {kind of warning: first text}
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
                                "cancelled": True, "job": job, "dim_x": self._dim_x, "warnings": warned}
                    done += 1
                    self.progress.emit(
                        done, total,
                        f"filter={filt}  {job.sweep_param}={value:g}  seed={seed}",
                    )
                    try:
                        m = self._one_run(filt, value, seed, overrides)
                    except Exception as exc:
                        m = {"mse_total": np.nan, "nees_mean": np.nan,
                             "mse_smooth": np.nan, "nees_smooth": np.nan,
                             "warnings": getattr(exc, "library_warnings", {})}
                        errors.setdefault(filt, _format_exception_chain(exc))
                        n_failed[filt] = n_failed.get(filt, 0) + 1
                    if m.get("smoother_error"):
                        key = f"{filt} (smoother)"
                        errors.setdefault(key, m["smoother_error"])
                        n_failed[key] = n_failed.get(key, 0) + 1
                    for kind, text in m["warnings"].items():
                        warned.setdefault(filt, {}).setdefault(
                            kind, f"{text} [{job.sweep_param} = {value:g}]",
                        )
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
                "cancelled": False, "job": job, "dim_x": self._dim_x, "warnings": warned}

    @staticmethod
    def _summary(errors: dict[str, str], n_failed: dict[str, int], total: int) -> dict[str, str]:
        """``{filter: "k of n runs failed. First: <error>"}`` for filters with failures."""
        return {f: f"{n_failed[f]} of {total} runs failed. First: {msg}" for f, msg in errors.items()}

    def _one_run(
        self, filter_name: str, value: float, seed: int, overrides: dict[str, float],
    ) -> dict[str, Any]:
        # n_particles is a runner argument, not a model override.
        if self._job.sweep_param == "n_particles":
            n_particles = int(value)
        else:
            n_particles = self._job.n_particles

        payload = FilterWorker(FilterJob(
            filter_name=filter_name,
            model_name=self._job.model_name,
            mode="simulation",
            n_steps=self._job.n_steps,
            seed=seed,
            sigma_set=self._job.sigma_set,
            n_particles=n_particles,
            overrides=overrides,
            smoother=self._job.smoother,
            joseph=self._job.joseph,
        )).execute()
        param = payload["param"]
        # Augmented models are scored on x only, not on the copy of y in the state.
        self._dim_x = param.dim_x - param.dim_y if param.augmented else param.dim_x
        m = payload["metrics"]
        sm = payload.get("smoother_metrics") or {}

        def num(v: Any) -> float:
            return float(v) if isinstance(v, (int, float)) else np.nan

        return {
            "mse_total": num(m["mse_total"]), "nees_mean": num(m["nees_mean"]),
            "mse_smooth": num(sm.get("mse_total")), "nees_smooth": num(sm.get("nees_mean")),
            "smoother_error": payload["smoother_error"], "warnings": payload["warnings"],
        }
