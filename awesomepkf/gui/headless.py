"""Run a TOML config without launching the GUI.

The headless path mirrors what :class:`prg.gui.tabs.single_run.SingleRunTab`
does internally: build a :class:`FilterRunner` from the loaded
:class:`SessionConfig`, run it in simulation mode (default N=1000, seed=42),
print the metrics table, and exit.
"""

from __future__ import annotations

import sys
from pathlib import Path

from prg.gui.session import SessionConfig, load_config

# Sensible defaults — the config persists only the *model* (per spec),
# so the data-source has to come from elsewhere. For headless we pick
# simulation with paper-typical settings.
DEFAULT_N    = 1000
DEFAULT_SEED = 42


def run_headless(
    config_path: Path,
    n_steps: int = DEFAULT_N,
    seed: int = DEFAULT_SEED,
) -> int:
    """Load the TOML config, run the filter, print metrics; return exit code."""
    try:
        cfg = load_config(config_path)
    except Exception as exc:
        print(f"error: cannot load {config_path}: {exc}", file=sys.stderr)
        return 1

    try:
        metrics, label = _run(cfg, n_steps, seed)
    except Exception as exc:
        print(f"error: filter run failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    _print_metrics(label, metrics, cfg, n_steps, seed)
    return 0


def _run(cfg: SessionConfig, n_steps: int, seed: int) -> tuple[dict, str]:
    """Execute the filter and return ``(metrics, label)``."""
    from prg.base_classes.filter_runner import FilterRunner, RunOptions
    from prg.base_classes.filter_specs import FILTER_SPECS

    spec = FILTER_SPECS[cfg.filter_name]
    runner = FilterRunner(
        filter_name=cfg.filter_name,
        model_name=cfg.model_name,
        mode="simulation",
        N=n_steps,
        sKey=seed,
        sigmaSet=cfg.sigma_set,
        n_particles=cfg.n_particles,
        options=RunOptions(verbose=0, plot=False, save_history=False),
        model_kwargs=cfg.overrides,
    )

    runner.run()

    # Build metrics from the recorded history.
    from prg.utils.metrics import compute_errors

    hist = runner.runner_instance.history._history
    x_true = [s["xkp1"] for s in hist if s.get("xkp1") is not None]
    x_hat  = [s["Xkp1_update"] for s in hist if s.get("Xkp1_update") is not None]
    P_list = [s["PXXkp1_update"] for s in hist if s.get("PXXkp1_update") is not None]
    if not x_true:
        return ({"mse_total": None, "mae_total": None,
                 "nees_mean": None, "nis_mean": None}, spec.acronym)

    import numpy as np
    # NIS only when every step has an innovation (PF/PPF: placeholder at k=0 only).
    has_innov = all(s.get("ikp1") is not None and s.get("Skp1") is not None for s in hist)
    innov = [s["ikp1"].ravel() for s in hist] if has_innov else []
    S_lst = [s["Skp1"] for s in hist] if has_innov else []
    metrics = compute_errors(
        runner.runner_instance, x_true, x_hat, P_list,
        np.array(innov) if innov else None,
        S_lst or None,
    )
    return metrics, spec.acronym


def _print_metrics(label: str, metrics: dict, cfg: SessionConfig, n: int, seed: int) -> None:
    print(f"\n=== {label} on {cfg.model_name}  (N={n}, seed={seed}) ===")
    if cfg.overrides:
        print(f"    overrides: {cfg.overrides}")
    print()
    for key in ("mse_total", "mae_total", "nees_mean", "nis_mean"):
        v = metrics.get(key)
        s = f"{v:.4f}" if isinstance(v, (int, float)) else "—"
        print(f"    {key:12s} = {s}")
