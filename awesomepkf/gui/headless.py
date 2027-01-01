"""Run a TOML config without launching the GUI.

The headless path runs the same :class:`FilterWorker` as the Single Run and
Smoother tabs, synchronously, in simulation mode (default N=1000, seed=42):
filter, then smoother when the config asks for it. It prints the metrics and exits.
"""

from __future__ import annotations

import sys
from pathlib import Path

from awesomepkf.gui.session import SessionConfig, load_config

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
    """Load the TOML config, run the filter (and its smoother), print metrics; return exit code."""
    try:
        cfg = load_config(config_path)
    except Exception as exc:
        print(f"error: cannot load {config_path}: {exc}", file=sys.stderr)
        return 1

    try:
        payload = _run(cfg, n_steps, seed)
    except Exception as exc:
        _print_warnings(getattr(exc, "library_warnings", {}))
        print(f"error: filter run failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    _print_warnings(payload["warnings"])
    _print_metrics(payload["spec"].acronym, payload["metrics"], cfg, n_steps, seed)
    if payload.get("smoother_used"):
        from awesomepkf.gui.smoother_mapping import SMOOTHER_MAP

        label = SMOOTHER_MAP[cfg.filter_name].smoother_acronym
        _print_metrics(label, payload["smoother_metrics"], cfg, n_steps, seed)
    if payload["smoother_error"]:
        print(f"error: smoother run failed: {payload['smoother_error']}", file=sys.stderr)
        return 2
    return 0


def _print_warnings(warnings: dict[str, str]) -> None:
    for text in warnings.values():
        print(f"warning: {text}", file=sys.stderr)


def _run(cfg: SessionConfig, n_steps: int, seed: int) -> dict:
    """Run the GUI's own worker on this thread; return its payload or raise its error."""
    from awesomepkf.gui.workers.filter_worker import FilterJob, FilterWorker

    job = FilterJob(
        filter_name=cfg.filter_name,
        model_name=cfg.model_name,
        mode="simulation",
        n_steps=n_steps,
        seed=seed,
        sigma_set=cfg.sigma_set,
        n_particles=cfg.n_particles,
        overrides=cfg.overrides,
        smoother=cfg.smoother,
        joseph=cfg.joseph,
    )
    return FilterWorker(job).execute()


def _print_metrics(label: str, metrics: dict, cfg: SessionConfig, n: int, seed: int) -> None:
    print(f"\n=== {label} on {cfg.model_name}  (N={n}, seed={seed}) ===")
    if cfg.overrides:
        print(f"    overrides: {cfg.overrides}")
    print()
    for key in ("mse_total", "mae_total", "nees_mean", "nis_mean"):
        v = metrics.get(key)
        s = f"{v:.4f}" if isinstance(v, (int, float)) else "—"
        print(f"    {key:12s} = {s}")
