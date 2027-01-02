"""
Reproduce the experiments of Appendix E (complementary pairwise models) of the paper
"Non-linear Gaussian pairwise Kalman filters".

For each of model_x2_y1_pairwise and model_x2_y2_pairwise:
  - Table (seed 42): MSE / MAE / NEES / NIS for EPKF, UPKF, PPF on one shared trajectory
  - Multi-seed sweep (seeds 0..29): MSE mean ± standard deviation for EPKF, UPKF, PPF
  - Figure: one panel per state component, truth and the three estimates

Generates:
  - papier_NonLinearPKF/figures/appendix_e_x2y1_state.png
  - papier_NonLinearPKF/figures/appendix_e_x2y2_state.png

Usage (from the repository root):
    python experiments/paper_tsp/run_paper_appendix_e.py            # tables, sweeps and figures
    python experiments/paper_tsp/run_paper_appendix_e.py --no-sweep # seed-42 tables and figures only
"""

import argparse
import time
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt

# ── Paths ──────────────────────────────────────────────────────────────────────
REPO_ROOT   = Path(__file__).resolve().parents[2]
FIGURES_DIR = REPO_ROOT / "papier_NonLinearPKF" / "figures"

# ── Experiment parameters (same protocol as Section 4) ─────────────────────────
N           = 1000   # number of time steps
SKEY        = 42     # seed of the tables and figures
N_SEEDS     = 30     # multi-seed sweep: seeds 0 .. N_SEEDS-1
N_PARTICLES = 500    # PPF particle count
SIGMA_SET   = "wan2000"
ALPHA       = 1.0   # sigma-point weights all >= 0 (the library default is 0.25)
DPI         = 150

MODELS = [
    ("model_x2_y1_pairwise", "appendix_e_x2y1_state.png"),
    ("model_x2_y2_pairwise", "appendix_e_x2y2_state.png"),
]

from awesomepkf.classes.nonlinear_epkf import NonLinear_EPKF
from awesomepkf.classes.nonlinear_ppf import NonLinear_PPF
from awesomepkf.classes.nonlinear_upkf import NonLinear_UPKF
from awesomepkf.classes.param_nonlinear import ParamNonLinear
from awesomepkf.models.nonlinear import ModelFactoryNonLinear
from awesomepkf.utils.metrics import compute_errors


def _build_param(model_name: str) -> ParamNonLinear:
    model = ModelFactoryNonLinear.create(model_name, alpha=ALPHA)
    return ParamNonLinear.from_model(model)


def _run(filt, data=None, with_nis=True):
    """Run a filter for N steps (on `data` if given); return its metrics and elapsed time."""
    xt, xh, pp, ii, ss = [], [], [], [], []
    gen = filt.process_filter(N=N) if data is None else filt.process_filter(N=N, data_generator=iter(data))
    t0 = time.perf_counter()
    for _k, xt_k, _yk, _xp, xu in gen:
        step = filt.history.last()
        if xt_k is not None:
            xt.append(xt_k)
        xh.append(xu)
        pp.append(step["PXXkp1_update"])
        if with_nis and step.get("ikp1") is not None:
            ii.append(step["ikp1"].ravel())
        if with_nis and step.get("Skp1") is not None:
            ss.append(step["Skp1"])
    elapsed = time.perf_counter() - t0
    i_arr = np.array(ii) if ii else None
    err = compute_errors(filt, xt, xh, pp, i_arr, ss if ss else None)
    return err, elapsed


def run_seed(param, seed):
    """EPKF simulates the trajectory; UPKF and PPF filter the same one (no NIS for the PPF)."""
    epkf = NonLinear_EPKF(param=param, sKey=seed, verbose=0)
    err_e, t_e = _run(epkf)
    data = [(s["k"], s["xkp1"], s["ykp1"]) for s in epkf.history._history]
    upkf = NonLinear_UPKF(param=param, sigmaSet=SIGMA_SET, sKey=seed, verbose=0)
    err_u, t_u = _run(upkf, data)
    ppf = NonLinear_PPF(param=param, n_particles=N_PARTICLES, sKey=seed, verbose=0)
    err_p, t_p = _run(ppf, data, with_nis=False)
    return (epkf, upkf, ppf), (err_e, err_u, err_p), (t_e, t_u, t_p)


def _fmt(v):
    return f"{v:.4f}" if isinstance(v, (float, np.floating)) else "---"


def print_table(name, errs, times):
    print(f"\n  Table — {name} (seed {SKEY}, N = {N})")
    print(f"  {'':12s}  {'EPKF':>8}  {'UPKF':>8}  {'PPF':>8}")
    for key, label in [("mse_total", "MSE"), ("mae_total", "MAE"), ("nees_mean", "NEES mean"), ("nis_mean", "NIS mean")]:
        print(f"  {label:12s}  " + "  ".join(f"{_fmt(e.get(key)):>8}" for e in errs))
    print("  CPU time per step : " + ", ".join(
        f"{lab} {t / N * 1e3:.3f} ms" for lab, t in zip(("EPKF", "UPKF", "PPF"), times, strict=True)))
    print("\n  LaTeX:")
    for key, label in [("mse_total", "MSE"), ("mae_total", "MAE"), ("nees_mean", "NEES mean"), ("nis_mean", "NIS mean")]:
        print(f"  \\textbf{{{label}}} & " + " & ".join(_fmt(e.get(key)) for e in errs) + " \\\\")


def sweep(name, param):
    print(f"\n  Multi-seed sweep — {name} (seeds 0..{N_SEEDS - 1}, N = {N})")
    res = {lab: {"mse": [], "nees": [], "nis": []} for lab in ("EPKF", "UPKF", "PPF")}
    for seed in range(N_SEEDS):
        try:
            _, errs, _ = run_seed(param, seed)
        except Exception as exc:  # a failed seed is reported, not hidden
            print(f"    seed {seed}: FAILED ({exc})")
            continue
        for lab, e in zip(res, errs, strict=True):
            res[lab]["mse"].append(e["mse_total"])
            res[lab]["nees"].append(e.get("nees_mean"))
            res[lab]["nis"].append(e.get("nis_mean"))

    def _stat(lst):
        a = np.array([v for v in lst if isinstance(v, (int, float)) and np.isfinite(v)], dtype=float)
        return (a.mean(), a.std(), a.size) if a.size else (np.nan, np.nan, 0)

    for lab, r in res.items():
        m, s, n = _stat(r["mse"])
        line = f"    {lab:5s} MSE {m:.4f} ± {s:.4f} ({n} seeds)"
        for key in ("nees", "nis"):
            km, ks, kn = _stat(r[key])
            if kn:
                line += f"   {key.upper()} {km:.4f} ± {ks:.4f}"
        print(line)


def plot_states(name, filters, out_path):
    """Same layout as the published figure: one panel per state component, legend in the first one."""
    truth = np.array([np.ravel(s["xkp1"]) for s in filters[0].history._history])
    est = [np.array([np.ravel(s["Xkp1_update"]) for s in f.history._history]) for f in filters]
    dim_x = truth.shape[1]
    fig, axes = plt.subplots(dim_x, 1, figsize=(8, 2.4 * dim_x), sharex=True)
    styles = (("EPKF", "tab:blue", "--"), ("UPKF", "tab:orange", ":"), ("PPF", "tab:green", "-"))
    for j, ax in enumerate(np.atleast_1d(axes)):
        ax.plot(truth[:, j], color="black", linewidth=0.9, label="x true")
        for e, (lab, col, ls) in zip(est, styles, strict=True):
            ax.plot(e[:, j], color=col, linestyle=ls, linewidth=0.8, label=f"x̂ {lab}")
        ax.set_ylabel(f"x[{j}]")
        ax.tick_params(labelsize=6)
    axes[0].set_title(name, fontsize=7)
    axes[0].legend(fontsize=8, loc="best")
    axes[-1].set_xlabel("Time step")
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {Path(out_path).relative_to(REPO_ROOT)}")


def main():
    ap = argparse.ArgumentParser(description="Reproduce the experiments of Appendix E of the TSP paper.")
    ap.add_argument("--no-sweep", action="store_true", help="skip the 30-seed sweeps")
    args = ap.parse_args()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for name, fig_name in MODELS:
        print("\n" + "=" * 65 + f"\n  Appendix E — {name}\n" + "=" * 65)
        param = _build_param(name)
        filters, errs, times = run_seed(param, SKEY)
        print_table(name, errs, times)
        plot_states(name, filters, FIGURES_DIR / fig_name)
        if not args.no_sweep:
            sweep(name, param)
    print("\nDone.")


if __name__ == "__main__":
    main()
