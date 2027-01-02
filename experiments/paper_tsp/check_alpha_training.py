#!/usr/bin/env python3
"""
Sigma-point spread alpha of the UPKF, compared WITHOUT the test period of Section 5.

Two comparisons on the training record of each data set:
  * fit and run on the whole training record;
  * fit on its first 75 %, run on its last 25 %.
The network, the noise covariance and the initial law follow the protocol of the paper scripts.

Usage: python experiments/paper_tsp/check_alpha_training.py [sp500] [enso]     (1 to 2 min)
Needs the data files written by run_paper_section5.py and run_paper_section5_enso.py.
"""
import contextlib
import io
import sys
import tempfile
from pathlib import Path

import numpy as np
import run_paper_section5 as sp500
import run_paper_section5_enso as enso

ALPHAS = (0.25, 0.5, 1.0)


def compare(m, label, fit, run):
    """MSE and mean NEES of the EPKF and of the UPKF for each alpha; `m` is the paper script."""
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        csv = Path(tmp) / "fit.csv"
        np.savetxt(csv, fit, delimiter=",", header="X0,Y0", comments="", fmt="%.17g")
        nn = m.NNModel(csv_path=csv, dim_x=1, dim_y=1, hidden_sizes=m.NN_HIDDEN,
                       epochs=m.NN_EPOCHS, lr=m.NN_LR, seed=m.NN_SEED, verbose=0)
    for alpha in (None, *ALPHAS):
        p = nn.get_params().copy()
        p["mz0"], p["Pz0"] = fit.mean(axis=0).reshape(2, 1), 5 * nn.mQ
        if alpha is not None:
            p["alpha"] = alpha
        param = m.ParamNonLinear(0, p.pop("dim_x"), p.pop("dim_y"), **p)
        filt = (m.NonLinear_EPKF(param=param, sKey=m.SKEY, verbose=0) if alpha is None else
                m.NonLinear_UPKF(param=param, sigmaSet=m.SIGMA_SET, sKey=m.SKEY, verbose=0))
        err = m.compute_errors(filt, *m._run_real_filter(filt, [tuple(map(float, r)) for r in run]))
        name = "EPKF" if alpha is None else f"UPKF alpha={alpha:g}"
        print(f"  {label:28s} {name:16s} MSE {err['mse_total']:.4f}   NEES {err['nees_mean']:.4f}", flush=True)


def main(names):
    for name in names:
        m = {"sp500": sp500, "enso": enso}[name]
        train = np.loadtxt(m.TRAIN_CSV, delimiter=",", skiprows=1)
        cut = int(0.75 * len(train))
        print(f"{name}: {len(train)} training samples")
        compare(m, "fit and run on training", train, train)
        compare(m, "fit first 75 %, run last 25 %", train[:cut], train[cut:])


if __name__ == "__main__":
    main(sys.argv[1:] or ["sp500", "enso"])
