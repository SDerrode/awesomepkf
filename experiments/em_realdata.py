#!/usr/bin/env python3
"""
Détection et apprentissage de la rétroaction sur DONNÉES RÉELLES (rapport §3.6).

Route "beta" (couple entièrement observé) : sur une série bivariée réelle (X,Y) où
les DEUX composantes sont observées, on ajuste le VAR(1) pairwise
    Z_{n+1} = A Z_n + w,  w ~ N(0, S),  Z=(X,Y),  A=[[Axx,Axy],[Ayx,Ayy]],
et on teste H0: Axy = 0 (Y ne pilote pas X au lag 1), avec S LIBRE dans les deux
modèles — de sorte que la corrélation de bruit contemporaine R_xy = S_xy ne puisse
pas se faire passer pour une rétroaction (garde-fou). On teste les deux directions
(inversion X<->Y). [NB : le bootstrap par blocs plus bas ne sert qu'aux IC des
coefficients appris, pas à la calibration du null.]

Quatre p-valeurs :
  * p_lags : test de Granger (chi2) sur TOUS les retards d'un VAR d'ordre BIC + 1 ; c'est
             lui qui donne le verdict. Un test au seul retard 1 rejette à tort quand l'ordre
             vrai est plus grand : 49 à 61 % de fausses alarmes sur des VAR(2) ajustés au
             chémostat (2000 tirages), 16 à 30 % à l'ordre BIC, souvent trop petit, et 4 à 6 % à
             l'ordre BIC + 1 ;
  * p_chi2 : Lambda au retard 1, loi chi2_1 ; bon niveau sous H0 si le VAR(1) est juste ;
  * p_boot : idem, bootstrap paramétrique sous le VAR(1) contraint ;
  * p_surr : idem, surrogates à PHASE RANDOMISÉE (spectre du pilote préservé, couplage
             détruit) ; test prudent : 2,5 à 4 % de fausses alarmes si le VAR(1) est juste.
Au même ordre que p_lags, granger_checks ajoute deux contrôles : un bootstrap des résidus sous
le VAR contraint et un test de Wald robuste à l'hétéroscédasticité. Si la variance du bruit
dépend du passé (rendements), seul Wald reste proche de son niveau de 5 % : sur 600 séries simulées,
7 % de fausses alarmes contre 15 % pour p_lags (ordre 2, N = 400), et environ 9 % contre 45 % à l'ordre 7
avec N = 4024, le cas du S&P 500. Sur cette série, c'est donc Wald qu'il faut lire.

Systèmes :
  * Chémostat algue-rotifère (Lotka-Volterra, prédateur-proie) -> rétroaction attendue
  * S&P 500 (volatilité/rendement)                             -> couplage attendu
  * Éolien (vent/puissance)                                    -> nuance : lien
        vent->puissance CONTEMPORAIN, donc pas une rétroaction *retardée*
  * Surrogate (une série décalée circulairement)               -> couplage détruit :
        contrôle négatif, doit garder H0

Volet apprentissage : sur le chémostat, coefficients couple (Axy, Ayy) + IC bootstrap,
et MSE one-step-ahead hors-échantillon du modèle couple vs l'ablation classique (Axy=0).

Sortie : ``figures/em_realdata.pdf``.  Usage : python experiments/em_realdata.py [--B 500]
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
mpl.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.facecolor": "white", "savefig.bbox": "tight",
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 6.8, "lines.linewidth": 1.3})
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

REJECT, KEEP = "#D55E00", "#009E73"   # Okabe-Ito vermillion / bluish-green (colourblind-safe)


# --------------------------------------------------------------------------- #
#  locate the awesomePKF data directory                                       #
# --------------------------------------------------------------------------- #
def _data_root() -> Path:
    env = os.environ.get("AWESOMEPKF_ROOT")
    cands = []
    if env:
        cands.append(Path(env).expanduser() / "data")
    here = Path(__file__).resolve()
    for anc in [here.parent, *here.parents]:
        cands.append(anc / "awesomePKF" / "data")
        cands.append(anc / "data")
    for c in cands:
        if (c / "datafile" / "realdata").is_dir():
            return c
    raise RuntimeError("Cannot locate awesomePKF/data (set AWESOMEPKF_ROOT).")


DATA = _data_root()


def _std(a):
    a = np.asarray(a, float)
    return (a - a.mean()) / a.std(ddof=1)


# --------------------------------------------------------------------------- #
#  beta engine: fully-observed bivariate Gaussian VAR(1), LRT of Axy = 0      #
# --------------------------------------------------------------------------- #
def _ll(Z0, Z1, A, S):
    E = Z1 - Z0 @ A.T
    Si = np.linalg.inv(S)
    _, ld = np.linalg.slogdet(S)
    q = np.einsum("ni,ij,nj->n", E, Si, E)
    return float(np.sum(-0.5 * (2 * np.log(2 * np.pi) + ld + q)))


def fit_full(Z):
    Z0, Z1 = Z[:-1], Z[1:]
    A = (Z1.T @ Z0) @ np.linalg.inv(Z0.T @ Z0)          # OLS = ML (regressors égaux)
    E = Z1 - Z0 @ A.T
    S = (E.T @ E) / len(Z0)
    return A, S, _ll(Z0, Z1, A, S)


def fit_restricted(Z, iters=100, tol=1e-10):
    """ML avec A[0,1]=0 (l'équation-X exclut Y_n), S libre — FGLS."""
    Z0, Z1 = Z[:-1], Z[1:]
    X0, Y0, X1, Y1 = Z0[:, 0], Z0[:, 1], Z1[:, 0], Z1[:, 1]
    T = len(Z0)
    axx = (X0 @ X1) / (X0 @ X0)
    G = np.column_stack([X0, Y0])
    ayx, ayy = np.linalg.solve(G.T @ G, G.T @ Y1)
    A = np.array([[axx, 0.0], [ayx, ayy]])
    ll_prev = -np.inf
    for _ in range(iters):
        ex, ey = X1 - axx * X0, Y1 - ayx * X0 - ayy * Y0
        S = np.array([[ex @ ex, ex @ ey], [ex @ ey, ey @ ey]]) / T
        A = np.array([[axx, 0.0], [ayx, ayy]])
        ll = _ll(Z0, Z1, A, S)
        if ll - ll_prev < tol:
            break
        ll_prev = ll
        w = np.linalg.inv(S)
        w00, w01, w11 = w[0, 0], w[0, 1], w[1, 1]
        sxx, sxy, syy = X0 @ X0, X0 @ Y0, Y0 @ Y0
        M = np.array([[sxx * w00, sxx * w01, sxy * w01],
                      [sxx * w01, sxx * w11, sxy * w11],
                      [sxy * w01, sxy * w11, syy * w11]])
        v = np.array([X0 @ (w00 * X1 + w01 * Y1),
                      X0 @ (w01 * X1 + w11 * Y1),
                      Y0 @ (w01 * X1 + w11 * Y1)])
        axx, ayx, ayy = np.linalg.solve(M, v)
    return A, S, ll


def lrt(Z):
    _, _, llf = fit_full(Z)
    Ar, Sr, llr = fit_restricted(Z)
    return max(2.0 * (llf - llr), 0.0), Ar, Sr


def _simulate_var1(A, S, n, rng, z0):
    L = np.linalg.cholesky(S + 1e-12 * np.eye(2))
    Z = np.empty((n, 2)); Z[0] = z0
    for t in range(1, n):
        Z[t] = A @ Z[t - 1] + L @ rng.standard_normal(2)
    return Z


def parametric_boot(Z, B, seed):
    """Null of Lambda under the restricted VAR(1) fit (A^xy=0); targets H0 when VAR(1) holds."""
    Ar, Sr, _ = fit_restricted(Z)
    stat = lrt(Z)[0]
    rng = np.random.default_rng(seed)
    nulls = np.array([lrt(_simulate_var1(Ar, Sr, len(Z), rng, Z[0]))[0] for _ in range(B)])
    return (1 + int(np.sum(nulls >= stat))) / (1 + B)


def var_order_bic(Z, pmax=8):
    """BIC-selected order of an unrestricted VAR(p) on the bivariate series Z."""
    T = len(Z); best = (np.inf, 0)
    for p in range(1, pmax + 1):
        Y = Z[p:]
        lags = [Z[p - 1 - k:T - 1 - k] for k in range(p)]
        Xr = np.column_stack([np.ones(len(Y)), *lags])
        Bc = np.linalg.lstsq(Xr, Y, rcond=None)[0]
        E = Y - Xr @ Bc
        _, ld = np.linalg.slogdet((E.T @ E) / len(Y))
        bic = len(Y) * ld + Bc.size * np.log(len(Y))
        if bic < best[0]:
            best = (bic, p)
    return best[1]


def granger_lrt(Z, p):
    """LRT de « aucun des p retards de Y n'entre dans l'équation de X », VAR(p), S libre.

    L'équation de Y sachant X est libre dans les deux modèles, donc le rapport ne dépend
    que des résidus de l'équation de X. Loi chi2_p sous H0 ; à p = 1, c'est ``lrt``."""
    T = len(Z)
    x = Z[p:, 0]
    own, other = (np.column_stack([Z[p - 1 - k:T - 1 - k, c] for k in range(p)]) for c in (0, 1))

    def rss(G):
        e = x - G @ np.linalg.lstsq(G, x, rcond=None)[0]
        return e @ e

    return float(len(x) * np.log(rss(own) / rss(np.column_stack([own, other]))))


def granger_checks(Z, p, B, seed):
    """Deux contrôles de p_lags, sur le même H0 et le même ordre p, VAR(p) avec constante.

    p_boot : bootstrap des résidus sous le VAR(p) contraint (couples de résidus retirés ensemble).
    W      : statistique de Wald avec la covariance de White, robuste à l'hétéroscédasticité.
    Retourne (p_boot, W, p_W)."""
    def design(Z):
        lags = [Z[p - k:len(Z) - k] for k in range(1, p + 1)]
        return np.column_stack([np.ones(len(Z) - p), *(v[:, 0] for v in lags), *(v[:, 1] for v in lags)])

    def fit(G, v):
        b = np.linalg.lstsq(G, v, rcond=None)[0]
        return b, v - G @ b

    def lr(G, x):
        e0, e1 = fit(G[:, :p + 1], x)[1], fit(G, x)[1]
        return len(x) * np.log((e0 @ e0) / (e1 @ e1))

    G, x, y = design(Z), Z[p:, 0], Z[p:, 1]
    b1, e1 = fit(G, x)
    Gi = np.linalg.inv(G.T @ G)
    V = Gi @ ((G * e1[:, None] ** 2).T @ G) @ Gi
    W = float(b1[p + 1:] @ np.linalg.solve(V[p + 1:, p + 1:], b1[p + 1:]))
    # modèle contraint : X sans les retards de Y, puis Y sachant X et tous les retards (libre)
    b0, e0 = fit(G[:, :p + 1], x)
    by, ey = fit(np.column_stack([G, x]), y)
    rng = np.random.default_rng(seed)
    S = np.empty((len(Z), 2, B))                       # les B séries avancent ensemble
    S[:p] = Z[:p, :, None]
    idx = rng.integers(0, len(x), size=(len(Z), B))
    for t in range(p, len(Z)):
        xl, yl = S[t - p:t, 0][::-1], S[t - p:t, 1][::-1]
        S[t, 0] = b0[0] + b0[1:] @ xl + e0[idx[t]]
        S[t, 1] = by[0] + by[1:p + 1] @ xl + by[p + 1:-1] @ yl + by[-1] * S[t, 0] + ey[idx[t]]
    nulls = np.array([lr(design(S[:, :, b]), S[p:, 0, b]) for b in range(B)])
    return (1 + int(np.sum(nulls >= lr(G, x)))) / (1 + B), W, float(chi2.sf(W, p))


def detect(Z, B, seed):
    """Tests de H0: Y ne pilote pas X (Axy=0) au retard 1. Surrogates : on randomise la
    PHASE du pilote Y (col.1) — spectre/autocov préservés, couplage croisé détruit —, X
    (col.0) inchangé, et p_surr = P(Lambda_surr >= Lambda_obs). Ces tests supposent un
    VAR(1) : voir ``granger_lrt`` pour un ordre plus grand. Retourne aussi p_chi2, p_boot et la
    distribution surrogate."""
    stat = lrt(Z)[0]
    rng = np.random.default_rng(seed)
    X, Y = Z[:, 0], Z[:, 1]
    nulls = np.array([lrt(np.column_stack([X, phase_randomize(Y, rng)]))[0]
                      for _ in range(B)])
    p_surr = (1 + int(np.sum(nulls >= stat))) / (1 + B)
    q95 = float(np.quantile(nulls, 0.95))
    p_boot = parametric_boot(Z, B, seed + 10000)
    return stat, p_surr, float(chi2.sf(stat, 1)), nulls, p_boot, q95


# --------------------------------------------------------------------------- #
#  loaders                                                                    #
# --------------------------------------------------------------------------- #
def load_chemostat():
    d = pd.read_csv(DATA / "datafile/realdata/10045976/C1_clean_xy.csv")
    return _std(np.log(d["X0"])), _std(np.log(d["Y0"]))        # algue(proie), rotif.(préd.)


def load_sp500():
    d = pd.read_csv(DATA / "datafile/realdata/sv_sp500/sv_train.csv")
    return _std(d["X0"]), _std(d["Y0"])


def load_wind():
    d = pd.read_csv(DATA / "samples/windfarms/site1_202210_Month_586_norm.csv")
    return _std(d["ActivePower_KWh"]), _std(d["WindSpeed"])


def phase_randomize(y, rng):
    """Surrogate préservant le spectre (donc l'autocovariance) de y mais randomisant
    sa phase — détruit le couplage croisé avec l'autre série (contrôle négatif)."""
    y = np.asarray(y, float)
    m = y.mean()
    Y = np.fft.rfft(y - m)
    ph = np.exp(1j * rng.uniform(0, 2 * np.pi, Y.shape[0]))
    ph[0] = 1.0
    if len(y) % 2 == 0:
        ph[-1] = 1.0
    return np.fft.irfft(Y * ph, n=len(y)) + m


# --------------------------------------------------------------------------- #
#  held-out predictive comparison: Diebold-Mariano and its Clark-West form     #
# --------------------------------------------------------------------------- #
def _hac_se(d, lags=0):
    """Newey-West standard error of mean(d); lags=0 is the plain i.i.d. estimator."""
    n = len(d)
    e = d - d.mean()
    g0 = float(e @ e) / n
    var = g0
    for k in range(1, lags + 1):
        gk = float(e[k:] @ e[:-k]) / n
        var += 2.0 * (1.0 - k / (lags + 1.0)) * gk
    return float(np.sqrt(max(var, 1e-300) / n))


def dm_cw(e0, e1, f0, f1, lags=0):
    """One-sided t-statistics for "the couple predicts better than the classical".

    e0, e1: held-out errors of the classical (A^xy = 0) and couple models.
    f0, f1: their point forecasts (needed for the Clark-West adjustment).

    Diebold-Mariano compares squared errors directly; for NESTED models that statistic
    is non-standard and undersized (the couple nests the classical), so Clark-West adds
    back the estimation-noise term (f0 - f1)^2 that the nesting mechanically incurs.
    """
    d_dm = e0 ** 2 - e1 ** 2
    d_cw = e0 ** 2 - (e1 ** 2 - (f0 - f1) ** 2)
    return {"t_dm": float(d_dm.mean() / _hac_se(d_dm, lags)),
            "t_cw": float(d_cw.mean() / _hac_se(d_cw, lags)),
            "t_cw_hac1": float(d_cw.mean() / _hac_se(d_cw, 1))}


# --------------------------------------------------------------------------- #
#  learning: couple coefficients + held-out one-step MSE (chemostat)          #
# --------------------------------------------------------------------------- #
def learning_chemostat(B, seed):
    algae, rot = load_chemostat()
    Z = np.column_stack([algae, rot])                 # X=algue, Y=rotifère ; Axy = rotif.->algue
    A, _, _ = fit_full(Z)
    axy, ayy = A[0, 1], A[1, 1]
    # IC bootstrap par blocs mobiles sur Axy, Ayy
    rng = np.random.default_rng(seed)
    Z0, Z1 = Z[:-1], Z[1:]                             # transition pairs
    T = len(Z0)
    L = max(10, round(len(Z) ** (1 / 3) * 2))
    axys, ayys = [], []
    for _ in range(B):
        idx = []
        while len(idx) < T:
            s = int(rng.integers(0, T - L + 1))
            idx.extend(range(s, s + L))
        idx = np.array(idx[:T])
        Z0b, Z1b = Z0[idx], Z1[idx]                    # resample pairs, no junction transitions
        Ab = (Z1b.T @ Z0b) @ np.linalg.inv(Z0b.T @ Z0b)
        axys.append(Ab[0, 1]); ayys.append(Ab[1, 1])
    def ci(v):
        return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    # held-out one-step-ahead MSE of X: couple (full) vs classical ablation (Axy=0)
    cut = int(0.8 * len(Z))
    Ztr, Zte = Z[:cut], Z[cut - 1:]
    Af, _, _ = fit_full(Ztr)
    Ar, _, _ = fit_restricted(Ztr)
    xte1 = Zte[1:, 0]
    fc = (Zte[:-1] @ Af.T)[:, 0]                       # couple forecasts
    fk = (Zte[:-1] @ Ar.T)[:, 0]                       # classical (A^xy = 0) forecasts
    ec, ek = xte1 - fc, xte1 - fk
    mse_c = float(np.mean(ec ** 2))
    mse_k = float(np.mean(ek ** 2))
    tests = dm_cw(ek, ec, fk, fc)                      # H1: the couple predicts better
    return dict(axy=float(axy), ayy=float(ayy), axy_ci=ci(axys), ayy_ci=ci(ayys),
                mse_couple=mse_c, mse_classical=mse_k, n_test=len(ec), **tests)


# --------------------------------------------------------------------------- #
def main(B=500, seed=1):
    algae, rot = load_chemostat()
    x0, y0 = load_sp500()
    power, speed = load_wind()

    tests = [
        ("chemostat: rotif.$\\to$algae", np.column_stack([algae, rot])),
        ("chemostat: algae$\\to$rotif.", np.column_stack([rot, algae])),
        ("S&P: return$\\to$volat.",    np.column_stack([x0, y0])),
        ("S&P: volat.$\\to$return",    np.column_stack([y0, x0])),
        ("wind: speed$\\to$power",       np.column_stack([power, speed])),
        ("wind: power$\\to$speed",       np.column_stack([speed, power])),
        # negative control: circularly shifting the driver keeps each marginal (and its
        # autocorrelation) but destroys the cross-coupling -> the test must keep H0.
        ("control: shifted rotif.$\\to$algae",
         np.column_stack([algae, np.roll(rot, len(rot) // 2)])),
    ]
    rows, checks, chemo_stat, chemo_nulls = [], [], None, None
    print(f"{'test':32s} {'N':>5s} {'Lambda':>9s} {'p_chi2':>8s} {'p_boot':>8s} {'p_surr':>8s} {'surr_q95':>9s}"
          f" {'order':>5s} {'p_lags':>8s}  verdict")
    for i, (lab, Z) in enumerate(tests):
        stat, ps, pc, nulls, pb, q95 = detect(Z, B=B, seed=seed + i)
        order = var_order_bic(Z) + 1
        lr_lags = granger_lrt(Z, order)
        p_lags = float(chi2.sf(lr_lags, order))
        checks.append((lab, order, lr_lags, p_lags, *granger_checks(Z, order, B, seed + 999)))
        rows.append((lab, len(Z), stat, pb, ps, q95))
        v = "REJECT" if p_lags < 0.05 else "keep"
        print(f"{lab:32s} {len(Z):5d} {stat:9.2f} {pc:8.3f} {pb:8.3f} {ps:8.3f} {q95:9.2f} {order:5d} {p_lags:8.3f}  {v}")
        if lab.startswith("chemostat: rotif"):
            chemo_stat, chemo_nulls = stat, nulls

    print(f"\n{'checks of p_lags at the same order':35s} {'order':>5s} {'LR':>8s} {'p_lags':>8s} {'p_boot':>8s}"
          f" {'Wald':>8s} {'p_Wald':>8s}")
    for lab, order, lr_lags, p_lags, pb, w, pw in checks:
        print(f"{lab:35s} {order:5d} {lr_lags:8.2f} {p_lags:8.1e} {pb:8.3f} {w:8.2f} {pw:8.1e}")

    # negative control: distribution of Lambda over circular shifts of the driver
    shifts = np.unique(np.linspace(10, len(rot) - 10, 110).astype(int))
    lam_sh = np.array([lrt(np.column_stack([algae, np.roll(rot, int(k))]))[0] for k in shifts])
    print(f"\ncontrol over {len(lam_sh)} shifts: median {np.median(lam_sh):.2f}  "
          f"frac>3.84 {np.mean(lam_sh > 3.84):.3f}  q95 {np.quantile(lam_sh, 0.95):.2f}")
    for lab, Z in (("chemostat", np.column_stack([algae, rot])),
                   ("S&P", np.column_stack([x0, y0])),
                   ("wind", np.column_stack([power, speed]))):
        print(f"  VAR order (BIC) {lab}: {var_order_bic(Z)}")

    lrn = learning_chemostat(B=B, seed=seed)
    print("\n[learning — chemostat, couple VAR]")
    print(f"  A_xy (rotif.->algae) = {lrn['axy']:+.3f}  95% CI {tuple(round(v,3) for v in lrn['axy_ci'])}")
    print(f"  A_yy (obs. memory)   = {lrn['ayy']:+.3f}  95% CI {tuple(round(v,3) for v in lrn['ayy_ci'])}")
    print(f"  held-out 1-step MSE(X): couple={lrn['mse_couple']:.4f}  classical(Axy=0)={lrn['mse_classical']:.4f}"
          f"  ({100*(lrn['mse_classical']/lrn['mse_couple']-1):+.1f}% vs couple)")
    print(f"  held-out predictive test (n={lrn['n_test']}, one-sided): "
          f"DM t={lrn['t_dm']:.2f} (p={1 - norm.cdf(lrn['t_dm']):.3f}) | "
          f"Clark-West t={lrn['t_cw']:.2f} (p={1 - norm.cdf(lrn['t_cw']):.3f})"
          f" | CW with 1 HAC lag t={lrn['t_cw_hac1']:.2f} "
          f"(p={1 - norm.cdf(lrn['t_cw_hac1']):.3f})")

    # ---------------- figure ----------------
    # Single panel: the per-system Lambda bar chart that used to sit alongside merely
    # restated the paper's Table V, so only the surrogate-null panel is kept.
    fig, ax1 = plt.subplots(1, 1, figsize=(3.5, 2.7))

    # chemostat surrogate null (coupling destroyed) vs χ²₁ + observed Λ
    xx = np.linspace(0, 14, 400)
    ax1.hist(chemo_nulls, bins=30, range=(0, 14), density=True, color=KEEP, alpha=0.45,
             label="surrogate null $\\Lambda$")
    ax1.plot(xx, chi2.pdf(xx, 1), "k-", lw=1.4, label="$\\chi^2_1$")
    ax1.axvline(chi2.ppf(0.95, 1), ls=":", color="k", lw=1)
    # The observed Lambda (~71) is far beyond the axis (kept tight to show the null),
    # so the arrow points AT the right edge and the text says "off scale" -- it must not
    # read as if Lambda=71 sat near x=13. The tip sits just inside xlim: exactly ON the
    # boundary, matplotlib's annotation_clip may drop the whole annotation.
    ax1.annotate(f"observed $\\Lambda={chemo_stat:.0f}$\noff scale, $\\gg\\chi^2_1$ (reject)",
                 xy=(13.95, 0.018), xytext=(5.6, 0.34), fontsize=8, color=REJECT,
                 ha="center", va="center",
                 arrowprops={"arrowstyle": "->", "color": REJECT, "lw": 1.2,
                                 "connectionstyle": "arc3,rad=-0.15"})
    ax1.set(xlim=(0, 14), ylim=(0, 0.6), xlabel="$\\Lambda$", ylabel="density",
            title="Chemostat: surrogate null vs observed")
    ax1.legend(fontsize=7, loc="upper right")

    fig.tight_layout()
    figdir = Path(__file__).resolve().parents[1] / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figdir / "em_realdata.pdf")
    fig.savefig(figdir / "em_realdata_preview.png", dpi=150)
    print(f"\nfigure written to {figdir / 'em_realdata.pdf'}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    main(B=args.B, seed=args.seed)
