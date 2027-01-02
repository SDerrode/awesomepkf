"""Inputs that used to give a wrong result, or an unrelated error, without a word."""

import logging

import numpy as np
import pytest

from awesomepkf.classes.linear_pkf import Linear_PKF
from awesomepkf.classes.linear_pks import Linear_PKS
from awesomepkf.classes.nonlinear_epkf import NonLinear_EPKF
from awesomepkf.classes.nonlinear_epks import NonLinear_EPKS
from awesomepkf.classes.nonlinear_pf import NonLinear_PF
from awesomepkf.classes.nonlinear_ppf import NonLinear_PPF
from awesomepkf.classes.nonlinear_pps import NonLinear_PPS
from awesomepkf.classes.nonlinear_ukf import NonLinear_UKF
from awesomepkf.classes.nonlinear_uks import NonLinear_UKS
from awesomepkf.classes.nonlinear_upkf import NonLinear_UPKF
from awesomepkf.classes.nonlinear_upks import NonLinear_UPKS
from awesomepkf.classes.param_linear import ParamLinear
from awesomepkf.classes.param_nonlinear import ParamNonLinear
from awesomepkf.learning import estimate_pmm_params
from awesomepkf.models.linear import ModelFactoryLinear
from awesomepkf.models.linear._amq import LinearAmQ
from awesomepkf.utils.exceptions import NumericalError, ParamError
from awesomepkf.utils.io import data_to_dataframe, file_data_generator, save_dataframe_to_csv
from awesomepkf.utils.metrics import _compute_quadratic_form

# ----------------------------------------------------------------------
# UKF on a linear model: H is rebuilt from A and B
# ----------------------------------------------------------------------


def _linear(A, B, mQ, dx, pairwise=False, **extra):
    d = len(A)
    kw = LinearAmQ(dx, d - dx, A=A, B=B, mQ=mQ, mz0=np.zeros((d, 1)), Pz0=np.eye(d),
                   pairwiseModel=pairwise).get_params().copy()
    kw.pop("dim_x"), kw.pop("dim_y")
    return ParamLinear(0, dx, d - dx, **kw, **extra)


def _classic(F, H):
    dx, dy = F.shape[0], H.shape[0]
    A = np.block([[F, np.zeros((dx, dy))], [H @ F, np.zeros((dy, dy))]])
    B = np.block([[np.eye(dx), np.zeros((dx, dy))], [H, np.eye(dy)]])
    return _linear(A, B, np.diag([0.5] * dx + [0.2] * dy), dx)


@pytest.mark.parametrize(
    "F",
    [[[0.9, 0.0], [1.0, 0.0]], [[0.1, 0.2], [0.3, 0.6]], [[0.0, 0.0], [0.0, 0.0]], [[0.9, 0.1], [0.2, 0.5]]],
    ids=["lagged copy", "rank one, inverse does not raise", "zero", "regular"],
)
def test_ukf_is_exact_when_the_transition_is_singular(F):
    """It fell back to ``h(x) = H F x``, applied to ``x_{n+1}``."""
    p = _classic(np.array(F), np.array([[1.0, -0.5]]))
    sim = Linear_PKF(p, sKey=1).simulate_N_data(30)
    exact = Linear_PKF(p).process_N_data(None, iter(sim))
    ukf = NonLinear_UKF(p, sigmaSet="wan2000").process_N_data(None, iter(sim))
    for a, b in zip(exact, ukf, strict=True):
        np.testing.assert_allclose(b[4], a[4], atol=1e-10)


@pytest.mark.parametrize("case", ["B_yx", "B_xy", "A_xy", "F singular"])
def test_ukf_refuses_a_linear_model_without_classic_form(case):
    """No H gives ``y = H x + e`` with the noises the UKF extracts from B."""
    A, B = np.array([[0.8, 0.0], [0.8, 0.0]]), np.array([[1.0, 0.0], [1.0, 1.0]])
    if case == "B_yx":
        B[1, 0] = 0.0
    elif case == "B_xy":
        B[0, 1] = 0.3
    elif case == "A_xy":
        A[0, 1] = 0.1
    else:
        A[0, 0] = 0.0
    p = _linear(A, B, np.diag([0.5, 0.2]), 1)
    with pytest.raises(ParamError, match="Linear_PKF"):
        NonLinear_UKF(p, sigmaSet="wan2000")


# ----------------------------------------------------------------------
# Overrides of a Sigma model
# ----------------------------------------------------------------------


@pytest.mark.parametrize("key", ["A", "B", "mQ"])
def test_sigma_model_refuses_an_override_of_a_derived_matrix(key):
    """It was accepted, then ignored: the filter rebuilds these from sxx, syy, a .. e."""
    with pytest.raises(ParamError, match=key):
        ModelFactoryLinear.create("model_x1_y1_Sigma_pairwise", **{key: 0.5 * np.eye(2)})


@pytest.mark.parametrize("value", [0.2, [[0.2]]])
@pytest.mark.parametrize("key", ["a", "b"])
def test_sigma_model_follows_an_override_of_a_block(key, value):
    model = ModelFactoryLinear.create("model_x1_y1_Sigma_pairwise", **{key: value})
    p = ParamLinear.from_model(model)
    assert not np.allclose(model.A, ModelFactoryLinear.create("model_x1_y1_Sigma_pairwise").A)
    np.testing.assert_allclose(model.A, p.A, rtol=1e-14)
    np.testing.assert_allclose(model.mQ, p.mQ, rtol=1e-14)


# ----------------------------------------------------------------------
# Observations, control, parameters
# ----------------------------------------------------------------------


@pytest.mark.parametrize("k_bad", [0, 3])
@pytest.mark.parametrize("make", [Linear_PKF, NonLinear_EPKF, lambda p: NonLinear_PPF(p, n_particles=20, sKey=1)])
def test_infinite_observation_is_refused(make, k_bad, param_x1y1):
    """Every later estimate was NaN; the covariances, which do not see y, stayed valid."""
    sim = Linear_PKF(param_x1y1, sKey=1).simulate_N_data(6)
    sim[k_bad][2][:] = np.inf
    with pytest.raises(ParamError, match=rf"Step {k_bad}.*[Ii]nf"):
        make(param_x1y1).process_N_data(None, iter(sim))


def test_smoother_refuses_a_control_shorter_than_the_data():
    """The missing values were taken as zero."""
    p = _linear(np.array([[0.8, 0.1], [0.5, 0.2]]), np.eye(2), 0.2 * np.eye(2), 1, pairwise=True,
                G=np.array([[0.6], [0.3]]))
    u = np.ones((6, 1))
    sim = Linear_PKF(p, sKey=1).simulate_N_data(6, u=u)
    with pytest.raises(ParamError, match="6 transitions"):
        list(Linear_PKS(p).process_smoother(None, iter(sim), u=u[:3]))
    assert len(list(Linear_PKS(p).process_smoother(None, iter(sim), u=u))) == 7


def _nonlinear(f=None, h=None, g=None, **kw):
    base = {"augmented": False, "pairwiseModel": g is not None, "g": g, "f": f, "h": h,
            "mQ": np.diag([0.5, 0.2]), "mz0": np.zeros((2, 1)), "Pz0": np.eye(2),
            "alpha": 0.25, "beta": 2.0, "kappa": 0.0, "lambda_": 0.0, "jacobiens_g": None}
    return ParamNonLinear(0, 1, 1, **{**base, **kw})


def test_param_nonlinear_checks_shapes_and_values():
    assert _nonlinear(mz0=[1.0, 2.0]).mz0.shape == (2, 1)
    for bad in ({"mz0": np.zeros(3)}, {"mQ": np.eye(3)}, {"Pz0": np.eye(1)},
                {"mz0": [0.0, np.inf]}, {"mQ": np.full((2, 2), np.nan), "augmented": True}):
        with pytest.raises(ParamError, match=next(iter(bad))):
            _nonlinear(**bad)


def test_pmm_estimate_warns_when_the_data_are_not_standardised(caplog):
    """The estimates scale like the variance: 1.1 x the data gives a 19 % error."""
    data = np.random.default_rng(0).normal(size=(5000, 2))
    data = (data - data.mean(0)) / data.std(0)
    estimate_pmm_params(data, standardise=False)
    assert not caplog.records
    estimate_pmm_params(1.1 * data, standardise=False)
    assert "standardise=True" in caplog.text


# ----------------------------------------------------------------------
# Particle filters
# ----------------------------------------------------------------------


def _messages(caplog, text):
    return [r for r in caplog.records if text in r.getMessage() and r.levelno == logging.WARNING]


def _data(seed, N, x0=0.0):
    """``x' = 0.8 x + t``, ``y = x + u`` (``x' = x + t`` from a large ``x0``)."""
    rng = np.random.default_rng(seed)
    x, out = x0, []
    for k in range(N + 1):
        if k:
            x = (0.8 if x0 == 0.0 else 1.0) * x + np.sqrt(0.5) * rng.normal()
        out.append((k, np.array([[x]]), np.array([[x + np.sqrt(0.2) * rng.normal()]])))
    return out


@pytest.mark.parametrize("additive", [True, False])
def test_pf_warns_when_the_observation_noise_is_not_additive(additive, caplog):
    """Its likelihood is N(y; h(x, 0), R), as if h(x, u) = h(x, 0) + u."""
    p = _nonlinear(f=lambda x, t, dt=1: 0.8 * x + t,
                   h=lambda x, u, dt=1: x + u if additive else x + (1 + x**2) * u)
    pf = NonLinear_PF(p, n_particles=100, sKey=1)
    for _ in range(2):
        pf.process_N_data(None, iter(_data(1, 5)))
    assert pf.additive_noise is additive
    assert len(_messages(caplog, "additive")) == (0 if additive else 1)


def _pf(lim=np.inf, a=0.8, **kw):
    def f(x, t, dt=1):
        return np.where(x > lim, np.nan, a * x) + t

    return NonLinear_PF(_nonlinear(f=f, h=lambda x, u, dt=1: x + u, **kw), n_particles=1000, sKey=1)


def _ppf(cls=NonLinear_PPF, lim=np.inf, a=0.8, **kw):
    """Same law as :func:`_pf`, written on the couple: ``y' = a x + (t + u)``."""
    def g(z, w, dt=1):
        m = np.where(z[..., :1, :] > lim, np.nan, a * z[..., :1, :])
        return np.concatenate([m, m], axis=-2) + w

    kw.setdefault("mQ", np.array([[0.5, 0.5], [0.5, 0.7]]))
    return cls(_nonlinear(g=g, **kw), n_particles=1000, sKey=1)


@pytest.mark.parametrize("make", [_pf, _ppf])
def test_clipped_particles_are_reported_once_per_run(make, caplog):
    """A state above ``particle_clip`` gives an estimate stuck at the limit."""
    x0 = 5e6
    flt = make(a=1.0, mz0=[x0, x0], Pz0=np.array([[1.0, 1.0], [1.0, 1.2]]))
    for n_runs in (1, 2):
        flt.process_N_data(None, iter(_data(1, 5, x0)))
        assert len(_messages(caplog, "particle_clip")) == n_runs
    caplog.clear()
    make().process_N_data(None, iter(_data(1, 5)))
    assert not _messages(caplog, "particle_clip")


def _grid_means(ys, lim):
    """Filtered and smoothed means of :func:`_pf` by numerical integration; no transition from x > lim."""
    x = np.linspace(-7.0, 7.0, 701)
    K = np.exp(-((x[:, None] - 0.8 * x) ** 2) / (2 * 0.5)) * (x <= lim)
    lik = [np.ones_like(x)] + [np.exp(-((y - x) ** 2) / (2 * 0.2)) for y in ys[1:]]
    alpha, beta = [np.exp(-(x**2) / 2)], [np.ones_like(x)]  # x_0 is independent of y_0
    for n in range(1, len(ys)):
        alpha.append(lik[n] * (K @ alpha[-1]))
        alpha[-1] /= alpha[-1].sum()
        beta.append(K.T @ (lik[-n] * beta[-1]))
        beta[-1] /= beta[-1].max()
    smooth = [a * b for a, b in zip(alpha, beta[::-1], strict=True)]
    return [np.array([(w @ x) / w.sum() for w in ws]) for ws in (alpha, smooth)]


@pytest.mark.parametrize("make", [_pf, _ppf, lambda **kw: _ppf(NonLinear_PPS, **kw)], ids=["PF", "PPF", "PPS"])
def test_a_non_finite_particle_does_not_stop_the_filter(make, caplog):
    """Model undefined above ``lim``: the particles still inside give the law of the model."""
    lim, data = 1.0, _data(11, 25)
    assert max(x.item() for _, x, _ in data) < lim
    flt = make(lim=lim)
    smoother = isinstance(flt, NonLinear_PPS)
    run = flt.process_N_data_smoother if smoother else flt.process_N_data
    out = np.array([step[-1].item() for step in run(None, iter(data))])
    assert _messages(caplog, "NaN/Inf")
    assert not _messages(caplog, "falling back to uniform")
    ys = [y.item() for _, _, y in data]
    exact, free = (_grid_means(ys, v)[int(smoother)] for v in (lim, np.inf))
    assert np.abs(out - exact).max() < 0.08
    assert np.abs(free - exact).max() > 0.11  # leaving the domain matters here


@pytest.mark.parametrize("make", [_pf, _ppf])
def test_no_finite_particle_is_an_error(make):
    with pytest.raises(NumericalError, match="no finite particle"):
        make(lim=-np.inf).process_N_data(None, iter(_data(1, 5)))


# ----------------------------------------------------------------------
# Data files
# ----------------------------------------------------------------------


@pytest.mark.parametrize("dim_y", [1, 2, 3])
@pytest.mark.parametrize("scale", [1.0, 1e-9])
def test_saved_data_are_read_back_exactly(tmp_path, dim_y, scale):
    """A gap in the first rows hid the header; 15 decimals lost the digits of small values."""
    ys = scale * np.random.default_rng(0).normal(size=(20, dim_y))
    ys[1] = np.nan
    rows = [(k, np.zeros((1, 1)), y[:, None]) for k, y in enumerate(ys)]
    f = tmp_path / "d.csv"
    save_dataframe_to_csv(data_to_dataframe(rows, 1, dim_y, withoutX=True), f)
    read = np.array([y.ravel() for _, _, y in file_data_generator(str(f), 1, dim_y)])
    np.testing.assert_array_equal(read, ys)


# ----------------------------------------------------------------------
# Control, number of steps, outputs
# ----------------------------------------------------------------------


def _controlled():
    p = _linear(np.array([[0.8, 0.1], [0.5, 0.2]]), np.eye(2), 0.2 * np.eye(2), 1, pairwise=True,
                G=np.array([[0.6], [0.3]]))
    u = np.ones((6, 1))
    return p, u, Linear_PKF(p, sKey=1).simulate_N_data(6, u=u)


def test_filter_warns_when_the_control_is_forgotten(caplog):
    """It ran as if ``u = 0``, without a word."""
    p, u, sim = _controlled()
    with caplog.at_level(logging.WARNING):
        Linear_PKF(p).process_N_data(None, iter(sim), u=u)
        Linear_PKS(p).process_N_data_smoother(None, iter(sim), u=u)
        assert "control" not in caplog.text
        Linear_PKF(p).process_N_data(None, iter(sim))
    assert caplog.text.count("u is taken as zero") == 1
    with pytest.raises(ParamError, match="more transitions"):
        Linear_PKF(p).process_N_data(None, iter(sim), u=u[:3])
    with caplog.at_level(logging.WARNING):
        NonLinear_EPKF(p)
    assert "NonLinear_EPKF ignores the control" in caplog.text


def test_controlled_smoother_reads_only_the_steps_asked_for():
    """It read the whole generator first: an endless one never returned."""
    p, u, sim = _controlled()
    served = []

    def data():
        for item in sim:
            served.append(item[0])
            yield item

    Linear_PKS(p).process_N_data_smoother(2, data(), u=u)
    assert served == [0, 1, 2]


FILTERS = {
    "pkf": Linear_PKF,
    "epkf": NonLinear_EPKF,
    "upkf": lambda p: NonLinear_UPKF(p, sigmaSet="wan2000"),
    "ukf": lambda p: NonLinear_UKF(p, sigmaSet="wan2000"),
    "pf": lambda p: NonLinear_PF(p, n_particles=20, sKey=1),
    "ppf": lambda p: NonLinear_PPF(p, n_particles=20, sKey=1),
}


def _scalar(name):
    """The same scalar classic model; the PF only takes nonlinear parameters."""
    if name == "pf":
        return _nonlinear(f=lambda x, t, dt: 0.9 * x + t, h=lambda x, w, dt: x + w)
    return _classic(np.array([[0.9]]), np.array([[1.0]]))


@pytest.mark.parametrize("name", FILTERS)
def test_N_counts_the_steps_whatever_their_index(name):
    """``N`` was compared with the index given by the data: numbered from 100, one step was done."""
    p = _scalar(name)
    sim = Linear_PKF(_scalar("pkf"), sKey=1).simulate_N_data(6)
    ref = FILTERS[name](p).process_N_data(4, iter(sim))
    out = FILTERS[name](p).process_N_data(4, iter([(k + 100, x, y) for k, x, y in sim]))
    assert [r[0] for r in out] == [100, 101, 102, 103, 104]
    np.testing.assert_array_equal([r[4] for r in out], [r[4] for r in ref])


@pytest.mark.parametrize("name", FILTERS)
def test_editing_an_output_changes_neither_the_history_nor_the_next_step(name):
    p = _scalar(name)
    sim = Linear_PKF(_scalar("pkf"), sKey=1).simulate_N_data(5)
    copy = [(k, x.copy(), y.copy()) for k, x, y in sim]
    ref, flt = FILTERS[name](p), FILTERS[name](p)
    ref.process_N_data(None, iter(sim))
    for _, *arrays in flt.process_filter(None, iter(copy)):
        for a in arrays:
            a[...] = 1e3
    for r, s in zip(ref.history, flt.history, strict=True):
        for key in ("xkp1", "ykp1", "Xkp1_predict", "Xkp1_update"):
            np.testing.assert_array_equal(r[key], s[key])


def test_editing_a_smoother_output_does_not_change_the_history():
    p = _classic(np.array([[0.9]]), np.array([[1.0]]))
    sim = Linear_PKF(p, sKey=1).simulate_N_data(5)
    smoothers = [Linear_PKS(p), NonLinear_EPKS(p), NonLinear_UPKS(p, sigmaSet="wan2000"),
                 NonLinear_UKS(p, sigmaSet="wan2000"), NonLinear_PPS(p, n_particles=20, sKey=1)]
    for s in smoothers:
        out = s.process_N_data_smoother(None, iter(sim))
        before = s.history[2]["Xkp1_smooth"].copy()
        out[2][5][...] = 1e3
        np.testing.assert_array_equal(s.history[2]["Xkp1_smooth"], before)


def test_linear_filter_refuses_a_nonlinear_model():
    with pytest.raises(TypeError, match="ParamLinear"):
        Linear_PKS(_nonlinear(f=lambda x, t, dt: x, h=lambda x, w, dt: x))


@pytest.mark.parametrize(
    "bad",
    [{"n_particles": 0}, {"n_particles": 10.5}, {"n_particles": True}, {"resample_threshold": np.nan},
     {"resample_threshold": -0.1}, {"resample_method": "stratifed"}],
    ids=str,
)
@pytest.mark.parametrize("cls", [NonLinear_PF, NonLinear_PPF, NonLinear_PPS])
def test_particle_settings_are_checked_at_construction(cls, bad):
    """A wrong method was found at the first resampling, or never; a NaN threshold meant no resampling."""
    with pytest.raises(ParamError, match=next(iter(bad))):
        cls(_scalar("pf" if cls is NonLinear_PF else "ppf"), **bad)


def test_uks_warns_about_correlated_noises_only_when_they_are(caplog):
    p = _classic(np.array([[0.9]]), np.array([[1.0]]))
    with caplog.at_level(logging.WARNING):
        NonLinear_UKS(p, sigmaSet="wan2000")
    assert "correlated" not in caplog.text


def test_negative_variance_does_not_lower_the_nees():
    np.testing.assert_array_equal(
        _compute_quadratic_form(np.ones((3, 1)), [np.array([[v]]) for v in (1.0, -1.0, 2.0)]), [1.0, np.inf, 0.5]
    )
