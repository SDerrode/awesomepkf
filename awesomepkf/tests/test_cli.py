"""End-to-end tests for the CLI entry points.

Each test patches ``sys.argv`` and invokes ``awesomepkf.run_filter.main`` (or
the per-filter wrapper module's ``main``) the same way the
``awesomepkf-*`` console scripts do. Since the CLI calls ``sys.exit(0)``
on success, we wrap each call in ``pytest.raises(SystemExit)`` and
check the exit code.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import pytest

from awesomepkf import run_filter


@contextmanager
def cli_args(argv: list[str]):
    """Patch sys.argv with the given list (program-name + args)."""
    with patch("sys.argv", argv):
        yield


def _run_main(filter_name: str, argv: list[str]) -> int:
    """Run ``run_filter.main(filter_name)`` with patched argv; return exit code.

    A successful filter run does NOT call ``sys.exit`` — only error paths do.
    """
    with cli_args(argv):
        try:
            run_filter.main(filter_name)
        except SystemExit as e:
            return int(e.code) if e.code is not None else 0
    return 0


# =====================================================================
# Happy path — each filter should run end to end and exit 0
# =====================================================================


class TestCLIHappyPath:

    def test_pkf_simulation(self):
        argv = [
            "awesomepkf-pkf",
            "--linear-model-name", "model_x1_y1_AQ_classic",
            "--N", "30",
            "--s-key", "42",
            "--verbose", "0",
        ]
        assert _run_main("pkf", argv) == 0

    def test_epkf_simulation(self):
        argv = [
            "awesomepkf-epkf",
            "--nonlinear-model-name", "model_x1_y1_pairwise",
            "--N", "30",
            "--s-key", "42",
            "--verbose", "0",
        ]
        assert _run_main("epkf", argv) == 0

    def test_upkf_simulation(self):
        argv = [
            "awesomepkf-upkf",
            "--nonlinear-model-name", "model_x1_y1_pairwise",
            "--N", "30",
            "--s-key", "42",
            "--sigma-set", "wan2000",
            "--verbose", "0",
        ]
        assert _run_main("upkf", argv) == 0

    def test_pf_simulation(self):
        argv = [
            "awesomepkf-pf",
            "--nonlinear-model-name", "model_x1_y1_Sinus_classic",
            "--N", "30",
            "--s-key", "42",
            "--n-particles", "50",
            "--verbose", "0",
        ]
        assert _run_main("pf", argv) == 0

    def test_ppf_simulation(self):
        argv = [
            "awesomepkf-ppf",
            "--nonlinear-model-name", "model_x1_y1_pairwise",
            "--N", "30",
            "--s-key", "42",
            "--n-particles", "50",
            "--verbose", "0",
        ]
        assert _run_main("ppf", argv) == 0


# =====================================================================
# Error paths — each maps to a specific exit code
# =====================================================================


class TestCLIErrors:

    def test_unknown_model_exits_with_param_error(self):
        """Unknown model raises ParamError → exit code 2."""
        argv = [
            "awesomepkf-pkf",
            "--linear-model-name", "model_does_not_exist",
            "--N", "10",
            "--verbose", "0",
        ]
        assert _run_main("pkf", argv) == 2

    def test_pf_rejects_pairwise_exits_with_param_error(self):
        """PF on a pairwise model raises ParamError → exit 2 (PARAMETER ERROR)."""
        argv = [
            "awesomepkf-pf",
            "--nonlinear-model-name", "model_x1_y1_pairwise",
            "--N", "10",
            "--n-particles", "20",
            "--verbose", "0",
        ]
        assert _run_main("pf", argv) == 2

    def test_argparse_conflict_n_with_data_filename(self, capsys):
        """--N and --data-filename together → argparse error → exit 2."""
        argv = [
            "awesomepkf-pkf",
            "--linear-model-name", "model_x1_y1_AQ_classic",
            "--N", "10",
            "--data-filename", "foo.csv",
        ]
        with pytest.raises(SystemExit) as excinfo, cli_args(argv):
            run_filter.main("pkf")
        # argparse exits with 2, not via our _ERROR_TABLE
        assert excinfo.value.code == 2

    def test_argparse_missing_both_n_and_data_filename(self, capsys):
        """Neither --N nor --data-filename → argparse error → exit 2."""
        argv = [
            "awesomepkf-pkf",
            "--linear-model-name", "model_x1_y1_AQ_classic",
        ]
        with pytest.raises(SystemExit) as excinfo, cli_args(argv):
            run_filter.main("pkf")
        assert excinfo.value.code == 2


# =====================================================================
# CLI structure
# =====================================================================


class TestCLIStructure:

    def test_unknown_filter_name_raises_paramerror(self):
        argv = ["whatever", "--linear-model-name", "model_x1_y1_AQ_classic", "--N", "10"]
        # Unknown filter raises ParamError before parse → exit 2 (PARAMETER ERROR).
        assert _run_main("not_a_filter", argv) == 2

    def test_filter_specs_keys_match_main_dispatch(self):
        """Every key in FILTER_SPECS must be a valid filter name for main()."""
        from awesomepkf.base_classes.filter_specs import FILTER_SPECS

        # Sanity: the 6 filters we expect.
        assert set(FILTER_SPECS) == {"pkf", "epkf", "upkf", "ukf", "pf", "ppf"}


# =====================================================================
# Data files given on the command line
# =====================================================================


class TestCLIDataFile:

    @staticmethod
    def _argv(path: str) -> list[str]:
        return [
            "awesomepkf-pkf",
            "--linear-model-name", "model_x1_y1_AQ_classic",
            "--data-filename", path,
            "--verbose", "0",
        ]

    def test_relative_path_and_y_only_file(self, tmp_path, monkeypatch):
        # Real data: no X column. Before, the run crashed in the error computation.
        (tmp_path / "y.csv").write_text("Y0\n" + "\n".join(["0.1", "0.3", "-0.2"] * 5))
        monkeypatch.chdir(tmp_path)
        assert _run_main("pkf", self._argv("y.csv")) == 0

    def test_missing_file_exits_with_file_error(self, tmp_path, capsys):
        assert _run_main("pkf", self._argv(str(tmp_path / "absent.csv"))) == 2
        assert "[FILE ERROR]" in capsys.readouterr().err

    def test_nan_in_true_states_is_rejected(self, tmp_path, capsys):
        f = tmp_path / "xy.csv"
        f.write_text("X0,Y0\n0.0,0.1\nnan,0.3\n0.2,-0.2\n")
        assert _run_main("pkf", self._argv(str(f))) == 1
        assert "NaN in the true states" in capsys.readouterr().err


def test_config_overrides_reach_the_model(tmp_path, monkeypatch):
    """--config [model.overrides] used to be set on runner.param, where nothing read them."""
    from awesomepkf.base_classes.filter_runner import FilterRunner

    cfg = tmp_path / "s.toml"
    cfg.write_text('[filter]\nname = "epkf"\n[model]\nname = "model_x1_y1_multiplicative"\n'
                   '[model.overrides]\nq_y = 0.5\n')
    seen = {}
    monkeypatch.setattr(FilterRunner, "run", lambda self, i=0: seen.setdefault("mQ", self.param.mQ))
    argv = ["awesomepkf-epkf", "--config", str(cfg), "--N", "5", "--verbose", "0"]
    assert _run_main("epkf", argv) == 0
    assert seen["mQ"][1, 1] == 0.5


@pytest.mark.parametrize("verbose, computed", [(0, False), (1, True)])
def test_error_report_is_only_computed_when_displayed(monkeypatch, verbose, computed):
    """At verbose=0 the report is never shown: FilterRunner.run must skip it (GUI sweeps)."""
    from awesomepkf.base_classes.filter_runner import FilterRunner, RunOptions

    calls = []
    monkeypatch.setattr(FilterRunner, "_compute_errors", lambda self: calls.append(1))
    FilterRunner("pkf", "model_x1_y1_AQ_classic", mode="simulation", N=10, sKey=0,
                 options=RunOptions(verbose=verbose, plot=False, save_history=False)).run()
    assert bool(calls) is computed


def test_version_matches_the_installed_metadata():
    """__version__ is written by hand next to pyproject's version: keep them equal."""
    from importlib.metadata import version

    import awesomepkf

    assert awesomepkf.__version__ == version("awesomepkf")


def test_gui_without_pyqt6_says_which_extra_to_install(monkeypatch, capsys):
    import sys

    from awesomepkf.gui.__main__ import main

    monkeypatch.setitem(sys.modules, "PyQt6", None)  # makes "import PyQt6..." fail
    for mod in [m for m in sys.modules if m.startswith(("PyQt6.", "awesomepkf.gui.app"))]:
        monkeypatch.delitem(sys.modules, mod)
    assert main([]) == 1
    assert 'pip install "awesomepkf[gui]"' in capsys.readouterr().err


def test_simulate_with_an_unknown_model_prints_one_line(monkeypatch, capsys):
    import sys

    import pytest

    from awesomepkf import run_simulator

    monkeypatch.setattr(sys, "argv", ["awesomepkf-simulate", "--linear-model-name", "no_such_model", "--N", "5"])
    with pytest.raises(SystemExit) as exc:
        run_simulator.main()
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "no_such_model" in err and "Traceback" not in err


@pytest.mark.parametrize("module", ["run_linear_pkf", "run_simulator"])
def test_help_does_not_load_sympy_nor_pandas(module):
    """These imports take most of the start-up time; only a run that needs them pays for them."""
    import subprocess
    import sys

    code = (f"import sys; sys.argv = ['x', '--help']\nfrom awesomepkf import {module}\n"
            f"try:\n    {module}.main()\nexcept SystemExit:\n    pass\n"
            "print('LOADED', [m for m in ('sympy', 'pandas') if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip().endswith("LOADED []")


def test_runner_without_n_particles_takes_the_default_of_the_filter(tmp_path):
    """None replaced the default, and the run stopped on a TypeError."""
    from awesomepkf.base_classes.filter_runner import FilterRunner, RunOptions

    runner = FilterRunner("ppf", "model_x1_y1_pairwise", "simulation", N=5, sKey=0,
                          options=RunOptions(base_dir=str(tmp_path)))
    runner.run()
    assert runner.runner_instance.n_particles == 300


def test_default_data_file_is_the_one_of_the_simulator(tmp_path):
    """Its name follows the kind of the model, not the kind of the filter."""
    from awesomepkf.base_classes.filter_runner import FilterRunner, RunOptions

    runner = FilterRunner("epkf", "model_x1_y1_AQ_pairwise", "from_file",
                          options=RunOptions(base_dir=str(tmp_path)))
    assert Path(runner.data_filename).name == "dataLinear_model_x1_y1_AQ_pairwise.csv"


def test_simulator_refuses_the_options_it_would_ignore(monkeypatch, capsys):
    from awesomepkf import run_simulator

    monkeypatch.setattr("sys.argv", ["simulate", "--linear-model-name", "model_x1_y1_AQ_classic", "--plot"])
    with pytest.raises(SystemExit):
        run_simulator.parse_arguments()
    assert "--plot" in capsys.readouterr().err


def test_negative_seed_is_refused_with_a_clear_message():
    from awesomepkf.classes.seed_generator import SeedGenerator
    from awesomepkf.utils.exceptions import ParamError

    with pytest.raises(ParamError, match=">= 0"):
        SeedGenerator(-1)


@pytest.mark.parametrize("col", ["nope", "text", 7])
def test_fit_on_a_bad_column_lists_the_columns(col):
    import pandas as pd

    from awesomepkf.learning import estimate_pmm_params
    from awesomepkf.utils.exceptions import ParamError

    data = pd.DataFrame({"text": ["a", "b"] * 20, "y": range(40)})
    with pytest.raises(ParamError, match=r"Columns of the data: \['text', 'y'\]"):
        estimate_pmm_params(data, x_col=col, y_col="y")
