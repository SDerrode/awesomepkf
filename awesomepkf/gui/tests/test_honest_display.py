"""What the window shows or saves must be what was run."""

from __future__ import annotations

import json
import logging
import threading

import pytest

from awesomepkf.gui.session import SessionConfig
from awesomepkf.gui.workers.filter_worker import FilterJob, FilterWorker

LINEAR = "model_x1_y1_AQ_classic"


@pytest.fixture
def popups(monkeypatch):
    """Record the message boxes (a modal box would block the test)."""
    from PyQt6.QtWidgets import QMessageBox

    shown: list[str] = []
    for kind in ("warning", "critical", "information"):
        monkeypatch.setattr(QMessageBox, kind, lambda _parent, title, text, *a: shown.append(f"{title}: {text}"))
    return shown


@pytest.fixture
def broken_smoother(monkeypatch):
    def fail(self, runner):
        raise RuntimeError("no smoother today")

    monkeypatch.setattr(FilterWorker, "_run_smoother", fail)


def _job(**kw):
    kw = {"filter_name": "pkf", "model_name": LINEAR, "n_steps": 20, "seed": 0} | kw
    return FilterJob(mode="simulation", **kw)


def _run(qtbot, tab):
    tab._on_run()
    qtbot.waitUntil(lambda: tab._thread is None, timeout=30_000)


def _columns(tab):
    table = tab.metrics.table
    return [table.horizontalHeaderItem(c).text() for c in range(table.columnCount())]


def _comparison(qtbot, *filters):
    from awesomepkf.gui.tabs.comparison import ComparisonTab

    tab = ComparisonTab()
    qtbot.addWidget(tab)
    tab.cmb_model.setCurrentText(LINEAR)
    tab.data_panel.spn_n.setValue(20)
    for name, box in tab._filter_checks.items():
        box.setChecked(name in filters)
    return tab


# ---- NEES reference line -------------------------------------------------

def test_nees_line_of_an_augmented_model_counts_x_only(qtbot):
    """The state of an augmented model is (x, y): the NEES is computed on x."""
    from awesomepkf.gui.workers.sweep_worker import SweepJob, SweepWorker

    payload = SweepWorker(SweepJob(
        filters=("pkf",), model_name="model_x3_y1_AQ_augmented", sweep_param="alpha",
        sweep_values=(0.5,), n_seeds=1, n_steps=10,
    ))._run_sweep()
    assert payload["dim_x"] == 3


# ---- A smoother that fails -----------------------------------------------

def test_failed_smoother_keeps_the_filter_result(qtbot, broken_smoother):
    alone = FilterWorker(_job()).execute()
    both = FilterWorker(_job(smoother=True)).execute()
    assert both["metrics"] == alone["metrics"]
    assert not both["smoother_used"]
    assert "no smoother today" in both["smoother_error"]


def test_failed_smoother_is_reported_by_every_display(qtbot, broken_smoother, popups, tmp_path, capsys):
    from awesomepkf.gui.headless import run_headless
    from awesomepkf.gui.tabs.single_run import SingleRunTab
    from awesomepkf.gui.tabs.smoother import SmootherTab
    from awesomepkf.gui.workers.sweep_worker import SweepJob, SweepWorker

    cfg = SessionConfig(filter_name="pkf", model_name=LINEAR, smoother=True)
    for tab in (SingleRunTab(), SmootherTab()):
        qtbot.addWidget(tab)
        tab.apply_config(cfg)
        tab.data_panel.spn_n.setValue(20)
        _run(qtbot, tab)
        assert _columns(tab) == ["PKF"]
        assert "no smoother today" in popups.pop()

    tab = _comparison(qtbot, "pkf")
    tab.chk_smoother.setChecked(True)
    _run(qtbot, tab)
    assert _columns(tab) == ["PKF"]
    assert "PKS: RuntimeError" in popups.pop()

    sweep = SweepWorker(SweepJob(filters=("pkf",), model_name=LINEAR, sweep_param="alpha",
                                 sweep_values=(0.5,), n_seeds=2, n_steps=10, smoother=True))._run_sweep()
    assert sweep["results"]["pkf"][0.5]["mse_mean"] > 0
    assert sweep["errors"]["pkf (smoother)"].startswith("2 of 2 runs failed.")

    cfg.save(tmp_path / "c.toml")
    assert run_headless(tmp_path / "c.toml", n_steps=20) == 2
    printed = capsys.readouterr()
    assert "=== PKF" in printed.out
    assert "no smoother today" in printed.err


# ---- No result of an earlier run -----------------------------------------

def test_comparison_shows_nothing_when_every_filter_fails(qtbot, popups, monkeypatch):
    tab = _comparison(qtbot, "pkf", "epkf")
    _run(qtbot, tab)
    assert _columns(tab)
    monkeypatch.setattr(FilterWorker, "_build_runner", lambda self: 1 / 0)
    _run(qtbot, tab)
    assert _columns(tab) == []
    assert tab.canvas.fig.axes == []
    assert tab.lbl_status.text() == "All filters failed."


def test_cancelled_comparison_says_so(qtbot):
    tab = _comparison(qtbot, "pkf", "epkf")
    tab._on_run()
    tab._on_cancel()
    qtbot.waitUntil(lambda: tab._thread is None, timeout=30_000)
    assert tab.lbl_status.text() == "Cancelled."


def test_failed_single_run_clears_the_old_result(qtbot, popups, monkeypatch):
    from awesomepkf.gui.tabs.single_run import SingleRunTab
    from awesomepkf.gui.tabs.smoother import SmootherTab

    tabs = (SingleRunTab(), SmootherTab())
    for tab in tabs:
        qtbot.addWidget(tab)
        tab.data_panel.spn_n.setValue(20)
        _run(qtbot, tab)
        assert _columns(tab)
    monkeypatch.setattr(FilterWorker, "_build_runner", lambda self: 1 / 0)
    for tab in tabs:
        _run(qtbot, tab)
        assert _columns(tab) == []
        assert tab.canvas_state.fig.axes == []
        assert tab._last_result is None


# ---- Warnings of the library ---------------------------------------------

def test_library_warning_reaches_the_window(qtbot):
    """The PPF on a model whose noise it only approximates."""
    tab = _comparison(qtbot, "pkf", "ppf")
    _run(qtbot, tab)
    text = tab.metrics.lbl_notes.text()
    assert "PPF: " in text and "additively" in text
    assert not text.startswith("⚠ PKF")
    tab._filter_checks["ppf"].setChecked(False)
    _run(qtbot, tab)
    assert tab.metrics.lbl_notes.text() == ""


def test_warnings_are_grouped_and_kept_to_their_run(qtbot, monkeypatch):
    log = logging.getLogger("awesomepkf.classes.pkf")
    build = FilterWorker._build_runner

    def noisy(self):
        for k in range(5):
            log.warning("Step %d: odd", k)
        other = threading.Thread(target=log.warning, args=("from another tab",))
        other.start()
        other.join()
        return build(self)

    monkeypatch.setattr(FilterWorker, "_build_runner", noisy)
    before = list(logging.getLogger("awesomepkf").handlers)
    assert FilterWorker(_job()).execute()["warnings"] == {"Step %d: odd": "Step 0: odd (and 4 more like this)"}
    assert logging.getLogger("awesomepkf").handlers == before


CLIPPED = {"filter_name": "ppf", "model_name": "model_x1_y1_markov_naive", "n_steps": 300, "n_particles": 50,
           "overrides": {"a": 1.5}}


def test_forward_pass_repeated_by_the_smoother_is_not_counted_twice(qtbot):
    warnings = FilterWorker(_job(**CLIPPED, smoother=True)).execute()["warnings"]
    assert any("clipped" in text for text in warnings.values())
    assert not any("more like this" in text for text in warnings.values() if "Step" not in text or "clipped" in text)


def test_sweep_shows_every_kind_of_warning(qtbot):
    from awesomepkf.gui.workers.sweep_worker import SweepJob, SweepWorker

    payload = SweepWorker(SweepJob(filters=("ppf",), model_name=CLIPPED["model_name"], sweep_param="a",
                                   sweep_values=(0.5, 1.5), n_seeds=1, n_steps=300, n_particles=50))._run_sweep()
    texts = list(payload["warnings"]["ppf"].values())
    assert any("additively" in t for t in texts)
    assert any("clipped" in t and t.endswith("[a = 1.5]") for t in texts)


def test_warnings_before_a_failure_are_shown_with_it(qtbot, popups, tmp_path, capsys):
    from awesomepkf.gui.headless import run_headless
    from awesomepkf.gui.tabs.single_run import SingleRunTab

    cfg = SessionConfig(filter_name="pf", model_name=CLIPPED["model_name"], n_particles=50, overrides={"a": 100.0})
    cfg.save(tmp_path / "c.toml")
    assert run_headless(tmp_path / "c.toml", n_steps=1000) == 2
    err = capsys.readouterr().err
    assert "warning: " in err and "clipped" in err and "error: filter run failed" in err

    tab = SingleRunTab()
    qtbot.addWidget(tab)
    tab.apply_config(cfg)
    _run(qtbot, tab)
    assert "clipped" in popups.pop()


def test_headless_says_that_the_filter_has_no_smoother(tmp_path, capsys):
    from awesomepkf.gui.headless import run_headless

    SessionConfig(filter_name="pf", model_name="model_x1_y1_GordonTI_classic", n_particles=50,
                  smoother=True).save(tmp_path / "c.toml")
    assert run_headless(tmp_path / "c.toml", n_steps=20) == 0
    assert "PF has no smoother" in capsys.readouterr().err


# ---- Loading a config ----------------------------------------------------

@pytest.fixture
def window(qtbot):
    from awesomepkf.gui.main_window import MainWindow

    win = MainWindow()
    qtbot.addWidget(win)
    return win


def test_changed_config_is_reported_when_loaded(window, popups):
    window._apply_config(SessionConfig(
        filter_name="ppf", model_name=LINEAR, n_particles=5,
        overrides={"alpha": 0.1234567891, "beta": 1e-9, "nope": 1.0},
    ), "c.toml")
    (text,) = popups
    assert "n_particles: 5 in the file, 10 here" in text
    assert "beta: 1e-09 in the file, 0 here" in text
    assert "nope" in text
    assert "alpha" not in text              # rounded at the 6th decimal: not worth a popup
    assert window.statusBar().currentMessage() == "Loaded c.toml, with changes"


def test_shipped_presets_load_without_a_change(window, popups):
    for cfg in window.demo_gallery_tab._configs.values():
        window._apply_preset(cfg)
    assert popups == []


def test_unknown_model_is_refused_and_changes_nothing(window):
    before = window.single_run_tab.current_config()
    with pytest.raises(ValueError, match="no_such_model"):
        window._apply_config(SessionConfig(filter_name="ppf", model_name="no_such_model"), "c.toml")
    assert window.single_run_tab.current_config() == before


def test_bad_preset_is_reported_not_raised(window, popups):
    """An exception that leaves a slot aborts the application."""
    window._apply_preset(SessionConfig(filter_name="ppf", model_name="no_such_model"))
    assert popups == ["Load failed: Unknown model 'no_such_model'."]


def test_absent_keys_take_their_default(window, popups):
    """Not what the config loaded before had."""
    window._apply_config(SessionConfig(filter_name="ppf", model_name=LINEAR, n_particles=20, sigma_set="cpkf"), "a")
    window._apply_config(SessionConfig(filter_name="ppf", model_name=LINEAR), "b")
    assert window.single_run_tab.current_config().n_particles == 500
    window._apply_config(SessionConfig(filter_name="upkf", model_name=LINEAR), "c")
    assert window.single_run_tab.current_config().sigma_set == "wan2000"
    assert popups == []


def test_smoother_asked_from_a_filter_that_has_none_is_reported(window, popups):
    window._apply_preset(SessionConfig(filter_name="pf", model_name="model_x1_y1_GordonTI_classic",
                                       n_particles=3_000_000_000, smoother=True, joseph=True))
    (text,) = popups
    assert "smoother: PF has none" in text and "joseph" in text and "3000000000 in the file" in text
    assert window._tabs.currentWidget() is window.single_run_tab


def test_sweep_keeps_the_parameters_of_the_config(window, popups, qtbot):
    tab = window.sensitivity_tab
    window._apply_config(SessionConfig(filter_name="pkf", model_name=LINEAR, overrides={"alpha": 0.5}), "c")
    assert tab.lbl_overrides.text() == "alpha = 0.5"
    tab.spn_steps.setValue(50)
    tab.spn_seeds.setValue(1)
    tab.spn_n.setValue(2)
    tab._on_run()
    assert tab._worker._job.overrides == {"alpha": 0.5}
    qtbot.waitUntil(lambda: tab._thread is None, timeout=30_000)
    tab.cmb_model.setCurrentText("model_x2_y2_AQ_classic")
    assert tab._overrides == {}


def test_renamed_model_still_loads(window, popups):
    window._apply_config(SessionConfig(filter_name="epkf", model_name="model_x1_y1_Gordon_classic"), "c.toml")
    assert window.single_run_tab.current_config().model_name == "model_x1_y1_GordonTI_classic"


# ---- Saving --------------------------------------------------------------

def test_saved_session_can_be_run_again(qtbot, popups, tmp_path, monkeypatch):
    """N, seed and every digit of the metrics are in the folder."""
    from PyQt6.QtWidgets import QFileDialog

    from awesomepkf.gui.tabs.single_run import SingleRunTab
    from awesomepkf.gui.tabs.smoother import SmootherTab

    for tab in (SingleRunTab(), SmootherTab()):
        qtbot.addWidget(tab)
        tab.data_panel.spn_n.setValue(37)
        tab.data_panel.spn_seed.setValue(5)
        _run(qtbot, tab)
        target = tmp_path / type(tab).__name__
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, _t=target, **k: str(_t))
        tab._on_save_session()
        run = json.loads(next(target.glob("*/run.json")).read_text())
        assert (run["n_steps"], run["seed"], run["mode"]) == (37, 5, "simulation")
        again = FilterWorker(FilterJob(**run)).execute()["metrics"]["mse_total"]
        row = next(target.glob("*/metrics.csv")).read_text().splitlines()[1].split(",")
        assert float(row[1]) == again


def test_labels_come_from_the_run_not_from_the_boxes(qtbot):
    from awesomepkf.gui.tabs.smoother import SmootherTab

    tab = SmootherTab()
    qtbot.addWidget(tab)
    tab.cmb_model.setCurrentText(LINEAR)
    tab.data_panel.spn_n.setValue(20)
    tab.cmb_filter.setCurrentIndex(tab.cmb_filter.findData("pkf"))
    tab._on_run()
    tab.cmb_filter.setCurrentIndex(tab.cmb_filter.findData("upkf"))   # while it runs
    qtbot.waitUntil(lambda: tab._thread is None, timeout=30_000)
    assert _columns(tab) == ["PKF", "PKS"]


def test_save_config_takes_the_smoother_tab_when_it_is_open(window, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QFileDialog

    from awesomepkf.gui.session import load_config

    tab = window.smoother_tab
    tab.cmb_filter.setCurrentIndex(tab.cmb_filter.findData("upkf"))
    window._tabs.setCurrentWidget(tab)
    target = tmp_path / "c.toml"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(target), ""))
    window._on_save_config()
    assert load_config(target) == tab.current_config()


def test_missing_metric_is_an_empty_cell(qtbot):
    from awesomepkf.gui.widgets.metrics_table import MetricsTable

    table = MetricsTable()
    qtbot.addWidget(table)
    table.set_results({"PKS": {"mse_total": 1 / 3, "nis_mean": "na"}})
    assert table.to_csv_text().splitlines()[1:] == [f"mse_total,{1 / 3!r}", "mae_total,", "nees_mean,", "nis_mean,"]


# ---- No crash ------------------------------------------------------------

def test_log_sweep_without_a_result_can_be_drawn(qtbot, popups):
    from awesomepkf.gui.tabs.sensitivity import SensitivityTab

    tab = SensitivityTab()
    qtbot.addWidget(tab)
    tab.cmb_model.setCurrentText(LINEAR)
    tab.cmb_scale.setCurrentText("log")
    tab.cmb_param.setCurrentText("no_such_parameter")
    tab.spn_seeds.setValue(1)
    tab._on_run()
    qtbot.waitUntil(lambda: tab._thread is None, timeout=30_000)
    assert "Some runs failed" in popups.pop()
    for canvas in (tab.canvas_mse, tab.canvas_nees):
        canvas.canvas.draw()                # raised ValueError, and "Save PNG" aborted the window


def test_error_in_an_action_shows_a_message(popups):
    from awesomepkf.gui.app import _show_exception

    _show_exception(PermissionError, PermissionError("read-only folder"), None)
    assert popups == ["Error: PermissionError: read-only folder"]
