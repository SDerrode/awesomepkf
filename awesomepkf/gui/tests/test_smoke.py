"""End-to-end smoke tests — open MainWindow, switch tabs, load a preset."""

from __future__ import annotations

import pytest


def test_main_window_constructs(qtbot):
    from awesomepkf.gui.main_window import MainWindow

    win = MainWindow()
    qtbot.addWidget(win)
    # 5 tabs including the smoother workflow.
    assert win._tabs.count() == 5
    titles = {win._tabs.tabText(i) for i in range(win._tabs.count())}
    assert {"Single Run", "Smoother", "Comparison", "Sensitivity", "Demo Gallery"} <= titles


def test_preset_load_into_single_run(qtbot):
    from awesomepkf.gui.main_window import MainWindow

    win = MainWindow()
    qtbot.addWidget(win)

    gallery = win.demo_gallery_tab
    assert gallery.list_w.count() >= 5

    # Pick the first preset and load it.
    gallery.list_w.setCurrentRow(0)
    label = gallery.list_w.currentItem().text()
    cfg = gallery._configs[label]
    gallery._on_load()

    # MainWindow should have switched to Single Run with the preset config.
    assert win._tabs.currentWidget() is win.single_run_tab
    sr = win.single_run_tab
    assert sr.filter_picker.filter_name() == cfg.filter_name
    assert sr.filter_picker.model_name()  == cfg.model_name


def test_save_then_load_via_main_window(qtbot, tmp_path, monkeypatch):
    """Save the current Single Run config to TOML, then re-load it via the same path."""
    from awesomepkf.gui.main_window import MainWindow
    from awesomepkf.gui.session import load_config

    win = MainWindow()
    qtbot.addWidget(win)
    cfg = win.single_run_tab.current_config()
    target = tmp_path / "saved.toml"
    cfg.save(target)

    reloaded = load_config(target)
    assert reloaded == cfg


def _start_sweep(win):
    s = win.sensitivity_tab
    s.cmb_model.setCurrentText("model_x1_y1_pairwise")
    s.spn_steps.setValue(500)
    s.spn_seeds.setValue(20)
    s._on_run()
    return s


def test_cancel_frees_the_sensitivity_tab(qtbot):
    from awesomepkf.gui.main_window import MainWindow

    win = MainWindow()
    qtbot.addWidget(win)
    s = _start_sweep(win)
    s._on_cancel()
    qtbot.waitUntil(lambda: s._thread is None, timeout=30_000)
    assert s.btn_run.isEnabled()


def test_close_during_a_run_stops_the_thread(qtbot):
    """Closing mid-run used to destroy a running QThread (SIGABRT)."""
    from awesomepkf.gui.main_window import MainWindow

    win = MainWindow()
    qtbot.addWidget(win)
    s = _start_sweep(win)
    thread = s._thread
    assert thread.isRunning()
    win.close()
    assert not thread.isRunning()


def test_sweep_reports_dim_x_and_partial_failures(qtbot):
    """NEES reference = dim_x; the error summary counts the failed runs."""
    from awesomepkf.gui.workers.sweep_worker import SweepJob, SweepWorker

    job = SweepJob(filters=("pkf", "pf"), model_name="model_x2_y2_AQ_classic",
                   sweep_param="alpha", sweep_values=(0.5,), n_seeds=2, n_steps=10,
                   n_particles=50)
    out: list[dict] = []
    worker = SweepWorker(job)
    worker.finished.connect(out.append)
    worker.run()
    assert out[0]["dim_x"] == 2
    assert out[0]["errors"]["pf"].startswith("2 of 2 runs failed.")


def test_n_particles_sweep_values_are_distinct_integers(qtbot):
    from awesomepkf.gui.tabs.sensitivity import SensitivityTab

    s = SensitivityTab()
    qtbot.addWidget(s)
    s.cmb_param.setCurrentText("n_particles")
    s.spn_start.setValue(10)
    s.spn_stop.setValue(12)
    s.spn_n.setValue(5)
    assert s._make_values() == (10.0, 11.0, 12.0)
    s.spn_start.setValue(0.01)
    with pytest.raises(ValueError, match=">= 1"):
        s._make_values()


def test_comparison_preset_resets_edited_parameters(qtbot):
    """Loading a preset on the same model must drop the user's earlier edits."""
    from awesomepkf.gui.session import SessionConfig
    from awesomepkf.gui.tabs.comparison import ComparisonTab

    t = ComparisonTab()
    qtbot.addWidget(t)
    cfg = SessionConfig(filter_name="pkf", model_name="model_x1_y1_AQ_classic")
    t.apply_config(cfg)
    t.param_panel._spinboxes["alpha"].setValue(0.123)
    t.apply_config(cfg)
    assert t.param_panel.overrides() == {}


def test_save_session_writes_the_config_of_the_run(qtbot, tmp_path, monkeypatch):
    """Editing widgets after a run must not change the saved config."""
    from PyQt6.QtWidgets import QFileDialog, QMessageBox

    from awesomepkf.gui.session import load_config
    from awesomepkf.gui.tabs.single_run import SingleRunTab

    t = SingleRunTab()
    qtbot.addWidget(t)
    t.data_panel.spn_n.setValue(20)
    t._on_run()
    qtbot.waitUntil(lambda: t._thread is None, timeout=30_000)
    model_run = t._last_config.model_name
    t.filter_picker.set_model("model_x2_y2_AQ_classic" if model_run != "model_x2_y2_AQ_classic"
                              else "model_x1_y1_AQ_classic")
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(tmp_path))
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    t._on_save_session()
    saved = next(tmp_path.glob("*/config.toml"))
    assert load_config(saved).model_name == model_run
