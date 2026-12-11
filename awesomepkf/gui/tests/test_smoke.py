"""End-to-end smoke tests — open MainWindow, switch tabs, load a preset."""

from __future__ import annotations


def test_main_window_constructs(qtbot):
    from prg.gui.main_window import MainWindow

    win = MainWindow()
    qtbot.addWidget(win)
    # 5 tabs including the smoother workflow.
    assert win._tabs.count() == 5
    titles = {win._tabs.tabText(i) for i in range(win._tabs.count())}
    assert {"Single Run", "Smoother", "Comparison", "Sensitivity", "Demo Gallery"} <= titles


def test_preset_load_into_single_run(qtbot):
    from prg.gui.main_window import MainWindow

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
    from prg.gui.main_window import MainWindow
    from prg.gui.session import load_config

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
