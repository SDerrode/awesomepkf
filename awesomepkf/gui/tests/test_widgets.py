"""Construction smoke tests for the reusable widgets."""

from __future__ import annotations


def test_filter_picker_constructs(qtbot):
    from awesomepkf.gui.widgets.filter_picker import FilterPicker

    w = FilterPicker()
    qtbot.addWidget(w)
    assert w.cmb_filter.count() >= 6
    assert w.cmb_model.count() > 0
    # Sigma + particles enabled state depends on default filter.
    # Default is the first filter alphabetically — make sure it doesn't crash.
    w.set_filter("upkf")
    assert w.cmb_sigma.isEnabled()
    assert not w.spn_particles.isEnabled()
    w.set_filter("ppf")
    assert not w.cmb_sigma.isEnabled()
    assert w.spn_particles.isEnabled()


def test_data_source_panel_constructs(qtbot):
    from awesomepkf.gui.widgets.data_source_panel import DataSourcePanel

    w = DataSourcePanel()
    qtbot.addWidget(w)
    assert w.mode() == DataSourcePanel.MODE_SIMULATION
    assert w.n_steps() == 1000
    w.rad_load.setChecked(True)
    assert w.mode() == DataSourcePanel.MODE_FILE
    assert w.n_steps() is None
    assert w.file_path() is None  # no path entered


def test_metrics_table_export(qtbot):
    from awesomepkf.gui.widgets.metrics_table import MetricsTable

    w = MetricsTable()
    qtbot.addWidget(w)
    w.set_results({
        "EPKF": {"mse_total": 0.0360, "mae_total": 0.1493, "nees_mean": 1.0747, "nis_mean": 0.9554},
        "UPKF": {"mse_total": 0.0360, "mae_total": 0.1493, "nees_mean": 1.0747, "nis_mean": 0.9554},
    })
    csv = w.to_csv_text()
    assert "metric,EPKF,UPKF" in csv
    assert "mse_total,0.0360,0.0360" in csv
    tex = w.to_latex()
    assert r"\toprule" in tex and r"\bottomrule" in tex
    assert "EPKF" in tex and "UPKF" in tex


def test_mpl_canvas_constructs(qtbot):
    from awesomepkf.gui.widgets.mpl_canvas import MplCanvas

    w = MplCanvas()
    qtbot.addWidget(w)
    assert w.fig is not None
    ax = w.add_subplot(1, 1, 1)
    ax.plot([0, 1, 2], [0, 1, 4])
    w.draw()
