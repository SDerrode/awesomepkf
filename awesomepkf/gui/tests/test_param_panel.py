"""ParamPanel tests — model loading, override extraction, override application."""

from __future__ import annotations


def test_loads_linear_model(qtbot):
    from awesomepkf.gui.widgets.param_panel import ParamPanel

    w = ParamPanel()
    qtbot.addWidget(w)
    w.load_model("model_x1_y1_AQ_classic")
    # Linear models always carry alpha/beta/kappa.
    assert "alpha" in w._spinboxes
    assert "beta"  in w._spinboxes
    assert "kappa" in w._spinboxes


def test_loads_nonlinear_model(qtbot):
    from awesomepkf.gui.widgets.param_panel import ParamPanel

    w = ParamPanel()
    qtbot.addWidget(w)
    w.load_model("model_x1_y1_pairwise")
    assert len(w._spinboxes) >= 1


def test_overrides_only_changed_fields(qtbot):
    from awesomepkf.gui.widgets.param_panel import ParamPanel

    w = ParamPanel()
    qtbot.addWidget(w)
    w.load_model("model_x1_y1_AQ_classic")
    # No edits → no overrides.
    assert w.overrides() == {}
    # Edit alpha only.
    w._spinboxes["alpha"].setValue(0.123456)
    assert w.overrides() == {"alpha": 0.123456}


def test_apply_overrides_round_trip(qtbot):
    from awesomepkf.gui.widgets.param_panel import ParamPanel

    w = ParamPanel()
    qtbot.addWidget(w)
    w.load_model("model_x1_y1_AQ_classic")
    w.apply_overrides({"alpha": 0.7, "kappa": 1.5, "not_a_field": 99.0})
    out = w.overrides()
    assert out["alpha"] == 0.7
    assert out["kappa"] == 1.5
    assert "not_a_field" not in out


def test_unknown_model_shows_error(qtbot):
    from awesomepkf.gui.widgets.param_panel import ParamPanel

    w = ParamPanel()
    qtbot.addWidget(w)
    # Should not raise — error rendered as label.
    w.load_model("model_does_not_exist")
    assert w._spinboxes == {}


def test_untouched_panel_gives_no_override_for_tiny_defaults(qtbot):
    """R_MIN=1e-8 shows as 0.000000: an untouched panel must not send R_MIN=0."""
    from awesomepkf.gui.widgets.param_panel import ParamPanel

    w = ParamPanel()
    qtbot.addWidget(w)
    w.load_model("model_x2_y1_classic")
    assert w.overrides() == {}
