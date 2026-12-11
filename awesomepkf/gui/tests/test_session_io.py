"""Tests for SessionConfig save / load TOML round-trip."""

from __future__ import annotations

import pytest

from awesomepkf.gui.session import SessionConfig, load_config, save_config


def test_round_trip_minimal(tmp_path):
    cfg = SessionConfig(filter_name="pkf", model_name="model_x1_y1_AQ_classic")
    path = tmp_path / "cfg.toml"
    save_config(cfg, path)
    loaded = load_config(path)
    assert loaded == cfg


def test_round_trip_with_overrides(tmp_path):
    cfg = SessionConfig(
        filter_name="upkf",
        model_name="model_x1_y1_pairwise",
        sigma_set="wan2000",
        n_particles=None,
        overrides={"alpha": 0.5, "beta": 1.5},
        label="Custom UPKF",
    )
    path = tmp_path / "cfg.toml"
    save_config(cfg, path)
    text = path.read_text()
    assert "wan2000" in text
    assert "alpha" in text and "0.5" in text

    loaded = load_config(path)
    assert loaded.filter_name == "upkf"
    assert loaded.model_name  == "model_x1_y1_pairwise"
    assert loaded.sigma_set   == "wan2000"
    assert loaded.overrides   == {"alpha": 0.5, "beta": 1.5}
    assert loaded.label       == "Custom UPKF"


def test_unknown_filter_rejected():
    with pytest.raises(ValueError, match="Unknown filter"):
        SessionConfig(filter_name="not_a_filter", model_name="model_x1_y1_AQ_classic")


def test_load_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.toml")


def test_negative_particles_rejected():
    with pytest.raises(ValueError, match="n_particles"):
        SessionConfig(
            filter_name="ppf",
            model_name="model_x1_y1_pairwise",
            n_particles=-1,
        )


def test_bundled_presets_load():
    """All bundled presets must parse without error."""
    from awesomepkf.gui.tabs.demo_gallery import PRESETS_DIR

    presets = list(PRESETS_DIR.glob("*.toml"))
    assert len(presets) >= 5, f"expected ≥5 presets, found {len(presets)}"
    for p in presets:
        cfg = load_config(p)
        assert cfg.filter_name
        assert cfg.model_name
        assert cfg.label


def test_bundled_presets_run_headless(capsys):
    """Every preset runs end to end (filter, then smoother when it asks for one)."""
    from awesomepkf.gui.headless import run_headless
    from awesomepkf.gui.smoother_mapping import SMOOTHER_MAP
    from awesomepkf.gui.tabs.demo_gallery import PRESETS_DIR

    for p in sorted(PRESETS_DIR.glob("*.toml")):
        cfg = load_config(p)
        assert run_headless(p, n_steps=10, seed=0) == 0, p.name
        out = capsys.readouterr().out
        if cfg.smoother:
            assert f"=== {SMOOTHER_MAP[cfg.filter_name].smoother_acronym} on" in out, p.name
