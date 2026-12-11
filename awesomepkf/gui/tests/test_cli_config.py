"""Tests for the headless ``--config`` flow and ``run_filter --config``."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest


def _write_config(path: Path, body: str) -> None:
    path.write_text(body)


def test_headless_runs_pkf(tmp_path, capsys):
    """``awesomepkf.gui --config foo.toml --no-gui`` should run and print metrics."""
    from awesomepkf.gui.headless import run_headless

    cfg = tmp_path / "pkf.toml"
    _write_config(cfg, """\
[filter]
name = "pkf"

[model]
name = "model_x1_y1_AQ_classic"
""")
    rc = run_headless(cfg, n_steps=20, seed=0)
    out = capsys.readouterr().out
    assert rc == 0
    assert "PKF on model_x1_y1_AQ_classic" in out
    assert "mse_total" in out


def test_headless_invalid_filter(tmp_path, capsys):
    from awesomepkf.gui.headless import run_headless

    cfg = tmp_path / "bad.toml"
    cfg.write_text("[filter]\nname = \"not_a_filter\"\n[model]\nname = \"x\"\n")
    rc = run_headless(cfg, n_steps=10, seed=0)
    err = capsys.readouterr().err
    assert rc != 0
    assert "cannot load" in err or "Unknown filter" in err


def test_run_filter_accepts_config(tmp_path, monkeypatch):
    """``python -m awesomepkf.run_filter pkf --config foo.toml --N 20`` round-trip."""
    cfg = tmp_path / "cfg.toml"
    _write_config(cfg, """\
[filter]
name = "pkf"

[model]
name = "model_x1_y1_AQ_classic"

[model.overrides]
alpha = 0.123
""")
    argv = ["awesomepkf.run_filter", "--config", str(cfg), "--N", "20"]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.chdir(tmp_path)

    from awesomepkf.run_filter import run

    # Should not raise.
    run("pkf")


def test_run_filter_config_filter_mismatch_raises(tmp_path, monkeypatch):
    """Config that names a different filter than the dispatcher must error."""
    cfg = tmp_path / "epkf.toml"
    _write_config(cfg, """\
[filter]
name = "epkf"

[model]
name = "model_x1_y1_pairwise"
""")
    monkeypatch.setattr(sys, "argv", ["awesomepkf.run_filter", "--config", str(cfg), "--N", "10"])

    from awesomepkf.run_filter import run

    with pytest.raises(SystemExit):
        run("pkf")


def test_headless_runs_the_smoother_when_asked(tmp_path, capsys):
    from awesomepkf.gui.headless import run_headless

    cfg = tmp_path / "pks.toml"
    cfg.write_text('[filter]\nname = "pkf"\nsmoother = true\n[model]\nname = "model_x1_y1_AQ_classic"\n')
    assert run_headless(cfg, n_steps=20, seed=0) == 0
    assert "=== PKS on model_x1_y1_AQ_classic" in capsys.readouterr().out
