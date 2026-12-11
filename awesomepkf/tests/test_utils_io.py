"""Tests for utility I/O helpers."""

from __future__ import annotations

import pytest

from awesomepkf.utils.io import read_unknown_file


def test_read_unknown_file_rejects_invalid_nrows_detect(tmp_path) -> None:
    data_file = tmp_path / "sample.csv"
    data_file.write_text("Y0\n1.0\n", encoding="utf-8")

    with pytest.raises(ValueError, match="nrows_detect must be an integer >= 1"):
        read_unknown_file(str(data_file), nrows_detect=0)


def test_file_data_generator_picks_columns_by_name(tmp_path) -> None:
    # A time column and Y before X used to shift every value into the wrong slot.
    from awesomepkf.utils.io import file_data_generator

    f = tmp_path / "d.csv"
    f.write_text("t,Y0,X0,X1\n0,10.0,1.0,2.0\n1,11.0,3.0,4.0\n", encoding="utf-8")
    steps = list(file_data_generator(str(f), dim_x=2, dim_y=1))
    k, x, y = steps[1]
    assert k == 1 and x.ravel().tolist() == [3.0, 4.0] and y.ravel().tolist() == [11.0]

    f.write_text("t,Y0\n0,10.0\n", encoding="utf-8")
    k, x, y = next(file_data_generator(str(f), dim_x=2, dim_y=1))
    assert x is None and y.ravel().tolist() == [10.0]


def test_optional_chardet_and_rich_fallbacks(monkeypatch, capsys) -> None:
    """rich and chardet are optional: plain text and latin-1 / UTF-8 guesses without them."""
    import sys

    from awesomepkf.utils import display
    from awesomepkf.utils.io import _guess_encoding

    monkeypatch.setitem(sys.modules, "chardet", None)   # import chardet -> ImportError
    monkeypatch.setitem(sys.modules, "rich", None)
    monkeypatch.setitem(sys.modules, "rich.table", None)
    monkeypatch.setitem(sys.modules, "rich.text", None)
    monkeypatch.setitem(sys.modules, "rich.console", None)
    monkeypatch.setattr(display, "_console", None)

    assert _guess_encoding("état".encode()) == "utf-8"
    assert _guess_encoding("état".encode()[:-1] + "é".encode()[:1]) == "utf-8"  # cut last char
    assert _guess_encoding("état".encode("latin-1")) == "latin-1"
    display.rich_show_fields({"a": 1.23456}, title="T")
    assert "a: 1.2346" in capsys.readouterr().out
