"""Shared fixtures for GUI tests.

The tests run headless via the offscreen Qt platform; we set the env var
*before* PyQt6 is imported, since QPA is locked at first import.
"""

from __future__ import annotations

import os

# Force the offscreen Qt platform — must happen before *any* PyQt6 import.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# Headless matplotlib backend just in case a test forgets it.
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib as mpl

mpl.use("Agg")

import pytest


@pytest.fixture(autouse=True)
def _qt_app(qtbot):
    """Make sure a QApplication exists for every GUI test."""
    return qtbot
