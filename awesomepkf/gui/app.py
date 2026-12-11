"""QApplication factory and GUI entry point."""

from __future__ import annotations

import sys
from pathlib import Path

from PyQt6.QtCore import QCoreApplication
from PyQt6.QtWidgets import QApplication

ORG_NAME = "awesomepkf"
APP_NAME = "awesomepkf-gui"


def _ensure_app() -> QApplication:
    """Return the running QApplication, creating one if needed.

    Useful for tests that spin up multiple windows in the same process.
    """
    app = QCoreApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
        app.setOrganizationName(ORG_NAME)
        app.setApplicationName(APP_NAME)
    return app  # type: ignore[return-value]


def run_gui(initial_config: Path | None = None) -> int:
    """Launch the GUI; optionally pre-load a TOML config.

    Returns the application exit code.
    """
    app = _ensure_app()

    # Local import to keep ``--no-gui`` cheap on headless machines.
    from awesomepkf.gui.main_window import MainWindow

    win = MainWindow(initial_config=initial_config)
    win.show()
    return app.exec()
