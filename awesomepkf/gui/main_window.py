"""Top-level :class:`MainWindow` with one ``QTabWidget``."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PyQt6.QtCore import QSettings, QSize
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import (
    QFileDialog,
    QMainWindow,
    QMessageBox,
    QStatusBar,
    QTabWidget,
)

from awesomepkf.gui import __version__
from awesomepkf.gui.app import APP_NAME, ORG_NAME
from awesomepkf.gui.session import SessionConfig, load_config
from awesomepkf.gui.smoother_mapping import SMOOTHER_MAP
from awesomepkf.gui.tabs.comparison import ComparisonTab
from awesomepkf.gui.tabs.demo_gallery import DemoGalleryTab
from awesomepkf.gui.tabs.sensitivity import SensitivityTab
from awesomepkf.gui.tabs.single_run import SingleRunTab
from awesomepkf.gui.tabs.smoother import SmootherTab
from awesomepkf.models.nonlinear import _DEPRECATED_NAMES


class MainWindow(QMainWindow):
    def __init__(self, initial_config: Path | None = None) -> None:
        super().__init__()
        self.setWindowTitle(f"awesomepkf — Pairwise Kalman Filter GUI  v{__version__}")
        self._settings = QSettings(ORG_NAME, APP_NAME)

        # ── Tabs ────────────────────────────────────────────────────────────
        self._tabs = QTabWidget(self)
        self.single_run_tab = SingleRunTab(self)
        self.smoother_tab = SmootherTab(self)
        self.comparison_tab = ComparisonTab(self)
        self.sensitivity_tab = SensitivityTab(self)
        self.demo_gallery_tab = DemoGalleryTab(self)

        self._tabs.addTab(self.single_run_tab, "Single Run")
        self._tabs.addTab(self.smoother_tab, "Smoother")
        self._tabs.addTab(self.comparison_tab, "Comparison")
        self._tabs.addTab(self.sensitivity_tab, "Sensitivity")
        self._tabs.addTab(self.demo_gallery_tab, "Demo Gallery")
        self.setCentralWidget(self._tabs)

        # Demo Gallery → Single Run wiring
        self.demo_gallery_tab.preset_loaded.connect(self._apply_preset)

        # ── Menu ────────────────────────────────────────────────────────────
        self._build_menu()

        # ── Status bar ──────────────────────────────────────────────────────
        self.setStatusBar(QStatusBar(self))
        self.statusBar().showMessage("Ready")

        # ── Restore geometry ────────────────────────────────────────────────
        self._restore_geometry()

        # ── Optional pre-load ───────────────────────────────────────────────
        if initial_config is not None:
            try:
                self._apply_config(load_config(initial_config), str(initial_config))
            except Exception as exc:
                QMessageBox.warning(
                    self, "Config load failed",
                    f"Could not load {initial_config}:\n{exc}",
                )

    # ------------------------------------------------------------------
    # Menu / actions
    # ------------------------------------------------------------------

    def _build_menu(self) -> None:
        bar = self.menuBar()
        file_menu = bar.addMenu("&File")

        act_load = QAction("&Load config…", self)
        act_load.setShortcut("Ctrl+O")
        act_load.triggered.connect(self._on_load_config)
        file_menu.addAction(act_load)

        act_save = QAction("&Save config…", self)
        act_save.setShortcut("Ctrl+S")
        act_save.triggered.connect(self._on_save_config)
        file_menu.addAction(act_save)

        file_menu.addSeparator()

        act_quit = QAction("&Quit", self)
        act_quit.setShortcut("Ctrl+Q")
        act_quit.triggered.connect(self.close)
        file_menu.addAction(act_quit)

        help_menu = bar.addMenu("&Help")
        act_about = QAction("&About", self)
        act_about.triggered.connect(self._on_about)
        help_menu.addAction(act_about)

    def _on_load_config(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(
            self, "Load config", "", "TOML files (*.toml)",
        )
        if not path_str:
            return
        try:
            self._apply_config(load_config(Path(path_str)), path_str)
        except Exception as exc:
            QMessageBox.critical(self, "Load failed", str(exc))

    def _apply_config(self, cfg: SessionConfig, source: str) -> None:
        """Put ``cfg`` in every tab, show Single Run, and say what the widgets could not take."""
        cfg = replace(cfg, model_name=_DEPRECATED_NAMES.get(cfg.model_name, cfg.model_name))
        # A key that the file does not give takes its default, not what the last config left.
        filled = replace(cfg, sigma_set=cfg.sigma_set or "wan2000",
                         n_particles=min(cfg.n_particles or 500, 100_000))
        self.single_run_tab.apply_config(filled)   # first: it refuses an unknown name
        self.smoother_tab.apply_config(filled)
        self.comparison_tab.apply_config(filled)
        # It has no parameter boxes: give it the values that Single Run took.
        used = self.single_run_tab.current_config().overrides
        self.sensitivity_tab.apply_config(replace(filled, overrides=used))
        self._tabs.setCurrentWidget(self.single_run_tab)
        self.statusBar().showMessage(f"Loaded {source}")
        lost = self.single_run_tab.config_differences(cfg)
        if lost:
            self.statusBar().showMessage(f"Loaded {source}, with changes")
            QMessageBox.warning(
                self, "Config changed",
                f"Run will not use exactly what is in {source}:\n\n"
                + "\n".join(f"  • {text}" for text in lost),
            )

    def _on_save_config(self) -> None:
        # Comparison and Sensitivity hold several filters: no single config to save there.
        tab = self.smoother_tab if self._tabs.currentWidget() is self.smoother_tab else self.single_run_tab
        cfg = tab.current_config()
        path_str, _ = QFileDialog.getSaveFileName(
            self, "Save config", "config.toml", "TOML files (*.toml)",
        )
        if not path_str:
            return
        try:
            cfg.save(Path(path_str))
        except Exception as exc:
            QMessageBox.critical(self, "Save failed", str(exc))
            return
        self.statusBar().showMessage(f"Saved {path_str}")

    def _on_about(self) -> None:
        QMessageBox.about(
            self, "About awesomepkf",
            f"<b>awesomepkf GUI</b> v{__version__}<br><br>"
            "Pairwise Kalman Filter (PKF) and variants — "
            "linear and nonlinear state estimation.<br><br>"
            "© Stéphane Derrode — AGPL-3.0",
        )

    def _apply_preset(self, cfg: SessionConfig) -> None:
        try:
            self._apply_config(cfg, f"preset: {cfg.label}")
        except Exception as exc:   # an exception that leaves a slot aborts the process
            QMessageBox.critical(self, "Load failed", str(exc))
            return
        # If the preset explicitly asks for the smoother, jump to the
        # Smoother tab; otherwise land on Single Run (legacy behaviour).
        has_smoother = cfg.smoother and cfg.filter_name in SMOOTHER_MAP
        target = self.smoother_tab if has_smoother else self.single_run_tab
        self._tabs.setCurrentWidget(target)

    # ------------------------------------------------------------------
    # Geometry persistence
    # ------------------------------------------------------------------

    def _restore_geometry(self) -> None:
        size = self._settings.value("MainWindow/size", QSize(1100, 720), type=QSize)
        self.resize(size)
        pos = self._settings.value("MainWindow/pos", None)
        if pos is not None:
            self.move(pos)

    def closeEvent(self, ev) -> None:
        # Destroying a running QThread aborts the process: cancel, then wait.
        # shortcut: a filter is not interrupted mid-run, so closing can block
        # until the current run ends; upgrade to a per-step cancel if runs get long.
        tabs = (self.single_run_tab, self.smoother_tab, self.comparison_tab, self.sensitivity_tab)
        for tab in tabs:
            if tab._worker is not None:
                tab._on_cancel()
        for tab in tabs:
            if tab._thread is not None:
                tab._thread.quit()
                tab._thread.wait()
        self._settings.setValue("MainWindow/size", self.size())
        self._settings.setValue("MainWindow/pos", self.pos())
        super().closeEvent(ev)
