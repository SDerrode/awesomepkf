"""Demo Gallery — clickable preset list that loads a SessionConfig into Single Run."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from awesomepkf.gui.session import SessionConfig, load_config

PRESETS_DIR = Path(__file__).resolve().parent.parent / "presets"


class DemoGalleryTab(QWidget):
    """Show bundled preset .toml files as a list; emit ``preset_loaded(SessionConfig)``."""

    preset_loaded = pyqtSignal(SessionConfig)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self.lbl_intro = QLabel(
            "Pick a preset and press <b>Load into Single Run</b>. "
            "Each preset is a small .toml file that pre-fills the filter, "
            "model, and parameter overrides."
        )
        self.lbl_intro.setWordWrap(True)

        self.list_w = QListWidget()
        self._configs: dict[str, SessionConfig] = {}
        self._refresh()

        self.btn_load = QPushButton("Load into Single Run")
        self.btn_load.clicked.connect(self._on_load)
        self.btn_refresh = QPushButton("Refresh")
        self.btn_refresh.clicked.connect(self._refresh)

        bot = QHBoxLayout()
        bot.addWidget(self.btn_load)
        bot.addWidget(self.btn_refresh)
        bot.addStretch(1)

        self.lbl_detail = QLabel("")
        self.lbl_detail.setStyleSheet("color: gray;")
        self.list_w.currentItemChanged.connect(self._on_selection_changed)

        layout = QVBoxLayout(self)
        layout.addWidget(self.lbl_intro)
        layout.addWidget(self.list_w, 1)
        layout.addWidget(self.lbl_detail)
        layout.addLayout(bot)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _refresh(self) -> None:
        self.list_w.clear()
        self._configs.clear()
        if not PRESETS_DIR.is_dir():
            return
        for path in sorted(PRESETS_DIR.glob("*.toml")):
            try:
                cfg = load_config(path)
            except Exception:
                continue
            display = cfg.label or path.stem
            self._configs[display] = cfg
            QListWidgetItem(display, self.list_w)
        if self.list_w.count() > 0:
            self.list_w.setCurrentRow(0)

    def _on_selection_changed(self, current, _previous) -> None:
        if current is None:
            self.lbl_detail.setText("")
            return
        cfg = self._configs.get(current.text())
        if cfg is None:
            self.lbl_detail.setText("")
            return
        details = [
            f"Filter: <b>{cfg.filter_name.upper()}</b>",
            f"Model: <code>{cfg.model_name}</code>",
        ]
        if cfg.sigma_set:
            details.append(f"Sigma set: {cfg.sigma_set}")
        if cfg.n_particles:
            details.append(f"Particles: {cfg.n_particles}")
        if cfg.overrides:
            ov = ", ".join(f"{k}={v}" for k, v in cfg.overrides.items())
            details.append(f"Overrides: {ov}")
        self.lbl_detail.setText(" — ".join(details))

    def _on_load(self) -> None:
        item = self.list_w.currentItem()
        if item is None:
            return
        cfg = self._configs.get(item.text())
        if cfg is not None:
            self.preset_loaded.emit(cfg)
