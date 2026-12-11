"""Data source picker — simulate (N + seed) or load from CSV (Y-only allowed)."""

from __future__ import annotations

from pathlib import Path
from random import randint

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QButtonGroup,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)


class DataSourcePanel(QGroupBox):
    """Lets the user pick the data source: simulation or CSV file."""

    config_changed = pyqtSignal()

    MODE_SIMULATION = "simulation"
    MODE_FILE       = "from_file"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Data source", parent)

        self.rad_simulate = QRadioButton("Simulate")
        self.rad_load     = QRadioButton("Load from file")
        self.rad_simulate.setChecked(True)

        self._group = QButtonGroup(self)
        self._group.addButton(self.rad_simulate, 0)
        self._group.addButton(self.rad_load, 1)

        # ── Simulation page ────────────────────────────────────────────
        self.spn_n = QSpinBox()
        self.spn_n.setRange(1, 1_000_000)
        self.spn_n.setValue(1000)
        self.spn_n.setSingleStep(100)

        self.spn_seed = QSpinBox()
        self.spn_seed.setRange(0, 2**31 - 1)
        self.spn_seed.setValue(42)

        self.btn_random_seed = QPushButton("🎲")
        self.btn_random_seed.setFixedWidth(36)
        self.btn_random_seed.setToolTip("Pick a random seed.")

        seed_row = QHBoxLayout()
        seed_row.addWidget(self.spn_seed)
        seed_row.addWidget(self.btn_random_seed)
        seed_w = QWidget()
        seed_w.setLayout(seed_row)

        sim_form = QFormLayout()
        sim_form.addRow("N steps:", self.spn_n)
        sim_form.addRow("Seed:", seed_w)
        sim_w = QWidget()
        sim_w.setLayout(sim_form)

        # ── File page ──────────────────────────────────────────────────
        self.le_path = QLineEdit()
        self.le_path.setPlaceholderText("Path to CSV (Y or X+Y columns)")
        self.btn_browse = QPushButton("Browse…")
        path_row = QHBoxLayout()
        path_row.addWidget(self.le_path, 1)
        path_row.addWidget(self.btn_browse)
        path_w = QWidget()
        path_w.setLayout(path_row)

        self.lbl_y_only = QLabel(
            "Note: Y-only files are accepted; metrics requiring ground truth "
            "(MSE / MAE / NEES) will be unavailable."
        )
        self.lbl_y_only.setWordWrap(True)
        self.lbl_y_only.setStyleSheet("color: gray; font-size: 11px;")

        file_layout = QVBoxLayout()
        file_layout.addWidget(path_w)
        file_layout.addWidget(self.lbl_y_only)
        file_w = QWidget()
        file_w.setLayout(file_layout)

        # ── Stack & assembly ───────────────────────────────────────────
        self._stack = QStackedWidget()
        self._stack.addWidget(sim_w)
        self._stack.addWidget(file_w)

        outer = QVBoxLayout(self)
        rad_row = QHBoxLayout()
        rad_row.addWidget(self.rad_simulate)
        rad_row.addWidget(self.rad_load)
        rad_row.addStretch(1)
        outer.addLayout(rad_row)
        outer.addWidget(self._stack)

        # Wire signals
        self._group.idToggled.connect(self._on_mode_toggled)
        self.spn_n.valueChanged.connect(self.config_changed.emit)
        self.spn_seed.valueChanged.connect(self.config_changed.emit)
        self.le_path.textChanged.connect(self.config_changed.emit)
        self.btn_random_seed.clicked.connect(self._on_random_seed)
        self.btn_browse.clicked.connect(self._on_browse)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def mode(self) -> str:
        return self.MODE_SIMULATION if self.rad_simulate.isChecked() else self.MODE_FILE

    def n_steps(self) -> int | None:
        return int(self.spn_n.value()) if self.mode() == self.MODE_SIMULATION else None

    def seed(self) -> int:
        return int(self.spn_seed.value())

    def file_path(self) -> Path | None:
        if self.mode() != self.MODE_FILE:
            return None
        text = self.le_path.text().strip()
        return Path(text) if text else None

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _on_mode_toggled(self, idx: int, checked: bool) -> None:
        if not checked:
            return
        self._stack.setCurrentIndex(idx)
        self.config_changed.emit()

    def _on_random_seed(self) -> None:
        self.spn_seed.setValue(randint(1, 2**31 - 1))

    def _on_browse(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(
            self, "Select data CSV", "", "CSV files (*.csv);;All files (*)",
        )
        if path_str:
            self.le_path.setText(path_str)
