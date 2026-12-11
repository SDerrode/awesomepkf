"""Filter / model / sigma-set / particle-count selectors."""

from __future__ import annotations

from prg.base_classes.filter_specs import FILTER_SPECS
from prg.classes.sigma_points_set import SigmaPointsSet
from prg.gui.smoother_mapping import FILTER_SUPPORTS_SMOOTHER, supports_joseph
from prg.models.linear import ModelFactoryLinear
from prg.models.nonlinear import ModelFactoryNonLinear
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QSpinBox,
    QWidget,
)


class FilterPicker(QGroupBox):
    """Group of combo boxes that drive a single filter setup."""

    config_changed = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Filter & model", parent)

        self.cmb_filter = QComboBox()
        self.cmb_filter.addItems(sorted(FILTER_SPECS))

        self.cmb_model = QComboBox()
        self._refresh_model_list()

        self.cmb_sigma = QComboBox()
        self.cmb_sigma.addItems(sorted(SigmaPointsSet.registry))
        # Default to wan2000 if present (matches paper).
        if "wan2000" in SigmaPointsSet.registry:
            self.cmb_sigma.setCurrentText("wan2000")

        self.spn_particles = QSpinBox()
        self.spn_particles.setRange(10, 100_000)
        self.spn_particles.setValue(500)
        self.spn_particles.setSingleStep(50)

        self.lbl_dim = QLabel("dim_x=?, dim_y=?")
        self.lbl_dim.setStyleSheet("color: gray;")

        # Smoother toggles — disabled at construction time for filters
        # without a smoother (PF) or without Joseph support (PPF).
        self.chk_smoother = QCheckBox("Also run smoother (backward pass)")
        self.chk_smoother.setToolTip(
            "When enabled, after the forward filter finishes the matching "
            "smoother is run on the same trajectory (RTS for Kalman family, "
            "FFBSm for PPF)."
        )
        self.chk_joseph = QCheckBox("Joseph form (Kalman family only)")
        self.chk_joseph.setToolTip(
            "Use the Joseph form for the update step — guarantees a PSD "
            "covariance even under heavy rounding. Available for PKF / EPKF "
            "/ UPKF / UKF (and their smoothers). Ignored for PF / PPF."
        )

        form = QFormLayout(self)
        form.addRow("Filter:", self.cmb_filter)
        form.addRow("Model:", self.cmb_model)
        form.addRow("Dimensions:", self.lbl_dim)
        form.addRow("Sigma-point set:", self.cmb_sigma)
        form.addRow("Particles:", self.spn_particles)
        form.addRow("", self.chk_smoother)
        form.addRow("", self.chk_joseph)

        # Wire signals.
        self.cmb_filter.currentTextChanged.connect(self._on_filter_changed)
        self.cmb_model.currentTextChanged.connect(self._on_model_changed)
        self.cmb_sigma.currentTextChanged.connect(self.config_changed.emit)
        self.spn_particles.valueChanged.connect(self.config_changed.emit)
        self.chk_smoother.toggled.connect(self._on_smoother_toggled)
        self.chk_joseph.toggled.connect(self.config_changed.emit)

        # Initial state.
        self._on_filter_changed(self.cmb_filter.currentText())
        self._on_model_changed(self.cmb_model.currentText())

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------

    def filter_name(self) -> str:
        return self.cmb_filter.currentText()

    def model_name(self) -> str:
        return self.cmb_model.currentText()

    def sigma_set(self) -> str | None:
        spec = FILTER_SPECS[self.filter_name()]
        return self.cmb_sigma.currentText() if "sigmaSet" in spec.requires else None

    def n_particles(self) -> int | None:
        spec = FILTER_SPECS[self.filter_name()]
        return self.spn_particles.value() if "n_particles" in spec.requires else None

    def also_smoother(self) -> bool:
        """True iff the user wants the backward smoother too — and the
        current filter actually has one registered."""
        return self.chk_smoother.isChecked() and self.chk_smoother.isEnabled()

    def joseph_form(self) -> bool:
        """True iff the user requested the Joseph update — and the current
        filter supports it (Kalman family only)."""
        return self.chk_joseph.isChecked() and self.chk_joseph.isEnabled()

    # ------------------------------------------------------------------
    # Setters (for programmatic configuration loading)
    # ------------------------------------------------------------------

    def set_filter(self, name: str) -> None:
        if name in FILTER_SPECS:
            self.cmb_filter.setCurrentText(name)

    def set_model(self, name: str) -> None:
        idx = self.cmb_model.findText(name)
        if idx >= 0:
            self.cmb_model.setCurrentIndex(idx)

    def set_sigma_set(self, name: str | None) -> None:
        if name and name in SigmaPointsSet.registry:
            self.cmb_sigma.setCurrentText(name)

    def set_n_particles(self, n: int | None) -> None:
        if n is not None:
            self.spn_particles.setValue(int(n))

    def set_also_smoother(self, on: bool) -> None:
        if self.chk_smoother.isEnabled():
            self.chk_smoother.setChecked(bool(on))

    def set_joseph_form(self, on: bool) -> None:
        if self.chk_joseph.isEnabled():
            self.chk_joseph.setChecked(bool(on))

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _refresh_model_list(self) -> None:
        models = sorted(set(ModelFactoryLinear.list_models() + ModelFactoryNonLinear.list_models()))
        self.cmb_model.clear()
        self.cmb_model.addItems(models)

    def _on_filter_changed(self, name: str) -> None:
        spec = FILTER_SPECS.get(name)
        if spec is None:
            return
        self.cmb_sigma.setEnabled("sigmaSet" in spec.requires)
        self.spn_particles.setEnabled("n_particles" in spec.requires)

        # Smoother availability: PF has no smoother; PPF has FFBSm but
        # no Joseph form.
        has_smoother = FILTER_SUPPORTS_SMOOTHER.get(name, False)
        self.chk_smoother.setEnabled(has_smoother)
        if not has_smoother:
            self.chk_smoother.setChecked(False)
            self.chk_smoother.setToolTip(
                f"No backward smoother implemented for {name.upper()} in this release."
            )
        else:
            self.chk_smoother.setToolTip(
                "When enabled, after the forward filter finishes the matching "
                "smoother is run on the same trajectory (RTS for Kalman family, "
                "FFBSm for PPF)."
            )

        # Joseph form: only the four Kalman variants accept it.
        joseph_ok = supports_joseph(name)
        self.chk_joseph.setEnabled(joseph_ok)
        if not joseph_ok:
            self.chk_joseph.setChecked(False)
            self.chk_joseph.setToolTip(
                f"Joseph form is not defined for {name.upper()} — this filter has no Kalman update."
            )
        else:
            self.chk_joseph.setToolTip(
                "Use the Joseph form for the update step — guarantees a PSD "
                "covariance even under heavy rounding."
            )

        self.config_changed.emit()

    def _on_smoother_toggled(self, _on: bool) -> None:
        """Joseph only makes sense in conjunction with a Kalman update —
        we leave it independently toggleable but emit a config-changed
        ping so downstream listeners can react."""
        self.config_changed.emit()

    def _on_model_changed(self, name: str) -> None:
        if not name:
            return
        try:
            if name in ModelFactoryLinear.list_models():
                model = ModelFactoryLinear.create(name)
            else:
                model = ModelFactoryNonLinear.create(name)
            self.lbl_dim.setText(f"dim_x={model.dim_x}, dim_y={model.dim_y}")
        except Exception as exc:
            self.lbl_dim.setText(f"<error: {exc}>")
        self.config_changed.emit()
