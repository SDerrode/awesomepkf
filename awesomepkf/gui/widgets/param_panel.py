"""Dynamic parameter editor.

Builds a form of ``QDoubleSpinBox`` widgets, one per scalar attribute of
the chosen model. Used by Single Run / Comparison / Sensitivity to expose
overrides without the user touching code.
"""

from __future__ import annotations

from typing import Any

from PyQt6.QtWidgets import (
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QWidget,
)

from awesomepkf.models.linear import ModelFactoryLinear
from awesomepkf.models.nonlinear import ModelFactoryNonLinear

# Attributes that are *structural* (not user-tunable from the GUI).
_STRUCTURAL_KEYS: frozenset[str] = frozenset(
    {"dim_x", "dim_y", "dim_xy", "lambda_"},
)


class ParamPanel(QGroupBox):
    """Form of editable scalar overrides for the selected model.

    """


    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Model parameters (overrides)", parent)
        self._form = QFormLayout(self)
        self._spinboxes: dict[str, QDoubleSpinBox] = {}
        self._defaults: dict[str, float] = {}
        self._model_values: dict[str, float] = {}   # before the rounding of the spinbox
        self._placeholder = QLabel("(no model selected)")
        self._form.addRow(self._placeholder)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_model(self, model_name: str) -> None:
        """Re-build the form for the given model."""
        self._clear()
        try:
            model = self._instantiate(model_name)
        except Exception as exc:
            self._placeholder = QLabel(f"<error: {exc}>")
            self._form.addRow(self._placeholder)
            return

        scalars = self._collect_scalars(model)
        if not scalars:
            self._placeholder = QLabel("(no editable scalar parameters)")
            self._form.addRow(self._placeholder)
            return

        for key, val in scalars.items():
            spin = self._make_spinbox(val)
            self._form.addRow(f"{key}:", spin)
            self._spinboxes[key] = spin
            # Default = the value the spinbox shows, so 6-decimal rounding
            # (e.g. R_MIN=1e-8 -> 0) is not read back as a user override.
            # shortcut: such tiny values cannot be edited here; use a TOML override.
            self._defaults[key] = float(spin.value())
            self._model_values[key] = val

    def overrides(self) -> dict[str, float]:
        """Return only those values that differ from the model default."""
        out: dict[str, float] = {}
        for key, spin in self._spinboxes.items():
            v = float(spin.value())
            if v != self._defaults.get(key):
                out[key] = v
        return out

    def values(self) -> dict[str, float]:
        """The value of every parameter that a run will use."""
        return self._model_values | self.overrides()

    def apply_overrides(self, overrides: dict[str, float]) -> None:
        """Programmatically set spinbox values; missing keys are ignored."""
        for key, val in overrides.items():
            spin = self._spinboxes.get(key)
            if spin is not None:
                spin.setValue(float(val))

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _clear(self) -> None:
        # Strip every row from the form.
        while self._form.rowCount():
            self._form.removeRow(0)
        self._spinboxes.clear()
        self._defaults.clear()
        self._model_values.clear()

    @staticmethod
    def _instantiate(model_name: str):
        if model_name in ModelFactoryLinear.list_models():
            return ModelFactoryLinear.create(model_name)
        return ModelFactoryNonLinear.create(model_name)

    @staticmethod
    def _collect_scalars(model: Any) -> dict[str, float]:
        out: dict[str, float] = {}
        for key in dir(model):
            if key.startswith("_") or key in _STRUCTURAL_KEYS:
                continue
            try:
                val = getattr(model, key)
            except Exception:
                continue
            if isinstance(val, bool):
                # Skip — the GUI only edits numeric scalars for now.
                continue
            if isinstance(val, (int, float)):
                out[key] = float(val)
        return out

    @staticmethod
    def _make_spinbox(value: float) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setDecimals(6)
        spin.setRange(-1e9, 1e9)
        spin.setSingleStep(0.01)
        spin.setValue(value)
        return spin
