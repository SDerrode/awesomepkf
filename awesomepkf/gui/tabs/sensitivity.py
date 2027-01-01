"""Sensitivity / Sweep tab — sweep one scalar parameter across filters.

For each ``(filter, parameter_value, seed)`` triple, run the filter on
simulated data and average MSE / NEES across seeds. Two plots: MSE vs param
and NEES vs param, with shaded ±1σ bands.
"""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np
from PyQt6.QtCore import Qt, QThread
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from awesomepkf.base_classes.filter_specs import FILTER_SPECS
from awesomepkf.classes.sigma_points_set import SigmaPointsSet
from awesomepkf.gui.smoother_mapping import JOSEPH_LABEL, JOSEPH_TOOLTIP, SMOOTHER_MAP
from awesomepkf.gui.widgets.mpl_canvas import MplCanvas
from awesomepkf.gui.workers.sweep_worker import SweepJob, SweepWorker
from awesomepkf.models.linear import ModelFactoryLinear
from awesomepkf.models.nonlinear import ModelFactoryNonLinear

_SCALE_LINEAR = "linear"
_SCALE_LOG    = "log"


# Always-available runtime knobs that any filter respects via attribute
# overrides on ``runner.param`` (read at every UPKF / UKF sigma-point step).
_PARAM_LEVEL_KNOBS: tuple[str, ...] = ("alpha", "beta", "kappa")

# Runner-level integer knob — only meaningful for PF / PPF.
_RUNNER_LEVEL_KNOBS: tuple[str, ...] = ("n_particles",)


def _model_constructor_scalars(name: str) -> list[str]:
    """Return the numeric scalar parameters of the model class's __init__.

    Only class-discovered (non-config-driven) models expose constructor
    knobs; the rest yield an empty list.
    """
    if name in ModelFactoryLinear.list_models():
        # Linear models are entirely config-driven — no constructor knobs.
        return []
    try:
        ModelFactoryNonLinear._discover_models()
        cls = ModelFactoryNonLinear._registry.get(name)
        if cls is None:
            return []
        sig = inspect.signature(cls.__init__)
        return [
            pn for pn, p in sig.parameters.items()
            if pn != "self"
            and isinstance(p.default, (int, float))
            and not isinstance(p.default, bool)
        ]
    except Exception:
        return []


def _sweepable_params(name: str) -> list[str]:
    """Discoverable scalars + always-available UPKF tuning knobs +
    runner-level integer knobs (``n_particles``)."""
    discovered = _model_constructor_scalars(name)
    # Preserve order: model-specific knobs first, then the universal ones,
    # then the runner-level integer knobs.
    out = list(discovered)
    for p in _PARAM_LEVEL_KNOBS:
        if p not in out:
            out.append(p)
    for p in _RUNNER_LEVEL_KNOBS:
        if p not in out:
            out.append(p)
    return out


def _filter_compatible(filter_name: str, model_name: str) -> tuple[bool, str]:
    """Static compatibility check between a filter and a model.

    Same rules as the Comparison tab (kept aligned on purpose):

    - PKF       : linear models only.
    - EPKF/UPKF : broadly compatible.
    - UKF       : non-pairwise.
    - PF        : non-augmented and non-pairwise (R must be invertible).
    - PPF       : non-augmented (R must be invertible).
    """
    is_linear = model_name in ModelFactoryLinear.list_models()
    try:
        factory = ModelFactoryLinear if is_linear else ModelFactoryNonLinear
        model = factory.create(model_name)
    except Exception:
        return True, ""  # Can't determine — let the user try.

    augmented = bool(getattr(model, "augmented", False))
    pairwise  = bool(getattr(model, "pairwiseModel", False))

    if filter_name == "pkf" and not is_linear:
        return False, "PKF runs on linear models only."
    if filter_name == "ukf" and pairwise:
        return False, "UKF does not support pairwise models — use UPKF."
    if filter_name == "pf":
        if pairwise:
            return False, "PF does not support pairwise models — use PPF."
        if augmented:
            return False, "PF needs invertible R — augmented models have R = 0."
    if filter_name == "ppf" and augmented:
        return False, "PPF needs invertible R — augmented models have R = 0."

    return True, ""


class SensitivityTab(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        # ── Model / filters ───────────────────────────────────────────
        self.cmb_model = QComboBox()
        self.cmb_model.addItems(
            sorted(set(ModelFactoryLinear.list_models() + ModelFactoryNonLinear.list_models())),
        )

        self.cmb_param = QComboBox()
        self.cmb_param.setEditable(True)  # let users type any name not in the list
        self.cmb_param.setToolTip(
            "Suggested: model constructor scalars (when available) plus the "
            "universal UPKF / UKF tuning knobs alpha / beta / kappa. "
            "You may also type any param attribute name (free-text)."
        )

        self.cmb_scale = QComboBox()
        self.cmb_scale.addItems([_SCALE_LINEAR, _SCALE_LOG])

        self.spn_start = QDoubleSpinBox()
        self.spn_start.setRange(-1e9, 1e9)
        self.spn_start.setDecimals(6)
        self.spn_start.setValue(0.01)

        self.spn_stop = QDoubleSpinBox()
        self.spn_stop.setRange(-1e9, 1e9)
        self.spn_stop.setDecimals(6)
        self.spn_stop.setValue(1.0)

        self.spn_n = QSpinBox()
        self.spn_n.setRange(2, 100)
        self.spn_n.setValue(8)

        self.spn_seeds = QSpinBox()
        self.spn_seeds.setRange(1, 500)
        self.spn_seeds.setValue(10)

        self.spn_steps = QSpinBox()
        self.spn_steps.setRange(50, 1_000_000)
        self.spn_steps.setValue(1000)
        self.spn_steps.setSingleStep(100)

        self.cmb_sigma = QComboBox()
        self.cmb_sigma.addItems(sorted(SigmaPointsSet.registry))
        if "wan2000" in SigmaPointsSet.registry:
            self.cmb_sigma.setCurrentText("wan2000")

        self.spn_particles = QSpinBox()
        self.spn_particles.setRange(10, 100_000)
        self.spn_particles.setValue(500)
        self.spn_particles.setSingleStep(50)

        self.chk_smoother = QCheckBox("Also sweep smoother MSE / NEES")
        self.chk_smoother.setToolTip(
            "When ticked, every filter that has a registered smoother also "
            "runs its backward pass on the same trajectory; the resulting "
            "smoother curves appear dashed on the MSE / NEES plots. PF has "
            "no smoother in this release, so its curve stays solid."
        )
        self.chk_joseph = QCheckBox(JOSEPH_LABEL)
        self.chk_joseph.setToolTip(JOSEPH_TOOLTIP)

        cfg_box = QGroupBox("Sweep configuration")
        cfg_form = QFormLayout(cfg_box)
        cfg_form.addRow("Model:", self.cmb_model)
        cfg_form.addRow("Parameter to sweep:", self.cmb_param)
        self.lbl_overrides = QLabel()
        self.lbl_overrides.setWordWrap(True)
        self._set_overrides({})
        cfg_form.addRow("Other parameters:", self.lbl_overrides)
        cfg_form.addRow("Scale:", self.cmb_scale)
        cfg_form.addRow("Start:", self.spn_start)
        cfg_form.addRow("Stop:", self.spn_stop)
        cfg_form.addRow("# values:", self.spn_n)
        cfg_form.addRow("# seeds:", self.spn_seeds)
        cfg_form.addRow("N steps / run:", self.spn_steps)
        cfg_form.addRow("Sigma set:", self.cmb_sigma)
        cfg_form.addRow("Particles:", self.spn_particles)
        cfg_form.addRow("", self.chk_smoother)
        cfg_form.addRow("", self.chk_joseph)

        # Filter checklist.
        self._filter_checks: dict[str, QCheckBox] = {}
        filt_box = QGroupBox("Filters to sweep")
        filt_layout = QVBoxLayout(filt_box)
        for name in sorted(FILTER_SPECS):
            cb = QCheckBox(FILTER_SPECS[name].acronym)
            self._filter_checks[name] = cb
            filt_layout.addWidget(cb)
        for n in ("epkf", "upkf"):
            if n in self._filter_checks:
                self._filter_checks[n].setChecked(True)

        self.btn_run    = QPushButton("Run sweep")
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setEnabled(False)
        self.progress   = QProgressBar()
        self.progress.setRange(0, 1)
        self.lbl_status = QLabel("")
        self.lbl_status.setStyleSheet("color: gray;")
        self.lbl_status.setWordWrap(True)   # a library warning is a long line

        button_row = QHBoxLayout()
        button_row.addWidget(self.btn_run)
        button_row.addWidget(self.btn_cancel)
        button_row.addStretch(1)

        left = QVBoxLayout()
        left.addWidget(cfg_box)
        left.addWidget(filt_box)
        left.addLayout(button_row)
        left.addWidget(self.progress)
        left.addWidget(self.lbl_status)
        left.addStretch(1)
        left_w = QWidget()
        left_w.setLayout(left)

        # ── Right: plots ──────────────────────────────────────────────
        self.canvas_mse  = MplCanvas(self)
        self.canvas_nees = MplCanvas(self)
        right = QVBoxLayout()
        right.addWidget(self.canvas_mse, 1)
        right.addWidget(self.canvas_nees, 1)
        right_w = QWidget()
        right_w.setLayout(right)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left_w)
        splitter.addWidget(right_w)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 3)

        outer = QVBoxLayout(self)
        outer.addWidget(splitter)

        # Wiring.
        self.btn_run.clicked.connect(self._on_run)
        self.btn_cancel.clicked.connect(self._on_cancel)
        self.cmb_model.currentTextChanged.connect(self._refresh_param_combo)
        self.cmb_model.currentTextChanged.connect(self._refresh_filter_compat)
        self.cmb_model.currentTextChanged.connect(lambda _name: self._set_overrides({}))

        self._thread: QThread | None = None
        self._worker: SweepWorker | None = None

        # Init.
        self._refresh_param_combo(self.cmb_model.currentText())
        self._refresh_filter_compat(self.cmb_model.currentText())

    # ------------------------------------------------------------------
    # Build values
    # ------------------------------------------------------------------

    def _set_overrides(self, overrides: dict[str, float]) -> None:
        """Parameters of the loaded config that the sweep keeps fixed; shown, not editable here."""
        self._overrides = dict(overrides)
        self.lbl_overrides.setText(
            ", ".join(f"{k} = {v:g}" for k, v in overrides.items()) or "model defaults",
        )

    def _refresh_param_combo(self, model_name: str) -> None:
        """Populate the parameter dropdown with model + universal knobs."""
        params = _sweepable_params(model_name)
        current = self.cmb_param.currentText()
        self.cmb_param.blockSignals(True)
        self.cmb_param.clear()
        self.cmb_param.addItems(params)
        # Preserve user's previous choice if still applicable, else keep typing.
        if current in params:
            self.cmb_param.setCurrentText(current)
        elif current:
            self.cmb_param.setEditText(current)
        self.cmb_param.blockSignals(False)
        # Always usable: the editable line lets users type arbitrary names.
        self.cmb_param.setEnabled(True)

    def _refresh_filter_compat(self, model_name: str) -> None:
        """Disable + tooltip filters that cannot run on the selected model."""
        for filt_name, cb in self._filter_checks.items():
            ok, reason = _filter_compatible(filt_name, model_name)
            cb.setEnabled(ok)
            if ok:
                cb.setToolTip("")
            else:
                cb.setToolTip(reason)
                # Auto-uncheck so the next Run sweep does not silently include it.
                cb.setChecked(False)

    def _make_values(self) -> tuple[float, ...]:
        a, b = self.spn_start.value(), self.spn_stop.value()
        n    = self.spn_n.value()
        if self.cmb_scale.currentText() == _SCALE_LOG:
            if a <= 0 or b <= 0:
                raise ValueError("Log scale requires strictly positive bounds.")
            arr = np.logspace(np.log10(a), np.log10(b), n)
        else:
            arr = np.linspace(a, b, n)
        if self.cmb_param.currentText() == "n_particles":
            # Particle counts are integers >= 1: round, then drop repeats.
            arr = np.unique(np.rint(arr).astype(int))
            if arr[0] < 1:
                raise ValueError("n_particles values must be >= 1: raise Start.")
        return tuple(float(v) for v in arr)

    def _selected_filters(self) -> tuple[str, ...]:
        return tuple(n for n, cb in self._filter_checks.items() if cb.isChecked())

    def apply_config(self, cfg) -> None:
        """Apply a SessionConfig — model + sigma + particles + smoother flags.

        Filter checkboxes and sweep range are intentionally left untouched
        so the preset only tells the tab *what model* to sweep, not how.
        """
        self.cmb_model.setCurrentText(cfg.model_name)
        if cfg.sigma_set:
            self.cmb_sigma.setCurrentText(cfg.sigma_set)
        if cfg.n_particles:
            self.spn_particles.setValue(int(cfg.n_particles))
        self._set_overrides(cfg.overrides)
        self.chk_smoother.setChecked(bool(cfg.smoother))
        self.chk_joseph.setChecked(bool(cfg.joseph))

    # ------------------------------------------------------------------
    # Run sequence
    # ------------------------------------------------------------------

    def _on_run(self) -> None:
        if self._thread is not None and self._thread.isRunning():
            return

        try:
            filters = self._selected_filters()
            if not filters:
                raise ValueError("Tick at least one filter to sweep.")
            if not self.cmb_param.currentText().strip():
                raise ValueError(
                    "Type or pick a parameter name in the 'Parameter to sweep' field."
                )
            if self.cmb_param.currentText() == "n_particles":
                # Other filters ignore n_particles: every point would be the same run.
                others = [f for f in filters if "n_particles" not in FILTER_SPECS[f].requires]
                if others:
                    raise ValueError(
                        f"n_particles only affects PF / PPF: untick {', '.join(others)}."
                    )
            values  = self._make_values()
        except Exception as exc:
            QMessageBox.warning(self, "Invalid configuration", str(exc))
            return

        job = SweepJob(
            filters=filters,
            model_name=self.cmb_model.currentText(),
            sweep_param=self.cmb_param.currentText(),
            sweep_values=values,
            n_seeds=self.spn_seeds.value(),
            n_steps=self.spn_steps.value(),
            sigma_set=self.cmb_sigma.currentText(),
            n_particles=self.spn_particles.value(),
            smoother=self.chk_smoother.isChecked(),
            joseph=self.chk_joseph.isChecked(),
            overrides=self._overrides,
        )

        total = len(values) * len(filters) * job.n_seeds
        self.progress.setRange(0, total)
        self.progress.setValue(0)
        self.btn_run.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.lbl_status.setText("")
        self._run_scale = self.cmb_scale.currentText()
        # The plots on screen must belong to this sweep, also if it fails or is cancelled.
        self.canvas_mse.clear()
        self.canvas_nees.clear()

        self._thread = QThread(self)
        self._worker = SweepWorker(job)
        self._worker.moveToThread(self._thread)

        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.finished.connect(self._cleanup)
        self._worker.failed.connect(self._cleanup)
        self._thread.start()

    def _on_cancel(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
        self.btn_cancel.setEnabled(False)

    def _on_progress(self, done: int, total: int, msg: str) -> None:
        self.progress.setValue(done)
        self.lbl_status.setText(msg)

    def _on_finished(self, payload: dict[str, Any]) -> None:
        notes = [f"⚠ {f}: {msg}" for f, kinds in payload["warnings"].items() for msg in kinds.values()]
        self.lbl_status.setText("\n".join(["Cancelled." if payload.get("cancelled") else "Done.", *notes]))
        self._draw(payload)

        errors = payload.get("errors") or {}
        if errors:
            lines = [f"  • {f}: {msg}" for f, msg in errors.items()]
            QMessageBox.warning(
                self,
                "Some runs failed",
                "Each point averages the runs that succeeded (NaN where all failed):\n\n"
                + "\n".join(lines),
            )

    def _on_failed(self, exc: Exception) -> None:
        QMessageBox.critical(self, "Sweep failed", f"{type(exc).__name__}: {exc}")

    def _cleanup(self) -> None:
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(2_000)
        self._thread = None
        self._worker = None
        self.btn_run.setEnabled(True)
        self.btn_cancel.setEnabled(False)

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------

    def _draw(self, payload: dict[str, Any]) -> None:
        results = payload.get("results", {})
        if not results:
            return
        cmap = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown"]
        scale_log = self._run_scale == _SCALE_LOG
        job = payload["job"]
        smoother_on = job.smoother

        for canvas, key, ylabel, ideal in [
            (self.canvas_mse,  "mse",  "MSE",       None),
            # E[NEES] of a consistent filter = number of scored components.
            (self.canvas_nees, "nees", "NEES mean", payload.get("dim_x")),
        ]:
            canvas.clear()
            ax = canvas.add_subplot(1, 1, 1)
            for i, (filt, mp) in enumerate(results.items()):
                xs = sorted(mp.keys())
                means = np.array([mp[v][f"{key}_mean"] for v in xs])
                stds  = np.array([mp[v][f"{key}_std"]  for v in xs])
                color = cmap[i % len(cmap)]
                ax.plot(xs, means, "o-", color=color, label=filt, linewidth=1.5)
                ax.fill_between(xs, means - stds, means + stds, alpha=0.15, color=color)

                if smoother_on and filt in SMOOTHER_MAP:
                    means_sm = np.array([mp[v].get(f"{key}_smooth_mean", np.nan) for v in xs])
                    stds_sm  = np.array([mp[v].get(f"{key}_smooth_std",  np.nan) for v in xs])
                    # Skip entirely-NaN smoother arrays (every run failed).
                    if not np.all(np.isnan(means_sm)):
                        ax.plot(
                            xs, means_sm, "s--", color=color,
                            label=f"{filt} (smooth)", linewidth=1.2, alpha=0.95,
                        )
                        ax.fill_between(
                            xs, means_sm - stds_sm, means_sm + stds_sm,
                            alpha=0.1, color=color,
                        )

            if ideal is not None:
                ax.axhline(ideal, color="black", linestyle=":", linewidth=0.8, label="ideal")
            ax.set_xlabel(job.sweep_param)
            ax.set_ylabel(ylabel)
            # Without a single finite point, a log axis cannot be drawn.
            if scale_log and np.isfinite(ax.dataLim.minposx):
                ax.set_xscale("log")
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
            canvas.draw()
