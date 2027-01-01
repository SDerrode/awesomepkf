"""Smoother tab — runs a filter and its matching backward smoother.

Unlike :class:`SingleRunTab` (where the smoother is a checkbox), this tab
always runs both passes. Only filters with an implemented smoother are
selectable (``pkf``, ``epkf``, ``upkf``, ``ukf``, ``ppf``). The Joseph
form is exposed for the four Kalman variants only.

The result panel shows:

- a state-estimate plot overlaying the filter and smoother traces with
  their ±2σ envelopes,
- a metrics table comparing the two passes (MSE / MAE / NEES / NIS),
- save-session support — same artefacts as Single Run plus a
  ``metrics_smoother.csv`` line.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from PyQt6.QtCore import Qt, QThread
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from awesomepkf.base_classes.filter_specs import FILTER_SPECS
from awesomepkf.classes.sigma_points_set import SigmaPointsSet
from awesomepkf.gui.session import SessionConfig
from awesomepkf.gui.smoother_mapping import (
    JOSEPH_LABEL,
    JOSEPH_TOOLTIP,
    SMOOTHER_MAP,
    supports_joseph,
)
from awesomepkf.gui.widgets.data_source_panel import DataSourcePanel
from awesomepkf.gui.widgets.metrics_table import MetricsTable
from awesomepkf.gui.widgets.mpl_canvas import MplCanvas
from awesomepkf.gui.widgets.param_panel import ParamPanel
from awesomepkf.gui.workers.filter_worker import FilterJob, FilterWorker, failure_text
from awesomepkf.models.linear import ModelFactoryLinear
from awesomepkf.models.nonlinear import ModelFactoryNonLinear


def _smoother_acronym(filter_name: str) -> str:
    spec = SMOOTHER_MAP.get(filter_name)
    return spec.smoother_acronym if spec is not None else f"{filter_name.upper()}-S"


class SmootherTab(QWidget):
    """Filter + smoother on the same trajectory, side-by-side comparison."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        # ── Left panel: filter / model / hyperparameters ───────────────
        self.cmb_filter = QComboBox()
        for n in SMOOTHER_MAP:   # pkf, epkf, upkf, ukf, ppf
            acronym = FILTER_SPECS[n].acronym
            sm = _smoother_acronym(n)
            self.cmb_filter.addItem(f"{acronym} → {sm}", userData=n)

        self.cmb_model = QComboBox()
        self._refresh_model_list()

        self.cmb_sigma = QComboBox()
        self.cmb_sigma.addItems(sorted(SigmaPointsSet.registry))
        if "wan2000" in SigmaPointsSet.registry:
            self.cmb_sigma.setCurrentText("wan2000")

        self.spn_particles = QSpinBox()
        self.spn_particles.setRange(10, 100_000)
        self.spn_particles.setValue(500)
        self.spn_particles.setSingleStep(50)

        self.chk_joseph = QCheckBox(JOSEPH_LABEL)
        self.chk_joseph.setToolTip(JOSEPH_TOOLTIP)

        self.lbl_dim = QLabel("dim_x=?, dim_y=?")
        self.lbl_dim.setStyleSheet("color: gray;")

        cfg_box = QGroupBox("Filter & model")
        cfg_form = QFormLayout(cfg_box)
        cfg_form.addRow("Filter → Smoother:", self.cmb_filter)
        cfg_form.addRow("Model:", self.cmb_model)
        cfg_form.addRow("Dimensions:", self.lbl_dim)
        cfg_form.addRow("Sigma-point set:", self.cmb_sigma)
        cfg_form.addRow("Particles:", self.spn_particles)
        cfg_form.addRow("", self.chk_joseph)

        self.param_panel = ParamPanel(self)
        self.data_panel = DataSourcePanel(self)

        self.btn_run = QPushButton("Run filter + smoother")
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setEnabled(False)
        self.btn_save = QPushButton("Save Session…")
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setVisible(False)
        self.lbl_status = QLabel("")
        self.lbl_status.setStyleSheet("color: gray;")

        button_row = QHBoxLayout()
        button_row.addWidget(self.btn_run)
        button_row.addWidget(self.btn_cancel)
        button_row.addStretch(1)
        button_row.addWidget(self.btn_save)

        left = QVBoxLayout()
        left.addWidget(cfg_box)
        left.addWidget(self.param_panel)
        left.addWidget(self.data_panel)
        left.addLayout(button_row)
        left.addWidget(self.progress)
        left.addWidget(self.lbl_status)
        left.addStretch(1)
        left_w = QWidget()
        left_w.setLayout(left)

        # ── Right panel: plots + metrics ───────────────────────────────
        self.plot_tabs = QTabWidget()
        self.canvas_state = MplCanvas(self)
        self.canvas_cov   = MplCanvas(self)
        self.plot_tabs.addTab(self.canvas_state, "State estimate")
        self.plot_tabs.addTab(self.canvas_cov, "Covariance trace")

        self.metrics = MetricsTable(self)

        right = QVBoxLayout()
        right.addWidget(self.plot_tabs, 3)
        right.addWidget(self.metrics, 2)
        right_w = QWidget()
        right_w.setLayout(right)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left_w)
        splitter.addWidget(right_w)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 3)

        outer = QVBoxLayout(self)
        outer.addWidget(splitter)

        # ── Wiring ─────────────────────────────────────────────────────
        self.cmb_filter.currentIndexChanged.connect(self._on_filter_changed)
        self.cmb_model.currentTextChanged.connect(self._on_model_changed)
        self.btn_run.clicked.connect(self._on_run)
        self.btn_cancel.clicked.connect(self._on_cancel)
        self.btn_save.clicked.connect(self._on_save_session)

        # State.
        self._thread: QThread | None = None
        self._worker: FilterWorker | None = None
        self._last_result: dict[str, Any] | None = None

        # Init.
        self._on_filter_changed(0)
        self._on_model_changed(self.cmb_model.currentText())

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def filter_name(self) -> str:
        return self.cmb_filter.currentData() or "pkf"

    def current_config(self) -> SessionConfig:
        return SessionConfig(
            filter_name=self.filter_name(),
            model_name=self.cmb_model.currentText(),
            sigma_set=self.cmb_sigma.currentText() if self.cmb_sigma.isEnabled() else None,
            n_particles=int(self.spn_particles.value()) if self.spn_particles.isEnabled() else None,
            overrides=self.param_panel.overrides(),
            smoother=True,
            joseph=self.chk_joseph.isChecked() and self.chk_joseph.isEnabled(),
        )

    def apply_config(self, cfg: SessionConfig) -> None:
        """Apply a preset — restrict to filters with a registered smoother."""
        if cfg.filter_name in SMOOTHER_MAP:
            idx = self.cmb_filter.findData(cfg.filter_name)
            if idx >= 0:
                self.cmb_filter.setCurrentIndex(idx)
        idx = self.cmb_model.findText(cfg.model_name)
        if idx >= 0:
            self.cmb_model.setCurrentIndex(idx)
        if cfg.sigma_set:
            self.cmb_sigma.setCurrentText(cfg.sigma_set)
        if cfg.n_particles:
            self.spn_particles.setValue(int(cfg.n_particles))
        self.param_panel.load_model(cfg.model_name)
        self.param_panel.apply_overrides(cfg.overrides)
        if self.chk_joseph.isEnabled():
            self.chk_joseph.setChecked(bool(cfg.joseph))

    # ------------------------------------------------------------------
    # Internal: combobox / form reactivity
    # ------------------------------------------------------------------

    def _refresh_model_list(self) -> None:
        models = sorted(set(ModelFactoryLinear.list_models() + ModelFactoryNonLinear.list_models()))
        self.cmb_model.clear()
        self.cmb_model.addItems(models)

    def _on_filter_changed(self, _idx: int) -> None:
        name = self.filter_name()
        spec = FILTER_SPECS.get(name)
        if spec is None:
            return
        self.cmb_sigma.setEnabled("sigmaSet" in spec.requires)
        self.spn_particles.setEnabled("n_particles" in spec.requires)
        self.chk_joseph.setEnabled(supports_joseph(name))
        if not supports_joseph(name):
            self.chk_joseph.setChecked(False)

    def _on_model_changed(self, name: str) -> None:
        if not name:
            return
        self.param_panel.load_model(name)
        try:
            factory = (
                ModelFactoryLinear if name in ModelFactoryLinear.list_models()
                else ModelFactoryNonLinear
            )
            model = factory.create(name)
            self.lbl_dim.setText(f"dim_x={model.dim_x}, dim_y={model.dim_y}")
        except Exception as exc:
            self.lbl_dim.setText(f"<error: {exc}>")

    # ------------------------------------------------------------------
    # Run / cancel
    # ------------------------------------------------------------------

    def _build_job(self) -> FilterJob:
        spec = FILTER_SPECS[self.filter_name()]
        mode = self.data_panel.mode()
        path = self.data_panel.file_path()
        if mode == DataSourcePanel.MODE_FILE and path is None:
            raise ValueError("Choose a CSV file or switch back to Simulation mode.")

        return FilterJob(
            filter_name=self.filter_name(),
            model_name=self.cmb_model.currentText(),
            mode=mode,
            n_steps=self.data_panel.n_steps(),
            seed=self.data_panel.seed(),
            sigma_set=self.cmb_sigma.currentText() if "sigmaSet" in spec.requires else None,
            n_particles=int(self.spn_particles.value()) if "n_particles" in spec.requires else None,
            data_path=path,
            overrides=self.param_panel.overrides(),
            smoother=True,
            joseph=self.chk_joseph.isChecked() and self.chk_joseph.isEnabled(),
        )

    def _on_run(self) -> None:
        if self._thread is not None and self._thread.isRunning():
            QMessageBox.information(self, "Already running", "A filter is already running.")
            return
        try:
            job = self._build_job()
        except Exception as exc:
            QMessageBox.warning(self, "Invalid configuration", str(exc))
            return

        # The results on screen must belong to this run, also if it fails or is cancelled.
        self._last_result = None
        self.metrics.set_results({})
        self.canvas_state.clear()
        self.canvas_cov.clear()

        self._set_running(True)
        self._run_config = self.current_config()   # what Save Session will write
        self.lbl_status.setText(f"Running {job.filter_name.upper()} + smoother…")

        self._thread = QThread(self)
        self._worker = FilterWorker(job)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.finished.connect(self._cleanup)
        self._worker.failed.connect(self._cleanup)
        self._worker.progress.connect(self.lbl_status.setText)
        self._thread.start()

    def _on_cancel(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
        self.btn_cancel.setEnabled(False)

    # ------------------------------------------------------------------
    # Result handling / plotting
    # ------------------------------------------------------------------

    def _on_finished(self, payload: dict[str, Any]) -> None:
        if payload.get("cancelled"):
            self.lbl_status.setText("Cancelled.")
            return
        self._last_result = payload
        self._last_config = self._run_config
        history = payload.get("history") or []
        filt_metrics = payload.get("metrics") or {}
        sm_metrics = payload.get("smoother_metrics") or {}
        spec = payload.get("spec")

        flt_label = spec.acronym if spec is not None else "Filter"
        sm_label = _smoother_acronym(payload["job"].filter_name)   # the box may have moved since
        warnings = {flt_label: payload["warnings"]}

        if not payload.get("smoother_used"):
            self.lbl_status.setText(f"⚠ {sm_label} failed: only {flt_label} is shown.")
            self.metrics.set_results({flt_label: filt_metrics}, warnings)
            self._draw(history, smoother_used=False)
            QMessageBox.warning(self, "Smoother failed",
                                f"The filter's result is shown.\n\n{payload['smoother_error']}")
            return

        self.lbl_status.setText(f"Done — {flt_label} → {sm_label}")
        self.metrics.set_results({flt_label: filt_metrics, sm_label: sm_metrics}, warnings)
        self._draw(history, smoother_used=True)

    def _on_failed(self, exc: Exception) -> None:
        self.lbl_status.setText("Failed.")
        QMessageBox.critical(self, "Filter failed", failure_text(exc))

    def _cleanup(self) -> None:
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(2_000)
        self._thread = None
        self._worker = None
        self._set_running(False)

    def _set_running(self, on: bool) -> None:
        self.btn_run.setEnabled(not on)
        self.btn_cancel.setEnabled(on)
        self.progress.setVisible(on)

    def _draw(self, history: list[dict], *, smoother_used: bool) -> None:
        if not history:
            return

        # ── State plot ────────────────────────────────────────────────
        self.canvas_state.clear()
        ax = self.canvas_state.add_subplot(1, 1, 1)
        x_true = [s.get("xkp1") for s in history]
        x_hat  = [s.get("Xkp1_update") for s in history]
        cov_x  = [s.get("PXXkp1_update") for s in history]
        if any(v is not None for v in x_true):
            xs = np.array([
                float(v.ravel()[0]) if v is not None else np.nan for v in x_true
            ])
            ax.plot(xs, label="x true", color="tab:blue", linewidth=0.8)
        xh = np.array([float(v.ravel()[0]) if v is not None else np.nan for v in x_hat])
        ax.plot(xh, label="filter", color="tab:orange", linewidth=0.8)
        if any(c is not None for c in cov_x):
            sigma = np.array([
                float(np.sqrt(max(c.ravel()[0], 0))) if c is not None else np.nan
                for c in cov_x
            ])
            ax.fill_between(
                range(len(xh)), xh - 2 * sigma, xh + 2 * sigma,
                alpha=0.18, color="tab:orange", label="±2σ filter",
            )

        if smoother_used:
            x_smooth = [s.get("Xkp1_smooth") for s in history]
            cov_smooth = [s.get("PXXkp1_smooth") for s in history]
            if any(v is not None for v in x_smooth):
                xs_sm = np.array([
                    float(v.ravel()[0]) if v is not None else np.nan for v in x_smooth
                ])
                ax.plot(xs_sm, label="smoother", color="tab:green", linewidth=1.1)
                if any(c is not None for c in cov_smooth):
                    sigma_sm = np.array([
                        float(np.sqrt(max(c.ravel()[0], 0))) if c is not None else np.nan
                        for c in cov_smooth
                    ])
                    ax.fill_between(
                        range(len(xs_sm)), xs_sm - 2 * sigma_sm, xs_sm + 2 * sigma_sm,
                        alpha=0.18, color="tab:green", label="±2σ smoother",
                    )
        ax.set_xlabel("Time step")
        ax.set_title("State estimate — filter vs smoother")
        self.canvas_state.legend(ax, len(history))
        self.canvas_state.draw()

        # ── Covariance trace plot ────────────────────────────────────
        self.canvas_cov.clear()
        ax = self.canvas_cov.add_subplot(1, 1, 1)
        tr_f = np.array([
            float(np.trace(c)) if c is not None else np.nan for c in cov_x
        ])
        ax.plot(tr_f, label="trace P filter", color="tab:orange", linewidth=0.9)
        if smoother_used:
            cov_smooth = [s.get("PXXkp1_smooth") for s in history]
            tr_s = np.array([
                float(np.trace(c)) if c is not None else np.nan for c in cov_smooth
            ])
            ax.plot(tr_s, label="trace P smoother", color="tab:green", linewidth=1.1)
        ax.set_xlabel("Time step")
        ax.set_ylabel("trace(P)")
        ax.set_title("Posterior covariance — smaller = sharper estimate")
        self.canvas_state.legend(ax, len(history))
        ax.grid(True, alpha=0.3)
        self.canvas_cov.draw()

    # ------------------------------------------------------------------
    # Save Session
    # ------------------------------------------------------------------

    def _on_save_session(self) -> None:
        if self._last_result is None:
            QMessageBox.information(
                self, "Nothing to save",
                "Run filter + smoother first, then save the session.",
            )
            return

        from datetime import datetime
        suggested = f"gui_smoother_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        target_str = QFileDialog.getExistingDirectory(
            self, "Choose session destination", suggested,
        )
        if not target_str:
            return
        target = Path(target_str) / suggested
        target.mkdir(parents=True, exist_ok=True)

        # The config of the run on screen, not the widgets edited since.
        self._last_config.save(target / "config.toml")
        # What the config does not hold: number of steps, seed, data file.
        run = json.dumps(asdict(self._last_result["job"]), default=str, indent=2)
        (target / "run.json").write_text(run + "\n", encoding="utf-8")

        (target / "metrics.csv").write_text(self.metrics.to_csv_text(), encoding="utf-8")
        (target / "metrics.tex").write_text(self.metrics.to_latex(), encoding="utf-8")

        import pickle
        with (target / "history.pkl").open("wb") as fh:
            pickle.dump(self._last_result.get("history", []), fh)

        plots_dir = target / "plots"
        plots_dir.mkdir(exist_ok=True)
        self.canvas_state.fig.savefig(
            str(plots_dir / "state.png"), dpi=200, bbox_inches="tight",
        )
        self.canvas_cov.fig.savefig(
            str(plots_dir / "covariance.png"), dpi=200, bbox_inches="tight",
        )

        QMessageBox.information(
            self, "Session saved",
            f"Smoother session saved to:\n{target}",
        )
