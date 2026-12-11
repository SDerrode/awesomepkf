"""Single Run tab — one filter on one model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PyQt6.QtCore import Qt, QThread
from PyQt6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from awesomepkf.gui.session import SessionConfig
from awesomepkf.gui.widgets.data_source_panel import DataSourcePanel
from awesomepkf.gui.widgets.filter_picker import FilterPicker
from awesomepkf.gui.widgets.metrics_table import MetricsTable
from awesomepkf.gui.widgets.mpl_canvas import MplCanvas
from awesomepkf.gui.widgets.param_panel import ParamPanel
from awesomepkf.gui.workers.filter_worker import FilterJob, FilterWorker


class SingleRunTab(QWidget):
    """One filter, one model, simulated or file-based observations."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        # ── Left panel ─────────────────────────────────────────────────
        self.filter_picker = FilterPicker(self)
        self.param_panel   = ParamPanel(self)
        self.data_panel    = DataSourcePanel(self)

        self.btn_run    = QPushButton("Run")
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setEnabled(False)
        self.btn_save   = QPushButton("Save Session…")
        self.progress   = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setVisible(False)

        button_row = QHBoxLayout()
        button_row.addWidget(self.btn_run)
        button_row.addWidget(self.btn_cancel)
        button_row.addStretch(1)
        button_row.addWidget(self.btn_save)

        left = QVBoxLayout()
        left.addWidget(self.filter_picker)
        left.addWidget(self.param_panel)
        left.addWidget(self.data_panel)
        left.addLayout(button_row)
        left.addWidget(self.progress)
        left.addStretch(1)
        left_w = QWidget()
        left_w.setLayout(left)

        # ── Right panel ────────────────────────────────────────────────
        self.plot_tabs = QTabWidget()
        self.canvas_state  = MplCanvas(self)
        self.canvas_obs    = MplCanvas(self)
        self.canvas_innov  = MplCanvas(self)
        self.plot_tabs.addTab(self.canvas_state, "State estimate")
        self.plot_tabs.addTab(self.canvas_obs,   "Observations")
        self.plot_tabs.addTab(self.canvas_innov, "Innovation")

        self.metrics = MetricsTable(self)

        right = QVBoxLayout()
        right.addWidget(self.plot_tabs, 3)
        right.addWidget(self.metrics, 2)
        right_w = QWidget()
        right_w.setLayout(right)

        # ── Splitter ───────────────────────────────────────────────────
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left_w)
        splitter.addWidget(right_w)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 3)

        outer = QVBoxLayout(self)
        outer.addWidget(splitter)

        # ── Wiring ─────────────────────────────────────────────────────
        self.filter_picker.cmb_model.currentTextChanged.connect(
            self.param_panel.load_model,
        )
        self.btn_run.clicked.connect(self._on_run)
        self.btn_cancel.clicked.connect(self._on_cancel)
        self.btn_save.clicked.connect(self._on_save_session)

        # State.
        self._thread: QThread | None = None
        self._worker: FilterWorker | None = None
        self._last_result: dict[str, Any] | None = None

        # Initial load.
        self.param_panel.load_model(self.filter_picker.model_name())

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def current_config(self) -> SessionConfig:
        return SessionConfig(
            filter_name=self.filter_picker.filter_name(),
            model_name=self.filter_picker.model_name(),
            sigma_set=self.filter_picker.sigma_set(),
            n_particles=self.filter_picker.n_particles(),
            overrides=self.param_panel.overrides(),
            smoother=self.filter_picker.also_smoother(),
            joseph=self.filter_picker.joseph_form(),
        )

    def apply_config(self, cfg: SessionConfig) -> None:
        self.filter_picker.set_filter(cfg.filter_name)
        self.filter_picker.set_model(cfg.model_name)
        self.filter_picker.set_sigma_set(cfg.sigma_set)
        self.filter_picker.set_n_particles(cfg.n_particles)
        # Re-build param panel (set_model triggers it through signals already).
        self.param_panel.load_model(cfg.model_name)
        self.param_panel.apply_overrides(cfg.overrides)
        # Smoother / Joseph (after set_filter has gated the checkbox state).
        self.filter_picker.set_also_smoother(cfg.smoother)
        self.filter_picker.set_joseph_form(cfg.joseph)

    # ------------------------------------------------------------------
    # Run / cancel
    # ------------------------------------------------------------------

    def _on_run(self) -> None:
        if self._thread is not None and self._thread.isRunning():
            QMessageBox.information(self, "Already running", "A filter is already running.")
            return

        try:
            job = self._build_job()
        except Exception as exc:
            QMessageBox.warning(self, "Invalid configuration", str(exc))
            return

        self._set_running(True)
        self._run_config = self.current_config()   # what Save Session will write

        self._thread = QThread(self)
        self._worker = FilterWorker(job)
        self._worker.moveToThread(self._thread)

        self._thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.finished.connect(self._cleanup)
        self._worker.failed.connect(self._cleanup)

        self._thread.start()

    def _on_cancel(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
        self.btn_cancel.setEnabled(False)

    def _build_job(self) -> FilterJob:
        from awesomepkf.base_classes.filter_specs import FILTER_SPECS

        spec = FILTER_SPECS[self.filter_picker.filter_name()]
        mode = self.data_panel.mode()
        path = self.data_panel.file_path()
        if mode == DataSourcePanel.MODE_FILE and path is None:
            raise ValueError("Choose a CSV file or switch back to Simulation mode.")

        return FilterJob(
            filter_name=self.filter_picker.filter_name(),
            model_name=self.filter_picker.model_name(),
            mode=mode,
            n_steps=self.data_panel.n_steps(),
            seed=self.data_panel.seed(),
            sigma_set=self.filter_picker.sigma_set() if "sigmaSet" in spec.requires else None,
            n_particles=self.filter_picker.n_particles() if "n_particles" in spec.requires else None,
            data_path=path,
            overrides=self.param_panel.overrides(),
            smoother=self.filter_picker.also_smoother(),
            joseph=self.filter_picker.joseph_form(),
        )

    # ------------------------------------------------------------------
    # Result handling
    # ------------------------------------------------------------------

    def _on_finished(self, payload: dict[str, Any]) -> None:
        if payload.get("cancelled"):
            return
        self._last_result = payload
        self._last_config = self._run_config
        history = payload.get("history") or []
        metrics = payload.get("metrics") or {}
        spec    = payload.get("spec")
        flt_label  = spec.acronym if spec is not None else "Filter"
        smoother_used = bool(payload.get("smoother_used"))

        self._draw(history, smoother_used=smoother_used)

        if smoother_used:
            sm_metrics = payload.get("smoother_metrics") or {}
            # Smoother acronym = filter acronym + "S" stripped of the trailing F.
            # PKF→PKS, EPKF→EPKS, UPKF→UPKS, UKF→UKS, PPF→PPS.
            sm_label = (flt_label[:-1] + "S") if flt_label.endswith("F") else f"{flt_label}-Smoother"
            self.metrics.set_results({flt_label: metrics, sm_label: sm_metrics})
        else:
            self.metrics.set_results({flt_label: metrics})

    def _on_failed(self, exc: Exception) -> None:
        QMessageBox.critical(self, "Filter failed", f"{type(exc).__name__}: {exc}")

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

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------

    def _draw(self, history: list[dict], *, smoother_used: bool = False) -> None:
        if not history:
            return

        x_true   = [s.get("xkp1") for s in history]
        x_hat    = [s.get("Xkp1_update") for s in history]
        y_obs    = [s.get("ykp1") for s in history]
        cov_x    = [s.get("PXXkp1_update") for s in history]
        innov    = [s.get("ikp1") for s in history]

        # ── State ──────────────────────────────────────────────────────
        self.canvas_state.clear()
        ax = self.canvas_state.add_subplot(1, 1, 1)
        if any(v is not None for v in x_true):
            xs = np.array([float(v.ravel()[0]) if v is not None else np.nan for v in x_true])
            ax.plot(xs, label="x true", color="tab:blue", linewidth=0.8)
        xh = np.array([float(v.ravel()[0]) if v is not None else np.nan for v in x_hat])
        ax.plot(xh, label="x filter", color="tab:orange", linewidth=0.8)
        if any(c is not None for c in cov_x):
            sigma = np.array([
                float(np.sqrt(max(c.ravel()[0], 0))) if c is not None else np.nan for c in cov_x
            ])
            ax.fill_between(
                range(len(xh)), xh - 2 * sigma, xh + 2 * sigma,
                alpha=0.2, color="tab:orange", label="±2σ filter",
            )

        if smoother_used:
            x_smooth = [s.get("Xkp1_smooth") for s in history]
            cov_smooth = [s.get("PXXkp1_smooth") for s in history]
            if any(v is not None for v in x_smooth):
                xs_sm = np.array([
                    float(v.ravel()[0]) if v is not None else np.nan for v in x_smooth
                ])
                ax.plot(xs_sm, label="x smoother", color="tab:green", linewidth=1.0)
                if any(c is not None for c in cov_smooth):
                    sigma_sm = np.array([
                        float(np.sqrt(max(c.ravel()[0], 0))) if c is not None else np.nan
                        for c in cov_smooth
                    ])
                    ax.fill_between(
                        range(len(xs_sm)), xs_sm - 2 * sigma_sm, xs_sm + 2 * sigma_sm,
                        alpha=0.15, color="tab:green", label="±2σ smoother",
                    )

        ax.set_xlabel("Time step")
        ax.set_title("State estimate" + (" — filter vs smoother" if smoother_used else ""))
        ax.legend(fontsize=8)
        self.canvas_state.draw()

        # ── Observations ───────────────────────────────────────────────
        self.canvas_obs.clear()
        ax = self.canvas_obs.add_subplot(1, 1, 1)
        ys = np.array([float(v.ravel()[0]) if v is not None else np.nan for v in y_obs])
        ax.plot(ys, color="tab:green", linewidth=0.8)
        ax.set_xlabel("Time step")
        ax.set_title("Observations")
        self.canvas_obs.draw()

        # ── Innovation ─────────────────────────────────────────────────
        self.canvas_innov.clear()
        ax = self.canvas_innov.add_subplot(1, 1, 1)
        if any(v is not None for v in innov):
            iv = np.array([float(v.ravel()[0]) if v is not None else np.nan for v in innov])
            ax.plot(iv, color="tab:red", linewidth=0.6)
            ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
            ax.set_title("Innovation")
        else:
            ax.text(0.5, 0.5, "Innovation not available for this filter",
                    ha="center", va="center", transform=ax.transAxes, color="gray")
        ax.set_xlabel("Time step")
        self.canvas_innov.draw()

    # ------------------------------------------------------------------
    # Save Session
    # ------------------------------------------------------------------

    def _on_save_session(self) -> None:
        if self._last_result is None:
            QMessageBox.information(self, "Nothing to save",
                                    "Run a filter first, then save the session.")
            return

        from datetime import datetime
        suggested = f"gui_session_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        target_str = QFileDialog.getExistingDirectory(
            self, "Choose session destination", suggested,
        )
        if not target_str:
            return
        target = Path(target_str) / suggested
        target.mkdir(parents=True, exist_ok=True)

        # The config of the run on screen, not the widgets edited since.
        self._last_config.save(target / "config.toml")

        # Metrics CSV / LaTeX.
        (target / "metrics.csv").write_text(self.metrics.to_csv_text(), encoding="utf-8")
        (target / "metrics.tex").write_text(self.metrics.to_latex(), encoding="utf-8")

        # History pickle.
        import pickle
        with (target / "history.pkl").open("wb") as fh:
            pickle.dump(self._last_result.get("history", []), fh)

        # Plots.
        plots_dir = target / "plots"
        plots_dir.mkdir(exist_ok=True)
        self.canvas_state.fig.savefig(str(plots_dir / "state.png"), dpi=200, bbox_inches="tight")
        self.canvas_obs.fig.savefig(str(plots_dir / "observations.png"), dpi=200, bbox_inches="tight")
        self.canvas_innov.fig.savefig(str(plots_dir / "innovation.png"), dpi=200, bbox_inches="tight")

        QMessageBox.information(
            self, "Session saved",
            f"Session saved to:\n{target}",
        )
