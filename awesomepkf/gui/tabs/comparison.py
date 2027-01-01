"""Comparison tab — multiple filters on the same trajectory.

Strategy: pick one model, choose a checklist of filters (and per-filter
sigma-set / particle count when relevant), simulate (or load) one shared
trajectory, then run each filter against it.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PyQt6.QtCore import Qt, QThread
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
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
from awesomepkf.gui.smoother_mapping import (
    JOSEPH_LABEL,
    JOSEPH_TOOLTIP,
    SMOOTHER_MAP,
)
from awesomepkf.gui.widgets.data_source_panel import DataSourcePanel
from awesomepkf.gui.widgets.metrics_table import MetricsTable
from awesomepkf.gui.widgets.mpl_canvas import MplCanvas
from awesomepkf.gui.widgets.param_panel import ParamPanel
from awesomepkf.gui.workers.filter_worker import FilterJob, FilterWorker, failure_text

# Reuse the model picker from FilterPicker (without the filter combo).
from awesomepkf.models.linear import ModelFactoryLinear
from awesomepkf.models.nonlinear import ModelFactoryNonLinear


class ComparisonTab(QWidget):
    """Run several filters back-to-back on a shared model."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        # ── Model + filter selection ──────────────────────────────────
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

        self._filter_checks: dict[str, QCheckBox] = {}
        filt_box = QGroupBox("Filters to compare")
        filt_layout = QVBoxLayout(filt_box)
        for name in sorted(FILTER_SPECS):
            cb = QCheckBox(FILTER_SPECS[name].acronym)
            cb.setProperty("filter_name", name)
            self._filter_checks[name] = cb
            filt_layout.addWidget(cb)
        # Sensible defaults.
        for n in ("epkf", "upkf", "ppf"):
            if n in self._filter_checks:
                self._filter_checks[n].setChecked(True)

        self.chk_smoother = QCheckBox("Also run smoothers (when available)")
        self.chk_smoother.setToolTip(
            "When ticked, each filter that has a registered smoother runs both "
            "its forward and backward passes. Filters without a smoother (PF) "
            "are unaffected — only their forward output appears in the table."
        )
        self.chk_joseph = QCheckBox(JOSEPH_LABEL)
        self.chk_joseph.setToolTip(JOSEPH_TOOLTIP)

        cfg_box = QGroupBox("Shared configuration")
        cfg_form = QFormLayout(cfg_box)
        cfg_form.addRow("Model:", self.cmb_model)
        cfg_form.addRow("Sigma-point set (UKF/UPKF):", self.cmb_sigma)
        cfg_form.addRow("Particles (PF/PPF):", self.spn_particles)
        cfg_form.addRow("", self.chk_smoother)
        cfg_form.addRow("", self.chk_joseph)

        self.param_panel = ParamPanel(self)
        self.data_panel  = DataSourcePanel(self)

        self.btn_run    = QPushButton("Run comparison")
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setEnabled(False)
        self.progress   = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setVisible(False)
        self.lbl_status = QLabel("")

        button_row = QHBoxLayout()
        button_row.addWidget(self.btn_run)
        button_row.addWidget(self.btn_cancel)
        button_row.addStretch(1)

        left = QVBoxLayout()
        left.addWidget(cfg_box)
        left.addWidget(filt_box)
        left.addWidget(self.param_panel)
        left.addWidget(self.data_panel)
        left.addLayout(button_row)
        left.addWidget(self.progress)
        left.addWidget(self.lbl_status)
        left.addStretch(1)
        left_w = QWidget()
        left_w.setLayout(left)

        # ── Right: comparison plot + metrics ──────────────────────────
        self.canvas  = MplCanvas(self)
        self.metrics = MetricsTable(self)
        right = QVBoxLayout()
        right.addWidget(self.canvas, 3)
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
        self.cmb_model.currentTextChanged.connect(self._on_model_changed)
        self.btn_run.clicked.connect(self._on_run)
        self.btn_cancel.clicked.connect(self._on_cancel)

        # State: queue of (filter_name, FilterJob).
        self._queue: list[FilterJob] = []
        self._all_results: dict[str, dict] = {}
        self._all_histories: dict[str, list] = {}
        self._smoother_histories: dict[str, list] = {}
        self._warnings: dict[str, dict[str, str]] = {}
        self._failures: dict[str, str] = {}
        self._cancelled = False
        self._thread: QThread | None = None
        self._worker: FilterWorker | None = None

        # Init.
        self._on_model_changed(self.cmb_model.currentText())

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _refresh_model_list(self) -> None:
        models = sorted(set(ModelFactoryLinear.list_models() + ModelFactoryNonLinear.list_models()))
        self.cmb_model.clear()
        self.cmb_model.addItems(models)

    def _on_model_changed(self, name: str) -> None:
        """Reload param form and toggle filter compatibility for the new model."""
        self.param_panel.load_model(name)
        self._update_filter_compatibility(name)

    def _update_filter_compatibility(self, name: str) -> None:
        """Enable/disable each filter checkbox based on model structure.

        Rules derived from filter constraints:
        - PKF      : linear models only.
        - PF       : non-augmented (R must be invertible) and non-pairwise.
        - PPF      : non-augmented.
        - UKF      : non-pairwise.
        - EPKF/UPKF: broadly compatible (rare runtime quirks bubble up).
        """
        is_linear = name in ModelFactoryLinear.list_models()
        try:
            factory = ModelFactoryLinear if is_linear else ModelFactoryNonLinear
            model = factory.create(name)
        except Exception:
            for cb in self._filter_checks.values():
                cb.setEnabled(True)
                cb.setToolTip("")
            return

        augmented = bool(getattr(model, "augmented", False))
        pairwise = bool(getattr(model, "pairwiseModel", False))

        compat = {
            "pkf":  (is_linear,                            "linear models only"),
            "epkf": (True,                                 ""),
            "upkf": (True,                                 ""),
            "ukf":  (not pairwise,                         "incompatible with pairwise models"),
            "pf":   (not augmented and not pairwise,       "needs invertible R (excludes augmented and pairwise)"),
            "ppf":  (not augmented,                        "needs invertible R (excludes augmented models)"),
        }

        for fname, cb in self._filter_checks.items():
            ok, reason = compat.get(fname, (True, ""))
            cb.setEnabled(ok)
            if not ok:
                cb.setChecked(False)
                cb.setToolTip(f"Disabled — {reason}")
            else:
                cb.setToolTip("")

    def _selected_filters(self) -> list[str]:
        return [n for n, cb in self._filter_checks.items() if cb.isChecked()]

    def apply_config(self, cfg) -> None:
        """Apply a SessionConfig — model + sigma + particles + overrides only.

        Filter checkboxes are intentionally left untouched so the user can
        compare several filters on the preset's model. The smoother / Joseph
        toggles ARE applied so a "smoother demo" preset auto-enables them.
        """
        self.cmb_model.setCurrentText(cfg.model_name)
        if cfg.sigma_set:
            self.cmb_sigma.setCurrentText(cfg.sigma_set)
        if cfg.n_particles:
            self.spn_particles.setValue(int(cfg.n_particles))
        # setCurrentText fires no signal when the model is unchanged: reload
        # the panel here so edits from before the preset do not survive it.
        self.param_panel.load_model(cfg.model_name)
        self.param_panel.apply_overrides(cfg.overrides)
        self.chk_smoother.setChecked(bool(cfg.smoother))
        self.chk_joseph.setChecked(bool(cfg.joseph))

    def _build_jobs(self) -> list[FilterJob]:
        names = self._selected_filters()
        if not names:
            raise ValueError("Tick at least one filter to compare.")

        mode = self.data_panel.mode()
        path = self.data_panel.file_path()
        if mode == DataSourcePanel.MODE_FILE and path is None:
            raise ValueError("Choose a CSV file or switch back to Simulation mode.")

        overrides = self.param_panel.overrides()
        also_smoother = self.chk_smoother.isChecked()
        joseph = self.chk_joseph.isChecked()
        jobs: list[FilterJob] = []
        for n in names:
            spec = FILTER_SPECS[n]
            jobs.append(FilterJob(
                filter_name=n,
                model_name=self.cmb_model.currentText(),
                mode=mode,
                n_steps=self.data_panel.n_steps(),
                seed=self.data_panel.seed(),
                sigma_set=self.cmb_sigma.currentText() if "sigmaSet" in spec.requires else None,
                n_particles=self.spn_particles.value() if "n_particles" in spec.requires else None,
                data_path=path,
                overrides=overrides,
                # PF has no smoother — leave the flag alone to keep the
                # downstream "smoother_used" payload truthful.
                smoother=also_smoother and n in SMOOTHER_MAP,
                joseph=joseph,
            ))
        return jobs

    # ------------------------------------------------------------------
    # Run sequence
    # ------------------------------------------------------------------

    def _on_run(self) -> None:
        if self._thread is not None and self._thread.isRunning():
            return
        try:
            self._queue = self._build_jobs()
        except Exception as exc:
            QMessageBox.warning(self, "Invalid configuration", str(exc))
            return

        self._all_results.clear()
        self._all_histories.clear()
        self._smoother_histories.clear()
        self._warnings.clear()
        self._failures.clear()
        self._cancelled = False
        # The results on screen must belong to this run, also if it fails or is cancelled.
        self.metrics.set_results({})
        self.canvas.clear()
        self._set_running(True)
        self._run_next_in_queue()

    def _on_cancel(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
        self._cancelled = True
        self._queue.clear()
        self.btn_cancel.setEnabled(False)

    def _run_next_in_queue(self) -> None:
        if not self._queue:
            self._set_running(False)
            self._render_all()
            self._report_failures()
            return

        job = self._queue.pop(0)
        self._current_job = job
        self.lbl_status.setText(f"Running {job.filter_name.upper()}…")

        self._thread = QThread(self)
        self._worker = FilterWorker(job)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.finished.connect(lambda res, j=job: self._on_one_finished(res, j))
        self._worker.failed.connect(lambda exc, j=job: self._on_one_failed(exc, j))
        self._worker.finished.connect(self._cleanup_thread)
        self._worker.failed.connect(self._cleanup_thread)
        self._thread.start()

    def _on_one_finished(self, payload: dict[str, Any], job: FilterJob) -> None:
        if payload.get("cancelled"):
            return
        spec = FILTER_SPECS[job.filter_name]
        self._all_results[spec.acronym]   = payload.get("metrics") or {}
        self._all_histories[spec.acronym] = payload.get("history") or []
        self._warnings[spec.acronym]      = payload["warnings"]
        if payload.get("smoother_error"):
            self._failures[SMOOTHER_MAP[job.filter_name].smoother_acronym] = payload["smoother_error"]

        # If this filter also ran its smoother, register a second logical
        # column (e.g. PKS next to PKF) keyed by the smoother acronym.
        if payload.get("smoother_used"):
            sm_spec = SMOOTHER_MAP.get(job.filter_name)
            sm_label = sm_spec.smoother_acronym if sm_spec else f"{spec.acronym}-S"
            self._all_results[sm_label] = payload.get("smoother_metrics") or {}
            # Smoother trace stored separately so the plot can dash it
            # apart from the filter line.
            self._smoother_histories[sm_label] = payload.get("history") or []

    def _on_one_failed(self, exc: Exception, job: FilterJob) -> None:
        spec = FILTER_SPECS[job.filter_name]
        self._failures[spec.acronym] = failure_text(exc)

    def _report_failures(self) -> None:
        if not self._failures:
            return
        lines = [f"  • {acronym}: {msg}" for acronym, msg in self._failures.items()]
        QMessageBox.warning(
            self,
            "Some filters failed",
            "These filters or smoothers failed on the selected model; "
            "the results of the others are shown:\n\n" + "\n".join(lines),
        )

    def _cleanup_thread(self) -> None:
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(2_000)
        self._thread = None
        self._worker = None
        # Recurse into the next job.
        self._run_next_in_queue()

    def _set_running(self, on: bool) -> None:
        self.btn_run.setEnabled(not on)
        self.btn_cancel.setEnabled(on)
        self.progress.setVisible(on)
        if not on:
            self.lbl_status.setText(
                "Cancelled." if self._cancelled
                else "Done." if self._all_histories
                else "All filters failed."
            )

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _render_all(self) -> None:
        if not self._all_histories:
            return

        # Re-order columns so each smoother sits right next to its filter.
        # The filter→smoother mapping uses the lowercase filter name as key,
        # but in _all_results the keys are acronyms (e.g. "PKF", "PKS").
        flt_to_sm = {
            FILTER_SPECS[fname].acronym: spec.smoother_acronym
            for fname, spec in SMOOTHER_MAP.items()
            if fname in FILTER_SPECS
        }
        ordered: dict[str, dict] = {}
        for flt_label in self._all_histories:
            ordered[flt_label] = self._all_results.get(flt_label, {})
            sm_label = flt_to_sm.get(flt_label)
            if sm_label and sm_label in self._all_results:
                ordered[sm_label] = self._all_results[sm_label]
        self.metrics.set_results(ordered, self._warnings)

        self.canvas.clear()
        ax = self.canvas.add_subplot(1, 1, 1)

        # Take ground truth from the first available history.
        first = next(iter(self._all_histories.values()))
        x_true_arr = np.array([
            float(s["xkp1"].ravel()[0]) if s.get("xkp1") is not None else np.nan
            for s in first
        ])
        if not np.all(np.isnan(x_true_arr)):
            ax.plot(x_true_arr, color="black", linewidth=1.0, label="x true")

        cmap = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown"]
        for i, (label, hist) in enumerate(self._all_histories.items()):
            color = cmap[i % len(cmap)]
            xs = np.array([
                float(s["Xkp1_update"].ravel()[0]) if s.get("Xkp1_update") is not None else np.nan
                for s in hist
            ])
            ax.plot(xs, label=label, color=color, linewidth=0.8, alpha=0.85)

            # Smoother trace (same colour, dashed) — uses Xkp1_smooth which
            # was merged into the filter's history dict by the worker.
            sm_label = flt_to_sm.get(label)
            if sm_label and sm_label in self._smoother_histories:
                xs_sm = np.array([
                    float(s["Xkp1_smooth"].ravel()[0]) if s.get("Xkp1_smooth") is not None else np.nan
                    for s in self._smoother_histories[sm_label]
                ])
                if not np.all(np.isnan(xs_sm)):
                    ax.plot(
                        xs_sm, label=sm_label, color=color,
                        linewidth=1.1, linestyle="--", alpha=0.95,
                    )

        ax.set_xlabel("Time step")
        ax.set_title("State estimates — comparison")
        self.canvas.legend(ax, len(first))
        self.canvas.draw()
