"""Read-only table for MSE / MAE / NEES / NIS metrics."""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

DEFAULT_METRICS = ("mse_total", "mae_total", "nees_mean", "nis_mean")


class MetricsTable(QWidget):
    """A small ``QTableWidget`` with one column per filter and one row per metric."""

    def __init__(
        self,
        parent: QWidget | None = None,
        metrics: tuple[str, ...] = DEFAULT_METRICS,
    ) -> None:
        super().__init__(parent)
        self._metrics = metrics

        self.table = QTableWidget(len(metrics), 0)
        self.table.setVerticalHeaderLabels(list(metrics))
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch,
        )
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)

        self.btn_csv = QPushButton("Export CSV…")
        self.btn_csv.clicked.connect(self._on_export_csv)

        self.btn_tex = QPushButton("Copy LaTeX")
        self.btn_tex.clicked.connect(self._on_copy_latex)

        bot = QHBoxLayout()
        bot.addStretch(1)
        bot.addWidget(self.btn_csv)
        bot.addWidget(self.btn_tex)

        layout = QVBoxLayout(self)
        layout.addWidget(self.table)
        layout.addLayout(bot)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_results(self, results: dict[str, dict[str, float]]) -> None:
        """``results = {column_label: {metric_name: value}}``."""
        self.table.clear()
        self.table.setRowCount(len(self._metrics))
        self.table.setColumnCount(len(results))
        self.table.setVerticalHeaderLabels(list(self._metrics))
        self.table.setHorizontalHeaderLabels(list(results))

        for col, (_label, mp) in enumerate(results.items()):
            for row, key in enumerate(self._metrics):
                v = mp.get(key)
                text = "—" if v is None or not isinstance(v, (int, float)) else f"{v:.4f}"
                item = QTableWidgetItem(text)
                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                )
                self.table.setItem(row, col, item)

    def to_csv_text(self) -> str:
        labels = [
            self.table.horizontalHeaderItem(c).text() if self.table.horizontalHeaderItem(c) else f"col{c}"
            for c in range(self.table.columnCount())
        ]
        lines = ["metric," + ",".join(labels)]
        for r in range(self.table.rowCount()):
            metric = self.table.verticalHeaderItem(r).text()
            cells = []
            for c in range(self.table.columnCount()):
                item = self.table.item(r, c)
                cells.append(item.text() if item else "")
            lines.append(f"{metric}," + ",".join(cells))
        return "\n".join(lines) + "\n"

    def to_latex(self) -> str:
        labels = [
            self.table.horizontalHeaderItem(c).text() if self.table.horizontalHeaderItem(c) else f"col{c}"
            for c in range(self.table.columnCount())
        ]
        col_spec = "l" + "c" * len(labels)
        lines = [
            r"\begin{tabular}{" + col_spec + "}",
            r"\toprule",
            "Metric & " + " & ".join(labels) + r" \\",
            r"\midrule",
        ]
        for r in range(self.table.rowCount()):
            metric = self.table.verticalHeaderItem(r).text().replace("_", r"\_")
            cells = []
            for c in range(self.table.columnCount()):
                item = self.table.item(r, c)
                cells.append(item.text() if item else "")
            lines.append(metric + " & " + " & ".join(cells) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _on_export_csv(self) -> None:
        path_str, _ = QFileDialog.getSaveFileName(
            self, "Export metrics", "metrics.csv", "CSV (*.csv)",
        )
        if not path_str:
            return
        from pathlib import Path

        Path(path_str).write_text(self.to_csv_text(), encoding="utf-8")

    def _on_copy_latex(self) -> None:
        from PyQt6.QtWidgets import QApplication

        QApplication.clipboard().setText(self.to_latex())
