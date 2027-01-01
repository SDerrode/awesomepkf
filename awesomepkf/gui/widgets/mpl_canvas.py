"""Matplotlib canvas embedded in Qt with the standard navigation toolbar."""

from __future__ import annotations

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PyQt6.QtWidgets import QFileDialog, QPushButton, QVBoxLayout, QWidget


class MplCanvas(QWidget):
    """Resizable matplotlib widget with toolbar and a Save-PNG shortcut."""

    def __init__(
        self,
        parent: QWidget | None = None,
        figsize: tuple[float, float] = (8.0, 4.5),
        dpi: int = 100,
    ) -> None:
        super().__init__(parent)
        self.fig = Figure(figsize=figsize, dpi=dpi, constrained_layout=True)
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)

        self.btn_save = QPushButton("Save PNG…")
        self.btn_save.clicked.connect(self._on_save)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(self.btn_save)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def clear(self) -> None:
        self.fig.clear()
        self.canvas.draw_idle()

    def add_subplot(self, *args, **kwargs):
        return self.fig.add_subplot(*args, **kwargs)

    @staticmethod
    def legend(ax, n_points: int) -> None:
        """Legend in the emptiest corner; fixed on long runs, where the search takes a second."""
        ax.legend(fontsize=8, loc="best" if n_points <= 10_000 else "upper right")

    def draw(self) -> None:
        self.canvas.draw_idle()

    # ------------------------------------------------------------------
    # Save action
    # ------------------------------------------------------------------

    def _on_save(self) -> None:
        path_str, _ = QFileDialog.getSaveFileName(
            self, "Save plot", "plot.png",
            "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)",
        )
        if not path_str:
            return
        self.fig.savefig(path_str, dpi=200, bbox_inches="tight")
