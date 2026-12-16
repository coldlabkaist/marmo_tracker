from __future__ import annotations

from math import dist, isfinite

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import QWidget

from ...track_analysis import is_track_boundary, movement_steps
from .axis_labels import draw_axis_titles


def _frame_series(tracks: dict, metric: str, radius_mm: float = 0.0) -> dict[str, list[tuple[int, float]]]:
    """Compute only values supported by the recorded SIDE frames."""
    if metric == "movement":
        series = {}
        for label, rows in tracks.items():
            ordered = sorted(rows, key=lambda row: row[0])
            values = list(movement_steps(ordered, radius_mm))
            if values:
                series[label] = values
        return series
    if metric == "inter_distance":
        red = {row[0]: row[1] for row in tracks.get("red", [])}
        green = {row[0]: row[1] for row in tracks.get("green", [])}
        values = [(int(frame), dist(red[frame], green[frame])) for frame in sorted(red.keys() & green.keys())]
        return {"pair": values} if values else {}
    raise ValueError(f"Unknown time-series metric: {metric}")


class ProjectTimeSeriesPlot(QWidget):
    COLORS = {"red": QColor("#cc4842"), "green": QColor("#16825d"), "yellow": QColor("#bf9200"), "pair": QColor("#356aa0")}

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.series: dict[str, list[tuple[int, float]]] = {}
        self.metric = "movement"
        self.break_frames: dict[str, set[int]] = {}
        self.setMinimumSize(420, 300)

    def set_tracks(self, tracks: dict, metric: str, radius_mm: float = 0.0) -> None:
        self.metric = metric
        by_label = {label: {int(row[0]) for row in rows if len(row) > 3 and is_track_boundary(row[3])}
                    for label, rows in tracks.items()}
        self.break_frames = by_label if metric == "movement" else {"pair": set().union(*by_label.values())}
        self.series = {label: [(frame, value) for frame, value in values if isfinite(value)]
                       for label, values in _frame_series(tracks, metric, radius_mm).items()}
        self.series = {label: values for label, values in self.series.items() if values}
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#ffffff"))
        title_font = QFont(self.font())
        title_font.setBold(True)
        title_font.setPointSizeF(max(9.0, title_font.pointSizeF() + 1.0))
        painter.setFont(title_font)
        painter.setPen(QColor("#213047"))
        title = "Movement over time" if self.metric == "movement" else "Red–green distance over time"
        painter.drawText(QRectF(18, 9, self.width() - 36, 24), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, title)
        painter.setFont(self.font())
        painter.setPen(QColor("#5e6c7c"))
        subtitle = "Consecutive SIDE frames; gaps/reselections are not connected" if self.metric == "movement" else "Shared SIDE frames; gaps/reselections are not connected"
        painter.drawText(QRectF(18, 33, self.width() - 36, 22), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, subtitle)
        plot = QRectF(108, 88, max(1, self.width() - 132), max(1, self.height() - 172))
        y_title = "Movement (mm/frame)" if self.metric == "movement" else "Red–green distance (mm)"
        draw_axis_titles(painter, plot, "SIDE frame (zero-based)", y_title)
        if not self.series:
            painter.setPen(QColor("#718096"))
            painter.drawText(QRectF(20, 58, self.width() - 40, self.height() - 76), Qt.AlignmentFlag.AlignCenter,
                             "Select a project pair with track data.")
            return

        samples = [point for values in self.series.values() for point in values]
        x_min, x_max = min(item[0] for item in samples), max(item[0] for item in samples)
        if x_min == x_max:
            x_max = x_min + 1
        y_max = max(item[1] for item in samples)
        y_max = y_max * 1.12 if y_max > 0 else 1.0
        for i in range(5):
            ratio = i / 4.0
            y = plot.bottom() - ratio * plot.height()
            painter.setPen(QPen(QColor("#e7edf3"), 1.0))
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            painter.setPen(QColor("#536275"))
            painter.drawText(QRectF(44, y - 9, plot.left() - 56, 18), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{ratio * y_max:.3g}")
            x = plot.left() + ratio * plot.width()
            painter.drawText(QRectF(x - 35, plot.bottom() + 5, 70, 18), Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
                             f"{round(x_min + ratio * (x_max - x_min))}")

        legend_x = 100.0
        for label, values in sorted(self.series.items()):
            color = self.COLORS.get(label, QColor("#536f91"))
            painter.setPen(QPen(color, 2))
            painter.drawLine(QPointF(legend_x, 69), QPointF(legend_x + 14, 69))
            painter.setPen(QColor("#435267"))
            painter.drawText(QPointF(legend_x + 20, 73), {"red": "Red", "green": "Green", "yellow": "Yellow", "pair": "Red–green"}.get(label, label))
            legend_x += 105.0
            painter.setPen(QPen(color, 1.5))
            polygon = QPolygonF()
            previous_frame = None
            for frame, value in values:
                x = plot.left() + (frame - x_min) / (x_max - x_min) * plot.width()
                y = plot.bottom() - value / y_max * plot.height()
                if previous_frame is not None and (frame != previous_frame + 1 or frame in self.break_frames.get(label, set())):
                    if len(polygon) == 1:
                        painter.drawPoint(polygon[0])
                    else:
                        painter.drawPolyline(polygon)
                    polygon = QPolygonF()
                polygon.append(QPointF(x, y))
                previous_frame = frame
            if len(polygon) == 1:
                painter.drawPoint(polygon[0])
            elif polygon:
                painter.drawPolyline(polygon)
