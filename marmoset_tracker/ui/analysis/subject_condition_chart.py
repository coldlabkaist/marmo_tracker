from __future__ import annotations

from collections import defaultdict
from math import isfinite

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import QToolTip, QWidget

from .axis_labels import draw_axis_titles
from ..tracking_style import TRACKING_COLORS


class SubjectConditionChart(QWidget):
    """Individual recording values and descriptive subject/condition means."""

    COLORS = ("#2664a4", "#bc4b43", "#16825d", "#8a579e", "#b57519", "#008391", "#92614f", "#536075")

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(420, 360)
        self.setMouseTracking(True)
        self.metric = "mean_step"
        self.unit = ""
        self.rows: list[dict] = []
        self.excluded_subject = 0
        self.excluded_condition = 0
        self.excluded_value = 0
        self.excluded_unit = 0
        self._hits: list[tuple[QPointF, dict]] = []

    def set_data(self, rows: list[dict], metric: str, unit: str) -> None:
        if metric not in {"mean_step", "distance"}:
            raise ValueError(f"Unsupported movement metric: {metric}")
        self.metric = metric
        self.unit = str(unit or "")
        self.rows = []
        self.excluded_subject = self.excluded_condition = 0
        self.excluded_value = self.excluded_unit = 0
        for row in rows:
            if row.get("unit") is not None and str(row["unit"]) != self.unit:
                self.excluded_unit += 1
                continue
            subject = str(row.get("subject_id") or "").strip()
            if not subject:
                self.excluded_subject += 1
                continue
            condition = str(row.get("condition") or "").strip()
            if not condition or condition.casefold() in {"unknown", "unassigned"}:
                self.excluded_condition += 1
                continue
            try:
                value = float(row.get(metric))
            except (ValueError, TypeError, OverflowError):
                self.excluded_value += 1
                continue
            if not isfinite(value):
                self.excluded_value += 1
                continue
            self.rows.append({"subject_id": subject, "condition": condition, "value": value,
                              "dataset": str(row.get("dataset") or ""), "track": str(row.get("track") or "")})
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#ffffff"))
        self._hits = []
        title_font = QFont(self.font())
        title_font.setBold(True)
        title_font.setPointSizeF(max(9.0, title_font.pointSizeF() + 1.0))
        painter.setFont(title_font)
        painter.setPen(QColor("#213047"))
        title = "Mean movement per frame" if self.metric == "mean_step" else "Distance over consecutive frames"
        painter.drawText(QRectF(16, 7, self.width() - 32, 24), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, title)
        painter.setFont(self.font())
        ink = QColor(TRACKING_COLORS["ink"])
        painter.save()
        painter.setPen(ink)
        painter.setBrush(ink)
        painter.drawEllipse(QPointF(21, 41), 3.5, 3.5)
        painter.drawText(QPointF(32, 45), "Recording")
        line_x = 48 + painter.fontMetrics().horizontalAdvance("Recording")
        painter.setPen(QPen(ink, 2))
        painter.drawLine(QPointF(line_x, 41), QPointF(line_x + 16, 41))
        painter.drawText(QPointF(line_x + 22, 45), "Subject mean within condition")
        painter.restore()
        painter.setPen(QColor("#536275"))
        excluded = (f"Excluded: {self.excluded_subject} no subject ID, {self.excluded_condition} no condition, "
                    f"{self.excluded_value} no value, {self.excluded_unit} other units")
        painter.drawText(QRectF(16, 51, self.width() - 32, 20), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, excluded)
        plot = QRectF(108, 104, max(1, self.width() - 132), max(1, self.height() - 188))
        label_unit = f"{self.unit}/frame" if self.metric == "mean_step" else self.unit
        y_title = f"{title} ({label_unit})" if label_unit else title
        draw_axis_titles(painter, plot, "Condition", y_title)
        if not self.rows:
            painter.setPen(QColor("#718096"))
            painter.drawText(QRectF(18, 78, self.width() - 36, self.height() - 96), Qt.AlignmentFlag.AlignCenter,
                             "Add a subject ID and condition to recordings with movement data.")
            return

        conditions = list(dict.fromkeys(row["condition"] for row in self.rows))
        subjects = sorted({row["subject_id"] for row in self.rows})
        colors = {subject: QColor(self.COLORS[i % len(self.COLORS)]) for i, subject in enumerate(subjects)}
        groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for row in self.rows:
            groups[(row["condition"], row["subject_id"])].append(row)

        legend_x = 20.0
        legend_limit = self.width() - 150
        displayed = 0
        for subject in subjects:
            label = painter.fontMetrics().elidedText(subject, Qt.TextElideMode.ElideRight, 95)
            required = painter.fontMetrics().horizontalAdvance(label) + 32
            if legend_x + required > legend_limit:
                break
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(colors[subject])
            painter.drawEllipse(QPointF(legend_x + 5, 84), 4, 4)
            painter.setPen(QColor("#435267"))
            painter.drawText(QPointF(legend_x + 14, 88), label)
            legend_x += required
            displayed += 1
        if displayed < len(subjects):
            painter.setPen(QColor("#536275"))
            painter.drawText(QPointF(legend_x, 88), f"+{len(subjects) - displayed} subjects (hover points)")

        values = [row["value"] for row in self.rows]
        lower, upper = min(0.0, min(values)), max(0.0, max(values))
        if lower == upper:
            upper = lower + 1.0
        else:
            pad = (upper - lower) * 0.12
            upper += pad
            if lower < 0:
                lower -= pad
        for i in range(5):
            ratio = i / 4.0
            y = plot.bottom() - ratio * plot.height()
            painter.setPen(QPen(QColor("#e7edf3"), 1.0))
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            painter.setPen(QColor("#536275"))
            painter.drawText(QRectF(44, y - 9, plot.left() - 56, 18), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                             f"{lower + ratio * (upper - lower):.3g}")

        slot = plot.width() / len(conditions)
        for index, condition in enumerate(conditions):
            center = plot.left() + (index + 0.5) * slot
            text = painter.fontMetrics().elidedText(condition, Qt.TextElideMode.ElideRight, max(1, int(slot - 6)))
            painter.setPen(QColor("#435267"))
            painter.drawText(QRectF(center - slot / 2, plot.bottom() + 6, slot, 20), Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, text)
            visible = [subject for subject in subjects if groups.get((condition, subject))]
            spacing = min(max(0.0, slot - 12), 180.0) / max(1, len(visible))
            for label_index, subject in enumerate(visible):
                entries = groups[(condition, subject)]
                x = center + (label_index - (len(visible) - 1) / 2) * spacing
                color = colors[subject]
                mean = sum(row["value"] for row in entries) / len(entries)
                mean_y = plot.bottom() - (mean - lower) / (upper - lower) * plot.height()
                painter.setPen(QPen(QColor("#ffffff"), 4))
                painter.drawLine(QPointF(x - 11, mean_y), QPointF(x + 11, mean_y))
                painter.setPen(QPen(color, 2))
                painter.drawLine(QPointF(x - 11, mean_y), QPointF(x + 11, mean_y))
                spread = min(12.0, spacing * 0.3)
                for row_index, row in enumerate(entries):
                    jitter = 0.0 if len(entries) == 1 else spread * (2.0 * row_index / (len(entries) - 1) - 1.0)
                    y = plot.bottom() - (row["value"] - lower) / (upper - lower) * plot.height()
                    point = QPointF(x + jitter, y)
                    painter.setPen(QPen(QColor("#ffffff"), 1))
                    painter.setBrush(color)
                    painter.drawEllipse(point, 4.5, 4.5)
                    self._hits.append((point, row))
                if spacing >= 25:
                    painter.setPen(QColor("#718096"))
                    painter.drawText(QRectF(x - spacing / 2, plot.bottom() + 26, spacing, 18), Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, f"n={len(entries)}")

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        position = event.position()
        closest = min(self._hits, key=lambda hit: (hit[0].x() - position.x()) ** 2 + (hit[0].y() - position.y()) ** 2, default=None)
        if closest is not None and (closest[0].x() - position.x()) ** 2 + (closest[0].y() - position.y()) ** 2 <= 100:
            row = closest[1]
            unit = f"{self.unit}/frame" if self.metric == "mean_step" else self.unit
            QToolTip.showText(event.globalPosition().toPoint(),
                              f"Subject: {row['subject_id']}\nCondition: {row['condition']}\nDataset: {row['dataset']}\nTrack: {row['track']}\nValue: {row['value']:.5g} {unit}", self)
        else:
            QToolTip.hideText()
        super().mouseMoveEvent(event)
