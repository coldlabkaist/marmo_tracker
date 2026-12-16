from __future__ import annotations

from collections import defaultdict
from math import ceil, floor, isfinite, log10

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import QToolTip, QWidget

from ...recording_statistics import RecordingMean
from .axis_labels import draw_axis_titles
from ..tracking_style import TRACKING_COLORS


def _comparison_ticks(low: float, high: float) -> list[float]:
    """Use round intervals with room for roughly five labels."""
    if high == low:
        high = low + 1.0
    target = high / 4 - low / 4
    if target == 0:
        return [low, high]
    magnitude = 10.0 ** floor(log10(target)) or target
    factor = next((size for size in (1, 2, 2.5, 5) if size * magnitude >= target), 10)
    step = factor * magnitude
    first = floor(low / step)
    last = max(first + 1, ceil(high / step))
    ticks = [i * step for i in range(first, last + 1)]
    if not isfinite(ticks[0]):
        ticks[0] = low
    if not isfinite(ticks[-1]):
        ticks[-1] = high
    return ticks


class ConditionDotPlot(QWidget):
    """Recording values grouped by recording or summarized by condition."""

    COLORS = {"red": QColor("#cc4842"), "green": QColor("#16825d"), "yellow": QColor("#bf9200"), "pair": QColor("#356aa0")}

    def __init__(self, parent=None, *, compact: bool = False) -> None:
        super().__init__(parent)
        self.compact = compact
        self.rows: list[dict] = []
        self.recordings: dict[str, str] | None = None
        self.bars: dict[str, RecordingMean] | None = None
        self.brackets: dict[tuple[str, str], str] = {}
        self.pairwise = False
        self._point_hits: list[tuple[QPointF, str]] = []
        self._bar_hits: list[tuple[QRectF, str]] = []
        self.title = "Condition comparison"
        self.unit = ""
        self.observation_name = "video pair"
        self.pair_legend = "Pair"
        self.empty_message = "No comparable values. Add track data to the project."
        self._hits: list[tuple[QPointF, dict]] = []
        minimum_size = (340, 270) if compact else (420, 340)
        self.setMinimumSize(*minimum_size)
        self.setMouseTracking(True)

    def set_data(self, rows: list[dict], title: str, unit: str, observation_name: str = "video pair",
                 pair_legend: str = "Pair", *, recordings: dict[str, str] | None = None,
                 bars: dict[str, RecordingMean] | None = None, brackets: dict[tuple[str, str], str] | None = None,
                 pairwise: bool = False) -> None:
        clean = []
        for row in rows:
            try:
                value = float(row.get("value"))
            except (TypeError, ValueError, OverflowError):
                continue
            if not isfinite(value):
                continue
            clean.append({"condition": str(row.get("condition") or "Unassigned"),
                          "label": str(row.get("label") or "pair").lower(),
                          "value": value, "pair": str(row.get("pair") or ""), "pair_id": row.get("pair_id"),
                          "subject": str(row.get("subject") or "")})
        self.rows = clean
        self.recordings = recordings
        self.bars = bars
        self.brackets = brackets or {}
        self.pairwise = pairwise
        self.title = str(title)
        self.unit = str(unit)
        self.observation_name = observation_name
        self.pair_legend = pair_legend
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#ffffff"))
        self._hits = []
        self._bar_hits = []
        self._point_hits = []

        title_font = QFont(self.font())
        title_font.setBold(True)
        title_font.setPointSizeF(max(9.0, title_font.pointSizeF() + 1.0))
        painter.setFont(title_font)
        painter.setPen(QColor(TRACKING_COLORS["ink"] if self.compact else "#213047"))
        painter.drawText(QRectF(18, 9, self.width() - 36, 24), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self.title)
        painter.setFont(self.font())
        by_recording = self.recordings is not None
        axis_title = "Recording" if by_recording else "Condition"
        if self.bars is not None:
            step = painter.fontMetrics().height() + 9
            capacity = max(1, (self.height() - 202) // step)
            levels = min(capacity, len(self.brackets))
            top = 58 + levels * step
            plot = QRectF(78, top, self.width() - 96, self.height() - top - 53)
            caption = "Mean ± SEM   ·   One dot per " + ("pair" if self.pairwise else "animal")
            if self.brackets:
                if levels < len(self.brackets):
                    caption += f"   ·   {levels}/{len(self.brackets)} brackets shown"
                self._draw_brackets(painter, plot, step, levels)
            painter.setPen(QColor(TRACKING_COLORS["muted"]))
            painter.drawText(QRectF(18, 32, self.width() - 36, 18), Qt.AlignmentFlag.AlignLeft, caption)
            draw_axis_titles(painter, plot, "", self.unit, y_center_x=14)
        elif self.compact:
            plot = QRectF(86, 70, self.width() - 104, self.height() - 140)
            draw_axis_titles(painter, plot, axis_title, self.unit, x_top_offset=44, y_center_x=14)
        else:
            painter.setPen(QColor("#5e6c7c"))
            painter.drawText(QRectF(18, 32, self.width() - 36, 22), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                             f"Each point: {self.observation_name}" if by_recording else
                             f"Each point: {self.observation_name}   |   Line: condition / label mean")
            plot = QRectF(108, 88, max(1, self.width() - 132), max(1, self.height() - 172))
            y_title = f"{self.title} ({self.unit})" if self.unit else self.title
            draw_axis_titles(painter, plot, axis_title, y_title)

        if not self.rows:
            painter.setPen(QColor("#718096"))
            painter.drawText(QRectF(20, 58, self.width() - 40, self.height() - 76), Qt.AlignmentFlag.AlignCenter,
                             self.empty_message)
            return

        groups = self.recordings if by_recording else {row["condition"]: row["condition"] for row in self.rows}
        labels = list(dict.fromkeys(row["label"] for row in self.rows)) if self.bars is None else []
        labels.sort(key=lambda label: ({"red": 0, "green": 1, "yellow": 2, "pair": 3}.get(label, 4), label))
        grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for row in self.rows:
            key = row["pair_id"] if by_recording else row["condition"]
            grouped[(key, row["label"])].append(row)

        legend_x = 20.0
        legend_y = 46.0 if self.compact else 65.0
        for label in labels:
            color = self.COLORS.get(label, QColor("#536f91"))
            self._draw_marker(painter, QPointF(legend_x + 5, legend_y), label, color, 4.0)
            text = {"red": "Red", "green": "Green", "yellow": "Yellow", "pair": self.pair_legend}.get(label, label)
            painter.setPen(QColor("#435267"))
            painter.drawText(QPointF(legend_x + 15, legend_y + 4), text)
            legend_x += min(130.0, painter.fontMetrics().horizontalAdvance(text) + 32.0)
        if self.compact and not by_recording:
            painter.setPen(QPen(QColor(TRACKING_COLORS["ink"]), 2))
            painter.drawLine(QPointF(legend_x, legend_y), QPointF(legend_x + 16, legend_y))
            mean_caption = "Condition mean" if labels == ["pair"] else "Mean by condition and label"
            painter.drawText(QPointF(legend_x + 22, legend_y + 4), mean_caption)

        if self.bars is not None:
            values = [1.12 * (bar.mean + (bar.sem or 0)) for bar in self.bars.values()] or [0.0]
            values.extend(1.12 * row["value"] for row in self.rows)
        else:
            values = [row["value"] for row in self.rows]
        lower, upper = min(0.0, min(values)), max(0.0, max(values))
        if self.compact:
            ticks = _comparison_ticks(lower, upper)
            lower, upper = ticks[0], ticks[-1]
            decimals = max(0, 1 - floor(log10(ticks[1] - ticks[0])))
            if decimals > 4 or max(abs(lower), abs(upper)) >= 1e8:
                labels_y = [f"{tick:.3g}" for tick in ticks]
            else:
                labels_y = [f"{tick:,.{decimals}f}" for tick in ticks]
                if decimals:
                    labels_y = [label.rstrip("0").rstrip(".") for label in labels_y]
        else:
            if upper == lower:
                upper = lower + 1.0
            else:
                padding = (upper - lower) * 0.12
                upper += padding
                if lower < 0:
                    lower -= padding
            ticks = [lower + i / 4 * (upper - lower) for i in range(5)]
            labels_y = [f"{tick:.3g}" for tick in ticks]
        tick_left = 26 if self.compact else 44
        tick_width = plot.left() - tick_left - (8 if self.compact else 12)
        for tick, caption in zip(ticks, labels_y):
            y = plot.bottom() - (tick - lower) / (upper - lower) * plot.height()
            painter.setPen(QPen(QColor("#e7edf3"), 1.0))
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            painter.setPen(QColor("#536275"))
            painter.drawText(QRectF(tick_left, y - 9, tick_width, 18),
                             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, caption)

        slot = plot.width() / len(groups)
        for index, (key, name) in enumerate(groups.items()):
            center = plot.left() + (index + 0.5) * slot
            if self.bars is not None:
                self._draw_bar(painter, plot, center, slot, key, name, self.bars.get(key), upper)
                continue
            painter.setPen(QColor("#435267"))
            align = Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop
            rect = QRectF(center - slot / 2 + 2, plot.bottom() + 6, slot - 4, 37 if by_recording else 20)
            if by_recording:
                painter.drawText(rect, align | Qt.TextFlag.TextWordWrap, name)
            else:
                text = painter.fontMetrics().elidedText(name, Qt.TextElideMode.ElideRight, max(1, int(slot - 6)))
                painter.drawText(rect, align, text)
            visible_labels = labels if by_recording else [label for label in labels if grouped[(key, label)]]
            cluster_width = min(max(0.0, slot - 10), 220.0 if self.compact else 130.0)
            spacing = cluster_width / max(1, len(visible_labels))
            for label_index, label in enumerate(visible_labels):
                entries = grouped[(key, label)]
                if not entries:
                    continue
                x = center + (label_index - (len(visible_labels) - 1) / 2) * spacing
                color = self.COLORS.get(label, QColor("#536f91"))
                if not by_recording:
                    mean = sum(row["value"] for row in entries) / len(entries)
                    y = plot.bottom() - (mean - lower) / (upper - lower) * plot.height()
                    painter.setPen(QPen(QColor("#ffffff"), 4.0))
                    painter.drawLine(QPointF(x - 12, y), QPointF(x + 12, y))
                    painter.setPen(QPen(color, 2.0))
                    painter.drawLine(QPointF(x - 12, y), QPointF(x + 12, y))
                # Jitter keeps identical values visible without implying a time axis.
                spread = min(12.0, spacing * 0.28)
                for row_index, row in enumerate(entries):
                    offset = 0.0 if len(entries) == 1 else spread * (2.0 * row_index / (len(entries) - 1) - 1.0)
                    y = plot.bottom() - (row["value"] - lower) / (upper - lower) * plot.height()
                    point = QPointF(x + offset, y)
                    self._draw_marker(painter, point, label, color, 4.5)
                    self._hits.append((point, row))
                if not by_recording and spacing >= 25:
                    painter.setPen(QColor("#718096"))
                    painter.drawText(QRectF(x - spacing / 2, plot.bottom() + 25, spacing, 17), Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, f"n={len(entries)}")

    def _draw_brackets(self, painter: QPainter, plot: QRectF, step: int, levels: int) -> None:
        order = {key: i for i, key in enumerate(self.recordings)}
        slot = plot.width() / len(order)
        spans = sorted(self.brackets, key=lambda pair: order[pair[1]] - order[pair[0]])
        painter.save()
        painter.setPen(QPen(QColor(TRACKING_COLORS["ink"]), 1.0))
        for i, pair in enumerate(spans[:levels]):
            text = self.brackets[pair]
            x1, x2 = (plot.left() + (order[key] + 0.5) * slot for key in pair)
            y = plot.top() - 13 - i * step
            painter.drawLine(QPointF(x1, y + 5), QPointF(x1, y))
            painter.drawLine(QPointF(x1, y), QPointF(x2, y))
            painter.drawLine(QPointF(x2, y), QPointF(x2, y + 5))
            font = QFont(self.font())
            if text.startswith("*"):
                font.setBold(True)
                font.setPointSizeF(max(10, font.pointSizeF() + 2))
            painter.setFont(font)
            width = painter.fontMetrics().horizontalAdvance(text) + 8
            center = min(self.width() - width / 2 - 4, max(width / 2 + 4, (x1 + x2) / 2))
            rect = QRectF(center - width / 2, y - step + 6, width, step - 7)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
        painter.restore()

    def _draw_bar(self, painter: QPainter, plot: QRectF, x: float, slot: float, key: str, name: str,
                  bar: RecordingMean | None, upper: float) -> None:
        width = min(92.0, slot * 0.52)
        label_width = max(1, int(slot - 5))
        metrics = painter.fontMetrics()
        ink = QColor(TRACKING_COLORS["ink"])
        painter.setPen(ink)
        label = metrics.elidedText(name, Qt.TextElideMode.ElideRight, label_width)
        painter.drawText(QRectF(x - slot / 2, plot.bottom() + 4, slot, 18), Qt.AlignmentFlag.AlignCenter, label)
        painter.setPen(QColor(TRACKING_COLORS["muted"]))
        count = f"n={bar.n}" if bar else ("No overlap" if self.pairwise else "No steps")
        if metrics.horizontalAdvance(count) <= label_width:
            painter.drawText(QRectF(x - slot / 2, plot.bottom() + 23, slot, 18), Qt.AlignmentFlag.AlignCenter, count)
        if not bar:
            return

        scale = plot.height() / upper
        y = plot.bottom() - bar.mean * scale
        error = (bar.sem or 0.0) * scale
        accent = QColor(TRACKING_COLORS["accent"])
        painter.setPen(QPen(accent, 1.3))
        accent.setAlpha(135)
        painter.setBrush(accent)
        painter.drawRect(QRectF(x - width / 2, y, width, plot.bottom() - y))
        painter.setPen(QPen(ink, 1.5))
        if bar.sem is not None:
            cap = min(10, width / 4)
            painter.drawLine(QPointF(x, y - error), QPointF(x, y + error))
            for end in (y - error, y + error):
                painter.drawLine(QPointF(x - cap, end), QPointF(x + cap, end))
        label_top = y - error
        rows = [row for row in self.rows if row["pair_id"] == key]
        painter.setBrush(QColor(TRACKING_COLORS["control"]))
        painter.setPen(QPen(ink, 1.3))
        decimals = 4 if self.unit == "mm/frame" else 3
        for i, row in enumerate(rows):
            # Separate even coincident measurements and leave the error bar clear.
            offset = (i + 0.5) / len(rows) - 0.5
            if len(rows) == 3:
                offset = (-0.36, 0.2, 0.39)[i]
            point = QPointF(x + width * offset, plot.bottom() - row["value"] * scale)
            painter.drawEllipse(point, 3.6, 3.6)
            label_top = min(label_top, point.y() - 4)
            tip = f"{name}\n{row['label']}   {row['value']:,.{decimals}f} {self.unit}"
            self._point_hits.append((point, tip))
        value = f"{bar.mean:,.1f}" if bar.mean >= 100 else f"{bar.mean:.4g}"
        text_width = metrics.horizontalAdvance(value) + 6
        if text_width <= label_width:
            rect = QRectF(x - text_width / 2, label_top - 21, text_width, 18)
            painter.fillRect(rect, QColor(TRACKING_COLORS["control"]))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, value)
        tip = f"{name}\nMean {bar.mean:,.5g} {self.unit}  ·  {count}"
        if bar.sem is not None:
            tip += f"\nSEM {bar.sem:,.5g} {self.unit}"
        self._bar_hits.append((QRectF(x - slot / 2, plot.top(), slot, plot.height() + 44), tip))

    @staticmethod
    def _draw_marker(painter: QPainter, point: QPointF, label: str, color: QColor, radius: float) -> None:
        painter.setPen(QPen(QColor("#ffffff"), 1.0))
        painter.setBrush(color)
        if label == "green":
            painter.drawRect(QRectF(point.x() - radius, point.y() - radius, radius * 2, radius * 2))
        elif label == "pair":
            painter.drawPolygon(QPolygonF([QPointF(point.x(), point.y() - radius), QPointF(point.x() + radius, point.y()),
                                          QPointF(point.x(), point.y() + radius), QPointF(point.x() - radius, point.y())]))
        else:
            painter.drawEllipse(point, radius, radius)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        position = event.position()
        for point, text in self._point_hits:
            if (point - position).manhattanLength() <= 7:
                QToolTip.showText(event.globalPosition().toPoint(), text, self)
                return
        for area, text in self._bar_hits:
            if area.contains(position):
                QToolTip.showText(event.globalPosition().toPoint(), text, self)
                return
        closest = min(self._hits, key=lambda hit: (hit[0].x() - position.x()) ** 2 + (hit[0].y() - position.y()) ** 2, default=None)
        if closest is not None and (closest[0].x() - position.x()) ** 2 + (closest[0].y() - position.y()) ** 2 <= 100:
            row = closest[1]
            text = f"{row['pair']}\nCondition: {row['condition']}\nLabel: {row['label']}"
            if row["subject"]:
                text += f"\nSubject: {row['subject']}"
            text += f"\nValue: {row['value']:.4g} {self.unit}"
            QToolTip.showText(event.globalPosition().toPoint(), text, self)
        else:
            QToolTip.hideText()
        super().mouseMoveEvent(event)
