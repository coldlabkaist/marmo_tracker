from __future__ import annotations

from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QFontMetricsF, QPainter


def _wrapped_text(text: str, metrics: QFontMetricsF, width: float) -> list[str]:
    lines: list[str] = []
    line = ""
    for word in str(text).split():
        candidate = f"{line} {word}" if line else word
        if line and metrics.horizontalAdvance(candidate) > width:
            lines.append(line)
            line = word
        else:
            line = candidate
    if line:
        lines.append(line)
    return lines or [""]


def draw_axis_titles(
    painter: QPainter,
    plot: QRectF,
    x_label: str,
    y_label: str,
    *,
    x_top_offset: float = 56,
    y_center_x: float = 20,
) -> None:
    """Center x below the plot and rotate y into the left margin.

    Reserve at least 76 px below the plot. The left margin must keep y tick
    labels clear of the title's band, approximately x=2..(2*y_center_x-2).
    """
    painter.save()
    painter.setPen(QColor("#435267"))
    font = QFont(painter.font())
    font.setBold(False)
    font.setPointSizeF(9.0)
    while font.pointSizeF() > 6.0 and QFontMetricsF(font).horizontalAdvance(x_label) > plot.width() - 4:
        font.setPointSizeF(font.pointSizeF() - 0.5)
    painter.setFont(font)
    painter.drawText(QRectF(plot.left(), plot.bottom() + x_top_offset, plot.width(), 20),
                     Qt.AlignmentFlag.AlignCenter, x_label)

    font.setPointSizeF(9.0)
    band_width = max(8.0, 2.0 * y_center_x - 4.0)
    text_width = max(1.0, plot.height() - 4.0)
    while True:
        metrics = QFontMetricsF(font)
        lines = _wrapped_text(y_label, metrics, text_width)
        if (len(lines) * metrics.lineSpacing() <= band_width
                and all(metrics.horizontalAdvance(line) <= text_width for line in lines)) or font.pointSizeF() <= 6.0:
            break
        font.setPointSizeF(font.pointSizeF() - 0.5)
    painter.setFont(font)
    painter.translate(y_center_x, plot.center().y())
    painter.rotate(-90)
    painter.drawText(QRectF(-text_width / 2.0, -band_width / 2.0, text_width, band_width),
                     Qt.AlignmentFlag.AlignCenter, "\n".join(lines))
    painter.restore()
