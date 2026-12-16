from __future__ import annotations

import math

from PyQt6.QtCore import QPointF
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import QDialog, QLabel, QVBoxLayout, QWidget

from ...coordinates import CoordinatePoint, CoordinateStatus
from ..tracking_style import FRAME_FONT_STYLE

POINT_COLORS = {"red": "#df3f32", "green": "#28b84f", "yellow": "#c69800"}
VIEW_PADDING = 16


class CoordinateDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("3D Coordinates")
        self.resize(700, 640)
        self.info_label = QLabel()
        self.info_label.setStyleSheet(FRAME_FONT_STYLE)
        self.view = CoordinateView()
        self.view.setAccessibleName("3D coordinate preview")

        layout = QVBoxLayout(self)
        layout.addWidget(self.info_label)
        layout.addWidget(self.view, 1)

    def set_data(
        self,
        frame_text: str,
        points: list[CoordinatePoint],
        statuses: list[CoordinateStatus],
        cage_size_mm: dict[str, float],
        roi_points: dict[str, list[dict[str, float]]] | None = None,
        *,
        view_notes: tuple[str, ...] | list[str] = (),
    ) -> None:
        self.info_label.setText(frame_text)
        details = [frame_text, *view_notes]
        details.extend(f"{p.label} ({p.x:.0f}, {p.y:.0f}, {p.z:.0f}) mm" for p in points)
        details.extend(f"{s.label}: {s.status}" for s in statuses)
        self.view.setAccessibleDescription("\n".join(details))
        self.view.set_data(points, cage_size_mm, roi_points)


class CoordinateView(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(500, 460)
        self.points: list[CoordinatePoint] = []
        self.cage_size_mm = {"x": 816.0, "y": 700.0, "z": 1736.0}
        self.roi_points: dict[str, list[dict[str, float]]] = {}

    def set_data(
        self,
        points: list[CoordinatePoint],
        cage_size_mm: dict[str, float],
        roi_points: dict[str, list[dict[str, float]]] | None = None,
    ) -> None:
        self.points = points
        self.cage_size_mm = cage_size_mm
        self.roi_points = roi_points or {}
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#fbfbfb"))

        if self._has_side_projection():
            self._draw_side_aligned_view(painter)
            return

        origin, x_vec, y_vec, z_vec = self._basis()
        self._draw_grid(painter, origin, x_vec, y_vec, z_vec)
        self._draw_axes(painter, origin, x_vec, y_vec, z_vec)
        self._draw_points(painter, origin, x_vec, y_vec, z_vec)
        self._draw_reference_corners(painter, origin, self._project(origin, x_vec, y_vec, z_vec, 1, 1, 1))

    def _has_side_projection(self) -> bool:
        return len(self.roi_points.get("side_front", [])) == 4 and len(self.roi_points.get("side_back", [])) == 4

    def _draw_side_aligned_view(self, painter: QPainter) -> None:
        transform = self._side_transform()
        if transform is None:
            return
        self._draw_side_grid(painter, transform)
        self._draw_side_wireframe(painter, transform)
        self._draw_side_axes(painter, transform)
        self._draw_side_points(painter, transform)
        self._draw_reference_corners(
            painter, self._side_project(0, 0, 0, transform), self._side_project(1, 1, 1, transform)
        )

    def _draw_reference_corners(self, painter: QPainter, origin: QPointF, opposite: QPointF) -> None:
        painter.save()
        color = QColor("#244c7c")
        painter.setBrush(color)
        metrics = painter.fontMetrics()
        for pos, label in ((origin, "(0,0,0)"), (opposite, "(1,1,1)")):
            painter.setPen(QPen(QColor("white"), 1))
            painter.drawEllipse(pos, 4, 4)
            width = metrics.horizontalAdvance(label)
            left = pos.x() - 8 - width
            right = pos.x() + 8
            use_left = left >= 2 and (pos.x() < self.width() / 2 or right + width > self.width() - 2)
            baseline = pos.y() + (metrics.ascent() - metrics.descent()) / 2
            baseline = max(metrics.ascent() + 2, min(baseline, self.height() - metrics.descent() - 2))
            painter.setPen(color)
            painter.drawText(QPointF(left if use_left else right, baseline), label)
        painter.restore()

    def _side_transform(self):
        raw_points = [self._side_project_raw(x, y, z) for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)]
        min_x = min(point.x() for point in raw_points)
        max_x = max(point.x() for point in raw_points)
        min_y = min(point.y() for point in raw_points)
        max_y = max(point.y() for point in raw_points)
        raw_w = max(1.0, max_x - min_x)
        raw_h = max(1.0, max_y - min_y)
        draw_w = max(1.0, self.width() - 2 * VIEW_PADDING)
        draw_h = max(1.0, self.height() - 2 * VIEW_PADDING)
        scale = min(draw_w / raw_w, draw_h / raw_h)
        offset = QPointF(
            (self.width() - raw_w * scale) / 2.0 - min_x * scale,
            (self.height() - raw_h * scale) / 2.0 - min_y * scale,
        )
        return scale, offset

    def _side_to_widget(self, raw: QPointF, transform) -> QPointF:
        scale, offset = transform
        return QPointF(offset.x() + raw.x() * scale, offset.y() + raw.y() * scale)

    def _side_project(self, x: float, y: float, z: float, transform) -> QPointF:
        return self._side_to_widget(self._side_project_raw(x, y, z), transform)

    def _side_project_raw(self, x: float, y: float, z: float) -> QPointF:
        x = max(0.0, min(1.0, float(x)))
        y = max(0.0, min(1.0, float(y)))
        z = max(0.0, min(1.0, float(z)))
        front = self.roi_points["side_front"]
        back = self.roi_points["side_back"]
        front_point = self._face_point(front, x, z)
        back_point = self._face_point(back, x, z)
        return QPointF(front_point.x() + (back_point.x() - front_point.x()) * y, front_point.y() + (back_point.y() - front_point.y()) * y)

    def _face_point(self, points: list[dict[str, float]], x: float, z: float) -> QPointF:
        ceiling_left = self._roi_point(points[0])
        floor_left = self._roi_point(points[1])
        floor_right = self._roi_point(points[2])
        ceiling_right = self._roi_point(points[3])
        floor = self._lerp_qpoint(floor_left, floor_right, x)
        ceiling = self._lerp_qpoint(ceiling_left, ceiling_right, x)
        return self._lerp_qpoint(floor, ceiling, z)

    @staticmethod
    def _roi_point(point: dict[str, float]) -> QPointF:
        return QPointF(float(point["x"]), float(point["y"]))

    @staticmethod
    def _lerp_qpoint(a: QPointF, b: QPointF, t: float) -> QPointF:
        return QPointF(a.x() + (b.x() - a.x()) * t, a.y() + (b.y() - a.y()) * t)

    def _draw_side_grid(self, painter: QPainter, transform) -> None:
        painter.setPen(QPen(QColor("#d8d8d8"), 1))
        for i in range(1, 4):
            t = i / 4
            painter.drawLine(self._side_project(t, 0, 0, transform), self._side_project(t, 1, 0, transform))
            painter.drawLine(self._side_project(0, t, 0, transform), self._side_project(1, t, 0, transform))
        for i in range(1, 4):
            t = i / 4
            painter.drawLine(self._side_project(0, 0, t, transform), self._side_project(1, 0, t, transform))
            painter.drawLine(self._side_project(0, 1, t, transform), self._side_project(1, 1, t, transform))

    def _draw_side_wireframe(self, painter: QPainter, transform) -> None:
        corners = [
            (0, 0, 0),
            (1, 0, 0),
            (0, 1, 0),
            (1, 1, 0),
            (0, 0, 1),
            (1, 0, 1),
            (0, 1, 1),
            (1, 1, 1),
        ]
        projected = {corner: self._side_project(*corner, transform) for corner in corners}
        edges = [
            ((0, 0, 0), (1, 0, 0)),
            ((1, 0, 0), (1, 0, 1)),
            ((1, 0, 1), (0, 0, 1)),
            ((0, 0, 1), (0, 0, 0)),
            ((0, 1, 0), (1, 1, 0)),
            ((1, 1, 0), (1, 1, 1)),
            ((1, 1, 1), (0, 1, 1)),
            ((0, 1, 1), (0, 1, 0)),
            ((0, 0, 0), (0, 1, 0)),
            ((1, 0, 0), (1, 1, 0)),
            ((0, 0, 1), (0, 1, 1)),
            ((1, 0, 1), (1, 1, 1)),
        ]
        painter.setPen(QPen(QColor("#9a9a9a"), 1))
        for a, b in edges:
            painter.drawLine(projected[a], projected[b])
        painter.setPen(QPen(QColor("#00bcd4"), 2))
        for a, b in edges[:4]:
            painter.drawLine(projected[a], projected[b])
        painter.setPen(QPen(QColor("#cc2ccf"), 2))
        for a, b in edges[4:8]:
            painter.drawLine(projected[a], projected[b])

    def _draw_side_axes(self, painter: QPainter, transform) -> None:
        painter.setPen(QPen(QColor("#404040"), 2))
        origin = self._side_project(0, 0, 0, transform)
        x_end = self._side_project(1, 0, 0, transform)
        y_end = self._side_project(0, 1, 0, transform)
        z_end = self._side_project(0, 0, 1, transform)
        painter.drawLine(origin, x_end)
        painter.drawLine(origin, y_end)
        painter.drawLine(origin, z_end)

    def _draw_side_points(self, painter: QPainter, transform) -> None:
        for point in self.points:
            x = self._normalized_axis(point.display_x if point.display_x is not None else point.x, "x")
            y = self._normalized_axis(point.display_y if point.display_y is not None else point.y, "y")
            z = self._normalized_axis(point.display_z if point.display_z is not None else point.z, "z")
            pos = self._side_project(x, y, z, transform)
            color = QColor(POINT_COLORS.get(point.label, "#555555"))
            painter.setPen(QPen(QColor("#202020"), 1))
            painter.setBrush(color)
            painter.drawEllipse(pos, 8, 8)

    def _basis(self) -> tuple[QPointF, QPointF, QPointF, QPointF]:
        w = float(max(1, self.width()))
        h = float(max(1, self.height()))
        cage_x, cage_y, cage_z = self._cage_dimensions()

        depth_angle = math.radians(38.0)
        x_unit = QPointF(1.0, 0.0)
        y_unit = QPointF(math.cos(depth_angle), -math.sin(depth_angle))
        z_unit = QPointF(0.0, -1.0)

        raw_corners = []
        for x in (0.0, cage_x):
            for y in (0.0, cage_y):
                for z in (0.0, cage_z):
                    raw_corners.append(
                        QPointF(
                            x_unit.x() * x + y_unit.x() * y + z_unit.x() * z,
                            x_unit.y() * x + y_unit.y() * y + z_unit.y() * z,
                        )
                    )

        min_x = min(point.x() for point in raw_corners)
        max_x = max(point.x() for point in raw_corners)
        min_y = min(point.y() for point in raw_corners)
        max_y = max(point.y() for point in raw_corners)

        draw_w = max(1.0, w - 2 * VIEW_PADDING)
        draw_h = max(1.0, h - 2 * VIEW_PADDING)
        raw_w = max(1.0, max_x - min_x)
        raw_h = max(1.0, max_y - min_y)
        scale = min(draw_w / raw_w, draw_h / raw_h)

        origin = QPointF(
            (w - raw_w * scale) / 2.0 - min_x * scale,
            (h - raw_h * scale) / 2.0 - min_y * scale,
        )
        x_vec = QPointF(x_unit.x() * cage_x * scale, x_unit.y() * cage_x * scale)
        y_vec = QPointF(y_unit.x() * cage_y * scale, y_unit.y() * cage_y * scale)
        z_vec = QPointF(z_unit.x() * cage_z * scale, z_unit.y() * cage_z * scale)
        return origin, x_vec, y_vec, z_vec

    def _cage_dimensions(self) -> tuple[float, float, float]:
        def read(axis: str, fallback: float) -> float:
            try:
                return max(1.0, float(self.cage_size_mm.get(axis, fallback)))
            except (TypeError, ValueError):
                return fallback

        return read("x", 816.0), read("y", 700.0), read("z", 1736.0)

    def _project(self, origin: QPointF, x_vec: QPointF, y_vec: QPointF, z_vec: QPointF, x: float, y: float, z: float) -> QPointF:
        return QPointF(
            origin.x() + x_vec.x() * x + y_vec.x() * y + z_vec.x() * z,
            origin.y() + x_vec.y() * x + y_vec.y() * y + z_vec.y() * z,
        )

    def _draw_grid(self, painter: QPainter, origin: QPointF, x_vec: QPointF, y_vec: QPointF, z_vec: QPointF) -> None:
        grid_pen = QPen(QColor("#d8d8d8"), 1)
        painter.setPen(grid_pen)
        for i in range(5):
            t = i / 4
            painter.drawLine(self._project(origin, x_vec, y_vec, z_vec, t, 0, 0), self._project(origin, x_vec, y_vec, z_vec, t, 1, 0))
            painter.drawLine(self._project(origin, x_vec, y_vec, z_vec, 0, t, 0), self._project(origin, x_vec, y_vec, z_vec, 1, t, 0))

        edge_pen = QPen(QColor("#9a9a9a"), 1)
        painter.setPen(edge_pen)
        corners = [
            (0, 0, 0),
            (1, 0, 0),
            (0, 1, 0),
            (1, 1, 0),
            (0, 0, 1),
            (1, 0, 1),
            (0, 1, 1),
            (1, 1, 1),
        ]
        projected = {corner: self._project(origin, x_vec, y_vec, z_vec, *corner) for corner in corners}
        for a, b in [
            ((0, 0, 0), (1, 0, 0)),
            ((0, 0, 0), (0, 1, 0)),
            ((1, 0, 0), (1, 1, 0)),
            ((0, 1, 0), (1, 1, 0)),
            ((0, 0, 1), (1, 0, 1)),
            ((0, 0, 1), (0, 1, 1)),
            ((1, 0, 1), (1, 1, 1)),
            ((0, 1, 1), (1, 1, 1)),
            ((0, 0, 0), (0, 0, 1)),
            ((1, 0, 0), (1, 0, 1)),
            ((0, 1, 0), (0, 1, 1)),
            ((1, 1, 0), (1, 1, 1)),
        ]:
            painter.drawLine(projected[a], projected[b])

    def _draw_axes(self, painter: QPainter, origin: QPointF, x_vec: QPointF, y_vec: QPointF, z_vec: QPointF) -> None:
        painter.setPen(QPen(QColor("#404040"), 2))
        painter.drawLine(origin, self._project(origin, x_vec, y_vec, z_vec, 1, 0, 0))
        painter.drawLine(origin, self._project(origin, x_vec, y_vec, z_vec, 0, 1, 0))
        painter.drawLine(origin, self._project(origin, x_vec, y_vec, z_vec, 0, 0, 1))

    def _draw_points(self, painter: QPainter, origin: QPointF, x_vec: QPointF, y_vec: QPointF, z_vec: QPointF) -> None:
        for point in self.points:
            x = self._normalized_axis(point.x, "x")
            y = self._normalized_axis(point.y, "y")
            z = self._normalized_axis(point.z, "z")
            pos = self._project(origin, x_vec, y_vec, z_vec, x, y, z)
            color = QColor(POINT_COLORS.get(point.label, "#555555"))
            painter.setPen(QPen(QColor("#202020"), 1))
            painter.setBrush(color)
            painter.drawEllipse(pos, 8, 8)

    def _normalized_axis(self, value: float, axis: str) -> float:
        upper = max(1.0, float(self.cage_size_mm.get(axis, 1.0)))
        return max(0.0, min(1.0, float(value) / upper))
