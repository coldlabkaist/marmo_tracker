from __future__ import annotations

import cv2
import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QPixmap, QPolygonF
from PyQt6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from ...calibration import (
    STEREO_KEYS, border_curve, fit_border_lens, normalize_roi_points, refine_border_lens, sample_border,
)
from ...config import MASK_LABELS


class RoiPickerDialog(QDialog):
    def __init__(
        self,
        title: str,
        roi_key: str,
        frame_bgr: np.ndarray,
        points: list[dict[str, float]] | None = None,
        parent=None,
        *,
        lens_profile=None,
    ) -> None:
        super().__init__(parent)
        self.roi_key = roi_key
        self.setWindowTitle(title)
        self.resize(980, 760)
        self.status_label = QLabel()
        self.help_label = QLabel(self._instruction_text(roi_key))
        self.help_label.setStyleSheet("color: #666;")
        self.help_label.setWordWrap(True)
        self.view = RoiPickerView(frame_bgr, points or [], self._point_labels(roi_key), self._update_status)
        self.undo_button = QPushButton("Undo")
        self.clear_button = QPushButton("Clear")
        self.undo_button.clicked.connect(self.view.undo_point)
        self.clear_button.clicked.connect(self.view.clear_points)

        button_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)

        tools = QHBoxLayout()
        if roi_key in STEREO_KEYS:
            self.trace_button = QPushButton("Trace edges")
            self.trace_button.setCheckable(True)
            self.trace_button.toggled.connect(self._set_trace_mode)
            tools.addWidget(self.trace_button)
            self.finish_button = QPushButton("Finish curve")
            self.finish_button.clicked.connect(self.view.finish_curve)
            self.finish_button.hide()
            tools.addWidget(self.finish_button)
            self.refine_button = QPushButton("Refine edges")
            self.refine_button.setToolTip("Switch between the drawn curves and nearby edges in this frame.")
            self.refine_button.clicked.connect(self.view.toggle_refinement)
            self.refine_button.hide()
            tools.addWidget(self.refine_button)
            if lens_profile and (lens_profile["height"], lens_profile["width"]) == frame_bgr.shape[:2]:
                self.view.profile = lens_profile
        tools.addWidget(self.undo_button)
        tools.addWidget(self.clear_button)
        tools.addStretch(1)
        tools.addWidget(button_box)

        layout = QVBoxLayout(self)
        layout.addWidget(self.status_label)
        layout.addWidget(self.help_label)
        layout.addWidget(self.view, 1)
        layout.addLayout(tools)
        self._update_status()

    def _set_trace_mode(self, enabled):
        self.view.tracing = enabled
        self.view.setMouseTracking(enabled)
        self.view.trace_error = ""
        self.trace_button.setText("Back to corners" if enabled else "Trace edges")
        self.finish_button.setVisible(enabled)
        self.refine_button.setVisible(enabled)
        self.view.setCursor(Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor)
        self.undo_button.setText("Undo edge" if enabled else "Undo")
        self.clear_button.setText("Clear edges" if enabled else "Clear")
        if not enabled:
            self.help_label.setText(self._instruction_text(self.roi_key))
        self.view.update()
        self._update_status()

    def accept(self):
        if self.view.anchors and not self.view.finish_curve():
            return
        super().accept()

    def keyPressEvent(self, event):  # noqa: N802
        if self.view.anchors:
            if event.key() in (Qt.Key.Key_Enter, Qt.Key.Key_Return):
                self.view.finish_curve()
                return
            if event.key() == Qt.Key.Key_Escape:
                self.view.cancel_curve()
                return
            if event.key() == Qt.Key.Key_Backspace:
                self.view.undo_point()
                return
        super().keyPressEvent(event)

    def selected_points(self) -> list[dict[str, float]]:
        return self.view.selected_points()

    def _update_status(self) -> None:
        if self.view.tracing:
            n = len(self.view.anchors)
            self.finish_button.setEnabled(n >= 3)
            self.trace_button.setEnabled(not n)
            self.undo_button.setText("Undo point" if n else "Undo edge")
            self.clear_button.setText("Cancel curve" if n else "Clear edges")
            profile = self.view.profile
            refined = profile.get("refined_strokes")
            self.refine_button.setEnabled(bool(profile) and not n)
            self.refine_button.setText("Use drawn curves" if refined else "Refine edges")
            if refined and not n:
                self.help_label.setText("Green edges are used for correction. Yellow shows your original curves. "
                                        "Adding or undoing a curve returns to the drawn fit.")
            else:
                self.help_label.setText("Click along one rail. Drag points to adjust. Double-click the end or press Enter. "
                                        "Esc cancels. Choose Refine edges after tracing to find the rails in this frame.")
            message = "Click the start of a long outer edge."
            if n == 1:
                message = "Start set. Click a point along the bend."
            elif n == 2:
                message = "Double-click the end or add another point."
            elif n >= 3:
                message = f"{n} points    |    Adjust points or finish the curve."
            elif profile:
                count = len(profile["strokes"])
                source = (f"{len(refined)}/{count} detected    |    Edge" if refined else
                          f"{count} {'edge' if count == 1 else 'edges'}    |    Trace")
                message = (f"{source} RMSE: "
                           f"{profile['before_px']:.2f} → {profile['after_px']:.2f} px")
                if not profile["k"]:
                    message += "    |    No measurable bend"
            name = "SIDE" if self.roi_key.startswith("side") else "TOP"
            self.status_label.setText(f"{name} lens correction    |    {self.view.trace_error or message}")
            return
        count = len(self.view.points) if hasattr(self, "view") else 0
        labels = self._point_labels(self.roi_key)
        if count >= 4:
            self.status_label.setText("ROI points: 4/4 complete")
        else:
            self.status_label.setText(f"Click {count + 1}/4: {labels[count]}")

    @staticmethod
    def _instruction_text(roi_key: str) -> str:
        if roi_key == "pose":
            return (
                "2D pose ROI: click the analysis area/cage outline for this video. "
                "Order: 1 top-left, 2 bottom-left, 3 bottom-right, 4 top-right."
            )
        if roi_key in {"up_floor", "up_ceiling"}:
            plane = "floor" if roi_key == "up_floor" else "ceiling"
            return (f"Pick the {plane} ends of the same four posts. Use SIDE front/back and left/right. "
                    "Order: 1 back-left, 2 front-left, 3 front-right, 4 back-right.")
        if roi_key == "up":
            return (
                "TOP footprint ROI: click the cage X/Y footprint corners as seen from the top camera. "
                "Do not click wall bars or the side panel. Order: 1 back-left, 2 front-left, 3 front-right, 4 back-right."
            )
        if roi_key == "side_back":
            return (
                "SIDE back ROI: click the BACK vertical cage rectangle. "
                "Order: 1 back ceiling left, 2 back floor left, 3 back floor right, 4 back ceiling right."
            )
        return (
            "SIDE front ROI: click the FRONT vertical cage rectangle. "
            "Order: 1 front ceiling left, 2 front floor left, 3 front floor right, 4 front ceiling right."
        )

    @staticmethod
    def _point_labels(roi_key: str) -> list[str]:
        if roi_key == "pose":
            return ["top-left", "bottom-left", "bottom-right", "top-right"]
        if roi_key in {"up", "up_ceiling", "up_floor"}:
            return ["back-left", "front-left", "front-right", "back-right"]
        if roi_key == "side_back":
            return ["back ceiling left", "back floor left", "back floor right", "back ceiling right"]
        return ["front ceiling left", "front floor left", "front floor right", "front ceiling right"]


class RoiPickerView(QWidget):
    def __init__(self, frame_bgr: np.ndarray, points: list[dict[str, float]], point_labels: list[str], on_change, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(700, 520)
        self.on_change = on_change
        self.point_labels = point_labels
        self.frame_bgr = frame_bgr
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        image = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
        self.pixmap = QPixmap.fromImage(image)
        self.image_w = w
        self.image_h = h
        self.points = normalize_roi_points(points)
        self.tracing = False
        self.profile = {}
        self.anchors = []
        self.hover = None
        self.moving_anchor = None
        self.trace_error = ""
        self.traces_changed = False

    def selected_points(self) -> list[dict[str, float]]:
        return list(self.points)

    def undo_point(self) -> None:
        if self.tracing:
            if self.anchors:
                self.moving_anchor = None
                self.anchors.pop()
                self._curve_changed()
            else:
                self._set_strokes(self.profile.get("strokes", [])[:-1])
            return
        if self.points:
            self.points.pop()
            self.update()
            self.on_change()

    def clear_points(self) -> None:
        if self.tracing:
            if self.anchors:
                self.cancel_curve()
            else:
                self._set_strokes([])
            return
        self.points = []
        self.update()
        self.on_change()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            return
        image_point = self._widget_to_image(event.position())
        if image_point is None:
            return
        if self.tracing:
            self.moving_anchor = self._anchor_at(event.position())
            if self.moving_anchor is None:
                self.anchors.append(image_point)
            self._curve_changed()
            return
        if len(self.points) >= 4:
            return
        x, y = image_point
        self.points.append({"x": float(x), "y": float(y)})
        self.update()
        self.on_change()

    def _anchor_at(self, position):
        for i, anchor in enumerate(self.anchors):
            delta = position - self._image_to_widget(*anchor)
            if QPointF.dotProduct(delta, delta) <= 7**2:
                return i
        return None

    def _curve_changed(self):
        self.hover = None
        self.trace_error = ""
        self.update()
        self.on_change()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if not self.anchors:
            return
        point = self._widget_to_image(event.position())
        if self.moving_anchor is not None and point is not None:
            self.anchors[self.moving_anchor] = point
            self._curve_changed()
        elif not event.buttons():
            # Keep the fitted arc visible while returning to edit an earlier point.
            if point is not None and len(self.anchors) >= 2:
                start, end = (QPointF(*p) for p in self.anchors[-2:])
                if QPointF.dotProduct(end - start, QPointF(*point) - end) <= 0:
                    point = None
            self.hover = point if self._anchor_at(event.position()) is None else None
            self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self.moving_anchor is not None and event.button() == Qt.MouseButton.LeftButton:
            self.mouseMoveEvent(event)
            self.moving_anchor = None

    def leaveEvent(self, event):  # noqa: N802
        self.hover = None
        self.update()
        super().leaveEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if not self.tracing or event.button() != Qt.MouseButton.LeftButton:
            return super().mouseDoubleClickEvent(event)
        point = self._widget_to_image(event.position())
        if point is None:
            return
        # Qt normally sends the first press of the double-click separately.
        if self._anchor_at(event.position()) is None:
            self.anchors.append(point)
        self.finish_curve()

    def cancel_curve(self):
        self.anchors = []
        self.moving_anchor = None
        self._curve_changed()

    def finish_curve(self):
        self.hover = None
        self.moving_anchor = None
        curve = border_curve(self.anchors, self.image_w, self.image_h)
        try:
            samples = sample_border(curve, self.image_w, self.image_h)
        except ValueError as exc:
            self.trace_error = str(exc)
            self.on_change()
            self.update()
            return False
        return self._set_strokes([*self.profile.get("strokes", []), samples])

    def toggle_refinement(self):
        self._set_strokes(self.profile["strokes"], refine=not self.profile.get("refined_strokes"))

    def _set_strokes(self, strokes, *, refine=False):
        try:
            if refine:
                self.profile = refine_border_lens(strokes, cv2.cvtColor(self.frame_bgr, cv2.COLOR_BGR2GRAY))
            else:
                self.profile = fit_border_lens(strokes, self.image_w, self.image_h)
            self.traces_changed = True
        except ValueError as exc:
            self.trace_error = str(exc)
            self.update()
            self.on_change()
            return False
        self.cancel_curve()
        return True

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#151715"))
        image_rect = self._image_rect()
        painter.drawPixmap(image_rect.toRect(), self.pixmap)

        widget_points = [self._image_to_widget(point["x"], point["y"]) for point in self.points]
        painter.setPen(QPen(QColor("#00d7ff"), 3))
        if len(widget_points) >= 2:
            for first, second in zip(widget_points, widget_points[1:]):
                painter.drawLine(first, second)
            if len(widget_points) == 4:
                painter.drawLine(widget_points[-1], widget_points[0])
        painter.setBrush(QColor("#00d7ff"))
        for index, point in enumerate(widget_points, start=1):
            painter.drawEllipse(point, 6, 6)
            label = self.point_labels[index - 1] if index - 1 < len(self.point_labels) else ""
            if not self.tracing:
                painter.drawText(point + QPointF(9, -9), f"{index} {label}")
        draft = self.anchors + ([self.hover] if self.hover is not None else [])
        lines = [(line, "#ffdb36") for line in self.profile.get("strokes", [])]
        lines.extend((line, "#54ff90") for line in self.profile.get("refined_strokes", []))
        lines.append((border_curve(draft, self.image_w, self.image_h), "#ffdb36"))
        for line, color in lines:
            if len(line) > 1:
                path = QPolygonF([self._image_to_widget(x, y) for x, y in line])
                painter.setPen(QPen(QColor(20, 28, 33, 185), 3.5))
                painter.drawPolyline(path)
                painter.setPen(QPen(QColor(color), 1.8))
                painter.drawPolyline(path)
        painter.setPen(QPen(QColor("#182223"), 1.5))
        painter.setBrush(QColor("#ffdb36"))
        for point in self.anchors:
            painter.drawEllipse(self._image_to_widget(*point), 4.5, 4.5)

    def _image_rect(self) -> QRectF:
        widget_w = max(1, self.width())
        widget_h = max(1, self.height())
        scale = min(widget_w / self.image_w, widget_h / self.image_h)
        w = self.image_w * scale
        h = self.image_h * scale
        x = (widget_w - w) / 2
        y = (widget_h - h) / 2
        return QRectF(x, y, w, h)

    def _widget_to_image(self, point: QPointF) -> tuple[float, float] | None:
        rect = self._image_rect()
        if not rect.contains(point):
            return None
        x = (point.x() - rect.x()) / rect.width() * self.image_w
        y = (point.y() - rect.y()) / rect.height() * self.image_h
        return x, y

    def _image_to_widget(self, x: float, y: float) -> QPointF:
        rect = self._image_rect()
        return QPointF(rect.x() + x / self.image_w * rect.width(), rect.y() + y / self.image_h * rect.height())


class ExclusionPickerDialog(QDialog):
    """Edit TOP green-mask exclusions without modifying the supplied regions."""

    def __init__(self, frame_bgr: np.ndarray, polygons=None, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("TOP green exclusion regions")
        self.resize(920, 680)
        self.status_label = QLabel()
        help_label = QLabel(
            "Click around a green background area, then choose Finish region. Add multiple regions if needed. "
            "Green mask pixels inside these regions are excluded; red is unchanged. "
            "A green animal overlapping an excluded region may be missed. Coordinates may then be "
            "estimated or interpolated; check the CSV status and interpolation flags."
        )
        help_label.setWordWrap(True)
        help_label.setStyleSheet("color: #666;")
        self.view = ExclusionPickerView(frame_bgr, polygons or [], self._update_status)

        undo_button = QPushButton("Undo point")
        finish_button = QPushButton("Finish region")
        remove_button = QPushButton("Remove last region")
        clear_button = QPushButton("Clear all")
        undo_button.clicked.connect(self.view.undo_point)
        finish_button.clicked.connect(self.view.finish_region)
        remove_button.clicked.connect(self.view.remove_last_region)
        clear_button.clicked.connect(self.view.clear_points)
        self.finish_button = finish_button

        self.button_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        self.button_box.accepted.connect(self.accept)
        self.button_box.rejected.connect(self.reject)
        tools = QHBoxLayout()
        for button in (undo_button, finish_button, remove_button, clear_button):
            tools.addWidget(button)
        tools.addStretch(1)
        tools.addWidget(self.button_box)

        layout = QVBoxLayout(self)
        layout.addWidget(self.status_label)
        layout.addWidget(help_label)
        layout.addWidget(self.view, 1)
        layout.addLayout(tools)
        self._update_status()

    def _update_status(self) -> None:
        regions = len(self.view.regions)
        count = len(self.view.points)
        self.status_label.setText(f"Finished regions: {regions}  |  Current region: {count} points (at least 3)")
        self.finish_button.setEnabled(count >= 3)
        self.button_box.button(QDialogButtonBox.StandardButton.Save).setEnabled(count == 0 or count >= 3)

    def accept(self) -> None:
        if 0 < len(self.view.points) < 3:
            return
        self.view.finish_region()
        super().accept()

    def selected_polygons(self) -> list[list[dict[str, float]]]:
        return [[dict(point) for point in polygon] for polygon in self.view.regions]


class ExclusionPickerView(RoiPickerView):
    def __init__(self, frame_bgr: np.ndarray, polygons, on_change, parent=None) -> None:
        super().__init__(frame_bgr, [], [], on_change, parent)
        self.regions = [[{"x": float(point["x"]), "y": float(point["y"])} for point in polygon]
                        for polygon in polygons]

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            return
        point = self._widget_to_image(event.position())
        if point is None:
            return
        self.points.append({"x": float(point[0]), "y": float(point[1])})
        self.update()
        self.on_change()

    def finish_region(self) -> None:
        if len(self.points) >= 3:
            self.regions.append([dict(point) for point in self.points])
            self.points = []
            self.update()
            self.on_change()

    def remove_last_region(self) -> None:
        if self.regions:
            self.regions.pop()
            self.update()
            self.on_change()

    def clear_points(self) -> None:
        self.points = []
        self.regions = []
        self.update()
        self.on_change()

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#151715"))
        painter.drawPixmap(self._image_rect().toRect(), self.pixmap)
        for polygon in self.regions:
            points = [self._image_to_widget(point["x"], point["y"]) for point in polygon]
            if len(points) >= 3:
                painter.setPen(QPen(QColor("#ffbd5c"), 2))
                painter.setBrush(QColor(255, 176, 55, 90))
                painter.drawPolygon(QPolygonF(points))
        current = [self._image_to_widget(point["x"], point["y"]) for point in self.points]
        painter.setPen(QPen(QColor("#00d7ff"), 3))
        painter.setBrush(QColor("#00d7ff"))
        for first, second in zip(current, current[1:]):
            painter.drawLine(first, second)
        for index, point in enumerate(current, start=1):
            painter.drawEllipse(point, 5, 5)
            painter.drawText(point + QPointF(8, -8), str(index))


class SeedPickerDialog(QDialog):
    """Choose the same color in the synchronized SIDE and TOP frames."""

    def __init__(self, side_frame_bgr: np.ndarray, up_frame_bgr: np.ndarray,
                 frame_index: int, up_frame_index: int, seeds=None, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Select initial tracking masks" if int(frame_index) == 0 else "Reselect tracking masks")
        self.resize(1000, 680)
        self._seeds = {"side": {}, "up": {}}
        for view in self._seeds:
            for label in MASK_LABELS:
                point = (seeds or {}).get(view, {}).get(label)
                if isinstance(point, dict) and "x" in point and "y" in point:
                    self._seeds[view][label] = {"x": float(point["x"]), "y": float(point["y"])}
        self._history: list[tuple[str, str, dict | None]] = []

        instruction = ("SIDE frame 0 and its synchronized TOP frame are shown. " if int(frame_index) == 0
                       else "The current SIDE frame and its synchronized TOP frame are shown. "
                            "Reselect every originally tracked color in both views. ")
        help_label = QLabel(
            instruction + "Choose a mask color, then click the thick part of that animal's body in both views. "
            "A color may be omitted only in both views. "
            "A mask connected to background of the same color may not be separable."
        )
        help_label.setWordWrap(True)
        self.color_combo = QComboBox()
        for label in MASK_LABELS:
            self.color_combo.addItem(label.capitalize(), label)
        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        self.side_view = SeedPickerView(side_frame_bgr, "side", self._seeds["side"], self._select_point)
        self.up_view = SeedPickerView(up_frame_bgr, "up", self._seeds["up"], self._select_point)

        views = QHBoxLayout()
        for title, view in ((f"SIDE · frame {int(frame_index)}", self.side_view),
                            (f"TOP · frame {int(up_frame_index)}", self.up_view)):
            column = QVBoxLayout()
            column.addWidget(QLabel(title))
            column.addWidget(view, 1)
            views.addLayout(column, 1)

        undo_button = QPushButton("Undo last click")
        clear_button = QPushButton("Clear all")
        undo_button.clicked.connect(self._undo)
        clear_button.clicked.connect(self._clear)
        self.button_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        self.button_box.accepted.connect(self.accept)
        self.button_box.rejected.connect(self.reject)
        tools = QHBoxLayout()
        tools.addWidget(QLabel("Select mask"))
        tools.addWidget(self.color_combo)
        tools.addWidget(undo_button)
        tools.addWidget(clear_button)
        tools.addStretch(1)
        tools.addWidget(self.button_box)

        layout = QVBoxLayout(self)
        layout.addWidget(help_label)
        layout.addLayout(tools)
        layout.addWidget(self.status_label)
        layout.addLayout(views, 1)
        self._update_status()

    def selected_seeds(self) -> dict[str, dict[str, dict[str, float]]]:
        return {view: {label: dict(point) for label, point in labels.items()}
                for view, labels in self._seeds.items()}

    def _select_point(self, view: str, x: float, y: float) -> None:
        label = str(self.color_combo.currentData())
        previous = self._seeds[view].get(label)
        self._history.append((view, label, dict(previous) if previous is not None else None))
        self._seeds[view][label] = {"x": float(x), "y": float(y)}
        self._refresh_views()

    def _undo(self) -> None:
        if not self._history:
            return
        view, label, previous = self._history.pop()
        if previous is None:
            self._seeds[view].pop(label, None)
        else:
            self._seeds[view][label] = previous
        self._refresh_views()

    def _clear(self) -> None:
        for labels in self._seeds.values():
            labels.clear()
        self._history.clear()
        self._refresh_views()

    def _refresh_views(self) -> None:
        self.side_view.update()
        self.up_view.update()
        self._update_status()

    def _update_status(self) -> None:
        side = set(self._seeds["side"])
        up = set(self._seeds["up"])
        summary = "  |  ".join(f"{label.title()}: SIDE {'set' if label in side else '—'}, TOP {'set' if label in up else '—'}"
                               for label in MASK_LABELS)
        valid = bool(side) and side == up
        if not valid:
            summary += "  ·  Select at least one color in both views; each selected color needs both views."
        self.status_label.setText(summary)
        self.button_box.button(QDialogButtonBox.StandardButton.Save).setEnabled(valid)


class SeedPickerView(RoiPickerView):
    def __init__(self, frame_bgr: np.ndarray, view: str, points: dict, on_select, parent=None) -> None:
        super().__init__(frame_bgr, [], [], lambda: None, parent)
        self.setMinimumSize(260, 200)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.view = view
        self.seed_points = points
        self.on_select = on_select

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            return
        point = self._widget_to_image(event.position())
        if point is not None:
            self.on_select(self.view, min(point[0], self.image_w - 1), min(point[1], self.image_h - 1))

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#151715"))
        painter.drawPixmap(self._image_rect().toRect(), self.pixmap)
        for label, color in (("red", QColor("#ff514c")), ("green", QColor("#36e276")), ("yellow", QColor("#ffdc20"))):
            point = self.seed_points.get(label)
            if point is None:
                continue
            widget_point = self._image_to_widget(point["x"], point["y"])
            painter.setPen(QPen(QColor("#151715"), 5))
            painter.drawEllipse(widget_point, 8, 8)
            painter.setPen(QPen(color, 3))
            painter.setBrush(color)
            painter.drawEllipse(widget_point, 5, 5)
            painter.drawText(widget_point + QPointF(10, -10), label.upper())
