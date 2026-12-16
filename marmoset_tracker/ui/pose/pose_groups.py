"""Dataset assignments for the 2D movement comparison."""
from __future__ import annotations

from pathlib import Path
from statistics import fmean, stdev

from PyQt6.QtCore import QPointF, Qt, QSettings, pyqtSignal
from PyQt6.QtGui import QAction, QColor
from PyQt6.QtWidgets import (
    QAbstractItemView, QApplication, QComboBox, QDoubleSpinBox, QHeaderView, QHBoxLayout, QInputDialog,
    QLabel, QMenu, QMessageBox, QPushButton, QSplitter, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from ...pose_model import PoseDatasetRecord
from ..tracking_style import TRACKING_COLORS


class ReorderableTable(QTableWidget):
    row_moved = pyqtSignal(int, int)

    def __init__(self, rows: int, columns: int, parent=None) -> None:
        super().__init__(rows, columns, parent)
        self.setDragEnabled(False)
        self.setAcceptDrops(False)
        self.setDragDropMode(QAbstractItemView.DragDropMode.NoDragDrop)
        self._press_row = -1
        self._press_pos: QPointF | None = None
        self.reorder_enabled = True
        self._insert_line = QWidget(self.viewport())
        self._insert_line.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._insert_line.setStyleSheet(f"background: {TRACKING_COLORS['accent']};")
        self._insert_line.hide()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if self.reorder_enabled and event.button() == Qt.MouseButton.LeftButton:
            self._press_row = self.rowAt(int(event.position().y()))
            self._press_pos = event.position()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self.reorder_enabled and event.buttons() & Qt.MouseButton.LeftButton and self._press_row >= 0 and self._press_pos is not None:
            delta = event.position() - self._press_pos
            if self._insert_line.isVisible() or delta.manhattanLength() >= QApplication.startDragDistance():
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                target = self._target_row(event.position())
                if target < 0:
                    self._insert_line.hide()
                else:
                    y = self.rowViewportPosition(target - 1) + self.rowHeight(target - 1) if target else 0
                    self._insert_line.setGeometry(0, max(0, y - 1), self.viewport().width(), 2)
                    self._insert_line.show()
                event.accept()
                return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._insert_line.isVisible():
            source = self._press_row
            target = self._target_row(event.position())
            if target > source:
                target -= 1
            self._reset_drag_state()
            if target >= 0 and source != target:
                self.row_moved.emit(source, target)
            event.accept()
            return
        self._reset_drag_state()
        super().mouseReleaseEvent(event)

    def _target_row(self, position: QPointF) -> int:
        if not self.viewport().rect().contains(position.toPoint()):
            return -1
        row = self.rowAt(int(position.y()))
        if row < 0:
            return self.rowCount()
        top = self.rowViewportPosition(row)
        if position.y() > top + self.rowHeight(row) * 0.5:
            return row + 1
        return row

    def _reset_drag_state(self) -> None:
        self._press_row = -1
        self._press_pos = None
        self._insert_line.hide()
        self.unsetCursor()


class GroupTable(ReorderableTable):
    """Reorder group rows locally and accept assignments from the dataset table."""

    dropped = pyqtSignal(int)

    def __init__(self, source: QTableWidget) -> None:
        super().__init__(0, 4)
        self.source = source
        self.setDragDropMode(QAbstractItemView.DragDropMode.DropOnly)
        self.setDropIndicatorShown(False)

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if event.source() is self.source and self.rowCount():
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
        else:
            event.ignore()

    def dragMoveEvent(self, event) -> None:  # noqa: N802
        row = self.rowAt(int(event.position().y()))
        if row < 0:
            event.ignore()
            return
        self.selectRow(row)
        event.setDropAction(Qt.DropAction.CopyAction)
        event.accept()

    def dropEvent(self, event) -> None:  # noqa: N802
        row = self.rowAt(int(event.position().y()))
        if event.source() is not self.source or row < 0:
            event.ignore()
            return
        event.setDropAction(Qt.DropAction.CopyAction)
        event.accept()
        self.dropped.emit(row)


class PoseGroups(QWidget):
    changed = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.names: list[str] = []
        self.color_order: list[str] = []
        self.assignments: dict[Path, str] = {}
        self.records: list[PoseDatasetRecord] = []
        self.subject_ids: dict[Path, str] = {}
        self._saved_unit = ""
        self.datasets = QTableWidget(0, 3)
        self.groups = GroupTable(self.datasets)
        for table in (self.datasets, self.groups):
            table.setShowGrid(False)
            table.setAlternatingRowColors(True)
            table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
            table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
            table.verticalHeader().hide()
            table.verticalHeader().setDefaultSectionSize(max(25, table.fontMetrics().height() + 6))
            table.horizontalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
            table.setMinimumHeight(116)
        self.datasets.setAccessibleName("Datasets to assign")
        self.datasets.setHorizontalHeaderLabels(["Dataset", "Group", "Subject ID"])
        self.datasets.setColumnWidth(1, 89)
        self.datasets.setColumnWidth(2, 74)
        self.datasets.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.datasets.setDragDropMode(QAbstractItemView.DragDropMode.DragOnly)
        self.datasets.setDefaultDropAction(Qt.DropAction.CopyAction)
        self.datasets.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.datasets.customContextMenuRequested.connect(self._assignment_menu)
        self.datasets.itemActivated.connect(lambda item: self._assignment_menu(self.datasets.visualItemRect(item).center()))
        self.groups.setAccessibleName("Movement statistics by group or condition")
        self.groups.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.groups.setColumnWidth(1, 38)
        number_width = max(76, self.groups.fontMetrics().horizontalAdvance("0.0001234") + 20)
        self.groups.setColumnWidth(2, number_width)
        self.groups.setColumnWidth(3, number_width)
        self.groups.dropped.connect(self._drop)
        self.groups.row_moved.connect(self._move_group)
        self.groups.setContextMenuPolicy(Qt.ContextMenuPolicy.ActionsContextMenu)
        for table, label, key, slot in (
            (self.datasets, "Unassign", "Delete", lambda: self._assign(None)),
            (self.groups, "Move up", "Alt+Up", lambda: self._move_group(self.groups.currentRow(), self.groups.currentRow() - 1)),
            (self.groups, "Move down", "Alt+Down", lambda: self._move_group(self.groups.currentRow(), self.groups.currentRow() + 1)),
            (self.groups, "Rename group...", "F2", lambda: self._name_group(self.groups.currentRow())),
            (self.groups, "Delete group", "Delete", self._delete_group),
        ):
            action = QAction(label, table)
            action.setShortcut(key)
            action.setShortcutContext(Qt.ShortcutContext.WidgetShortcut)
            action.triggered.connect(slot)
            table.addAction(action)

        self.compare = QComboBox()
        self.compare.addItems(["Conditions", "Groups"])
        self.compare.setAccessibleName("Compare by")
        self.compare.currentIndexChanged.connect(self.changed)
        self.metric = QComboBox()
        self.metric.setAccessibleName("Movement metric")
        self.metric.addItem("Total", "distance")
        self.metric.addItem("Vertical", "vertical")
        self.metric.setToolTip("Select the metric for the table and movement distribution.\n"
                               "Total measures 2D distance. Vertical measures absolute height change per frame.")
        self.metric.currentIndexChanged.connect(self.changed)
        self.measure = QComboBox()
        self.measure.setAccessibleName("Bar plot measure")
        self.measure.addItem("Mean movement", "mean")
        self.measure.addItem("Steps ≥ threshold", "threshold")
        self.measure.currentIndexChanged.connect(self.changed)
        self.threshold = QDoubleSpinBox()
        self.threshold.setAccessibleName("Movement threshold per frame")
        self.threshold.setToolTip("Count steps at or above this value for both Total and Vertical movement.")
        self.threshold.setDecimals(4)
        self.threshold.setRange(0, 1_000_000)
        self.threshold.setSingleStep(0.01)
        self.threshold.setValue(0.1)
        self.threshold.setKeyboardTracking(False)
        self.threshold.valueChanged.connect(self.changed)
        self._thresholds: dict[str, float] = {}
        self._threshold_unit = ""
        self.unit = QComboBox()
        self.unit.setAccessibleName("Coordinate unit")
        self.unit.setToolTip("Show datasets in this coordinate unit")
        self.unit.currentIndexChanged.connect(self._sync_threshold)
        self.unit.currentIndexChanged.connect(self.changed)
        new_group = QPushButton("New &group...")
        new_group.clicked.connect(lambda: self._name_group())
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Compare"))
        controls.addWidget(self.compare)
        controls.addWidget(self.metric)
        controls.addWidget(self.unit)
        controls.addStretch()
        controls.addWidget(new_group)
        lower = QWidget()
        layout = QVBoxLayout(lower)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(controls)
        layout.addWidget(self.groups)
        self.test_options = QWidget()
        options = QHBoxLayout(self.test_options)
        options.setContentsMargins(0, 0, 0, 0)
        self.test = QComboBox()
        self.test.addItem("Descriptive", "none")
        self.test.addItem("Paired t-test", "paired")
        self.test.addItem("RM ANOVA", "anova")
        self.test.setToolTip("Paired t-test matches IDs per pair. Repeated-measures ANOVA uses only IDs in every group.\n"
                             "Both average repeated recordings per subject and group.")
        test_label = QLabel("&Test")
        test_label.setBuddy(self.test)
        self.reference = QComboBox()
        self.reference.setAccessibleName("Reference group")
        self.reference.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.reference.setMinimumContentsLength(7)
        self.reference.setEnabled(False)
        ref_label = QLabel("&Reference")
        ref_label.setBuddy(self.reference)
        options.addWidget(test_label)
        options.addWidget(self.test)
        options.addWidget(ref_label)
        options.addWidget(self.reference, 1)
        self.test.currentIndexChanged.connect(lambda index: self.reference.setEnabled(index > 0))
        self.test.currentIndexChanged.connect(self.changed)
        self.reference.currentIndexChanged.connect(self.changed)
        layout.addWidget(self.test_options)
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self.datasets)
        splitter.addWidget(lower)
        splitter.setSizes([340, 236])
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(splitter)
        self.setMinimumWidth(300)

    @property
    def custom(self) -> bool:
        return self.compare.currentIndex() == 1

    @property
    def paired(self) -> bool:
        return self.custom and self.test.currentData() != "none"

    @property
    def threshold_mode(self) -> bool:
        return self.measure.currentData() == "threshold"

    def _sync_threshold(self) -> None:
        if self._threshold_unit:
            self._thresholds[self._threshold_unit] = self.threshold.value()
        unit = self.unit.currentText() or self._saved_unit
        self._threshold_unit = unit
        self.threshold.blockSignals(True)
        self.threshold.setSuffix(f" {unit}/frame" if unit else "")
        self.threshold.setValue(self._thresholds.get(unit, 0.1))
        self.threshold.blockSignals(False)

    def _refresh_references(self, selected: str) -> None:
        self.reference.blockSignals(True)
        self.reference.clear()
        self.reference.addItems(self.names)
        self.reference.setCurrentText(selected)
        self.reference.blockSignals(False)

    def restore_session(self, settings: QSettings) -> None:
        state = settings.value("pose/groups", {})
        self.names = state.get("names", [])
        self.color_order = state.get("color_order", self.names.copy())
        self._saved_unit = state.get("unit", "")
        self._thresholds = state.get("thresholds", {})
        self._threshold_unit = ""
        self._sync_threshold()
        self.measure.setCurrentIndex(max(0, self.measure.findData(state.get("measure", "mean"))))
        self.assignments = {Path(path): name for path, name in state.get("assignments", {}).items()}
        self._refresh_references(state.get("reference", ""))
        metric = state.get("metric", "distance")
        if metric in ("upward", "downward"):
            metric = "vertical"
        self.metric.setCurrentIndex(max(0, self.metric.findData(metric)))
        method = state.get("test", "paired" if state.get("paired") else "none")
        self.test.setCurrentIndex(max(0, self.test.findData(method)))
        self.compare.setCurrentIndex(int(bool(self.names and state.get("custom"))))

    def save_session(self, settings: QSettings) -> None:
        if self._threshold_unit:
            self._thresholds[self._threshold_unit] = self.threshold.value()
        settings.setValue("pose/groups", {
            "names": self.names, "color_order": self.color_order, "custom": self.custom,
            "test": self.test.currentData(), "reference": self.reference.currentText(),
            "metric": self.metric.currentData(),
            "measure": self.measure.currentData(), "thresholds": self._thresholds,
            "unit": self.unit.currentText() or self._saved_unit,
            "assignments": {str(path): name for path, name in self.assignments.items()},
        })

    def set_records(self, records: list[PoseDatasetRecord]) -> None:
        self.records = records
        units = sorted({record.unit for record in records})
        previous = self.unit.currentText() or self._saved_unit
        self.unit.blockSignals(True)
        self.unit.clear()
        self.unit.addItems(units)
        self.unit.setCurrentText(previous)
        self.unit.blockSignals(False)
        self._sync_threshold()
        self.unit.setVisible(len(units) > 1)
        self.datasets.clearSelection()
        self.datasets.setRowCount(len(self.records))
        self.subject_ids.clear()
        for row, record in enumerate(self.records):
            dataset = QTableWidgetItem(record.name)
            dataset.setToolTip(str(record.dataset.path))
            self.datasets.setItem(row, 0, dataset)
            self.datasets.setItem(row, 1, QTableWidgetItem())
            subject = record.subject_id.strip() if len(record.dataset.tracks) == 1 else ""
            item = QTableWidgetItem(subject or "—")
            item.setToolTip(subject or "Excluded from pairing. Set Subject ID in Data for a single-track CSV.")
            self.subject_ids[record.dataset.path] = subject
            self.datasets.setItem(row, 2, item)

    def grouped_records(self) -> dict[str, list[PoseDatasetRecord]]:
        grouped = {name: [] for name in self.names} if self.custom else {}
        self.test_options.setVisible(self.custom)
        require_id = self.paired or self.threshold_mode
        self.datasets.setColumnHidden(2, not require_id)
        self.missing_ids = 0
        for row, record in enumerate(self.records):
            group = self.assignments.get(record.dataset.path)
            item = self.datasets.item(row, 1)
            item.setText(group or "—")
            item.setToolTip(group or "Drag onto a group or press Enter to assign")
            visible = record.unit == self.unit.currentText()
            self.datasets.setRowHidden(row, not visible)
            label = group if self.custom else record.condition
            if visible and label is not None:
                if require_id and not self.subject_ids[record.dataset.path]:
                    self.missing_ids += 1
                    continue
                grouped.setdefault(label, []).append(record)
        return grouped

    def show_statistics(self, means: dict[str, list[float]], colors: dict[str, QColor]) -> None:
        self.groups.reorder_enabled = self.custom
        self.groups.setAcceptDrops(self.custom)
        for action in self.groups.actions():
            action.setEnabled(self.custom and bool(self.names))
        titles = ["Mean (%)", "SD (%)"] if self.threshold_mode else ["Mean", "SD"]
        self.groups.setHorizontalHeaderLabels(["Group" if self.custom else "Condition", "n", *titles])
        sample = "subject" if self.paired or self.threshold_mode else "dataset"
        statistic = "subject percentages (%)" if self.threshold_mode else f"{sample} means ({self.unit.currentText()}/frame)"
        for col, tip in enumerate(("Drag rows to reorder groups. Drop datasets onto a group to assign them." if self.custom else "Original condition",
                                   f"Number of {sample}s with consecutive frames", f"Mean of {statistic}",
                                   f"Sample standard deviation of {statistic}")):
            self.groups.horizontalHeaderItem(col).setToolTip(tip)
            if col:
                self.groups.horizontalHeaderItem(col).setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.groups.setRowCount(len(means))
        for row, (name, values) in enumerate(means.items()):
            stats = [name, str(len(values)), f"{fmean(values):.4g}" if values else "—",
                     f"{stdev(values):.4g}" if len(values) > 1 else "—"]
            for col, value in enumerate(stats):
                item = QTableWidgetItem(value)
                item.setToolTip(value)
                if col == 0:
                    item.setData(Qt.ItemDataRole.DecorationRole, colors[name])
                else:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.groups.setItem(row, col, item)

    def _move_group(self, source: int, target: int) -> None:
        if not self.custom or source == target or not (0 <= source < len(self.names) and 0 <= target < len(self.names)):
            return
        self.names.insert(target, self.names.pop(source))
        self._refresh_references(self.reference.currentText())
        self.changed.emit()
        self.groups.selectRow(target)

    def _name_group(self, row: int | None = None) -> None:
        if row is not None and (not self.custom or row < 0):
            return
        old = self.names[row] if row is not None else ""
        text, ok = QInputDialog.getText(self, "Rename group" if old else "New group", "Group name", text=old)
        name = text.strip()
        if not ok or name == old:
            return
        if not name or any(other != old and other.casefold() == name.casefold() for other in self.names):
            QMessageBox.warning(self, "Group name", "Enter a unique, non-empty group name.")
            return
        if row is None:
            self.names.append(name)
            self.color_order.append(name)
        else:
            self.names[row] = name
            self.color_order[self.color_order.index(old)] = name
            self.assignments = {path: name if group == old else group for path, group in self.assignments.items()}
        current = self.reference.currentText()
        self._refresh_references(name if current == old else current)
        self._show_groups()
        self.groups.selectRow(self.names.index(name))

    def _delete_group(self) -> None:
        row = self.groups.currentRow()
        if not self.custom or row < 0:
            return
        name = self.names[row]
        if name in self.assignments.values():
            answer = QMessageBox.question(self, "Delete group", f'Delete "{name}" and unassign its datasets?')
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.names.pop(row)
        self.color_order.remove(name)
        self.assignments = {path: group for path, group in self.assignments.items() if group != name}
        self._refresh_references(self.reference.currentText())
        self._show_groups()

    def _show_groups(self) -> None:
        self.compare.blockSignals(True)
        self.compare.setCurrentIndex(int(bool(self.names)))
        self.compare.blockSignals(False)
        self.changed.emit()

    def _drop(self, row: int) -> None:
        if self.custom and 0 <= row < len(self.names):
            self._assign(self.names[row])

    def _assign(self, name: str | None) -> None:
        rows = [i.row() for i in self.datasets.selectionModel().selectedRows() if not self.datasets.isRowHidden(i.row())]
        if not rows:
            return
        for row in rows:
            path = self.records[row].dataset.path
            if name is None:
                self.assignments.pop(path, None)
            else:
                self.assignments[path] = name
        self._show_groups()

    def _assignment_menu(self, pos) -> None:
        if not self.names or not self.datasets.selectionModel().selectedRows():
            return
        menu = QMenu(self)
        menu.addSection("Assign to group")
        for name in self.names:
            menu.addAction(name, lambda checked=False, group=name: self._assign(group))
        menu.addSeparator()
        menu.addActions(self.datasets.actions())
        menu.exec(self.datasets.viewport().mapToGlobal(pos))
