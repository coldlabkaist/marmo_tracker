from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
import csv
from dataclasses import replace
from functools import partial
from io import StringIO
from pathlib import Path
import re

import cv2
import numpy as np
from PyQt6.QtCore import QIODevice, QPointF, QRectF, QSaveFile, QSettings, QSignalBlocker, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPixmap
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ...calibration import normalize_roi_points
from ...config import FPS, PROJECT_ROOT
from ...pose_analysis import (
    PairedComparison, PoseMovementSamples, RepeatedMeasuresAnova, extract_centroids, mean_sem, paired_comparisons,
    pose_densities, pose_movement_samples, repeated_measures_anova, scale_centroids, subject_means,
)
from ...pose_cache import PoseAnalysis, analysis_signature, csv_digest, read_analysis, write_analysis
from ...pose_io import load_pose_csv
from ...pose_metrics import summarize_pose_tracks
from ...pose_model import PoseCentroid, PoseDataset, PoseDatasetRecord, PoseFrame, PoseKeypoint
from ...pose_settings import PoseSettingsStore, PoseVideoSettings
from ...video_io import VideoReader
from ..analysis.analysis_view import (
    _chart_rect,
    _draw_chart_grid,
    _draw_chart_legend_top_right,
    _draw_empty,
    _fill_background,
    choose_figure_path,
)
from .pose_groups import PoseGroups, ReorderableTable
from ..widgets.roi_picker import RoiPickerDialog
from .pose_summary import PoseSummaryPanel
from ..tracking_style import TRACKING_COLORS, TRACKING_STYLE, UI_FONT_FAMILY
from ..widgets.video_panel import VideoPanel
from ..analysis.axis_labels import draw_axis_titles


SKELETON_EDGES = [
    ("Ear_L", "Face"),
    ("Face", "Ear_R"),
    ("Face", "Neck"),
    ("Neck", "Body_C"),
    ("Body_C", "Hand_L"),
    ("Body_C", "Hand_R"),
    ("Body_C", "Foot_L"),
    ("Body_C", "Foot_R"),
]

ROI_UNIT = "ROI%"
ROI_UPPER = 100.0


def _apply_saved_video_settings(record: PoseDatasetRecord, setting: PoseVideoSettings) -> None:
    record.settings_key = setting.key
    record.roi_points = normalize_roi_points(setting.roi_points) if record.video_path else []
    if setting.condition is not None:
        record.condition = setting.condition
    if len(record.dataset.tracks) == 1:
        record.subject_id = setting.subject_id or record.subject_id
    else:
        record.subject_id = ""


def _load_record(path: Path, store: PoseSettingsStore, names: dict[Path, str], options: tuple) -> PoseDatasetRecord:
    digest = csv_digest(path)
    # Do not substitute a nearby MP4 if the chosen recording is offline.
    video_path = store.saved_video_path(path) or path.with_suffix(".mp4")
    video = video_path if video_path.is_file() else None
    setting = store.get_video(path, video)
    roi = normalize_roi_points(setting.roi_points) if video else []
    signature = analysis_signature(digest, setting.key, roi, options)
    record = read_analysis(store.cache_dir, path, signature)
    if record is None:
        record = PoseDatasetRecord(load_pose_csv(path), video, _infer_condition(path))
    else:
        record.video_path = video
        record.condition = _infer_condition(path)
    record.csv_digest = digest
    record.dataset_alias = names.get(path, "")
    _apply_saved_video_settings(record, setting)
    return record


def _compute_pose_record(record: PoseDatasetRecord, confidence: float, centroid: str, interpolate: bool) -> None:
    raw = extract_centroids(record.dataset, confidence, centroid, interpolate, max_gap=8)
    width, height = _video_dimensions(record.video_path) if record.dataset.normalized else (None, None)
    scaled = scale_centroids(raw, record.dataset.normalized, width, height)
    if len(normalize_roi_points(record.roi_points)) == 4:
        record.centroids = _normalize_centroids_to_roi(scaled, record.roi_points)
        record.x_upper = ROI_UPPER
        record.y_upper = ROI_UPPER
        record.unit = ROI_UNIT
    elif record.dataset.normalized and width and height:
        record.x_upper = float(width)
        record.y_upper = float(height)
        record.centroids = _flip_centroid_y(scaled, record.y_upper)
        record.unit = "px"
    elif record.dataset.normalized:
        record.x_upper = 1.0
        record.y_upper = 1.0
        record.centroids = _flip_centroid_y(scaled, record.y_upper)
        record.unit = "norm"
    else:
        record.x_upper = max(1.0, max((point.x for point in scaled), default=1.0))
        record.y_upper = max(1.0, max((point.y for point in scaled), default=1.0))
        record.centroids = _flip_centroid_y(scaled, record.y_upper)
        record.unit = "px"


def _prepare_analysis(record: PoseDatasetRecord, options: tuple, cache_dir: Path) -> None:
    signature = analysis_signature(record.csv_digest, record.settings_key, record.roi_points, options)
    if record.analysis is not None and record.analysis.signature == signature:
        return
    _compute_pose_record(record, *options)
    record.analysis = PoseAnalysis(signature, pose_movement_samples(record), summarize_pose_tracks(record))
    try:
        write_analysis(cache_dir, record)
    except (OSError, ValueError, OverflowError) as exc:
        # A full or read-only cache must not prevent analysis or CSV export.
        print(f"Cannot cache {record.dataset.path}: {exc}")


class _PoseRestore(QThread):
    """Read and prepare a saved session without accessing widgets from the worker."""

    row_ready = pyqtSignal(int, object)

    def __init__(self, tab: PoseDataTab, paths: list[Path], selected: str) -> None:
        super().__init__(tab)
        self.paths = list(dict.fromkeys(paths))
        self.selected = selected
        self.store = tab.settings_store
        self.names = tab._display_names.copy()
        self.options = tab._compute_options()
        self.reused = 0

    def run(self) -> None:
        indices = sorted(range(len(self.paths)), key=lambda i: str(self.paths[i]) != self.selected)
        for index in indices:
            if self.isInterruptionRequested():
                return
            path = self.paths[index]
            try:
                record = _load_record(path, self.store, self.names, self.options)
                if self.isInterruptionRequested():
                    return
                if record.analysis is not None:
                    self.reused += 1
                _prepare_analysis(record, self.options, self.store.cache_dir)
            except Exception:
                # Preserve unavailable files at their original positions for the next launch.
                record = None
            self.row_ready.emit(index, record)


class PoseModeWidget(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.data_tab = PoseDataTab()
        self.analysis_tab = PoseBatchAnalysisTab()
        self.data_tab.records_changed.connect(self._update_analysis)
        self.data_tab.display_name_changed.connect(self.analysis_tab.refresh_display_name)

        tabs = QTabWidget()
        tabs.addTab(self.data_tab, "Data")
        tabs.addTab(self.analysis_tab, "Analysis")
        self.data_tab.restoring_changed.connect(lambda busy: tabs.setTabEnabled(1, not busy))

        project = QWidget()
        project_layout = QHBoxLayout(project)
        project_layout.setContentsMargins(0, 0, 8, 4)
        label = QLabel("Project")
        self.project_name = QLineEdit()
        self.project_name.setAccessibleName("2D project name")
        self.project_name.setPlaceholderText("Untitled")
        self.project_name.setMinimumWidth(240)
        self.project_name.setStyleSheet(
            "QLineEdit { background: %(control)s; border: 1px solid %(edge)s; padding: 3px 6px; }"
            "QLineEdit:focus { border-color: %(accent)s; }" % TRACKING_COLORS
        )
        label.setBuddy(self.project_name)
        project_layout.addWidget(label)
        project_layout.addWidget(self.project_name)
        tabs.setCornerWidget(project)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(tabs, 1)

    def release(self) -> None:
        self.data_tab.release()

    def _update_analysis(self, records) -> None:
        context = {
            "confidence": float(self.data_tab.confidence_spin.value()),
            "centroid": self.data_tab.centroid_combo.currentText(),
            "interpolate": self.data_tab.interpolate_check.isChecked(),
            "max_interpolation_gap": 8,
        }
        self.analysis_tab.set_records(
            records, context,
            samples={r.dataset.path: r.analysis.samples for r in records},
            metrics={r.dataset.path: r.analysis.metrics for r in records},
        )


class PoseDataTab(QWidget):
    records_changed = pyqtSignal(object)
    display_name_changed = pyqtSignal(object)
    restoring_changed = pyqtSignal(bool)

    TABLE_COLUMNS = ["Dataset", "Condition", "Subject ID", "Frames", "Tracks", "Keypoints", "Centroids", "ROI", "Video"]

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.settings_store = PoseSettingsStore()
        self.records: list[PoseDatasetRecord] = []
        self._display_names: dict[Path, str] = {}
        self._unavailable_csvs: dict[Path, int] = {}
        self._restore_worker: _PoseRestore | None = None
        self._restore_indices: list[int] | None = None
        self._restore_summary = ""
        self.video_reader: VideoReader | None = None
        self._selected_index = -1
        self._position = 0
        self._updating_table = False
        global_settings = self.settings_store.global_settings

        self.add_csv_button = QPushButton("Add pose CSVs...")
        self.remove_button = QPushButton("Remove selected")
        self.video_button = QPushButton("Set video...")
        self.settings_button = QPushButton("Dataset settings")
        self.pick_roi_button = QPushButton("Pick ROI...")
        self.clear_roi_button = QPushButton("Clear ROI")
        self.confidence_spin = QDoubleSpinBox()
        self.confidence_spin.setRange(0.0, 1.0)
        self.confidence_spin.setDecimals(2)
        self.confidence_spin.setSingleStep(0.05)
        self.confidence_spin.setValue(float(global_settings.get("confidence", 0.50)))
        self.centroid_combo = QComboBox()
        stored_centroid = str(global_settings.get("centroid", "Body_C") or "Body_C")
        self.centroid_combo.addItem(stored_centroid)
        if stored_centroid != "Body_C":
            self.centroid_combo.addItem("Body_C")
        self.interpolate_check = QCheckBox("Interpolate")
        self.interpolate_check.setChecked(bool(global_settings.get("interpolate", True)))
        self.overlay_check = QCheckBox("Overlay")
        self.overlay_check.setChecked(bool(global_settings.get("overlay", True)))
        self.roi_label = QLabel("ROI -")
        self.subject_filter = QComboBox()
        self.condition_filter = QComboBox()
        self.subject_filter.addItem("All subjects", None)
        self.condition_filter.addItem("All conditions", None)
        self.summary_label = QLabel("Add one or more 2D pose CSV files.")
        self.summary_label.setWordWrap(True)
        self.summary_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

        self.table = ReorderableTable(0, len(self.TABLE_COLUMNS))
        self._table_edit_triggers = self.table.editTriggers()
        self.table.setHorizontalHeaderLabels(self.TABLE_COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setAccessibleName("Pose datasets")
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.verticalHeader().setDefaultSectionSize(max(24, self.table.fontMetrics().height() + 6))
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        for col, width in enumerate([166, 115, 78, 56, 56, 70, 70, 42, 132]):
            self.table.setColumnWidth(col, width)
            alignment = Qt.AlignmentFlag.AlignRight if col in (3, 5, 6) else Qt.AlignmentFlag.AlignLeft
            self.table.horizontalHeaderItem(col).setTextAlignment(alignment | Qt.AlignmentFlag.AlignVCenter)

        self.video_panel = VideoPanel("2D Pose", inline_header=True)
        self.video_panel.source_label.setTextFormat(Qt.TextFormat.PlainText)
        self.video_panel.show_message("No pose data loaded")
        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setRange(0, 0)
        self.frame_spin = QSpinBox()
        self.frame_spin.setRange(0, 0)
        self.frame_spin.setAccessibleName("Pose frame")
        self.frame_slider.setAccessibleName("Pose frame timeline")
        self.video_panel.info_label.setToolTip("Video frame numbers start at 0. Pose frame numbers come from the CSV.")
        self.prev_button = QPushButton("-1")
        self.play_button = QPushButton("Play")
        self.play_button.setObjectName("trackingPlay")
        self.next_button = QPushButton("+1")
        self.frame_label = QLabel("frame -")

        self.play_timer = QTimer(self)
        self.play_timer.setInterval(round(1000 / FPS))
        self.play_timer.timeout.connect(self._play_next_frame)

        self._build_ui()
        self._bind_events()
        self._set_loaded(False)

    def release(self) -> None:
        self.play_timer.stop()
        if self._restore_worker is not None:
            self._restore_worker.requestInterruption()
            self._restore_worker.wait()
            self._restore_worker = None
        self._release_video()

    @property
    def restoring(self) -> bool:
        # Closing stops the thread before Qt sends editingFinished. Keep partial rows
        # protected from session saves until a full restore has been committed.
        return self._restore_indices is not None

    def restore_session(self, settings: QSettings) -> None:
        self._display_names = {Path(path): name for path, name in settings.value("pose/displayNames", {}).items()}
        paths = [Path(p) for p in settings.value("pose/csvPaths", [], type=list) if p]
        if not paths or self.records or self.restoring:
            return
        self._restore_indices = []
        worker = _PoseRestore(self, paths, settings.value("pose/currentCsv", ""))
        self._restore_worker = worker
        worker.row_ready.connect(self._restore_row)
        worker.finished.connect(self._finish_restore)
        worker.finished.connect(worker.deleteLater)
        self.restoring_changed.emit(True)
        self.table.reorder_enabled = False
        self._set_loaded(False)
        self._update_summary()
        self.video_panel.show_message("Opening saved pose data...")
        worker.start()

    def _restore_row(self, index: int, record: PoseDatasetRecord | None) -> None:
        worker = self._restore_worker
        if worker is None or self._restore_indices is None:
            return
        if record is None:
            self._unavailable_csvs[worker.paths[index]] = index
            self._update_summary()
            return
        # Load the previous selection first, then insert each recording in saved order.
        row = bisect_left(self._restore_indices, index)
        self._restore_indices.insert(row, index)
        self.records.insert(row, record)
        if row <= self._selected_index:
            self._selected_index += 1
        with QSignalBlocker(self.table):
            self.table.insertRow(row)
            self._fill_row(row, record)
        if self._selected_index < 0:
            self._select_record(row)
            self._set_loaded(True)
        self._update_summary()

    def _finish_restore(self) -> None:
        if self._restore_worker is None:
            return
        if self.records:
            self._refresh_centroid_choices()
            if self._restore_worker.options != self._compute_options():
                # The saved keypoint no longer exists in any available CSV.
                self._restore_worker.reused = 0
                self._rebuild_records()
                self._refresh_table()
                self.refresh_frame()
            reused = self._restore_worker.reused
            self._restore_summary = f"At startup: {reused} reused, {len(self.records) - reused} calculated"
            self.records_changed.emit(list(self.records))
        else:
            self.video_panel.show_message("No pose data loaded")
        self._restore_worker = None
        self._restore_indices = None
        self._refresh_dataset_filters()
        self._apply_dataset_filters()
        self.restoring_changed.emit(False)

    def save_session(self, settings: QSettings) -> None:
        if self.restoring:
            return
        paths = [str(record.dataset.path) for record in self.records]
        # A temporarily disconnected drive should not remove rows from the next session.
        for path, index in sorted(self._unavailable_csvs.items(), key=lambda item: item[1]):
            paths.insert(index, str(path))
        settings.setValue("pose/csvPaths", paths)
        settings.setValue("pose/displayNames", {str(path): name for path, name in self._display_names.items()})
        selected = self._current_record()
        if selected is not None:
            settings.setValue("pose/currentCsv", str(selected.dataset.path))
        elif not paths:
            settings.remove("pose/currentCsv")

    def load_pose_csv(self, path: Path) -> None:
        self.add_pose_csvs([Path(path)])

    def add_pose_csvs(self, paths: list[Path]) -> None:
        if self.restoring:
            return
        added = 0
        skipped = []
        loaded_paths = {record.dataset.path.resolve() for record in self.records}
        for path in paths:
            path = Path(path)
            if path.resolve() in loaded_paths:
                skipped.append(path.name)
                continue
            try:
                record = _load_record(path, self.settings_store, self._display_names, self._compute_options())
            except Exception as exc:
                QMessageBox.critical(self, "Pose CSV load failed", f"{path.name}\n\n{exc}")
                continue
            self._unavailable_csvs.pop(path, None)
            self.records.append(record)
            loaded_paths.add(path.resolve())
            added += 1

        if added:
            self._refresh_centroid_choices()
            self._rebuild_records()
            self._selected_index = len(self.records) - added
            self._refresh_table()
            self._select_record(self._selected_index)
            self._set_loaded(self._current_record() is not None)
            self.records_changed.emit(list(self.records))
        elif self._unavailable_csvs:
            self._update_summary()
        if skipped:
            QMessageBox.information(self, "Already loaded", "These CSV files are already loaded and were not added again:\n" + "\n".join(skipped))

    def _build_ui(self) -> None:
        toolbar = QHBoxLayout()
        toolbar.addWidget(self.add_csv_button)
        toolbar.addWidget(self.remove_button)
        toolbar.addStretch(1)
        for label, field in (("Confidence", self.confidence_spin), ("Centroid", self.centroid_combo)):
            toolbar.addWidget(QLabel(label))
            toolbar.addWidget(field)
        toolbar.addWidget(self.interpolate_check)
        toolbar.addSpacing(8)
        toolbar.addWidget(self.settings_button)

        filters = QHBoxLayout()
        for label, field in (("Subject", self.subject_filter), ("Condition", self.condition_filter)):
            field.setAccessibleName(label + " filter")
            field.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            field.setMinimumContentsLength(12)
            field.setMaximumWidth(200)
            filters.addWidget(QLabel(label))
            filters.addWidget(field, 1)
        self.sort_button = QPushButton("Sort")
        sort_menu = QMenu(self.sort_button)
        sort_menu.addAction("Subject, then condition", lambda: self._sort_records("subject"))
        sort_menu.addAction("Condition, then subject", lambda: self._sort_records("condition"))
        self.sort_button.setMenu(sort_menu)
        filters.addWidget(self.sort_button)
        filters.addStretch(1)

        datasets = QWidget()
        dataset_layout = QVBoxLayout(datasets)
        dataset_layout.setContentsMargins(0, 0, 0, 0)
        dataset_layout.addLayout(filters)
        dataset_layout.addWidget(self.table, 1)
        dataset_layout.addWidget(self.summary_label)

        video_tools = QHBoxLayout()
        video_tools.addWidget(self.video_button)
        video_tools.addWidget(self.roi_label)
        video_tools.addWidget(self.pick_roi_button)
        video_tools.addWidget(self.clear_roi_button)
        video_tools.addStretch(1)
        video_tools.addWidget(self.overlay_check)

        transport = QHBoxLayout()
        transport.addWidget(self.prev_button)
        transport.addWidget(self.play_button)
        transport.addWidget(self.next_button)
        transport.addSpacing(10)
        transport.addWidget(QLabel("Pose frame"))
        transport.addWidget(self.frame_spin)
        transport.addWidget(self.frame_slider, 1)
        transport.addWidget(self.frame_label)

        preview = QWidget()
        preview_layout = QVBoxLayout(preview)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        preview_layout.addLayout(video_tools)
        preview_layout.addWidget(self.video_panel, 1)
        preview_layout.addLayout(transport)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(datasets)
        splitter.addWidget(preview)
        splitter.setSizes([810, 430])

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(6)
        layout.addLayout(toolbar)
        layout.addWidget(splitter, 1)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setStyleSheet(TRACKING_STYLE)

    def _bind_events(self) -> None:
        self.add_csv_button.clicked.connect(self.open_pose_csvs)
        self.remove_button.clicked.connect(self.remove_selected)
        self.video_button.clicked.connect(self.open_selected_video)
        self.settings_button.clicked.connect(self.show_settings)
        self.pick_roi_button.clicked.connect(self.pick_selected_roi)
        self.clear_roi_button.clicked.connect(self.clear_selected_roi)
        self.confidence_spin.valueChanged.connect(lambda _value: self._settings_changed())
        self.centroid_combo.currentTextChanged.connect(lambda _value: self._settings_changed())
        self.interpolate_check.stateChanged.connect(lambda _state: self._settings_changed())
        self.overlay_check.stateChanged.connect(lambda _state: self._overlay_setting_changed())
        self.table.itemChanged.connect(self._table_item_changed)
        self.table.customContextMenuRequested.connect(self._table_context_menu)
        self.table.itemSelectionChanged.connect(self._table_selection_changed)
        self.table.row_moved.connect(self._table_row_moved)
        self.subject_filter.currentIndexChanged.connect(self._apply_dataset_filters)
        self.condition_filter.currentIndexChanged.connect(self._apply_dataset_filters)
        self.frame_slider.valueChanged.connect(self.set_position)
        self.frame_spin.valueChanged.connect(self._frame_spin_changed)
        self.prev_button.clicked.connect(lambda: self.set_position(self._position - 1))
        self.next_button.clicked.connect(lambda: self.set_position(self._position + 1))
        self.play_button.clicked.connect(self.toggle_play)

    def open_pose_csvs(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Open pose CSV files",
            str(PROJECT_ROOT / "data"),
            "CSV files (*.csv);;All files (*)",
        )
        if paths:
            self.add_pose_csvs([Path(path) for path in paths])

    def open_selected_video(self) -> None:
        record = self._current_record()
        if record is None:
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open video for selected pose data",
            str(record.dataset.path.parent),
            "Video files (*.mp4 *.avi *.mov *.mkv);;All files (*)",
        )
        if not path:
            return
        record.video_path = Path(path)
        _apply_saved_video_settings(record, self.settings_store.get_video(record.dataset.path, record.video_path))
        self._save_record_video_settings(record)
        self._compute_record(record)
        self._refresh_table()
        self._open_record_video(record)
        self._update_roi_label()
        self.refresh_frame()
        self.records_changed.emit(list(self.records))

    def show_settings(self) -> None:
        record = self._current_record()
        if record is None:
            QMessageBox.information(self, "2D Pose Settings", "No pose dataset selected.")
            return
        points = normalize_roi_points(record.roi_points)
        roi_text = "\n".join(f"{index + 1}: x={point['x']:.1f}, y={point['y']:.1f}" for index, point in enumerate(points))
        if not roi_text:
            roi_text = "not set"
        QMessageBox.information(
            self,
            "2D Pose Settings",
            "\n".join(
                [
                    f"Dataset: {record.dataset.path}",
                    f"Video: {record.video_path or 'not set'}",
                    f"Condition: {record.condition}",
                    f"Confidence: {self.confidence_spin.value():.2f}",
                    f"Centroid: {self.centroid_combo.currentText()}",
                    f"Interpolate: {'on' if self.interpolate_check.isChecked() else 'off'}",
                    f"Overlay: {'on' if self.overlay_check.isChecked() else 'off'}",
                    f"ROI: {len(points)}/4 points",
                    roi_text,
                    f"Saved to: {self.settings_store.path}",
                ]
            ),
        )

    def pick_selected_roi(self) -> None:
        record = self._current_record()
        frame_numbers = self._current_frame_numbers()
        if record is None or not frame_numbers:
            return
        if record.video_path is None:
            QMessageBox.warning(self, "Pick ROI", "Set a video for the selected dataset before picking ROI.")
            return
        frame_number = frame_numbers[self._position]
        frame, _ = self._read_video_frame(record, frame_number)
        picker = RoiPickerDialog("Pick 2D Pose ROI", "pose", frame, record.roi_points, self)
        if not picker.exec():
            return
        points = normalize_roi_points(picker.selected_points())
        if len(points) != 4:
            QMessageBox.warning(self, "Pick ROI", "ROI needs 4 points.")
            return
        record.roi_points = points
        self._save_record_video_settings(record)
        self._compute_record(record)
        self._refresh_table()
        self._update_roi_label()
        self.refresh_frame()
        self.records_changed.emit(list(self.records))

    def clear_selected_roi(self) -> None:
        record = self._current_record()
        if record is None:
            return
        record.roi_points = []
        self._save_record_video_settings(record)
        self._compute_record(record)
        self._refresh_table()
        self._update_roi_label()
        self.refresh_frame()
        self.records_changed.emit(list(self.records))

    def remove_selected(self) -> None:
        if not (0 <= self._selected_index < len(self.records)):
            return
        next_index = min(self._selected_index, len(self.records) - 2)
        self.records.pop(self._selected_index)
        self._release_video()
        self._selected_index = -1
        self._position = 0
        self._refresh_centroid_choices()
        self._refresh_table()
        if self.records:
            self._select_record(max(0, next_index))
        else:
            self.video_panel.show_message("No pose data loaded")
            self.frame_label.setText("frame -")
            self._update_roi_label()
        self._set_loaded(self._current_record() is not None)
        self.records_changed.emit(list(self.records))

    def set_position(self, position: int) -> None:
        frame_numbers = self._current_frame_numbers()
        if not frame_numbers:
            return
        position = max(0, min(int(position), len(frame_numbers) - 1))
        self._position = position
        frame_number = frame_numbers[position]
        for widget, value in [(self.frame_slider, position), (self.frame_spin, frame_number)]:
            if widget.value() != value:
                widget.blockSignals(True)
                widget.setValue(value)
                widget.blockSignals(False)
        self.refresh_frame()

    def toggle_play(self, force_stop: bool = False) -> None:
        if self.play_timer.isActive() or force_stop:
            self.play_timer.stop()
            self.play_button.setText("Play")
        elif self._current_frame_numbers():
            self.play_timer.start()
            self.play_button.setText("Pause")

    def refresh_frame(self) -> None:
        record = self._current_record()
        frame_numbers = self._current_frame_numbers()
        if record is None or not frame_numbers:
            return
        frame_number = frame_numbers[self._position]
        frame, video_index = self._read_video_frame(record, frame_number)
        overlay = None
        if self.overlay_check.isChecked():
            pose_frames = record.dataset.frames_at(frame_number)
            overlay = partial(self._draw_pose_overlay, record, pose_frames, frame.shape[:2])
        self.video_panel.set_frame(frame, video_index or 0, paint_overlay=overlay)
        if video_index is None:
            self.video_panel.info_label.setText(f"pose {frame_number}")
        self.frame_label.setText(f"{self._position + 1} / {len(frame_numbers)}")

    def _settings_changed(self) -> None:
        self._save_global_settings()
        if not self.records:
            return
        self._rebuild_records()
        self._refresh_table()
        self.refresh_frame()
        self.records_changed.emit(list(self.records))

    def _overlay_setting_changed(self) -> None:
        self._save_global_settings()
        self.refresh_frame()

    def _save_global_settings(self) -> None:
        self.settings_store.update_global(
            confidence=float(self.confidence_spin.value()),
            centroid=self.centroid_combo.currentText(),
            interpolate=self.interpolate_check.isChecked(),
            overlay=self.overlay_check.isChecked(),
        )

    def _rebuild_records(self) -> None:
        for record in self.records:
            self._compute_record(record)
        self._update_summary()

    def _compute_options(self) -> tuple[float, str, bool]:
        return self.confidence_spin.value(), self.centroid_combo.currentText(), self.interpolate_check.isChecked()

    def _compute_record(self, record: PoseDatasetRecord) -> None:
        _prepare_analysis(record, self._compute_options(), self.settings_store.cache_dir)

    def _video_name(self, record: PoseDatasetRecord) -> str:
        path = record.video_path
        return self._display_names.get(path, path.name) if path else ""

    def _refresh_table(self) -> None:
        self._updating_table = True
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.records))
        for row, record in enumerate(self.records):
            self._fill_row(row, record)
        self.table.blockSignals(False)
        self._updating_table = False
        self._refresh_dataset_filters()
        self._apply_dataset_filters()

    def _fill_row(self, row: int, record: PoseDatasetRecord) -> None:
        tracks = record.dataset.tracks
        values = [
            record.name,
            record.condition,
            record.subject_id if len(tracks) == 1 else "—",
            str(len(record.dataset.frame_numbers)),
            ", ".join(tracks),
            str(len(record.dataset.keypoint_names)),
            str(len(record.centroids)),
            f"{len(record.roi_points)}/4" if record.roi_points else "",
            self._video_name(record),
        ]
        for col, value in enumerate(values):
            item = QTableWidgetItem(value)
            item.setToolTip(value)
            if col in (3, 5, 6):
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            if col in (0, 1) or (col == 2 and len(tracks) == 1) or (col == 8 and record.video_path):
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEditable)
            else:
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            if col == 0:
                item.setToolTip(str(record.dataset.path))
            if col == 2:
                item.setToolTip("Subject ID applies to a single-track dataset." if len(tracks) == 1 else "Assigning subject IDs requires per-track identification for multi-track datasets.")
            if col == 8 and record.video_path:
                item.setToolTip(str(record.video_path))
            elif col == 8:
                missing = self.settings_store.saved_video_path(record.dataset.path)
                if missing:
                    item.setText("Video unavailable")
                    item.setToolTip(str(missing))
            self.table.setItem(row, col, item)

    def _refresh_centroid_choices(self) -> None:
        current = self.centroid_combo.currentText() or "Body_C"
        keypoints: list[str] = []
        for record in self.records:
            for name in record.dataset.keypoint_names:
                if name not in keypoints:
                    keypoints.append(name)
        names = []
        if "Body_C" in keypoints:
            names.append("Body_C")
        names.extend(name for name in keypoints if name not in names)
        names.append("valid keypoint mean")
        if not names:
            names = ["Body_C", "valid keypoint mean"]
        self.centroid_combo.blockSignals(True)
        self.centroid_combo.clear()
        self.centroid_combo.addItems(names)
        self.centroid_combo.setCurrentText(current if current in names else names[0])
        self.centroid_combo.blockSignals(False)

    def _table_context_menu(self, position) -> None:
        row = self.table.rowAt(position.y())
        if row < 0 or self.restoring:
            return
        self.table.selectRow(row)
        menu = QMenu(self.table)
        dataset = menu.addAction("Rename Dataset")
        video = menu.addAction("Rename Video")
        video.setEnabled(self.records[row].video_path is not None)
        action = menu.exec(self.table.viewport().mapToGlobal(position))
        menu.deleteLater()
        if action in (dataset, video):
            self.table.setCurrentCell(row, 0 if action == dataset else 8)
            self.table.editItem(self.table.currentItem())

    def _rename_item(self, item: QTableWidgetItem, record: PoseDatasetRecord) -> None:
        dataset = item.column() == 0
        path = record.dataset.path if dataset else record.video_path
        if path is None:
            return
        default = path.stem if dataset else path.name
        name = item.text().strip() or default
        if name == default:
            self._display_names.pop(path, None)
        else:
            self._display_names[path] = name
        with QSignalBlocker(self.table):
            if dataset:
                record.dataset_alias = self._display_names.get(path, "")
                item.setText(record.name)
            else:
                # The same recording can be linked to several pose CSVs.
                for row, other in enumerate(self.records):
                    if other.video_path == path:
                        self.table.item(row, 8).setText(name)
        current = self._current_record()
        if current is not None:
            self._update_source_label(current)
        self.display_name_changed.emit(path)

    def _table_item_changed(self, item: QTableWidgetItem) -> None:
        if self._updating_table or item.column() not in (0, 1, 2, 8):
            return
        row = item.row()
        if 0 <= row < len(self.records):
            record = self.records[row]
            if item.column() in (0, 8):
                self._rename_item(item, record)
                return
            if item.column() == 1:
                record.condition = item.text().strip() or "unknown"
            elif len(record.dataset.tracks) == 1:
                record.subject_id = item.text().strip()
            else:
                return
            self._save_record_video_settings(record)
            self._refresh_dataset_filters()
            self._apply_dataset_filters()
            self.records_changed.emit(list(self.records))

    def _table_selection_changed(self) -> None:
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() is not None else []
        if not rows:
            return
        self._select_record(rows[0].row())

    def _table_row_moved(self, source: int, target: int) -> None:
        if not self.table.reorder_enabled:
            return
        if not (0 <= source < len(self.records)) or not (0 <= target < len(self.records)) or source == target:
            return
        record = self.records.pop(source)
        self.records.insert(target, record)
        self._selected_index = target
        self._refresh_table()
        self._select_record(target)
        self.records_changed.emit(list(self.records))

    def _refresh_dataset_filters(self) -> None:
        for combo, values, label in (
            (self.subject_filter, {record.subject_id for record in self.records}, "All subjects"),
            (self.condition_filter, {record.condition for record in self.records}, "All conditions"),
        ):
            previous = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            combo.addItem(label, None)
            for value in sorted(values, key=lambda text: (not bool(text), text.casefold())):
                combo.addItem(value if value else "(Unassigned)", value)
            index = combo.findData(previous) if previous is not None else 0
            combo.setCurrentIndex(max(0, index))
            combo.blockSignals(False)

    def _apply_dataset_filters(self) -> None:
        subject = self.subject_filter.currentData()
        condition = self.condition_filter.currentData()
        visible = []
        self.table.blockSignals(True)
        for row, record in enumerate(self.records):
            matches = (subject is None or record.subject_id == subject) and (condition is None or record.condition == condition)
            self.table.setRowHidden(row, not matches)
            if matches:
                visible.append(row)
        self.table.reorder_enabled = not self.restoring and subject is None and condition is None
        if self._selected_index not in visible:
            self.table.clearSelection()
            self._selected_index = -1
        elif self._selected_index >= 0:
            self.table.selectRow(self._selected_index)
        self.table.blockSignals(False)
        if self._selected_index < 0 and visible:
            self._select_record(visible[0])
        elif not visible:
            self.play_timer.stop()
            self.play_button.setText("Play")
            self._release_video()
            self.video_panel.show_message("No datasets match the filters" if self.records else "No pose data loaded")
            self.frame_label.setText("frame -")
            self._update_roi_label()
        self._set_loaded(bool(visible))
        self._update_summary()

    def _sort_records(self, first: str) -> None:
        selected = self._current_record()
        def key(record):
            subject = record.subject_id.strip()
            condition = record.condition.strip()
            subject_key = (not bool(subject), subject.casefold())
            condition_key = (not bool(condition), condition.casefold())
            return (subject_key, condition_key) if first == "subject" else (condition_key, subject_key)
        self.records.sort(key=key)
        self._selected_index = next((i for i, record in enumerate(self.records) if record is selected), -1)
        self._refresh_table()
        self.records_changed.emit(list(self.records))

    def _select_record(self, index: int) -> None:
        if not (0 <= index < len(self.records)):
            return
        if self.table.isRowHidden(index):
            index = next((row for row in range(len(self.records)) if not self.table.isRowHidden(row)), -1)
            if index < 0:
                return
        self._selected_index = index
        self.table.blockSignals(True)
        self.table.selectRow(index)
        self.table.blockSignals(False)
        self._position = 0
        self._open_record_video(self.records[index])
        self._set_frame_range()
        self._update_roi_label()
        self.refresh_frame()

    def _update_source_label(self, record: PoseDatasetRecord) -> None:
        source = record.video_path or record.dataset.path
        self.video_panel.source_label.setText(self._video_name(record) or record.dataset_alias or source.name)
        self.video_panel.source_label.setToolTip(str(source))

    def _open_record_video(self, record: PoseDatasetRecord) -> None:
        self._release_video()
        self._update_source_label(record)
        if record.video_path is None:
            return
        try:
            self.video_reader = VideoReader(record.video_path)
        except Exception as exc:
            QMessageBox.warning(self, "Pose video load failed", f"{record.video_path.name}\n\n{exc}")
            self.video_reader = None
            return
        fps = self.video_reader.fps if self.video_reader.fps > 1 else FPS
        self.play_timer.setInterval(max(1, round(1000 / fps)))

    def _read_video_frame(self, record: PoseDatasetRecord, frame_number: int) -> tuple[np.ndarray, int | None]:
        if self.video_reader is not None:
            index = record.dataset.video_index(frame_number, self.video_reader.fps)
            video_frame = max(0, min(self.video_reader.frame_count - 1, index))
            try:
                return self.video_reader.read(video_frame), video_frame
            except Exception:
                pass
        width = int(record.x_upper) if record.unit == "px" else 960
        height = int(record.y_upper) if record.unit == "px" else 540
        return np.full((max(240, height), max(320, width), 3), 22, dtype=np.uint8), None

    def _draw_pose_overlay(
        self, record: PoseDatasetRecord, pose_frames: list[PoseFrame],
        source_shape: tuple[int, int], pixmap: QPixmap,
    ) -> None:
        # Project the coordinates into the fitted image. Pens, markers and type stay in screen pixels.
        height, width = source_shape
        sx, sy = pixmap.width() / width, pixmap.height() / height
        dataset = record.dataset
        threshold = float(self.confidence_spin.value())
        outline = QColor(15, 23, 27, 210)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setFont(QFont(UI_FONT_FAMILY, 9))

        def project(point: PoseKeypoint | PoseCentroid) -> QPointF:
            x = point.x * width if dataset.normalized else point.x
            y = point.y * height if dataset.normalized else point.y
            return QPointF(max(0, min(width - 1, x)) * sx, max(0, min(height - 1, y)) * sy)

        for index, pose_frame in enumerate(pose_frames):
            points = {name: project(point) for name, point in pose_frame.keypoints.items()
                      if _score_ok(point, threshold)}
            if not points:
                continue
            color = _track_qcolor(pose_frame.track, index).lighter(135)
            for pen in (QPen(outline, 3.5), QPen(color, 1.8)):
                painter.setPen(pen)
                for first, second in SKELETON_EDGES:
                    if first in points and second in points:
                        painter.drawLine(points[first], points[second])
            painter.setBrush(color)
            painter.setPen(QPen(outline, 1.2))
            for pos in points.values():
                painter.drawEllipse(pos, 3.0, 3.0)

            left = min(pos.x() for pos in points.values())
            right = max(pos.x() for pos in points.values())
            if "Face" in points:
                _draw_pose_label(painter, "Face", right, points["Face"].y() - 5)
            if "Body_C" in points:
                _draw_pose_label(painter, "Body_C", left, points["Body_C"].y(), align_left=True)
            centroid = self._centroid_for_pose_frame(dataset, pose_frame)
            if centroid is not None:
                center = project(centroid)
                for pen in (QPen(outline, 3.5), QPen(QColor("white"), 1.5)):
                    painter.setPen(pen)
                    painter.drawLine(center - QPointF(5, 0), center + QPointF(5, 0))
                    painter.drawLine(center - QPointF(0, 5), center + QPointF(0, 5))
                _draw_pose_label(painter, pose_frame.track, right, center.y() + 8)

        roi = [QPointF(p["x"] * sx, p["y"] * sy) for p in normalize_roi_points(record.roi_points)]
        if roi:
            roi_color = QColor(0, 210, 255)
            painter.setPen(QPen(roi_color, 1.5))
            painter.setBrush(roi_color)
            for i, pos in enumerate(roi):
                if i or len(roi) >= 3:
                    painter.drawLine(roi[i - 1], pos)
                painter.drawEllipse(pos, 3.5, 3.5)
                _draw_pose_label(painter, str(i + 1), pos.x(), pos.y() - 7)
        painter.end()

    def _centroid_for_pose_frame(self, dataset: PoseDataset, pose_frame: PoseFrame) -> PoseCentroid | None:
        matches = extract_centroids(
            PoseDataset(path=dataset.path, frames=[pose_frame], keypoint_names=dataset.keypoint_names, normalized=dataset.normalized),
            min_score=float(self.confidence_spin.value()),
            preferred_keypoint=self.centroid_combo.currentText(),
            interpolate=False,
        )
        return matches[0] if matches else None

    def _set_frame_range(self) -> None:
        frame_numbers = self._current_frame_numbers()
        if not frame_numbers:
            self.frame_slider.setRange(0, 0)
            self.frame_spin.setRange(0, 0)
            return
        self.frame_slider.blockSignals(True)
        self.frame_slider.setRange(0, len(frame_numbers) - 1)
        self.frame_slider.setValue(0)
        self.frame_slider.blockSignals(False)
        self.frame_spin.blockSignals(True)
        self.frame_spin.setRange(min(frame_numbers), max(frame_numbers))
        self.frame_spin.setValue(frame_numbers[0])
        self.frame_spin.blockSignals(False)

    def _frame_spin_changed(self, frame_number: int) -> None:
        frame_numbers = self._current_frame_numbers()
        if not frame_numbers:
            return
        index = bisect_left(frame_numbers, int(frame_number))
        if index >= len(frame_numbers):
            index = len(frame_numbers) - 1
        elif index > 0 and abs(frame_numbers[index - 1] - frame_number) < abs(frame_numbers[index] - frame_number):
            index -= 1
        self.set_position(index)

    def _play_next_frame(self) -> None:
        frame_numbers = self._current_frame_numbers()
        if self._position >= len(frame_numbers) - 1:
            self.toggle_play(force_stop=True)
            return
        self.set_position(self._position + 1)

    def _current_record(self) -> PoseDatasetRecord | None:
        if 0 <= self._selected_index < len(self.records):
            return self.records[self._selected_index]
        return None

    def _current_frame_numbers(self) -> list[int]:
        record = self._current_record()
        return record.dataset.frame_numbers if record is not None else []

    def _release_video(self) -> None:
        if self.video_reader is not None:
            self.video_reader.release()
        self.video_reader = None

    def _save_record_video_settings(self, record: PoseDatasetRecord) -> None:
        setting = self.settings_store.get_video(record.dataset.path, record.video_path)
        setting.roi_points = normalize_roi_points(record.roi_points)
        setting.condition = record.condition
        if len(record.dataset.tracks) == 1:
            setting.subject_id = record.subject_id
        record.settings_key = setting.key
        self.settings_store.update_video(setting)

    def _update_roi_label(self) -> None:
        record = self._current_record()
        self.pick_roi_button.setEnabled(not self.restoring and record is not None and self.video_reader is not None)
        self.clear_roi_button.setEnabled(not self.restoring and record is not None and bool(record.roi_points))
        if record is None:
            self.roi_label.setText("ROI -")
            return
        self.roi_label.setText(f"ROI {len(record.roi_points)}/4")

    def _set_loaded(self, loaded: bool) -> None:
        self._update_roi_label()
        self.add_csv_button.setEnabled(not self.restoring)
        self.sort_button.setEnabled(not self.restoring and len(self.records) > 1)
        self.subject_filter.setEnabled(not self.restoring and bool(self.records))
        self.condition_filter.setEnabled(not self.restoring and bool(self.records))
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers if self.restoring else self._table_edit_triggers)
        if not loaded:
            self.video_panel.source_label.clear()
            self.video_panel.source_label.setToolTip("")
        for widget in [
            self.remove_button,
            self.video_button,
            self.confidence_spin,
            self.centroid_combo,
            self.interpolate_check,
        ]:
            widget.setEnabled(loaded and not self.restoring)
        for widget in [
            self.settings_button,
            self.overlay_check,
            self.frame_slider,
            self.frame_spin,
            self.prev_button,
            self.play_button,
            self.next_button,
        ]:
            widget.setEnabled(loaded)

    def _update_summary(self) -> None:
        if self._restore_worker is not None:
            done = len(self.records) + len(self._unavailable_csvs)
            self.summary_label.setText(f"Restoring pose data… {done} of {len(self._restore_worker.paths)} CSVs")
            return
        visible = sum(not self.table.isRowHidden(row) for row in range(len(self.records)))
        text = f"{visible} of {len(self.records)} datasets shown"
        if self._restore_summary:
            text += f" · {self._restore_summary}"
        if self._unavailable_csvs:
            text += f" · Unavailable CSV files: {len(self._unavailable_csvs)}"
        elif self.records:
            text += " · Filters apply to this table · Double-click Dataset or Video to rename"
        else:
            text = "Add one or more 2D pose CSV files."
        self.summary_label.setText(text)
        self.summary_label.setToolTip("\n".join(map(str, self._unavailable_csvs)))


class PoseBatchAnalysisTab(QWidget):
    # File suffix, plot kind and metric for the individual movement figures.
    MOVEMENT_FIGURES = {
        "total_movement": ("mean", "distance"),
        "vertical_movement": ("mean", "vertical"),
        "total_distribution": ("movement_distribution", "distance"),
        "vertical_distribution": ("movement_distribution", "vertical"),
        "total_ccdf": ("movement_ccdf", "distance"),
        "vertical_ccdf": ("movement_ccdf", "vertical"),
        "y_position_distribution": ("position_distribution", None),
    }

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.records: list[PoseDatasetRecord] = []
        self.dataset_combo = QComboBox()
        self.summary_label = QLabel("No 2D pose datasets loaded.")
        self.trajectory_plot = PoseTrajectoryPlot()
        self.heatmap_plot = PoseHeatmapPlot()
        self.condition_colors: dict[str, QColor] = {}
        self.group_panel = PoseGroups()
        self._distributions: dict[Path, PoseMovementSamples] = {}
        self.movement_plots = {metric: PoseConditionFeaturePlot() for metric in ("distance", "vertical")}
        self.movement_densities = {
            metric: PoseDensityPlot(f"{label} movement distribution", f"{label} movement")
            for metric, label in (("distance", "Total"), ("vertical", "Vertical"))
        }
        self.body_y_density_plot = PoseDensityPlot("Y position distribution", "Y position")
        self.summary_panel = PoseSummaryPanel()

        self._build_ui()
        self.dataset_combo.currentIndexChanged.connect(lambda _index: self._update_selected_plots())
        self.group_panel.changed.connect(self._update_comparison)
        self._update_comparison()

    def set_records(self, records: list[PoseDatasetRecord], context: dict | None = None, *,
                    samples: dict[Path, PoseMovementSamples] | None = None, metrics: dict | None = None) -> None:
        selected = self._selected_record()
        self.records = list(records)
        self.condition_colors = _condition_color_map(self.records)
        self._refresh_dataset_combo()
        index = next((i for i, record in enumerate(self.records) if record is selected), -1)
        if index >= 0:
            self.dataset_combo.blockSignals(True)
            self.dataset_combo.setCurrentIndex(index)
            self.dataset_combo.blockSignals(False)
        self._update_selected_plots()
        self._distributions = samples if samples is not None else {r.dataset.path: pose_movement_samples(r) for r in self.records}
        self.group_panel.set_records(self.records)
        self._update_comparison()
        self.summary_panel.set_records(self.records, context, metrics=metrics)
        self._update_summary()

    def refresh_display_name(self, path: Path) -> None:
        # Renaming a dataset only changes labels, not its movement measurements.
        for row, record in enumerate(self.records):
            if record.dataset.path == path:
                self._refresh_dataset_combo()
                self.group_panel.datasets.item(row, 0).setText(record.name)
                self.summary_panel.rename_dataset(path, record.name)
                break

    @property
    def condition_movement_plot(self) -> PoseConditionFeaturePlot:
        return self.movement_plots[self.group_panel.metric.currentData()]

    @property
    def movement_density_plot(self) -> PoseDensityPlot:
        return self.movement_densities[self.group_panel.metric.currentData()]

    def _update_comparison(self) -> None:
        panel = self.group_panel
        grouped = panel.grouped_records()
        palette = panel.color_order if panel.custom else grouped
        colors = {name: _condition_qcolor(name, index) for index, name in enumerate(palette)}
        for metric in self.movement_plots:
            self._update_metric(metric, grouped, colors)
        self.density_stack.setCurrentWidget(self.movement_density_plot)
        self.detail_stack.setCurrentWidget(self.subject_table if panel.threshold_mode else self.body_y_density_plot)
        if panel.threshold_mode:
            self._update_subject_table()
        self._update_figure_actions()

    def _update_metric(self, metric: str, grouped: dict, colors: dict) -> None:
        panel = self.group_panel
        anova = None
        tests = {}
        subjects = {}
        threshold = panel.threshold.value() if panel.threshold_mode else None
        movement = {r.dataset.path: self._distributions[r.dataset.path].steps(metric)
                    for rows in grouped.values() for r in rows}
        observations = {}
        for name, rows in grouped.items():
            observations[name] = []
            for record in rows:
                steps = movement[record.dataset.path]
                if steps.size:
                    # Each recording contributes one percentage, independent of its duration.
                    if threshold is None:
                        value = float(steps.mean())
                    else:
                        value = 100 * np.count_nonzero(steps >= threshold) / steps.size
                    observations[name].append((record.subject_id, value))
        if panel.paired or panel.threshold_mode:
            subjects = {name: subject_means(values) for name, values in observations.items()}
            if panel.paired and panel.test.currentData() == "anova":
                anova = repeated_measures_anova(subjects)
                subjects = {name: {key: values[key] for key in anova.subjects} for name, values in subjects.items()}
                included = set(anova.subjects)
                grouped = {name: [r for r in rows if r.subject_id.strip() in included] for name, rows in grouped.items()}
            means = {name: list(values.values()) for name, values in subjects.items()}
            if panel.paired:
                tests = paired_comparisons(subjects)
        else:
            means = {name: [value for _, value in values] for name, values in observations.items()}
        steps = {name: [movement[r.dataset.path] for r in rows] for name, rows in grouped.items()}
        ids = {name: [panel.subject_ids[r.dataset.path] for r in rows] for name, rows in grouped.items()}
        subject_ids = ids if any(any(group) for group in ids.values()) else None
        unit = panel.unit.currentText()
        empty = "No consecutive steps to compare"
        if not unit:
            empty = "Add pose CSVs in Data"
        elif panel.custom and not panel.names:
            empty = "Create a group to start comparing datasets"
        elif anova and not anova.subjects:
            empty = "No Subject ID has valid movement in every group"
        elif panel.missing_ids and not any(grouped.values()):
            empty = "Set Subject IDs in Data for single-track CSVs"
        elif panel.custom and not any(grouped.values()):
            empty = "Drag datasets onto a group in the table"
        distribution = self.movement_densities[metric]
        self.movement_plots[metric].set_data(
            means, colors, unit, panel.custom, empty, tests,
            panel.reference.currentText() if panel.paired else "", panel.missing_ids, anova, distribution.variable,
            threshold=threshold, subject_values=subjects,
        )
        distribution.threshold = threshold
        distribution.set_data(steps, colors, f"{unit}/frame", subject_ids=subject_ids)
        if metric == panel.metric.currentData():
            panel.show_statistics(means, colors)
            if panel.threshold_mode:
                return
            positions = {name: [self._distributions[r.dataset.path].positions for r in rows] for name, rows in grouped.items()}
            y_max = max((r.y_upper for rows in grouped.values() for r in rows), default=1.0)
            self.body_y_density_plot.set_data(positions, colors, unit, y_max, subject_ids=subject_ids)

    def _update_subject_table(self) -> None:
        panel = self.group_panel
        table = self.subject_table
        total = self.movement_plots["distance"].subject_values
        vertical = self.movement_plots["vertical"].subject_values
        # Both metrics come from exactly the same consecutive steps.
        self.subject_rows = [(name, sid, values[sid], vertical[name][sid])
                             for name, values in total.items() for sid in sorted(values)]
        table.horizontalHeaderItem(0).setText("Group" if panel.custom else "Condition")
        table.setRowCount(len(self.subject_rows))
        for row, values in enumerate(self.subject_rows):
            for col, value in enumerate(values):
                item = QTableWidgetItem(f"{value:.3f}" if col >= 2 else value)
                item.setToolTip(str(value))
                if col >= 2:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                table.setItem(row, col, item)

    def _set_distribution(self, mode: str) -> None:
        for plot in self.movement_densities.values():
            plot.show_ccdf = mode == "CCDF"
            plot.update()

    def _build_ui(self) -> None:
        toolbar = QHBoxLayout()
        dataset_label = QLabel("Dataset")
        dataset_label.setBuddy(self.dataset_combo)
        toolbar.addWidget(dataset_label)
        toolbar.addWidget(self.dataset_combo)
        toolbar.addWidget(self.summary_label, 1)

        spatial_splitter = QSplitter(Qt.Orientation.Horizontal)
        spatial_splitter.setChildrenCollapsible(False)
        spatial_splitter.addWidget(self.trajectory_plot)
        spatial_splitter.addWidget(self.heatmap_plot)
        spatial_splitter.setSizes([620, 620])
        spatial_page = QWidget()
        spatial_layout = QVBoxLayout(spatial_page)
        spatial_layout.setContentsMargins(0, 0, 0, 0)
        spatial_layout.addLayout(toolbar)
        spatial_layout.addWidget(spatial_splitter, 1)

        means = QSplitter(Qt.Orientation.Horizontal)
        means.setChildrenCollapsible(False)
        self.density_stack = QStackedWidget()
        for metric, chart in self.movement_plots.items():
            means.addWidget(chart)
            self.density_stack.addWidget(self.movement_densities[metric])
        distributions = QSplitter(Qt.Orientation.Horizontal)
        distributions.setChildrenCollapsible(False)
        curve_panel = QWidget()
        curve_layout = QGridLayout(curve_panel)
        curve_layout.setContentsMargins(0, 0, 0, 0)
        curve_layout.addWidget(self.density_stack, 0, 0)
        self.distribution_combo = QComboBox()
        self.distribution_combo.addItems(["CCDF", "PDF"])
        self.distribution_combo.setAccessibleName("Movement distribution")
        self.distribution_combo.setToolTip("CCDF shows the percentage of steps at or above each threshold.\n"
                                           "PDF shows the estimated probability density.")
        self.distribution_combo.currentTextChanged.connect(self._set_distribution)
        self._set_distribution(self.distribution_combo.currentText())
        selector = QHBoxLayout()
        selector.setContentsMargins(0, 5, 8, 0)
        selector.addWidget(self.distribution_combo)
        curve_layout.addLayout(selector, 0, 0, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight)
        distributions.addWidget(curve_panel)
        self.subject_table = QTableWidget(0, 4)
        self.subject_table.setAccessibleName("Steps at or above threshold by subject")
        self.subject_table.setAlternatingRowColors(True)
        self.subject_table.setShowGrid(False)
        self.subject_table.setHorizontalHeaderLabels(["Group", "Subject ID", "Total (%)", "Vertical (%)"])
        for col in range(4):
            align = Qt.AlignmentFlag.AlignRight if col >= 2 else Qt.AlignmentFlag.AlignLeft
            self.subject_table.horizontalHeaderItem(col).setTextAlignment(align | Qt.AlignmentFlag.AlignVCenter)
        self.subject_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.subject_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.subject_table.verticalHeader().hide()
        self.subject_table.verticalHeader().setDefaultSectionSize(max(22, self.fontMetrics().height() + 5))
        self.subject_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.subject_table.setColumnWidth(1, 87)
        self.subject_table.setColumnWidth(2, 88)
        self.subject_table.setColumnWidth(3, 96)
        self.detail_stack = QStackedWidget()
        self.detail_stack.addWidget(self.body_y_density_plot)
        self.detail_stack.addWidget(self.subject_table)
        distributions.addWidget(self.detail_stack)
        distributions.setSizes([440, 440])
        charts = QSplitter(Qt.Orientation.Vertical)
        charts.setChildrenCollapsible(False)
        charts.addWidget(means)
        charts.addWidget(distributions)
        charts.setSizes([304, 280])
        feature_splitter = QSplitter(Qt.Orientation.Horizontal)
        feature_splitter.setChildrenCollapsible(False)
        feature_splitter.addWidget(self.group_panel)
        feature_splitter.addWidget(charts)
        feature_splitter.setSizes([334, 888])
        feature_splitter.setStretchFactor(0, 0)
        feature_splitter.setStretchFactor(1, 1)

        feature_page = QWidget()
        feature_layout = QVBoxLayout(feature_page)
        feature_layout.setContentsMargins(6, 6, 6, 6)
        feature_layout.addWidget(feature_splitter, 1)

        self.analysis_tabs = QTabWidget()
        for page, title in ((spatial_page, "Spatial views"), (feature_page, "Movement and position"),
                            (self.summary_panel, "Results && Compare")):
            scroll = QScrollArea()
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            scroll.setWidgetResizable(True)
            scroll.setWidget(page)
            self.analysis_tabs.addTab(scroll, title)

        self.figure_button = QPushButton("E&xport figure")
        self.figure_tools = QWidget()
        tools = QHBoxLayout(self.figure_tools)
        tools.setContentsMargins(0, 0, 0, 0)
        tools.addWidget(self.group_panel.measure)
        tools.addWidget(self.group_panel.threshold)
        tools.addWidget(self.figure_button)
        self.analysis_tabs.setCornerWidget(self.figure_tools)
        self._figure_menus = []
        self._plot_export_actions = {}
        for plots in (
            (("trajectory", "Trajectory"), ("heatmap", "Occupancy heatmap"),
             ("separate_spatial", "Save both as separate files"), ("spatial", "Entire section"),
             ("all_spatial", "All datasets as separate files")),
            (("total_movement", "Mean total movement"), ("vertical_movement", "Mean vertical movement"),
             ("total_distribution", "Total movement PDF"), ("vertical_distribution", "Vertical movement PDF"),
             ("total_ccdf", "Total movement CCDF"), ("vertical_ccdf", "Vertical movement CCDF"),
             ("y_position_distribution", "Y position PDF"), ("separate", "Save all seven as separate files"),
             ("comparison", "Combined figure"), ("subject_csv", "Subject percentages (CSV)")),
        ):
            menu = QMenu(self.figure_button)
            for key, title in plots:
                if key in ("separate_spatial", "separate", "all_spatial"):
                    menu.addSeparator()
                action = menu.addAction(title + "...")
                action.triggered.connect(lambda checked=False, key=key: self._export_figure(key))
                self._plot_export_actions[key] = action
            self._figure_menus.append(menu)
        self.analysis_tabs.currentChanged.connect(self._update_figure_actions)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.addWidget(self.analysis_tabs, 1)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setStyleSheet(TRACKING_STYLE)

    def _update_figure_actions(self) -> None:
        index = self.analysis_tabs.currentIndex()
        threshold_mode = self.group_panel.threshold_mode
        self.figure_tools.setVisible(index in (0, 1))
        self.group_panel.measure.setVisible(index == 1)
        self.group_panel.threshold.setVisible(index == 1 and threshold_mode)
        self.group_panel.threshold.setEnabled(bool(self.group_panel.unit.currentText()))
        self.figure_button.setText("E&xport" if index == 1 and threshold_mode else "E&xport figure")
        if index not in (0, 1):
            return
        menu = self._figure_menus[index]
        if self.figure_button.menu() is not menu:
            self.figure_button.setMenu(menu)
        spatial = bool(self.trajectory_plot.centroids)
        enabled = dict.fromkeys(("trajectory", "heatmap", "spatial", "separate_spatial"), spatial)
        enabled["all_spatial"] = any(record.centroids for record in self.records)
        enabled["y_position_distribution"] = bool(self.body_y_density_plot.density.curves)
        for key, (kind, metric) in self.MOVEMENT_FIGURES.items():
            if kind == "mean":
                enabled[key] = bool(self.movement_plots[metric].means)
            elif kind in ("movement_distribution", "movement_ccdf"):
                enabled[key] = bool(self.movement_densities[metric].density.curves)
        enabled["subject_csv"] = threshold_mode and bool(self.subject_rows)
        enabled["separate"] = all(enabled[key] for key in self._movement_export_keys())
        enabled["comparison"] = bool(self.condition_movement_plot.means and self.movement_density_plot.density.curves
                                     and self.body_y_density_plot.density.curves)
        for metric, label in (("total", "Total"), ("vertical", "Vertical")):
            title = f"{label} steps ≥ threshold" if threshold_mode else f"Mean {label.lower()} movement"
            self._plot_export_actions[f"{metric}_movement"].setText(title + "...")
        self._plot_export_actions["separate"].setText(
            "Save both as separate files..." if threshold_mode else "Save all seven as separate files...")
        for key, action in self._plot_export_actions.items():
            if key == "subject_csv":
                action.setVisible(threshold_mode)
            elif key == "comparison" or key.endswith(("_ccdf", "_distribution")):
                action.setVisible(not threshold_mode)
            action.setEnabled(action.isVisible() and enabled[key])
        self._plot_export_actions["comparison"].setText(f"Combined figure ({self.group_panel.metric.currentText()})...")
        self.figure_button.setEnabled(any(action.isEnabled() and not action.isSeparator() for action in menu.actions()))

    def _movement_export_keys(self):
        if self.group_panel.threshold_mode:
            return ("total_movement", "vertical_movement")
        return self.MOVEMENT_FIGURES.keys()

    def _export_subject_csv(self, stem: str) -> None:
        filename, _ = QFileDialog.getSaveFileName(self, "Export subject percentages", stem + ".csv", "CSV (*.csv)")
        if not filename:
            return
        path = Path(filename)
        if path.suffix.lower() != ".csv":
            path = Path(filename + ".csv")
            if path.exists() and QMessageBox.question(
                self, "Replace CSV?", f"Replace the existing file?\n{path}"
            ) != QMessageBox.StandardButton.Yes:
                return
        panel = self.group_panel
        stream = StringIO(newline="")
        writer = csv.writer(stream)
        headers = [self.subject_table.horizontalHeaderItem(i).text() for i in range(4)]
        writer.writerow([*headers, "Threshold", "Unit", "Test"])
        test = panel.test.currentText() if panel.paired else "Descriptive"
        for row in self.subject_rows:
            writer.writerow([*row, panel.threshold.value(), f"{panel.unit.currentText()}/frame", test])
        data = stream.getvalue().encode("utf-8-sig")
        output = QSaveFile(str(path))
        if not output.open(QIODevice.OpenModeFlag.WriteOnly) or output.write(data) != len(data) or not output.commit():
            QMessageBox.warning(self, "Export failed", output.errorString())

    def _export_figure(self, key: str) -> None:
        if not self._plot_export_actions[key].isEnabled():
            return
        if key == "all_spatial":
            stem = "Spatial"
        elif key in ("trajectory", "heatmap", "spatial", "separate_spatial"):
            record = self._selected_record()
            stem = record.name if key == "separate_spatial" else f"{record.name}_{key}"
        else:
            panel = self.group_panel
            stem = panel.compare.currentText()
            if panel.threshold_mode:
                cutoff = f"{panel.threshold.value():.10g}".replace(".", "p")
                stem += f"_steps_ge_{cutoff}_{panel.unit.currentText().replace('%', 'pct')}"
                if key == "subject_csv":
                    self._export_subject_csv(stem + "_subjects")
                    return
            if key == "comparison":
                stem += f"_{panel.metric.currentText().lower()}_comparison"
            elif key != "separate":
                stem += f"_{key}"
        multiple = key in ("separate", "separate_spatial", "all_spatial")
        output = choose_figure_path(self, re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', stem), prefix=multiple)
        if output is None:
            return
        skipped = []
        if key == "all_spatial":
            files = []
            for index, record in enumerate(self.records, 1):
                if not record.centroids:
                    skipped.append(record.name)
                    continue
                name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', record.name)
                for plot in ("trajectory", "heatmap"):
                    filename = f"{output.stem}_{index:02d}_{name}_{plot}{output.suffix}"
                    files.append((plot, output.with_name(filename), record))
        elif multiple:
            keys = self._movement_export_keys() if key == "separate" else ("trajectory", "heatmap")
            files = [(name, output.with_name(f"{output.stem}_{name}{output.suffix}"), None) for name in keys]
        else:
            files = [(key, output, None)]
        existing = [path.name for _, path, _ in files if multiple and path.exists()]
        if existing:
            preview = "\n".join(existing[:5])
            if len(existing) > 5:
                preview += f"\n… and {len(existing) - 5} more"
            if QMessageBox.question(
                self, "Replace existing figures?", f"Replace {len(existing)} existing file(s)?\n\n{preview}",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
            ) != QMessageBox.StandardButton.Yes:
                return
        progress = None
        if key == "all_spatial":
            progress = QProgressDialog("Preparing figures...", "Cancel", 0, len(files), self)
            progress.setWindowTitle("Export all datasets")
            progress.setWindowModality(Qt.WindowModality.ApplicationModal)
            progress.setMinimumDuration(0)
            progress.show()
        else:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        error = None
        try:
            from ..publication_plots import export_pose_figure
            for i, (name, path, record) in enumerate(files):
                if progress is not None:
                    progress.setLabelText(f"{i + 1} of {len(files)}    {path.name}")
                    progress.setValue(i)
                    if progress.wasCanceled():
                        return
                kind, metric = self.MOVEMENT_FIGURES.get(name, (name, None))
                export_pose_figure(kind, self, path, metric, record=record)
        except Exception as exc:
            error = str(exc)
        finally:
            if progress is not None:
                progress.close()
                progress.deleteLater()
            else:
                QApplication.restoreOverrideCursor()
        if error:
            QMessageBox.warning(self, "Cannot export figure", error)
        elif skipped:
            QMessageBox.warning(self, "Datasets skipped", "No centroids for these datasets:\n\n" + "\n".join(skipped))

    def _refresh_dataset_combo(self) -> None:
        current_data = self.dataset_combo.currentData()
        self.dataset_combo.blockSignals(True)
        self.dataset_combo.clear()
        for index, record in enumerate(self.records):
            self.dataset_combo.addItem(f"{record.name}  [{_display_condition_label(record.condition)}]", index)
        if current_data is not None and 0 <= int(current_data) < len(self.records):
            self.dataset_combo.setCurrentIndex(int(current_data))
        self.dataset_combo.blockSignals(False)

    def _update_selected_plots(self) -> None:
        record = self._selected_record()
        if record is None:
            self.trajectory_plot.set_pose_data([], 1.0, 1.0, "norm")
            self.heatmap_plot.set_pose_data([], 1.0, 1.0, "norm")
            self._update_figure_actions()
            return
        color = self.condition_colors.get(record.condition)
        self.trajectory_plot.set_pose_data(
            record.centroids,
            record.x_upper,
            record.y_upper,
            record.unit,
            condition_color=color,
            legend_label=_short_label(_display_condition_label(record.condition), 18),
        )
        self.heatmap_plot.set_pose_data(
            record.centroids,
            record.x_upper,
            record.y_upper,
            record.unit,
            condition_color=color,
            legend_label=_short_label(_display_condition_label(record.condition), 18),
        )
        self._update_figure_actions()

    def _update_summary(self) -> None:
        if not self.records:
            self.summary_label.setText("No 2D pose datasets loaded.")
            return
        conditions = _condition_order(self.records)
        self.summary_label.setText(f"{len(self.records)} datasets across {len(conditions)} conditions")

    def _selected_record(self) -> PoseDatasetRecord | None:
        index = self.dataset_combo.currentData()
        if index is None:
            return self.records[0] if self.records else None
        index = int(index)
        if 0 <= index < len(self.records):
            return self.records[index]
        return None


class PoseTrajectoryPlot(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.centroids: list[PoseCentroid] = []
        self.x_upper = 1.0
        self.y_upper = 1.0
        self.unit = "norm"
        self.condition_color: QColor | None = None
        self.legend_label = ""
        self.setMinimumSize(420, 360)

    def set_pose_data(
        self,
        centroids: list[PoseCentroid],
        x_upper: float,
        y_upper: float,
        unit: str,
        condition_color: QColor | None = None,
        legend_label: str = "",
    ) -> None:
        self.centroids = list(centroids)
        self.x_upper = max(1e-6, float(x_upper))
        self.y_upper = max(1e-6, float(y_upper))
        self.unit = unit
        self.condition_color = condition_color
        self.legend_label = legend_label
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        _fill_background(painter, self.rect())
        plot = _chart_rect(self.width(), self.height())
        _draw_pose_plot_title(painter, "2D Centroid Trajectory", plot)
        _draw_chart_grid(painter, plot)
        _draw_pose_axes(painter, plot, self.x_upper, self.y_upper, self.unit)
        if not self.centroids:
            _draw_empty(painter, plot, "Select a loaded pose dataset.")
            return
        by_track = _centroids_by_track(self.centroids)
        legend: list[tuple[str, QColor]] = []
        for index, (track, values) in enumerate(sorted(by_track.items())):
            color = self.condition_color or _track_qcolor(track, index)
            if self.condition_color is None:
                legend.append((track, color))
            ordered = sorted(values, key=lambda item: item.frame)
            points = [_pose_chart_point(plot, centroid.x, centroid.y, self.x_upper, self.y_upper) for centroid in ordered]
            painter.setPen(QPen(QColor(color.red(), color.green(), color.blue(), 190), 2.0))
            for previous, current, first, second in zip(ordered, ordered[1:], points, points[1:]):
                if current.frame == previous.frame + 1:
                    painter.drawLine(first, second)
            if points:
                painter.setPen(QPen(QColor(255, 255, 255), 1.2))
                painter.setBrush(color)
                painter.drawEllipse(points[0], 4.5, 4.5)
                painter.drawEllipse(points[-1], 6.0, 6.0)
        if self.condition_color is not None:
            legend = [(self.legend_label or "selected", self.condition_color)]
        _draw_chart_legend_top_right(painter, legend, plot)


class PoseHeatmapPlot(QWidget):
    BINS_X = 32
    BINS_Y = 24

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.centroids: list[PoseCentroid] = []
        self.x_upper = 1.0
        self.y_upper = 1.0
        self.unit = "norm"
        self.condition_color: QColor | None = None
        self.legend_label = ""
        self.setMinimumSize(420, 360)

    def set_pose_data(
        self,
        centroids: list[PoseCentroid],
        x_upper: float,
        y_upper: float,
        unit: str,
        condition_color: QColor | None = None,
        legend_label: str = "",
    ) -> None:
        self.centroids = list(centroids)
        self.x_upper = max(1e-6, float(x_upper))
        self.y_upper = max(1e-6, float(y_upper))
        self.unit = unit
        self.condition_color = condition_color
        self.legend_label = legend_label
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        _fill_background(painter, self.rect())
        plot = _chart_rect(self.width(), self.height())
        _draw_pose_plot_title(painter, "2D Occupancy Heatmap", plot)
        _draw_chart_grid(painter, plot)
        _draw_pose_axes(painter, plot, self.x_upper, self.y_upper, self.unit)
        if not self.centroids:
            _draw_empty(painter, plot, "Select a loaded pose dataset.")
            return

        counts = self.occupancy_counts(self.centroids, self.x_upper, self.y_upper)
        if self.condition_color is not None:
            merged_counts: dict[tuple[int, int], int] = defaultdict(int)
            for track_counts in counts.values():
                for key, count in track_counts.items():
                    merged_counts[key] += count
            counts_to_draw = {self.legend_label or "selected": merged_counts}
            color_for_label = {self.legend_label or "selected": self.condition_color}
        else:
            counts_to_draw = counts
            color_for_label = {track: _track_qcolor(track, index) for index, track in enumerate(sorted(counts))}

        global_max = max((max(track_counts.values()) for track_counts in counts_to_draw.values() if track_counts), default=1)
        for track, track_counts in sorted(counts_to_draw.items()):
            color = color_for_label[track]
            for (x_bin, y_bin), count in track_counts.items():
                t = min(1.0, count / max(1, global_max))
                cell = QRectF(
                    plot.left() + x_bin / self.BINS_X * plot.width(),
                    plot.top() + y_bin / self.BINS_Y * plot.height(),
                    plot.width() / self.BINS_X + 0.5,
                    plot.height() / self.BINS_Y + 0.5,
                )
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(color.red(), color.green(), color.blue(), int(35 + 180 * t)))
                painter.drawRect(cell)
        _draw_chart_legend_top_right(
            painter,
            [(label, color_for_label[label]) for label in sorted(color_for_label)],
            plot,
        )

    @classmethod
    def occupancy_counts(cls, centroids: list[PoseCentroid], x_upper: float, y_upper: float) -> dict[str, dict[tuple[int, int], int]]:
        counts: dict[str, dict[tuple[int, int], int]] = defaultdict(lambda: defaultdict(int))
        for centroid in centroids:
            x_bin = max(0, min(cls.BINS_X - 1, int(max(0.0, min(x_upper, centroid.x)) / x_upper * cls.BINS_X)))
            y_from_bottom = max(0, min(cls.BINS_Y - 1, int(max(0.0, min(y_upper, centroid.y)) / y_upper * cls.BINS_Y)))
            y_bin = cls.BINS_Y - 1 - y_from_bottom
            counts[centroid.track][(x_bin, y_bin)] += 1
        return counts


def _comparison_plot(painter: QPainter, title: str, y_label: str, y_max: float, x_label: str = "",
                     annotation_height: int = 0, x_grid: np.ndarray | None = None) -> QRectF:
    bounds = painter.viewport()
    painter.fillRect(bounds, QColor(TRACKING_COLORS["control"]))
    plot = QRectF(72, 41 + annotation_height, bounds.width() - 99, bounds.height() - 95 - annotation_height)
    painter.setPen(QColor(TRACKING_COLORS["ink"]))
    painter.setFont(QFont(UI_FONT_FAMILY, 10, QFont.Weight.DemiBold))
    painter.drawText(QPointF(12, 23), title)
    painter.setFont(QFont(UI_FONT_FAMILY, 9))
    if x_grid is None:
        _draw_chart_grid(painter, plot)
    else:
        painter.setPen(QPen(QColor(225, 225, 225), 1))
        for pos in x_grid:
            x = plot.left() + plot.width() * pos
            painter.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))
        for index in range(1, 5):
            y = plot.bottom() - plot.height() * index / 5
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
    painter.setPen(QPen(QColor(TRACKING_COLORS["edge"]), 1))
    painter.drawLine(plot.bottomLeft(), plot.bottomRight())
    painter.drawLine(plot.bottomLeft(), plot.topLeft())
    draw_axis_titles(painter, plot, x_label, y_label, x_top_offset=26, y_center_x=14)
    painter.setPen(QColor(TRACKING_COLORS["muted"]))
    painter.setFont(QFont(UI_FONT_FAMILY, 8))
    for index in range(6):
        y = plot.bottom() - plot.height() * index / 5
        text = f"{y_max * index / 5:.3g}"
        painter.drawText(QRectF(25, y - 10, 40, 20), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, text)
    return plot


def _p_value(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


class PoseConditionFeaturePlot(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(380, 214)

    def set_data(self, means: dict[str, list[float]], colors: dict[str, QColor], unit: str,
                 custom: bool, empty_message: str, tests: dict[tuple[str, str], PairedComparison],
                 reference: str, missing_ids: int, anova: RepeatedMeasuresAnova | None, variable: str,
                 *, threshold: float | None, subject_values: dict[str, dict[str, float]]) -> None:
        self.threshold = threshold
        self.subject_values = subject_values
        self.sample = "Subject" if threshold is not None or reference else "Dataset"
        self.title = f"Mean {variable.lower()}"
        if threshold is not None:
            cutoff = f"{threshold:.10g} {unit}/frame" if unit else "threshold"
            self.title = f"{variable.removesuffix(' movement')} ≥ {cutoff}"
        self.means = {name: values for name, values in means.items() if values}
        self.stats = {name: mean_sem(values) for name, values in self.means.items()}
        self.colors = colors
        self.unit = unit
        self.custom = custom
        self.empty_message = empty_message
        self.reference = reference
        self.anova = anova
        self.missing_ids = missing_ids
        self.test_count = sum(test.p is not None for test in tests.values())
        self.comparisons = {
            right if left == reference else left: result
            for (left, right), result in tests.items() if reference in (left, right)
        }
        if anova:
            details = [
                "One-way repeated-measures ANOVA on subject means across all groups.",
                "Included IDs: " + (", ".join(anova.subjects) or "none"),
                "Incomplete IDs: " + (", ".join(anova.excluded) or "none"),
            ]
            if missing_ids:
                details.append(f"{missing_ids} CSVs without an eligible Subject ID excluded.")
            if anova.p is not None:
                details.append(f"Greenhouse-Geisser ε = {anova.epsilon:.4g}, F({anova.df1:.4g}, {anova.df2:.4g}) "
                               f"= {anova.statistic:.5g}, p = {anova.p:.5g}")
            details.append(f"Post hoc: two-sided paired t-tests on the same IDs. Holm correction across {self.test_count} tests.")
            self.setToolTip("\n".join(details))
        elif reference:
            self.setToolTip("Each point is one subject's mean across recordings in this group.\n"
                            "Two-sided paired t-tests use only Subject IDs present in both groups.\n"
                            "Holm correction includes all valid group pairs in this unit.")
        elif threshold is not None:
            self.setToolTip("Each point represents one subject.")
        else:
            self.setToolTip("Each point is one CSV mean across consecutive steps from all tracks, including interpolated points. "
                            "Each CSV has equal weight. Multiple recordings may come from one subject.")
        details = ["Bars show the mean ± SEM. A single observation has no error bar."]
        if threshold is not None:
            details.append("Percent of valid consecutive steps at or above the threshold, averaged across recordings per subject.")
            if missing_ids and not anova:
                details.append(f"{missing_ids} CSVs without an eligible Subject ID excluded.")
        for name, (mean, sem, n) in self.stats.items():
            value = f"{mean:.4g} ± {sem:.4g}" if n > 1 else f"{mean:.4g}"
            details.append(f"{name}    {value}  (n={n})")
        self.setToolTip(self.toolTip() + "\n" + "\n".join(details))
        self.update()

    @staticmethod
    def point_offsets(n: int) -> np.ndarray:
        """Leave the middle of the bar clear for the SEM whisker."""
        if n == 1:
            return np.array([0.0])
        return np.r_[np.linspace(-0.38, -0.19, n // 2), np.linspace(0.38, 0.19, n - n // 2)]

    def _anova_label(self) -> str:
        result = self.anova
        n = len(result.subjects)
        if len(self.means) < 2:
            return "RM ANOVA needs at least two groups"
        if n < 2:
            return "RM ANOVA needs at least two complete subjects"
        if result.p is None:
            return "RM ANOVA unavailable · No residual variation"
        sample = f"{n}/{n + len(result.excluded)} subjects"
        label = (f"RM ANOVA   F({result.df1:.3g}, {result.df2:.3g}) = {result.statistic:.3g}"
                 f"   GG p {_p_value(result.p)}   ·   {sample}")
        if n == 2 or n < len(self.means):
            label += "   ·   Exploratory"
        return label

    def _comparison_label(self, name: str, narrow: bool) -> str:
        if name == self.reference:
            return "Post hoc reference" if self.anova else "Reference"
        if self.reference not in self.means:
            return "No reference data"
        test = self.comparisons[name]
        if test.p is None:
            return "Too few pairs" if test.pairs < 2 else "No variation in differences"

        sep = "\n" if narrow else "    "
        return f"p {_p_value(test.p)}{sep}Holm p {_p_value(test.holm_p)}"

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        peak = max((max(values) for values in self.means.values()), default=0)
        # Include every dataset point, even when it is far above the group mean.
        if peak > 0:
            step = 10 ** np.floor(np.log10(peak / 5))
            y_max = float(np.ceil(peak * 1.22 / (5 * step)) * 5 * step)
        else:
            y_max = 1.0
        narrow = (self.width() - 99) / max(1, len(self.means)) < 172
        extra = (39 if narrow else 23) if self.reference and self.means else 0
        subtitle = 20 if self.reference and self.width() < 820 else 0
        y_label = "Steps (%)" if self.threshold is not None else (f"{self.unit}/frame" if self.unit else "")
        if self.threshold is not None and peak >= 10:
            y_max = min(100, 5 * np.ceil(peak * 1.15 / 5))
        plot = _comparison_plot(painter, self.title, y_label, y_max,
                                annotation_height=extra + subtitle)
        if not self.means:
            _draw_empty(painter, plot, self.empty_message)
            return
        painter.setFont(QFont(UI_FONT_FAMILY, 9))
        legend = "Mean ± SEM" if any(n > 1 for _, _, n in self.stats.values()) else "Mean"
        sample = self.sample
        x = self.width() - 19 - painter.fontMetrics().horizontalAdvance(legend + "       " + sample)
        if self.reference:
            caption = f"Paired t-test   ·   Holm across {self.test_count} tests"
            if self.anova:
                caption = self._anova_label()
            elif self.missing_ids:
                caption += f"   ·   {self.missing_ids} CSVs without ID excluded"
            if self.reference not in self.means:
                caption = "Select a reference group with data"
            rect = QRectF(8, 28, self.width() - 16, 20) if subtitle else QRectF(185, 7, x - 211, 23)
            painter.save()
            if subtitle:
                painter.setFont(QFont(UI_FONT_FAMILY, 8))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter,
                             painter.fontMetrics().elidedText(caption, Qt.TextElideMode.ElideRight, int(rect.width())))
            painter.restore()
        painter.fillRect(QRectF(x - 14, 14, 9, 9), QColor(TRACKING_COLORS["accent"]))
        painter.drawText(QPointF(x, 23), legend)
        x += painter.fontMetrics().horizontalAdvance(legend) + 16
        painter.drawEllipse(QPointF(x + 4, 18), 3.4, 3.4)
        painter.drawText(QPointF(x + 14, 23), sample)
        slot = plot.width() / len(self.means)
        bar = min(112.0, slot * 0.48)
        if slot < 100:
            painter.setFont(QFont(UI_FONT_FAMILY, 8))
        for index, (name, values) in enumerate(self.means.items()):
            color = self.colors[name]
            center = plot.left() + (index + 0.5) * slot
            count = f"n={len(values)}"
            if self.reference:
                painter.setPen(QColor(TRACKING_COLORS["accent"]))
                annotation = self._comparison_label(name, narrow)
                if narrow:
                    annotation = (annotation.replace("Post hoc reference", "Post hoc\nreference")
                                  .replace("No variation in differences", "No variation\nin differences")
                                  .replace("No reference data", "No reference\ndata"))
                painter.drawText(QRectF(center - slot / 2, 30 + subtitle, slot, extra + 2),
                                 Qt.AlignmentFlag.AlignCenter, annotation)
                if not self.anova and name != self.reference:
                    pairs = self.comparisons[name].pairs
                    count += f"  ·  {pairs} pair" + ("" if pairs == 1 else "s")
            mean, sem, n = self.stats[name]
            height = plot.height() * mean / y_max
            painter.setPen(QPen(color, 1.2))
            painter.setBrush(QColor(color.red(), color.green(), color.blue(), 108))
            painter.drawRect(QRectF(center - bar / 2, plot.bottom() - height, bar, height))
            mean_y = plot.bottom() - height
            if n >= 2:
                whisker = plot.height() * sem / y_max
                cap = min(7.0, bar * 0.13)
                painter.setPen(QPen(QColor(TRACKING_COLORS["ink"]), 1.6))
                painter.drawLine(QPointF(center, mean_y - whisker), QPointF(center, mean_y + whisker))
                for y in (mean_y - whisker, mean_y + whisker):
                    painter.drawLine(QPointF(center - cap, y), QPointF(center + cap, y))
            painter.setPen(QPen(QColor(TRACKING_COLORS["ink"]), 1))
            painter.setBrush(QColor(TRACKING_COLORS["control"]))
            for offset, value in zip(self.point_offsets(n), values):
                painter.drawEllipse(QPointF(center + bar * offset, plot.bottom() - plot.height() * value / y_max), 3.3, 3.3)
            text = f"{mean:.2f}%" if self.threshold is not None else f"{mean:.4g}"
            if (slot - bar) / 2 >= painter.fontMetrics().horizontalAdvance(text) + 10:
                painter.drawText(QPointF(center + bar / 2 + 6, mean_y + 4), text)
            elif len(values) == 1 and slot > painter.fontMetrics().horizontalAdvance(text) + 4:
                painter.drawText(QRectF(center - slot / 2, mean_y - 24, slot, 18), Qt.AlignmentFlag.AlignCenter, text)
            label = painter.fontMetrics().elidedText(name, Qt.TextElideMode.ElideRight, max(1, int(slot - 6)))
            painter.drawText(QRectF(center - slot / 2, plot.bottom() + 4, slot, 20), Qt.AlignmentFlag.AlignCenter, label)
            painter.setPen(QColor(TRACKING_COLORS["muted"]))
            painter.drawText(QRectF(center - slot / 2, plot.bottom() + 23, slot, 18), Qt.AlignmentFlag.AlignCenter, count)


class PoseDensityPlot(QWidget):
    def __init__(self, title: str, variable: str) -> None:
        super().__init__()
        self.title = title
        self.variable = variable
        self.show_ccdf = False
        self.threshold = None
        self.setMinimumSize(330, 202)

    def set_data(self, samples: dict[str, list[np.ndarray]], colors: dict[str, QColor], unit: str,
                 upper: float | None = None, *, subject_ids: dict[str, list[str]] | None = None) -> None:
        self.colors = colors
        self.unit = unit
        self.density = pose_densities(samples, upper, subject_ids=subject_ids)
        self.linear_limit = None
        self.x_label = f"{self.variable} ({unit})"
        self.setToolTip("")
        if self.density.curves:
            grid = self.density.grid
            peak = max(curve.max() for curve in self.density.curves.values())
            step = 10 ** np.floor(np.log10(peak / 5))
            self.y_max = np.ceil(peak * 1.05 / (5 * step)) * 5 * step
            details = []
            if subject_ids is not None:
                details.append("Equal weight per subject and per recording within each subject.")
                missing = sum(not sid for group in subject_ids.values() for sid in group)
                if missing:
                    details.append(f"Excluded {missing} datasets without a unique Subject ID.")
            else:
                details.append("No eligible Subject IDs. Observations are pooled.")
            if self.density.ccdf:
                details.append("CCDF uses observed steps at or above each threshold.")
            details.append(f"Gaussian PDF · bandwidth {self.density.bandwidth:.3g} {unit}")
            # Expand the near-zero part of long-tailed movement without changing the PDF.
            limit = 10 ** np.ceil(np.log10(self.density.bandwidth))
            if upper is None and grid[-1] > 30 * limit:
                self.linear_limit = limit
                self.x_label += " · symlog"
                details.append(f"Linear from 0 to {limit:g}, then logarithmic. Density uses the original units.")
                self.ticks = np.r_[0, limit * 10 ** np.arange(np.log10(grid[-1] / limit))]
            else:
                self.ticks = np.linspace(0, grid[-1], 6)
            self.x_positions = self._display_x(grid)
            self.tick_positions = self._display_x(self.ticks)
            for name, n in self.density.counts.items():
                count = self.density.subject_counts.get(name)
                subjects = f"{count} subject{'s' if count != 1 else ''} · " if count else ""
                details.append(f"{name}    {subjects}{n:,} observations")
            self.setToolTip("\n".join(details))
        self.update()

    def _display_x(self, values: np.ndarray) -> np.ndarray:
        if self.linear_limit is None:
            return values / self.density.grid[-1]
        # One decade of display width for the linear segment, matching the exported axis.
        ratio = values / self.linear_limit
        return (np.minimum(ratio, 1) + np.log10(np.maximum(ratio, 1))) / (
            1 + np.log10(self.density.grid[-1] / self.linear_limit)
        )

    def ccdf_points(self, name: str, resolution: int = 3600) -> tuple[np.ndarray, np.ndarray]:
        # Preserve both ends of each display column, including jumps at zero and ties.
        x, percent = self.density.ccdf[name]
        boundary = np.diff(np.floor(self._display_x(x) * resolution)) > 0
        keep = np.r_[True, boundary] | np.r_[boundary, True]
        return x[keep], percent[keep]

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        y_label = "Steps ≥ threshold (%)" if self.show_ccdf else "Probability density"
        if not self.density.curves:
            plot = _comparison_plot(painter, self.title, y_label, 100 if self.show_ccdf else 1, self.variable)
            _draw_empty(painter, plot, "No data")
            return
        y_max = 100 if self.show_ccdf else self.y_max
        title = f"{self.variable} · Subject-weighted" if self.density.subject_counts else self.title
        plot = _comparison_plot(painter, title, y_label, y_max,
                                self.x_label, x_grid=self.tick_positions)
        for pos, tick in zip(self.tick_positions, self.ticks):
            x = plot.left() + plot.width() * pos
            painter.drawText(QRectF(x - 25, plot.bottom() + 4, 50, 18), Qt.AlignmentFlag.AlignCenter, f"{tick:.3g}")
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setClipRect(plot)
        if not self.show_ccdf:
            spaced = np.r_[True, np.diff(np.floor(self.x_positions * plot.width() * 2)) > 0]
        for name, values in self.density.curves.items():
            if self.show_ccdf:
                x, values = self.ccdf_points(name, int(plot.width() * 2))
                positions = self._display_x(x)
            else:
                # Keep local extrema even when many tail samples share one display pixel.
                turns = np.r_[False, np.diff(np.sign(np.diff(values))) != 0, True]
                keep = spaced | turns
                positions, values = self.x_positions[keep], values[keep]
            xs = plot.left() + plot.width() * positions
            ys = plot.bottom() - plot.height() * values / y_max
            path = QPainterPath(QPointF(xs[0], ys[0]))
            for previous, x, y in zip(xs, xs[1:], ys[1:]):
                if self.show_ccdf:
                    path.lineTo(previous, y)
                path.lineTo(x, y)
            painter.setPen(QPen(self.colors[name], 2.2))
            painter.drawPath(path)
        if self.threshold is not None and self.threshold <= self.density.grid[-1]:
            pos = self._display_x(np.array([self.threshold]))[0]
            x = plot.left() + plot.width() * pos
            painter.setPen(QPen(QColor(TRACKING_COLORS["ink"]), 1.2, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))


def _normalize_centroids_to_roi(centroids: list[PoseCentroid], roi_points: list[dict[str, float]]) -> list[PoseCentroid]:
    roi = normalize_roi_points(roi_points)
    if not centroids or len(roi) != 4:
        return list(centroids)
    source = np.array([[point["x"], point["y"]] for point in roi], dtype=np.float32)
    target = np.array(
        [
            [0.0, ROI_UPPER],
            [0.0, 0.0],
            [ROI_UPPER, 0.0],
            [ROI_UPPER, ROI_UPPER],
        ],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(source, target)
    # Batch the same 3x3 matrix-vector products, keeping the original boundary test.
    points = np.array([(point.x, point.y, 1.0) for point in centroids], dtype=np.float64)
    mapped = (transform @ points[:, :, None])[:, :, 0]
    valid = np.abs(mapped[:, 2]) >= 1e-9
    xy = np.divide(mapped[:, :2], mapped[:, 2:], where=valid[:, None], out=np.zeros_like(mapped[:, :2]))
    valid &= np.isfinite(xy).all(axis=1)
    np.clip(xy, 0.0, ROI_UPPER, out=xy)
    normalized: list[PoseCentroid] = []
    for index in np.flatnonzero(valid):
        centroid = centroids[index]
        if cv2.pointPolygonTest(source, (float(centroid.x), float(centroid.y)), False) < 0:
            continue
        normalized.append(
            replace(
                centroid,
                x=float(xy[index, 0]),
                y=float(xy[index, 1]),
                source=f"{centroid.source}_roi" if centroid.source else "roi",
            )
        )
    return normalized


def _flip_centroid_y(centroids: list[PoseCentroid], y_upper: float) -> list[PoseCentroid]:
    upper = max(1e-6, float(y_upper))
    return [
        replace(
            centroid,
            y=max(0.0, min(upper, upper - float(centroid.y))),
            source=f"{centroid.source}_bottom_origin" if centroid.source else "bottom_origin",
        )
        for centroid in centroids
        if np.isfinite(float(centroid.y))
    ]


def _draw_pose_label(painter: QPainter, text: str, x: float, y: float, *, align_left: bool = False) -> None:
    metrics = painter.fontMetrics()
    width = metrics.horizontalAdvance(text)
    viewport = painter.viewport()
    if x + 8 + width > viewport.width() or (align_left and x >= width + 8):
        x -= width + 8
    else:
        x += 8
    baseline = y + (metrics.ascent() - metrics.descent()) / 2
    baseline = max(metrics.ascent() + 2, min(baseline, viewport.height() - metrics.descent() - 2))
    path = QPainterPath()
    path.addText(QPointF(max(2, x), baseline), painter.font(), text)
    painter.strokePath(path, QPen(QColor(10, 14, 16, 210), 2.5))
    painter.fillPath(path, QColor("white"))


def _score_ok(point: PoseKeypoint, threshold: float) -> bool:
    return point.score is None or float(point.score) >= float(threshold)


def _centroids_by_track(centroids: list[PoseCentroid]) -> dict[str, list[PoseCentroid]]:
    by_track: dict[str, list[PoseCentroid]] = defaultdict(list)
    for centroid in centroids:
        by_track[centroid.track].append(centroid)
    return by_track


def _pose_chart_point(plot: QRectF, x_value: float, y_value: float, x_upper: float, y_upper: float) -> QPointF:
    x = plot.left() + max(0.0, min(x_upper, float(x_value))) / max(1e-6, x_upper) * plot.width()
    y = plot.bottom() - max(0.0, min(y_upper, float(y_value))) / max(1e-6, y_upper) * plot.height()
    return QPointF(x, y)


def _draw_pose_axes(painter: QPainter, plot: QRectF, x_upper: float, y_upper: float, unit: str) -> None:
    painter.setPen(QPen(QColor(65, 65, 65), 1.5))
    painter.drawRect(plot)
    draw_axis_titles(painter, plot, f"x ({unit})", f"y ({unit})")
    painter.setFont(QFont(UI_FONT_FAMILY, 8))
    painter.setPen(QPen(QColor(90, 90, 90), 1.0))
    for index in range(6):
        ratio = index / 5.0
        x = plot.left() + plot.width() * ratio
        y = plot.top() + plot.height() * ratio
        y_ratio_from_bottom = 1.0 - ratio
        painter.drawLine(QPointF(x, plot.bottom()), QPointF(x, plot.bottom() + 4.0))
        painter.drawText(QPointF(x - 12.0, plot.bottom() + 20.0), _format_position_tick(x_upper * ratio, ratio, unit))
        painter.drawLine(QPointF(plot.left() - 4.0, y), QPointF(plot.left(), y))
        painter.drawText(QPointF(plot.left() - 52.0, y + 4.0), _format_position_tick(y_upper * y_ratio_from_bottom, y_ratio_from_bottom, unit))


def _format_position_tick(value: float, ratio: float, unit: str) -> str:
    if unit == "norm":
        return f"{ratio:.1f}"
    return f"{value:.0f}"


def _draw_pose_plot_title(painter: QPainter, title: str, plot: QRectF) -> None:
    font = QFont(UI_FONT_FAMILY, 13)
    font.setBold(True)
    painter.setFont(font)
    painter.setPen(QColor(25, 25, 25))
    painter.drawText(
        QRectF(plot.left(), plot.top() - 56.0, plot.width(), 32.0),
        Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
        title,
    )


def _video_dimensions(path: Path | None) -> tuple[int | None, int | None]:
    if path is None:
        return None, None
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        return None, None
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    if width <= 0 or height <= 0:
        return None, None
    return width, height


def _infer_condition(path: Path) -> str:
    stem = path.stem
    for suffix in ["_ladder", "_silynder", "_cylinder"]:
        if stem.lower().endswith(suffix):
            return stem[: -len(suffix)] or stem
    return stem


def _condition_order(records: list[PoseDatasetRecord]) -> list[str]:
    ordered: list[str] = []
    for record in records:
        if record.condition not in ordered:
            ordered.append(record.condition)
    return ordered


def _display_condition_label(condition: str) -> str:
    text = str(condition).strip()
    if not text:
        return "Unknown"
    tokens = text.lower().replace("ldopa", "l_dopa").replace("-", "_").replace(" ", "_").split("_")
    labels: list[str] = []
    skip_next = False
    for index, token in enumerate(tokens):
        if not token or skip_next:
            skip_next = False
            continue
        next_token = tokens[index + 1] if index + 1 < len(tokens) else ""
        if token == "l" and next_token == "dopa":
            labels.append("L-Dopa")
            skip_next = True
        elif token == "post":
            labels.append("Post")
        elif token == "pre":
            labels.append("Pre")
        elif token.endswith("h") and token[:-1].isdigit():
            labels.extend([token[:-1], "h"])
        elif token == "dopa":
            labels.append("Dopa")
        else:
            labels.append(token.capitalize())
    return " ".join(labels) if labels else text


def _short_label(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: max(1, limit - 1)] + "."


def _track_qcolor(track: str, index: int) -> QColor:
    palette = [
        QColor(32, 172, 92),
        QColor(229, 57, 53),
        QColor(41, 98, 255),
        QColor(251, 140, 0),
        QColor(126, 87, 194),
        QColor(0, 137, 123),
    ]
    return palette[index % len(palette)]


def _condition_qcolor(condition: str, index: int) -> QColor:
    palette = [
        QColor(41, 98, 255),
        QColor(229, 57, 53),
        QColor(32, 172, 92),
        QColor(251, 140, 0),
        QColor(126, 87, 194),
        QColor(0, 137, 123),
        QColor(164, 90, 43),
        QColor(190, 57, 133),
    ]
    if index < len(palette):
        return palette[index]
    return QColor.fromHsv((index * 137) % 360, 154, 148)


def _condition_color_map(records: list[PoseDatasetRecord]) -> dict[str, QColor]:
    return {
        condition: _condition_qcolor(condition, index)
        for index, condition in enumerate(_condition_order(records))
    }
