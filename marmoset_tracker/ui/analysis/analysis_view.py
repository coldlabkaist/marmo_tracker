from __future__ import annotations

from collections import defaultdict
from itertools import combinations
import math
from pathlib import Path
import re
import time

import cv2
import numpy as np
from PyQt6.QtCore import QLineF, QPointF, QRectF, QSignalBlocker, Qt, QTimer
from PyQt6.QtGui import QActionGroup, QColor, QFont, QPainter, QPen, QPixmap, QPolygonF
from PyQt6.QtWidgets import QApplication, QComboBox, QFileDialog, QHBoxLayout, QLabel, QMenu, QMessageBox, QProgressBar, QProgressDialog, QPushButton, QSizePolicy, QSplitter, QTabWidget, QVBoxLayout, QWidget

from ...analysis_project import AnalysisProject
from ...project_settings import DEFAULT_CAGE_SIZE_MM
from ...track_analysis import TrackSample, is_track_boundary, movement_steps
from ..widgets.movement_control import MovementRadiusControl
from .project_analysis import _read_track_samples
from .axis_labels import draw_axis_titles
from ..tracking_style import TRACKING_COLORS, TRACKING_STYLE, UI_FONT_FAMILY


LABEL_COLORS = {
    "red": QColor(226, 54, 44),
    "green": QColor(30, 176, 86),
    "yellow": QColor("#bf9200"),
    "blue": QColor(41, 87, 204),
}


def choose_figure_path(parent: QWidget, stem: str, *, prefix: bool = False) -> Path | None:
    title = "Export figures – choose a filename prefix and format" if prefix else "Export figure"
    path, selected = QFileDialog.getSaveFileName(
        parent, title, stem, "PNG image (*.png);;SVG vector (*.svg);;PDF vector (*.pdf)",
        options=QFileDialog.Option.DontConfirmOverwrite if prefix else QFileDialog.Option(0),
    )
    if not path:
        return None
    output = Path(path)
    if not output.suffix:
        extension = ".svg" if "*.svg" in selected else ".pdf" if "*.pdf" in selected else ".png"
        output = output.with_suffix(extension)
        if not prefix and output.exists() and QMessageBox.question(
            parent, "Replace existing figure?", f"'{output.name}' already exists. Replace it?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
        ) != QMessageBox.StandardButton.Yes:
            return None
    if output.suffix.lower() not in {".png", ".svg", ".pdf"}:
        QMessageBox.warning(parent, "Cannot export figure", "Choose a PNG, SVG, or PDF file.")
        return None
    return output


def _filename_part(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', name).strip(' ._')


def _figure_suffix(key: str, labels: tuple[str, ...] | None, radius: float) -> str:
    if key in {"movement", "movement_sem"} and radius:
        return f"{key}_jitter_{radius:g}mm"
    if key == "inter_distance":
        return f"{key}_{_filename_part('-'.join(labels))}"
    return key


def _batch_figures(samples: list[TrackSample], selected: str | None):
    frames = defaultdict(set)
    for sample in samples:
        frames[sample.label].add(sample.frame)
    if selected is None or selected in frames:
        labels = (selected,) if selected else None
        for key in ("trajectory", "heatmap", "height_histogram"):
            yield key, labels
        if any((selected is None or s.label == selected) and s.frame - 1 in frames[s.label]
               and not is_track_boundary(s.status) for s in samples):
            yield "movement", labels
            yield "movement_sem", labels
    # Distance uses all co-observed pairs independently of the single-label filter.
    for a, b in combinations(_ordered_label_names(list(frames)), 2):
        if not frames[a].isdisjoint(frames[b]):
            yield "inter_distance", (a, b)


class AnalysisTab(QWidget):
    PREVIEW_RENDER_INTERVAL_MS = 1000
    PREVIEW_TARGET_FRAMES = 4000

    def __init__(self, build_callback, export_callback, cancel_callback, parent=None) -> None:
        super().__init__(parent)
        self.setStyleSheet(TRACKING_STYLE)
        self.pair_combo = QComboBox()
        self.pair_combo.addItem("No project open", None)
        self.pair_combo.setEnabled(False)
        self.pair_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.pair_combo.setMinimumContentsLength(18)
        pair_label = QLabel("Project &pair")
        pair_label.setBuddy(self.pair_combo)
        self.build_button = QPushButton("&Build Track Data")
        self.build_button.clicked.connect(build_callback)
        self.cancel_button = QPushButton("Cancel Build")
        self.cancel_button.clicked.connect(cancel_callback)
        self.cancel_button.setVisible(False)
        self.summary_label = QLabel("No track data built.")
        self.summary_label.setWordWrap(True)
        self.summary_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._preview_samples: list[TrackSample] = []
        self._preview_labels: set[str] = set()
        self._preview_latest: dict[str, TrackSample] = {}
        self._preview_point_count = 0
        self._preview_stride = 1
        self._preview_started_at = 0.0
        self._preview_start_frame = 0
        self._preview_cage_size_mm: dict[str, float] = {}
        self._preview_frame_index = 0
        self._preview_frame_count = 1
        self._preview_dirty = False
        self._preview_timer = QTimer(self)
        self._preview_timer.setInterval(self.PREVIEW_RENDER_INTERVAL_MS)
        self._preview_timer.timeout.connect(self._flush_preview_render)

        self.trajectory_plot = TrajectoryPlot()
        self.height_histogram_plot = HeightHistogramPlot()
        self.heatmap_plot = HeatmapPlot()
        self.movement_plot = MovementPlot()
        self.movement_sem_plot = MovementSemBarPlot()
        self.inter_distance_plot = InterDistancePlot()
        self._export_samples: list[TrackSample] = []
        self._export_cage_size_mm: dict[str, float] = {}
        self._export_dataset_name = ""
        self._export_project: AnalysisProject | None = None
        self._is_building = False
        self._is_exporting = False
        self._export_generation = 0
        self.export_button = QPushButton("E&xport")
        export_menu = QMenu(self.export_button)
        self.export_button.setMenu(export_menu)
        self.track_csv_action = export_menu.addAction("Track CSV...", export_callback)
        export_menu.addSeparator()
        self.figure_label_menu = export_menu.addMenu("Figure labels")
        self.figure_labels = QActionGroup(self)
        self.figure_labels.triggered.connect(self._update_plot_export_controls)
        self._plot_export_actions = {}
        for key, title in (("trajectory", "Trajectory"), ("heatmap", "Occupancy heatmap"),
                           ("height_histogram", "Height distribution"), ("movement", "Movement per frame"),
                           ("movement_sem", "Mean movement and SEM"), ("inter_distance", "Inter-subject distance")):
            action = export_menu.addAction(title + "...")
            action.triggered.connect(lambda _checked=False, plot_key=key: self._export_plot(plot_key))
            self._plot_export_actions[key] = action
        export_menu.addSeparator()
        for key, title in (("separate", "All figures for this pair..."), ("all_pairs", "All figures for project...")):
            action = export_menu.addAction(title)
            action.triggered.connect(lambda _checked=False, key=key: self._export_batch(key))
            self._plot_export_actions[key] = action
        self._plot_export_actions["all_pairs"].setToolTip("Uses saved track CSVs, including results from earlier settings.")
        self._refresh_export_labels()
        self._update_plot_export_controls()
        self.inter_distance_plot.pair_combo.currentIndexChanged.connect(self._update_plot_export_controls)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setMaximumWidth(180)
        self.progress_bar.setVisible(False)

        toolbar = QHBoxLayout()
        toolbar.addWidget(pair_label)
        toolbar.addWidget(self.pair_combo, 1)
        toolbar.addWidget(self.build_button)
        toolbar.addWidget(self.cancel_button)
        toolbar.addWidget(self.progress_bar)
        toolbar.addWidget(self.export_button)

        spatial = QSplitter(Qt.Orientation.Horizontal)
        spatial.setChildrenCollapsible(False)
        spatial.addWidget(self.trajectory_plot)
        spatial.addWidget(self.heatmap_plot)
        spatial.setSizes([480, 740])

        feature_left = QWidget()
        feature_left_layout = QVBoxLayout(feature_left)
        feature_left_layout.setContentsMargins(0, 0, 0, 0)
        feature_left_layout.addWidget(self.movement_plot, 1)
        feature_left_layout.addWidget(self.movement_sem_plot, 1)

        feature_splitter = QSplitter(Qt.Orientation.Horizontal)
        feature_splitter.setChildrenCollapsible(False)
        feature_splitter.addWidget(feature_left)
        feature_splitter.addWidget(self.inter_distance_plot)
        feature_splitter.setSizes([680, 680])

        feature_page = QWidget()
        feature_layout = QVBoxLayout(feature_page)
        feature_layout.setContentsMargins(0, 0, 0, 0)
        self.feature_preview_note = QLabel("Feature graphs are unavailable during sampled preview. They use all frames when tracking completes.")
        self.feature_preview_note.setWordWrap(True)
        self.feature_preview_note.hide()
        feature_layout.addWidget(self.feature_preview_note)
        feature_layout.addWidget(feature_splitter, 1)
        movement_note = QLabel("Movement uses consecutive frames and excludes manual restarts. SEM describes steps within each track.")
        movement_note.setWordWrap(True)
        movement_controls = QHBoxLayout()
        movement_controls.addWidget(movement_note, 1)
        movement_controls.addWidget(QLabel("Jitter radius"))
        self.movement_radius = MovementRadiusControl()
        movement_controls.addWidget(self.movement_radius)
        feature_layout.addLayout(movement_controls)

        self.analysis_tabs = QTabWidget()
        self.analysis_tabs.setObjectName("analysisViews")
        self.analysis_tabs.addTab(spatial, "Spatial views")
        self.analysis_tabs.addTab(self.height_histogram_plot, "Height distribution")
        self.movement_tab_index = self.analysis_tabs.addTab(feature_page, "Movement and distance")
        self._pending_movement_samples = None
        self.analysis_tabs.currentChanged.connect(self._refresh_movement_plots)
        self.movement_radius.valueChanged.connect(self._movement_radius_changed)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(4)
        layout.addLayout(toolbar)
        layout.addWidget(self.summary_label)
        layout.addWidget(self.analysis_tabs, 1)
        note = QLabel("Coordinates may include estimates and interpolation. See the status column in the track CSV.")
        note.setWordWrap(True)
        note.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        note.setObjectName("analysisNote")
        movement_note.setObjectName("analysisNote")
        layout.addWidget(note)

    def set_loaded(self, loaded: bool) -> None:
        self.build_button.setEnabled(loaded and not self._is_building)

    def clear(self) -> None:
        self._export_generation += 1
        self._is_building = False
        self._export_samples = []
        self._export_cage_size_mm = {}
        self._export_dataset_name = ""
        self._refresh_export_labels()
        self._update_plot_export_controls()
        self._preview_timer.stop()
        self._preview_samples = []
        self._preview_labels = set()
        self._preview_latest = {}
        self._preview_point_count = 0
        self._preview_stride = 1
        self._preview_started_at = 0.0
        self._preview_start_frame = 0
        self._preview_cage_size_mm = {}
        self._preview_frame_index = 0
        self._preview_frame_count = 1
        self._preview_dirty = False
        self.feature_preview_note.hide()
        self.build_button.show()
        self.cancel_button.hide()
        self.progress_bar.setVisible(False)
        self.progress_bar.setValue(0)
        self.summary_label.setText("No track data built.")
        self.trajectory_plot.set_track_data([], {})
        self.height_histogram_plot.set_track_data([], {})
        self.heatmap_plot.set_track_data([], {})
        self._set_movement_samples([])
        self.inter_distance_plot.set_track_data([], {})

    def begin_build(self, frame_count: int, start_frame: int = 0) -> None:
        self._export_generation += 1
        self._is_building = True
        self._export_samples = []
        self._export_cage_size_mm = {}
        self._refresh_export_labels()
        self._update_plot_export_controls()
        self.build_button.hide()
        self.build_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.cancel_button.setVisible(True)
        frame_count = max(1, int(frame_count))
        start_frame = max(0, min(int(start_frame), frame_count - 1))
        self._preview_samples = []
        self._preview_labels = set()
        self._preview_latest = {}
        self._preview_point_count = 0
        self._preview_stride = max(1, math.ceil(frame_count / self.PREVIEW_TARGET_FRAMES))
        self._preview_started_at = time.monotonic()
        self._preview_start_frame = start_frame
        self.feature_preview_note.setVisible(self._preview_stride > 1)
        self.inter_distance_plot.set_track_data([], {})
        if self._preview_stride > 1:
            self._set_movement_samples([])
        self._preview_cage_size_mm = {}
        self._preview_frame_index = start_frame
        self._preview_frame_count = frame_count
        self._preview_dirty = False
        self.progress_bar.setRange(0, frame_count)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(start_frame)
        self.progress_bar.setFormat("%v / %m frames")
        self.summary_label.setText(f"Building track data... {start_frame} / {frame_count} frames")
        self._preview_timer.start()

    def update_build_progress(
        self,
        frame_index: int,
        frame_count: int,
        sample_delta: list[TrackSample] | None,
        cage_size_mm: dict[str, float],
    ) -> None:
        frame_count = max(1, int(frame_count))
        frame_index = max(0, min(int(frame_index), frame_count))
        self._preview_frame_index = frame_index
        self._preview_frame_count = frame_count
        if self.progress_bar.maximum() != frame_count:
            self.progress_bar.setRange(0, frame_count)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(frame_index)
        elapsed = max(0, int(time.monotonic() - self._preview_started_at))
        timing = f", elapsed {elapsed // 60}m {elapsed % 60:02d}s"
        if frame_index > self._preview_start_frame and elapsed >= 3:
            remaining = max(0, int(elapsed * (frame_count - frame_index) / (frame_index - self._preview_start_frame)))
            timing += f", remaining ~{remaining // 60}m {remaining % 60:02d}s"
        if sample_delta:
            self._preview_point_count += len(sample_delta)
            for sample in sample_delta:
                self._preview_labels.add(sample.label)
                self._preview_latest[sample.label] = sample
                if sample.frame % self._preview_stride == 0 or is_track_boundary(sample.status):
                    self._preview_samples.append(sample)
            self._preview_cage_size_mm = dict(cage_size_mm)
            self._preview_dirty = True
            labels = ", ".join(sorted(self._preview_labels)) or "none"
            sampling = f", trajectory preview shows sampled points every {self._preview_stride} frames" if self._preview_stride > 1 else ""
            self.summary_label.setText(
                f"Building track data... {frame_index} / {frame_count} frames, "
                f"collected {self._preview_point_count} points, labels: {labels}{sampling}{timing}"
            )
        else:
            sampling = f", trajectory preview shows sampled points every {self._preview_stride} frames" if self._preview_stride > 1 else ""
            self.summary_label.setText(f"Building track data... {frame_index} / {frame_count} frames, collected {self._preview_point_count} points{sampling}{timing}")

    def end_build(self, loaded: bool = True) -> None:
        self._is_building = False
        self._update_plot_export_controls()
        self._preview_timer.stop()
        self.cancel_button.setVisible(False)
        self.build_button.show()
        self._preview_dirty = False
        self.progress_bar.setVisible(False)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setFormat("%p%")
        self.progress_bar.setValue(0)
        self.build_button.setEnabled(loaded)

    def set_track_data(self, samples: list[TrackSample], cage_size_mm: dict[str, float]) -> None:
        self.end_build(True)
        self._export_generation += 1
        self._export_samples = list(samples)
        self._export_cage_size_mm = dict(cage_size_mm)
        self._refresh_export_labels()
        self.feature_preview_note.hide()
        self._preview_samples = []
        self._preview_labels = set()
        self._preview_latest = {}
        self._preview_point_count = 0
        self._preview_cage_size_mm = {}
        frames = len({sample.frame for sample in samples})
        labels = ", ".join(_ordered_labels(samples)) or "none"
        interpolated = sum(1 for sample in samples if sample.interpolated)
        calibration = " · TOP floor/ceiling calibration" if any("stereo_top_floor_ceiling" in p.status for p in samples) else ""
        self.summary_label.setText(f"{len(samples):,} points · {frames:,} frames · Labels: {labels} · {interpolated:,} interpolated{calibration}")
        self.trajectory_plot.set_track_data(samples, cage_size_mm)
        self.height_histogram_plot.set_track_data(samples, cage_size_mm)
        self.heatmap_plot.set_track_data(samples, cage_size_mm)
        self._set_movement_samples(self._export_samples)
        self.inter_distance_plot.set_track_data(samples, cage_size_mm)
        self._update_plot_export_controls()

    def set_export_dataset_name(self, name: str) -> None:
        """Set the selected project's name for suggested figure filenames."""
        self._export_dataset_name = str(name or "")

    def set_export_project(self, project: AnalysisProject | None) -> None:
        self._export_project = project
        self._export_generation += 1
        self._update_plot_export_controls()

    def _set_movement_samples(self, samples: list[TrackSample]) -> None:
        self._pending_movement_samples = samples
        self._refresh_movement_plots()

    def _movement_radius_changed(self):
        self._export_generation += 1
        if self._is_building:
            if self._preview_stride == 1:
                self._preview_dirty = True
                self._flush_preview_render()
        else:
            self._set_movement_samples(self._export_samples)

    def _refresh_movement_plots(self) -> None:
        samples = self._pending_movement_samples
        if samples is None or (samples and self.analysis_tabs.currentIndex() != self.movement_tab_index):
            return
        self.movement_plot.set_track_data(samples, {}, self.movement_radius.value())
        self.movement_sem_plot.set_series(self.movement_plot.series)
        self._pending_movement_samples = None

    def _refresh_export_labels(self) -> None:
        current = self.figure_labels.checkedAction()
        selected = current.data() if current else None
        self.figure_label_menu.clear()
        labels = _ordered_labels(self._export_samples)
        if selected not in labels:
            selected = None
        for label in [None, *labels]:
            action = self.figure_label_menu.addAction(label or "All labels")
            action.setData(label)
            action.setCheckable(True)
            self.figure_labels.addAction(action)
            action.setChecked(label == selected)

    def _update_plot_export_controls(self) -> None:
        idle = not self._is_building and not self._is_exporting
        available = idle and bool(self._export_samples)
        project_available = idle and self._export_project is not None
        self.export_button.setEnabled(available or project_available)
        self.track_csv_action.setEnabled(available)
        self.figure_label_menu.setEnabled(available)
        selected = self.figure_labels.checkedAction().data()
        self.figure_label_menu.setTitle(f"Figure labels: {selected or 'All labels'}")
        for key, action in self._plot_export_actions.items():
            enabled = available and (key != "inter_distance" or bool(self.inter_distance_plot.values))
            action.setEnabled(project_available if key == "all_pairs" else enabled)
        self._plot_export_actions["inter_distance"].setToolTip("Uses the pair selected in Movement and distance.")

    def _export_plot(self, plot_key: str) -> None:
        action = self._plot_export_actions.get(plot_key)
        if action is None or not action.isEnabled() or self._is_building or self._is_exporting:
            return
        generation = self._export_generation
        selected = self.figure_labels.checkedAction().data()
        labels = (selected,) if selected is not None else None
        if plot_key == "inter_distance":
            labels = self.inter_distance_plot.pair_combo.currentData()
        safe_name = _filename_part(self._export_dataset_name)
        suffix = _figure_suffix(plot_key, labels, self.movement_radius.value())
        stem = f"{safe_name}_{suffix}" if safe_name else suffix
        output = choose_figure_path(self, stem)
        if output is None:
            return
        if generation != self._export_generation or self._is_building:
            QMessageBox.warning(self, "Cannot export figure", "The selected data changed. Choose the plot again.")
            return
        view = self.heatmap_plot if plot_key == "heatmap" else self.trajectory_plot
        samples = list(self._export_samples)
        cage_size_mm = dict(self._export_cage_size_mm)
        azimuth, elevation = view._azimuth, view._elevation
        old_summary = self.summary_label.text()
        window = self.window()
        was_enabled = window.isEnabled()
        error = None
        self._is_exporting = True
        self._update_plot_export_controls()
        self.summary_label.setText("Exporting figure... Please wait.")
        window.setEnabled(False)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            QApplication.processEvents()
            if generation != self._export_generation or self._is_building:
                raise RuntimeError("The selected data changed. Choose the plot again.")
            from ..publication_plots import export_publication_plot
            export_publication_plot(plot_key, samples, cage_size_mm, output,
                                    labels=labels, azimuth=azimuth, elevation=elevation,
                                    radius_mm=self.movement_radius.value())
        except Exception as exc:
            error = str(exc)
        finally:
            QApplication.restoreOverrideCursor()
            window.setEnabled(was_enabled)
            self._is_exporting = False
            self._update_plot_export_controls()
            if generation == self._export_generation:
                self.summary_label.setText(old_summary)
        if error:
            QMessageBox.warning(self, "Cannot export figure", error)

    def _export_batch(self, key: str) -> None:
        if not self._plot_export_actions[key].isEnabled() or self._is_exporting or self._is_building:
            return
        generation = self._export_generation
        project = self._export_project if key == "all_pairs" else None
        name = project.name if project else self._export_dataset_name
        output = choose_figure_path(self, _filename_part(name) or "Figures", prefix=True)
        if output is None:
            return
        self._is_exporting = True
        self._update_plot_export_controls()
        progress = QProgressDialog("Checking track data...", "Cancel", 0, 0, self)
        progress.setWindowTitle("Export 3D figures")
        progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        progress.setMinimumDuration(0)
        progress.setMinimumWidth(420)
        progress.show()
        issues = []
        try:
            self._write_batch(project, output, progress, generation, issues)
        except Exception as exc:
            issues.append(str(exc))
        finally:
            progress.close()
            progress.setParent(None)
            progress.deleteLater()
            self._is_exporting = False
            self._update_plot_export_controls()
        if issues:
            QMessageBox.warning(self, "Some figures were skipped", "\n".join(issues))

    def _write_batch(self, project: AnalysisProject | None, output: Path, progress: QProgressDialog,
                     generation: int, issues: list[str]) -> None:
        from ..publication_plots import export_publication_plot

        def canceled() -> bool:
            QApplication.processEvents()
            if generation != self._export_generation or self._is_building:
                raise RuntimeError("The track data changed. Export stopped.")
            return progress.wasCanceled()

        selected = self.figure_labels.checkedAction().data()
        radius = self.movement_radius.value()
        batches = []
        paths = set()
        # Plan exact filenames before asking about replacement. Keep only one CSV in memory.
        for index, pair in enumerate(project.pairs if project else [None], 1):
            prefix = output.stem
            path = None
            cage = self._export_cage_size_mm
            samples = self._export_samples
            if pair is not None:
                progress.setLabelText(f"Checking pair {index} of {len(project.pairs)}    {pair.name}")
                if canceled():
                    return
                try:
                    if not project.has_csv(pair):
                        raise ValueError("No saved track CSV")
                    path = project.csv_file(pair)
                    samples = _read_track_samples(path)
                    if not samples:
                        raise ValueError("No coordinates")
                    settings = (pair.result_settings or {}).get("settings") or {}
                    cage = dict(settings.get("cage_size_mm") or DEFAULT_CAGE_SIZE_MM)
                except Exception as exc:
                    issues.append(f"{pair.name}: {exc}")
                    continue
                prefix += f"_{index:02d}_{_filename_part(pair.name) or 'pair'}"
            files = []
            for kind, labels in _batch_figures(samples, selected):
                stem = f"{prefix}_{_figure_suffix(kind, labels, radius)}"
                destination = output.with_name(stem + output.suffix)
                number = 1
                while destination in paths:
                    number += 1
                    destination = output.with_name(f"{stem}_{number}{output.suffix}")
                paths.add(destination)
                files.append((kind, labels, destination))
            if not any(kind == "trajectory" for kind, _, _ in files):
                issues.append(f"{pair.name if pair else prefix}: no data for {selected}")
            elif not any(kind == "movement" for kind, _, _ in files):
                issues.append(f"{pair.name if pair else prefix}: no consecutive steps for movement")
            if files:
                batches.append((path, cage, files))
        if canceled() or not paths:
            return
        existing = {path for path in paths if path.exists()}
        if existing:
            preview = "\n".join(sorted(p.name for p in existing)[:5])
            if len(existing) > 5:
                preview += f"\n… and {len(existing) - 5} more"
            if QMessageBox.question(
                self, "Replace existing figures?", f"Replace {len(existing)} existing file(s)?\n\n{preview}",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
            ) != QMessageBox.StandardButton.Yes:
                return

        progress.setRange(0, len(paths))
        completed = 0
        for path, cage, files in batches:
            if canceled():
                return
            try:
                samples = _read_track_samples(path) if path else self._export_samples
            except Exception as exc:
                issues.append(f"{path.name}: {exc}")
                completed += len(files)
                continue
            for kind, labels, destination in files:
                if progress.wasCanceled():
                    return
                progress.setLabelText(f"{completed + 1} of {len(paths)}    {destination.name}")
                progress.setValue(completed)
                if canceled():
                    return
                view = self.heatmap_plot if kind == "heatmap" else self.trajectory_plot
                try:
                    if destination not in existing and destination.exists():
                        raise FileExistsError("File appeared during export")
                    export_publication_plot(kind, samples, cage, destination, labels=labels,
                                            azimuth=view._azimuth, elevation=view._elevation, radius_mm=radius)
                except Exception as exc:
                    issues.append(f"{destination.name}: {exc}")
                completed += 1

    def _flush_preview_render(self) -> None:
        if not self._preview_dirty:
            return
        self._preview_dirty = False
        samples = list(self._preview_samples)
        samples.extend(sample for sample in self._preview_latest.values()
                       if sample.frame % self._preview_stride != 0 and not is_track_boundary(sample.status))
        cage_size_mm = dict(self._preview_cage_size_mm)
        self.trajectory_plot.set_track_data(samples, cage_size_mm)
        self.height_histogram_plot.set_track_data(samples, cage_size_mm)
        self.heatmap_plot.set_track_data(samples, cage_size_mm)
        if self._preview_stride == 1:
            self._set_movement_samples(samples)
            self.inter_distance_plot.set_track_data(samples, cage_size_mm)


class InteractiveSceneWidget(QWidget):
    DEFAULT_AZIMUTH = 25.0
    DEFAULT_ELEVATION = 23.0

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._azimuth = self.DEFAULT_AZIMUTH
        self._elevation = self.DEFAULT_ELEVATION
        self._last_drag_pos: QPointF | None = None
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    def _scene(self, width: int, height: int, cage_size_mm: dict[str, float], plot_rect: QRectF | None = None) -> "Scene3D":
        if plot_rect is None:
            plot_rect = QRectF(40, 64, max(1, width - 80), max(1, height - 100))
        return Scene3D(
            width,
            height,
            cage_size_mm,
            plot_rect=plot_rect,
            azimuth=self._azimuth,
            elevation=self._elevation,
        )

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._last_drag_pos = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._last_drag_pos is not None and event.buttons() & Qt.MouseButton.LeftButton:
            current = event.position()
            delta = current - self._last_drag_pos
            self._last_drag_pos = current
            self._azimuth = (self._azimuth + delta.x() * 0.45) % 360.0
            self._elevation = _clamp(self._elevation - delta.y() * 0.28, 8.0, 72.0)
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._last_drag_pos = None
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._azimuth = self.DEFAULT_AZIMUTH
            self._elevation = self.DEFAULT_ELEVATION
            self.update()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class TrajectoryPlot(InteractiveSceneWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.tracks: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.cage_size_mm: dict[str, float] = {}
        self.setMinimumSize(300, 260)

    def set_track_data(self, samples: list[TrackSample], cage_size_mm: dict[str, float]) -> None:
        self.cage_size_mm = dict(cage_size_mm)
        groups = defaultdict(list)
        for sample in samples:
            groups[sample.label].append(sample)
        limits = [max(1.0, float(cage_size_mm.get(axis, default)))
                  for axis, default in (("x", 816.0), ("y", 700.0), ("z", 1736.0))]
        self.tracks = {}
        for label in _ordered_label_names(list(groups)):
            ordered = sorted(groups[label], key=lambda s: s.frame)
            xyz = np.array([(s.x, s.y, s.z) for s in ordered], dtype=float)
            starts = [0] + [i for i, (previous, current) in enumerate(zip(ordered, ordered[1:]), 1)
                            if not _connected_track_step(previous, current)]
            self.tracks[label] = (np.clip(xyz, 0, limits), np.array(starts))
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        _fill_background(painter, self.rect())
        _draw_plot_title(painter, "3D trajectory")
        scene = self._scene(self.width(), self.height(), self.cage_size_mm)
        scene.draw_cage(painter)
        if not self.tracks:
            _draw_empty(painter, scene.bounds, "Build track data to draw 3D trajectories.")
            return

        legend_items: list[tuple[str, QColor]] = []
        for label, (xyz, starts) in self.tracks.items():
            color = LABEL_COLORS.get(label, QColor(90, 90, 90))
            legend_items.append((label, color))
            pixels = scene.project_track(xyz)
            painter.setPen(QPen(QColor(color.red(), color.green(), color.blue(), 190), 2.0))
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, self._last_drag_pos is None)
            _draw_screen_runs(painter, pixels, starts)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            _draw_endpoints(painter, [QPointF(*pixels[0]), QPointF(*pixels[-1])], color)
        _draw_subject_key(painter, legend_items, self.width())


class HeightHistogramPlot(QWidget):
    BINS_Z = 28

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.histograms = {}
        self.cage_size_mm: dict[str, float] = {}
        self.setMinimumSize(480, 250)

    def set_track_data(self, samples: list[TrackSample], cage_size_mm: dict[str, float]) -> None:
        self.cage_size_mm = dict(cage_size_mm)
        cage_z = max(1.0, float(cage_size_mm.get("z", 1736.0)))
        self.histograms = {}
        for label in _ordered_labels(samples):
            heights = np.array([s.z for s in samples if s.label == label])
            indices = np.minimum((np.clip(heights, 0, cage_z) / cage_z * self.BINS_Z).astype(int), self.BINS_Z - 1)
            self.histograms[label] = np.bincount(indices, minlength=self.BINS_Z) / len(heights) * 100.
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        _fill_background(painter, self.rect())
        plot = _chart_rect(self.width(), self.height(), compact=True)
        if not self.histograms:
            _draw_chart_axes(painter, plot, "Z height (mm)", "% frames")
            _draw_chart_ticks(painter, plot, 0.0, float(self.cage_size_mm.get("z", 1736.0)), 100.0)
            _draw_empty(painter, plot, "Build track data to draw height histogram.")
            return

        cage_z = max(1.0, float(self.cage_size_mm.get("z", 1736.0)))
        labels = list(self.histograms)
        max_percent = max(1., max(values.max() for values in self.histograms.values()))

        _draw_chart_grid(painter, plot)
        bin_w = plot.width() / self.BINS_Z
        label_count = max(1, len(labels))
        bar_w = bin_w / label_count * 0.82
        for label_index, label in enumerate(labels):
            color = LABEL_COLORS.get(label, QColor(90, 90, 90))
            fill = QColor(color.red(), color.green(), color.blue(), 150)
            painter.setPen(QPen(color, 1.0))
            painter.setBrush(fill)
            for bin_index, percent in enumerate(self.histograms[label]):
                bar_h = plot.height() * percent / max_percent
                x = plot.left() + bin_index * bin_w + label_index * (bin_w / label_count) + (bin_w / label_count - bar_w) / 2.0
                painter.drawRect(QRectF(x, plot.bottom() - bar_h, bar_w, bar_h))

        _draw_chart_axes(painter, plot, "Z height (mm)", "% frames")
        _draw_chart_ticks(painter, plot, 0.0, cage_z, max_percent, y_suffix="%")
        _draw_chart_legend_top_right(
            painter,
            [(label, LABEL_COLORS.get(label, QColor(90, 90, 90))) for label in labels],
            plot,
        )


class HeatmapPlot(InteractiveSceneWidget):
    BINS_X = 10
    BINS_Y = 10
    BINS_Z = 14

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.cage_size_mm: dict[str, float] = {}
        self.label_counts = {}
        self.density_styles = {}
        self.global_max = 1
        self.setMinimumSize(380, 260)

    def set_track_data(self, samples: list[TrackSample], cage_size_mm: dict[str, float]) -> None:
        self.cage_size_mm = dict(cage_size_mm)
        self.label_counts = self._occupancy_counts(samples)
        frequencies = {count for counts in self.label_counts.values() for count in counts.values()}
        self.global_max = max(frequencies, default=1)
        self.density_styles = {}
        for count in frequencies:
            t = count / self.global_max
            color = _density_color(t)
            halo = QColor(color.red(), color.green(), color.blue(), max(22, color.alpha() // 4))
            outline = QPen(QColor(color.red(), color.green(), color.blue(), 225), 1.0)
            self.density_styles[count] = (2.0 + 9.0 * t, color, halo, outline)
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        _fill_background(painter, self.rect())
        _draw_plot_title(painter, "Occupancy heatmap")
        if not self.label_counts:
            scene = self._scene(self.width(), self.height(), self.cage_size_mm)
            scene.draw_cage(painter)
            _draw_empty(painter, scene.bounds, "Build track data to draw 3D heatmap.")
            return
        self._draw_label_panels(painter)

    def _draw_label_panels(self, painter: QPainter) -> None:
        label_counts = self.label_counts
        labels = _ordered_label_names(list(label_counts))
        panel_rects = _heatmap_panel_rects(self.width(), self.height(), len(labels))

        for index, label in enumerate(labels):
            rect = panel_rects[index]
            scene = self._scene(self.width(), self.height(), self.cage_size_mm, rect)
            scene.draw_cage(painter, show_axis_labels=index == 0)
            painter.setPen(QColor(TRACKING_COLORS["ink"]))
            metrics = painter.fontMetrics()
            name = metrics.elidedText(label, Qt.TextElideMode.ElideRight, int(rect.width()))
            painter.drawText(QRectF(rect.left(), rect.top() - 41, rect.width(), 20),
                             Qt.AlignmentFlag.AlignCenter, name)
            self._draw_label_occupancy(painter, scene, label_counts[label])
        _draw_density_colorbar(painter, self.width(), self.global_max)

    def _occupancy_counts(self, samples: list[TrackSample]) -> dict[str, dict[tuple[int, int, int], int]]:
        cage_x = max(1.0, float(self.cage_size_mm.get("x", 816.0)))
        cage_y = max(1.0, float(self.cage_size_mm.get("y", 700.0)))
        cage_z = max(1.0, float(self.cage_size_mm.get("z", 1736.0)))
        counts = {}
        shape = np.array((self.BINS_X, self.BINS_Y, self.BINS_Z))
        limits = np.array((cage_x, cage_y, cage_z))
        for label in _ordered_labels(samples):
            xyz = np.array([(s.x, s.y, s.z) for s in samples if s.label == label])
            bins = np.minimum((np.clip(xyz, 0, limits) / limits * shape).astype(int), shape - 1)
            flat = np.ravel_multi_index(bins.T, shape)
            grid = np.bincount(flat, minlength=int(shape.prod())).reshape(shape)
            # Keep the existing Y, Z, X drawing order when cells overlap.
            cells = sorted(zip(*grid.nonzero()), key=lambda cell: (cell[1], cell[2], cell[0]))
            counts[label] = {tuple(map(int, cell)): int(grid[cell]) for cell in cells}
        return counts

    def _draw_label_occupancy(
        self,
        painter: QPainter,
        scene: "Scene3D",
        counts: dict[tuple[int, int, int], int],
    ) -> None:
        for (x_bin, y_bin, z_bin), count in counts.items():
            x = (x_bin + 0.5) / self.BINS_X * scene.cage_x
            y = (y_bin + 0.5) / self.BINS_Y * scene.cage_y
            z = (z_bin + 0.5) / self.BINS_Z * scene.cage_z
            point = scene.project(x, y, z)
            radius, color, halo, outline = self.density_styles[count]
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(halo)
            painter.drawEllipse(point, radius * 1.8, radius * 1.8)
            painter.setPen(outline)
            painter.setBrush(color)
            painter.drawEllipse(point, radius, radius)


class _TimeSeriesPlot(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._chart_image = QPixmap()

    def _invalidate_chart(self) -> None:
        self._chart_image = QPixmap()
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        ratio = self.devicePixelRatioF()
        size = self.size() * ratio
        if self._chart_image.size() != size or self._chart_image.devicePixelRatioF() != ratio:
            self._chart_image = QPixmap(size)
            self._chart_image.setDevicePixelRatio(ratio)
            painter = QPainter(self._chart_image)
            painter.setFont(self.font())
            self._paint_chart(painter)
            painter.end()
        QPainter(self).drawPixmap(0, 0, self._chart_image)


class MovementPlot(_TimeSeriesPlot):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.series = {}
        self.bounds = (0., 1., 1.)
        self.setMinimumSize(360, 200)

    def set_track_data(self, samples: list[TrackSample], cage_size_mm: dict[str, float], radius_mm: float = 0.0) -> None:
        self.series = _movement_series_by_label(samples, radius_mm)
        if self.series:
            self.bounds = _series_bounds(self.series)
        self._invalidate_chart()

    def _paint_chart(self, painter: QPainter) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        _fill_background(painter, self.rect())
        plot = _chart_rect(self.width(), self.height(), compact=True)
        _draw_plot_title(painter, "3D movement per frame")
        _draw_chart_grid(painter, plot)
        series = self.series
        if not series:
            _draw_chart_axes(painter, plot, "frame", "movement (mm/frame)")
            _draw_chart_ticks(painter, plot, 0.0, 1.0, 1.0)
            _draw_empty(painter, plot, "Build track data to draw movement.")
            return
        x_min, x_max, y_max = self.bounds
        legend_items: list[tuple[str, QColor]] = []
        for index, (label, values) in enumerate(sorted(series.items())):
            color = LABEL_COLORS.get(label, QColor(90, 90, 90))
            _draw_line_series(painter, plot, values, x_min, x_max, y_max, color)
            legend_items.append((label, color))
        _draw_chart_axes(painter, plot, "frame", "movement (mm/frame)")
        _draw_chart_ticks(painter, plot, x_min, x_max, y_max)
        _draw_chart_legend_top_right(painter, legend_items, plot)


class MovementSemBarPlot(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.stats = {}
        self.setMinimumSize(360, 200)

    def set_series(self, series: dict[str, list[tuple[float, float]]]) -> None:
        self.stats = {label: _mean_sem([value for _frame, value in values]) for label, values in series.items()}
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        _fill_background(painter, self.rect())
        plot = _chart_rect(self.width(), self.height(), compact=True)
        _draw_plot_title(painter, "Mean movement by label")
        _draw_chart_grid(painter, plot)
        stats = self.stats
        if not stats:
            _draw_chart_axes(painter, plot, "label", "movement (mm/frame)")
            _draw_chart_ticks(painter, plot, 0.0, 1.0, 1.0)
            _draw_empty(painter, plot, "Build track data to draw mean movement.")
            return

        labels = _ordered_label_names(list(stats))
        y_max = max(1.0, max(mean + sem for mean, sem, _count in stats.values()) * 1.25)
        _draw_chart_axes(painter, plot, "label", "movement (mm/frame)")
        _draw_y_ticks_only(painter, plot, y_max)
        slot_w = plot.width() / max(1, len(labels))
        bar_w = min(96.0, slot_w * 0.36)
        for index, label in enumerate(labels):
            mean, sem, count = stats[label]
            color = LABEL_COLORS.get(label, QColor(90, 90, 90))
            center_x = plot.left() + index * slot_w + slot_w * 0.5
            mean_y = _value_to_chart_y(plot, mean, y_max)
            sem_top_y = _value_to_chart_y(plot, mean + sem, y_max)
            sem_bottom_y = _value_to_chart_y(plot, max(0.0, mean - sem), y_max)
            bar_rect = QRectF(center_x - bar_w * 0.5, mean_y, bar_w, plot.bottom() - mean_y)

            painter.setPen(QPen(color, 1.4))
            painter.setBrush(QColor(color.red(), color.green(), color.blue(), 145))
            painter.drawRect(bar_rect)
            painter.setPen(QPen(QColor(45, 45, 45), 1.6))
            painter.drawLine(QPointF(center_x, sem_top_y), QPointF(center_x, sem_bottom_y))
            cap_w = bar_w * 0.55
            painter.drawLine(QPointF(center_x - cap_w * 0.5, sem_top_y), QPointF(center_x + cap_w * 0.5, sem_top_y))
            painter.drawLine(QPointF(center_x - cap_w * 0.5, sem_bottom_y), QPointF(center_x + cap_w * 0.5, sem_bottom_y))
            painter.setPen(QColor(45, 45, 45))
            painter.drawText(QPointF(center_x - 18.0, plot.bottom() + 22.0), label)
            painter.drawText(QPointF(center_x - 30.0, sem_top_y - 8.0), f"{mean:.1f} +/- {sem:.1f}")
            painter.drawText(QPointF(center_x - 16.0, plot.bottom() + 40.0), f"n={count}")


class InterDistancePlot(_TimeSeriesPlot):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.samples: list[TrackSample] = []
        self.values: list[tuple[float, float]] = []
        self.break_frames: set[int] = set()
        self.pair_combo = QComboBox()
        self.pair_combo.setAccessibleName("Animal pair")
        self.pair_combo.setPlaceholderText("No pair available")
        self.pair_combo.setEnabled(False)
        self.pair_combo.currentIndexChanged.connect(self._update_series)
        header = QHBoxLayout(self)
        header.setContentsMargins(8, 4, 12, 0)
        header.addWidget(self.pair_combo, alignment=Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight)
        self.setMinimumSize(360, 240)

    def set_track_data(self, samples: list[TrackSample], cage_size_mm: dict[str, float]) -> None:
        self.samples = list(samples)
        pairs = list(combinations(_ordered_labels(samples), 2))
        if pairs != [self.pair_combo.itemData(i) for i in range(self.pair_combo.count())]:
            previous = self.pair_combo.currentData()
            with QSignalBlocker(self.pair_combo):
                self.pair_combo.clear()
                for pair in pairs:
                    self.pair_combo.addItem("–".join(pair).capitalize(), pair)
                if pairs:
                    self.pair_combo.setCurrentIndex(pairs.index(previous) if previous in pairs else 0)
            self.pair_combo.setEnabled(len(pairs) > 1)
        self._update_series()

    def _update_series(self) -> None:
        pair = self.pair_combo.currentData()
        self.values = _pair_distance_series(self.samples, pair) if pair else []
        if self.values:
            self.bounds = self.values[0][0], self.values[-1][0], _robust_max([v for _, v in self.values])
        self.break_frames = {s.frame for s in self.samples if pair and s.label in pair and is_track_boundary(s.status)}
        self._invalidate_chart()

    def _paint_chart(self, painter: QPainter) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        _fill_background(painter, self.rect())
        plot = _chart_rect(self.width(), self.height(), compact=True)
        _draw_plot_title(painter, "Pairwise distance")
        _draw_chart_grid(painter, plot)
        values = self.values
        pair = self.pair_combo.currentData()
        if not values:
            _draw_chart_axes(painter, plot, "frame", "distance (mm)")
            _draw_chart_ticks(painter, plot, 0.0, 1.0, 1.0)
            message = f"No shared frames for {pair[0]} and {pair[1]}." if pair else "Two tracked animals are needed."
            _draw_empty(painter, plot, message)
            return
        x_min, x_max, y_max = self.bounds
        _draw_line_series(painter, plot, values, x_min, x_max, y_max, QColor(126, 87, 194), pen_width=2.0, break_frames=self.break_frames)
        _draw_chart_axes(painter, plot, "frame", "distance (mm)")
        _draw_chart_ticks(painter, plot, x_min, x_max, y_max)
        _draw_chart_legend_top_right(painter, [("–".join(pair), QColor(126, 87, 194))], plot)


def _pair_distance_series(samples: list[TrackSample], pair: tuple[str, str]) -> list[tuple[float, float]]:
    first, second = pair
    left = {s.frame: s for s in samples if s.label == first}
    right = {s.frame: s for s in samples if s.label == second}
    return [(frame, _distance_3d(left[frame], right[frame])) for frame in sorted(left.keys() & right.keys())]


class Scene3D:
    def __init__(
        self,
        width: int,
        height: int,
        cage_size_mm: dict[str, float],
        plot_rect: QRectF | None = None,
        azimuth: float = 25.0,
        elevation: float = 23.0,
    ) -> None:
        self.width = max(1.0, float(width))
        self.height = max(1.0, float(height))
        self.plot_rect = plot_rect
        self.cage_x = max(1.0, float(cage_size_mm.get("x", 816.0)))
        self.cage_y = max(1.0, float(cage_size_mm.get("y", 700.0)))
        self.cage_z = max(1.0, float(cage_size_mm.get("z", 1736.0)))
        self.azimuth = float(azimuth)
        self.elevation = _clamp(float(elevation), 8.0, 72.0)
        self.x_unit, self.y_unit, self.z_unit = self._projection_units()
        self.scale, self.offset, self.bounds = self._fit()

    def _projection_units(self) -> tuple[QPointF, QPointF, QPointF]:
        azimuth = math.radians(self.azimuth)
        elevation = math.radians(self.elevation)
        sin_az = math.sin(azimuth)
        cos_az = math.cos(azimuth)
        sin_el = math.sin(elevation)
        cos_el = math.cos(elevation)
        return (
            QPointF(cos_az, sin_az * sin_el),
            QPointF(-sin_az, cos_az * sin_el),
            QPointF(0.0, -cos_el),
        )

    def project(self, x: float, y: float, z: float) -> QPointF:
        x = _clamp(float(x), 0.0, self.cage_x)
        y = _clamp(float(y), 0.0, self.cage_y)
        z = _clamp(float(z), 0.0, self.cage_z)
        raw = self._raw_project(x, y, z)
        return QPointF(self.offset.x() + raw.x() * self.scale, self.offset.y() + raw.y() * self.scale)

    def project_track(self, xyz: np.ndarray) -> np.ndarray:
        axes = np.array([(u.x(), u.y()) for u in (self.x_unit, self.y_unit, self.z_unit)])
        return np.einsum("ij,jk->ik", xyz, axes * self.scale) + (self.offset.x(), self.offset.y())

    def draw_cage(self, painter: QPainter, show_axis_labels: bool = True) -> None:
        corners = {
            (x, y, z): self.project(x * self.cage_x, y * self.cage_y, z * self.cage_z)
            for x in (0.0, 1.0)
            for y in (0.0, 1.0)
            for z in (0.0, 1.0)
        }
        floor = QPolygonF([corners[(0, 0, 0)], corners[(1, 0, 0)], corners[(1, 1, 0)], corners[(0, 1, 0)]])
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(255, 255, 255, 210))
        painter.drawPolygon(floor)
        self._draw_grid(painter)
        self._draw_edges(painter, corners)
        self._draw_axes(painter, corners, show_labels=show_axis_labels)

    def _fit(self) -> tuple[float, QPointF, QRectF]:
        raw_corners = [
            self._raw_project(x * self.cage_x, y * self.cage_y, z * self.cage_z)
            for x in (0.0, 1.0)
            for y in (0.0, 1.0)
            for z in (0.0, 1.0)
        ]
        min_x = min(point.x() for point in raw_corners)
        max_x = max(point.x() for point in raw_corners)
        min_y = min(point.y() for point in raw_corners)
        max_y = max(point.y() for point in raw_corners)
        raw_w = max(1.0, max_x - min_x)
        raw_h = max(1.0, max_y - min_y)
        if self.plot_rect is None:
            left_margin = 52.0
            right_margin = 44.0
            top_margin = 46.0
            bottom_margin = 62.0
            bounds = QRectF(left_margin, top_margin, max(1.0, self.width - left_margin - right_margin), max(1.0, self.height - top_margin - bottom_margin))
        else:
            bounds = QRectF(self.plot_rect)
        draw_w = max(1.0, bounds.width())
        draw_h = max(1.0, bounds.height())
        scale = min(draw_w / raw_w, draw_h / raw_h)
        offset = QPointF(
            bounds.left() + (draw_w - raw_w * scale) / 2.0 - min_x * scale,
            bounds.top() + (draw_h - raw_h * scale) / 2.0 - min_y * scale,
        )
        return scale, offset, bounds

    def _raw_project(self, x: float, y: float, z: float) -> QPointF:
        return QPointF(
            self.x_unit.x() * x + self.y_unit.x() * y + self.z_unit.x() * z,
            self.x_unit.y() * x + self.y_unit.y() * y + self.z_unit.y() * z,
        )

    def _draw_grid(self, painter: QPainter) -> None:
        painter.setPen(QPen(QColor(222, 222, 222), 1.0))
        for i in range(1, 5):
            x = self.cage_x * i / 5
            y = self.cage_y * i / 5
            z = self.cage_z * i / 5
            painter.drawLine(self.project(x, 0, 0), self.project(x, self.cage_y, 0))
            painter.drawLine(self.project(0, y, 0), self.project(self.cage_x, y, 0))
            painter.drawLine(self.project(0, 0, z), self.project(self.cage_x, 0, z))
            painter.drawLine(self.project(self.cage_x, 0, z), self.project(self.cage_x, self.cage_y, z))

    def _draw_edges(self, painter: QPainter, corners: dict[tuple[float, float, float], QPointF]) -> None:
        edges = [
            ((0, 0, 0), (1, 0, 0)),
            ((1, 0, 0), (1, 1, 0)),
            ((1, 1, 0), (0, 1, 0)),
            ((0, 1, 0), (0, 0, 0)),
            ((0, 0, 1), (1, 0, 1)),
            ((1, 0, 1), (1, 1, 1)),
            ((1, 1, 1), (0, 1, 1)),
            ((0, 1, 1), (0, 0, 1)),
            ((0, 0, 0), (0, 0, 1)),
            ((1, 0, 0), (1, 0, 1)),
            ((1, 1, 0), (1, 1, 1)),
            ((0, 1, 0), (0, 1, 1)),
        ]
        painter.setPen(QPen(QColor(150, 150, 150), 1.0))
        for a, b in edges:
            painter.drawLine(corners[a], corners[b])
        painter.setPen(QPen(QColor(TRACKING_COLORS["cage_floor"]), 1.4))
        for a, b in edges[:4]:
            painter.drawLine(corners[a], corners[b])

    def _draw_axes(self, painter: QPainter, corners: dict[tuple[float, float, float], QPointF], show_labels: bool = True) -> None:
        origin = corners[(0, 0, 0)]
        x_end = corners[(1, 0, 0)]
        y_end = corners[(0, 1, 0)]
        z_end = corners[(0, 0, 1)]
        painter.setPen(QPen(QColor(TRACKING_COLORS["cage_axis"]), 1.6))
        painter.drawLine(origin, x_end)
        painter.drawLine(origin, y_end)
        painter.drawLine(origin, z_end)
        if not show_labels:
            return
        painter.setPen(QColor(TRACKING_COLORS["ink"]))
        metrics = painter.fontMetrics()
        for end, text, dy in ((x_end, f"X {self.cage_x:.0f} mm", 16),
                              (y_end, f"Y {self.cage_y:.0f} mm", 16),
                              (z_end, f"Z {self.cage_z:.0f} mm", -8)):
            width = metrics.horizontalAdvance(text)
            x = end.x() + 5 if end.x() >= origin.x() else end.x() - width - 5
            x = _clamp(x, max(4.0, self.bounds.left() - 28), min(self.width - 4.0, self.bounds.right() + 28) - width)
            painter.drawText(QPointF(x, end.y() + dy), text)


def _fill_background(painter: QPainter, rect) -> None:
    painter.fillRect(rect, QColor(250, 250, 250))


def _draw_plot_title(painter: QPainter, title: str) -> None:
    painter.save()
    painter.setFont(QFont(UI_FONT_FAMILY, 10, QFont.Weight.DemiBold))
    painter.setPen(QColor(TRACKING_COLORS["ink"]))
    painter.drawText(QPointF(12, 24), title)
    painter.restore()


def _draw_empty(painter: QPainter, bounds: QRectF, text: str) -> None:
    painter.setPen(QColor(120, 120, 120))
    painter.drawText(bounds, Qt.AlignmentFlag.AlignCenter, text)


def _draw_endpoints(painter: QPainter, points: list[QPointF], color: QColor) -> None:
    if not points:
        return
    painter.setPen(QPen(QColor(255, 255, 255), 1.5))
    painter.setBrush(color)
    for point in [points[0], points[-1]]:
        painter.drawEllipse(point, 5.5, 5.5)


def _draw_subject_key(painter: QPainter, items: list[tuple[str, QColor]], width: int) -> None:
    metrics = painter.fontMetrics()
    right = width - 12
    max_text_width = max(1, (right - 116) // max(1, len(items)) - 20)
    for label, color in reversed(items):
        name = metrics.elidedText(label, Qt.TextElideMode.ElideRight, max_text_width)
        left = right - metrics.horizontalAdvance(name)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawEllipse(QPointF(left - 7, 20), 3.5, 3.5)
        painter.setPen(QColor(TRACKING_COLORS["ink"]))
        painter.drawText(QPointF(left, 24), name)
        right = left - 24


def _chart_rect(width: int, height: int, *, compact: bool = False) -> QRectF:
    left = 100.0
    top, right, bottom = (40.0, 36.0, 78.0) if compact else (74.0, 54.0, 92.0)
    return QRectF(left, top, max(1.0, width - left - right), max(1.0, height - top - bottom))


def _draw_chart_title(painter: QPainter, title: str, plot: QRectF) -> None:
    font = QFont()
    font.setPointSize(10)
    font.setBold(True)
    painter.setFont(font)
    painter.setPen(QColor(45, 45, 45))
    painter.drawText(QPointF(plot.left(), plot.top() - 42), title)


def _draw_chart_grid(painter: QPainter, plot: QRectF) -> None:
    painter.fillRect(plot, QColor(255, 255, 255))
    painter.setPen(QPen(QColor(225, 225, 225), 1.0))
    for index in range(1, 5):
        x = plot.left() + plot.width() * index / 5.0
        y = plot.top() + plot.height() * index / 5.0
        painter.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))
        painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))


def _draw_chart_axes(painter: QPainter, plot: QRectF, x_label: str, y_label: str) -> None:
    painter.setPen(QPen(QColor(65, 65, 65), 1.5))
    painter.drawLine(QPointF(plot.left(), plot.bottom()), QPointF(plot.right(), plot.bottom()))
    painter.drawLine(QPointF(plot.left(), plot.bottom()), QPointF(plot.left(), plot.top()))
    draw_axis_titles(painter, plot, x_label, y_label)


def _draw_chart_legend_top_right(painter: QPainter, items: list[tuple[str, QColor]], plot: QRectF) -> None:
    if not items:
        return
    row_h = 18.0
    labels = [str(label) for label, _color in items]
    metrics = painter.fontMetrics()
    max_label_w = max((metrics.horizontalAdvance(label) for label in labels), default=58)
    max_box_w = max(92.0, plot.width() - 16.0)
    box_w = min(max_box_w, max(92.0, max_label_w + 36.0))
    text_w = max(28, int(box_w - 34.0))
    box_h = row_h * len(items) + 10.0
    x = plot.right() - box_w - 8.0
    y = plot.top() + 8.0
    painter.setPen(QPen(QColor(215, 215, 215), 1.0))
    painter.setBrush(QColor(255, 255, 255, 220))
    painter.drawRoundedRect(QRectF(x, y, box_w, box_h), 3.0, 3.0)
    for index, (label, color) in enumerate(items):
        row_y = y + 15.0 + index * row_h
        painter.setBrush(color)
        painter.setPen(QPen(color, 1.0))
        painter.drawEllipse(QPointF(x + 12.0, row_y - 4.0), 4.0, 4.0)
        painter.setPen(QColor(45, 45, 45))
        painter.drawText(QPointF(x + 24.0, row_y), metrics.elidedText(str(label), Qt.TextElideMode.ElideRight, text_w))


def _draw_chart_ticks(
    painter: QPainter,
    plot: QRectF,
    x_min: float,
    x_max: float,
    y_max: float,
    y_suffix: str = "",
) -> None:
    painter.setFont(QFont(UI_FONT_FAMILY, 8))
    painter.setPen(QPen(QColor(90, 90, 90), 1.0))
    for index in range(6):
        ratio = index / 5.0
        x = plot.left() + plot.width() * ratio
        x_value = x_min + (x_max - x_min) * ratio
        painter.drawLine(QPointF(x, plot.bottom()), QPointF(x, plot.bottom() + 4.0))
        text = f"{x_value:.0f}"
        painter.drawText(QPointF(x - 12.0, plot.bottom() + 20.0), text)
    for index in range(6):
        ratio = index / 5.0
        y = plot.bottom() - plot.height() * ratio
        y_value = y_max * ratio
        painter.drawLine(QPointF(plot.left() - 4.0, y), QPointF(plot.left(), y))
        text = f"{y_value:.1f}{y_suffix}" if y_value and y_max < 10 else f"{y_value:.0f}{y_suffix}"
        painter.drawText(QPointF(plot.left() - 58.0, y + 4.0), text)


def _draw_y_ticks_only(painter: QPainter, plot: QRectF, y_max: float) -> None:
    painter.setFont(QFont(UI_FONT_FAMILY, 8))
    painter.setPen(QPen(QColor(90, 90, 90), 1.0))
    for index in range(6):
        ratio = index / 5.0
        y = plot.bottom() - plot.height() * ratio
        y_value = y_max * ratio
        painter.drawLine(QPointF(plot.left() - 4.0, y), QPointF(plot.left(), y))
        text = f"{y_value:.1f}" if y_max < 10 else f"{y_value:.0f}"
        painter.drawText(QPointF(plot.left() - 58.0, y + 4.0), text)


def _draw_line_series(
    painter: QPainter,
    plot: QRectF,
    values: list[tuple[float, float]],
    x_min: float,
    x_max: float,
    y_max: float,
    color: QColor,
    pen_width: float = 1.7,
    break_frames: set[int] | None = None,
) -> None:
    if not values:
        return
    painter.setPen(QPen(QColor(color.red(), color.green(), color.blue(), 185), pen_width))
    frames, heights = np.asarray(values, dtype=float).T
    gaps = np.diff(frames) != 1
    if break_frames:
        gaps |= np.isin(frames[1:], list(break_frames))
    starts = np.r_[0, np.flatnonzero(gaps) + 1]
    x = plot.left() + (frames - x_min) / max(1.0, x_max - x_min) * plot.width()
    y_span = max(1.0, y_max)
    y = plot.bottom() - np.clip(heights, 0, y_span) / y_span * plot.height()
    if len(x) > 4 * plot.width() * painter.device().devicePixelRatioF():
        # Keep both ends and both extremes of each occupied pixel column, in time order.
        columns = np.floor(x * painter.device().devicePixelRatioF())
        buckets = np.r_[0, np.flatnonzero(gaps | (np.diff(columns) != 0)) + 1]
        ends = np.r_[buckets[1:], len(y)]
        lengths = ends - buckets
        indices = np.arange(len(y))
        minima = np.minimum.reduceat(y, buckets).repeat(lengths)
        maxima = np.maximum.reduceat(y, buckets).repeat(lengths)
        low = np.minimum.reduceat(np.where(y == minima, indices, len(y)), buckets)
        high = np.minimum.reduceat(np.where(y == maxima, indices, len(y)), buckets)
        keep = np.unique(np.r_[buckets, low, high, ends - 1])
        starts = np.searchsorted(keep, starts)
        x, y = x[keep], y[keep]
    _draw_screen_runs(painter, np.column_stack((x, y)), starts)


def _draw_screen_runs(painter: QPainter, pixels: np.ndarray, starts: np.ndarray) -> None:
    ends = np.r_[starts[1:], len(pixels)]
    single = ends == starts + 1
    if single.any():
        painter.drawPoints(QPolygonF([QPointF(x, y) for x, y in pixels[starts[single]].tolist()]))
    for start, end in zip(starts[~single], ends[~single]):
        run = pixels[start:end]
        if len(run) > 32:
            # Simplify in screen space only, within half a pixel of the projected line.
            tolerance = 0.45 / painter.device().devicePixelRatioF()
            curve = run.astype(np.float32)
            closed = np.array_equal(curve[0], curve[-1])
            run = cv2.approxPolyDP(curve, tolerance, closed).reshape(-1, 2)
            if closed and len(run) > 1:
                run = np.concatenate((run, run[:1]))
        points = [QPointF(x, y) for x, y in run.tolist()]
        if len(points) == 1:
            painter.drawPoint(points[0])
        else:
            painter.drawLines([QLineF(a, b) for a, b in zip(points, points[1:])])


def _value_to_chart_y(plot: QRectF, value: float, y_max: float) -> float:
    y_span = max(1.0, float(y_max))
    return plot.bottom() - _clamp(float(value), 0.0, y_span) / y_span * plot.height()


def _series_bounds(series: dict[str, list[tuple[float, float]]]) -> tuple[float, float, float]:
    frames = [frame for values in series.values() for frame, _value in values]
    values = [value for values in series.values() for _frame, value in values]
    return min(frames), max(frames), _robust_max(values)


def _robust_max(values: list[float]) -> float:
    if not values:
        return 1.0
    ordered = sorted(max(0.0, float(value)) for value in values)
    index = min(len(ordered) - 1, int(round((len(ordered) - 1) * 0.98)))
    return max(1.0, ordered[index])


def _ordered_labels(samples: list[TrackSample]) -> list[str]:
    labels = [label for label in ["red", "green", "blue"] if any(sample.label == label for sample in samples)]
    labels.extend(sorted({sample.label for sample in samples if sample.label not in {"red", "green", "blue"}}))
    return labels


def _ordered_label_names(labels: list[str]) -> list[str]:
    label_set = set(labels)
    ordered = [label for label in ["red", "green", "blue"] if label in label_set]
    ordered.extend(sorted(label for label in label_set if label not in {"red", "green", "blue"}))
    return ordered


def _connected_track_step(previous: TrackSample, current: TrackSample) -> bool:
    return current.frame == previous.frame + 1 and not is_track_boundary(current.status)


def _movement_series_by_label(samples: list[TrackSample], radius_mm: float = 0.0) -> dict[str, list[tuple[float, float]]]:
    by_label: dict[str, list[TrackSample]] = defaultdict(list)
    for sample in samples:
        by_label[sample.label].append(sample)
    series: dict[str, list[tuple[float, float]]] = {}
    for label, label_samples in by_label.items():
        ordered = sorted(label_samples, key=lambda item: item.frame)
        rows = ((s.frame, (s.x, s.y, s.z), s.interpolated, s.status) for s in ordered)
        values = list(movement_steps(rows, radius_mm))
        if values:
            series[label] = values
    return series


def _mean_sem(values: list[float]) -> tuple[float, float, int]:
    cleaned = [max(0.0, float(value)) for value in values]
    count = len(cleaned)
    if count == 0:
        return 0.0, 0.0, 0
    mean = sum(cleaned) / count
    if count == 1:
        return mean, 0.0, count
    variance = sum((value - mean) ** 2 for value in cleaned) / (count - 1)
    sem = (variance ** 0.5) / (count ** 0.5)
    return mean, sem, count


def _distance_3d(left: TrackSample, right: TrackSample) -> float:
    dx = float(right.x) - float(left.x)
    dy = float(right.y) - float(left.y)
    dz = float(right.z) - float(left.z)
    return (dx * dx + dy * dy + dz * dz) ** 0.5


def _bin_index(value: float, upper: float, bins: int) -> int:
    upper = max(1.0, float(upper))
    bins = max(1, int(bins))
    return max(0, min(bins - 1, int(_clamp(float(value), 0.0, upper) / upper * bins)))


def _heatmap_panel_rects(width: int, height: int, count: int) -> list[QRectF]:
    columns = min(count, max(1, width // 190))
    rows = math.ceil(count / columns)
    cell_w = width / columns
    cell_h = (height - 32) / rows
    return [QRectF((i % columns) * cell_w + 32, 72 + (i // columns) * cell_h,
                   max(1, cell_w - 64), max(1, cell_h - 76))
            for i in range(count)]


def _draw_density_colorbar(painter: QPainter, width: int, maximum: int) -> None:
    metrics = painter.fontMetrics()
    maximum_text = f"{maximum:,}"
    left = width - 12 - metrics.horizontalAdvance(maximum_text) - 6 - 64
    caption = "Samples/bin   0"
    painter.setPen(QColor(TRACKING_COLORS["ink"]))
    painter.drawText(QPointF(left - 6 - metrics.horizontalAdvance(caption), 24), caption)
    for step in range(64):
        painter.fillRect(QRectF(left + step, 16, 1, 8), _density_color(step / 63))
    painter.drawText(QPointF(left + 70, 24), maximum_text)


def _density_color(t: float) -> QColor:
    t = _clamp(float(t), 0.0, 1.0)
    stops = [
        (0.0, QColor(41, 87, 204, 90)),
        (0.35, QColor(43, 170, 228, 130)),
        (0.60, QColor(80, 196, 102, 165)),
        (0.78, QColor(249, 210, 70, 205)),
        (1.0, QColor(209, 46, 43, 235)),
    ]
    for (left_t, left_color), (right_t, right_color) in zip(stops, stops[1:]):
        if left_t <= t <= right_t:
            local = 0.0 if right_t == left_t else (t - left_t) / (right_t - left_t)
            return _lerp_color(left_color, right_color, local)
    return stops[-1][1]


def _lerp_color(left: QColor, right: QColor, t: float) -> QColor:
    t = _clamp(float(t), 0.0, 1.0)
    return QColor(
        int(left.red() + (right.red() - left.red()) * t),
        int(left.green() + (right.green() - left.green()) * t),
        int(left.blue() + (right.blue() - left.blue()) * t),
        int(left.alpha() + (right.alpha() - left.alpha()) * t),
    )


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))
