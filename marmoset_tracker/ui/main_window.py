from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
import csv
import hashlib
from pathlib import Path
import sqlite3
import shutil
import tempfile
import time

import cv2
import numpy as np
from PyQt6.QtCore import QEventLoop, QObject, QProcess, QSettings, QThread, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QAction, QKeySequence
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QMainWindow,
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

from ..calibration import ROI_COLORS, ROI_KEYS, ROI_LABELS, calibration_problem, uses_top_planes
from ..analysis_project import AnalysisProject
from ..body_matching import BodyFrameWindow, candidate_switches
from ..config import FPS, MARKERLESS, MASK_LABELS, MASK_OFF, MASK_PRESETS, PROJECT_ROOT, MaskConfig, SyncConfig, VIDEO_SOURCES
from ..coordinates import CoordinatePoint, CoordinateStatus, build_coordinate_points
from ..exporters import export_detections_csv, export_settings, export_track_csv
from ..mask_detection import Detection, MaskDetector, SeededCandidateTracker, draw_detection
from ..project_settings import CURRENT_GUIDE_MODEL_VERSION, DEFAULT_CAGE_SIZE_MM, ProjectSettingsStore, VideoPairSettings, _normalize_subject_seeds
from ..project_settings import video_pair_key
from ..proxy import PROXY_DIR, existing_proxy_path, ffmpeg_proxy_args, is_readable_video, proxy_path, read_path_for, temp_proxy_path
from ..sync import TailTrimSynchronizer
from ..track_analysis import TrackSample, interpolate_track_samples, interpolate_track_segments, is_track_boundary, sample_from_coordinate
from ..video_io import VideoReader
from .analysis.analysis_view import AnalysisTab
from .widgets.coordinate_view import CoordinateDialog
from .pose.pose_view import PoseModeWidget
from .analysis.project_analysis import ProjectAnalysisPanel, _read_track_csv, _read_track_samples
from .widgets.roi_picker import ExclusionPickerDialog, RoiPickerDialog, SeedPickerDialog
from .widgets.settings_dialog import ProjectSettingsDialog
from .tracking_style import TRACKING_STYLE
from .widgets.video_panel import VideoPanel


BODY_MATCHING_VERSION = 4.1
MARKERLESS_VERSION = 2.1


def _markerless_note(settings):
    if settings.get("markerless_version") == MARKERLESS_VERSION:
        return f"Markerless (Single) v{MARKERLESS_VERSION}. Check occlusions and shadows."
    return "Earlier Markerless (Single) result. Rebuild to reduce oversized TOP boxes and jumps near cage rails."


def _body_matching_note(version):
    if version == 1:
        return "Body matching v1 (earlier candidate selection)"
    if version == 2:
        return f"Body matching v{version}. Calibrated planes enable stereo checks. Movement skips detected candidate switches"
    if version == 3:
        return f"Body matching v{version}. Calibrated views can estimate partially obscured body centers. Movement skips detected candidate switches"
    if version == 4:
        return "Body matching v4. Both cameras check short runs of fragmented body masks and movement across candidate switches"
    if version == BODY_MATCHING_VERSION:
        return "Body matching v4.1. Automatic two-view tracking with local silhouette and occlusion checks"
    return f"Body matching v{version}"


class DetectionsTable(QTableWidget):
    def __init__(self, rows: int, columns: int, frame_step_callback, parent=None) -> None:
        super().__init__(rows, columns, parent)
        self.frame_step_callback = frame_step_callback
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.horizontalScrollBar().setSingleStep(24)
        self.setAlternatingRowColors(True)
        self.setShowGrid(False)
        self.verticalHeader().setVisible(False)
        self.verticalHeader().setDefaultSectionSize(max(22, self.fontMetrics().height() + 6))
        self.horizontalHeader().setStretchLastSection(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def sizeHint(self):
        size = super().sizeHint()
        height = self.horizontalHeader().sizeHint().height() + 2 * len(MASK_LABELS) * self.verticalHeader().defaultSectionSize()
        if self.horizontalScrollBar().isVisible():
            height += self.horizontalScrollBar().sizeHint().height()
        size.setHeight(height + 2 * self.frameWidth())
        return size

    def keyPressEvent(self, event) -> None:  # noqa: N802
        key = event.key()
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Up):
            self.frame_step_callback(-1)
            event.accept()
            return
        if key in (Qt.Key.Key_Right, Qt.Key.Key_Down):
            self.frame_step_callback(1)
            event.accept()
            return
        super().keyPressEvent(event)

    def wheelEvent(self, event) -> None:  # noqa: N802
        bar = self.horizontalScrollBar()
        delta = event.angleDelta().y() or event.angleDelta().x()
        if bar.maximum() > 0 and delta:
            bar.setValue(bar.value() - delta)
            event.accept()
            return
        super().wheelEvent(event)


def _make_seed_tracker(detector, seeds, side_frame, up_frame):
    resolved = {}
    for view, frame in (("side", side_frame), ("up", up_frame)):
        for label, point in seeds[view].items():
            detection = detector.detect_seed(frame, view, label, point["x"], point["y"])
            if detection is None:
                raise ValueError(f"{view.upper()} {label}: click inside the thick part of the animal's colored body and select it again.")
            resolved[(view, label)] = detection
    return SeededCandidateTracker(resolved, combine_fragments=detector.config.component_mode != "body_center")


def _body_statuses(body, statuses):
    result = []
    for status in statuses:
        note = "" if status.status == "stereo_inconsistent_body_centers" else body.status(status.label)
        result.append(CoordinateStatus(status.label, status.status + "_" + note) if note else status)
    return result


@dataclass(frozen=True)
class TrackFramePreview:
    side_index: int
    top_index: int | None
    side_image: np.ndarray
    top_image: np.ndarray | None
    detections: list[Detection]
    points: list[CoordinatePoint]
    statuses: list[CoordinateStatus]


class TrackBuildWorker(QObject):
    progress = pyqtSignal(int, object)
    finished = pyqtSignal(object)
    failed = pyqtSignal(str)
    canceled = pyqtSignal(object)

    def __init__(
        self,
        side_read_path: Path,
        up_read_path: Path,
        frame_count: int,
        sync_config: SyncConfig,
        mask_config: MaskConfig,
        cage_size_mm: dict[str, float],
        roi_points: dict[str, list[dict[str, float]]],
        top_green_exclusions: list[list[dict[str, float]]],
        subject_seeds: dict,
        side_z_reference: str,
        guide_model_version: int,
        top_axis_mode: str,
        start_frame: int = 0,
        lens_correction: bool = True,
        lens_profiles: dict | None = None,
    ) -> None:
        super().__init__()
        self.side_read_path = Path(side_read_path)
        self.up_read_path = Path(up_read_path)
        self.frame_count = max(0, int(frame_count))
        self.sync_config = SyncConfig(**sync_config.to_dict())
        self.mask_config = MaskConfig(**mask_config.to_dict())
        if self.mask_config.preset == MARKERLESS:
            subject_seeds = {}
        self.cage_size_mm = dict(cage_size_mm)
        self.roi_points = {key: [dict(point) for point in points] for key, points in roi_points.items()}
        self.detector = MaskDetector(self.mask_config, self.roi_points)
        self.top_green_exclusions = [[dict(point) for point in polygon] for polygon in top_green_exclusions]
        self.subject_seeds = {view: {label: dict(point) for label, point in subject_seeds[view].items()}
                              for view in ("side", "up")} if subject_seeds else {}
        self.seed_observed = {label: 0 for label in self.subject_seeds.get("side", {})}
        self.seed_lost = {}
        self.seed_auto_events = []
        self.top_unavailable_count = 0
        self._seed_missing_since = {}
        self._pending_auto_reacquire = {}
        self.processed_frames = 0
        self.side_z_reference = str(side_z_reference)
        self.guide_model_version = int(guide_model_version)
        self.lens_correction = lens_correction
        self.lens_profiles = deepcopy(lens_profiles or {})
        self.top_axis_mode = str(top_axis_mode)
        self.start_frame = int(start_frame)
        if self.start_frame < 0 or (self.frame_count and self.start_frame >= self.frame_count) or (not self.frame_count and self.start_frame):
            raise ValueError("Invalid tracking start frame")
        self._cancel_requested = False
        self._reseed_marked = set()
        # Only the latest decoded pair is retained when the display is busy.
        self.latest_preview: TrackFramePreview | None = None

    def cancel(self) -> None:
        self._cancel_requested = True

    def run(self) -> None:
        raw_samples: list[TrackSample] = []
        pending_preview_samples: list[TrackSample] = []
        previous_xy: dict[str, tuple[float, float]] = {}
        rejected_seed_centers = set()
        last_body_detections, last_body_candidates = [], []
        last_body_top_index = None
        preview_interval_sec = 0.08
        last_preview_at = time.monotonic()
        syncer = TailTrimSynchronizer(self.sync_config)
        detector = self.detector
        markerless = self.mask_config.preset == MARKERLESS
        seed_tracker = None
        previous_up_frame = None
        previous_up_detections, previous_up_status = [], {}
        try:
            with VideoReader(self.side_read_path) as side_reader, VideoReader(self.up_read_path) as up_reader:
                with ThreadPoolExecutor(max_workers=2) as detector_pool, ThreadPoolExecutor(max_workers=2) as reader_pool:
                    body_window = None
                    if markerless and self.frame_count:
                        backgrounds = {
                            view: reader_pool.submit(detector.sample_background, reader, lambda: self._cancel_requested)
                            for view, reader in (("side", side_reader), ("up", up_reader))
                        }
                        detector.backgrounds = {view: task.result() for view, task in backgrounds.items()}
                    elif self.mask_config.component_mode == "body_center":
                        body_window = BodyFrameWindow(detector, side_reader, up_reader, syncer,
                                                      [] if self.subject_seeds else self.top_green_exclusions,
                                                      self.guide_model_version, detector_pool,
                                                      lens_correction=self.lens_correction,
                                                      lens_profiles=self.lens_profiles)
                    if body_window is None and self.frame_count and not self._cancel_requested:
                        side_read = reader_pool.submit(side_reader.read, self.start_frame, False)
                        up_read = reader_pool.submit(up_reader.read, syncer.side_to_up(self.start_frame), False)
                    for frame_index in range(self.start_frame, self.frame_count):
                        if self._cancel_requested:
                            self.canceled.emit(list(raw_samples))
                            return

                        top_frame_index = syncer.side_to_up(frame_index)
                        body = body_window.frame(frame_index, self.start_frame, self.frame_count) if body_window else None
                        if body is not None:
                            side_frame, up_frame = body.side_image, body.top_image
                        else:
                            side_frame, up_frame = side_read.result(), up_read.result()
                        if body is None and frame_index + 1 < self.frame_count and not self._cancel_requested:
                            next_frame = frame_index + 1
                            side_read = reader_pool.submit(side_reader.read, next_frame, False)
                            up_read = reader_pool.submit(up_reader.read, syncer.side_to_up(next_frame), False)
                        top_available = syncer.side_to_up_if_available(frame_index) is not None
                        if not top_available:
                            self.top_unavailable_count += 1
                        if self.subject_seeds:
                            if seed_tracker is None:
                                if not top_available:
                                    raise ValueError("The selected SIDE frame has no synchronized TOP frame.")
                                seed_tracker = _make_seed_tracker(detector, self.subject_seeds, side_frame, up_frame)
                            if previous_up_frame is not None and top_frame_index < previous_up_frame:
                                raise ValueError("TOP synchronization moves backwards; fix sync anchors before selected-animal tracking.")
                            if body is None:
                                side_future = detector_pool.submit(detector.detect_candidates, side_frame, "side")
                                up_future = (detector_pool.submit(detector.detect_candidates, up_frame, "up")
                                             if top_available and top_frame_index != previous_up_frame else None)
                            side_detections, side_status = seed_tracker.update(
                                "side", body.candidates if body else side_future.result(), body.hints if body else ())
                            if not top_available:
                                up_detections = []
                                up_status = {label: "unavailable" for label in self.subject_seeds["up"]}
                            elif top_frame_index != previous_up_frame:
                                up_detections, up_status = seed_tracker.update(
                                    "up", body.candidates if body else up_future.result(), body.hints if body else ())
                                previous_up_frame = top_frame_index
                                previous_up_detections, previous_up_status = up_detections, up_status
                            else:
                                up_detections = previous_up_detections
                                up_status = {label: ("tracked_fragments" if status == "auto_reacquired_fragments" else "tracked")
                                             if status.startswith("auto_reacquired") else status
                                             for label, status in previous_up_status.items()}
                            for view, statuses in (("SIDE", side_status), ("TOP", up_status)):
                                for label, status in statuses.items():
                                    key = (view, label)
                                    if status == "unavailable":
                                        continue
                                    if status in {"missing", "uncertain", "lost", "recovering"}:
                                        self._seed_missing_since.setdefault(key, frame_index)
                                        if status in {"lost", "recovering"}:
                                            self.seed_lost.setdefault(key, self._seed_missing_since[key])
                                    elif status.startswith("auto_reacquired"):
                                        missing_from = self._seed_missing_since.pop(key, None)
                                        self.seed_lost.pop(key, None)
                                        self._pending_auto_reacquire.setdefault(label, []).append(
                                            {"view": view, "missing_from": missing_from, "reacquired_frame": frame_index,
                                             "status": status})
                                    else:
                                        self._seed_missing_since.pop(key, None)
                        elif body is not None:
                            side_detections = [d for d in body.selected if d.view == "side"]
                            up_detections = [d for d in body.selected if d.view == "up"]
                        else:
                            side_future = detector_pool.submit(detector.detect, side_frame, "side")
                            up_future = (detector_pool.submit(detector.detect, up_frame, "up", self.top_green_exclusions)
                                         if top_available else None)
                            side_detections = side_future.result()
                            up_detections = up_future.result() if up_future is not None else []

                        detections = side_detections + up_detections
                        matched = {det.label for det in side_detections} & {det.label for det in up_detections}
                        side_h, side_w = side_frame.shape[:2]
                        up_h, up_w = up_frame.shape[:2]
                        points, statuses = build_coordinate_points(
                            [det for det in detections if det.label in matched],
                            side_shape=(side_h, side_w),
                            up_shape=(up_h, up_w),
                            cage_size_mm=self.cage_size_mm,
                            roi_points=self.roi_points,
                            side_z_reference=self.side_z_reference,
                            guide_model_version=self.guide_model_version,
                            previous_xy_by_label=previous_xy if self.subject_seeds else {},
                            top_axis_mode=self.top_axis_mode,
                            labels=self.mask_config.labels,
                            check_body_centers=markerless or body is not None,
                            lens_correction=self.lens_correction,
                            lens_profiles=self.lens_profiles,
                        )
                        if body is not None and body.contested and not self.subject_seeds:
                            statuses = _body_statuses(body, statuses)
                        live_labels = {point.label for point in points}
                        if body is not None:
                            measured = [d for d in detections if d.label in live_labels]
                            if (measured and last_body_detections and last_body_top_index is not None
                                    and top_frame_index == last_body_top_index + 1):
                                switches = candidate_switches(
                                    last_body_detections, last_body_candidates, measured, body.candidates,
                                    lambda start, end: body_window.same_silhouette_handoff(frame_index, start, end))
                                if switches:
                                    statuses = [CoordinateStatus(s.label, s.status + "_body_candidate_switch")
                                                if s.label in switches else s for s in statuses]
                            last_body_detections, last_body_candidates = measured, body.candidates
                            last_body_top_index = top_frame_index if top_available else None
                        status_by_label = {status.label: status.status for status in statuses}
                        if self.subject_seeds:
                            rejected_seed_centers.update(label for label, status in status_by_label.items()
                                                         if status == "stereo_inconsistent_body_centers")
                            for label in matched:
                                status_by_label[label] = f"seeded_side_{side_status[label]}_top_{up_status[label]}_" + status_by_label.get(label, "")
                        frame_samples: list[TrackSample] = []
                        for point in points:
                            status = status_by_label.get(point.label, "")
                            if point.label in rejected_seed_centers:
                                # Preserve the break in saved and resumed tracks, including with interpolation on.
                                status += "_after_stereo_rejection"
                                rejected_seed_centers.remove(point.label)
                            if self.mask_config.component_mode == "body_center":
                                status += "_body_center"
                            if markerless:
                                status = "markerless_single_" + status
                            elif not self.subject_seeds and body is not None:
                                status = "body_match_identity_unverified_" + status
                            elif not self.subject_seeds:
                                status = "framewise_identity_unverified_" + status
                            if point.label in self._pending_auto_reacquire:
                                history_recovery = any(event.get("status") == "auto_reacquired_history"
                                                       for event in self._pending_auto_reacquire[point.label])
                                if history_recovery and "auto_reacquired_history" not in status:
                                    status = "auto_reacquired_history_" + status
                                elif "auto_reacquired" not in status:
                                    status = "auto_reacquired_" + status
                                self.seed_auto_events.append({"label": point.label, "frame": frame_index,
                                                              "views": self._pending_auto_reacquire.pop(point.label)})
                            if self.start_frame and point.label not in self._reseed_marked:
                                status = "manual_reseed_" + status
                                self._reseed_marked.add(point.label)
                            frame_samples.append(sample_from_coordinate(frame_index, top_frame_index, point, status))
                            if self.subject_seeds:
                                self.seed_observed[point.label] += 1
                        raw_samples.extend(frame_samples)
                        pending_preview_samples.extend(frame_samples)
                        self.processed_frames = frame_index + 1

                        for point in points:
                            previous_xy[point.label] = (float(point.x), float(point.y))
                        for label in list(previous_xy):
                            if label not in live_labels:
                                previous_xy.pop(label, None)

                        now = time.monotonic()
                        if (frame_index == self.start_frame or self.processed_frames == self.frame_count
                                or now - last_preview_at >= preview_interval_sec):
                            self.latest_preview = TrackFramePreview(
                                frame_index, top_frame_index if top_available else None,
                                side_frame, up_frame if top_available else None,
                                detections, points, statuses,
                            )
                            self.progress.emit(frame_index + 1, list(pending_preview_samples))
                            pending_preview_samples.clear()
                            last_preview_at = now

            self.finished.emit(raw_samples)
        except Exception as exc:
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    INTERPOLATION_SEARCH_RADIUS = 45

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Marmoset Tracking QA")
        self.resize(1500, 920)

        self.source_name = "unloaded"
        self.mask_config = MaskConfig()
        self.detector = MaskDetector(self.mask_config)
        self._body_window = None
        self._body_window_key = None
        self.settings_store = ProjectSettingsStore()
        self.session_settings = QSettings("Marmoset", "Tracking QA")
        self._pose_session_loaded = False
        self.pair_settings: VideoPairSettings | None = None

        self.side_path: Path | None = None
        self.up_path: Path | None = None
        self.side_read_path: Path | None = None
        self.up_read_path: Path | None = None
        self.side_reader: VideoReader | None = None
        self.up_reader: VideoReader | None = None
        self.side_frame: np.ndarray | None = None
        self.up_frame: np.ndarray | None = None
        self._displayed_side_frame: int | None = None
        self._displayed_top_frame: int | None = None
        self.frame_count = 0
        self.sync_config = SyncConfig()
        self.syncer = TailTrimSynchronizer(self.sync_config)

        self.detections: list[Detection] = []
        self.coordinate_points: list[CoordinatePoint] = []
        self.coordinate_statuses: list[CoordinateStatus] = []
        self.track_samples: list[TrackSample] = []
        self._track_cache_key: tuple | None = None
        self._analysis_display_key = None
        self._analysis_csv_path: Path | None = None
        self._analysis_showing_build = False
        self._last_seed_quality = None
        self._pending_resume = None
        self._smoothed_points: dict[str, CoordinatePoint] = {}
        self._smoothed_frame: int | None = None
        self._live_seed_tracker = None
        self._live_seed_frame = None
        self._live_seed_detections = []
        self._live_seed_message = ""
        self._live_seed_unverified = False
        self._live_seed_top_frame = None
        self._live_seed_top_detections = []
        self._live_seed_top_status = {}
        self._xy_hints: dict[str, tuple[float, float]] = {}
        self._xy_velocities: dict[str, tuple[float, float]] = {}
        self.coordinate_dialog: CoordinateDialog | None = None
        self.proxy_process: QProcess | None = None
        self.proxy_queue: list[tuple[Path, Path, Path]] = []
        self.proxy_reload_source: tuple[str, Path, Path] | None = None
        self._track_build_thread: QThread | None = None
        self._track_build_worker: TrackBuildWorker | None = None
        self._shown_build_preview: TrackFramePreview | None = None
        self._pending_track_cache_key: tuple | None = None
        self._pending_track_cage_size: dict[str, float] = {}
        self._pending_track_interpolation_enabled = False
        self._pending_track_interpolation_method = "linear"
        self._pending_track_sync_config = SyncConfig()
        self.project = None
        self.active_project_pair_id = None
        self.pending_project_pair_id = None
        self._project_batch = []
        self._project_batch_running = False

        self.timer = QTimer(self)
        self.timer.setInterval(round(1000 / FPS))
        self.timer.timeout.connect(self._play_next_frame)

        self._make_widgets()
        self._build_ui()
        self._bind_events()
        self._build_menu()
        self._set_loaded_state(False)
        self.pose_session = self._open_pose_session()
        self._restore_last_project()
        if self.pose_session.value("pose/resume", False, type=bool):
            self._show_2d_mode()

    def _make_widgets(self) -> None:
        self.side_panel = VideoPanel("SIDE", inline_header=True)
        self.up_panel = VideoPanel("TOP", inline_header=True)

        self.open_pair_button = QPushButton("Open Video Pair...")

        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setRange(0, 0)
        self.frame_slider.setTracking(False)
        self.frame_slider.setSingleStep(1)
        self.frame_slider.setPageStep(15)
        self.frame_spin = QSpinBox()
        self.frame_spin.setRange(0, 0)
        self.up_offset_spin = QSpinBox()
        self.up_offset_spin.setRange(-10000, 10000)
        self.up_offset_spin.setValue(0)

        self.back_15_button = QPushButton("-15")
        self.prev_button = QPushButton("-1")
        self.play_button = QPushButton("Play")
        self.play_button.setObjectName("trackingPlay")
        self.cancel_build_button = QPushButton("Cancel Build")
        self.cancel_build_button.hide()
        self.cancel_build_button.clicked.connect(self.cancel_track_build)
        self.next_button = QPushButton("+1")
        self.forward_15_button = QPushButton("+15")
        self.add_anchor_button = QPushButton("Add Anchor")
        self.clear_anchors_button = QPushButton("Clear Anchors")
        self.anchor_label = QLabel("Anchors 0")

        self.overlay_check = QCheckBox("Overlay")
        self.overlay_check.setChecked(True)
        self.mask_preset_combo = QComboBox()
        for preset in MASK_PRESETS:
            title = preset.capitalize() if " + " in preset else f"{preset.capitalize()} only"
            self.mask_preset_combo.addItem(title, preset)
        self.mask_preset_combo.addItem("Markerless (Single)", MARKERLESS)
        self.mask_preset_combo.addItem("Off", MASK_OFF)
        self.mask_preset_combo.setToolTip("Choose colors, Markerless for one dark animal in a fixed cage, or Off for cage guides.")
        self.coordinate_button = QPushButton("Coordinates")
        self.settings_button = QPushButton("Settings")
        self.exclusion_action = QAction("Edit TOP green exclusion...", self)
        self.seed_action = QAction("Select initial animals...", self)
        self.last_matched_action = QAction("Go to last matched frame", self)
        self.resume_action = QAction("Reselect && resume here...", self)
        self.clear_seed_action = QAction("Clear animal selection", self)
        self.seed_label = QLabel("Tracking body centers by color.")
        self.seed_label.setWordWrap(True)
        self.seed_label.setObjectName("trackingQuality")
        self.exclusion_action.setToolTip("Green pixels inside these regions are ignored. Red detection is unchanged.")

        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        self.table = DetectionsTable(0, 9, lambda step: self.set_frame(self.current_frame + step))
        self.table.setAccessibleName("Current frame detections")
        self.table.setHorizontalHeaderLabels(["View", "Mask", "Area (px²)", "Cx (px)", "Cy (px)", "X (mm)", "Y (mm)", "Z (mm)", "Box (x, y, w, h)"])
        for col, width in enumerate([54, 68, 86, 74, 74, 74, 74, 74, 128]):
            self.table.setColumnWidth(col, width)
            alignment = Qt.AlignmentFlag.AlignRight if 2 <= col <= 7 else Qt.AlignmentFlag.AlignLeft
            self.table.horizontalHeaderItem(col).setTextAlignment(alignment | Qt.AlignmentFlag.AlignVCenter)

    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        self.mode_stack = QStackedWidget()
        self.mode_select_widget = self._mode_select_widget()
        self.three_d_mode_widget = self._three_d_mode_widget()
        self.pose_mode = PoseModeWidget()
        self.mode_stack.addWidget(self.mode_select_widget)
        self.mode_stack.addWidget(self.three_d_mode_widget)
        self.mode_stack.addWidget(self.pose_mode)
        self.mode_stack.setCurrentWidget(self.mode_select_widget)
        root.addWidget(self.mode_stack, 1)
        self.setCentralWidget(central)

    def _mode_select_widget(self) -> QWidget:
        widget = QWidget()
        launcher = QWidget()
        launcher.setMaximumWidth(456)
        choices = QVBoxLayout(launcher)
        choices.setContentsMargins(0, 0, 0, 0)
        choices.setSpacing(0)
        choices.addWidget(self._mode_title("Marmoset Analysis"))
        choices.addSpacing(10)

        for title, source, open_mode in (
            ("&3D Tracking", "Paired SIDE / TOP videos", self._show_3d_mode),
            ("&2D Pose", "Single-view pose CSVs", self._show_2d_mode),
        ):
            button = QPushButton(title)
            button.setObjectName("modeChoice")
            button.setAutoDefault(True)
            button.setAccessibleDescription(source)
            button.clicked.connect(open_mode)
            hint = QLabel(source)
            hint.setObjectName("modeInput")
            hint.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            row = QHBoxLayout(button)
            row.setContentsMargins(12, 0, 12, 0)
            row.addStretch(1)
            row.addWidget(hint)
            choices.addWidget(button)

        layout = QHBoxLayout(widget)
        layout.addStretch(1)
        layout.addWidget(launcher, 3, Qt.AlignmentFlag.AlignVCenter)
        layout.addStretch(1)
        widget.setStyleSheet(TRACKING_STYLE)
        return widget

    def _three_d_mode_widget(self) -> QWidget:
        container = QWidget()
        root = QVBoxLayout(container)
        root.setContentsMargins(0, 0, 0, 0)

        tabs = QTabWidget()
        self.analysis_tab = AnalysisTab(lambda: self.build_track_data(reuse_cached=False),
                                        self.export_track_data, self.cancel_track_build)
        self.analysis_data_pair_combo = self.analysis_tab.pair_combo
        self.analysis_data_pair_combo.currentIndexChanged.connect(self._pair_combo_changed)
        self.project_analysis = ProjectAnalysisPanel(session_settings=self.session_settings)
        self.analysis_tab.movement_radius.valueChanged.connect(self.project_analysis.movement_radius.setValue)
        self.project_analysis.movement_radius.valueChanged.connect(self.analysis_tab.movement_radius.setValue)
        self.analysis_pair_combo = self.project_analysis.pair_combo
        self.analysis_pair_combo.currentIndexChanged.connect(self._pair_combo_changed)
        self.project_analysis.import_action.triggered.connect(self._import_project_csv)
        self.project_analysis.export_action.triggered.connect(self._export_project_csv)
        self.three_d_tabs = tabs
        tabs.currentChanged.connect(self._analysis_page_changed)
        tracking_tab = self._tracking_widget()
        for page, title in ((self._project_widget(), "Project"), (tracking_tab, "Tracking"),
                            (self.analysis_tab, "Pair Analysis"), (self.project_analysis, "Project Analysis")):
            if page is tracking_tab:
                tabs.addTab(page, title)
                continue
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(page)
            tabs.addTab(scroll, title)
        root.addWidget(self._mode_title("3D Tracking"))
        root.addWidget(tabs, 1)
        return container

    def _project_widget(self) -> QWidget:
        widget = QWidget()
        widget.setStyleSheet(TRACKING_STYLE)
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(6)
        toolbar = QHBoxLayout()
        self.project_label = QLabel("No project open")
        self.project_label.setTextFormat(Qt.TextFormat.PlainText)
        self.project_label.setObjectName("analysisHeading")
        self.project_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        toolbar.addWidget(self.project_label, 1)
        self.project_pair_count = QLabel()
        self.project_pair_count.setObjectName("analysisNote")
        toolbar.addWidget(self.project_pair_count)
        files = QPushButton("Project &files")
        menu = QMenu(files)
        files.setMenu(menu)
        menu.addAction("New Project...", self._new_analysis_project)
        menu.addAction("Open Project...", self._open_analysis_project)
        menu.addSeparator()
        add_pair = menu.addAction("Add Video Pair...", self._add_project_pair)
        menu.aboutToShow.connect(lambda: add_pair.setEnabled(self.project is not None))
        toolbar.addWidget(files)
        layout.addLayout(toolbar)

        self.project_table = QTableWidget(0, 6)
        self.project_table.setAccessibleName("Project video pairs")
        self.project_table.setHorizontalHeaderLabels(["Pair name", "Condition", "Red subject ID", "Green subject ID", "Yellow subject ID", "Track result"])
        self.project_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.project_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.project_table.setAlternatingRowColors(True)
        self.project_table.setWordWrap(False)
        self.project_table.setShowGrid(False)
        self.project_table.verticalHeader().hide()
        self.project_table.verticalHeader().setDefaultSectionSize(max(25, self.project_table.fontMetrics().height() + 8))
        header = self.project_table.horizontalHeader()
        header.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        for column in (1, 2, 3, 4):
            self.project_table.setColumnWidth(column, max(106, self.project_table.fontMetrics().horizontalAdvance(self.project_table.horizontalHeaderItem(column).text()) + 30))
        self.project_table.itemChanged.connect(self._project_item_changed)
        self.project_table.itemSelectionChanged.connect(self._sync_pair_selection)
        self.project_table.cellDoubleClicked.connect(lambda _row, col: self._open_project_pair() if col == 5 else None)
        self.project_table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.project_table.customContextMenuRequested.connect(self._project_pair_context_menu)

        inspector = QWidget()
        details = QVBoxLayout(inspector)
        details.setContentsMargins(8, 0, 0, 0)
        details.setSpacing(6)
        detail_header = QHBoxLayout()
        title = QLabel("Pair details")
        title.setObjectName("analysisHeading")
        detail_header.addWidget(title, 1)
        self.open_in_tracking_button = QPushButton("Open in &Tracking")
        self.open_in_tracking_button.setEnabled(False)
        self.open_in_tracking_button.clicked.connect(self._open_project_pair)
        detail_header.addWidget(self.open_in_tracking_button)
        details.addLayout(detail_header)
        self.project_source_labels = {}
        for view in ("SIDE", "TOP"):
            row = QHBoxLayout()
            caption = QLabel(view)
            caption.setObjectName("analysisNote")
            caption.setMinimumWidth(caption.fontMetrics().horizontalAdvance("SIDE") + 6)
            name = QLabel("—")
            name.setTextFormat(Qt.TextFormat.PlainText)
            name.setWordWrap(True)
            name.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            name.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            row.addWidget(caption, 0, Qt.AlignmentFlag.AlignTop)
            row.addWidget(name, 1)
            details.addLayout(row)
            self.project_source_labels[view] = name
        details.addSpacing(8)
        heading = QLabel("Track result")
        heading.setObjectName("analysisHeading")
        details.addWidget(heading)
        self.project_result_details = QLabel("Use Project files to open or create a project.")
        self.project_result_details.setTextFormat(Qt.TextFormat.PlainText)
        self.project_result_details.setWordWrap(True)
        self.project_result_details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse | Qt.TextInteractionFlag.TextSelectableByKeyboard)
        details.addWidget(self.project_result_details)
        details.addStretch()
        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        split.addWidget(self.project_table)
        split.addWidget(inspector)
        split.setSizes([815, 410])
        layout.addWidget(split, 1)
        hint = QLabel("Double-click a pair name, condition or subject ID to edit it. Use paired SIDE and TOP videos for tracking.")
        hint.setWordWrap(True)
        hint.setObjectName("analysisNote")
        layout.addWidget(hint)
        return widget

    def _project_pair_context_menu(self, position) -> None:
        index = self.project_table.indexAt(position)
        if self.project is None or not index.isValid() or not 0 <= index.row() < len(self.project.pairs):
            return
        if self._track_build_thread is not None or self._project_batch_running or self.proxy_process is not None:
            return
        pair_id = self.project.pairs[index.row()].id
        self.project_table.selectRow(index.row())
        menu = QMenu(self.project_table)
        rename_action = menu.addAction("Rename Pair")
        delete_action = menu.addAction("Delete Video Pair...")
        action = menu.exec(self.project_table.viewport().mapToGlobal(position))
        menu.deleteLater()
        if action == rename_action:
            self.project_table.setCurrentCell(index.row(), 0)
            self.project_table.editItem(self.project_table.currentItem())
        elif action == delete_action:
            self._delete_project_pair(pair_id)

    def _delete_project_pair(self, pair_id: str) -> None:
        project = self.project
        if project is None or self._track_build_thread is not None or self._project_batch_running or self.proxy_process is not None:
            return
        pair = next((entry for entry in project.pairs if entry.id == pair_id), None)
        if pair is None:
            return
        if project.bundled:
            impact = ("The embedded SIDE and TOP videos and any saved track CSV for this pair "
                      "will be permanently removed from the project. Original external video files are not deleted.")
        else:
            impact = ("The pair will be removed from the project. External video files and the saved track CSV "
                      "will not be deleted.")
        answer = QMessageBox.question(
            self, "Delete video pair?", f"Delete '{pair.name}' from this project?\n\n{impact}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        if (self.project is not project or self._track_build_thread is not None or self._project_batch_running
                or self.proxy_process is not None or not any(entry is pair for entry in project.pairs)):
            return
        self.timer.stop()
        self.play_button.setText("Play")
        if self.active_project_pair_id == pair.id:
            if self.coordinate_dialog is not None:
                self.coordinate_dialog.close()
            self.active_project_pair_id = None
            self._release_readers()
            self._set_frame_range(0)
            self._set_loaded_state(False)
        try:
            self._project_io("Removing video pair from project...", lambda: project.remove_pair(pair))
        except (OSError, ValueError, sqlite3.Error) as exc:
            QMessageBox.warning(self, "Cannot delete video pair", str(exc))
            self._sync_pair_selection()
            return
        self.project_table.clearSelection()
        self.project_table.setCurrentCell(-1, -1)
        self._refresh_project()

    def _new_analysis_project(self) -> None:
        if self._track_build_thread is not None or self._project_batch_running:
            QMessageBox.information(self, "Tracking in progress", "Wait for tracking to finish first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "New analysis project", str(PROJECT_ROOT / "analysis_project.mtp"), "Marmoset project (*.mtp)")
        if not path:
            return
        if not path.lower().endswith(".mtp"):
            path += ".mtp"
        try:
            project = AnalysisProject.create(Path(path), Path(path).stem)
        except (OSError, ValueError, sqlite3.Error) as exc:
            QMessageBox.warning(self, "Cannot create project", str(exc))
            return
        self._set_project(project)

    def _open_analysis_project(self) -> None:
        if self._track_build_thread is not None or self._project_batch_running:
            QMessageBox.information(self, "Tracking in progress", "Wait for tracking to finish first.")
            return
        path, _ = QFileDialog.getOpenFileName(self, "Open analysis project", str(PROJECT_ROOT), "Marmoset projects (*.mtp *.marmo *.json);;All files (*)")
        if not path:
            return
        try:
            project = AnalysisProject.load(Path(path))
        except (OSError, ValueError, sqlite3.Error) as exc:
            QMessageBox.warning(self, "Cannot open project", str(exc))
            return
        self._set_project(project)

    def _restore_last_project(self) -> None:
        path = self.session_settings.value("lastProjectPath")
        if not isinstance(path, str) or not path:
            return
        try:
            self._set_project(AnalysisProject.load(Path(path)))
        except (OSError, TypeError, ValueError, sqlite3.Error):
            self.session_settings.remove("lastProjectPath")
            self._set_project(None)
            return
        self._show_3d_mode()

    def _set_project(self, project: AnalysisProject | None) -> None:
        self.project_table.clearSelection()
        self.project_table.setCurrentCell(-1, -1)
        self._release_readers()
        if self.project is not None:
            self.project.close()
        self.project = project
        self.active_project_pair_id = None
        self._refresh_project()

    def _add_project_pair(self) -> None:
        if self.project is None:
            QMessageBox.information(self, "No project", "Create or open a project first.")
            return
        video_filter = "Video files (*.mp4 *.avi *.mov *.mkv);;All files (*)"
        side, _ = QFileDialog.getOpenFileName(self, "Select SIDE video", str(PROJECT_ROOT), video_filter)
        if not side:
            return
        top, _ = QFileDialog.getOpenFileName(self, "Select TOP video", str(Path(side).parent), video_filter)
        if not top:
            return
        try:
            self._project_io("Importing videos into project...", lambda: self.project.add_pair(Path(side), Path(top)))
            self.project.save()
        except (OSError, ValueError, sqlite3.Error) as exc:
            QMessageBox.warning(self, "Cannot add pair", str(exc))
            return
        self._refresh_project()

    def _project_io(self, title: str, task):
        dialog = QProgressDialog(title, "", 0, 0, self)
        dialog.setCancelButton(None)
        dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
        dialog.setMinimumDuration(0)
        dialog.show()
        loop = QEventLoop()
        timer = QTimer()
        timer.setInterval(50)
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(task)
                timer.timeout.connect(lambda: loop.quit() if future.done() else None)
                timer.start()
                if not future.done():
                    loop.exec()
                timer.stop()
                return future.result()
        finally:
            dialog.close()

    def _selected_project_pair(self):
        row = self.project_table.currentRow()
        if self.project is None or row < 0 or row >= len(self.project.pairs):
            QMessageBox.information(self, "Select a pair", "Select a video pair in the project table first.")
            return None
        return self.project.pairs[row]

    def _pair_combo_changed(self) -> None:
        if self.project is None:
            return
        pair_id = self.sender().currentData()
        row = next((i for i, pair in enumerate(self.project.pairs) if pair.id == pair_id), -1)
        if row < 0:
            self.project_table.clearSelection()
            self.project_table.setCurrentCell(-1, -1)
            self._sync_pair_selection()
        else:
            self.project_table.selectRow(row)

    def _sync_pair_selection(self) -> None:
        if not hasattr(self, "project_table") or not hasattr(self, "analysis_pair_combo"):
            return
        pairs = self.project.pairs if self.project is not None else []
        row = self.project_table.currentRow()
        selected_id = pairs[row].id if 0 <= row < len(pairs) and self.project_table.selectionModel().hasSelection() else None
        selected = pairs[row] if selected_id is not None else None
        self.open_in_tracking_button.setEnabled(selected is not None and self._track_build_thread is None)
        for view, source in (("SIDE", selected.side_path if selected else ""), ("TOP", selected.top_path if selected else "")):
            label = self.project_source_labels[view]
            label.setText(Path(source).name if source else "—")
            label.setToolTip(source)
        if selected is not None:
            self.project_result_details.setText(self.project_table.item(row, 5).toolTip())
        elif self.project is None:
            self.project_result_details.setText("Use Project files to open or create a project.")
        elif not pairs:
            self.project_result_details.setText("Choose Add Video Pair in Project files to add SIDE and TOP videos.")
        else:
            self.project_result_details.setText("Select a video pair to inspect its track result.")
        for combo in (self.tracking_pair_combo, self.analysis_pair_combo, self.analysis_data_pair_combo):
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("Select a project pair...", None)
            for pair in pairs:
                combo.addItem(pair.name, pair.id)
            index = combo.findData(selected_id) if selected_id is not None else 0
            combo.setCurrentIndex(max(0, index))
            combo.blockSignals(False)
        self.project_analysis.set_selected_pair(selected_id)
        self.project_actions_button.setEnabled(bool(pairs))
        for combo in (self.tracking_pair_combo, self.analysis_data_pair_combo, self.analysis_pair_combo):
            combo.setEnabled(bool(pairs) and self._track_build_thread is None)
            if not pairs:
                combo.setItemText(0, "No pairs in project" if self.project else "No project open")
        self._show_selected_project_track(selected_id)
        opened = next((pair for pair in pairs if pair.id == self.active_project_pair_id), None)
        self.tracking_pair_label.setVisible(self._is_open_project_pair(opened))
        if opened is not None:
            self.tracking_pair_label.setText(f"Open pair: {opened.name}")
            self.tracking_pair_label.setToolTip(opened.name)

    def _is_open_project_pair(self, pair) -> bool:
        return (self.project is not None and pair is not None and pair.id == self.active_project_pair_id
                and self.has_video and self.side_path == self.project.video_file(pair, "side")
                and self.up_path == self.project.video_file(pair, "top"))

    def _analysis_page_changed(self, index: int) -> None:
        if index == 1 and self._track_build_worker is not None:
            self._follow_track_build()
        if index == 2 and self.project is not None:
            self._sync_pair_selection()

    def _current_analysis_dataset_name(self) -> str:
        if self.project is not None:
            pair = next((entry for entry in self.project.pairs if entry.id == self.active_project_pair_id), None)
            if pair is not None:
                return pair.name
        if self.side_path is not None and self.up_path is not None:
            return f"{self.side_path.stem}_{self.up_path.stem}"
        return ""

    def _show_selected_project_track(self, selected_id) -> None:
        if self._track_build_thread is not None:
            return
        if (self._analysis_showing_build and selected_id == self.active_project_pair_id
                and self.track_samples and self._track_cache_key == self._track_build_key()):
            self.analysis_tab.set_loaded(self.has_video)
            return
        self._analysis_showing_build = False
        pair = next((entry for entry in self.project.pairs if entry.id == selected_id), None) if self.project else None
        try:
            path = self.project.csv_file(pair) if pair is not None and self.project.has_csv(pair) else None
            stat = path.stat() if path is not None else None
            key = (id(self.project), selected_id, self.active_project_pair_id, self.has_video, str(path) if path else None,
                   stat.st_mtime_ns if stat else None, stat.st_size if stat else None,
                   self._project_result_matches(pair) if pair is not None and path else None,
                   pair.result_provenance if pair is not None and path else None)
            if key == self._analysis_display_key:
                return
            self._analysis_display_key = key
            self._analysis_csv_path = None
            if path is None:
                self.analysis_tab.clear()
                if pair is not None:
                    self.analysis_tab.summary_label.setText(f"{pair.name}: no project track CSV. Open the pair and build track data.")
                self.analysis_tab.set_loaded(self.has_video and (pair is None or pair.id == self.active_project_pair_id))
                return
            samples = _read_track_samples(path)
            if not samples:
                raise ValueError("The CSV contains no coordinate rows.")
            settings = pair.result_settings if isinstance(pair.result_settings, dict) else {}
            saved_settings = settings.get("settings") if isinstance(settings.get("settings"), dict) else {}
            cage = saved_settings.get("cage_size_mm") or DEFAULT_CAGE_SIZE_MM
            self.analysis_tab.set_export_dataset_name(pair.name)
            self.analysis_tab.set_track_data(samples, dict(cage))
            self.analysis_tab.set_loaded(self.has_video and pair.id == self.active_project_pair_id)
            status = []
            if pair.result_provenance == "imported_unverified":
                status.append("imported; source unverified")
            quality = pair.result_settings.get("seed_quality", {}) if isinstance(pair.result_settings, dict) else {}
            if isinstance(quality, dict) and quality.get("lost"):
                status.append("selected animal lost; incomplete track")
            if isinstance(quality, dict) and quality.get("unresolved"):
                status.append("tracking unresolved: " + ", ".join(quality["unresolved"]))
            if isinstance(quality, dict) and quality.get("manual_resets"):
                status.append(f"manual restarts: {len(quality['manual_resets'])}; boundary steps excluded")
            if isinstance(quality, dict) and quality.get("automatic_reacquisitions"):
                status.append(f"automatic reacquisitions: {len(quality['automatic_reacquisitions'])}; verify identity")
            framewise = settings.get("framewise_quality")
            if settings.get("body_matching_version"):
                status.append(_body_matching_note(settings["body_matching_version"]))
            if settings.get("reviewed_body_edits"):
                status.append(f"{settings['reviewed_body_edits']} reviewed observations applied")
            if isinstance(framewise, dict):
                if (settings.get("mask") or {}).get("preset") == MARKERLESS:
                    status.append(_markerless_note(settings))
                elif not settings.get("body_matching_version"):
                    status.append("frame-by-frame; same-color background may be included; verify identity")
                if framewise.get("top_unavailable_frames"):
                    status.append(f"no synchronized TOP frame: {framewise['top_unavailable_frames']}")
            if isinstance(quality, dict) and quality.get("top_unavailable_frames"):
                status.append(f"no synchronized TOP frame: {quality['top_unavailable_frames']} SIDE frames")
            if isinstance(quality, dict) and isinstance(quality.get("observed"), dict):
                counts = ", ".join(f"{label} {count}/{quality.get('frame_count', '?')}" for label, count in quality["observed"].items())
                if counts:
                    status.append(f"matched coordinates: {counts}")
            if not self._project_result_matches(pair):
                status.append("settings changed since result")
            if not saved_settings.get("cage_size_mm"):
                status.append("default cage dimensions")
            details = f" · {'; '.join(status)}" if status else ""
            self.analysis_tab.summary_label.setText(f"{self.analysis_tab.summary_label.text()} · Project CSV{details}")
            self._analysis_csv_path = path
        except (OSError, ValueError, UnicodeError, csv.Error, sqlite3.Error) as exc:
            self._analysis_display_key = None
            self._analysis_csv_path = None
            self.analysis_tab.clear()
            self.analysis_tab.set_loaded(self.has_video and pair is not None and pair.id == self.active_project_pair_id)
            self.analysis_tab.summary_label.setText(f"Cannot load project CSV: {exc}")

    def _open_project_pair(self) -> None:
        pair = self._selected_project_pair()
        if pair is None:
            return
        if self._track_build_thread is not None:
            QMessageBox.information(self, "Tracking in progress", "Wait for tracking to finish first.")
            return
        self.active_project_pair_id = None
        try:
            side, top = self._project_io("Preparing embedded videos...", lambda: (self.project.video_file(pair, "side"), self.project.video_file(pair, "top")))
        except (OSError, ValueError, sqlite3.Error) as exc:
            QMessageBox.warning(self, "Cannot open video pair", str(exc))
            return
        previous_preset = self.mask_config.preset
        self._set_mask_preset(self._project_mask_preset(pair))
        self.load_video_pair("custom", side, top, use_fast_cache=False)
        if not self.has_video or self.side_path != side or self.up_path != top:
            self._set_mask_preset(previous_preset)
            return
        self.active_project_pair_id = pair.id
        if pair.settings is not None:
            self.pair_settings = VideoPairSettings.from_dict(pair.settings)
            self.pair_settings.side_path = str(side)
            self.pair_settings.up_path = str(top)
            self.pair_settings.key = video_pair_key(side, top)
            self._set_up_offset_spin(self.pair_settings.up_offset)
            self._rebuild_syncer()
            self._reset_coordinate_smoothing()
            self.refresh_frame()
        else:
            self._save_pair_settings()
            self.refresh_frame()
        self._sync_pair_selection()
        self.three_d_tabs.setCurrentIndex(1)

    @staticmethod
    def _project_mask_preset(pair) -> str:
        if pair.settings is not None:
            # Projects saved before the color selector tracked red and green.
            return pair.settings.get("mask_preset", "red + green")
        return MaskConfig().preset

    def _project_snapshot(self, pair) -> dict:
        settings = dict(pair.settings or {})
        if uses_top_planes(settings.get("roi_points", {})):
            settings.setdefault("lens_correction", True)
        if not settings.get("top_green_exclusions"):
            settings.pop("top_green_exclusions", None)
        if not settings.get("subject_seeds"):
            settings.pop("subject_seeds", None)
        if not settings.get("subject_seeds_invalid"):
            settings.pop("subject_seeds_invalid", None)
        for key in ("updated_at", "side_path", "up_path", "key", "mask_preset"):
            settings.pop(key, None)
        mask = self.mask_config.to_dict()
        mask["preset"] = self._project_mask_preset(pair)
        return {"settings": settings, "mask": mask}

    def _restore_project_pair_settings(self) -> None:
        pair = self._selected_project_pair()
        if pair is None:
            return
        if self._track_build_thread is not None:
            QMessageBox.information(self, "Tracking in progress", "Wait for tracking to finish or cancel it first.")
            return
        if pair.id != self.active_project_pair_id or not self.has_video:
            QMessageBox.information(self, "Open the pair", "Open the selected pair before restoring its settings.")
            return
        candidates = [setting for setting in self.settings_store.pairs.values()
                      if Path(setting.side_path).name == Path(pair.side_path).name
                      and Path(setting.up_path).name == Path(pair.top_path).name
                      and not calibration_problem(setting.roi_points)
                      and Path(setting.side_path).is_file() and Path(setting.up_path).is_file()]
        if not candidates:
            QMessageBox.information(self, "No previous settings", "No matching saved settings and original videos were found. Set the ROIs manually in Tracking > Settings.")
            return

        def find_matching_settings():
            def digest(path):
                result = hashlib.sha256()
                with Path(path).open("rb") as stream:
                    for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                        result.update(block)
                return result.digest()
            current = (digest(self.side_path), digest(self.up_path))
            for candidate in sorted(candidates, key=lambda value: value.updated_at, reverse=True):
                if (digest(candidate.side_path), digest(candidate.up_path)) == current:
                    return candidate
            return None

        try:
            candidate = self._project_io("Checking that videos match previous settings...", find_matching_settings)
        except OSError as exc:
            QMessageBox.warning(self, "Could not check videos", str(exc))
            return
        if candidate is None:
            QMessageBox.warning(self, "Videos do not match", "The original videos do not match this project pair. Set the ROIs manually.")
            return
        if QMessageBox.question(self, "Restore settings?", "Identical previous videos were found. Restore their ROIs, synchronization, cage size and interpolation settings? Check them before tracking.") != QMessageBox.StandardButton.Yes:
            return
        self.pair_settings = VideoPairSettings.from_dict(candidate.to_dict())
        self.pair_settings.key = video_pair_key(self.side_path, self.up_path)
        self.pair_settings.side_path = str(self.side_path)
        self.pair_settings.up_path = str(self.up_path)
        self._set_up_offset_spin(self.pair_settings.up_offset)
        self._rebuild_syncer()
        self._reset_coordinate_smoothing()
        self._clear_track_data()
        self._save_pair_settings()
        self.refresh_frame()
        QMessageBox.information(self, "Settings restored", "Previous settings were restored. Check synchronization and ROIs, then build track data again.")

    def _import_project_csv(self) -> None:
        pair = self._selected_project_pair()
        if pair is None:
            return
        if self._track_build_thread is not None:
            QMessageBox.information(self, "Tracking in progress", "Wait for tracking to finish first.")
            return
        path, _ = QFileDialog.getOpenFileName(self, "Import track CSV", str(PROJECT_ROOT), "CSV (*.csv)")
        if not path:
            return
        try:
            tracks = _read_track_csv(Path(path))
            if not tracks:
                raise ValueError("The CSV contains no coordinate rows.")
        except (OSError, ValueError, UnicodeError, csv.Error) as exc:
            QMessageBox.warning(self, "Cannot import CSV", str(exc))
            return
        warning = (f"Link this CSV to '{pair.name}'?\n\nThe CSV does not identify its source videos or ROI settings. "
                   "Confirm it belongs to this pair; its origin will be marked unverified.")
        if self.project.has_csv(pair):
            warning += "\n\nThe existing project result for this pair will be replaced."
        if QMessageBox.question(self, "Import track CSV?", warning) != QMessageBox.StandardButton.Yes:
            return
        target = self.project.csv_file(pair)
        previous_result, previous_provenance = pair.result_settings, pair.result_provenance
        temporary = None
        committed = False
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, prefix="track_import_", suffix=".tmp", delete=False) as temp:
                temporary = Path(temp.name)
            shutil.copyfile(path, temporary)
            pair.result_settings = self._project_snapshot(pair)
            pair.result_provenance = "imported_unverified"
            if self.project.bundled:
                self.project.store_csv(pair, temporary)
                committed = True
            temporary.replace(target)
            if not self.project.bundled:
                self.project.save()
            self._analysis_showing_build = False
            self._analysis_display_key = None
            self._refresh_project()
            QMessageBox.information(self, "CSV imported", "The CSV is linked to the selected pair. Its video and settings could not be verified.")
        except (OSError, ValueError, sqlite3.Error) as exc:
            if committed:
                target.unlink(missing_ok=True)
            else:
                pair.result_settings, pair.result_provenance = previous_result, previous_provenance
            QMessageBox.warning(self, "Import failed", str(exc))
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def _export_project_csv(self) -> None:
        pair = self._selected_project_pair()
        if pair is None:
            return
        if not self.project.has_csv(pair):
            QMessageBox.information(self, "No track CSV", "Track this pair first.")
            return
        if not self._project_result_matches(pair):
            QMessageBox.warning(self, "Settings changed", "This CSV was generated with different settings. Retrack this pair before exporting.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export track CSV", str(PROJECT_ROOT / f"{pair.id}.csv"), "CSV (*.csv)")
        if not path:
            return
        try:
            source = self.project.csv_file(pair)
            destination = Path(path)
            if source.resolve() == destination.resolve():
                return
            if destination.exists() and QMessageBox.question(self, "Replace CSV?", f"Replace the existing file?\n{destination}") != QMessageBox.StandardButton.Yes:
                return
            shutil.copyfile(source, destination)
        except (OSError, ValueError, sqlite3.Error) as exc:
            QMessageBox.warning(self, "Export failed", str(exc))

    def _project_result_matches(self, pair, *, for_comparison: bool = False) -> bool:
        current_settings = pair.settings or {}
        raw_seeds = current_settings.get("subject_seeds", {})
        if self._project_mask_preset(pair) != MARKERLESS and (
                current_settings.get("subject_seeds_invalid") or (raw_seeds != {} and not _normalize_subject_seeds(raw_seeds))):
            return False
        previous = pair.result_settings
        if not isinstance(previous, dict) or not isinstance(previous.get("settings"), dict):
            return False
        settings = dict(previous["settings"])
        if uses_top_planes(settings.get("roi_points", {})):
            # Stereo tracks saved before this option used uncorrected pixels.
            settings.setdefault("lens_correction", False)
        if not settings.get("top_green_exclusions"):
            settings.pop("top_green_exclusions", None)
        if not settings.get("subject_seeds"):
            settings.pop("subject_seeds", None)
        if not settings.get("subject_seeds_invalid"):
            settings.pop("subject_seeds_invalid", None)
        for key in ("updated_at", "side_path", "up_path", "key"):
            settings.pop(key, None)
        snapshot = self._project_snapshot(pair)
        if for_comparison:
            # Project Analysis reads saved 3D coordinates without reprojecting pixels.
            for key in ("lens_correction", "lens_profiles"):
                settings.pop(key, None)
                snapshot["settings"].pop(key, None)
        old_mask = previous.get("mask")
        if not isinstance(old_mask, dict):
            return False
        modes = (old_mask.get("component_mode"), snapshot["mask"]["component_mode"])
        if pair.result_provenance == "imported_unverified" or (raw_seeds and "body_center" not in modes):
            # Older grouping rules affected only unseeded tracking. Body-center
            # measurement also changes seeded coordinates and resume eligibility.
            old_mask = {**old_mask, "component_mode": snapshot["mask"]["component_mode"]}
        return {"settings": settings, "mask": old_mask} == snapshot

    def _refresh_project(self) -> None:
        selected_row = self.project_table.currentRow()
        selected_column = self.project_table.currentColumn()
        self.project_table.blockSignals(True)
        self.project_table.setRowCount(0)
        if self.project is None:
            self.project_pair_count.clear()
            self.project_label.setText("No project open")
            self.project_label.setToolTip("")
            self.project_table.blockSignals(False)
            self.project_analysis.clear_project()
            self.analysis_tab.set_export_project(None)
            return
        self.project_label.setText(self.project.name)
        self.project_label.setToolTip(str(self.project.path))
        pair_count = len(self.project.pairs)
        self.project_pair_count.setText(f"{pair_count} video pair{'s' if pair_count != 1 else ''}")
        entries = []
        has_tracks = False
        for row, pair in enumerate(self.project.pairs):
            self.project_table.insertRow(row)
            exists = self.project.has_csv(pair)
            has_tracks |= exists
            comparable = exists and self._project_result_matches(pair, for_comparison=True)
            quality = pair.result_settings.get("seed_quality", {}) if isinstance(pair.result_settings, dict) else {}
            framewise = pair.result_settings.get("framewise_quality") if isinstance(pair.result_settings, dict) else None
            if isinstance(framewise, dict):
                quality = framewise
            lost = bool(quality.get("lost")) if isinstance(quality, dict) else False
            unresolved = bool(quality.get("unresolved")) if isinstance(quality, dict) else False
            observed = quality.get("observed", {}) if isinstance(quality, dict) else {}
            observed = observed if isinstance(observed, dict) else {}
            empty_track = any(isinstance(count, int) and count == 0 for count in observed.values())
            total = quality.get("frame_count") if isinstance(quality, dict) else None
            quality_notes = []
            if isinstance(total, int) and total > 0 and any(isinstance(count, int) and count < total for count in observed.values()):
                quality_notes.append("Matched coordinates: " + ", ".join(f"{label} {count:,}/{total:,}" for label, count in observed.items() if isinstance(count, int)))
            body_version = (pair.result_settings or {}).get("body_matching_version")
            if body_version:
                quality_notes.append(_body_matching_note(body_version) + ". Verify identity.")
                if (pair.result_settings or {}).get("reviewed_body_edits"):
                    quality_notes.append(f"{pair.result_settings['reviewed_body_edits']} reviewed observations applied.")
            elif isinstance(framewise, dict) and (pair.result_settings.get("mask") or {}).get("preset") == MARKERLESS:
                quality_notes.append(_markerless_note(pair.result_settings))
            elif isinstance(framewise, dict):
                quality_notes.append("Frame-by-frame masks may include same-color background. Rebuild for body candidate matching.")
            include_csv = comparable and not lost and not unresolved and not empty_track
            if include_csv:
                self.project.csv_file(pair)
            if isinstance(quality, dict) and quality.get("manual_resets"):
                quality_notes.append("Movement excludes steps across manual restarts.")
            if isinstance(quality, dict) and quality.get("automatic_reacquisitions"):
                quality_notes.append(f"Automatic reacquisitions: {len(quality['automatic_reacquisitions'])}. Verify identity.")
            if isinstance(quality, dict) and quality.get("top_unavailable_frames"):
                quality_notes.append(f"{quality['top_unavailable_frames']} SIDE frames have no TOP frame.")
            if not exists:
                status, result = "Not tracked", "No track CSV is saved for this video pair."
            elif not comparable:
                status, result = "Settings changed", "Retrack this pair to compare results using the current settings."
            elif lost:
                status, result = "Excluded", "The selected animal was lost. This pair is excluded from comparison."
            elif unresolved:
                status, result = "Excluded", "The selected animal could not be resolved. This pair is excluded from comparison."
            elif empty_track:
                status, result = "Excluded", "The selected animal has no coordinates. This pair is excluded from comparison."
            elif pair.result_provenance == "imported_unverified":
                status, result = "Imported · unverified", "The track CSV was imported. Its source videos and settings have not been verified."
            elif not self._project_result_matches(pair):
                status, result = "Saved track", "Project Analysis uses the saved coordinates. Retrack to apply the current lens settings."
            else:
                status, result = ("Ready · review" if quality_notes else "Ready"), "Track CSV matches the saved settings."
            for col, value in enumerate([pair.name, pair.condition, pair.subject, pair.subject_green, pair.subject_yellow, status]):
                item = QTableWidgetItem(value)
                item.setToolTip(value)
                if col == 5:
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    item.setToolTip("\n\n".join([result, *quality_notes]))
                self.project_table.setItem(row, col, item)
            entries.append({"id": pair.id, "name": pair.name, "condition": pair.condition, "subject": pair.subject, "subject_green": pair.subject_green, "subject_yellow": pair.subject_yellow, "csv_path": pair.csv_path if include_csv else "", "result_provenance": pair.result_provenance, "result_status": result, "quality_note": " ".join(quality_notes)})
        if 0 <= selected_row < self.project_table.rowCount():
            self.project_table.setCurrentCell(selected_row, max(0, selected_column))
        self.project_table.blockSignals(False)
        self.analysis_tab.set_export_project(self.project if has_tracks else None)
        self._sync_pair_selection()
        self.project_analysis.set_project(entries, self.project.analysis_dir, self.project.path)

    def _project_item_changed(self, item) -> None:
        if self.project is None or item.row() >= len(self.project.pairs) or item.column() > 4:
            return
        pair = self.project.pairs[item.row()]
        value = item.text().strip()
        field = ("name", "condition", "subject", "subject_green", "subject_yellow")[item.column()]
        previous = getattr(pair, field)
        setattr(pair, field, previous if field == "name" and not value else value)
        try:
            self.project.save()
        except (OSError, sqlite3.Error) as exc:
            setattr(pair, field, previous)
            QMessageBox.warning(self, "Project save failed", str(exc))
        self._refresh_project()

    def _track_project_pair(self) -> None:
        pair = self._selected_project_pair()
        if pair is None:
            return
        if self._track_build_thread is not None:
            QMessageBox.information(self, "Tracking in progress", "Wait for tracking to finish first.")
            return
        if not self._is_open_project_pair(pair):
            QMessageBox.information(self, "Open the pair", "Open the selected pair and check its settings first.")
            return
        if not self._require_color_tracking():
            return
        problem = calibration_problem(self.pair_settings.roi_points if self.pair_settings else {})
        if problem:
            QMessageBox.warning(self, "Coordinate guides", problem)
            return
        target = self.project.csv_file(pair)
        if self.project.has_csv(pair) and QMessageBox.question(self, "Replace track CSV?", f"A track CSV already exists for this pair. Replace it?\n{pair.name}") != QMessageBox.StandardButton.Yes:
            return
        self._save_pair_settings()
        self.pending_project_pair_id = pair.id
        self.build_track_data()
        if self._track_build_thread is None and self.track_samples and self._track_cache_key == self._track_build_key():
            self._save_project_track()
        elif self._track_build_thread is None:
            self.pending_project_pair_id = None

    def _start_project_batch(self) -> None:
        if self.project is None or self._track_build_thread is not None or self._project_batch_running:
            QMessageBox.information(self, "Batch unavailable", "Open a project and wait for the current tracking job to finish.")
            return
        self._project_batch = []
        skipped = 0
        for pair in self.project.pairs:
            rois = (pair.settings or {}).get("roi_points", {})
            ready = self._project_mask_preset(pair) != MASK_OFF and not calibration_problem(rois)
            videos_available = self.project.bundled or (Path(pair.side_path).is_file() and Path(pair.top_path).is_file())
            if ready and videos_available and not self.project.has_csv(pair):
                self._project_batch.append(pair.id)
            else:
                skipped += 1
        if not self._project_batch:
            QMessageBox.information(self, "No configured pairs", "Batch tracking requires untracked pairs with a tracking mode, saved ROIs, and available videos.")
            return
        self._project_batch_running = True
        self.status_label.setText(f"Batch: {len(self._project_batch)} pairs queued, {skipped} skipped.")
        self._run_next_project_pair()

    def _stop_project_batch(self) -> None:
        self._project_batch = []
        self._project_batch_running = False
        self.status_label.setText("Batch stopped. A running pair will finish and save.")

    def _run_next_project_pair(self) -> None:
        if not self._project_batch_running:
            return
        if not self._project_batch:
            self._project_batch_running = False
            self.status_label.setText("Project batch finished.")
            return
        pair_id = self._project_batch.pop(0)
        row = next((i for i, pair in enumerate(self.project.pairs) if pair.id == pair_id), -1)
        if row < 0:
            self._stop_project_batch()
            return
        self.project_table.selectRow(row)
        self._open_project_pair()
        if self.active_project_pair_id != pair_id or not self.has_video:
            self._stop_project_batch()
            return
        self._track_project_pair()
        if self._track_build_thread is None:
            self._stop_project_batch()

    def _save_project_track(self) -> bool:
        pending = self.pending_project_pair_id
        self.pending_project_pair_id = None
        if self.project is None or pending is None or pending != self.active_project_pair_id or not self.track_samples:
            return False
        pair = next((entry for entry in self.project.pairs if entry.id == pending), None)
        if pair is None or self.side_path != self.project.video_file(pair, "side") or self.up_path != self.project.video_file(pair, "top"):
            return False
        committed = False
        try:
            target = self.project.csv_file(pair)
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, prefix="track_", suffix=".tmp", delete=False) as temp:
                temporary = Path(temp.name)
            previous_result = pair.result_settings
            previous_provenance = pair.result_provenance
            try:
                export_track_csv(temporary, self.track_samples)
                pair.result_settings = self._project_snapshot(pair)
                if self.mask_config.preset == MARKERLESS:
                    pair.result_settings["markerless_version"] = MARKERLESS_VERSION
                elif self.mask_config.component_mode == "body_center":
                    pair.result_settings["body_matching_version"] = BODY_MATCHING_VERSION
                if self._last_seed_quality is not None:
                    pair.result_settings["seed_quality"] = self._last_seed_quality
                elif not self.pair_settings.subject_seeds or self.mask_config.preset == MARKERLESS:
                    worker = self._track_build_worker
                    pair.result_settings["framewise_quality"] = {
                        "frame_count": self.frame_count,
                        "processed_frames": worker.processed_frames if worker is not None else self.frame_count,
                        "observed": {label: sum(sample.label == label for sample in self.track_samples)
                                     for label in {sample.label for sample in self.track_samples}},
                        "top_unavailable_frames": (worker.top_unavailable_count if worker is not None else
                                                   sum(self.syncer.side_to_up_if_available(frame) is None
                                                       for frame in range(self.frame_count))),
                    }
                pair.result_provenance = "generated"
                if self.project.bundled:
                    expected = self._pending_resume["fingerprint"] if self._pending_resume is not None else None
                    self.project.store_csv(pair, temporary, expected_fingerprint=expected)
                    committed = True
                temporary.replace(target)
                if not self.project.bundled:
                    self.project.save()
            except Exception:
                if committed:
                    try:
                        target.unlink(missing_ok=True)
                    except OSError:
                        pass
                else:
                    pair.result_settings = previous_result
                    pair.result_provenance = previous_provenance
                raise
            finally:
                temporary.unlink(missing_ok=True)
            self._refresh_project()
            self.status_label.setText(f"Project track saved: {pair.name}")
            return True
        except (OSError, ValueError, sqlite3.Error) as exc:
            self._project_batch = []
            self._project_batch_running = False
            if committed:
                QMessageBox.warning(self, "Project saved; reopen it", f"The result was saved, but the local cache could not be refreshed. Reopen the project.\n\n{exc}")
            else:
                suffix = "\n\nThe project will be closed to avoid overwriting newer data. Reopen it before continuing." if self._pending_resume is not None else ""
                QMessageBox.warning(self, "Project save failed", str(exc) + suffix)
            return False

    def _mode_title(self, title: str) -> QLabel:
        label = QLabel(title)
        font = label.font()
        font.setPointSize(11)
        font.setBold(True)
        label.setFont(font)
        return label

    def _show_quick_guide(self) -> None:
        if self.mode_stack.currentWidget() is self.three_d_mode_widget:
            title = "3D Tracking"
            guide = ("1. Load a SIDE/TOP video pair.\n"
                     "2. Align the views using the offset or anchors.\n"
                     "3. Open Settings and mark SIDE front/back and TOP ceiling/floor.\n"
                     "4. Choose mask colors or Markerless (Single) for one unmarked animal in a fixed scene.\n"
                     "5. In Pair Analysis, select a project pair to view its saved CSV. If no CSV is available, open the pair and select Build Track Data.\n\n"
                     "If color tracking stops, choose Animals > Go to last matched frame, then Animals > Reselect & resume here.\n\n"
                     "Check detection and synchronization before interpreting results. "
                     "See README.md for ROI point order.")
        else:
            title = "2D Pose"
            guide = ("1. Add pose CSV files in the Data tab.\n"
                     "2. Check the linked video, skeleton, confidence, and ROI.\n"
                     "3. Enter a condition and, for single-track data, a subject ID.\n"
                     "4. In Analysis > Movement and position, assign datasets to groups. Select Paired t-test "
                     "and a reference group to compare matching Subject IDs.\n"
                     "5. Open Results & Compare to inspect and export track summaries.\n\n"
                     "For comparisons, match frame rates and recording durations. Pixel measurements also need comparable camera scales. "
                     "ROI% expresses each axis relative to its ROI.\n\n"
                     "Movement uses consecutive retained frames, including interpolated positions. "
                     "Paired tests use one mean per subject and group. Holm p adjusts for all valid group comparisons. "
                     "See README.md for details.")
        QMessageBox.information(self, f"{title} — Quick Guide", guide)

    def _show_mode_select(self) -> None:
        self.mode_stack.setCurrentWidget(self.mode_select_widget)

    def _show_3d_mode(self) -> None:
        self.mode_stack.setCurrentWidget(self.three_d_mode_widget)

    def _open_pose_session(self) -> QSettings:
        # Both launchers share the pose configuration, even under different Windows profiles.
        path = self.pose_mode.data_tab.settings_store.path.with_name("marmoset_pose_session.ini")
        settings = QSettings(str(path), QSettings.Format.IniFormat)
        if not settings.isWritable():
            return self.session_settings
        # Import once. An intentionally cleared local list must stay empty.
        if not settings.contains("pose/resume") and self.session_settings.contains("pose/resume"):
            for key in ("pose/csvPaths", "pose/currentCsv", "pose/groups", "pose/resume",
                        "pose/projectName", "pose/displayNames"):
                if self.session_settings.contains(key):
                    settings.setValue(key, self.session_settings.value(key))
            settings.sync()
        return settings

    def _show_2d_mode(self) -> None:
        self.mode_stack.setCurrentWidget(self.pose_mode)
        if not self._pose_session_loaded:
            tab = self.pose_mode.data_tab
            groups = self.pose_mode.analysis_tab.group_panel
            self.pose_mode.project_name.setText(self.pose_session.value("pose/projectName", ""))
            groups.restore_session(self.pose_session)
            tab.restore_session(self.pose_session)
            self._pose_session_loaded = True
            # Save the restored selection once all background reads have finished.
            tab.records_changed.connect(self._save_pose_session)
            tab.restoring_changed.connect(self._save_pose_session)
            tab.display_name_changed.connect(self._save_pose_session)
            self.pose_mode.project_name.editingFinished.connect(self._save_pose_session)
            tab.table.itemSelectionChanged.connect(self._save_pose_session)
            groups.changed.connect(self._save_pose_session)
            self.mode_stack.currentChanged.connect(self._save_pose_session)
            self._save_pose_session()

    def _save_pose_session(self) -> None:
        self.pose_session.setValue("pose/projectName", self.pose_mode.project_name.text().strip())
        if not self.pose_mode.data_tab.restoring:
            self.pose_mode.data_tab.save_session(self.pose_session)
            self.pose_mode.analysis_tab.group_panel.save_session(self.pose_session)
        self.pose_session.setValue("pose/resume", self.mode_stack.currentWidget() is self.pose_mode)
        self.pose_session.sync()

    def _tracking_widget(self) -> QWidget:
        page = QWidget()
        page.setObjectName("trackingWorkspace")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(6)

        sources = QHBoxLayout()
        sources.addWidget(self.open_pair_button)
        sources.addStretch(1)
        sources.addWidget(QLabel("Project pair"))
        self.tracking_pair_combo = QComboBox()
        self.tracking_pair_combo.addItem("No project open", None)
        self.tracking_pair_combo.setEnabled(False)
        self.tracking_pair_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.tracking_pair_combo.setMinimumContentsLength(15)
        self.tracking_pair_combo.currentIndexChanged.connect(self._pair_combo_changed)
        self.tracking_pair_combo.setMaximumWidth(300)
        sources.addWidget(self.tracking_pair_combo, 1)
        self.project_actions_button = self._project_actions_button()
        self.project_actions_button.setEnabled(False)
        sources.addWidget(self.project_actions_button)
        sources.addWidget(self.settings_button)
        layout.addLayout(sources)

        tools = QHBoxLayout()
        title = QLabel("Detections")
        title.setObjectName("detectionTitle")
        tools.addWidget(title)
        tools.addStretch()
        tools.addWidget(self.overlay_check)
        tools.addWidget(QLabel("Mask"))
        tools.addWidget(self.mask_preset_combo)
        self.animals_button = QPushButton("Animals")
        animals = QMenu(self.animals_button)
        animals.addAction(self.seed_action)
        animals.addAction(self.clear_seed_action)
        animals.addAction(self.exclusion_action)
        animals.addSeparator()
        animals.addAction(self.last_matched_action)
        animals.addAction(self.resume_action)
        self.animals_button.setMenu(animals)
        tools.addWidget(self.animals_button)
        tools.addWidget(self.coordinate_button)
        self.export_button = QPushButton("Export")
        exports = QMenu(self.export_button)
        exports.addAction("Current detections CSV...", self.export_current_detections)
        exports.addAction("Sync map CSV...", self.export_sync_map)
        exports.addAction("Settings JSON...", self.export_settings)
        self.export_button.setMenu(exports)
        tools.addWidget(self.export_button)

        right = QWidget()
        inspection = QVBoxLayout(right)
        inspection.setContentsMargins(0, 0, 0, 0)
        inspection.setSpacing(4)
        inspection.addWidget(self.up_panel, 1)
        inspection.addLayout(tools)
        inspection.addWidget(self.table)
        inspection.addWidget(self.seed_label)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self.side_panel)
        splitter.addWidget(right)
        splitter.setSizes([440, 800])
        layout.addWidget(splitter, 1)
        layout.addLayout(self._transport_layout())

        status = QHBoxLayout()
        status.addWidget(self.status_label, 2)
        self.tracking_pair_label = QLabel()
        self.tracking_pair_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.tracking_pair_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.tracking_pair_label.hide()
        status.addWidget(self.tracking_pair_label, 1)
        layout.addLayout(status)
        page.setStyleSheet(TRACKING_STYLE)
        return page

    def _project_actions_button(self) -> QPushButton:
        button = QPushButton("Project actions")
        menu = QMenu(button)
        open_pair = menu.addAction("Open selected pair", self._open_project_pair)
        restore = menu.addAction("Restore previous settings", self._restore_project_pair_settings)
        track = menu.addAction("Track open pair && save CSV", self._track_project_pair)
        menu.addSeparator()
        batch = menu.addAction("Track configured pairs", self._start_project_batch)
        stop = menu.addAction("Stop batch", self._stop_project_batch)

        def update_actions():
            selected = self.tracking_pair_combo.currentData()
            idle = self._track_build_thread is None and not self._project_batch_running and self.proxy_process is None
            pairs = self.project.pairs if self.project is not None else []
            pair = next((entry for entry in pairs if entry.id == selected), None)
            is_open = idle and self._is_open_project_pair(pair)
            open_pair.setEnabled(idle and pair is not None)
            restore.setEnabled(is_open)
            track.setEnabled(is_open)
            batch.setEnabled(idle and bool(pairs))
            stop.setEnabled(self._project_batch_running)

        menu.aboutToShow.connect(update_actions)
        button.setMenu(menu)
        return button

    def _transport_layout(self) -> QHBoxLayout:
        transport = QHBoxLayout()
        for button in [self.back_15_button, self.prev_button, self.play_button, self.cancel_build_button, self.next_button, self.forward_15_button]:
            transport.addWidget(button)
        transport.addSpacing(8)
        transport.addWidget(QLabel("SIDE frame"))
        transport.addWidget(self.frame_spin)
        transport.addWidget(self.frame_slider, 1)
        transport.addSpacing(8)
        transport.addWidget(QLabel("TOP offset"))
        transport.addWidget(self.up_offset_spin)
        transport.addWidget(self.add_anchor_button)
        transport.addWidget(self.clear_anchors_button)
        transport.addWidget(self.anchor_label)
        return transport

    def _bind_events(self) -> None:
        self.open_pair_button.clicked.connect(self.open_pair_dialog)
        self.frame_slider.valueChanged.connect(self.set_frame)
        self.frame_spin.valueChanged.connect(self.set_frame)
        self.up_offset_spin.valueChanged.connect(self._up_offset_changed)
        self.back_15_button.clicked.connect(lambda: self.set_frame(self.current_frame - 15))
        self.prev_button.clicked.connect(lambda: self.set_frame(self.current_frame - 1))
        self.play_button.clicked.connect(self.toggle_play)
        self.next_button.clicked.connect(lambda: self.set_frame(self.current_frame + 1))
        self.forward_15_button.clicked.connect(lambda: self.set_frame(self.current_frame + 15))
        self.add_anchor_button.clicked.connect(self.add_sync_anchor)
        self.clear_anchors_button.clicked.connect(self.clear_sync_anchors)
        self.overlay_check.stateChanged.connect(lambda _state: self.refresh_frame())
        self.mask_preset_combo.currentIndexChanged.connect(self._mask_preset_changed)
        self.exclusion_action.triggered.connect(self._edit_top_green_exclusions)
        self.seed_action.triggered.connect(self._select_initial_animals)
        self.last_matched_action.triggered.connect(self._go_to_last_matched_frame)
        self.resume_action.triggered.connect(self._resume_from_current_frame)
        self.clear_seed_action.triggered.connect(self._clear_initial_animals)
        self.coordinate_button.clicked.connect(self.show_coordinates)
        self.settings_button.clicked.connect(self.show_project_settings)

    def _build_menu(self) -> None:
        mode_select_action = QAction("Mode Select", self)
        mode_select_action.triggered.connect(self._show_mode_select)
        mode_3d_action = QAction("3D Tracking Mode", self)
        mode_3d_action.triggered.connect(self._show_3d_mode)
        mode_2d_action = QAction("2D Pose Mode", self)
        mode_2d_action.triggered.connect(self._show_2d_mode)
        load_labeled_action = QAction("Load Labeled Preset", self)
        load_labeled_action.setShortcut(QKeySequence("Ctrl+L"))
        load_labeled_action.triggered.connect(lambda: self.load_preset("labeled"))
        load_raw_action = QAction("Load Raw Preset", self)
        load_raw_action.triggered.connect(lambda: self.load_preset("raw"))
        open_pair_action = QAction("Open Video Pair...", self)
        open_pair_action.setShortcut(QKeySequence("Ctrl+O"))
        open_pair_action.triggered.connect(self.open_pair_dialog)
        self.video_load_actions = (load_labeled_action, load_raw_action, open_pair_action)
        settings_action = QAction("Project Settings...", self)
        settings_action.triggered.connect(self.show_project_settings)
        export_action = QAction("Export Current CSV", self)
        export_action.setShortcut(QKeySequence("Ctrl+E"))
        export_action.triggered.connect(self.export_current_detections)
        pose_open = QAction("Add pose CSVs...", self)
        pose_open.setShortcut(QKeySequence.StandardKey.Open)
        pose_open.triggered.connect(self.pose_mode.data_tab.open_pose_csvs)
        pose_export = QAction("Export all 2D track summaries...", self)
        pose_export.setShortcut(QKeySequence("Ctrl+E"))
        pose_summary = self.pose_mode.analysis_tab.summary_panel
        pose_export.triggered.connect(pose_summary.export_csv)
        quit_action = QAction("Quit", self)
        quit_action.setShortcut(QKeySequence.StandardKey.Quit)
        quit_action.triggered.connect(self.close)
        mode_menu = self.menuBar().addMenu("Mode")
        mode_menu.addAction(mode_select_action)
        mode_menu.addAction(mode_3d_action)
        mode_menu.addAction(mode_2d_action)
        file_menu = self.menuBar().addMenu("File")
        file_menu.addAction(load_labeled_action)
        file_menu.addAction(load_raw_action)
        file_menu.addAction(open_pair_action)
        file_menu.addAction(settings_action)
        file_menu.addAction(pose_open)
        file_menu.addSeparator()
        file_menu.addAction(export_action)
        file_menu.addAction(pose_export)
        file_menu.addSeparator()
        file_menu.addAction(quit_action)
        help_menu = self.menuBar().addMenu("&Help")
        guide_action = help_menu.addAction("Quick Guide", self._show_quick_guide)
        guide_action.setShortcut(QKeySequence("F1"))

        def update_file_actions():
            in_pose = self.mode_stack.currentWidget() is self.pose_mode
            guide_action.setEnabled(self.mode_stack.currentWidget() is not self.mode_select_widget)
            for action in (load_labeled_action, load_raw_action, open_pair_action, settings_action, export_action):
                action.setVisible(not in_pose)
            pose_open.setVisible(in_pose)
            pose_open.setEnabled(not self.pose_mode.data_tab.restoring)
            pose_export.setVisible(in_pose)
            pose_export.setEnabled(not self.pose_mode.data_tab.restoring and bool(pose_summary.rows))

        self.mode_stack.currentChanged.connect(update_file_actions)
        self.pose_mode.data_tab.records_changed.connect(update_file_actions)
        self.pose_mode.data_tab.restoring_changed.connect(update_file_actions)
        update_file_actions()

    @property
    def current_frame(self) -> int:
        return int(self.frame_spin.value())

    @property
    def current_up_frame(self) -> int:
        if not self.has_video:
            return 0
        return self.syncer.side_to_up(self.current_frame)

    @property
    def has_video(self) -> bool:
        return self.side_reader is not None and self.up_reader is not None

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if hasattr(self, "mode_stack") and self.mode_stack.currentWidget() is not self.three_d_mode_widget:
            super().keyPressEvent(event)
            return
        if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Up):
            self.set_frame(self.current_frame - 1)
        elif event.key() in (Qt.Key.Key_Right, Qt.Key.Key_Down):
            self.set_frame(self.current_frame + 1)
        elif event.key() == Qt.Key.Key_Space:
            self.toggle_play()
        else:
            super().keyPressEvent(event)

    def load_preset(self, source_name: str) -> None:
        if source_name not in VIDEO_SOURCES:
            QMessageBox.warning(self, "Unknown preset", f"Unknown video preset: {source_name}")
            return
        source = VIDEO_SOURCES[source_name]
        if not source["side"].is_file() or not source["up"].is_file():
            QMessageBox.warning(self, "Preset videos unavailable", "Use Open Video Pair... to select your SIDE and TOP videos.")
            return
        self._show_3d_mode()
        self.load_video_pair(source_name, source["side"], source["up"])

    def open_pair_dialog(self) -> None:
        video_filter = "Video files (*.mp4 *.avi *.mov *.mkv);;All files (*)"
        side_path, _ = QFileDialog.getOpenFileName(self, "Select SIDE video", str(PROJECT_ROOT), video_filter)
        if not side_path:
            return
        up_path, _ = QFileDialog.getOpenFileName(self, "Select TOP/UP video", str(Path(side_path).parent), video_filter)
        if not up_path:
            return
        self._show_3d_mode()
        self.load_video_pair("custom", Path(side_path), Path(up_path))

    def load_video_pair(self, source_name: str, side_path: Path, up_path: Path, use_fast_cache: bool = True) -> None:
        side_path = Path(side_path)
        up_path = Path(up_path)
        if use_fast_cache and self._start_fast_cache_build_if_needed(source_name, side_path, up_path):
            return

        self.timer.stop()
        self.play_button.setText("Play")
        target_frame = max(0, min(self.current_frame, self.frame_count - 1)) if self.frame_count else 0
        self._release_readers()
        side_read_path = read_path_for(side_path)
        up_read_path = read_path_for(up_path)
        side_reader: VideoReader | None = None
        up_reader: VideoReader | None = None
        try:
            side_reader = VideoReader(side_read_path)
            up_reader = VideoReader(up_read_path)
        except Exception as exc:
            if side_reader is not None:
                side_reader.release()
            if up_reader is not None:
                up_reader.release()
            QMessageBox.critical(self, "Video load failed", str(exc))
            self._set_loaded_state(False)
            return

        if side_reader.frame_count <= 0 or up_reader.frame_count <= 0:
            side_reader.release()
            up_reader.release()
            QMessageBox.critical(self, "Video load failed", "Loaded video pair does not contain readable frames.")
            self._set_loaded_state(False)
            return

        self.source_name = source_name
        self.side_path = side_path
        self.up_path = up_path
        self.side_read_path = side_read_path
        self.up_read_path = up_read_path
        self.side_reader = side_reader
        self.up_reader = up_reader
        for panel, path in ((self.side_panel, side_path), (self.up_panel, up_path)):
            panel.source_label.setText(path.name)
            panel.source_label.setToolTip(str(path))
        fps = side_reader.fps if 0 < side_reader.fps <= 240 else FPS
        self.timer.setInterval(max(1, round(1000 / fps)))
        self.frame_count = side_reader.frame_count
        self.pair_settings = self.settings_store.get_pair(source_name, self.side_path, self.up_path)
        self._set_up_offset_spin(self.pair_settings.up_offset)
        self._rebuild_syncer()
        self._set_frame_range(self.frame_count)
        self._set_loaded_state(True)
        self.set_frame(target_frame)
        self._sync_pair_selection()

    def _release_readers(self) -> None:
        self._body_window = None
        self._body_window_key = None
        self.detector.backgrounds = {}
        if self.side_reader is not None:
            self.side_reader.release()
        if self.up_reader is not None:
            self.up_reader.release()
        self.side_reader = None
        self.up_reader = None
        self.pair_settings = None
        self.side_path = None
        self.up_path = None
        self.side_read_path = None
        self.up_read_path = None
        self._shown_build_preview = None
        self.side_frame = None
        self.up_frame = None
        self._displayed_side_frame = None
        self._displayed_top_frame = None
        self.frame_count = 0
        self.detections = []
        self.coordinate_points = []
        self.coordinate_statuses = []
        self._clear_track_data()
        self._reset_coordinate_smoothing()

    def _set_frame_range(self, frame_count: int) -> None:
        max_frame = max(0, int(frame_count) - 1)
        for widget in [self.frame_spin, self.frame_slider]:
            widget.blockSignals(True)
            widget.setRange(0, max_frame)
            widget.setValue(0)
            widget.blockSignals(False)

    def _set_loaded_state(self, loaded: bool) -> None:
        for widget in [
            self.frame_spin,
            self.frame_slider,
            self.up_offset_spin,
            self.back_15_button,
            self.prev_button,
            self.play_button,
            self.next_button,
            self.forward_15_button,
            self.add_anchor_button,
            self.clear_anchors_button,
            self.overlay_check,
            self.mask_preset_combo,
            self.exclusion_action,
            self.seed_action,
            self.last_matched_action,
            self.resume_action,
            self.clear_seed_action,
            self.animals_button,
            self.export_button,
            self.coordinate_button,
            self.settings_button,
        ]:
            widget.setEnabled(loaded)
        if not loaded:
            self.detections = []
            self.table.setRowCount(0)
            for panel in (self.side_panel, self.up_panel):
                panel.source_label.clear()
                panel.source_label.setToolTip("")
            self.side_panel.show_message("No SIDE video loaded")
            self.up_panel.show_message("No TOP video loaded")
            self.seed_label.clear()
            self.status_label.setText("Load a SIDE/TOP video pair to start.")
            self.status_label.setStyleSheet("color: #666;")
            self.anchor_label.setText("Anchors 0")
        if hasattr(self, "analysis_tab"):
            self.analysis_tab.set_loaded(loaded)

    def _start_fast_cache_build_if_needed(self, source_name: str, side_path: Path, up_path: Path) -> bool:
        if self.proxy_process is not None:
            QMessageBox.information(self, "Cache build running", "Fast frame cache build is already running.")
            return True
        PROXY_DIR.mkdir(parents=True, exist_ok=True)
        queue: list[tuple[Path, Path, Path]] = []
        for source_path in [side_path, up_path]:
            output_path = proxy_path(source_path)
            if existing_proxy_path(source_path) is not None:
                continue
            temp_path = temp_proxy_path(output_path)
            temp_path.unlink(missing_ok=True)
            queue.append((source_path, output_path, temp_path))
        if not queue:
            return False

        self.timer.stop()
        self.play_button.setText("Play")
        self._release_readers()
        self._set_loaded_state(False)
        self._set_load_controls_enabled(False)
        self.side_panel.show_message("Preparing SIDE fast cache...")
        self.up_panel.show_message("Preparing TOP fast cache...")
        self.status_label.setText("Preparing fast frame cache for smooth frame navigation.")
        self.status_label.setStyleSheet("color: #7a4b00;")
        self.proxy_queue = queue
        self.proxy_reload_source = (source_name, side_path, up_path)
        self._start_next_proxy_build()
        return True

    def _start_next_proxy_build(self) -> None:
        if not self.proxy_queue:
            self.proxy_process = None
            self._set_load_controls_enabled(True)
            self.status_label.setText("Fast frame cache build complete. Reloading videos with fast cache.")
            self.status_label.setStyleSheet("color: #176b2c;")
            if self.proxy_reload_source is not None:
                source_name, side_path, up_path = self.proxy_reload_source
                self.proxy_reload_source = None
                self.load_video_pair(source_name, side_path, up_path)
            return

        source_path, output_path, temp_path = self.proxy_queue.pop(0)
        self.status_label.setText(f"Building fast frame cache: {source_path.name}")
        self.status_label.setStyleSheet("color: #7a4b00;")
        process = QProcess(self)
        process.setProgram("ffmpeg")
        process.setArguments(ffmpeg_proxy_args(source_path, temp_path))
        process.finished.connect(lambda exit_code, _status: self._proxy_build_finished(exit_code, source_path, output_path, temp_path))
        process.start()
        self.proxy_process = process

    def _proxy_build_finished(self, exit_code: int, source_path: Path, output_path: Path, temp_path: Path) -> None:
        process = self.proxy_process
        self.proxy_process = None
        if exit_code != 0 or not is_readable_video(temp_path):
            stderr = ""
            if process is not None:
                stderr = bytes(process.readAllStandardError()).decode("utf-8", errors="replace")
            temp_path.unlink(missing_ok=True)
            self._set_load_controls_enabled(True)
            self.proxy_queue = []
            reload_source = self.proxy_reload_source
            self.proxy_reload_source = None
            QMessageBox.warning(
                self,
                "Cache build failed",
                f"Failed to build fast frame cache for {source_path.name}.\n"
                "The original MP4 will be loaded instead.\n\n"
                f"{stderr}",
            )
            if reload_source is not None:
                source_name, side_path, up_path = reload_source
                self.load_video_pair(source_name, side_path, up_path, use_fast_cache=False)
            return
        temp_path.replace(output_path)
        self._start_next_proxy_build()

    def _set_load_controls_enabled(self, enabled: bool) -> None:
        self.open_pair_button.setEnabled(enabled)
        for action in self.video_load_actions:
            action.setEnabled(enabled)

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._track_build_thread is not None:
            QMessageBox.information(self, "Tracking in progress", "Wait for the current pair to finish before closing.")
            event.ignore()
            return
        self._release_readers()
        if self.project is not None:
            self.project.close()
            self.session_settings.setValue("lastProjectPath", str(self.project.path))
        else:
            self.session_settings.remove("lastProjectPath")
        if hasattr(self, "pose_mode"):
            self.pose_mode.release()
        super().closeEvent(event)

    def set_frame(self, frame_index: int) -> None:
        if self._track_build_thread is not None:
            return
        max_frame = max(0, self.frame_count - 1)
        frame_index = max(0, min(int(frame_index), max_frame))
        previous_frame = self._displayed_side_frame
        self._set_frame_controls(frame_index)
        if (frame_index == previous_frame and self.side_frame is not None and self.up_frame is not None
                and self._displayed_top_frame == self.syncer.side_to_up_if_available(frame_index)):
            return
        if previous_frame is not None and abs(frame_index - previous_frame) != 1:
            self._reset_coordinate_smoothing()
        self.refresh_frame()

    def _set_frame_controls(self, frame_index: int) -> None:
        for widget in (self.frame_spin, self.frame_slider):
            if widget.value() != frame_index:
                widget.blockSignals(True)
                widget.setValue(frame_index)
                widget.blockSignals(False)

    def refresh_frame(self) -> None:
        if self._track_build_worker is not None:
            self._follow_track_build(redraw=True)
            return
        self._shown_build_preview = None
        if not self.has_video:
            return
        self.detector.roi_points = self.pair_settings.roi_points if self.pair_settings is not None else {}
        seeds = self.pair_settings.subject_seeds if self.pair_settings is not None else {}
        tracking_enabled = bool(self.mask_config.labels)
        markerless = self.mask_config.preset == MARKERLESS
        self.animals_button.setEnabled(not markerless)
        if markerless:
            seeds = {}
            self.seed_label.setText("Markerless (Single). Check the body center where bars hide the animal."
                                    if self.detector.backgrounds else
                                    "Markerless (Single). Select Build Track Data to learn the background and mark body centers.")
        elif not tracking_enabled:
            self.seed_label.setText("Color tracking is off. Set cage corners in Settings.")
        elif seeds:
            labels = ", ".join(sorted(seeds.get("side", {})))
            self.seed_label.setText(f"Selected: {labels}. Check each animal’s box. TOP exclusions are ignored. Missing masks are searched for automatically.")
        elif self.pair_settings and self.pair_settings.subject_seeds_invalid:
            self.seed_label.setText("Invalid initial selection: select the animals again.")
        else:
            self.seed_label.setText("Tracking body centers by color. Verify identity. Missing frames are skipped.")
        count = len(self.pair_settings.top_green_exclusions) if self.pair_settings is not None else 0
        button_text = f"Edit TOP green exclusion... ({count})"
        if self.exclusion_action.text() != button_text:
            self.exclusion_action.setText(button_text)
        up_frame_index = self.current_up_frame
        body = None
        try:
            if (tracking_enabled and not markerless and self.mask_config.component_mode == "body_center" and self.overlay_check.isChecked()
                    and self.pair_settings and not self.pair_settings.subject_seeds_invalid):
                key = self._track_build_key()
                if self._body_window is None or key != self._body_window_key:
                    self._body_window = BodyFrameWindow(
                        self.detector, self.side_reader, self.up_reader, self.syncer,
                        [] if seeds else self.pair_settings.top_green_exclusions, self.pair_settings.guide_model_version,
                        lens_correction=self.pair_settings.lens_correction,
                        lens_profiles=self.pair_settings.lens_profiles)
                    self._body_window_key = key
                body = self._body_window.frame(self.current_frame, 0, self.frame_count)
                side_frame, up_frame = body.side_image, body.top_image
            else:
                side_frame = self.side_reader.read(self.current_frame)
                up_frame = self.up_reader.read(up_frame_index)
        except Exception as exc:
            QMessageBox.warning(self, "Frame read failed", str(exc))
            return
        self.side_frame, self.up_frame = side_frame, up_frame
        self._displayed_side_frame = self.current_frame
        self._displayed_top_frame = self.syncer.side_to_up_if_available(self.current_frame)

        if tracking_enabled and seeds and self.overlay_check.isChecked():
            self._update_live_seed_tracking(seeds, body)
        elif tracking_enabled and not markerless and self.pair_settings and self.pair_settings.subject_seeds_invalid:
            self._live_seed_detections = []
            self._live_seed_message = self._seed_configuration_problem()
        selected = body.selected if body is not None and not seeds else None
        side_rendered, side_detections = self._render(self.side_frame, "side", selected)
        up_rendered, up_detections = self._render(self.up_frame, "up", selected)
        if self.syncer.side_to_up_if_available(self.current_frame) is None:
            up_detections = []
        self.detections = side_detections + up_detections
        raw_points, raw_statuses = self._build_current_coordinate_points()
        if body is not None and body.contested and not seeds:
            raw_statuses = _body_statuses(body, raw_statuses)
        self.coordinate_points, self.coordinate_statuses = self._smooth_coordinate_points(raw_points, raw_statuses)
        self._update_status_label()
        self._display_tracking_images(side_rendered, up_rendered, self.syncer.side_to_up_if_available(self.current_frame))

    def _display_tracking_images(self, side_rendered, up_rendered, top_index: int | None) -> None:
        self.side_panel.set_frame(side_rendered, self.current_frame)
        if top_index is None:
            self.up_panel.show_message("No synchronized TOP frame for this SIDE frame.")
        else:
            self.up_panel.set_frame(up_rendered, top_index)
        self._update_table()
        self._update_coordinate_dialog()

    def _follow_track_build(self, redraw: bool = False) -> None:
        worker = self._track_build_worker
        preview = worker.latest_preview if worker is not None else None
        if preview is None or (preview is self._shown_build_preview and not redraw):
            return
        self._shown_build_preview = preview
        self._set_frame_controls(preview.side_index)
        self._displayed_side_frame, self._displayed_top_frame = preview.side_index, preview.top_index
        self.side_frame, self.up_frame = preview.side_image, preview.top_image
        self.detections = preview.detections
        self.coordinate_points, self.coordinate_statuses = preview.points, preview.statuses
        side, _ = self._render(preview.side_image, "side", preview.detections)
        top = None
        if preview.top_image is not None:
            top, _ = self._render(preview.top_image, "up", preview.detections)
        self._display_tracking_images(side, top, preview.top_index)

    def _render(self, frame: np.ndarray, view: str, build_detections: list[Detection] | None = None) -> tuple[np.ndarray, list[Detection]]:
        rendered = frame.copy()
        detections: list[Detection] = []
        show_overlay = self.overlay_check.isChecked()
        if show_overlay and self.mask_config.labels:
            if build_detections is not None:
                detections = [det for det in build_detections if det.view == view]
            elif self.mask_config.preset == MARKERLESS:
                detections = self.detector.detect(frame, view)
            elif self.pair_settings is not None and (self.pair_settings.subject_seeds or self.pair_settings.subject_seeds_invalid):
                detections = [det for det in self._live_seed_detections if det.view == view]
            else:
                exclusions = self.pair_settings.top_green_exclusions if view == "up" and self.pair_settings is not None else None
                detections = self.detector.detect(frame, view, exclusions)
            for detection in detections:
                draw_detection(rendered, detection)
            if build_detections is None and self._live_seed_unverified and self.pair_settings is not None and self.pair_settings.subject_seeds:
                cv2.putText(rendered, "UNVERIFIED CANDIDATES", (15, 32), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0, 200, 255), 2, cv2.LINE_AA)
        if show_overlay:
            self._draw_rois(rendered, view)
        return rendered, detections

    def _set_mask_preset(self, preset: str) -> None:
        index = self.mask_preset_combo.findData(preset)
        if index < 0:
            index = 0
        self.mask_preset_combo.blockSignals(True)
        self.mask_preset_combo.setCurrentIndex(index)
        self.mask_preset_combo.blockSignals(False)
        self.mask_config.preset = str(self.mask_preset_combo.currentData())

    def _mask_preset_changed(self, _index: int) -> None:
        self.mask_config.preset = str(self.mask_preset_combo.currentData())
        self._reset_coordinate_smoothing()
        self._clear_track_data()
        self._save_pair_settings()
        self.refresh_frame()

    def _require_color_tracking(self) -> bool:
        if self.mask_config.labels:
            return True
        QMessageBox.information(self, "Color tracking is off", "Choose colors or Markerless (Single) in the Mask menu.")
        return False

    def _select_initial_animals(self) -> None:
        if not self.has_video or self.pair_settings is None or self._track_build_thread is not None:
            return
        if not self._require_color_tracking():
            return
        if self.timer.isActive():
            self.toggle_play(force_stop=True)
        self.set_frame(0)
        if self.syncer.side_to_up_if_available(0) is None:
            QMessageBox.warning(self, "TOP frame unavailable", "SIDE frame 0 has no synchronized TOP frame. Adjust synchronization before selecting initial animals.")
            return
        if (self.side_frame is None or self.up_frame is None or self._displayed_side_frame != 0
                or self._displayed_top_frame != self.current_up_frame):
            QMessageBox.warning(self, "Frames unavailable", "The synchronized initial frames could not be read. Try again before selecting animals.")
            return
        dialog = SeedPickerDialog(self.side_frame, self.up_frame, 0, self.current_up_frame,
                                  self.pair_settings.subject_seeds, self)
        if not dialog.exec():
            return
        seeds = dialog.selected_seeds()
        seeds["top_frame"] = self.current_up_frame
        preset = " + ".join(label for label in MASK_LABELS if label in seeds["side"])
        config = MaskConfig(**self.mask_config.to_dict())
        config.preset = preset
        try:
            _make_seed_tracker(MaskDetector(config, self.pair_settings.roi_points), seeds, self.side_frame, self.up_frame)
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid initial selection", str(exc))
            return
        self._set_mask_preset(preset)
        self.pair_settings.subject_seeds = seeds
        self.pair_settings.subject_seeds_invalid = False
        self.overlay_check.blockSignals(True)
        self.overlay_check.setChecked(True)
        self.overlay_check.blockSignals(False)
        self._reset_coordinate_smoothing()
        self._clear_track_data()
        self._save_pair_settings()
        self.refresh_frame()

    def _clear_initial_animals(self) -> None:
        if self.pair_settings is None or not (self.pair_settings.subject_seeds or self.pair_settings.subject_seeds_invalid) or self._track_build_thread is not None:
            return
        self.pair_settings.subject_seeds = {}
        self.pair_settings.subject_seeds_invalid = False
        self._reset_coordinate_smoothing()
        self._clear_track_data()
        self._save_pair_settings()
        self.refresh_frame()

    def _resume_project_pair(self):
        if self.project is None or not self.has_video or self.pair_settings is None:
            QMessageBox.information(self, "Open a project pair", "Open the project video pair with the saved track first.")
            return None
        if not self.project.bundled:
            QMessageBox.information(self, "MTP project required", "Resuming without replacing a concurrently changed result is currently supported for .mtp projects. The existing CSV remains unchanged.")
            return None
        pair = self._selected_project_pair()
        if pair is None:
            return None
        if self._track_build_thread is not None or pair.id != self.active_project_pair_id:
            QMessageBox.information(self, "Open the pair", "Open the selected pair and wait for any running tracking job.")
            return None
        try:
            if self.side_path != self.project.video_file(pair, "side") or self.up_path != self.project.video_file(pair, "top"):
                raise ValueError("The open videos are not the selected project pair.")
        except (OSError, ValueError, sqlite3.Error) as exc:
            QMessageBox.warning(self, "Open the pair", str(exc))
            return None
        if not self.pair_settings.subject_seeds or self._seed_configuration_problem():
            QMessageBox.warning(self, "Initial selection required", "The original paired initial selection and synchronization must be valid before resuming.")
            return None
        try:
            has_csv = self.project.has_csv(pair)
            if not has_csv and pair.result_settings is not None:
                raise ValueError("The saved project CSV is missing. Reopen the project to refresh its state.")
            if not has_csv or not self._project_result_matches(pair):
                QMessageBox.warning(self, "No matching result", "Resume requires a saved project CSV generated with the current settings.")
                return None
            if self.mask_config.component_mode == "body_center" and pair.result_settings.get("body_matching_version") != BODY_MATCHING_VERSION:
                QMessageBox.warning(self, "Rebuild body track", "Build this pair with the current body matching method before resuming it.")
                return None
        except (OSError, ValueError, sqlite3.Error) as exc:
            QMessageBox.warning(self, "Cannot read project", str(exc) + "\n\nThe project will be closed to avoid overwriting newer data.")
            self._close_project_after_resume_error()
            return None
        quality = pair.result_settings.get("seed_quality") if isinstance(pair.result_settings, dict) else None
        if pair.result_provenance != "generated" or not isinstance(quality, dict) or quality.get("frame_count") != self.frame_count:
            QMessageBox.warning(self, "Cannot verify result", "Resume is available for a track generated for this pair and its current video length, not an imported or unverified CSV.")
            return None
        return pair

    def _close_project_after_resume_error(self) -> None:
        project = self.project
        self.timer.stop()
        self.play_button.setText("Play")
        self._release_readers()
        self.project = None
        self.active_project_pair_id = None
        if project is not None:
            try:
                project.close()
            except OSError:
                pass
        self._refresh_project()
        self._sync_pair_selection()
        self._set_loaded_state(False)
        self.project_label.setText("Project closed after a result or cache error. Reopen it to continue.")
        self.analysis_tab.summary_label.setText("The project must be reopened before continuing.")

    def _read_resume_snapshot(self, pair):
        fingerprint = self.project.result_fingerprint(pair)
        with tempfile.TemporaryDirectory(prefix="marmo_resume_") as temp_dir:
            snapshot = Path(temp_dir) / "track.csv"
            self.project._extract(pair.id, "csv", snapshot)
            samples = _read_track_samples(snapshot)
            if self.project.result_fingerprint(pair) != fingerprint:
                raise ValueError("The project result changed while it was being read. Reopen the project and try again.")
        return samples, fingerprint

    def _resume_fingerprint_unchanged(self, pair, expected: str) -> bool:
        try:
            if self.project is None or self.project.result_fingerprint(pair) != expected:
                raise ValueError("The project changed during the resume attempt.")
        except (OSError, ValueError, UnicodeError, sqlite3.Error) as exc:
            QMessageBox.warning(self, "Project changed", str(exc) + "\n\nThe project will be closed to avoid overwriting newer data. Reopen it before continuing.")
            self._close_project_after_resume_error()
            return False
        return True

    def _discard_resume_safely(self) -> bool:
        resume = self._pending_resume
        self._pending_resume = None
        if resume is None:
            return True
        try:
            pair = next((entry for entry in self.project.pairs if entry.id == resume["pair_id"]), None) if self.project else None
            if pair is None or self.project.result_fingerprint(pair) != resume["fingerprint"]:
                raise ValueError("The project changed during the resume attempt.")
        except (OSError, ValueError, UnicodeError, sqlite3.Error) as exc:
            QMessageBox.warning(self, "Project changed", str(exc) + "\n\nThe project will be closed to avoid overwriting newer data. Reopen it before continuing.")
            self._close_project_after_resume_error()
            return False
        return True

    def _go_to_last_matched_frame(self) -> None:
        pair = self._resume_project_pair()
        if pair is None:
            return
        try:
            samples, _fingerprint = self._read_resume_snapshot(pair)
        except (OSError, ValueError, UnicodeError, csv.Error, sqlite3.Error) as exc:
            QMessageBox.warning(self, "Cannot read the saved result", str(exc) + "\n\nThe project will be closed to avoid overwriting newer data.")
            self._close_project_after_resume_error()
            return
        try:
            labels = set(self.pair_settings.subject_seeds["side"])
            by_label = [{sample.frame for sample in samples if sample.label == label and not sample.interpolated
                         and self.syncer.side_to_up_if_available(sample.frame) is not None
                         and sample.top_frame == self.syncer.side_to_up_if_available(sample.frame)}
                        for label in labels]
            shared = set.intersection(*by_label) if by_label else set()
            if not shared:
                raise ValueError("No frame contains an observed coordinate for every selected animal.")
            if self.timer.isActive():
                self.toggle_play(force_stop=True)
            self.set_frame(max(shared))
        except (OSError, ValueError, UnicodeError, csv.Error, sqlite3.Error) as exc:
            QMessageBox.warning(self, "Cannot find last matched frame", str(exc))

    def _resume_from_current_frame(self) -> None:
        if not self._require_color_tracking():
            return
        pair = self._resume_project_pair()
        if pair is None:
            return
        start_frame = self.current_frame
        if self.syncer.side_to_up_if_available(start_frame) is None:
            QMessageBox.warning(self, "TOP frame unavailable", "This SIDE frame has no synchronized TOP frame. Choose an earlier frame with both views.")
            return
        if (start_frame <= 0 or self.side_frame is None or self.up_frame is None
                or self._displayed_side_frame != start_frame or self._displayed_top_frame != self.current_up_frame):
            QMessageBox.information(self, "Choose a later frame", "Move to a frame after 0 where the animals are visible in both views.")
            return
        if self.timer.isActive():
            self.toggle_play(force_stop=True)
        try:
            initial_fingerprint = self.project.result_fingerprint(pair)
        except (OSError, ValueError, UnicodeError, sqlite3.Error) as exc:
            QMessageBox.warning(self, "Cannot read the saved result", str(exc) + "\n\nThe project will be closed to avoid overwriting newer data.")
            self._close_project_after_resume_error()
            return
        dialog = SeedPickerDialog(self.side_frame, self.up_frame, start_frame, self.current_up_frame, parent=self)
        accepted = dialog.exec()
        if not self._resume_fingerprint_unchanged(pair, initial_fingerprint):
            return
        if not accepted:
            return
        seeds = dialog.selected_seeds()
        if set(seeds["side"]) != set(self.pair_settings.subject_seeds["side"]):
            QMessageBox.warning(self, "Select all animals", "Select every originally tracked color in both views when resuming.")
            return
        seeds["top_frame"] = self.current_up_frame
        try:
            _make_seed_tracker(self.detector, seeds, self.side_frame, self.up_frame)
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid reselection", str(exc))
            return
        try:
            samples, fingerprint = self._read_resume_snapshot(pair)
        except (OSError, ValueError, UnicodeError, csv.Error, sqlite3.Error) as exc:
            QMessageBox.warning(self, "Cannot read the saved result", str(exc) + "\n\nThe project will be closed to avoid overwriting newer data.")
            self._close_project_after_resume_error()
            return
        if fingerprint != initial_fingerprint:
            QMessageBox.warning(self, "Project changed", "The project changed during reselection. Reopen it before continuing.")
            self._close_project_after_resume_error()
            return
        prefix = [sample for sample in samples if sample.frame < start_frame and not sample.interpolated]
        if not prefix:
            QMessageBox.warning(self, "Cannot resume", "There are no observed coordinates before this frame. Build from the beginning instead.")
            return
        if any(sample.frame >= self.frame_count or sample.label not in set(seeds["side"]) for sample in samples):
            QMessageBox.warning(self, "Cannot resume", "The saved CSV does not match the selected animals or video length.")
            return
        if any(self.syncer.side_to_up_if_available(sample.frame) is None
               or sample.top_frame != self.syncer.side_to_up_if_available(sample.frame) for sample in prefix):
            QMessageBox.warning(self, "Cannot safely resume", "Earlier saved observations include missing or mismatched TOP frames. Rebuild from a valid synchronized pair rather than continuing this CSV.")
            return
        message = (f"Resume from SIDE frame {start_frame} (TOP {self.current_up_frame})?\n\n"
                   "Earlier observed coordinates will be preserved. Coordinates at and after this frame will be replaced only after a successful build. "
                   "The restart boundary will be excluded from movement calculations.")
        if QMessageBox.question(self, "Resume selected track?", message) != QMessageBox.StandardButton.Yes:
            self._resume_fingerprint_unchanged(pair, fingerprint)
            return
        quality = pair.result_settings.get("seed_quality", {})
        history = [event for event in quality.get("manual_resets", [])
                   if isinstance(event, dict) and isinstance(event.get("side_frame"), int) and event["side_frame"] < start_frame]
        auto_history = [event for event in quality.get("automatic_reacquisitions", [])
                        if isinstance(event, dict) and isinstance(event.get("frame"), int) and event["frame"] < start_frame]
        event = {"side_frame": start_frame, "top_frame": self.current_up_frame,
                 "side": seeds["side"], "up": seeds["up"]}
        source_observed = [sample for sample in samples if not sample.interpolated
                           and self.syncer.side_to_up_if_available(sample.frame) is not None
                           and sample.top_frame == self.syncer.side_to_up_if_available(sample.frame)]
        source_counts = {label: sum(sample.label == label for sample in source_observed) for label in seeds["side"]}
        source_last = {label: max((sample.frame for sample in source_observed if sample.label == label), default=-1)
                       for label in seeds["side"]}
        self._pending_resume = {"pair_id": pair.id, "prefix": prefix, "event": event,
                                "history": history, "auto_history": auto_history, "fingerprint": fingerprint,
                                "source_counts": source_counts, "source_last": source_last}
        self.pending_project_pair_id = pair.id
        self._launch_track_build(seeds, start_frame)

    def _seed_configuration_problem(self) -> str:
        if self.mask_config.preset == MARKERLESS:
            return ""
        if self.pair_settings is not None and self.pair_settings.subject_seeds_invalid:
            return "Saved initial selection is invalid. Select the animals again or explicitly clear the selection."
        seeds = self.pair_settings.subject_seeds if self.pair_settings is not None else {}
        if not seeds:
            return ""
        if self.syncer.side_to_up_if_available(0) is None:
            return "SIDE frame 0 has no synchronized TOP frame. Adjust synchronization and select the initial animals again."
        if seeds["top_frame"] != self.syncer.side_to_up(0):
            return "Synchronization changed. Select the initial animals again."
        if any(right.up_frame < left.up_frame for left, right in zip(self.syncer.anchors, self.syncer.anchors[1:])):
            return "TOP synchronization moves backwards. Fix sync anchors before selected-animal tracking."
        if not set(seeds["side"]).issubset(self.mask_config.labels):
            return "Mask colors do not include all selected animals. Select the colors or animals again."
        return ""

    def _update_live_seed_tracking(self, seeds: dict, body=None) -> None:
        problem = self._seed_configuration_problem()
        if problem:
            self._live_seed_tracker = None
            self._live_seed_detections = []
            self._live_seed_unverified = False
            self._live_seed_message = problem
            return
        if self.current_frame == self._live_seed_frame and self._live_seed_tracker is not None:
            return
        if self.current_frame == 0:
            try:
                self._live_seed_tracker = _make_seed_tracker(self.detector, seeds, self.side_frame, self.up_frame)
                self._live_seed_top_frame = None
            except ValueError as exc:
                self._live_seed_tracker = None
                self._live_seed_detections = []
                self._live_seed_unverified = False
                self._live_seed_message = str(exc)
                return
        elif self._live_seed_tracker is None or self._live_seed_frame != self.current_frame - 1:
            self._live_seed_tracker = None
            if body is not None:
                self._live_seed_detections = body.candidates
            else:
                self._live_seed_detections = self.detector.detect_candidates(self.side_frame, "side")
                if self.syncer.side_to_up_if_available(self.current_frame) is not None:
                    self._live_seed_detections += self.detector.detect_candidates(self.up_frame, "up")
            self._live_seed_unverified = True
            self._live_seed_frame = self.current_frame
            self._live_seed_message = ("TOP frame unavailable for this SIDE frame." if self.syncer.side_to_up_if_available(self.current_frame) is None
                                       else "Unverified candidates after seeking; select animals here to resume tracking.")
            return
        side_candidates = body.candidates if body else self.detector.detect_candidates(self.side_frame, "side")
        side, side_status = self._live_seed_tracker.update("side", side_candidates, body.hints if body else ())
        if self.syncer.side_to_up_if_available(self.current_frame) is None:
            up = []
            up_status = {label: "unavailable" for label in seeds["up"]}
        elif self.current_up_frame != self._live_seed_top_frame:
            up_candidates = body.candidates if body else self.detector.detect_candidates(self.up_frame, "up")
            up, up_status = self._live_seed_tracker.update("up", up_candidates, body.hints if body else ())
            self._live_seed_top_frame = self.current_up_frame
            self._live_seed_top_detections, self._live_seed_top_status = up, up_status
        else:
            up, up_status = self._live_seed_top_detections, self._live_seed_top_status
        self._live_seed_detections = side + up
        self._live_seed_unverified = False
        self._live_seed_frame = self.current_frame
        warnings = [f"{view} {label}: {status}" for view, statuses in (("SIDE", side_status), ("TOP", up_status))
                    for label, status in statuses.items() if status in {"missing", "uncertain", "lost", "recovering", "unavailable"}]
        recovered = [f"{view} {label}" for view, statuses in (("SIDE", side_status), ("TOP", up_status))
                     for label, status in statuses.items() if status.startswith("auto_reacquired")]
        self._live_seed_message = ("; ".join(warnings) if warnings else
                                   "Automatically reacquired " + ", ".join(recovered) + "; verify identity" if recovered
                                   else "Selected-animal preview")

    def _edit_top_green_exclusions(self) -> None:
        if self.pair_settings is None or self.up_frame is None or self._track_build_thread is not None:
            return
        if self.timer.isActive():
            self.toggle_play(force_stop=True)
        dialog = ExclusionPickerDialog(self.up_frame, self.pair_settings.top_green_exclusions, self)
        if not dialog.exec():
            return
        polygons = dialog.selected_polygons()
        if polygons == self.pair_settings.top_green_exclusions:
            return
        self.pair_settings.top_green_exclusions = polygons
        self._reset_coordinate_smoothing()
        self._clear_track_data()
        self._save_pair_settings()
        self.refresh_frame()

    def _draw_rois(self, frame: np.ndarray, view: str) -> None:
        if self.pair_settings is None:
            return
        if view == "up" and not self.pair_settings.subject_seeds:
            for polygon in self.pair_settings.top_green_exclusions:
                points = np.array([(round(point["x"]), round(point["y"])) for point in polygon], dtype=np.int32)
                cv2.polylines(frame, [points], True, (0, 200, 255), 3, cv2.LINE_AA)
        if view == "side":
            keys = ["side_front", "side_back"]
        else:
            keys = ["up_ceiling", "up_floor"] if uses_top_planes(self.pair_settings.roi_points) else ["up"]
        for key in keys:
            points = self.pair_settings.roi_points.get(key, [])
            if len(points) != 4:
                continue
            color = ROI_COLORS[key]
            int_points = [(int(round(point["x"])), int(round(point["y"]))) for point in points]
            for first, second in zip(int_points, int_points[1:] + int_points[:1]):
                cv2.line(frame, first, second, color, 2, cv2.LINE_AA)
            for index, point in enumerate(int_points, start=1):
                cv2.circle(frame, point, 6, color, -1, cv2.LINE_AA)
                cv2.putText(
                    frame,
                    str(index),
                    (point[0] + 8, point[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                    cv2.LINE_AA,
                )
            cv2.putText(
                frame,
                ROI_LABELS[key],
                (int_points[0][0], max(20, int_points[0][1] - 24)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )

    def _update_status_label(self) -> None:
        seed_status = f" | {self._live_seed_message}" if self.pair_settings and (self.pair_settings.subject_seeds or self.pair_settings.subject_seeds_invalid) else ""
        self.status_label.setText(
            f"Sync: {self._sync_status_text()}"
            f"{self._proxy_status_text()}{seed_status}"
        )
        self.status_label.setStyleSheet("color: #7a4b00;" if seed_status else "")
        self.anchor_label.setText(f"Anchors {len(self.pair_settings.sync_anchors) if self.pair_settings else 0}")

    def _sync_status_text(self) -> str:
        if self.pair_settings is None:
            return "not loaded"
        if self.pair_settings.sync_anchors:
            base = "anchor map"
        elif self.pair_settings.up_offset:
            base = f"same index + UP offset {self.pair_settings.up_offset}"
        else:
            base = "same index"
        tail = self.sync_config.up_tail_trim
        if tail is not None:
            base += f", TOP tail trim {tail[0]}–{tail[1]}"
        return base

    def _proxy_status_text(self) -> str:
        using_side_proxy = self.side_path is not None and self.side_read_path is not None and self.side_read_path != self.side_path
        using_up_proxy = self.up_path is not None and self.up_read_path is not None and self.up_read_path != self.up_path
        return ", fast cache ON" if using_side_proxy or using_up_proxy else ", original mp4"

    def _update_table(self) -> None:
        self.table.setUpdatesEnabled(False)
        try:
            point_by_label = {point.label: point for point in self.coordinate_points}
            self.table.setRowCount(len(self.detections))
            for row, det in enumerate(self.detections):
                point = point_by_label.get(det.label)
                values = [
                    "TOP" if det.view == "up" else det.view.upper(),
                    f"{det.label} ?" if self._live_seed_unverified else det.label,
                    str(det.area),
                    f"{det.cx:.1f}",
                    f"{det.cy:.1f}",
                    f"{point.x:.1f}" if point is not None else "",
                    f"{point.y:.1f}" if point is not None else "",
                    f"{point.z:.1f}" if point is not None else "",
                    f"{det.x},{det.y},{det.w},{det.h}",
                ]
                for col, value in enumerate(values):
                    item = QTableWidgetItem(value)
                    if 2 <= col <= 7:
                        item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                    self.table.setItem(row, col, item)
        finally:
            self.table.setUpdatesEnabled(True)

    def show_coordinates(self) -> None:
        if self.coordinate_dialog is None:
            self.coordinate_dialog = CoordinateDialog(self)
        self._update_coordinate_dialog()
        self.coordinate_dialog.show()
        self.coordinate_dialog.raise_()
        self.coordinate_dialog.activateWindow()

    def _update_coordinate_dialog(self) -> None:
        if self.coordinate_dialog is None or self.side_frame is None:
            return
        if self._shown_build_preview is None and not self.coordinate_points and not self.coordinate_statuses:
            self.coordinate_points, self.coordinate_statuses = self._build_current_coordinate_points()
        frame_info = f"side {self.current_frame} / top {self._displayed_top_frame if self._displayed_top_frame is not None else 'unavailable'}"
        view_notes = []
        if self._displayed_top_frame is not None and not self._live_seed_unverified:
            side_labels = {det.label for det in self.detections if det.view == "side"}
            top_labels = {det.label for det in self.detections if det.view == "up"}
            for label in sorted(side_labels ^ top_labels):
                view = "SIDE" if label in side_labels else "TOP"
                view_notes.append(f"{label}: {view} only (no 3D)")
        self.coordinate_dialog.set_data(
            frame_info,
            self.coordinate_points,
            self.coordinate_statuses,
            self._current_cage_size_mm(),
            self.pair_settings.roi_points if self.pair_settings is not None else None,
            view_notes=view_notes,
        )

    def _clear_track_data(self) -> None:
        self.track_samples = []
        self._track_cache_key = None
        self._analysis_display_key = None
        self._analysis_csv_path = None
        self._analysis_showing_build = False
        self._last_seed_quality = None
        if hasattr(self, "analysis_tab"):
            self.analysis_tab.clear()

    def _track_build_key(self) -> tuple | None:
        if self.pair_settings is None:
            return None
        roi_key = tuple(
            (key, tuple((float(point["x"]), float(point["y"])) for point in self.pair_settings.roi_points.get(key, [])))
            for key in ROI_KEYS
        )
        exclusion_key = tuple(tuple((float(point["x"]), float(point["y"])) for point in polygon)
                              for polygon in self.pair_settings.top_green_exclusions)
        seeds = self.pair_settings.subject_seeds
        seed_key = (seeds.get("top_frame"), tuple((view, label, float(point["x"]), float(point["y"]))
                    for view in ("side", "up") for label, point in sorted(seeds.get(view, {}).items()))) if seeds else None
        anchors_key = tuple((int(anchor["side_frame"]), int(anchor["up_frame"])) for anchor in self.pair_settings.sync_anchors)
        cage_key = tuple((key, float(value)) for key, value in sorted(self.pair_settings.cage_size_mm.items()))
        mask_key = (
            self.mask_config.preset,
            self.mask_config.component_mode,
            float(self.mask_config.analysis_scale),
            int(self.mask_config.hue_tolerance),
            int(self.mask_config.saturation_min),
            int(self.mask_config.value_min),
            int(self.mask_config.dominance_min),
            int(self.mask_config.min_area),
        )
        return (
            str(self.side_read_path),
            str(self.up_read_path),
            int(self.frame_count),
            anchors_key,
            int(self.pair_settings.up_offset),
            roi_key,
            exclusion_key,
            seed_key,
            cage_key,
            self.pair_settings.side_z_reference,
            self.pair_settings.top_axis_mode,
            bool(self.pair_settings.interpolation_enabled),
            self.pair_settings.interpolation_method,
            int(self.pair_settings.guide_model_version),
            self.pair_settings.lens_correction,
            tuple((view, p["width"], p["height"], p["k"])
                  for view, p in sorted(self.pair_settings.lens_profiles.items())),
            mask_key,
        )

    def build_track_data(self, *, reuse_cached: bool = True) -> None:
        if not self.has_video or self.pair_settings is None:
            QMessageBox.information(self, "No video loaded", "Load a SIDE/TOP video pair first.")
            return
        if not self._require_color_tracking():
            return
        if self.side_read_path is None or self.up_read_path is None:
            QMessageBox.warning(self, "Video path missing", "Loaded video paths are not available.")
            return
        problem = calibration_problem(self.pair_settings.roi_points)
        if problem or self.pair_settings.guide_model_version < CURRENT_GUIDE_MODEL_VERSION:
            QMessageBox.warning(self, "Coordinate guides", problem or "Re-pick the SIDE guides.")
            return
        if self._track_build_thread is not None:
            QMessageBox.information(self, "Build running", "Track data build is already running.")
            return
        problem = self._seed_configuration_problem()
        if problem:
            QMessageBox.warning(self, "Initial selection needs attention", problem)
            return

        if self.pending_project_pair_id is None and self.project is not None and self.active_project_pair_id is not None:
            pair = next((entry for entry in self.project.pairs if entry.id == self.active_project_pair_id), None)
            if pair is not None and self.side_path == self.project.video_file(pair, "side") and self.up_path == self.project.video_file(pair, "top"):
                save_to_project = True
                if self.project.has_csv(pair):
                    answer = QMessageBox.question(self, "Replace project result?", "Save this build to the project and replace its existing result?\n\nChoose No to build a preview without replacing the project result.", QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.No)
                    if answer == QMessageBox.StandardButton.Cancel:
                        return
                    save_to_project = answer == QMessageBox.StandardButton.Yes
                if save_to_project:
                    self._save_pair_settings()
                    self.pending_project_pair_id = pair.id

        cache_key = self._track_build_key()
        if reuse_cached and cache_key is not None and self.track_samples and self._track_cache_key == cache_key:
            self._analysis_display_key = None
            self._analysis_csv_path = None
            self._analysis_showing_build = True
            self.analysis_tab.set_export_dataset_name(self._current_analysis_dataset_name())
            self.analysis_tab.set_track_data(self.track_samples, self._current_cage_size_mm())
            self.status_label.setText(f"Track data reused: {len(self.track_samples)} points from {self.frame_count} frames.")
            self.status_label.setStyleSheet("color: #176b2c;")
            if self.pending_project_pair_id is not None:
                self._save_project_track()
            return

        self._pending_resume = None
        self._launch_track_build(self.pair_settings.subject_seeds, 0)

    def _set_build_follow_controls(self, running: bool) -> None:
        self._set_load_controls_enabled(not running)
        for widget in (self.frame_spin, self.frame_slider, self.back_15_button, self.prev_button,
                       self.next_button, self.forward_15_button, self.up_offset_spin,
                       self.add_anchor_button, self.clear_anchors_button, self.settings_button):
            widget.setEnabled(self.has_video and not running)
        self.play_button.setVisible(not running)
        self.cancel_build_button.setVisible(running)
        self.cancel_build_button.setEnabled(running)

    def _launch_track_build(self, subject_seeds: dict, start_frame: int) -> None:
        if self.timer.isActive():
            self.toggle_play(force_stop=True)

        cage_size = self._current_cage_size_mm()
        self._pending_track_cache_key = self._track_build_key()
        self._pending_track_cage_size = dict(cage_size)
        self._pending_track_interpolation_enabled = bool(self.pair_settings.interpolation_enabled)
        self._pending_track_interpolation_method = self.pair_settings.interpolation_method
        self._pending_track_sync_config = SyncConfig(**self.sync_config.to_dict())

        worker = TrackBuildWorker(
            side_read_path=self.side_read_path,
            up_read_path=self.up_read_path,
            frame_count=self.frame_count,
            sync_config=self._pending_track_sync_config,
            mask_config=self.mask_config,
            cage_size_mm=cage_size,
            roi_points=self.pair_settings.roi_points,
            top_green_exclusions=self.pair_settings.top_green_exclusions,
            subject_seeds=subject_seeds,
            side_z_reference=self.pair_settings.side_z_reference,
            guide_model_version=self.pair_settings.guide_model_version,
            top_axis_mode=self.pair_settings.top_axis_mode,
            start_frame=start_frame,
            lens_correction=self.pair_settings.lens_correction,
            lens_profiles=self.pair_settings.lens_profiles,
        )
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.progress.connect(self._on_track_build_progress)
        worker.finished.connect(self._on_track_build_finished)
        worker.failed.connect(self._on_track_build_failed)
        worker.canceled.connect(self._on_track_build_canceled)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        worker.canceled.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._clear_track_build_refs)
        self._track_build_worker = worker
        self._track_build_thread = thread
        self._shown_build_preview = None
        self._reset_coordinate_smoothing()
        self._set_build_follow_controls(True)
        self.three_d_tabs.setCurrentIndex(1)
        self._analysis_display_key = None
        self._analysis_csv_path = None
        self._analysis_showing_build = False
        for widget in (self.project_table, self.open_in_tracking_button, self.tracking_pair_combo, self.analysis_pair_combo, self.analysis_data_pair_combo, self.mask_preset_combo, self.exclusion_action, self.seed_action, self.clear_seed_action, self.last_matched_action, self.resume_action):
            widget.setEnabled(False)
        self.analysis_tab.begin_build(self.frame_count, start_frame=start_frame)
        if self._pending_resume is not None:
            self.analysis_tab.update_build_progress(start_frame, self.frame_count, self._pending_resume["prefix"], cage_size)
        if self.mask_config.preset == MARKERLESS:
            self.seed_label.setText("Markerless (Single). The cross marks the estimated body center.")
            self.status_label.setText("Sampling the fixed background in both videos...")
        else:
            self.status_label.setText("Building track data in background...")
        self.status_label.setStyleSheet("color: #555;")
        thread.start()

    def cancel_track_build(self) -> None:
        if self._track_build_worker is not None:
            self._project_batch = []
            self._project_batch_running = False
            self._track_build_worker.cancel()
            self.analysis_tab.cancel_button.setEnabled(False)
            self.cancel_build_button.setEnabled(False)
            self.status_label.setText("Canceling track build...")
            self.analysis_tab.summary_label.setText("Canceling track build...")

    def _on_track_build_progress(self, frame_index: int, preview_samples: object) -> None:
        samples = preview_samples if isinstance(preview_samples, list) else None
        self.analysis_tab.update_build_progress(frame_index, self.frame_count, samples, self._pending_track_cage_size or self._current_cage_size_mm())
        worker = self._track_build_worker
        if self.three_d_tabs.currentIndex() == 1:
            self._follow_track_build()
        if worker is not None and worker.seed_lost:
            lost = ", ".join(f"{view} {label} at {frame}" for (view, label), frame in dict(worker.seed_lost).items())
            self.analysis_tab.summary_label.setText(self.analysis_tab.summary_label.text() + f" | SEARCHING: {lost}")
        if worker is not None and worker.seed_auto_events:
            self.analysis_tab.summary_label.setText(self.analysis_tab.summary_label.text() + f" | Auto reacquisitions: {len(worker.seed_auto_events)}; verify identity")
        self.status_label.setText(f"Building track data: {max(0, int(frame_index))} / {max(0, int(self.frame_count))} frames.")
        self.status_label.setStyleSheet("color: #555;")

    def _on_track_build_finished(self, raw_samples_object: object) -> None:
        raw_samples = list(raw_samples_object) if isinstance(raw_samples_object, list) else []
        if self._pending_track_cache_key != self._track_build_key():
            self.pending_project_pair_id = None
            self._project_batch = []
            self._project_batch_running = False
            self.analysis_tab.end_build(self.has_video)
            if not self._discard_resume_safely():
                return
            self.status_label.setText("Track data build discarded because video/settings changed.")
            self.status_label.setStyleSheet("color: #7a4b00;")
            self.refresh_frame()
            return

        resume = self._pending_resume
        if resume is not None and not raw_samples:
            self.pending_project_pair_id = None
            self.analysis_tab.end_build(self.has_video)
            if not self._discard_resume_safely():
                return
            self.status_label.setText("Resume produced no coordinates; the saved CSV was not changed.")
            QMessageBox.warning(self, "No resumed coordinates", "No coordinates were produced after reselection. The existing project CSV was not changed.")
            return
        if resume is not None:
            combined_observed = resume["prefix"] + raw_samples
            reduced = []
            for label, old_count in resume["source_counts"].items():
                frames = [sample.frame for sample in combined_observed if sample.label == label]
                if len(frames) < old_count or max(frames, default=-1) < resume["source_last"][label]:
                    reduced.append(label)
            if reduced:
                self.pending_project_pair_id = None
                self.analysis_tab.end_build(self.has_video)
                if not self._discard_resume_safely():
                    return
                self.status_label.setText("Resume did not preserve the previous coverage; the saved CSV was not changed.")
                QMessageBox.warning(self, "Previous result preserved", "The resumed track has fewer observed coordinates or ends earlier for: " + ", ".join(reduced) + ". The existing project CSV was not changed. Try a different restart frame.")
                return

        cage_size = dict(self._pending_track_cage_size or self._current_cage_size_mm())
        syncer = TailTrimSynchronizer(self._pending_track_sync_config)
        frame_count = (self._track_build_worker.processed_frames
                       if self._track_build_worker is not None and self._track_build_worker.subject_seeds
                       else self.frame_count)
        worker = self._track_build_worker
        if worker is not None and worker.mask_config.preset == MARKERLESS:
            # Seeking after a build uses the exact same background as the worker.
            self.detector.backgrounds = worker.detector.backgrounds
        if resume is not None:
            raw_samples = resume["prefix"] + raw_samples
            boundaries = [event["side_frame"] for event in resume["history"]] + [resume["event"]["side_frame"]]
        else:
            boundaries = []
        if worker is not None and worker.subject_seeds:
            label_boundaries = {}
            for sample in raw_samples:
                if is_track_boundary(sample.status):
                    label_boundaries.setdefault(sample.label, []).append(sample.frame)
            self.track_samples = interpolate_track_segments(
                raw_samples, frame_count=frame_count, boundaries=boundaries, labels=list(worker.subject_seeds["side"]),
                cage_size_mm=cage_size, enabled=self._pending_track_interpolation_enabled,
                method=self._pending_track_interpolation_method, max_gap=self.INTERPOLATION_SEARCH_RADIUS,
                top_frame_lookup=syncer.side_to_up, boundaries_by_label=label_boundaries,
            )
        else:
            self.track_samples = interpolate_track_samples(
                raw_samples, frame_count=frame_count, labels=list(self.mask_config.labels), cage_size_mm=cage_size,
                enabled=False, method=self._pending_track_interpolation_method,
                max_gap=self.INTERPOLATION_SEARCH_RADIUS, top_frame_lookup=syncer.side_to_up,
            )
            self._last_seed_quality = None
        self._track_cache_key = self._pending_track_cache_key
        self._analysis_showing_build = bool(self.track_samples)
        self.analysis_tab.set_export_dataset_name(self._current_analysis_dataset_name())
        self.analysis_tab.set_track_data(self.track_samples, cage_size)
        if worker is not None and worker.subject_seeds:
            observed = dict(worker.seed_observed)
            if resume is not None:
                for sample in resume["prefix"]:
                    observed[sample.label] = observed.get(sample.label, 0) + 1
            self._last_seed_quality = {"frame_count": self.frame_count, "processed_frames": worker.processed_frames,
                                       "observed": observed,
                                       "top_unavailable_frames": worker.top_unavailable_count,
                                       "lost": [{"view": view, "label": label, "frame": frame}
                                                for (view, label), frame in worker.seed_lost.items()]}
            if resume is not None:
                self._last_seed_quality["manual_resets"] = resume["history"] + [resume["event"]]
            unresolved = set(worker._pending_auto_reacquire)
            if resume is not None:
                unresolved.update(label for label, count in worker.seed_observed.items() if count == 0)
            self._last_seed_quality["unresolved"] = sorted(unresolved)
            previous_auto = resume["auto_history"] if resume is not None else []
            self._last_seed_quality["automatic_reacquisitions"] = previous_auto + list(worker.seed_auto_events)
            counts = ", ".join(f"{label}: {count}/{self.frame_count}" for label, count in observed.items())
            self.analysis_tab.summary_label.setText(self.analysis_tab.summary_label.text() + f" | Matched coordinates: {counts}")
            if self._last_seed_quality["automatic_reacquisitions"]:
                self.analysis_tab.summary_label.setText(self.analysis_tab.summary_label.text() + f" | Auto reacquisitions: {len(self._last_seed_quality['automatic_reacquisitions'])}; verify identity")
            if worker.top_unavailable_count:
                self.analysis_tab.summary_label.setText(self.analysis_tab.summary_label.text() + f" | No synchronized TOP frame: {worker.top_unavailable_count}")
        elif worker is not None:
            if worker.mask_config.preset == MARKERLESS:
                method = "Markerless (Single)"
            else:
                method = _body_matching_note(BODY_MATCHING_VERSION) if worker.mask_config.component_mode == "body_center" else "Frame-by-frame"
            self.analysis_tab.summary_label.setText(self.analysis_tab.summary_label.text() +
                                                    f" | {method}; missing frames skipped, identity unverified")
            if worker.top_unavailable_count:
                self.analysis_tab.summary_label.setText(self.analysis_tab.summary_label.text() + f" | No synchronized TOP frame: {worker.top_unavailable_count}")
        processed = worker.processed_frames if worker is not None else self.frame_count
        self.status_label.setText(f"Track data built: {len(self.track_samples)} points from {processed}/{self.frame_count} frames.")
        self.status_label.setStyleSheet("color: #176b2c;")
        self.refresh_frame()
        if not self.track_samples and self.pending_project_pair_id is None:
            QMessageBox.warning(self, "No track data", "No coordinates were produced. Check the Mask mode, synchronization, and ROIs.")
        if self.pending_project_pair_id is not None:
            if self.track_samples:
                saved = self._save_project_track()
                if resume is not None and not saved:
                    self._pending_resume = None
                    self._close_project_after_resume_error()
                    return
            else:
                self.pending_project_pair_id = None
                self._project_batch = []
                self._project_batch_running = False
                QMessageBox.warning(self, "No track data", "No coordinates were produced. Check masks, synchronization, and ROIs.")
        if worker is not None and worker.subject_seeds and worker.seed_lost:
            self._project_batch = []
            self._project_batch_running = False
            lost = "\n".join(f"{view} {label}: missing from frame {frame}" for (view, label), frame in worker.seed_lost.items())
            QMessageBox.warning(self, "Some masks were not recovered", f"Tracking reached the end, but no reliable match returned for:\n{lost}\n\nCoordinates are missing while either view is unconfirmed. The result is excluded from project comparisons; inspect the video and reselect if needed.")
        elif self._last_seed_quality and self._last_seed_quality.get("unresolved"):
            QMessageBox.warning(self, "Tracking remains unconfirmed", "A selected animal did not regain a confirmed 3D observation: " + ", ".join(self._last_seed_quality["unresolved"]) + ". The result is excluded from project comparisons.")
        self._pending_resume = None

    def _on_track_build_failed(self, message: str) -> None:
        self.pending_project_pair_id = None
        self._project_batch = []
        self._project_batch_running = False
        self.analysis_tab.end_build(self.has_video)
        if not self._discard_resume_safely():
            return
        self.status_label.setText("Track data build failed.")
        self.status_label.setStyleSheet("color: #9a1b1b;")
        self.refresh_frame()
        QMessageBox.warning(self, "Track build failed", message)

    def _on_track_build_canceled(self, _raw_samples_object: object) -> None:
        self.pending_project_pair_id = None
        self._project_batch = []
        self._project_batch_running = False
        self.analysis_tab.end_build(self.has_video)
        if not self._discard_resume_safely():
            return
        self.status_label.setText("Track data build canceled.")
        self.status_label.setStyleSheet("color: #7a4b00;")
        self.refresh_frame()

    def _clear_track_build_refs(self) -> None:
        self._track_build_thread = None
        self._track_build_worker = None
        self._set_build_follow_controls(False)
        self.animals_button.setEnabled(self.has_video and self.mask_config.preset != MARKERLESS)
        self.open_in_tracking_button.setEnabled(self.project_table.selectionModel().hasSelection())
        for widget in (self.project_table, self.mask_preset_combo, self.exclusion_action, self.seed_action, self.clear_seed_action, self.last_matched_action, self.resume_action):
            widget.setEnabled(True)
        for combo in (self.tracking_pair_combo, self.analysis_data_pair_combo, self.analysis_pair_combo):
            combo.setEnabled(self.project is not None and bool(self.project.pairs))
        for widget in (self.mask_preset_combo, self.exclusion_action, self.seed_action, self.clear_seed_action, self.last_matched_action, self.resume_action):
            widget.setEnabled(self.has_video)
        if not self._analysis_showing_build:
            self._sync_pair_selection()
        if self._project_batch_running:
            QTimer.singleShot(0, self._run_next_project_pair)

    def _build_current_coordinate_points(self):
        if not self.mask_config.labels or self.side_frame is None or self.up_frame is None:
            return [], []
        if self.syncer.side_to_up_if_available(self.current_frame) is None:
            return [], []
        if self._live_seed_unverified:
            return [], []
        cage_size = self._current_cage_size_mm()
        roi_points = self.pair_settings.roi_points if self.pair_settings is not None else {"side_front": [], "side_back": [], "up": []}
        side_h, side_w = self.side_frame.shape[:2]
        up_h, up_w = self.up_frame.shape[:2]
        detections = self.detections
        side_labels = {det.label for det in detections if det.view == "side"}
        up_labels = {det.label for det in detections if det.view == "up"}
        matched = side_labels & up_labels
        detections = [det for det in detections if det.label in matched]
        points, statuses = build_coordinate_points(
            detections,
            side_shape=(side_h, side_w),
            up_shape=(up_h, up_w),
            cage_size_mm=cage_size,
            roi_points=roi_points,
            side_z_reference=self.pair_settings.side_z_reference if self.pair_settings is not None else "centroid",
            guide_model_version=self.pair_settings.guide_model_version if self.pair_settings is not None else CURRENT_GUIDE_MODEL_VERSION,
            previous_xy_by_label=(self._predicted_xy_hints(cage_size)
                                  if self.pair_settings is not None and self.pair_settings.subject_seeds else {}),
            top_axis_mode=self.pair_settings.top_axis_mode if self.pair_settings is not None else "standard",
            labels=self.mask_config.labels,
            check_body_centers=self.mask_config.preset == MARKERLESS or self.mask_config.component_mode == "body_center",
            lens_correction=self.pair_settings.lens_correction if self.pair_settings else True,
            lens_profiles=self.pair_settings.lens_profiles if self.pair_settings else None,
        )
        self._update_xy_hints(points, statuses)
        return points, statuses

    def _smooth_coordinate_points(
        self,
        raw_points: list[CoordinatePoint],
        raw_statuses: list[CoordinateStatus],
    ) -> tuple[list[CoordinatePoint], list[CoordinateStatus]]:
        if self._smoothed_frame is not None and abs(self.current_frame - self._smoothed_frame) != 1:
            self._reset_coordinate_smoothing(reset_seed=False)

        alpha = 0.35
        smoothed: list[CoordinatePoint] = []
        for point in raw_points:
            previous = self._smoothed_points.get(point.label)
            if previous is None:
                next_point = point
            else:
                next_point = CoordinatePoint(
                    label=point.label,
                    x=previous.x + (point.x - previous.x) * alpha,
                    y=previous.y + (point.y - previous.y) * alpha,
                    z=previous.z + (point.z - previous.z) * alpha,
                    display_x=self._smooth_optional_axis(previous.display_x, point.display_x, alpha),
                    display_y=self._smooth_optional_axis(previous.display_y, point.display_y, alpha),
                    display_z=self._smooth_optional_axis(previous.display_z, point.display_z, alpha),
                )
            self._smoothed_points[point.label] = next_point
            smoothed.append(next_point)

        live_labels = {point.label for point in raw_points}
        for label in list(self._smoothed_points):
            if label not in live_labels:
                self._smoothed_points.pop(label, None)
        self._smoothed_frame = self.current_frame

        statuses = []
        for status in raw_statuses:
            if status.label in live_labels:
                statuses.append(CoordinateStatus(status.label, f"{status.status}_smoothed"))
            else:
                statuses.append(status)
        return smoothed, statuses

    def _reset_coordinate_smoothing(self, reset_seed: bool = True) -> None:
        self._smoothed_points = {}
        self._smoothed_frame = None
        self._xy_hints = {}
        self._xy_velocities = {}
        if reset_seed:
            self._live_seed_tracker = None
            self._live_seed_frame = None
            self._live_seed_detections = []
            self._live_seed_message = ""
            self._live_seed_unverified = False
            self._live_seed_top_frame = None
            self._live_seed_top_detections = []
            self._live_seed_top_status = {}

    @staticmethod
    def _smooth_optional_axis(previous: float | None, current: float | None, alpha: float) -> float | None:
        if current is None:
            return None
        if previous is None:
            return current
        return previous + (current - previous) * alpha

    def _predicted_xy_hints(self, cage_size: dict[str, float]) -> dict[str, tuple[float, float]]:
        predicted: dict[str, tuple[float, float]] = {}
        for label, (x_mm, y_mm) in self._xy_hints.items():
            vx, vy = self._xy_velocities.get(label, (0.0, 0.0))
            predicted[label] = (
                max(0.0, min(float(cage_size["x"]), x_mm + vx)),
                max(0.0, min(float(cage_size["y"]), y_mm + vy)),
            )
        return predicted

    def _update_xy_hints(self, points: list[CoordinatePoint], statuses: list[CoordinateStatus]) -> None:
        status_by_label = {status.label: status.status for status in statuses}
        live_labels = {point.label for point in points}
        for point in points:
            previous = self._xy_hints.get(point.label)
            status_text = status_by_label.get(point.label, "")
            if previous is not None:
                vx = float(point.x) - previous[0]
                vy = float(point.y) - previous[1]
                if "top_xy_previous" in status_text:
                    old_vx, old_vy = self._xy_velocities.get(point.label, (0.0, 0.0))
                    vx, vy = old_vx * 0.85, old_vy * 0.85
                self._xy_velocities[point.label] = (vx, vy)
            else:
                self._xy_velocities[point.label] = (0.0, 0.0)
            self._xy_hints[point.label] = (float(point.x), float(point.y))
        for label in list(self._xy_hints):
            if label not in live_labels:
                self._xy_hints.pop(label, None)
                self._xy_velocities.pop(label, None)

    def show_project_settings(self) -> None:
        if self._track_build_thread is not None:
            return
        if self.pair_settings is None:
            QMessageBox.information(self, "No video loaded", "Load a SIDE/TOP video pair first.")
            return
        dialog = ProjectSettingsDialog(
            self.pair_settings,
            callbacks={
                "pick_roi": lambda key: self.pick_roi(key, dialog),
                "clear_roi": lambda key: self.clear_roi(key, dialog),
            },
            parent=self,
        )
        if dialog.exec():
            self.pair_settings.cage_size_mm = dialog.cage_size_mm()
            self.pair_settings.side_z_reference = dialog.side_z_reference()
            self.pair_settings.top_axis_mode = dialog.top_axis_mode()
            self.pair_settings.interpolation_enabled = dialog.interpolation_enabled()
            self.pair_settings.lens_correction = dialog.lens_check.isChecked()
            self.pair_settings.interpolation_method = dialog.interpolation_method()
            self._save_pair_settings()
            self._reset_coordinate_smoothing()
            self._clear_track_data()
            self.refresh_frame()

    def pick_roi(self, roi_key: str, settings_dialog: ProjectSettingsDialog | None = None) -> None:
        if self.pair_settings is None:
            return
        frame = self.up_frame if roi_key.startswith("up") else self.side_frame
        if frame is None:
            return
        view = "up" if roi_key.startswith("up") else "side"
        picker = RoiPickerDialog(
            f"Pick {ROI_LABELS[roi_key]}",
            roi_key,
            frame,
            self.pair_settings.roi_points.get(roi_key, []),
            parent=self,
            lens_profile=self.pair_settings.lens_profiles.get(view),
        )
        if picker.exec():
            points = picker.selected_points()
            if len(points) != 4:
                QMessageBox.information(self, "Incomplete ROI", "Pick all four corners before saving the ROI.")
                return
            self.pair_settings.roi_points[roi_key] = points
            if picker.view.traces_changed:
                if picker.view.profile:
                    self.pair_settings.lens_profiles[view] = picker.view.profile
                else:
                    self.pair_settings.lens_profiles.pop(view, None)
            if roi_key.startswith("side"):
                self.pair_settings.guide_model_version = CURRENT_GUIDE_MODEL_VERSION
            self._save_pair_settings()
            self._reset_coordinate_smoothing()
            if settings_dialog is not None:
                settings_dialog.refresh(self.pair_settings)
            self._clear_track_data()
            self.refresh_frame()

    def clear_roi(self, roi_key: str, settings_dialog: ProjectSettingsDialog | None = None) -> None:
        if self.pair_settings is None:
            return
        self.pair_settings.roi_points[roi_key] = []
        self._save_pair_settings()
        self._reset_coordinate_smoothing()
        if settings_dialog is not None:
            settings_dialog.refresh(self.pair_settings)
        self._clear_track_data()
        self.refresh_frame()

    def add_sync_anchor(self) -> None:
        if self.pair_settings is None:
            return
        current_offset = int(self.up_offset_spin.value())
        anchors = [
            {"side_frame": int(anchor["side_frame"]), "up_frame": int(anchor["up_frame"]) + current_offset}
            for anchor in self.pair_settings.sync_anchors
        ]
        anchors = [anchor for anchor in anchors if anchor["side_frame"] != self.current_frame]
        anchors.append({"side_frame": self.current_frame, "up_frame": self.current_up_frame})
        anchors.sort(key=lambda item: item["side_frame"])
        self.pair_settings.sync_anchors = anchors
        self.pair_settings.up_offset = 0
        self._set_up_offset_spin(0)
        self._save_pair_settings()
        self._rebuild_syncer()
        self._reset_coordinate_smoothing()
        self._clear_track_data()
        self.refresh_frame()

    def clear_sync_anchors(self) -> None:
        if self.pair_settings is None:
            return
        self.pair_settings.sync_anchors = []
        self._save_pair_settings()
        self._rebuild_syncer()
        self._reset_coordinate_smoothing()
        self._clear_track_data()
        self.refresh_frame()

    def _up_offset_changed(self, value: int) -> None:
        if self.pair_settings is None:
            return
        self.pair_settings.up_offset = int(value)
        self._save_pair_settings()
        self._rebuild_syncer()
        self._reset_coordinate_smoothing()
        self._clear_track_data()
        self.refresh_frame()

    def _set_up_offset_spin(self, value: int) -> None:
        self.up_offset_spin.blockSignals(True)
        self.up_offset_spin.setValue(int(value))
        self.up_offset_spin.blockSignals(False)

    def _rebuild_syncer(self) -> None:
        if self.side_reader is None or self.up_reader is None:
            self.sync_config = SyncConfig()
        else:
            self.sync_config = SyncConfig(
                side_frames=self.side_reader.frame_count,
                up_frames=self.up_reader.frame_count,
                common_frames=self.side_reader.frame_count,
                up_offset=self.pair_settings.up_offset if self.pair_settings is not None else 0,
                anchors=self.pair_settings.sync_anchors if self.pair_settings is not None else [],
            )
        self.syncer = TailTrimSynchronizer(self.sync_config)

    def _current_cage_size_mm(self) -> dict[str, float]:
        if self.pair_settings is not None:
            return dict(self.pair_settings.cage_size_mm)
        return dict(DEFAULT_CAGE_SIZE_MM)

    def _save_pair_settings(self) -> None:
        if self.pair_settings is None:
            return
        self.settings_store.update_pair(self.pair_settings)
        if self.project is not None and self.active_project_pair_id is not None:
            pair = next((entry for entry in self.project.pairs if entry.id == self.active_project_pair_id), None)
            if pair is not None and self.side_path == self.project.video_file(pair, "side") and self.up_path == self.project.video_file(pair, "top"):
                pair.settings = self.pair_settings.to_dict()
                pair.settings["mask_preset"] = self.mask_config.preset
                try:
                    self.project.save()
                    self._refresh_project()
                except (OSError, sqlite3.Error) as exc:
                    QMessageBox.warning(self, "Project save failed", str(exc))

    def _play_next_frame(self) -> None:
        if self.current_frame >= self.frame_count - 1:
            self.toggle_play(force_stop=True)
            return
        self.set_frame(self.current_frame + 1)

    def toggle_play(self, force_stop: bool = False) -> None:
        if self._track_build_thread is not None:
            return
        if self.timer.isActive() or force_stop:
            self.timer.stop()
            self.play_button.setText("Play")
        else:
            self.timer.start()
            self.play_button.setText("Pause")

    def export_settings(self) -> None:
        if not self.has_video:
            QMessageBox.information(self, "No video loaded", "Load a SIDE/TOP video pair first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save settings",
            str(PROJECT_ROOT / "marmoset_tracking_settings.json"),
            "JSON (*.json)",
        )
        if path:
            export_settings(
                Path(path),
                self.source_name,
                self.sync_config,
                self.mask_config,
                self.side_path,
                self.up_path,
                self.pair_settings.to_dict() if self.pair_settings is not None else None,
            )

    def export_track_data(self) -> None:
        if self._track_build_thread is None and self._analysis_csv_path is not None:
            path, _ = QFileDialog.getSaveFileName(self, "Save track data", str(PROJECT_ROOT / "track_data.csv"), "CSV (*.csv)")
            if path:
                try:
                    destination = Path(path)
                    if destination.resolve() != self._analysis_csv_path.resolve():
                        shutil.copyfile(self._analysis_csv_path, destination)
                except OSError as exc:
                    QMessageBox.warning(self, "Export failed", str(exc))
            return
        if self._track_build_thread is not None or not self._analysis_showing_build or not self.track_samples or self._track_cache_key != self._track_build_key():
            QMessageBox.information(self, "No current track data", "Build track data for the current video and settings first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save track data", str(PROJECT_ROOT / "track_data.csv"), "CSV (*.csv)")
        if path:
            try:
                export_track_csv(Path(path), self.track_samples)
            except OSError as exc:
                QMessageBox.warning(self, "Export failed", str(exc))

    def export_current_detections(self) -> None:
        if not self.has_video:
            QMessageBox.information(self, "No video loaded", "Load a SIDE/TOP video pair first.")
            return
        if self._live_seed_unverified:
            QMessageBox.information(self, "Unverified candidates", "The displayed boxes are color candidates after seeking, not tracked detections. Reselect and resume before exporting tracked coordinates.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save detections",
            str(PROJECT_ROOT / f"detections_side_{self.current_frame:04d}_top_{self.current_up_frame:04d}.csv"),
            "CSV (*.csv)",
        )
        if path:
            export_detections_csv(
                Path(path),
                self.source_name,
                self.current_frame,
                self.current_up_frame,
                self.detections,
                {point.label: (point.x, point.y, point.z) for point in self.coordinate_points},
            )

    def export_sync_map(self) -> None:
        if not self.has_video:
            QMessageBox.information(self, "No video loaded", "Load a SIDE/TOP video pair first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save sync map",
            str(PROJECT_ROOT / "sync_map.csv"),
            "CSV (*.csv)",
        )
        if path:
            self.syncer.export_csv(Path(path))
