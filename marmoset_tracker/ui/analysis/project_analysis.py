from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from math import dist, isfinite
from os.path import normcase
from pathlib import Path
from statistics import fmean

from PyQt6.QtCore import QSettings, Qt
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ...recording_statistics import RecordingComparison, compare_recordings
from ...track_analysis import TrackSample, movement_steps
from ..widgets.movement_control import MovementRadiusControl
from .project_charts import ConditionDotPlot
from .project_timeseries import ProjectTimeSeriesPlot
from ..tracking_style import TRACKING_STYLE


def _read_track_samples(path: Path) -> list[TrackSample]:
    samples: list[TrackSample] = []
    seen: set[tuple[str, int]] = set()
    required = {"side_frame_zero_based", "label", "x_mm", "y_mm", "z_mm", "interpolated", "status"}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("Required track CSV columns are missing")
        for line_number, row in enumerate(reader, start=2):
            try:
                frame = int(row["side_frame_zero_based"])
                top_text = (row.get("top_frame_zero_based") or "").strip()
                try:
                    top_frame = int(top_text) if top_text else None
                except ValueError:
                    top_frame = None
                label = row["label"].strip()
                point = tuple(float(row[key]) for key in ("x_mm", "y_mm", "z_mm"))
                flag = row["interpolated"].strip().lower()
                if frame < 0 or not label or not all(isfinite(value) for value in point):
                    raise ValueError("Invalid frame, label, or coordinate")
                if flag not in {"true", "false", "1", "0"}:
                    raise ValueError("Invalid interpolation flag")
                if (label, frame) in seen:
                    raise ValueError("Duplicate label and frame")
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                raise ValueError(f"Invalid data at line {line_number}: {exc}") from exc
            seen.add((label, frame))
            samples.append(TrackSample(frame, top_frame, label, *point, flag in {"true", "1"}, row.get("status") or ""))
    return sorted(samples, key=lambda sample: (sample.frame, sample.label))


def _read_track_csv(path: Path, *, include_status: bool = False) -> dict[str, list[tuple]]:
    tracks: dict[str, list[tuple]] = defaultdict(list)
    for sample in _read_track_samples(path):
        row = (sample.frame, (sample.x, sample.y, sample.z), sample.interpolated)
        tracks[sample.label].append(row + (sample.status,) if include_status else row)
    return {label: sorted(values) for label, values in tracks.items()}


def _track_metrics(values: list[tuple], radius_mm: float = 0.0) -> tuple[int, int, int, float, float | None]:
    steps = [step for _, step in movement_steps(values, radius_mm)]
    distance = sum(steps)
    return len(values), sum(1 for row in values if row[2]), len(steps), distance, distance / len(steps) if steps else None


def _distance_means(tracks: dict) -> dict[tuple[str, str], tuple[int, float]]:
    """Each dyad uses its own intersection of observed SIDE frames."""
    points = {label: {row[0]: row[1] for row in rows} for label, rows in tracks.items()}
    order = {"red": 0, "green": 1, "yellow": 2}
    means = {}
    for a, b in combinations(sorted(points, key=lambda s: (order.get(s, 3), s)), 2):
        left, right = points[a], points[b]
        shared = left.keys() & right.keys()
        if shared:
            means[a, b] = len(shared), fmean(dist(left[i], right[i]) for i in shared)
    return means


def _p_value(p: float) -> str:
    if p < 0.000001:
        return "<0.000001"
    return f"{p:.6f}" if p < 0.001 else f"{p:.4f}"


def _p_label(p: float) -> str:
    value = _p_value(p)
    return f"p{value}" if value.startswith("<") else f"p={value}"


def _bracket_label(p: float) -> str:
    stars = "*" * sum(p < threshold for threshold in (0.05, 0.01, 0.001, 0.0001))
    return stars or _p_label(p)


@dataclass
class RecordingPlot:
    """Data and statistical annotations shared by the preview and publication figure."""

    title: str
    unit: str
    recordings: dict[str, str]
    rows: list[dict]
    pairwise: bool
    test: str
    result: RecordingComparison
    jitter: str

    @property
    def summary(self) -> str:
        if self.test == "none" or self.result.message:
            return self.result.message
        if self.test == "welch":
            return "Two-sided Welch t-tests   ·   Holm adjustment"
        k = len(self.result.bars)
        df_error = sum(bar.n for bar in self.result.bars.values()) - k
        return (f"One-way ANOVA     F({k - 1}, {df_error}) = {self.result.f_statistic:.4g}"
                f"     {_p_label(self.result.p_value)}")

    @property
    def brackets(self) -> dict[tuple[str, str], str]:
        return {pair: _bracket_label(p) for pair, p in self.result.post_hoc.items() if p is not None}


class PairComparisonMenu(QMenu):
    """Apply individual checks while the user is choosing video pairs."""

    def mouseReleaseEvent(self, event) -> None:
        action = self.actionAt(event.position().toPoint())
        if event.button() == Qt.MouseButton.LeftButton and action and action.isEnabled():
            action.trigger()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.close()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Space:
            action = self.activeAction()
            if action and action.isEnabled():
                action.trigger()
            event.accept()
            return
        super().keyPressEvent(event)


class ProjectAnalysisPanel(QWidget):
    def __init__(self, parent=None, *, session_settings: QSettings | None = None) -> None:
        super().__init__(parent)
        self.setStyleSheet(TRACKING_STYLE)
        self.entries: list[dict] = []
        self.project_dir: Path | None = None
        self.project_path: Path | None = None
        self.session_settings = session_settings
        self._included_pair_ids: set[str] | None = None
        self.movement_rows: list[dict] = []
        self.distance_rows: list[dict] = []
        self.selected_pair_id: str | None = None
        self.tracks_by_pair: dict[str, dict] = {}

        self.comparison_button = QPushButton()
        self.comparison_button.setToolTip("Choose the recordings to include in the comparison graphs and tables.")
        self.comparison_menu = PairComparisonMenu(self.comparison_button)
        self.comparison_menu.setToolTipsVisible(True)
        self.comparison_menu.triggered.connect(self._comparison_pair_toggled)
        self.comparison_button.setMenu(self.comparison_menu)
        self.metric_combo = QComboBox()
        self.metric_combo.addItem("Total movement distance", "distance")
        self.metric_combo.addItem("Mean movement per frame", "mean")
        self.time_metric = QComboBox()
        self.time_metric.addItem("Movement per frame", "movement")
        self.time_metric.addItem("Red–green distance", "inter_distance")
        self.metric_label = QLabel("&Metric")
        self.test_combo = QComboBox()
        self.test_combo.addItem("Descriptive", "none")
        self.test_combo.addItem("Welch t-test", "welch")
        self.test_combo.addItem("One-way ANOVA", "anova")
        self.test_combo.setCurrentIndex(2)
        self.test_label = QLabel("&Test")
        self.test_label.setBuddy(self.test_combo)
        self.reference_combo = QComboBox()
        self.reference_combo.setMinimumContentsLength(14)
        self.reference_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.reference_combo.setToolTip("Filter the display while keeping the adjustment across all comparisons.")
        self.reference_label = QLabel("&Reference")
        self.reference_label.setBuddy(self.reference_combo)
        self.pair_combo = QComboBox()
        self.pair_combo.addItem("No project open", None)
        self.pair_combo.setEnabled(False)
        self.pair_combo.setMinimumContentsLength(18)
        self.pair_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        pair_label = QLabel("&Inspect pair")
        pair_label.setBuddy(self.pair_combo)
        self.data_button = QPushButton("Project &data")
        menu = QMenu(self.data_button)
        self.data_button.setMenu(menu)
        self.import_action = menu.addAction("Import Track CSV...")
        self.export_action = menu.addAction("Export Selected CSV...")
        self.export_figures_action = menu.addAction("Export comparison &figures...", self._export_figures)
        menu.addSeparator()
        menu.addAction("Reload results", self.refresh)
        toolbar = QHBoxLayout()
        toolbar.addWidget(self.comparison_button)
        toolbar.addWidget(self.metric_label)
        toolbar.addWidget(self.metric_combo)
        toolbar.addWidget(self.time_metric)
        self.movement_radius = MovementRadiusControl()
        self.radius_label = QLabel("Jitter radius")
        toolbar.addWidget(self.radius_label)
        toolbar.addWidget(self.movement_radius)
        toolbar.addWidget(self.test_label)
        toolbar.addWidget(self.test_combo)
        toolbar.addWidget(self.reference_label)
        toolbar.addWidget(self.reference_combo)
        toolbar.addStretch(1)
        toolbar.addWidget(pair_label)
        toolbar.addWidget(self.pair_combo)
        toolbar.addWidget(self.data_button)

        self.pair_table = self._table(["Pair", "Condition", "Subject", "Label", "Points", "Interp.", "Steps", "Distance\n(mm)", "Mean step\n(mm/frame)"], 4)
        self.recording_table = self._table(["Pair", "Animals (n)", "Mean", "SEM"], 1)
        self.pair_distance_table = self._table(["Recording", "Animal pair", "Subject IDs", "Shared frames", "Mean (mm)"], 3)
        for table in (self.pair_table, self.pair_distance_table):
            table.currentCellChanged.connect(self._pair_row_changed)
        self.pair_results = self._stack(self.pair_table, self.pair_distance_table)
        pairs = QWidget()
        pair_layout = QVBoxLayout(pairs)
        pair_layout.setContentsMargins(0, 0, 0, 0)
        pair_layout.setSpacing(4)
        title = QLabel("Video pair results")
        title.setObjectName("analysisHeading")
        title.setMinimumHeight(max(24, title.fontMetrics().height() + 8))
        pair_layout.addWidget(title)
        pair_layout.addWidget(self.pair_results)
        means = QWidget()
        means_layout = QVBoxLayout(means)
        means_layout.setContentsMargins(0, 0, 0, 0)
        means_layout.setSpacing(4)
        means_title = QLabel("Recording means")
        means_title.setObjectName("analysisHeading")
        means_layout.addWidget(means_title)
        means_layout.addWidget(self.recording_table)
        tables = QSplitter(Qt.Orientation.Vertical)
        tables.setChildrenCollapsible(False)
        tables.addWidget(pairs)
        tables.addWidget(means)
        tables.setSizes([340, 170])

        self.recording_chart = ConditionDotPlot(compact=True)
        self.anova_label = QLabel()
        self.anova_label.setObjectName("analysisHeading")
        self.test_note = QLabel()
        self.test_note.setObjectName("analysisNote")
        for label in (self.anova_label, self.test_note):
            label.setWordWrap(True)
            label.setContentsMargins(6, 0, 6, 0)
            label.setTextFormat(Qt.TextFormat.PlainText)
        self.post_hoc_table = self._table(["Comparison", "Mean Δ", "Adjusted p"], 1)
        self.post_hoc_table.setAccessibleName("Group comparisons by recording")
        self.post_hoc_table.horizontalHeaderItem(1).setToolTip("First recording mean minus second recording mean")
        self.post_hoc_table.horizontalHeaderItem(2).setToolTip("Adjusted p across all valid recording comparisons")
        self.distance_chart = ConditionDotPlot(compact=True)
        self.movement_time_chart = ProjectTimeSeriesPlot()
        self.distance_time_chart = ProjectTimeSeriesPlot()
        self.time_series = self._stack(self.movement_time_chart, self.distance_time_chart)
        self.notes = QPlainTextEdit()
        self.notes.setReadOnly(True)
        self.notes.setAccessibleName("Project result notes")
        self.views = QTabWidget()
        self.views.setObjectName("analysisViews")
        self.views.addTab(self.recording_chart, "Recording comparison")
        self.views.addTab(self.distance_chart, "Pairwise distance")
        self.views.addTab(self.time_series, "Pair over time")
        self.views.addTab(self.notes, "Data notes")
        results = QWidget()
        results_layout = QVBoxLayout(results)
        results_layout.setContentsMargins(0, 0, 0, 0)
        results_layout.setSpacing(4)
        results_layout.addWidget(self.views, 1)
        results_layout.addWidget(self.anova_label)
        results_layout.addWidget(self.test_note)
        results_layout.addWidget(self.post_hoc_table)
        workspace = QSplitter(Qt.Orientation.Horizontal)
        workspace.setChildrenCollapsible(False)
        workspace.addWidget(tables)
        workspace.addWidget(results)
        workspace.setSizes([695, 545])
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(6)
        layout.addLayout(toolbar)
        layout.addWidget(workspace, 1)
        self.views.currentChanged.connect(self._update_charts)
        for combo in (self.metric_combo, self.time_metric, self.test_combo, self.reference_combo):
            combo.currentIndexChanged.connect(self._update_charts)
        self.movement_radius.valueChanged.connect(self._movement_radius_changed)
        self.clear_project()

    @staticmethod
    def _stack(first: QWidget, second: QWidget) -> QStackedWidget:
        stack = QStackedWidget()
        stack.addWidget(first)
        stack.addWidget(second)
        return stack

    @staticmethod
    def _table(headers: list[str], first_numeric: int) -> QTableWidget:
        table = QTableWidget(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.setAlternatingRowColors(True)
        table.setShowGrid(False)
        table.setWordWrap(False)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        table.verticalHeader().hide()
        table.verticalHeader().setDefaultSectionSize(max(24, table.fontMetrics().height() + 6))
        header = table.horizontalHeader()
        header.setMinimumSectionSize(38)
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col, text in enumerate(headers):
            item = table.horizontalHeaderItem(col)
            item.setTextAlignment((Qt.AlignmentFlag.AlignRight if col >= first_numeric else Qt.AlignmentFlag.AlignLeft) | Qt.AlignmentFlag.AlignVCenter)
            item.setToolTip({"Interp.": "Interpolated coordinates", "Steps": "Consecutive SIDE frame steps"}.get(text, text.replace("\n", " ")))
        return table

    @staticmethod
    def comparison_settings_key(path: Path) -> str:
        digest = sha256(normcase(str(path.resolve())).encode("utf-8")).hexdigest()
        return f"projectComparison/{digest}/recordings"

    def set_project(self, entries: list[dict], project_dir: str | Path, project_path: str | Path | None = None) -> None:
        path = Path(project_path or project_dir)
        if self.project_path != path:
            self._included_pair_ids = None
            key = self.comparison_settings_key(path)
            if self.session_settings is not None and self.session_settings.contains(key):
                self._included_pair_ids = set(self.session_settings.value(key, type=list))
        self.project_path = path
        self.entries = list(entries)
        self.project_dir = Path(project_dir)
        self.refresh()

    def clear_project(self) -> None:
        self.entries = []
        self.project_dir = None
        self.project_path = None
        self._included_pair_ids = None
        self.selected_pair_id = None
        self.refresh()

    def set_selected_pair(self, pair_id: str | None) -> None:
        self.selected_pair_id = pair_id
        self._select_inspected_row()
        self._update_time_charts()

    def _select_inspected_row(self) -> None:
        pair_id = self.selected_pair_id
        self.import_action.setEnabled(pair_id is not None)
        self.export_action.setEnabled(pair_id is not None)
        for table in (self.pair_table, self.pair_distance_table):
            selected = table.currentRow()
            if selected >= 0 and table.item(selected, 0).data(Qt.ItemDataRole.UserRole) == pair_id:
                continue
            row = next((row for row in range(table.rowCount())
                        if pair_id is not None and table.item(row, 0).data(Qt.ItemDataRole.UserRole) == pair_id), -1)
            table.blockSignals(True)
            table.setCurrentCell(row, 0 if row >= 0 else -1)
            if row < 0:
                table.clearSelection()
            table.blockSignals(False)

    def _pair_row_changed(self, row: int, _column: int, _previous_row: int, _previous_column: int) -> None:
        if row < 0 or not self.pair_combo.isEnabled():
            return
        item = self.sender().item(row, 0)
        if item is not None:
            index = self.pair_combo.findData(item.data(Qt.ItemDataRole.UserRole))
            if index >= 0:
                self.pair_combo.setCurrentIndex(index)

    def refresh(self) -> None:
        self.tracks_by_pair = {}
        self._movement_metrics: dict[str, dict[str, tuple]] = {}
        self._distance_metrics: dict[str, dict[tuple[str, str], tuple[int, float]]] = {}
        self.comparison_menu.clear()
        self.data_button.setEnabled(self.project_dir is not None)
        issues = []
        for entry in self.entries:
            name = str(entry.get("name") or "Unnamed pair")
            pair_id = entry["id"]
            action = self.comparison_menu.addAction(name.replace("&", "&&"))
            action.setData(pair_id)
            action.setEnabled(False)
            csv_path = entry.get("csv_path")
            if not csv_path:
                reason = entry.get("result_status") or "No project CSV"
                action.setToolTip(reason)
                issues.append(f"{name}: {reason}")
                continue
            if entry.get("result_provenance") == "imported_unverified":
                issues.append(f"{name}: imported CSV; video and settings not verified")
            if entry.get("quality_note"):
                issues.append(f"{name}: {entry['quality_note']}")
            try:
                tracks = _read_track_csv(self.project_dir / str(csv_path), include_status=True)
            except (OSError, ValueError, UnicodeError, csv.Error) as exc:
                action.setToolTip(str(exc))
                issues.append(f"{name}: {exc}")
                continue
            if not tracks:
                action.setToolTip("No coordinate samples in the track CSV.")
                issues.append(f"{name}: {action.toolTip()}")
                continue
            action.setCheckable(True)
            action.setEnabled(True)
            action.setChecked(self._included_pair_ids is None or pair_id in self._included_pair_ids)
            self.tracks_by_pair[pair_id] = tracks
            self._movement_metrics[pair_id] = {label: _track_metrics(values, self.movement_radius.value())
                                               for label, values in sorted(tracks.items())}
            self._distance_metrics[pair_id] = _distance_means(tracks)
        self.views.setTabText(self.views.indexOf(self.notes), f"Data notes ({len(issues)})" if issues else "Data notes")
        method = (
            "Movement includes estimated and interpolated coordinates. Steps require consecutive SIDE frames and exclude reselection and reacquisition boundaries.\n\n"
            "Pairwise distance averages 3D distances on shared SIDE frames separately for each animal pair. "
            "Each dot represents one pair. The bar and descriptive SEM give each pair equal weight. "
            "Pairs can share animals, so distance tests are exploratory. "
            "Compare recordings with matching duration, settings and calibration.\n\n"
            "Recording comparison gives each animal equal weight. Each dot represents one animal. Bars show mean ± SEM. "
            "Each recording is a group. One-way ANOVA and Tukey comparisons assume equal variances. "
            "Welch t-tests use separate variances and two-sided p-values with Holm adjustment. "
            "Both tests assume independent observations. Repeated animals can violate this assumption.\n\n"
            "Brackets show stars for adjusted p below .05 and the adjusted p-value otherwise. Reference filters the display only. "
            "Stars use the unrounded adjusted p (* < .05, ** < .01, *** < .001, **** < .0001). "
            "A dash indicates an undefined test."
        )
        self.notes.setPlainText("\n\n".join([*issues, method]))
        self._update_comparison()
        self._update_time_charts()

    def _comparison_pair_toggled(self, action) -> None:
        if self._included_pair_ids is None:
            self._included_pair_ids = set(self.tracks_by_pair)
        if action.isChecked():
            self._included_pair_ids.add(action.data())
        else:
            self._included_pair_ids.discard(action.data())
        if self.session_settings is not None and self.project_path is not None:
            key = self.comparison_settings_key(self.project_path)
            self.session_settings.setValue(key, sorted(self._included_pair_ids))
        self._update_comparison()

    def _movement_radius_changed(self, radius_mm):
        for pair_id, tracks in self.tracks_by_pair.items():
            self._movement_metrics[pair_id] = {label: _track_metrics(values, radius_mm)
                                               for label, values in sorted(tracks.items())}
        self._update_comparison()
        self.movement_time_chart.set_tracks(self.tracks_by_pair.get(self.selected_pair_id, {}), "movement", radius_mm)

    def _update_comparison(self) -> None:
        self.movement_rows = []
        self.distance_rows = []
        self.pair_table.setRowCount(0)
        self.pair_distance_table.setRowCount(0)
        included = set(self.tracks_by_pair)
        if self._included_pair_ids is not None:
            included.intersection_update(self._included_pair_ids)
        self.compared_recordings = {}
        for entry in self.entries:
            pair_id = entry["id"]
            if pair_id not in included:
                continue
            name = str(entry.get("name") or "Unnamed pair")
            self.compared_recordings[pair_id] = name
            condition = str(entry.get("condition") or "Unassigned")
            subjects = {}
            for label, metrics in self._movement_metrics[pair_id].items():
                subject_key = {"red": "subject", "green": "subject_green", "yellow": "subject_yellow"}.get(label.lower())
                if subject_key is None and len(self._movement_metrics[pair_id]) == 1:
                    subject_key = "subject"
                subject = str(entry.get(subject_key) or "").strip()
                subjects[label] = subject
                count, interpolated, steps, distance, mean = metrics
                self._append(self.pair_table, [name, condition, subject, label, f"{count:,}", f"{interpolated:,}", f"{steps:,}", f"{distance:,.3f}" if steps else "—", f"{mean:,.3f}" if mean is not None else "—"], pair_id)
                if mean is not None:
                    self.movement_rows.append({"condition": condition, "label": label, "pair": name, "pair_id": pair_id,
                                               "subject": subject, "distance": distance, "mean": mean})
            for labels, (count, mean) in self._distance_metrics[pair_id].items():
                ids = tuple(subjects[label] for label in labels)
                label = "–".join(s.capitalize() for s in labels)
                subject = " / ".join(s or "?" for s in ids) if any(ids) else ""
                self.distance_rows.append({"pair_id": pair_id, "pair": name, "label": label,
                                           "subject": subject, "value": mean})
                self._append(self.pair_distance_table, [name, label, subject, f"{count:,}", f"{mean:,.3f}"], pair_id)
        for table in (self.pair_table, self.pair_distance_table):
            table.setColumnHidden(2, not any(table.item(row, 2).text() for row in range(table.rowCount())))
        self.comparison_button.setText(f"Compare pairs ({len(included)}/{len(self.tracks_by_pair)})")
        self.comparison_button.setEnabled(bool(self.tracks_by_pair))
        self.export_figures_action.setEnabled(bool(self.movement_rows or self.distance_rows))
        reference = self.reference_combo.currentData()
        self.reference_combo.blockSignals(True)
        self.reference_combo.clear()
        self.reference_combo.addItem("All pairs", None)
        for key, name in self.compared_recordings.items():
            self.reference_combo.addItem(name, key)
        self.reference_combo.setCurrentIndex(max(0, self.reference_combo.findData(reference)))
        self.reference_combo.blockSignals(False)
        self._update_charts()
        self._select_inspected_row()

    def _update_charts(self) -> None:
        view = self.views.currentWidget()
        comparing = view in (self.recording_chart, self.distance_chart)
        timeline = view is self.time_series
        pairwise = view is self.distance_chart
        over_time_distance = timeline and self.time_metric.currentData() == "inter_distance"
        test = self.test_combo.currentData() if comparing else "none"
        self.metric_combo.setVisible(view is self.recording_chart)
        self.time_metric.setVisible(timeline)
        self.metric_label.setVisible(timeline or view is self.recording_chart)
        self.metric_label.setBuddy(self.time_metric if timeline else self.metric_combo)
        for widget in (self.movement_radius, self.radius_label):
            widget.setVisible(view is self.recording_chart or (timeline and not over_time_distance))
        for widget in (self.test_label, self.test_combo, self.reference_label, self.reference_combo):
            widget.setVisible(comparing)
        self.reference_combo.setEnabled(test != "none" and len(self.compared_recordings) > 2)
        self.time_series.setCurrentIndex(int(over_time_distance))
        self.pair_results.setCurrentIndex(int(pairwise or over_time_distance))
        metric = "mean" if timeline else self.metric_combo.currentData()
        plot = self._recording_plot("pairwise" if pairwise or over_time_distance else metric, test)
        self._show_recording_results(plot)
        if not comparing:
            return
        chart = self.distance_chart if pairwise else self.recording_chart
        if not self.compared_recordings:
            chart.empty_message = "Choose a pair in Compare pairs." if self.tracks_by_pair else "No available track results."
        elif pairwise:
            chart.empty_message = "No animal pairs share frames in the selected recordings."
        else:
            chart.empty_message = "No consecutive movement steps in the selected recordings."
        title = f"{plot.title} ({plot.jitter})" if plot.jitter else plot.title
        chart.set_data(plot.rows, title, plot.unit, recordings=plot.recordings, bars=plot.result.bars,
                       brackets=plot.brackets, pairwise=pairwise)

    def _recording_plot(self, metric: str, test: str) -> RecordingPlot:
        pairwise = metric == "pairwise"
        if pairwise:
            rows = self.distance_rows
            title, unit = "Mean pairwise distance", "mm"
        else:
            rows = [{**row, "value": row[metric]} for row in self.movement_rows]
            unit = "mm/frame" if metric == "mean" else "mm"
            title = "Mean movement per frame" if metric == "mean" else "Total movement distance"
        radius = 0 if pairwise else self.movement_radius.value()
        jitter = f"{radius:g} mm jitter radius" if radius else ""
        result = compare_recordings(self.compared_recordings, rows, test=test, pairwise=pairwise)
        # Filter only after computing the full family of adjusted probabilities.
        reference = self.reference_combo.currentData()
        if reference:
            result.post_hoc = {pair: p for pair, p in result.post_hoc.items() if reference in pair}
        return RecordingPlot(title, unit, self.compared_recordings, rows, pairwise, test, result, jitter)

    def _show_recording_results(self, plot: RecordingPlot) -> None:
        result, unit, pairwise = plot.result, plot.unit, plot.pairwise
        self.recording_table.setRowCount(0)
        for column, caption in ((0, "Recording"), (1, "Pairs (n)" if pairwise else "Animals (n)"),
                                (2, f"Mean ({unit})"), (3, f"SEM ({unit})")):
            header = self.recording_table.horizontalHeaderItem(column)
            header.setText(caption)
            header.setToolTip(caption)
        decimals = 4 if unit == "mm/frame" else 3
        for key, bar in result.bars.items():
            sem = f"{bar.sem:,.{decimals}f}" if bar.sem is not None else "—"
            mean = f"{bar.mean:,.{decimals}f}"
            self._append(self.recording_table, [self.compared_recordings[key], str(bar.n), mean, sem], key)

        table = self.post_hoc_table
        table.setRowCount(0)
        table.hide()
        visible = plot.test != "none" and bool(result.bars)
        self.anova_label.setText(plot.summary if visible else "")
        self.anova_label.setVisible(visible)
        self.test_note.setVisible(visible and not result.message)
        if not visible or result.message:
            return

        if plot.test == "anova":
            comparison, adjustment = "Post hoc · Tukey HSD", "Tukey p"
        else:
            comparison, adjustment = "Welch comparison", "Holm p"
        self.test_note.setText("Exploratory · Animal pairs share individuals." if pairwise else
                               "Exploratory · Animals may recur across recordings.")
        table.horizontalHeaderItem(0).setText(comparison)
        table.horizontalHeaderItem(1).setText(f"Δ ({unit})")
        table.horizontalHeaderItem(2).setText(adjustment)
        for (left, right), p in result.post_hoc.items():
            name = f"{plot.recordings[left]} − {plot.recordings[right]}"
            delta = result.bars[left].mean - result.bars[right].mean
            difference = f"{delta:+,.1f}" if abs(delta) >= 100 else f"{delta:+.4g}"
            self._append(table, [name, difference, _p_value(p) if p is not None else "—"])
        height = table.horizontalHeader().sizeHint().height() + 2 * table.frameWidth()
        table.setFixedHeight(height + min(4, table.rowCount()) * table.verticalHeader().defaultSectionSize())
        table.setVisible(table.rowCount() > 0)

    def _export_figures(self) -> None:
        from .analysis_view import choose_figure_path

        if not self.export_figures_action.isEnabled():
            return
        stem = self.project_path.stem.replace(".", "_") if self.project_path else "Project"
        output = choose_figure_path(self, stem, prefix=True)
        if output is None:
            return
        files = []
        issues = []
        test = self.test_combo.currentData()
        for metric, suffix in (("distance", "total_movement"), ("mean", "mean_movement"),
                               ("pairwise", "pairwise_distance")):
            plot = self._recording_plot(metric, test)
            if not plot.result.bars:
                issues.append(f"{plot.title}: no data for the selected recordings.")
                continue
            files.append((plot, output.with_name(f"{output.stem}_{suffix}{output.suffix}")))
        existing = {path for _, path in files if path.exists()}
        if existing:
            preview = "\n".join(sorted(path.name for path in existing))
            if QMessageBox.question(
                self, "Replace existing figures?", f"Replace {len(existing)} existing file(s)?\n\n{preview}",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
            ) != QMessageBox.StandardButton.Yes:
                return

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            from ..publication_plots import export_recording_figure
            for plot, path in files:
                try:
                    if path not in existing and path.exists():
                        raise FileExistsError("File appeared during export")
                    export_recording_figure(plot, path)
                except Exception as exc:
                    issues.append(f"{path.name}: {exc}")
        finally:
            QApplication.restoreOverrideCursor()
        if issues:
            QMessageBox.warning(self, "Some figures were skipped", "\n".join(issues))

    def _update_time_charts(self) -> None:
        tracks = self.tracks_by_pair.get(self.selected_pair_id, {})
        self.movement_time_chart.set_tracks(tracks, "movement", self.movement_radius.value())
        self.distance_time_chart.set_tracks(tracks, "inter_distance")

    @staticmethod
    def _append(table: QTableWidget, values: list[str], pair_id: str | None = None) -> None:
        row = table.rowCount()
        table.insertRow(row)
        for column, value in enumerate(values):
            item = QTableWidgetItem(value)
            item.setToolTip(value)
            item.setTextAlignment(Qt.AlignmentFlag(table.horizontalHeaderItem(column).textAlignment()))
            if column == 0:
                item.setData(Qt.ItemDataRole.UserRole, pair_id)
            table.setItem(row, column, item)
