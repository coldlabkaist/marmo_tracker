from __future__ import annotations

import csv
from dataclasses import asdict
import json
from math import isfinite
from pathlib import Path
import tempfile

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ...pose_metrics import summarize_pose_tracks
from ..analysis.project_charts import ConditionDotPlot
from ..analysis.subject_condition_chart import SubjectConditionChart


class PoseSummaryPanel(QWidget):
    """Descriptive, track-level 2D movement and data-quality summaries."""

    COLUMNS = [
        ("Dataset", "dataset"), ("Condition", "condition"), ("Subject ID", "subject_id"),
        ("Track", "track"), ("Unit", "unit"), ("Retained", "retained_frames"),
        ("Non-interpolated", "observed_frames"), ("Interpolated", "interpolated_frames"),
        ("Keypoint-mean frames (non-interpolated)", "fallback_frames"), ("Ambiguous frames", "duplicate_frames"),
        ("Invalid points", "invalid_centroids"), ("Gaps", "missing_gaps"),
        ("Missing frames in gaps", "missing_frames_between"), ("Consecutive steps", "contiguous_steps"),
        ("Distance (unit)", "distance"), ("Mean movement (unit/frame)", "mean_step"),
    ]

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.rows: list[dict] = []
        self.context: dict = {}
        self.visible_rows: list[dict] = []

        self.unit_combo = QComboBox()
        self.metric_combo = QComboBox()
        self.metric_combo.addItem("Mean movement per frame", "mean_step")
        self.metric_combo.addItem("Distance over consecutive frames", "distance")
        self.subject_filter = QComboBox()
        self.condition_filter = QComboBox()
        self.comparison_combo = QComboBox()
        self.comparison_combo.addItem("Recordings by condition", "recordings")
        self.comparison_combo.addItem("Subjects by condition", "subjects")
        self.export_visible_button = QPushButton("Export filtered rows...")
        self.export_visible_button.clicked.connect(lambda: self.export_csv(visible_only=True))

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Coordinate unit"))
        controls.addWidget(self.unit_combo)
        controls.addWidget(QLabel("Metric"))
        controls.addWidget(self.metric_combo)
        controls.addStretch(1)
        controls.addWidget(self.export_visible_button)

        filters = QHBoxLayout()
        filters.addWidget(QLabel("Subject"))
        filters.addWidget(self.subject_filter)
        filters.addWidget(QLabel("Condition"))
        filters.addWidget(self.condition_filter)
        filters.addWidget(QLabel("Compare"))
        filters.addWidget(self.comparison_combo)
        filters.addStretch(1)

        self.chart = ConditionDotPlot(compact=True)
        self.subject_chart = SubjectConditionChart()
        self.charts = QStackedWidget()
        self.charts.addWidget(self.chart)
        self.charts.addWidget(self.subject_chart)
        self.table = QTableWidget(0, len(self.COLUMNS))
        for column, (label, key) in enumerate(self.COLUMNS):
            header = QTableWidgetItem(label)
            if key == "fallback_frames":
                header.setToolTip("Counts frames using the mean of valid keypoints before interpolation, whether selected explicitly or used as a fallback.")
            self.table.setHorizontalHeaderItem(column, header)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)

        self.condition_table = QTableWidget(0, 4)
        self.condition_table.setHorizontalHeaderLabels(["Condition", "Track records (n)", "Mean", "Unit"])
        self.condition_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.condition_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        tables = QWidget()
        table_layout = QVBoxLayout(tables)
        table_layout.setContentsMargins(0, 0, 0, 0)
        self.group_label = QLabel("Condition means (descriptive; n is track records)")
        table_layout.addWidget(self.group_label)
        table_layout.addWidget(self.condition_table, 1)
        table_layout.addWidget(QLabel("Per dataset / track and data quality"))
        table_layout.addWidget(self.table, 2)

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(self.charts)
        splitter.addWidget(tables)
        splitter.setSizes([380, 260])
        layout = QVBoxLayout(self)
        layout.addLayout(controls)
        layout.addLayout(filters)
        layout.addWidget(splitter, 1)
        self.unit_combo.currentIndexChanged.connect(self._update_view)
        self.metric_combo.currentIndexChanged.connect(self._update_view)
        self.subject_filter.currentIndexChanged.connect(self._update_view)
        self.condition_filter.currentIndexChanged.connect(self._update_view)
        self.comparison_combo.currentIndexChanged.connect(self._update_view)
        self._update_view()

    def set_records(self, records: list, context: dict | None = None, *, metrics: dict | None = None) -> None:
        self.context = dict(context or {})
        rows = []
        for record in records:
            dataset_tracks = record.dataset.tracks
            tracks = metrics[record.dataset.path] if metrics is not None else summarize_pose_tracks(record)
            for metric in tracks:
                row = asdict(metric)
                # Labels can change independently of the numerical analysis.
                row["dataset"] = record.name
                row["condition"] = record.condition
                row["subject_id"] = (record.subject_id if len(dataset_tracks) == 1
                                     and metric.track == dataset_tracks[0] else "")
                row["roi_points_json"] = json.dumps(record.roi_points, ensure_ascii=False, separators=(",", ":"))
                row["coordinate_x_upper"] = record.x_upper
                row["coordinate_y_upper"] = record.y_upper
                rows.append(row)
        self.rows = rows
        selected_unit = self.unit_combo.currentData()
        units = sorted({row["unit"] for row in self.rows})
        self.unit_combo.blockSignals(True)
        self.unit_combo.clear()
        if not units:
            self.unit_combo.addItem("No data", None)
        else:
            for unit in units:
                self.unit_combo.addItem(unit, unit)
            index = self.unit_combo.findData(selected_unit)
            self.unit_combo.setCurrentIndex(max(0, index))
        self.unit_combo.blockSignals(False)
        for combo, key, label in ((self.subject_filter, "subject_id", "All subjects"),
                                  (self.condition_filter, "condition", "All conditions")):
            previous = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            combo.addItem(label, None)
            for value in sorted({str(row[key] or "") for row in rows}, key=lambda text: (not bool(text), text.casefold())):
                combo.addItem(value if value else "(Unassigned / multi-track)", value)
            index = combo.findData(previous) if previous is not None else 0
            combo.setCurrentIndex(max(0, index))
            combo.blockSignals(False)
        self._update_view()

    def rename_dataset(self, path: Path, name: str) -> None:
        source = str(path.resolve())
        for row in self.rows:
            if row["dataset_path"] == source:
                row["dataset"] = name
        self._update_view()

    def _update_view(self) -> None:
        unit = self.unit_combo.currentData()
        metric = self.metric_combo.currentData() or "mean_step"
        subject = self.subject_filter.currentData()
        condition = self.condition_filter.currentData()
        visible = [row for row in self.rows if row["unit"] == unit
                   and (subject is None or row["subject_id"] == subject)
                   and (condition is None or row["condition"] == condition)] if unit is not None else []
        visible.sort(key=lambda row: (not bool(row["subject_id"]), row["subject_id"].casefold(), row["condition"].casefold(), row["dataset"].casefold(), row["track"]))
        self.visible_rows = visible
        self.table.setRowCount(0)
        for row in visible:
            index = self.table.rowCount()
            self.table.insertRow(index)
            for col, (_label, key) in enumerate(self.COLUMNS):
                value = row[key]
                text = "—" if value is None else (f"{value:.4g}" if isinstance(value, float) else str(value))
                self.table.setItem(index, col, QTableWidgetItem(text))
        plot_rows = [{"condition": row["condition"] or "Unassigned", "label": "pair",
                      "pair": f"{row['dataset']} / {row['track']}", "subject": row["subject_id"],
                      "value": row[metric]}
                     for row in visible if row[metric] is not None and isfinite(row[metric])]
        subject_mode = self.comparison_combo.currentData() == "subjects"
        groups = {}
        for row in (visible if subject_mode else plot_rows):
            if subject_mode:
                subject_id = str(row["subject_id"] or "").strip()
                condition_name = str(row["condition"] or "").strip()
                value = row[metric]
                if not subject_id or not condition_name or condition_name.casefold() in {"unknown", "unassigned"} or value is None or not isfinite(value):
                    continue
                key = (subject_id, condition_name)
            else:
                key = row["condition"]
                value = row["value"]
            groups.setdefault(key, []).append(value)
        self.condition_table.setColumnCount(5 if subject_mode else 4)
        self.condition_table.setHorizontalHeaderLabels(["Subject ID", "Condition", "Recordings (n)", "Mean", "Unit"] if subject_mode else ["Condition", "Track records (n)", "Mean", "Unit"])
        self.group_label.setText("Subject and condition means (descriptive, equal weight per recording)" if subject_mode else "Condition means (descriptive; n is track records)")
        self.condition_table.setRowCount(0)
        for group, values in sorted(groups.items()):
            index = self.condition_table.rowCount()
            self.condition_table.insertRow(index)
            unit_label = f"{unit}/frame" if metric == "mean_step" else unit
            values_to_show = (*group, str(len(values)), f"{sum(values) / len(values):.4g}", unit_label) if subject_mode else (group, str(len(values)), f"{sum(values) / len(values):.4g}", unit_label)
            for col, value in enumerate(values_to_show):
                self.condition_table.setItem(index, col, QTableWidgetItem(value))
        title = "Mean movement per frame" if metric == "mean_step" else "Distance over consecutive frames"
        plot_unit = f"{unit}/frame" if metric == "mean_step" and unit is not None else (unit or "")
        self.chart.set_data(plot_rows, title, plot_unit, observation_name="track record", pair_legend="Track record")
        self.subject_chart.set_data(visible, metric, unit or "")
        self.charts.setCurrentWidget(self.subject_chart if subject_mode else self.chart)
        self.export_visible_button.setEnabled(bool(visible))

    def export_csv(self, visible_only: bool = False) -> None:
        rows_to_export = sorted(self.visible_rows if visible_only else self.rows,
                                key=lambda row: (not bool(row["subject_id"]), row["subject_id"].casefold(),
                                                 row["condition"].casefold(), row["dataset"].casefold(), row["track"]))
        if not rows_to_export:
            return
        filename, _ = QFileDialog.getSaveFileName(self, "Export 2D track summaries", "pose_track_summary.csv", "CSV (*.csv)")
        if not filename:
            return
        path = Path(filename)
        if path.suffix.lower() != ".csv":
            path = Path(str(path) + ".csv")
        if path.exists() and QMessageBox.question(self, "Replace CSV?", f"Replace the existing file?\n{path}") != QMessageBox.StandardButton.Yes:
            return
        fields = ["dataset", "dataset_path", "video_path", "condition", "subject_id", "track", "unit",
                  "coordinate_x_upper", "coordinate_y_upper", "roi_points_json", "confidence_threshold",
                  "centroid_choice", "interpolation_enabled", "max_interpolation_gap_frames", "centroid_count", "retained_frames",
                  "observed_frames", "interpolated_frames", "keypoint_mean_frames", "duplicate_frames",
                  "invalid_centroids", "contiguous_steps", "missing_gaps", "missing_frames_between",
                  "distance", "mean_step"]
        temporary = None
        try:
            with tempfile.NamedTemporaryFile("w", newline="", encoding="utf-8-sig", dir=path.parent,
                                             prefix="pose_summary_", suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                for row in rows_to_export:
                    data = {key: row.get(key, "") for key in fields}
                    data["confidence_threshold"] = self.context.get("confidence", "")
                    data["centroid_choice"] = self.context.get("centroid", "")
                    data["interpolation_enabled"] = self.context.get("interpolate", "")
                    data["max_interpolation_gap_frames"] = self.context.get("max_interpolation_gap", "")
                    data["keypoint_mean_frames"] = row["fallback_frames"]
                    writer.writerow(data)
            temporary.replace(path)
        except OSError as exc:
            QMessageBox.warning(self, "Export failed", str(exc))
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
