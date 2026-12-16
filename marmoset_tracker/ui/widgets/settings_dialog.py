from __future__ import annotations

from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from ...calibration import ROI_LABELS, calibration_problem, uses_top_planes
from ...project_settings import VideoPairSettings


class ProjectSettingsDialog(QDialog):
    def __init__(self, setting: VideoPairSettings, callbacks: dict[str, object], parent=None) -> None:
        super().__init__(parent)
        self.setting = setting
        self.callbacks = callbacks
        self.setWindowTitle("Project Settings")
        self.resize(560, 440)

        self.source_label = QLabel()
        self.anchor_label = QLabel()
        self.guide_model_label = QLabel()
        self.roi_labels = {}
        self.x_spin = self._size_spin(setting.cage_size_mm["x"])
        self.y_spin = self._size_spin(setting.cage_size_mm["y"])
        self.z_spin = self._size_spin(setting.cage_size_mm["z"])
        self.side_z_reference_combo = QComboBox()
        self.side_z_reference_combo.addItem("body center height", "centroid")
        self.side_z_reference_combo.addItem("floor contact (bbox bottom)", "bbox_bottom")
        self.top_axis_combo = QComboBox()
        self.top_axis_combo.addItem("rotated: TOP horizontal = cage depth", "swap_xy")
        self.top_axis_combo.addItem("standard: TOP horizontal = cage width", "standard")
        self.interpolation_check = QCheckBox("Enable interpolation")
        self.lens_check = QCheckBox("Enable lens correction")
        self.lens_check.setToolTip("Use Trace edges in a corner picker to calibrate each camera. "
                                   "Manual traces replace the 807 preset for this pair.")
        self.lens_label = QLabel()
        self.lens_label.setWordWrap(True)
        self.lens_check.toggled.connect(self._update_lens_label)
        self.interpolation_method_combo = QComboBox()
        self.interpolation_method_combo.addItem("linear between valid frames", "linear")
        self.interpolation_method_combo.addItem("nearest valid frame", "nearest")
        self.interpolation_method_combo.addItem("previous valid frame", "previous")

        info_group = QGroupBox("Video")
        info_layout = QFormLayout(info_group)
        info_layout.addRow("Source", self.source_label)
        info_layout.addRow("Anchors", self.anchor_label)
        info_layout.addRow("Coordinate guides", self.guide_model_label)
        cage_group = QGroupBox("Cage Size (mm)")
        cage_layout = QFormLayout(cage_group)
        cage_layout.addRow("X width", self.x_spin)
        cage_layout.addRow("Y depth", self.y_spin)
        cage_layout.addRow("Z height", self.z_spin)
        cage_layout.addRow("Lens correction", self.lens_check)
        cage_layout.addRow("Camera profile", self.lens_label)
        cage_layout.addRow("Interpolation", self.interpolation_check)
        cage_layout.addRow("Interpolation method", self.interpolation_method_combo)

        roi_group = QGroupBox("Coordinate ROIs")
        roi_layout = QGridLayout(roi_group)
        keys = ["side_front", "side_back", "up_ceiling", "up_floor"]
        if setting.roi_points.get("up"):
            keys.append("up")
        for row, key in enumerate(keys):
            label = ROI_LABELS[key]
            pick = QPushButton(f"Pick {label}")
            clear = QPushButton("Clear")
            clear.setAccessibleName(f"Clear {label}")
            pick.clicked.connect(lambda checked=False, k=key: self._run_callback("pick_roi", k))
            clear.clicked.connect(lambda checked=False, k=key: self._run_callback("clear_roi", k))
            self.roi_labels[key] = QLabel()
            roi_layout.addWidget(pick, row, 0)
            roi_layout.addWidget(self.roi_labels[key], row, 1)
            roi_layout.addWidget(clear, row, 2)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Close)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(info_group)
        layout.addWidget(cage_group)
        layout.addWidget(roi_group)
        layout.addStretch(1)
        layout.addWidget(buttons)
        self.refresh(setting)

    @staticmethod
    def _size_spin(value: float) -> QSpinBox:
        spin = QSpinBox()
        spin.setRange(1, 10000)
        spin.setValue(int(round(value)))
        spin.setSuffix(" mm")
        return spin

    def refresh(self, setting: VideoPairSettings) -> None:
        self.setting = setting
        self.source_label.setText(setting.source_name)
        self.anchor_label.setText(str(len(setting.sync_anchors)))
        if setting.guide_model_version < 1:
            message = "Re-pick SIDE guides"
        elif uses_top_planes(setting.roi_points):
            message = calibration_problem(setting.roi_points) or "3D from SIDE and TOP floor/ceiling"
        elif setting.roi_points.get("up"):
            message = "Single-plane TOP (legacy)"
        else:
            message = "Pick SIDE guides and both TOP planes"
        self.guide_model_label.setText(message)
        self.guide_model_label.setWordWrap(True)
        for key, label in self.roi_labels.items():
            label.setText(self._roi_text(key))
        for spin, key in [(self.x_spin, "x"), (self.y_spin, "y"), (self.z_spin, "z")]:
            if spin.value() != int(round(setting.cage_size_mm[key])):
                spin.setValue(int(round(setting.cage_size_mm[key])))
        self._set_combo_data(self.side_z_reference_combo, setting.side_z_reference)
        self._set_combo_data(self.top_axis_combo, setting.top_axis_mode)
        self.interpolation_check.setChecked(bool(setting.interpolation_enabled))
        self.lens_check.setChecked(setting.lens_correction)
        self._update_lens_label()
        self._set_combo_data(self.interpolation_method_combo, setting.interpolation_method)

    def _update_lens_label(self):
        profiles = self.setting.lens_profiles
        if not self.lens_check.isChecked():
            message = "Off (saved traces are retained)"
        elif profiles:
            items = []
            for view, name in (("side", "SIDE"), ("up", "TOP")):
                profile = profiles.get(view)
                frame = getattr(self.parent(), view + "_frame", None)
                state = "off"
                if profile:
                    count = len(profile["strokes"])
                    refined = profile.get("refined_strokes")
                    state = f"{len(refined)}/{count} refined" if refined else f"{count} traced"
                    if not profile["k"]:
                        state += ", no bend, off"
                    if frame is not None and frame.shape[:2] != (profile["height"], profile["width"]):
                        state = "size mismatch, off"
                items.append(f"{name} {state}")
            message = "Pair   |   " + "   |   ".join(items)
        else:
            message = "Auto 807 (SIDE 1080×1920, TOP 1920×1080 only)"
        self.lens_label.setText(message)

    def cage_size_mm(self) -> dict[str, float]:
        return {
            "x": float(self.x_spin.value()),
            "y": float(self.y_spin.value()),
            "z": float(self.z_spin.value()),
        }

    def side_z_reference(self) -> str:
        return str(self.side_z_reference_combo.currentData())

    def top_axis_mode(self) -> str:
        return str(self.top_axis_combo.currentData())

    def interpolation_enabled(self) -> bool:
        return bool(self.interpolation_check.isChecked())

    def interpolation_method(self) -> str:
        return str(self.interpolation_method_combo.currentData())

    def _roi_text(self, key: str) -> str:
        count = len(self.setting.roi_points.get(key, []))
        return f"{count}/4 points" if count else "not set"

    def _run_callback(self, name: str, key: str) -> None:
        self.setting.cage_size_mm = self.cage_size_mm()
        self.setting.side_z_reference = self.side_z_reference()
        self.setting.top_axis_mode = self.top_axis_mode()
        self.setting.interpolation_enabled = self.interpolation_enabled()
        self.setting.lens_correction = self.lens_check.isChecked()
        self.setting.interpolation_method = self.interpolation_method()
        callback = self.callbacks.get(name)
        if callable(callback):
            callback(key)

    @staticmethod
    def _set_combo_data(combo: QComboBox, value: str) -> None:
        for index in range(combo.count()):
            if combo.itemData(index) == value:
                combo.setCurrentIndex(index)
                return
