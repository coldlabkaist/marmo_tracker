from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import QGroupBox, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout


class _VideoLabel(QLabel):
    resized = pyqtSignal()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.resized.emit()


class VideoPanel(QGroupBox):
    def __init__(self, title: str, *, inline_header: bool = False) -> None:
        super().__init__("" if inline_header else title)
        self.info_label = QLabel("frame 0")
        self.info_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        self._frame_bgr: np.ndarray | None = None
        self._paint_overlay: Callable[[QPixmap], None] | None = None
        self.image_label = _VideoLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumSize(160, 120)
        self.image_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.image_label.setStyleSheet("background: #151715; color: #d9ddd7;")
        self.image_label.resized.connect(self._update_pixmap)

        layout = QVBoxLayout(self)
        if inline_header:
            self.setAccessibleName(title)
            self.setObjectName("trackingMonitor")
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(0)
            header = QHBoxLayout()
            header.setContentsMargins(10, 4, 10, 4)
            header.setSpacing(10)
            name = QLabel(title)
            name.setObjectName("monitorTitle")
            self.source_label = QLabel()
            self.source_label.setObjectName("monitorSource")
            self.source_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            self.info_label.setObjectName("monitorFrame")
            header.addWidget(name)
            header.addWidget(self.source_label, 1)
            header.addWidget(self.info_label)
            layout.addLayout(header)
        else:
            layout.addWidget(self.info_label)
        layout.addWidget(self.image_label, 1)

    def set_frame(
        self, frame_bgr: np.ndarray, frame_index: int, suffix: str = "",
        *, paint_overlay: Callable[[QPixmap], None] | None = None,
    ) -> None:
        self._frame_bgr = frame_bgr.copy()
        self._paint_overlay = paint_overlay
        self.info_label.setText(f"frame {frame_index}{suffix}")
        self._update_pixmap()

    def show_message(self, message: str) -> None:
        self._frame_bgr = None
        self._paint_overlay = None
        self.info_label.setText("")
        self.image_label.clear()
        self.image_label.setText(message)

    def _update_pixmap(self) -> None:
        if self._frame_bgr is None:
            return
        height, width = self._frame_bgr.shape[:2]
        target = self.image_label.size()
        scale = min(target.width() / width, target.height() / height)
        if scale <= 0:
            return
        target_size = (max(1, round(width * scale)), max(1, round(height * scale)))
        frame = self._frame_bgr if target_size == (width, height) else cv2.resize(
            self._frame_bgr, target_size, interpolation=cv2.INTER_NEAREST
        )
        height, width = frame.shape[:2]
        image = QImage(frame.data, width, height, frame.strides[0], QImage.Format.Format_BGR888)
        pixmap = QPixmap.fromImage(image.copy())
        if self._paint_overlay is not None:
            self._paint_overlay(pixmap)
        self.image_label.setPixmap(pixmap)
