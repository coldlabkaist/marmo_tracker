from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class VideoReader:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.capture = cv2.VideoCapture(str(self.path))
        if not self.capture.isOpened():
            raise RuntimeError(f"Failed to open video: {self.path}")
        self.frame_count = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = float(self.capture.get(cv2.CAP_PROP_FPS))
        self._cached_index = -1
        self._cached_frame: np.ndarray | None = None

    def read(self, frame_index: int, copy: bool = True) -> np.ndarray:
        frame_index = max(0, min(int(frame_index), self.frame_count - 1))
        if frame_index == self._cached_index and self._cached_frame is not None:
            return self._cached_frame.copy() if copy else self._cached_frame

        if frame_index != self._cached_index + 1:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = self.capture.read()
        if not ok or frame is None:
            raise RuntimeError(f"Failed to read {self.path.name} frame {frame_index}")

        self._cached_index = frame_index
        self._cached_frame = frame
        return frame.copy() if copy else frame

    def release(self) -> None:
        self.capture.release()

    def __enter__(self) -> "VideoReader":
        return self

    def __exit__(self, *_exc) -> None:
        self.release()
