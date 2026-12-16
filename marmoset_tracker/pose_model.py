from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass, field
from math import isnan
from pathlib import Path
from typing import NamedTuple, TYPE_CHECKING

if TYPE_CHECKING:
    from .pose_cache import PoseAnalysis


class PoseKeypoint(NamedTuple):
    x: float
    y: float
    score: float | None = None


@dataclass(frozen=True)
class PoseFrame:
    frame: int
    track: str
    instance_score: float | None = None
    keypoints: dict[str, PoseKeypoint] = field(default_factory=dict)


class PoseFrameTable(Sequence[PoseFrame]):
    """Keep cached keypoints in numeric arrays until a frame is requested."""

    def __init__(self, numbers, tracks, scores, names, points):
        if len(numbers) != len(tracks) or len(numbers) != len(scores) or points.shape != (len(numbers), len(names), 3):
            raise ValueError("Inconsistent pose cache dimensions")
        self.numbers = numbers
        self.track_ids = tracks
        self.scores = scores
        self.names = names
        self.points = points
        self.frame_numbers = list(dict.fromkeys(numbers))
        self.tracks = sorted(set(tracks))

    def __len__(self):
        return len(self.numbers)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        points = {
            name: PoseKeypoint(x, y, None if isnan(score) else score)
            for name, (x, y, score) in zip(self.names, self.points[index].tolist())
            if not isnan(x)
        }
        score = self.scores[index]
        return PoseFrame(self.numbers[index], self.track_ids[index], None if isnan(score) else score, points)


@dataclass(frozen=True)
class PoseDataset:
    path: Path
    frames: Sequence[PoseFrame]
    keypoint_names: list[str]
    normalized: bool
    timing_reference: tuple[int, float] | None = None

    def video_index(self, frame: int, fps: float) -> int:
        """Map a CSV frame to the corresponding zero-based preview frame."""
        if self.frames and self.frames[0].frame == 0:
            return frame
        # Some tracking exports start after missed detections. The elapsed time
        # is relative to the trimmed video, even when the source has a lead-in.
        if self.timing_reference is not None and fps > 0:
            reference, elapsed_seconds = self.timing_reference
            if abs(reference - elapsed_seconds * fps) < 0.5:
                return frame
        return max(0, frame - 1)

    @property
    def frame_numbers(self) -> list[int]:
        if isinstance(self.frames, PoseFrameTable):
            return self.frames.frame_numbers
        return sorted({frame.frame for frame in self.frames})

    @property
    def tracks(self) -> list[str]:
        if isinstance(self.frames, PoseFrameTable):
            return self.frames.tracks
        return sorted({frame.track for frame in self.frames})

    def frames_at(self, number: int) -> list[PoseFrame]:
        if isinstance(self.frames, PoseFrameTable):
            numbers = self.frames.numbers
            return self.frames[bisect_left(numbers, number):bisect_right(numbers, number)]
        return [frame for frame in self.frames if frame.frame == number]


@dataclass(frozen=True)
class PoseCentroid:
    frame: int
    track: str
    x: float
    y: float
    confidence: float | None = None
    source: str = ""
    interpolated: bool = False


@dataclass
class PoseDatasetRecord:
    dataset: PoseDataset
    video_path: Path | None
    condition: str
    centroids: list[PoseCentroid] = field(default_factory=list)
    x_upper: float = 1.0
    y_upper: float = 1.0
    unit: str = "norm"
    settings_key: str = ""
    roi_points: list[dict[str, float]] = field(default_factory=list)
    subject_id: str = ""
    dataset_alias: str = ""
    csv_digest: str = ""
    analysis: PoseAnalysis | None = field(default=None, repr=False, compare=False)

    @property
    def name(self) -> str:
        return self.dataset_alias or self.dataset.path.stem
