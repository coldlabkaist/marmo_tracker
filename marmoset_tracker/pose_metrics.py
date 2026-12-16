"""Descriptive movement summaries from retained 2D pose centroids.

Movement uses consecutive frame indices of the same track only. Interpolated
centroids are included and counted separately. A missing gap is an interval
between retained centroids whose frame numbers differ by more than one. This
does not estimate missing movement or recording-wide detection coverage.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import hypot, isfinite

from .pose_model import PoseCentroid, PoseDatasetRecord


@dataclass(frozen=True)
class PoseTrackMetrics:
    dataset: str
    dataset_path: str
    video_path: str
    condition: str
    track: str
    unit: str
    centroid_count: int
    retained_frames: int
    observed_frames: int
    interpolated_frames: int
    fallback_frames: int
    duplicate_frames: int
    invalid_centroids: int
    contiguous_steps: int
    missing_gaps: int
    missing_frames_between: int
    distance: float | None
    mean_step: float | None


def summarize_pose_tracks(record: PoseDatasetRecord) -> list[PoseTrackMetrics]:
    """Summarize each track without joining across missing or ambiguous frames.

    When a track has multiple centroid rows at the same frame, all rows at
    that frame are excluded, and the number of ambiguous frames is reported.
    Nonfinite coordinates are excluded and counted. A track with no consecutive
    valid steps has an unknown distance/mean rather than a fabricated zero.
    """
    by_track: dict[str, list[PoseCentroid]] = defaultdict(list)
    for centroid in record.centroids:
        by_track[centroid.track].append(centroid)

    source_counts: dict[tuple[str, int], int] = defaultdict(int)
    for frame in record.dataset.frames:
        source_counts[(frame.track, frame.frame)] += 1
    source_duplicates: dict[str, set[int]] = defaultdict(set)
    for (track, frame), count in source_counts.items():
        if count > 1:
            source_duplicates[track].add(frame)

    track_names = set(by_track) | set(record.dataset.tracks)
    summaries = []
    for track in sorted(track_names):
        raw = by_track[track]
        by_frame: dict[int, list[PoseCentroid]] = defaultdict(list)
        for centroid in raw:
            by_frame[centroid.frame].append(centroid)
        duplicate_frames = len(source_duplicates[track] | {frame for frame, rows in by_frame.items() if len(rows) > 1})
        invalid_centroids = sum(1 for point in raw if not isfinite(point.x) or not isfinite(point.y))
        retained = [rows[0] for frame, rows in sorted(by_frame.items())
                    if frame not in source_duplicates[track] and len(rows) == 1
                    and isfinite(rows[0].x) and isfinite(rows[0].y)]

        distances = []
        missing_gaps = 0
        missing_frames_between = 0
        for previous, current in zip(retained, retained[1:]):
            delta = current.frame - previous.frame
            if delta == 1:
                distances.append(hypot(current.x - previous.x, current.y - previous.y))
            elif delta > 1:
                missing_gaps += 1
                missing_frames_between += delta - 1
        total = sum(distances) if distances else None
        summaries.append(PoseTrackMetrics(
            dataset=record.name,
            dataset_path=str(record.dataset.path.resolve()),
            video_path=str(record.video_path.resolve()) if record.video_path is not None else "",
            condition=record.condition,
            track=track,
            unit=record.unit,
            centroid_count=len(raw),
            retained_frames=len(retained),
            observed_frames=sum(not point.interpolated for point in retained),
            interpolated_frames=sum(point.interpolated for point in retained),
            fallback_frames=sum(point.source.startswith("valid keypoint mean") for point in retained),
            duplicate_frames=duplicate_frames,
            invalid_centroids=invalid_centroids,
            contiguous_steps=len(distances),
            missing_gaps=missing_gaps,
            missing_frames_between=missing_frames_between,
            distance=total,
            mean_step=total / len(distances) if total is not None else None,
        ))
    return summaries
