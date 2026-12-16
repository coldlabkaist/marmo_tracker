from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from math import dist, isfinite

from .coordinates import CoordinatePoint


@dataclass(frozen=True)
class TrackSample:
    frame: int
    top_frame: int | None
    label: str
    x: float
    y: float
    z: float
    interpolated: bool = False
    status: str = ""


def is_track_boundary(status: str) -> bool:
    """Whether a new observation starts a disconnected tracking segment."""
    value = (status or "").lower()
    return ("manual_reseed" in value or "auto_reacquired" in value
            or "body_candidate_switch" in value or "after_stereo_rejection" in value)


def movement_steps(rows, radius_mm: float = 0.0):
    """Yield (frame, mm) for one label's ordered (frame, xyz, interpolated[, status]) rows."""
    if radius_mm < 0 or not isfinite(radius_mm):
        raise ValueError("Jitter radius must be finite and non-negative.")
    previous_frame = None
    anchor = None
    for row in rows:
        frame, point = row[:2]
        if anchor is None or frame != previous_frame + 1 or (len(row) > 3 and is_track_boundary(row[3])):
            anchor = point
        else:
            distance = dist(point, anchor)
            if radius_mm == 0:
                anchor = point
                yield frame, distance
            elif distance <= radius_mm:
                yield frame, 0.0
            else:
                # Move only far enough to keep the measured point within the
                # radius. Sustained sub-radius steps still carry the anchor along.
                fraction = radius_mm / distance
                anchor = tuple(x + (a - x) * fraction for x, a in zip(point, anchor))
                yield frame, distance - radius_mm
        previous_frame = frame


def sample_from_coordinate(frame: int, top_frame: int, point: CoordinatePoint, status: str = "") -> TrackSample:
    return TrackSample(
        frame=int(frame),
        top_frame=int(top_frame),
        label=point.label,
        x=float(point.x),
        y=float(point.y),
        z=float(point.z),
        interpolated=False,
        status=status,
    )


def interpolate_track_samples(
    samples: list[TrackSample],
    frame_count: int,
    labels: list[str],
    cage_size_mm: dict[str, float],
    enabled: bool,
    method: str,
    max_gap: int,
    top_frame_lookup,
) -> list[TrackSample]:
    if not enabled:
        return _sorted_samples(samples)

    by_label: dict[str, dict[int, TrackSample]] = {label: {} for label in labels}
    for sample in samples:
        by_label.setdefault(sample.label, {})[sample.frame] = sample

    output: list[TrackSample] = []
    for label in labels:
        frames = by_label.get(label, {})
        if not frames:
            continue
        for frame in range(max(0, int(frame_count))):
            existing = frames.get(frame)
            if existing is not None:
                output.append(existing)
                continue

            interpolated = _interpolate_missing_frame(
                label=label,
                frame=frame,
                frames=frames,
                cage_size_mm=cage_size_mm,
                method=method,
                max_gap=max_gap,
                top_frame_lookup=top_frame_lookup,
            )
            if interpolated is not None:
                output.append(interpolated)
    return _sorted_samples(output)


def interpolate_track_segments(
    samples: list[TrackSample],
    frame_count: int,
    boundaries: list[int],
    labels: list[str],
    cage_size_mm: dict[str, float],
    enabled: bool,
    method: str,
    max_gap: int,
    top_frame_lookup,
    boundaries_by_label: dict[str, list[int]] | None = None,
) -> list[TrackSample]:
    """Interpolate within global and label-specific tracking segments."""
    output = list(samples)
    count = max(0, int(frame_count))
    if not enabled or not count:
        return _sorted_samples(output)

    active_labels = set(labels)
    global_starts = {0, *(int(frame) for frame in boundaries if 0 <= int(frame) < count)}
    per_label = boundaries_by_label or {}
    starts_by_label = {
        label: sorted(global_starts | {int(frame) for frame in per_label.get(label, []) if 0 <= int(frame) < count})
        for label in active_labels
    }
    groups: dict[tuple[int, str], dict[int, TrackSample]] = {}
    for sample in samples:
        if sample.label not in active_labels or not 0 <= sample.frame < count:
            continue
        segment = bisect_right(starts_by_label[sample.label], sample.frame) - 1
        groups.setdefault((segment, sample.label), {})[sample.frame] = sample

    for (_segment, label), frames in groups.items():
        for frame in range(min(frames), max(frames) + 1):
            if frame in frames:
                continue
            interpolated = _interpolate_missing_frame(
                label, frame, frames, cage_size_mm, method, max_gap, top_frame_lookup,
            )
            if interpolated is not None:
                output.append(interpolated)
    return _sorted_samples(output)


def _interpolate_missing_frame(
    label: str,
    frame: int,
    frames: dict[int, TrackSample],
    cage_size_mm: dict[str, float],
    method: str,
    max_gap: int,
    top_frame_lookup,
) -> TrackSample | None:
    previous = _neighbor(frames, frame, -1, max_gap)
    if method == "previous":
        if previous is None:
            return None
        return _clone_interpolated(label, frame, previous, f"track_interpolated_previous_gap_{frame - previous.frame}", top_frame_lookup)

    next_sample = _neighbor(frames, frame, 1, max_gap)
    if method == "linear" and previous is not None and next_sample is not None:
        span = max(1, next_sample.frame - previous.frame)
        ratio = (frame - previous.frame) / span
        return _lerp_sample(label, frame, previous, next_sample, ratio, cage_size_mm, top_frame_lookup)

    candidates = [sample for sample in [previous, next_sample] if sample is not None]
    if not candidates:
        return None
    sample = min(candidates, key=lambda item: abs(item.frame - frame))
    return _clone_interpolated(label, frame, sample, f"track_interpolated_nearest_gap_{abs(sample.frame - frame)}", top_frame_lookup)


def _neighbor(frames: dict[int, TrackSample], frame: int, direction: int, max_gap: int) -> TrackSample | None:
    for offset in range(1, max(0, int(max_gap)) + 1):
        sample = frames.get(frame + direction * offset)
        if sample is not None:
            return sample
    return None


def _clone_interpolated(label: str, frame: int, sample: TrackSample, status: str, top_frame_lookup) -> TrackSample:
    return TrackSample(
        frame=int(frame),
        top_frame=_top_frame_for(frame, top_frame_lookup),
        label=label,
        x=sample.x,
        y=sample.y,
        z=sample.z,
        interpolated=True,
        status=status,
    )


def _lerp_sample(
    label: str,
    frame: int,
    left: TrackSample,
    right: TrackSample,
    ratio: float,
    cage_size_mm: dict[str, float],
    top_frame_lookup,
) -> TrackSample:
    ratio = max(0.0, min(1.0, float(ratio)))

    def lerp_axis(axis: str, a: float, b: float) -> float:
        upper = max(1.0, float(cage_size_mm[axis]))
        return max(0.0, min(upper, a + (b - a) * ratio))

    return TrackSample(
        frame=int(frame),
        top_frame=_top_frame_for(frame, top_frame_lookup),
        label=label,
        x=lerp_axis("x", left.x, right.x),
        y=lerp_axis("y", left.y, right.y),
        z=lerp_axis("z", left.z, right.z),
        interpolated=True,
        status=f"track_interpolated_linear_gap_{right.frame - left.frame}",
    )


def _top_frame_for(frame: int, top_frame_lookup) -> int | None:
    if callable(top_frame_lookup):
        return int(top_frame_lookup(frame))
    return None


def _sorted_samples(samples: list[TrackSample]) -> list[TrackSample]:
    return sorted(samples, key=lambda item: (item.frame, item.label))
