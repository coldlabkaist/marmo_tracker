from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import combinations
from math import isfinite
from statistics import fmean

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import f, ttest_rel

from .pose_model import PoseCentroid, PoseDataset, PoseDatasetRecord, PoseFrame


def extract_centroids(
    dataset: PoseDataset,
    min_score: float,
    preferred_keypoint: str = "Body_C",
    interpolate: bool = True,
    max_gap: int = 8,
) -> list[PoseCentroid]:
    input_counts: dict[tuple[str, int], int] = defaultdict(int)
    for pose_frame in dataset.frames:
        input_counts[(pose_frame.track, pose_frame.frame)] += 1
    ambiguous = {key for key, count in input_counts.items() if count > 1}
    centroids: list[PoseCentroid] = []
    for pose_frame in dataset.frames:
        if (pose_frame.track, pose_frame.frame) in ambiguous:
            continue
        centroid = _centroid_for_frame(pose_frame, min_score, preferred_keypoint)
        if centroid is not None:
            centroids.append(centroid)
    if interpolate:
        return interpolate_centroids(centroids, max_gap=max_gap, blocked_frames=ambiguous)
    return sorted(centroids, key=lambda item: (item.frame, item.track))


def scale_centroids(
    centroids: list[PoseCentroid],
    normalized: bool,
    width: int | None,
    height: int | None,
) -> list[PoseCentroid]:
    if not normalized or not width or not height:
        return list(centroids)
    return [
        replace(centroid, x=centroid.x * float(width), y=centroid.y * float(height))
        for centroid in centroids
    ]


def _consecutive_steps(centroids: list[PoseCentroid]) -> Iterator[tuple[PoseCentroid, PoseCentroid]]:
    by_track: dict[str, list[PoseCentroid]] = defaultdict(list)
    for centroid in centroids:
        by_track[centroid.track].append(centroid)

    for values in by_track.values():
        by_frame: dict[int, list[PoseCentroid]] = defaultdict(list)
        for value in values:
            by_frame[value.frame].append(value)
        ordered = [items[0] for _, items in sorted(by_frame.items())
                   if len(items) == 1 and isfinite(items[0].x) and isfinite(items[0].y)]
        for previous, current in zip(ordered, ordered[1:]):
            if current.frame == previous.frame + 1:
                yield previous, current


def movement_series_by_track(centroids: list[PoseCentroid]) -> dict[str, list[tuple[float, float]]]:
    series: dict[str, list[tuple[float, float]]] = {}
    for previous, current in _consecutive_steps(centroids):
        series.setdefault(current.track, []).append((float(current.frame), _distance_2d(previous, current)))
    return series


@dataclass(frozen=True)
class PoseMovementSamples:
    distance: np.ndarray
    vertical: np.ndarray
    positions: np.ndarray

    def steps(self, metric: str) -> np.ndarray:
        return self.vertical if metric == "vertical" else self.distance


def pose_movement_samples(record: PoseDatasetRecord) -> PoseMovementSamples:
    distances, vertical = [], []
    for previous, current in _consecutive_steps(record.centroids):
        distance = _distance_2d(previous, current)
        if isfinite(distance):
            distances.append(distance)
            vertical.append(abs(current.y - previous.y))
    positions = np.fromiter((point.y for point in record.centroids if isfinite(point.y)), dtype=float)
    return PoseMovementSamples(np.asarray(distances, dtype=float), np.asarray(vertical, dtype=float), positions)


def pose_distributions(record: PoseDatasetRecord, metric: str = "distance") -> tuple[np.ndarray, np.ndarray]:
    """Pool consecutive within-track steps and retained Y positions for one CSV."""
    samples = pose_movement_samples(record)
    return samples.steps(metric), samples.positions


@dataclass(frozen=True)
class PairedComparison:
    pairs: int
    p: float | None = None
    holm_p: float | None = None


def subject_means(observations: list[tuple[str, float]]) -> dict[str, float]:
    """Give each recording equal weight within its subject and group."""
    by_subject = defaultdict(list)
    for subject, value in observations:
        if subject.strip() and isfinite(value):
            by_subject[subject.strip()].append(value)
    return {subject: fmean(values) for subject, values in by_subject.items()}


@dataclass(frozen=True)
class RepeatedMeasuresAnova:
    subjects: tuple[str, ...]
    excluded: tuple[str, ...]
    statistic: float | None = None
    epsilon: float | None = None
    df1: float | None = None
    df2: float | None = None
    p: float | None = None


def repeated_measures_anova(groups: dict[str, dict[str, float]]) -> RepeatedMeasuresAnova:
    """One-way repeated measures on subject means, with Greenhouse-Geisser correction."""
    ids = [{key for key, value in group.items() if key.strip() and isfinite(value)} for group in groups.values()]
    common = set.intersection(*ids) if ids else set()
    subjects = tuple(sorted(common))
    excluded = tuple(sorted(set().union(*ids) - common))
    n, k = len(subjects), len(groups)
    if n < 2 or k < 2:
        return RepeatedMeasuresAnova(subjects, excluded)

    data = np.array([[group[key] for group in groups.values()] for key in subjects], dtype=float)
    within = data - data.mean(axis=1, keepdims=True)
    effect = within.mean(axis=0)
    residual = within - effect
    if np.max(np.abs(residual)) <= 8 * np.finfo(float).eps * np.max(np.abs(data)):
        return RepeatedMeasuresAnova(subjects, excluded)

    # The centered scatter matrix is proportional to the within-subject covariance.
    scatter = residual.T @ residual
    ss_error = float(np.trace(scatter))
    statistic = float(n * (n - 1) * (effect @ effect) / ss_error)
    epsilon = float(np.clip(ss_error ** 2 / ((k - 1) * np.sum(scatter ** 2)), 1 / (k - 1), 1))
    df1 = epsilon * (k - 1)
    df2 = df1 * (n - 1)
    return RepeatedMeasuresAnova(subjects, excluded, statistic, epsilon, df1, df2, float(f.sf(statistic, df1, df2)))


def paired_comparisons(groups: dict[str, dict[str, float]]) -> dict[tuple[str, str], PairedComparison]:
    """Two-sided tests on matched subjects. The display reference does not change the family."""
    results = {}
    for left, right in combinations(groups, 2):
        a, b = groups[left], groups[right]
        ids = sorted(a.keys() & b.keys())
        result = PairedComparison(len(ids))
        if len(ids) >= 2:
            x = np.array([a[i] for i in ids])
            y = np.array([b[i] for i in ids])
            # A constant difference has no estimable standard error.
            tolerance = 8 * np.finfo(float).eps * max(np.max(np.abs(x)), np.max(np.abs(y)))
            if np.ptp(x - y) > tolerance:
                p = float(ttest_rel(x, y, alternative="two-sided").pvalue)
                if isfinite(p):
                    result = PairedComparison(len(ids), p)
        results[left, right] = result

    # Holm's step-down adjustment across all estimable comparisons in this unit.
    ranked = sorted((test.p, key) for key, test in results.items() if test.p is not None)
    adjusted = 0.0
    for index, (p, key) in enumerate(ranked):
        adjusted = min(1.0, max(adjusted, (len(ranked) - index) * p))
        results[key] = replace(results[key], holm_p=adjusted)
    return results


@dataclass(frozen=True)
class PoseDensities:
    grid: np.ndarray
    curves: dict[str, np.ndarray]
    counts: dict[str, int]
    bandwidth: float
    subject_counts: dict[str, int]
    ccdf: dict[str, tuple[np.ndarray, np.ndarray]]


def pose_densities(samples: dict[str, list[np.ndarray]], x_max: float | None = None,
                   *, subject_ids: dict[str, list[str]] | None = None) -> PoseDensities:
    """Use the same observation weights for the smoothed PDF and empirical movement CCDF."""
    bounded = x_max is not None and x_max > 0
    grouped = {}
    weights = {}
    subject_counts = {}
    for label, arrays in samples.items():
        recordings = []
        ids = []
        for i, values in enumerate(arrays):
            subject = subject_ids[label][i].strip() if subject_ids is not None else ""
            if subject_ids is not None and not subject:
                continue
            valid = values[np.isfinite(values)]
            if valid.size:
                recordings.append(valid)
                ids.append(subject)
        if not recordings:
            continue
        grouped[label] = np.clip(np.concatenate(recordings), 0, x_max if bounded else None)
        if subject_ids is not None:
            repeats = Counter(ids)
            subject_counts[label] = len(repeats)
            # Split each subject's share equally across recordings, then across valid observations.
            weights[label] = np.concatenate([
                np.full(a.size, 1.0 / (len(repeats) * repeats[sid] * a.size))
                for a, sid in zip(recordings, ids)
            ])
    if not grouped:
        return PoseDensities(np.array([]), {}, {}, 0.0, {}, {})

    pooled = np.concatenate(list(grouped.values()))
    span = float(x_max) if bounded else (float(pooled.max()) or 1.0)
    # Robust Silverman bandwidth, with finite resolution for ties and constant recordings.
    q25, q75 = np.percentile(pooled, [25, 75])
    scale = min(float(pooled.std()), (q75 - q25) / 1.349)
    bandwidth = max(span / 8192, 0.9 * scale * pooled.size ** -0.2 if scale else span / 50)
    # Reflect at zero and the physical Y limit. Leave the full kernel beyond the largest step.
    upper = span if bounded else span + 4 * bandwidth
    bins = max(512, int(np.ceil(4 * upper / bandwidth)))
    dx = upper / bins
    grid = np.r_[0.0, (np.arange(bins) + 0.5) * dx, upper]
    curves = {}
    ccdf = {}
    for label, values in grouped.items():
        weight = weights.get(label)
        counts, _ = np.histogram(values, bins=bins, range=(0, upper), weights=weight)
        smooth = gaussian_filter1d(counts.astype(float), bandwidth / dx, mode="reflect")
        curves[label] = np.r_[smooth[0], smooth, smooth[-1]] / (counts.sum() * dx)
        if not bounded:
            # Accumulate from the right so steps exactly at the threshold are included.
            x, indices = np.unique(values, return_inverse=True)
            mass = np.bincount(indices, weights=weight)
            tail = np.cumsum(mass[::-1])[::-1]
            percent = 100 * (tail / tail[0])
            if x[0] > 0:
                x, percent = np.r_[0.0, x], np.r_[100.0, percent]
            ccdf[label] = (np.r_[x, upper], np.r_[percent, 0.0])
    return PoseDensities(grid, curves, {name: a.size for name, a in grouped.items()}, bandwidth, subject_counts, ccdf)


def inter_track_distance_series(centroids: list[PoseCentroid]) -> tuple[str, str, list[tuple[float, float]]] | None:
    tracks = sorted({centroid.track for centroid in centroids})
    if len(tracks) < 2:
        return None
    left_track, right_track = tracks[:2]
    by_frame: dict[int, dict[str, PoseCentroid]] = defaultdict(dict)
    for centroid in centroids:
        by_frame[centroid.frame][centroid.track] = centroid
    values: list[tuple[float, float]] = []
    for frame in sorted(by_frame):
        left = by_frame[frame].get(left_track)
        right = by_frame[frame].get(right_track)
        if left is None or right is None:
            continue
        values.append((float(frame), _distance_2d(left, right)))
    return left_track, right_track, values


def mean_sem(values: list[float]) -> tuple[float, float, int]:
    cleaned = [max(0.0, float(value)) for value in values]
    count = len(cleaned)
    if count == 0:
        return 0.0, 0.0, 0
    mean = sum(cleaned) / count
    if count == 1:
        return mean, 0.0, count
    variance = sum((value - mean) ** 2 for value in cleaned) / (count - 1)
    return mean, (variance ** 0.5) / (count ** 0.5), count


def interpolate_centroids(centroids: list[PoseCentroid], max_gap: int, blocked_frames: set[tuple[str, int]] | None = None) -> list[PoseCentroid]:
    max_gap = max(0, int(max_gap))
    blocked_frames = blocked_frames or set()
    by_track: dict[str, dict[int, PoseCentroid]] = defaultdict(dict)
    for centroid in centroids:
        by_track[centroid.track][centroid.frame] = centroid

    output: list[PoseCentroid] = []
    for track, by_frame in by_track.items():
        frames = sorted(by_frame)
        if not frames:
            continue
        for left_frame, right_frame in zip(frames, frames[1:]):
            left = by_frame[left_frame]
            right = by_frame[right_frame]
            output.append(left)
            gap = right_frame - left_frame
            if 1 < gap <= max_gap + 1 and not any((track, frame) in blocked_frames for frame in range(left_frame + 1, right_frame)):
                for frame in range(left_frame + 1, right_frame):
                    ratio = (frame - left_frame) / gap
                    output.append(
                        PoseCentroid(
                            frame=frame,
                            track=track,
                            x=left.x + (right.x - left.x) * ratio,
                            y=left.y + (right.y - left.y) * ratio,
                            confidence=_blend_confidence(left.confidence, right.confidence, ratio),
                            source=f"linear_gap_{gap}",
                            interpolated=True,
                        )
                    )
        output.append(by_frame[frames[-1]])
    return sorted(output, key=lambda item: (item.frame, item.track))


def _centroid_for_frame(pose_frame: PoseFrame, min_score: float, preferred_keypoint: str) -> PoseCentroid | None:
    preferred = pose_frame.keypoints.get(preferred_keypoint)
    if preferred_keypoint != "valid keypoint mean" and preferred is not None and _score_ok(preferred.score, min_score):
        return PoseCentroid(
            frame=pose_frame.frame,
            track=pose_frame.track,
            x=preferred.x,
            y=preferred.y,
            confidence=preferred.score,
            source=preferred_keypoint,
        )

    valid = [point for point in pose_frame.keypoints.values() if _score_ok(point.score, min_score)]
    if not valid:
        return None
    confidence_values = [point.score for point in valid if point.score is not None]
    return PoseCentroid(
        frame=pose_frame.frame,
        track=pose_frame.track,
        x=sum(point.x for point in valid) / len(valid),
        y=sum(point.y for point in valid) / len(valid),
        confidence=sum(confidence_values) / len(confidence_values) if confidence_values else None,
        source="valid keypoint mean",
    )


def _score_ok(score: float | None, min_score: float) -> bool:
    return score is None or float(score) >= float(min_score)


def _blend_confidence(left: float | None, right: float | None, ratio: float) -> float | None:
    if left is None and right is None:
        return None
    if left is None:
        return right
    if right is None:
        return left
    return left + (right - left) * ratio


def _distance_2d(left: PoseCentroid, right: PoseCentroid) -> float:
    dx = float(right.x) - float(left.x)
    dy = float(right.y) - float(left.y)
    return (dx * dx + dy * dy) ** 0.5
