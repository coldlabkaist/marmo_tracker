"""One replaceable, non-pickle analysis snapshot per 2D pose CSV."""
from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
from typing import NamedTuple
from zipfile import BadZipFile

import numpy as np

from .pose_analysis import PoseMovementSamples
from .pose_metrics import PoseTrackMetrics
from .pose_model import PoseCentroid, PoseDataset, PoseDatasetRecord, PoseFrameTable


# Bump when the parser, coordinate transform, movement rules or file layout change.
CACHE_VERSION = 1


class PoseAnalysis(NamedTuple):
    signature: str
    samples: PoseMovementSamples
    metrics: list[PoseTrackMetrics]


def csv_digest(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def analysis_signature(digest: str, video_key: str, roi: list, options: tuple) -> str:
    inputs = [CACHE_VERSION, digest, video_key, roi, options]
    return sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def cache_path(directory: Path, csv_path: Path) -> Path:
    name = sha256(os.path.normcase(str(csv_path.resolve())).encode()).hexdigest()
    return directory / f"{name}.npz"


def read_analysis(directory: Path, path: Path, signature: str) -> PoseDatasetRecord | None:
    try:
        with np.load(cache_path(directory, path), allow_pickle=False) as data:
            meta = json.loads(data["metadata"].item())
            if meta["signature"] != signature:
                return None
            names = meta["keypoints"]
            frames = PoseFrameTable(data["frames"].tolist(), data["tracks"].tolist(),
                                    data["scores"].tolist(), names, data["points"])
            timing = meta["timing"]
            dataset = PoseDataset(path, frames, names, meta["normalized"], tuple(timing) if timing else None)
            centroids = [PoseCentroid(*values) for values in json.loads(data["centroids"].item())]
            samples = PoseMovementSamples(data["distance"], data["vertical"], data["positions"])
            metrics = [PoseTrackMetrics(**values) for values in meta["metrics"]]
            return PoseDatasetRecord(
                dataset, None, "", centroids=centroids, x_upper=meta["x_upper"], y_upper=meta["y_upper"],
                unit=meta["unit"], analysis=PoseAnalysis(signature, samples, metrics),
            )
    except (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile):
        # Missing, incomplete or incompatible caches are rebuilt from the original CSV.
        return None


def write_analysis(directory: Path, record: PoseDatasetRecord) -> None:
    dataset, analysis = record.dataset, record.analysis
    if analysis is None:
        return
    frames, names = dataset.frames, dataset.keypoint_names
    meta = {
        "signature": analysis.signature, "keypoints": names, "timing": dataset.timing_reference,
        "normalized": dataset.normalized, "unit": record.unit,
        "x_upper": record.x_upper, "y_upper": record.y_upper,
        "metrics": [asdict(metric) for metric in analysis.metrics],
    }
    centroids = [[c.frame, c.track, c.x, c.y, c.confidence, c.source, c.interpolated] for c in record.centroids]
    if isinstance(frames, PoseFrameTable):
        numbers, tracks, scores, points = frames.numbers, frames.track_ids, frames.scores, frames.points
    else:
        numbers = [f.frame for f in frames]
        tracks = [f.track for f in frames]
        scores = [f.instance_score for f in frames]
        missing = (np.nan, np.nan, np.nan)
        points = np.asarray([[f.keypoints.get(name, missing) for name in names] for f in frames],
                            dtype=np.float64).reshape(len(frames), len(names), 3)
    directory.mkdir(parents=True, exist_ok=True)
    destination = cache_path(directory, dataset.path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            np.savez(
                stream, metadata=json.dumps(meta).encode(), centroids=json.dumps(centroids).encode(),
                frames=np.asarray(numbers, dtype=np.int64), tracks=np.asarray(tracks, dtype=str),
                scores=np.asarray(scores, dtype=np.float64), points=points,
                distance=analysis.samples.distance, vertical=analysis.samples.vertical,
                positions=analysis.samples.positions,
            )
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
