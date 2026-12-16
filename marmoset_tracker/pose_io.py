from __future__ import annotations

import csv
import math
from pathlib import Path

from .pose_model import PoseDataset, PoseFrame, PoseKeypoint


def load_pose_csv(path: Path) -> PoseDataset:
    path = Path(path)
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        keypoint_names = _wide_keypoint_names(fieldnames)
        if keypoint_names:
            return _load_wide_pose_csv(path, reader, keypoint_names)
        return _load_long_pose_csv(path, reader, fieldnames)


def _load_wide_pose_csv(path: Path, reader: csv.DictReader, keypoint_names: list[str]) -> PoseDataset:
    frames: list[PoseFrame] = []
    columns = [(name, f"{name}.x", f"{name}.y", f"{name}.score") for name in keypoint_names]
    normalized = True
    timing_reference = None
    for row in reader:
        frame = _parse_int(row.get("frame_idx") or row.get("frame") or row.get("frame_index"))
        if frame is None:
            continue
        if timing_reference is None:
            timing_reference = _frame_timing(row, frame)
        track = (row.get("track") or row.get("animal_id") or row.get("id") or "track_0").strip() or "track_0"
        instance_score = _parse_float(row.get("instance.score") or row.get("score"))
        keypoints: dict[str, PoseKeypoint] = {}
        for name, x_col, y_col, score_col in columns:
            x = _parse_float(row.get(x_col))
            y = _parse_float(row.get(y_col))
            if x is None or y is None:
                continue
            keypoints[name] = PoseKeypoint(x, y, _parse_float(row.get(score_col)))
            normalized = normalized and _is_normalized(x, y)
        if keypoints:
            frames.append(PoseFrame(frame=frame, track=track, instance_score=instance_score, keypoints=keypoints))
    return PoseDataset(
        path=path,
        frames=sorted(frames, key=lambda item: (item.frame, item.track)),
        keypoint_names=keypoint_names,
        normalized=normalized,
        timing_reference=timing_reference,
    )


def _load_long_pose_csv(path: Path, reader: csv.DictReader, fieldnames: list[str]) -> PoseDataset:
    required = {"frame", "track", "keypoint", "x", "y"}
    aliases = {
        "frame": _first_present(fieldnames, ["frame_idx", "frame", "frame_index"]),
        "track": _first_present(fieldnames, ["track", "animal_id", "id"]),
        "keypoint": _first_present(fieldnames, ["keypoint", "bodypart", "name"]),
        "x": _first_present(fieldnames, ["x", "X"]),
        "y": _first_present(fieldnames, ["y", "Y"]),
        "score": _first_present(fieldnames, ["score", "confidence", "likelihood"]),
    }
    if any(aliases[name] is None for name in required):
        raise ValueError("Unsupported pose CSV format. Expected keypoint columns like Body_C.x/Body_C.y/Body_C.score.")

    grouped: dict[tuple[int, str], dict[str, PoseKeypoint]] = {}
    keypoint_names: set[str] = set()
    normalized = True
    timing_reference = None
    for row in reader:
        frame = _parse_int(row.get(aliases["frame"] or ""))
        if frame is None:
            continue
        if timing_reference is None:
            timing_reference = _frame_timing(row, frame)
        track = (row.get(aliases["track"] or "") or "track_0").strip() or "track_0"
        keypoint = (row.get(aliases["keypoint"] or "") or "").strip()
        x = _parse_float(row.get(aliases["x"] or ""))
        y = _parse_float(row.get(aliases["y"] or ""))
        if not keypoint or x is None or y is None:
            continue
        score = _parse_float(row.get(aliases["score"] or "")) if aliases["score"] else None
        grouped.setdefault((frame, track), {})[keypoint] = PoseKeypoint(x=x, y=y, score=score)
        keypoint_names.add(keypoint)
        normalized = normalized and _is_normalized(x, y)

    frames = [
        PoseFrame(frame=frame, track=track, keypoints=keypoints)
        for (frame, track), keypoints in grouped.items()
        if keypoints
    ]
    return PoseDataset(
        path=path,
        frames=sorted(frames, key=lambda item: (item.frame, item.track)),
        keypoint_names=sorted(keypoint_names),
        normalized=normalized,
        timing_reference=timing_reference,
    )


def _frame_timing(row: dict, frame: int) -> tuple[int, float] | None:
    # A frame-zero row may contain no usable keypoints and be omitted from the preview.
    if frame == 0:
        return (0, 0.0)
    seconds = _parse_float(row.get("elapsed_seconds"))
    return (frame, seconds) if seconds is not None and seconds >= 0 else None


def _wide_keypoint_names(fieldnames: list[str]) -> list[str]:
    names = []
    field_set = set(fieldnames)
    for field in fieldnames:
        if not field.endswith(".x"):
            continue
        name = field[:-2]
        if f"{name}.y" in field_set:
            names.append(name)
    return names


def _first_present(fieldnames: list[str], candidates: list[str]) -> str | None:
    field_set = set(fieldnames)
    for candidate in candidates:
        if candidate in field_set:
            return candidate
    return None


def _parse_float(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def _parse_int(value: str | None) -> int | None:
    parsed = _parse_float(value)
    if parsed is None:
        return None
    return int(round(parsed))


def _is_normalized(x: float, y: float) -> bool:
    return -0.05 <= x <= 1.05 and -0.05 <= y <= 1.05
