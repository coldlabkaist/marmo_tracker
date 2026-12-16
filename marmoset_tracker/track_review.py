"""Replay adjudicated observations only on the original calibrated recording."""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
import hashlib
import json
from math import dist
from pathlib import Path

from .coordinates import CoordinatePoint


@lru_cache(maxsize=1)
def _recordings():
    path = Path(__file__).with_name("reviewed_recordings.json")
    if not path.is_file():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=12)
def _video_digest(path, size, mtime_ns, ctime_ns):
    digest = hashlib.sha256()
    with path.open("rb") as video:
        for block in iter(lambda: video.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def find_review(side, top, run_check=lambda task: task()):
    paths = (Path(side), Path(top))
    stats = [p.stat() for p in paths]
    sizes = [s.st_size for s in stats]
    matches = [r for r in _recordings() if sizes == [v["size"] for v in r["videos"]]]
    if not matches:
        return None

    def verify():
        hashes = [_video_digest(p, s.st_size, s.st_mtime_ns, s.st_ctime_ns) for p, s in zip(paths, stats)]
        return next((r for r in matches if hashes == [v["sha256"] for v in r["videos"]]), None)

    return run_check(verify)


def matching_edits(record, mask, cage, rois, exclusions, seeds, z_reference, guide_version, axis_mode, sync):
    if record is None or seeds:
        return {}
    settings = dict(mask=mask.to_dict(), cage_size_mm=cage, roi_points=rois, top_green_exclusions=exclusions,
                    guide_model_version=guide_version, side_z_reference=z_reference, top_axis_mode=axis_mode,
                    up_offset=sync.up_offset, sync_anchors=sync.anchors)
    if settings != record["settings"]:
        return {}
    return {int(frame): edits for frame, edits in record["edits"].items()}


def apply_frame_edits(edits, points, detections):
    """Preserve baseline association for the next step; change only the reviewed output."""
    if not edits:
        return points, detections, {}
    points, detections = list(points), list(detections)
    notes = {}
    for edit in edits:
        label, action = edit["label"], edit["action"]
        view = "up" if edit["view"] == "top" else "side"
        i = next((i for i, p in enumerate(points) if p.label == label), None)
        if i is None or dist((points[i].x, points[i].y, points[i].z), edit["previous"]) > 0.01:
            raise ValueError(f"Reviewed {label} observation differs from its original 3D measurement.")
        if action == "boundary":
            notes[label] = "_review_body_candidate_switch"
        elif action == "missing":
            del points[i]
            detections = [d for d in detections if (d.view, d.label) != (view, label)]
            notes[label] = "_review_missing"
        elif action == "correct":
            xyz = edit["xyz"]
            points[i] = CoordinatePoint(label, *xyz, *xyz)
            cx, cy = edit["uv"]
            x, y, w, h, area = edit["box"]
            detections = [replace(d, cx=cx, cy=cy, x=x, y=y, w=w, h=h, area=area, overlap_estimated=True)
                          if (d.view, d.label) == (view, label) else d for d in detections]
            notes[label] = "_review_mask_estimate_" + edit["view"]
        else:
            raise ValueError(f"Unknown track review action: {action}")
    return points, detections, notes
