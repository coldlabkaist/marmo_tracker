from __future__ import annotations

import csv
import json
from pathlib import Path

from .config import MaskConfig, SyncConfig
from .mask_detection import Detection
from .track_analysis import TrackSample


def export_track_csv(path: Path, samples: list[TrackSample]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["side_frame_zero_based", "top_frame_zero_based", "label", "x_mm", "y_mm", "z_mm", "interpolated", "status"])
        for sample in samples:
            writer.writerow([sample.frame, sample.top_frame, sample.label, sample.x, sample.y, sample.z, sample.interpolated, sample.status])


def export_settings(
    path: Path,
    source: str,
    sync: SyncConfig,
    mask: MaskConfig,
    side_path: Path | None = None,
    up_path: Path | None = None,
    project_settings: dict | None = None,
) -> None:
    payload = {
        "source": source,
        "videos": {
            "side": str(side_path) if side_path is not None else None,
            "up": str(up_path) if up_path is not None else None,
        },
        "sync": sync.to_dict(),
        "mask": mask.to_dict(),
        "project_settings": project_settings,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def export_detections_csv(
    path: Path,
    source: str,
    side_frame: int,
    up_frame: int,
    detections: list[Detection],
    xyz_by_label: dict[str, tuple[float, float, float]] | None = None,
) -> None:
    xyz_by_label = xyz_by_label or {}
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "source",
                "side_frame",
                "up_frame",
                "view",
                "id",
                "area",
                "cx",
                "cy",
                "coord_x",
                "coord_y",
                "coord_z",
                "bbox_x",
                "bbox_y",
                "bbox_w",
                "bbox_h",
            ]
        )
        for det in detections:
            xyz = xyz_by_label.get(det.label)
            writer.writerow(
                [
                    source,
                    side_frame,
                    up_frame,
                    det.view,
                    det.label,
                    det.area,
                    f"{det.cx:.3f}",
                    f"{det.cy:.3f}",
                    f"{xyz[0]:.3f}" if xyz is not None else "",
                    f"{xyz[1]:.3f}" if xyz is not None else "",
                    f"{xyz[2]:.3f}" if xyz is not None else "",
                    det.x,
                    det.y,
                    det.w,
                    det.h,
                ]
            )
