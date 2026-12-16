from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .calibration import (
    body_pair_reprojection_error, cage_cameras, lens_point, map_point, normalize_roi_points,
    roi_homography_to_xy, stereo_lenses, triangulate_pair, uses_top_planes,
)
from .config import MASK_LABELS
from .mask_detection import Detection


TOP_XY_SMOOTHING_ALPHA = 0.55
TOP_XY_MAX_STEP_MM = 180.0
TOP_OUTSIDE_EDGE_FRACTION = 0.22
TOP_OUTSIDE_MARGIN_FRACTION = 0.55
FLOOR_CONTACT_MIN_Z_MM = -500.0
FLOOR_CONTACT_MAX_Z_MM = 300.0
FLOOR_RELATIVE_MAX_CENTROID_Z_MM = 350.0
FLOOR_RELATIVE_MAX_BODY_Z_MM = 350.0


@dataclass(frozen=True)
class CoordinatePoint:
    label: str
    x: float
    y: float
    z: float
    display_x: float | None = None
    display_y: float | None = None
    display_z: float | None = None


@dataclass(frozen=True)
class CoordinateStatus:
    label: str
    status: str


def build_coordinate_points(
    detections: list[Detection],
    side_shape: tuple[int, int],
    up_shape: tuple[int, int],
    cage_size_mm: dict[str, float],
    roi_points: dict[str, list[dict[str, float]]] | None = None,
    side_z_reference: str = "centroid",
    guide_model_version: int = 1,
    previous_xy_by_label: dict[str, tuple[float, float]] | None = None,
    top_axis_mode: str = "standard",
    labels: tuple[str, ...] = MASK_LABELS,
    *,
    check_body_centers: bool = False,
    lens_correction: bool = True,
    lens_profiles: dict | None = None,
) -> tuple[list[CoordinatePoint], list[CoordinateStatus]]:
    rois = roi_points or {}
    side_by_label = _largest_by_label(detections, "side")
    up_by_label = _largest_by_label(detections, "up")

    if uses_top_planes(rois):
        return _stereo_points(side_by_label, up_by_label, rois, cage_size_mm, labels, side_z_reference,
                              guide_model_version, check_body_centers,
                              stereo_lenses(side_shape, up_shape, lens_correction, lens_profiles))

    points: list[CoordinatePoint] = []
    statuses: list[CoordinateStatus] = []
    up_homography = roi_homography_to_xy(rois.get("up", []), cage_size_mm)
    has_side_guides = bool(normalize_roi_points(rois.get("side_front", []))) and bool(normalize_roi_points(rois.get("side_back", [])))
    previous_xy_by_label = previous_xy_by_label or {}

    for label in labels:
        up_detection = up_by_label.get(label)
        side_detection = side_by_label.get(label)
        if up_detection is None and side_detection is None:
            statuses.append(CoordinateStatus(label, "missing"))
            continue

        x_mm: float | None = None
        y_mm: float | None = None
        display_x_mm: float | None = None
        display_y_mm: float | None = None
        display_z_mm: float | None = None
        status_parts: list[str] = []
        if up_detection is not None and up_homography is not None:
            xy = map_point(up_homography, up_detection.cx, up_detection.cy)
            if xy is not None:
                xy, axis_status = _apply_top_axis_mode(xy, cage_size_mm, top_axis_mode)
                status_parts.extend(axis_status)
                top_xy = _filtered_top_xy(label, xy, cage_size_mm, previous_xy_by_label)
                if top_xy is not None:
                    x_mm, y_mm, xy_status = top_xy
                    status_parts.extend(xy_status)
                else:
                    statuses.append(CoordinateStatus(label, "top_xy_outside"))
                    continue
            elif label in previous_xy_by_label:
                x_mm, y_mm = previous_xy_by_label[label]
                status_parts.append("top_xy_previous_map_failed")
            else:
                statuses.append(CoordinateStatus(label, "top_roi_map_failed"))
                continue
        elif label in previous_xy_by_label:
            x_mm, y_mm = previous_xy_by_label[label]
            status_parts.append("top_xy_previous_missing")
        elif up_detection is None:
            y_mm = 0.0
            status_parts.append("side_only_xy_unknown_y0")
        else:
            statuses.append(CoordinateStatus(label, "need_top_roi"))
            continue

        z_mm = 0.0

        if side_detection is None:
            statuses.append(CoordinateStatus(label, "top_xy_only_need_side_detection_for_z"))
            continue
        elif guide_model_version < 1:
            statuses.append(CoordinateStatus(label, "need_repick_side_guides_for_xz"))
            continue
        elif not has_side_guides:
            statuses.append(CoordinateStatus(label, "need_side_roi_for_xz"))
            continue
        else:
            side_xz = _side_xz_at_depth(side_detection, y_mm, cage_size_mm, rois, side_z_reference)
            if side_xz is None:
                statuses.append(CoordinateStatus(label, "side_xz_failed"))
                continue
            else:
                side_x_mm, z_mm, z_status = side_xz
                display_x_mm = side_x_mm
                display_y_mm = y_mm
                display_z_mm = z_mm
                if x_mm is None:
                    x_mm = side_x_mm
                    status_parts.append("side_only_x_from_side")
                else:
                    xdiff = abs(side_x_mm - x_mm)
                    if _has_top_x_outside(status_parts) and xdiff > 80.0:
                        x_mm = side_x_mm
                        status_parts.append(f"top_x_outside_side_fallback_{xdiff:.0f}mm")
                    elif xdiff > 80.0:
                        status_parts.append(f"side_top_xdiff_{xdiff:.0f}mm")
                status_parts.append(z_status)

        boundary = _boundary_status(x_mm, y_mm, z_mm, cage_size_mm)
        if boundary:
            status_parts.append(boundary)

        x_plot = _clamp(x_mm, 0.0, cage_size_mm["x"])
        y_plot = _clamp(y_mm, 0.0, cage_size_mm["y"])
        z_plot = _clamp(z_mm, 0.0, cage_size_mm["z"])
        if (x_plot, y_plot, z_plot) != (x_mm, y_mm, z_mm):
            status_parts.append("clamped_for_display")
        points.append(
            CoordinatePoint(
                label=label,
                x=float(x_plot),
                y=float(y_plot),
                z=float(z_plot),
                display_x=float(_clamp(display_x_mm, 0.0, cage_size_mm["x"])) if display_x_mm is not None else None,
                display_y=float(_clamp(display_y_mm, 0.0, cage_size_mm["y"])) if display_y_mm is not None else None,
                display_z=float(_clamp(display_z_mm, 0.0, cage_size_mm["z"])) if display_z_mm is not None else None,
            )
        )
        statuses.append(CoordinateStatus(label, "_".join(status_parts)))

    return points, statuses


def _stereo_points(side_by_label, up_by_label, rois, cage_size_mm, labels, z_reference,
                   guide_model_version, check_body_centers, lenses):
    cameras = cage_cameras(rois, lenses=lenses) if guide_model_version >= 1 else None
    size = np.array([cage_size_mm[k] for k in ("x", "y", "z")], dtype=float)
    points, statuses = [], []
    for label in labels:
        side, top = side_by_label.get(label), up_by_label.get(label)
        if cameras is None:
            statuses.append(CoordinateStatus(label, "need_valid_side_and_top_planes"))
            continue
        if side is None or top is None:
            statuses.append(CoordinateStatus(label, "stereo_missing_view"))
            continue
        side_camera, top_camera = cameras
        xyz_h = triangulate_pair(cameras, side, top, lenses)
        if not np.isfinite(xyz_h).all() or abs(xyz_h[3]) < 1e-10:
            statuses.append(CoordinateStatus(label, "stereo_triangulation_failed"))
            continue
        xyz_h /= xyz_h[3]
        if min(side_camera[2] @ xyz_h, top_camera[2] @ xyz_h) <= 1e-8:
            statuses.append(CoordinateStatus(label, "stereo_behind_camera"))
            continue
        if check_body_centers and body_pair_reprojection_error(cameras, xyz_h, side, top, lenses) > 1.0:
            statuses.append(CoordinateStatus(label, "stereo_inconsistent_body_centers"))
            continue
        status = "stereo_top_floor_ceiling"
        if lenses:
            status += "_lens_corrected"
            if None in lenses:
                status += "_side_only" if lenses[0] else "_top_only"
        if z_reference == "bbox_bottom":
            # The TOP measurement is the center. Solve the SIDE bottom row on
            # the vertical line at that reconstructed center's X/Y.
            bottom = side.y + side.h
            if lenses:
                _, bottom = lens_point(side.cx, bottom, lenses[0])
            row = side_camera[1] - bottom * side_camera[2]
            if abs(row[2]) < 1e-8:
                statuses.append(CoordinateStatus(label, "stereo_contact_z_failed"))
                continue
            xyz_h[2] = -(row[0] * xyz_h[0] + row[1] * xyz_h[1] + row[3]) / row[2]
            status += "_side_contact_z"
        xyz = xyz_h[:3] * size
        boundary = _boundary_status(*xyz, cage_size_mm)
        if boundary:
            status += "_" + boundary + "_clamped_for_display"
        if side.overlap_estimated:
            status += "_overlap_center_estimated_side"
        if top.overlap_estimated:
            status += "_overlap_center_estimated_top"
        x, y, z = map(float, np.clip(xyz, 0, size))
        points.append(CoordinatePoint(label, x, y, z, x, y, z))
        statuses.append(CoordinateStatus(label, status))
    return points, statuses


def _largest_by_label(detections: list[Detection], view: str) -> dict[str, Detection]:
    grouped: dict[str, Detection] = {}
    for detection in detections:
        if detection.view != view:
            continue
        previous = grouped.get(detection.label)
        if previous is None or detection.area > previous.area:
            grouped[detection.label] = detection
    return grouped


def _side_xz_at_depth(
    detection: Detection,
    y_mm: float,
    cage_size_mm: dict[str, float],
    roi_points: dict[str, list[dict[str, float]]],
    side_z_reference: str,
) -> tuple[float, float, str] | None:
    front = normalize_roi_points(roi_points.get("side_front", []))
    back = normalize_roi_points(roi_points.get("side_back", []))
    if not front or not back:
        return None

    y_norm = _normalized(y_mm, cage_size_mm["y"])
    slice_points = [_lerp_roi_point(front[index], back[index], y_norm) for index in range(4)]
    image_points = np.array([_as_pair(point) for point in slice_points], dtype=np.float64)
    target = np.array(
        [
            [0.0, float(cage_size_mm["z"])],
            [0.0, 0.0],
            [float(cage_size_mm["x"]), 0.0],
            [float(cage_size_mm["x"]), float(cage_size_mm["z"])],
        ],
        dtype=np.float64,
    )
    homography, _mask = cv2.findHomography(image_points, target, method=0)
    if homography is None:
        return None

    ref_x = float(detection.cx)
    bottom_y = float(detection.y + detection.h)
    ref_y = bottom_y if side_z_reference == "bbox_bottom" else float(detection.cy)
    mapped = map_point(homography, ref_x, ref_y)
    if mapped is None:
        return None
    x_mm, z_mm = mapped
    if side_z_reference == "bbox_bottom":
        if abs(z_mm) < 80.0:
            z_mm = 0.0
        return x_mm, z_mm, "side_contact_z"

    bottom_mapped = map_point(homography, ref_x, bottom_y)
    if bottom_mapped is not None:
        _bottom_x_mm, bottom_z_mm = bottom_mapped
        body_z_mm = z_mm - bottom_z_mm
        if (
            FLOOR_CONTACT_MIN_Z_MM <= bottom_z_mm <= FLOOR_CONTACT_MAX_Z_MM
            and z_mm >= bottom_z_mm
            and z_mm <= FLOOR_RELATIVE_MAX_CENTROID_Z_MM
            and body_z_mm <= FLOOR_RELATIVE_MAX_BODY_Z_MM
        ):
            return x_mm, max(0.0, z_mm - bottom_z_mm), "side_floor_relative_centroid_z"
    if -120.0 <= z_mm < 0.0:
        return x_mm, 0.0, "side_centroid_z_floor_clamped"
    return x_mm, z_mm, "side_centroid_z"


def _filtered_top_xy(
    label: str,
    top_xy_mm: tuple[float, float],
    cage_size_mm: dict[str, float],
    previous_xy_by_label: dict[str, tuple[float, float]],
) -> tuple[float, float, list[str]] | None:
    top_x_mm, top_y_mm = top_xy_mm
    cage_x = float(cage_size_mm["x"])
    cage_y = float(cage_size_mm["y"])
    status = ["top_xy"]
    filtered_x, x_status = _soft_bound_top_axis(top_x_mm, cage_x, "x")
    filtered_y, y_status = _soft_bound_top_axis(top_y_mm, cage_y, "y")
    status.extend(x_status)
    status.extend(y_status)

    previous = previous_xy_by_label.get(label)
    if previous is None:
        return filtered_x, filtered_y, status + ["top_xy_init"]

    prev_x, prev_y = float(previous[0]), float(previous[1])
    dx = filtered_x - prev_x
    dy = filtered_y - prev_y
    distance = float(np.hypot(dx, dy))
    if distance > TOP_XY_MAX_STEP_MM:
        scale = TOP_XY_MAX_STEP_MM / distance
        return prev_x + dx * scale, prev_y + dy * scale, status + [f"top_xy_step_limited_{distance:.0f}mm"]
    if distance < 1.0:
        return prev_x, prev_y, status + ["top_xy_held"]
    return prev_x + dx * TOP_XY_SMOOTHING_ALPHA, prev_y + dy * TOP_XY_SMOOTHING_ALPHA, status + ["top_xy_smoothed"]


def _apply_top_axis_mode(
    xy_mm: tuple[float, float],
    cage_size_mm: dict[str, float],
    top_axis_mode: str,
) -> tuple[tuple[float, float], list[str]]:
    x_mm, y_mm = xy_mm
    if top_axis_mode != "swap_xy":
        return (x_mm, y_mm), []

    cage_x = max(1.0, float(cage_size_mm["x"]))
    cage_y = max(1.0, float(cage_size_mm["y"]))
    swapped_x = float(y_mm) / cage_y * cage_x
    swapped_y = float(x_mm) / cage_x * cage_y
    return (swapped_x, swapped_y), ["top_axis_swap_xy"]


def _soft_bound_top_axis(value: float, upper: float, axis: str) -> tuple[float, list[str]]:
    upper = max(1.0, float(upper))
    value = float(value)
    if 0.0 <= value <= upper:
        return value, []

    edge = min(180.0, upper * TOP_OUTSIDE_EDGE_FRACTION)
    margin = max(edge, upper * TOP_OUTSIDE_MARGIN_FRACTION)
    if value < 0.0:
        t = _clamp((value + margin) / margin, 0.0, 1.0)
        return edge * t, [f"top_{axis}_soft_lower"]

    t = _clamp((value - upper) / margin, 0.0, 1.0)
    return upper - edge + edge * t, [f"top_{axis}_soft_upper"]


def _has_top_x_outside(status_parts: list[str]) -> bool:
    return any(status in {"top_x_soft_lower", "top_x_soft_upper"} for status in status_parts)


def _lerp_roi_point(a: dict[str, float], b: dict[str, float], t: float) -> dict[str, float]:
    return {"x": float(a["x"]) + (float(b["x"]) - float(a["x"])) * t, "y": float(a["y"]) + (float(b["y"]) - float(a["y"])) * t}


def _as_pair(point: dict[str, float]) -> tuple[float, float]:
    return float(point["x"]), float(point["y"])


def _normalized(value: float, upper: float) -> float:
    return _clamp(float(value) / max(1.0, float(upper)), 0.0, 1.0)


def _boundary_status(x: float, y: float, z: float, cage_size_mm: dict[str, float]) -> str:
    outside = []
    for axis, value, upper in [
        ("x", x, cage_size_mm["x"]),
        ("y", y, cage_size_mm["y"]),
        ("z", z, cage_size_mm["z"]),
    ]:
        if value < 0.0:
            outside.append(f"{axis}{value:.0f}mm")
        elif value > upper:
            outside.append(f"{axis}+{value - upper:.0f}mm")
    return "outside_" + "_".join(outside) if outside else ""


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(float(lower), min(float(upper), float(value)))
