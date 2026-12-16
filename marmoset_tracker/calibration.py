from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np


STEREO_KEYS = ("side_front", "side_back", "up_floor", "up_ceiling")
ROI_KEYS = (*STEREO_KEYS, "up")
ROI_COLORS = {
    "side_front": (255, 210, 0),
    "side_back": (255, 0, 190),
    "up": (255, 210, 0),
    "up_ceiling": (255, 210, 0),
    "up_floor": (255, 0, 190),
}
ROI_LABELS = {
    "side_front": "SIDE front ROI",
    "side_back": "SIDE back ROI",
    "up": "Legacy TOP footprint ROI",
    "up_ceiling": "TOP ceiling ROI",
    "up_floor": "TOP floor ROI",
}


def uses_top_planes(rois: dict) -> bool:
    return bool(rois.get("up_floor") or rois.get("up_ceiling"))


def cage_image_mask(rois: dict, view: str, shape: tuple[int, int], scale: float) -> np.ndarray | None:
    """Rasterize the cage silhouette at detection resolution from both faces in this view."""
    keys = ("side_front", "side_back") if view == "side" else ("up_floor", "up_ceiling")
    if any(len(rois.get(key, [])) != 4 for key in keys):
        # One face (including a legacy TOP floor footprint) cannot enclose all heights/depths.
        return None
    faces = tuple(tuple((float(p["x"]), float(p["y"])) for p in rois[key]) for key in keys)
    return _rasterize_cage(faces, shape, scale)


@lru_cache(maxsize=4)
def _rasterize_cage(faces: tuple, shape: tuple[int, int], scale: float) -> np.ndarray | None:
    faces_px = np.asarray(faces, dtype=np.float32)
    if not np.isfinite(faces_px).all() or any(not cv2.isContourConvex(face) for face in faces_px):
        return None
    hull = cv2.convexHull(faces_px.reshape(-1, 2))
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.rint(hull * scale).astype(np.int32), 1)
    mask.setflags(write=False)
    return mask


def calibration_problem(rois: dict) -> str:
    keys = STEREO_KEYS if uses_top_planes(rois) or not rois.get("up") else ("side_front", "side_back", "up")
    missing = [ROI_LABELS[key] for key in keys if len(rois.get(key, [])) != 4]
    if missing:
        return "Pick " + ", ".join(missing) + "."
    if uses_top_planes(rois) and cage_cameras(rois) is None:
        return "Check corresponding corners and their order on both cage planes in each view."
    return ""


# Division models measured from the four outer rails of 807-coord val.
# Coefficients use radius in units of 1,000 native sensor pixels.
SIDE_LENS = (-0.13069447994013567, 539.5, 959.5)
TOP_LENS = (-0.3318260011871094, 1008.548078, 578.158549)


def lens_pair_supported(side_shape, up_shape) -> bool:
    return side_shape[:2] == (1920, 1080) and up_shape[:2] == (1080, 1920)


def border_curve(points, width, height):
    """Interpolate the clicked rail points with a chord-length cubic Hermite spline."""
    p = np.asarray(points, dtype=float)
    if len(p) < 3:
        return p
    lengths = np.linalg.norm(np.diff(p, axis=0), axis=1, keepdims=True)
    slopes = np.diff(p, axis=0) / np.maximum(lengths, 1e-9)
    # Weight adjacent slopes by the opposite span for unevenly spaced clicks.
    tangents = ((lengths[1:] * slopes[:-1] + lengths[:-1] * slopes[1:])
                / np.maximum(lengths[:-1] + lengths[1:], 1e-9))
    # Extend the bend to the two ends, including the common three-click arc.
    tangents = np.vstack((2*slopes[0] - tangents[0], tangents, 2*slopes[-1] - tangents[-1]))
    t = np.linspace(0, 1, 32, endpoint=False)[:, None, None]
    curve = ((1 - t)**2 * ((1 + 2*t)*p[:-1] + t*lengths*tangents[:-1])
             + t**2 * ((3 - 2*t)*p[1:] - (1 - t)*lengths*tangents[1:]))
    samples = np.vstack((curve.transpose(1, 0, 2).reshape(-1, 2), p[-1]))
    return np.clip(samples, 0, (width - 1, height - 1))


def sample_border(points, width, height):
    """Use equal arc-length spacing for the lens fit regardless of click spacing."""
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 5 or not np.isfinite(p).all():
        raise ValueError("Click the start, a middle point and the end of one edge.")
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    length = np.linalg.norm(p[-1] - p[0])
    if length < .2 * min(width, height) or distance[-1] > 1.3 * length:
        raise ValueError("Follow one long edge at a time, without turning a corner.")
    u = np.linspace(0, distance[-1], 65)
    return np.column_stack([np.interp(u, distance, axis) for axis in p.T]).tolist()


def _detect_rail(gray, stroke):
    """Follow one continuous contrast edge in a narrow strip around a drawn rail."""
    height, width = gray.shape
    points = np.asarray(stroke, dtype=float)
    tangent = points[-1] - points[0]
    length = np.linalg.norm(tangent)
    if length < .2 * min(width, height):
        return None
    # Use the same search direction for a rail drawn from either end.
    if tangent[np.argmax(abs(tangent))] < 0:
        points = points[::-1]
        tangent = -tangent
    tangent /= length
    normal = np.array([-tangent[1], tangent[0]])
    along = (points - points[0]) @ tangent
    if np.any(np.diff(along) <= 0):
        return None

    # Skip the corner joints. Sample across the stroke at 3x the profile density.
    radius = max(6, round(.025 * min(width, height)))
    u = np.linspace(.03, .97, 193)
    guide = np.interp(u * length, along, (points - points[0]) @ normal)
    origin = points[0] + u[:, None] * length * tangent
    offsets = guide[:, None] + np.arange(-radius-2, radius+3)
    pixels = origin[:, None, :] + offsets[..., None] * normal
    band = cv2.remap(gray, pixels.astype(np.float32), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    grad = np.diff(cv2.GaussianBlur(band.astype(np.float32), (5, 3), 1), axis=1)
    left, peak, right = grad[:, :-2], grad[:, 1:-1], grad[:, 2:]
    peaks = ((peak > left) & (peak >= right) & (peak > 8)) | ((peak < left) & (peak <= right) & (peak < -8))
    rows, cols = np.nonzero(peaks)
    contrast = peak[peaks]
    # Subpixel gradient peaks. Favor nearby edges and cap the influence of glare.
    shift = .5 * (right[peaks] - left[peaks]) / (2*contrast - right[peaks] - left[peaks])
    distance = offsets[rows, cols+1] + .5 + shift
    score = np.minimum(abs(contrast) / 24, 1) * np.exp(-.7 * ((distance - guide[rows]) / radius)**2)

    # RANSAC over the start, middle and end of the same contrast polarity.
    # The quadratic only rejects outliers. The lens fit uses measured pixels.
    design = np.column_stack([u*u, u, np.ones_like(u)])
    best, result = 0, None
    for sign in (-1, 1):
        idx = np.flatnonzero(sign * contrast > 0)
        parts = np.split(idx, np.searchsorted(rows[idx], [40, 72, 122, 154]))[::2]
        if any(len(part) < 6 for part in parts):
            continue
        rng = np.random.default_rng(0)
        samples = np.column_stack([rng.choice(part, 160, p=score[part] / score[part].sum()) for part in parts])
        fits = np.linalg.solve(design[rows[samples]], distance[samples, None])[..., 0]
        trials = fits @ design.T
        trials = trials[np.max(abs(trials - guide), axis=1) <= radius + 1]
        if not len(trials):
            continue
        error = trials[:, rows[idx]] - distance[idx]
        rank = (np.maximum(1 - (error/2)**2, 0) * score[idx]).sum(axis=1)
        if rank.max() <= best:
            continue
        predicted = trials[rank.argmax()]
        for _ in range(3):
            keep = idx[abs(predicted[rows[idx]] - distance[idx]) < 1.65]
            if len(keep) < .6 * len(u):
                break
            predicted = design @ np.linalg.lstsq(design[rows[keep]], distance[keep], rcond=None)[0]
        keep = idx[abs(predicted[rows[idx]] - distance[idx]) < .95]
        measured = origin[rows[keep]] + distance[keep, None] * normal
        inside = ((measured >= 0) & (measured <= (width-1, height-1))).all(axis=1)
        positions, first = np.unique(rows[keep][inside], return_index=True)
        if len(positions) < .6 * len(u) or np.diff(np.r_[0, positions, len(u)]).max() > .22 * len(u):
            continue
        best = rank.max()
        targets = np.linspace(positions[0], positions[-1], 65)
        result = np.column_stack([np.interp(targets, positions, axis) for axis in measured[inside][first].T]).tolist()
    return result


def refine_border_lens(strokes, gray):
    """Fit detected rails while retaining the user's original editable guides."""
    height, width = gray.shape
    rails = [rail for stroke in strokes if (rail := _detect_rail(gray, stroke)) is not None]
    if not rails or len(rails) * 2 < len(strokes):
        raise ValueError("Too few clear edges. Trace closer to the rim or choose a clearer frame.")
    profile = fit_border_lens(rails, width, height)
    if profile["after_px"] > max(1.5, .0015 * min(width, height)):
        raise ValueError("Detected edges disagree. Check the curves or choose a clearer frame.")
    return dict(profile, strokes=strokes, refined_strokes=rails)


def fit_border_lens(strokes, width, height):
    """Fit a centered radial division model from independently traced straight rails."""
    if not strokes:
        return {}
    center = (np.array([width, height]) - 1) / 2
    radius = np.linalg.norm(center)
    p = (np.asarray(strokes, dtype=float) - center) / radius
    r2 = np.sum(p*p, axis=-1)
    # A straight rail through the optical center provides no radial constraint.
    delta = p[:, -1] - p[:, 0]
    offset = abs(delta[:, 0]*p[:, 0, 1] - delta[:, 1]*p[:, 0, 0])
    if np.max(offset * np.linalg.norm(delta, axis=1)) < .01:
        raise ValueError("Use a longer outer edge away from the image center.")

    def errors(coefficients):
        k = coefficients[:, None, None]
        scale = 1 + k * r2
        q = p / scale[..., None]
        centered = q - q.mean(axis=2, keepdims=True)
        normal = np.linalg.eigh(centered.swapaxes(-1, -2) @ centered)[1][..., 0]
        normal = normal[:, :, None, :]
        # Convert normal distances back to input pixels with the local Jacobian.
        # Otherwise shrinking a noisy stroke can look like straightening it.
        distance = (centered * normal).sum(axis=-1)
        gradient = normal - (2 * k * (q * normal).sum(axis=-1))[..., None] * p
        pixels = radius * distance * scale / np.linalg.norm(gradient, axis=-1)
        return np.sqrt(np.mean(pixels**2, axis=(1, 2)))

    # Limit curvature to the invertible range, with margin at sensor corners.
    grid = np.linspace(-.65, .65, 131)
    residual = errors(grid)
    i = int(residual.argmin())
    if i in (0, len(grid)-1):
        raise ValueError("Curvature is out of range. Use one curve per straight rail.")
    fine = np.linspace(grid[i-1], grid[i+1], 81)
    score = errors(fine)
    j = int(score.argmin())
    if score[j] > .008 * radius:
        raise ValueError("The edges disagree. Undo and trace the same rim more closely.")
    before = residual[len(grid)//2]
    if before - score[j] < .05:  # Ignore subpixel gains below 0.05 input pixels.
        return dict(width=width, height=height, strokes=strokes, k=0.,
                    before_px=float(before), after_px=float(before))
    return dict(width=width, height=height, strokes=strokes,
                k=float(fine[j] * 1e6 / radius**2),
                before_px=float(before), after_px=float(score[j]))


def stereo_lenses(side_shape, up_shape, enabled, profiles):
    if not enabled:
        return None
    if not profiles:
        return (SIDE_LENS, TOP_LENS) if lens_pair_supported(side_shape, up_shape) else None
    # Never mix another camera's manual calibration with the 807 preset.
    lenses = []
    for view, shape in (("side", side_shape), ("up", up_shape)):
        profile = profiles.get(view)
        if profile and profile["k"] and (profile["height"], profile["width"]) == shape[:2]:
            lenses.append((profile["k"], (shape[1] - 1) / 2, (shape[0] - 1) / 2))
        else:
            lenses.append(None)
    return tuple(lenses) if any(lenses) else None


def lens_point(x, y, lens, *, inverse=False):
    """Map raw pixels to the rectified sensor plane, or back for reprojection."""
    if lens is None:
        return x, y
    k, cx, cy = lens
    dx, dy = x - cx, y - cy
    r = k * (dx * dx + dy * dy) / 1e6
    if inverse and 4 * r > 1:
        return float("inf"), float("inf")
    scale = 2 / (1 + np.sqrt(1 - 4 * r)) if inverse else 1 / (1 + r)
    return cx + dx * scale, cy + dy * scale


def cage_cameras(rois: dict, *, lenses=None, correct_lens=False):
    if any(len(rois.get(key, [])) != 4 for key in STEREO_KEYS):
        return None
    try:
        corners = tuple(tuple((float(p["x"]), float(p["y"])) for p in rois[key]) for key in STEREO_KEYS)
    except (TypeError, ValueError, KeyError, OverflowError):
        return None
    return _fit_cage_cameras(corners, (SIDE_LENS, TOP_LENS) if correct_lens else lenses)


def triangulate_pair(cameras, side, top, lenses):
    observations = []
    for body, lens in zip((side, top), lenses or (None, None)):
        xy = lens_point(body.cx, body.cy, lens)
        observations.append(np.array(xy, dtype=float).reshape(2, 1))
    return cv2.triangulatePoints(*cameras, *observations).ravel()


def body_pair_reprojection_error(cameras, xyz_h, side, top, lenses=None) -> float:
    """Maximum center reprojection error in units of each observed box's radius."""
    if not np.isfinite(xyz_h).all() or abs(xyz_h[3]) < 1e-10:
        return float("inf")
    world = xyz_h / xyz_h[3]
    errors = []
    for camera, body, lens in zip(cameras, (side, top), lenses or (None, None)):
        projected = camera @ world
        if projected[2] <= 1e-8:
            return float("inf")
        u, v = projected[:2] / projected[2]
        u, v = lens_point(u, v, lens, inverse=True)
        radius = max(body.w, body.h, 1) / 2
        errors.append(np.hypot(u - body.cx, v - body.cy) / radius)
    return max(errors)


@lru_cache(maxsize=32)
def _fit_cage_cameras(corners, lenses):
    if lenses:
        corners = [[lens_point(x, y, lens) for x, y in face]
                   for face, lens in zip(corners, (lenses[0], lenses[0], lenses[1], lenses[1]))]
    # World coordinates are fractions of cage width, depth (front = 0), and height.
    face = [(0, 1), (0, 0), (1, 0), (1, 1)]
    side_world = [(x, y, z, 1) for y in (0, 1) for x, z in face]
    top_world = [(x, y, z, 1) for z in (0, 1) for x, y in face]
    side = _fit_projection(side_world, corners[:2])
    top = _fit_projection(top_world, corners[2:])
    if side is None or top is None:
        return None
    return side, top


def _fit_projection(world_corners, image_faces):
    """Normalized direct linear transform from eight non-coplanar cage corners."""
    faces = np.asarray(image_faces, dtype=np.float64)
    if not np.isfinite(faces).all() or any(not cv2.isContourConvex(face.astype(np.float32)) for face in faces):
        return None
    pixels = faces.reshape(8, 2)
    center = pixels.mean(axis=0)
    scale = np.sqrt(np.mean((pixels - center) ** 2))
    if scale <= 1e-8 or np.allclose(faces[0], faces[1], atol=1e-5):
        return None
    u, v = ((pixels - center) / scale).T
    world = np.asarray(world_corners, dtype=float)
    zeros = np.zeros_like(world)
    system = np.vstack((np.column_stack((world, zeros, -u[:, None] * world)),
                        np.column_stack((zeros, world, -v[:, None] * world))))
    _, singular, vt = np.linalg.svd(system, full_matrices=False)
    if singular[-2] <= 1e-8 * singular[0]:
        return None
    projection = vt[-1].reshape(3, 4)
    depth = world @ projection[2]
    if depth.mean() < 0:
        projection = -projection
        depth = -depth
    if depth.min() <= 1e-8:
        return None
    projection /= depth.mean()
    denormalize = np.array([[scale, 0, center[0]], [0, scale, center[1]], [0, 0, 1]])
    projection = denormalize @ projection
    fitted = world @ projection.T
    error = np.linalg.norm(fitted[:, :2] / fitted[:, 2:] - pixels, axis=1)
    # A grossly misplaced or misordered corner should not silently calibrate a pair.
    if error.max() > 0.08 * np.linalg.norm(np.ptp(pixels, axis=0)):
        return None
    return projection


def normalize_roi_points(raw_points: object) -> list[dict[str, float]]:
    if not isinstance(raw_points, list):
        return []
    normalized: list[dict[str, float]] = []
    for item in raw_points[:4]:
        if not isinstance(item, dict) or "x" not in item or "y" not in item:
            continue
        normalized.append({"x": float(item["x"]), "y": float(item["y"])})
    return normalized if len(normalized) == 4 else []


def normalize_roi_config(raw_config: object) -> dict[str, list[dict[str, float]]]:
    normalized = {key: [] for key in ROI_KEYS}
    if not isinstance(raw_config, dict):
        return normalized
    for key in ROI_KEYS:
        normalized[key] = normalize_roi_points(raw_config.get(key, []))
    return normalized


def migrate_landmarks_to_rois(raw_calibration: object) -> dict[str, list[dict[str, float]]]:
    rois = {key: [] for key in ROI_KEYS}
    if not isinstance(raw_calibration, dict):
        return rois
    side = _point_by_id(raw_calibration.get("side", []))
    rois["side_front"] = _points_from_ids(
        side,
        ["front_right_top", "front_right_bottom", "back_right_bottom", "back_right_top"],
    )
    rois["side_back"] = _points_from_ids(
        side,
        ["front_left_top", "front_left_bottom", "back_left_bottom", "back_left_top"],
    )
    up = _point_by_id(raw_calibration.get("up", []))
    rois["up"] = _points_from_ids(
        up,
        ["back_left_floor", "front_left_floor", "front_right_floor", "back_right_floor"],
    )
    return rois


def roi_homography_to_xy(
    points: list[dict[str, float]],
    cage_size_mm: dict[str, float],
) -> np.ndarray | None:
    image_points = _image_points(points)
    if image_points is None:
        return None
    target = np.array(
        [
            [0.0, float(cage_size_mm["y"])],
            [0.0, 0.0],
            [float(cage_size_mm["x"]), 0.0],
            [float(cage_size_mm["x"]), float(cage_size_mm["y"])],
        ],
        dtype=np.float64,
    )
    return _find_homography(image_points, target)


def map_point(homography: np.ndarray | None, x: float, y: float) -> tuple[float, float] | None:
    if homography is None:
        return None
    point = np.array([float(x), float(y), 1.0], dtype=np.float64)
    mapped = homography @ point
    if abs(float(mapped[2])) < 1e-9:
        return None
    return float(mapped[0] / mapped[2]), float(mapped[1] / mapped[2])


def _image_points(points: list[dict[str, float]]) -> np.ndarray | None:
    normalized = normalize_roi_points(points)
    if len(normalized) != 4:
        return None
    return np.array([[point["x"], point["y"]] for point in normalized], dtype=np.float64)


def _find_homography(source: np.ndarray, target: np.ndarray) -> np.ndarray | None:
    homography, _mask = cv2.findHomography(source, target, method=0)
    return homography


def _point_by_id(raw_points: object) -> dict[str, dict[str, float]]:
    by_id: dict[str, dict[str, float]] = {}
    if not isinstance(raw_points, list):
        return by_id
    for item in raw_points:
        if not isinstance(item, dict) or "id" not in item or "x" not in item or "y" not in item:
            continue
        by_id[str(item["id"])] = {"x": float(item["x"]), "y": float(item["y"])}
    return by_id


def _points_from_ids(point_by_id: dict[str, dict[str, float]], ids: list[str]) -> list[dict[str, float]]:
    points = [point_by_id[key] for key in ids if key in point_by_id]
    return points if len(points) == 4 else []
