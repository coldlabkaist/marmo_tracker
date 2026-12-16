from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from math import ceil, hypot, isfinite, log, pi, sqrt
from numbers import Integral

import cv2
import numpy as np

from .calibration import cage_image_mask
from .config import MARKERLESS, MASK_LABELS, MaskConfig


@dataclass
class Detection:
    view: str
    label: str
    area: int
    cx: float
    cy: float
    x: int
    y: int
    w: int
    h: int
    overlap_estimated: bool = False
    return_anchor: tuple[float, float] | None = None


@dataclass(frozen=True, eq=False)
class MaskRegion:
    """Tight binary crop in analysis pixels with center and area in original pixels."""
    x: int
    y: int
    mask: np.ndarray
    scale: float
    cx: float
    cy: float
    area: float

    def clipped(self, left: float, top: float, right: float, bottom: float) -> MaskRegion | None:
        """Retain foreground pixels whose original coordinates lie in the half-open box."""
        height, width = self.mask.shape
        x0 = max(0, ceil(left * self.scale) - self.x)
        y0 = max(0, ceil(top * self.scale) - self.y)
        x1 = min(width, ceil(right * self.scale) - self.x)
        y1 = min(height, ceil(bottom * self.scale) - self.y)
        if x1 <= x0 or y1 <= y0:
            return None
        if (x0, y0, x1, y1) == (0, 0, width, height):
            return self
        retained = self.mask[y0:y1, x0:x1]
        dx, dy, w, h = cv2.boundingRect(retained)
        if not w or not h:
            return None
        mask = retained[dy:dy+h, dx:dx+w]
        x, y = self.x + x0 + dx, self.y + y0 + dy
        moments = cv2.moments(mask, binaryImage=True)
        area = moments["m00"]
        cx = (x + moments["m10"] / area) / self.scale
        cy = (y + moments["m01"] / area) / self.scale
        return MaskRegion(x, y, mask, self.scale, cx, cy, area / self.scale**2)

    def iou(self, other: MaskRegion) -> float:
        if self.scale != other.scale:
            return 0.0
        left, top = max(self.x, other.x), max(self.y, other.y)
        right = min(self.x + self.mask.shape[1], other.x + other.mask.shape[1])
        bottom = min(self.y + self.mask.shape[0], other.y + other.mask.shape[0])
        if right <= left or bottom <= top:
            return 0.0
        a = self.mask[top-self.y:bottom-self.y, left-self.x:right-self.x]
        b = other.mask[top-other.y:bottom-other.y, left-other.x:right-other.x]
        intersection = np.count_nonzero(a & b)
        union = round((self.area + other.area) * self.scale**2) - intersection
        return intersection / union


@dataclass(frozen=True)
class FrameChannels:
    h: np.ndarray
    s: np.ndarray
    v: np.ndarray
    b: np.ndarray
    g: np.ndarray
    r: np.ndarray


class MaskDetector:
    def __init__(self, config: MaskConfig | None = None, roi_points: dict | None = None) -> None:
        self.config = config or MaskConfig()
        self.roi_points = roi_points if roi_points is not None else {}
        self.backgrounds: dict[str, np.ndarray] = {}

    def _markerless_gray(self, frame):
        scale = min(self._analysis_scale(), 270 / min(frame.shape[:2]))
        small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(gray, (3, 3), .8), scale

    def sample_background(self, reader, canceled):
        """Estimate the fixed scene behind a single dark animal, even when it pauses."""
        samples = []
        for i in np.linspace(0, reader.frame_count - 1, min(17, reader.frame_count), dtype=int):
            if canceled():
                return None
            gray, _ = self._markerless_gray(reader.read(int(i), copy=False))
            samples.append(gray)
        # A high percentile tolerates long rests and rejects isolated bright flashes.
        rank = len(samples) - (2 if len(samples) >= 8 else 1)
        return np.partition(np.stack(samples), rank, axis=0)[rank].copy()

    def _markerless(self, frame, view):
        background = self.backgrounds.get(view)
        if background is None:
            return []
        gray, scale = self._markerless_gray(frame)
        difference = cv2.subtract(background, gray)
        mask = ((difference > 32) & (gray < 105)).astype(np.uint8)
        if view == "up":
            # Exposure bands can join the mesh to the animal before labeling.
            # Require a 40% drop on dim rows, relaxing by up to 16 gray levels
            # elsewhere to keep the lower-contrast parts of the torso.
            row_drop = cv2.reduce(difference, 1, cv2.REDUCE_AVG, dtype=cv2.CV_32F)
            limit = cv2.convertScaleAbs(background, alpha=.60) + np.maximum(0, 16 - row_drop)
            mask &= gray < limit
        cage = cage_image_mask(self.roi_points, view, gray.shape, scale)
        if cage is not None:
            mask &= cage
        strong = (difference > 48) & (mask != 0)
        # Bridge thin wires across the body, then remove thin bars and tails.
        diameter = 2 * max(1, round(min(gray.shape) * .012)) + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        if cage is not None:
            mask &= cage
        # Group body fragments across a wider rail. Measure only the original
        # foreground so the extra pixels never affect the center, box or area.
        bridge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter + 2, diameter + 2))
        count, ids, stats, centers = cv2.connectedComponentsWithStats(cv2.dilate(mask, bridge))
        if count <= 1:
            return []
        # Exposure changes can darken a large strip of mesh just above the
        # foreground threshold. Rank by high-contrast pixels inside each body.
        foreground = mask != 0
        areas = np.bincount(ids[foreground], minlength=count)
        support = np.bincount(ids[foreground & strong], minlength=count)
        min_area = max(self.config.min_area * scale**2, .001 * gray.size)
        valid = (areas >= min_area) & (areas <= .12 * gray.size) & (support >= .2 * areas)
        if not valid.any():
            return []
        idx = int((support * valid).argmax())
        blob = mask & (ids == idx)
        x, y, w, h = cv2.boundingRect(blob)
        stats[idx] = x, y, w, h, areas[idx]
        # Weight the thick interior more than protruding limbs. Map pixel centers
        # back to the native image for the same stereo calibration as color masks.
        blob = blob[y:y+h, x:x+w]
        thickness = cv2.distanceTransform(np.pad(blob, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        moments = cv2.moments(thickness)
        centers[idx] = (x + moments["m10"] / moments["m00"] + .5 * (1-scale),
                        y + moments["m01"] / moments["m00"] + .5 * (1-scale))
        return [self._component_detection(stats, centers, idx, view, "marmoset", scale)]

    def detect(
        self,
        frame_bgr: np.ndarray,
        view: str,
        exclude_polygons: list[list[dict[str, float]]] | None = None,
    ) -> list[Detection]:
        if self.config.preset == MARKERLESS:
            return self._markerless(frame_bgr, view)
        scale, labels = self._cleaned_masks(frame_bgr, view, exclude_polygons)
        detections: list[Detection] = []
        for label, clean in labels:
            components = self._components(clean, view, label, scale)
            detections.extend(self._select_components(components))
        detections.sort(key=lambda item: item.area, reverse=True)
        return detections

    def detect_candidates(
        self,
        frame_bgr: np.ndarray,
        view: str,
        exclude_polygons: list[list[dict[str, float]]] | None = None,
    ) -> list[Detection]:
        """Return individual components without merging unrelated blobs."""
        scale, masks = self._cleaned_masks(frame_bgr, view, exclude_polygons)
        detections = [candidate for label, clean in masks
                      for candidate in self._components(clean, view, label, scale)]
        return sorted(detections, key=lambda item: item.area, reverse=True)

    def detect_seed(
        self,
        frame_bgr: np.ndarray,
        view: str,
        label: str,
        x: float,
        y: float,
        exclude_polygons: list[list[dict[str, float]]] | None = None,
    ) -> Detection | None:
        """Resolve a click on an actual color-mask pixel, not merely its bounding box."""
        height, width = frame_bgr.shape[:2]
        if not (isfinite(x) and isfinite(y) and 0 <= x < width and 0 <= y < height):
            return None
        scale, masks = self._cleaned_masks(frame_bgr, view, exclude_polygons)
        clean = next((mask for mask_label, mask in masks if mask_label == label), None)
        if clean is None:
            return None
        sx = max(0, min(clean.shape[1] - 1, int(round(x * scale))))
        sy = max(0, min(clean.shape[0] - 1, int(round(y * scale))))
        _, component_ids, stats, centroids = cv2.connectedComponentsWithStats(clean, 8)
        idx = int(component_ids[sy, sx])
        if idx == 0 or int(stats[idx, cv2.CC_STAT_AREA]) < max(1, int(round(self.config.min_area * scale * scale))):
            return None
        return self._component_detection(stats, centroids, idx, view, label, scale)

    def body_support(
        self,
        frame_bgr: np.ndarray,
        view: str,
        label: str,
        center_detection: Detection,
        exclude_polygons: list[list[dict[str, float]]] | None = None,
    ) -> MaskRegion | None:
        """Find the pre-erosion color component overlapping a selected body's box."""
        d = center_detection
        if (view, label) != (d.view, d.label) or d.w <= 0 or d.h <= 0 or label not in self.config.labels:
            return None
        scale, masks = self._cleaned_masks(frame_bgr, view, exclude_polygons, body=False, only_label=label)
        clean = masks[0][1]
        h, w = clean.shape
        x, y = round(d.x * scale), round(d.y * scale)
        left, top = max(0, x), max(0, y)
        right, bottom = min(w, x + round(d.w * scale)), min(h, y + round(d.h * scale))
        if left >= right or top >= bottom:
            return None
        count, ids, stats, centroids = cv2.connectedComponentsWithStats(clean, connectivity=8)
        overlap = np.bincount(ids[top:bottom, left:right].ravel(), minlength=count)
        overlap[0] = 0
        idx = int(overlap.argmax())
        if not overlap[idx] or np.count_nonzero(overlap == overlap[idx]) != 1:
            return None
        x, y, w, h, area = map(int, stats[idx])
        mask = (ids[y:y+h, x:x+w] == idx).astype(np.uint8)
        cx, cy = centroids[idx] / scale
        return MaskRegion(x, y, mask, scale, float(cx), float(cy), area / scale**2)

    def another_body_covers(self, frame, detection, radius, exclusions, candidates):
        """Require both a different observed body and its color at the occluded center."""
        cx, cy = detection.cx, detection.cy
        for (view, label), bodies in candidates.items():
            if view != detection.view or label == detection.label or len(bodies) != 1:
                continue
            body = bodies[0]
            if not (body.x <= cx < body.x + body.w and body.y <= cy < body.y + body.h):
                continue
            scale, masks = self._cleaned_masks(frame, view, exclusions, body=False, only_label=label)
            mask = masks[0][1]
            x0, y0 = (max(0, round((v - radius) * scale)) for v in (cx, cy))
            x1, y1 = (round((v + radius) * scale) for v in (cx, cy))
            crop = mask[y0:y1, x0:x1]
            if crop.size and np.count_nonzero(crop) >= 0.6 * crop.size:
                return True
        return False

    def _cleaned_masks(self, frame_bgr: np.ndarray, view: str, exclude_polygons, *, body=True, only_label=None):
        scale = self._analysis_scale()
        frame_for_detection = self._resize_for_detection(frame_bgr, scale)
        channels = self._channels(frame_for_detection)
        cage = cage_image_mask(self.roi_points, view, channels.h.shape, scale)
        cleaned = []
        for label, mask in self._active_masks(channels, only_label):
            if cage is not None:
                cv2.bitwise_and(mask, cage, dst=mask)
            clean = self._clean_mask(mask)
            if cage is not None:
                cv2.bitwise_and(clean, cage, dst=clean)
            if label == "green" and exclude_polygons:
                for polygon in exclude_polygons:
                    if len(polygon) >= 3:
                        points = np.rint(np.array([(point["x"], point["y"]) for point in polygon], dtype=np.float64) * scale).astype(np.int32)
                        cv2.fillPoly(clean, [points], 0)
            if body and self.config.component_mode == "body_center":
                clean = self._body_mask(clean, scale)
            cleaned.append((label, clean))
        return scale, cleaned

    def _body_mask(self, mask: np.ndarray, scale: float) -> np.ndarray:
        count, ids, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        result = np.zeros_like(mask)
        min_area = max(1, round(self.config.min_area * scale * scale))
        for idx in range(1, count):
            x, y, w, h, area = stats[idx]
            if area < min_area:
                continue
            region = np.s_[y:y+h, x:x+w]
            component = (ids[region] == idx).astype(np.uint8)
            # Pad the tight crop so thickness is measured from the true mask edge.
            thickness = cv2.distanceTransform(np.pad(component, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
            # Erode by 60% of the thickest radius. A floor relative to area
            # also rejects long, thin detached pieces with no substantial core.
            radius = max(1, round(max(0.6 * float(thickness.max()), 0.4 * sqrt(area / pi))))
            core = (thickness > radius).astype(np.uint8)
            ncores, cores, core_stats, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
            if ncores <= 1:
                continue
            # Occlusion can split one animal into two substantial cores. Keep
            # both for temporal/stereo association, but discard tiny tail cores.
            outside_core = 1 - core
            if ncores > 2:
                areas = core_stats[1:, cv2.CC_STAT_AREA]
                keep = np.r_[False, areas >= 0.5 * areas.max()]
                outside_core = (~keep[cores]).astype(np.uint8)
            distance = cv2.distanceTransform(outside_core, cv2.DIST_L2, 5)
            result[region] |= component & (distance <= radius)
        return result

    def _analysis_scale(self) -> float:
        return max(0.1, min(1.0, float(self.config.analysis_scale)))

    @staticmethod
    def _resize_for_detection(frame_bgr: np.ndarray, scale: float) -> np.ndarray:
        if scale >= 0.999:
            return frame_bgr
        return cv2.resize(frame_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    def _select_components(self, components: list[Detection]) -> list[Detection]:
        if not components:
            return []
        components = sorted(components, key=lambda item: item.area, reverse=True)
        if self.config.component_mode == "body_center":
            return components[:1]
        if self.config.component_mode == "all":
            return components
        if self.config.component_mode == "local":
            # Keep nearby mask fragments (e.g. a tail), anchored to the body
            # so a chain of background specks cannot expand the box.
            body = components[0]
            max_gap = 0.5 * min(body.w, body.h)
            components = [piece for piece in components if self._box_gap(body, piece) <= max_gap]
        return [self._merge_components(components)]

    @staticmethod
    def _box_gap(a: Detection, b: Detection) -> float:
        dx = max(0, a.x - (b.x + b.w), b.x - (a.x + a.w))
        dy = max(0, a.y - (b.y + b.h), b.y - (a.y + a.h))
        return hypot(dx, dy)

    @staticmethod
    def _merge_components(components: list[Detection]) -> Detection:
        total_area = sum(component.area for component in components)
        min_x = min(component.x for component in components)
        min_y = min(component.y for component in components)
        max_x = max(component.x + component.w for component in components)
        max_y = max(component.y + component.h for component in components)
        weighted_cx = sum(component.cx * component.area for component in components) / total_area
        weighted_cy = sum(component.cy * component.area for component in components) / total_area
        first = components[0]
        return Detection(
            view=first.view,
            label=first.label,
            area=total_area,
            cx=weighted_cx,
            cy=weighted_cy,
            x=min_x,
            y=min_y,
            w=max_x - min_x,
            h=max_y - min_y,
        )

    @staticmethod
    def _channels(frame_bgr: np.ndarray) -> FrameChannels:
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        b, g, r = cv2.split(frame_bgr)
        return FrameChannels(
            h=hsv[:, :, 0],
            s=hsv[:, :, 1],
            v=hsv[:, :, 2],
            b=b,
            g=g,
            r=r,
        )

    def _active_masks(self, channels: FrameChannels, only_label: str | None = None) -> list[tuple[str, np.ndarray]]:
        masks = {"red": self._red_mask, "green": self._green_mask, "yellow": self._yellow_mask,
                 "saturated": self._saturated_mask}
        return [(label, masks[label](channels)) for label in self.config.labels if only_label is None or label == only_label]

    def _yellow_mask(self, channels: FrameChannels) -> np.ndarray:
        # A narrow hue band separates the yellow overlay from straw and lime-green flooring.
        tol = max(1, self.config.hue_tolerance // 4)
        foreground = cv2.min(channels.r, channels.g)
        if self._use_fast_color_mask():
            hue_ok = cv2.inRange(channels.h, max(0, 30 - int(tol)), min(179, 30 + int(tol)))
            return self._fast_color_mask(channels, hue_ok, foreground, channels.b)
        hue_ok = (channels.h >= 30 - tol) & (channels.h <= 30 + tol)
        color_ok = foreground.astype(np.int16) - channels.b >= self.config.dominance_min
        return (hue_ok & color_ok & (channels.s >= self.config.saturation_min)
                & (channels.v >= self.config.value_min)).astype(np.uint8)

    def _green_mask(self, channels: FrameChannels) -> np.ndarray:
        tol = max(1, self.config.hue_tolerance // 2)
        if self._use_fast_color_mask():
            tol = min(int(tol), 512)
            hue_ok = cv2.inRange(channels.h, max(-1, 60 - tol), min(256, 60 + tol))
            return self._fast_color_mask(channels, hue_ok, channels.g, cv2.max(channels.r, channels.b))
        hue_ok = (channels.h >= 60 - tol) & (channels.h <= 60 + tol)
        color_ok = channels.g.astype(np.int16) - np.maximum(channels.r, channels.b).astype(np.int16) >= self.config.dominance_min
        mask = hue_ok & color_ok & (channels.s >= self.config.saturation_min) & (channels.v >= self.config.value_min)
        return mask.astype(np.uint8)

    def _red_mask(self, channels: FrameChannels) -> np.ndarray:
        tol = max(1, self.config.hue_tolerance // 2)
        if self._use_fast_color_mask():
            tol = min(int(tol), 512)
            low = cv2.inRange(channels.h, 0, min(256, tol))
            high = cv2.inRange(channels.h, max(-1, 180 - tol), 255)
            hue_ok = cv2.bitwise_or(low, high)
            return self._fast_color_mask(channels, hue_ok, channels.r, cv2.max(channels.g, channels.b))
        hue_ok = (channels.h <= tol) | (channels.h >= 180 - tol)
        color_ok = channels.r.astype(np.int16) - np.maximum(channels.g, channels.b).astype(np.int16) >= self.config.dominance_min
        mask = hue_ok & color_ok & (channels.s >= self.config.saturation_min) & (channels.v >= self.config.value_min)
        return mask.astype(np.uint8)

    def _use_fast_color_mask(self) -> bool:
        config = self.config
        values = (config.hue_tolerance, config.saturation_min, config.value_min, config.dominance_min)
        return all(isinstance(value, Integral) for value in values) and config.dominance_min > 0

    def _fast_color_mask(
        self, channels: FrameChannels, hue_ok: np.ndarray, foreground: np.ndarray, background: np.ndarray,
    ) -> np.ndarray:
        config = self.config
        dominance = min(int(config.dominance_min), 256)
        saturation = max(0, min(int(config.saturation_min), 256))
        value = max(0, min(int(config.value_min), 256))
        delta = cv2.subtract(foreground, background)
        result = cv2.bitwise_and(hue_ok, cv2.compare(delta, dominance, cv2.CMP_GE))
        result = cv2.bitwise_and(result, cv2.compare(channels.s, saturation, cv2.CMP_GE))
        result = cv2.bitwise_and(result, cv2.compare(channels.v, value, cv2.CMP_GE))
        return cv2.bitwise_and(result, 1)

    def _saturated_mask(self, channels: FrameChannels) -> np.ndarray:
        return ((channels.s >= self.config.saturation_min) & (channels.v >= self.config.value_min)).astype(np.uint8)

    @staticmethod
    def _clean_mask(mask: np.ndarray) -> np.ndarray:
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    def _components(self, mask: np.ndarray, view: str, label: str, scale: float) -> list[Detection]:
        count, _labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
        detections: list[Detection] = []
        area_scale = scale * scale
        min_area = max(1, int(round(self.config.min_area * area_scale)))
        for idx in range(1, count):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            detections.append(self._component_detection(stats, centroids, idx, view, label, scale))
        return detections

    @staticmethod
    def _component_detection(stats, centroids, idx: int, view: str, label: str, scale: float) -> Detection:
        return Detection(
            view=view,
            label=label,
            area=int(round(int(stats[idx, cv2.CC_STAT_AREA]) / (scale * scale))),
            cx=float(centroids[idx][0] / scale),
            cy=float(centroids[idx][1] / scale),
            x=int(round(stats[idx, cv2.CC_STAT_LEFT] / scale)),
            y=int(round(stats[idx, cv2.CC_STAT_TOP] / scale)),
            w=int(round(stats[idx, cv2.CC_STAT_WIDTH] / scale)),
            h=int(round(stats[idx, cv2.CC_STAT_HEIGHT] / scale)),
        )


@dataclass
class _SeededState:
    seed: Detection
    last: Detection
    first: bool = True
    missed: int = 0
    lost: bool = False
    recovery_candidate: Detection | None = None
    recovery_count: int = 0
    recovery_uses_history: bool = False
    recent: deque[tuple[int, Detection]] = field(default_factory=lambda: deque(maxlen=60))
    frame_index: int = 0


class SeededCandidateTracker:
    """Associate color components with independently seeded view/label tracks.

    A missing or ambiguous association never yields a made-up detection. A
    short gap can be reacquired near the last observation. After a long gap,
    candidates must remain consistent across several frames within a fixed
    gate around the last observation before automatic reacquisition.
    """

    MAX_MISSED_FRAMES = 45
    RECOVERY_CONFIRM_FRAMES = 3

    def __init__(self, seeds: dict[tuple[str, str], Detection], *, combine_fragments: bool = True) -> None:
        self._combine_fragments = combine_fragments
        self._states: dict[tuple[str, str], _SeededState] = {}
        for key, detection in seeds.items():
            if (not isinstance(key, tuple) or len(key) != 2 or key[0] not in {"side", "up"}
                    or key[1] not in MASK_LABELS or (detection.view, detection.label) != key
                    or detection.area <= 0 or detection.w <= 0 or detection.h <= 0
                    or not isfinite(detection.cx) or not isfinite(detection.cy)):
                raise ValueError("Invalid seeded detection")
            state = _SeededState(seed=detection, last=detection)
            state.recent.append((0, detection))
            self._states[key] = state

    def update(self, view: str, candidates: list[Detection], preferred=()) -> tuple[list[Detection], dict[str, str]]:
        """Process the next sequential SIDE frame for one view.

        Candidate statuses distinguish normal tracking, missing/uncertain,
        lost, recovering, and automatically reacquired tracks. Unseeded labels
        are deliberately omitted.
        """
        if view not in {"side", "up"}:
            raise ValueError("Invalid view")
        output: list[Detection] = []
        statuses: dict[str, str] = {}
        for (track_view, label), state in self._states.items():
            if track_view != view:
                continue
            state.frame_index += 1
            if state.first:
                state.first = False
                output.append(state.seed)
                statuses[label] = "seeded"
                continue
            if state.missed >= self.MAX_MISSED_FRAMES:
                state.lost = True
            eligible = []
            for candidate in candidates:
                if candidate.view != view or candidate.label != label:
                    continue
                score = self._association_score(state, candidate)
                if score is not None:
                    eligible.append((score, candidate))
            # Keep the last detection's preceding 60-frame history frozen
            # during a gap. Use its representative size only when the final
            # detection was a fragment; the position gate stays local.
            history_reference = None
            if state.missed and len(state.recent) >= 10:
                ordered = sorted((item for _, item in state.recent), key=lambda item: item.area)
                reference = ordered[(len(ordered) - 1) * 3 // 4]
                if state.last.area < 0.3 * reference.area:
                    history_eligible = []
                    for candidate in candidates:
                        if candidate.view != view or candidate.label != label:
                            continue
                        score = self._association_score(state, candidate, reference)
                        if score is not None:
                            history_eligible.append((score, candidate))
                    regular_ids = {id(item) for _, item in eligible}
                    if eligible and any(id(item) not in regular_ids for _, item in history_eligible):
                        state.missed += 1
                        state.recovery_candidate = None
                        state.recovery_count = 0
                        state.recovery_uses_history = False
                        statuses[label] = "lost" if state.lost else "uncertain"
                        continue
                    if not eligible and history_eligible:
                        eligible = history_eligible
                        history_reference = reference
            eligible.sort(key=lambda item: item[0])
            if not eligible:
                state.missed += 1
                state.recovery_candidate = None
                state.recovery_count = 0
                state.recovery_uses_history = False
                statuses[label] = ("lost" if state.lost else
                                   "uncertain" if any(item.view == view and item.label == label for item in candidates) else "missing")
                continue
            combined = self._combined_fragments(state, eligible) if self._combine_fragments and history_reference is None else None
            if combined is None and len(eligible) > 1 and eligible[1][0] - eligible[0][0] < 0.31:
                # The camera/neighbor evidence may break a tie only between
                # candidates already allowed by this animal's own seed history.
                preferred_ids = {id(item) for item in preferred}
                supported = [item for score, item in eligible
                             if score - eligible[0][0] < 0.31 and id(item) in preferred_ids]
                if len(supported) == 1:
                    candidate = supported[0]
                else:
                    state.missed += 1
                    state.recovery_candidate = None
                    state.recovery_count = 0
                    state.recovery_uses_history = False
                    statuses[label] = "lost" if state.lost else "uncertain"
                    continue
            else:
                candidate = combined if combined is not None else eligible[0][1]
            if state.lost or history_reference is not None or state.recovery_count:
                if state.recovery_candidate is not None and self._recovery_continues(state.recovery_candidate, candidate):
                    state.recovery_count += 1
                    state.recovery_uses_history |= history_reference is not None
                else:
                    state.recovery_count = 1
                    state.recovery_uses_history = history_reference is not None
                state.recovery_candidate = candidate
                if state.recovery_count < self.RECOVERY_CONFIRM_FRAMES:
                    state.missed += 1
                    statuses[label] = "recovering"
                    continue
                statuses[label] = ("auto_reacquired_history" if state.recovery_uses_history else
                                   "auto_reacquired_fragments" if combined is not None else "auto_reacquired")
                state.lost = False
                state.recovery_candidate = None
                state.recovery_count = 0
                state.recovery_uses_history = False
            else:
                statuses[label] = (("reacquired_fragments" if state.missed else "tracked_fragments")
                                   if combined is not None else ("reacquired" if state.missed else "tracked"))
            state.last = candidate
            state.recent.append((state.frame_index, candidate))
            while state.recent and state.recent[0][0] < state.frame_index - 60:
                state.recent.popleft()
            state.missed = 0
            output.append(candidate)
        return output, statuses

    @staticmethod
    def _recovery_continues(previous: Detection, current: Detection) -> bool:
        if previous.area <= 0 or previous.w <= 0 or previous.h <= 0:
            return False
        if current.area <= 0 or current.w <= 0 or current.h <= 0:
            return False
        area_ratio = current.area / previous.area
        width_ratio = current.w / previous.w
        height_ratio = current.h / previous.h
        distance = hypot(current.cx - previous.cx, current.cy - previous.cy)
        return (0.5 <= area_ratio <= 2.0 and 0.5 <= width_ratio <= 2.0
                and 0.5 <= height_ratio <= 2.0
                and distance <= max(10.0, 0.5 * hypot(previous.w, previous.h)))

    @classmethod
    def _combined_fragments(cls, state: _SeededState, eligible: list[tuple[float, Detection]]) -> Detection | None:
        """Join two local pieces only when their union closely matches the last mask."""
        if len(eligible) != 2:
            return None
        first, second = eligible[0][1], eligible[1][1]
        previous = state.last
        if any(not 0.15 <= item.area / previous.area <= 0.85 for item in (first, second)):
            return None
        if MaskDetector._box_gap(first, second) > max(8.0, 0.12 * max(previous.w, previous.h)):
            return None
        merged = MaskDetector._merge_components([first, second])
        if not (0.75 <= merged.area / previous.area <= 1.35
                and 0.7 <= merged.w / previous.w <= 1.4
                and 0.7 <= merged.h / previous.h <= 1.4):
            return None
        left, top = max(previous.x, merged.x), max(previous.y, merged.y)
        right = min(previous.x + previous.w, merged.x + merged.w)
        bottom = min(previous.y + previous.h, merged.y + merged.h)
        intersection = max(0, right - left) * max(0, bottom - top)
        union = previous.w * previous.h + merged.w * merged.h - intersection
        if not union or intersection / union < 0.55:
            return None
        if hypot(merged.cx - previous.cx, merged.cy - previous.cy) > 0.25 * hypot(previous.w, previous.h):
            return None
        if cls._association_score(state, merged) is None:
            return None
        return merged

    @staticmethod
    def _association_score(state: _SeededState, candidate: Detection, shape_reference: Detection | None = None) -> float | None:
        previous = state.last
        shape_reference = shape_reference or previous
        seed = state.seed
        if candidate.area <= 0 or candidate.w <= 0 or candidate.h <= 0:
            return None
        if not isfinite(candidate.cx) or not isfinite(candidate.cy):
            return None
        relative_area = candidate.area / shape_reference.area
        seed_area = candidate.area / seed.area
        width_ratio = candidate.w / shape_reference.w
        height_ratio = candidate.h / shape_reference.h
        # The initial mask can be a small visible fragment and may grow as the
        # animal turns or approaches the camera. Compare both with that seed
        # and the latest observation, while rejecting extreme abrupt growth
        # that can indicate a foreground/background component merger.
        if not (relative_area >= 0.1 and 0.05 <= seed_area <= 12.0
                and (relative_area <= 4.0 or seed_area <= 4.0)
                and 0.1 <= width_ratio <= 6.0 and 0.1 <= height_ratio <= 6.0
                and width_ratio * height_ratio <= 12.0):
            return None
        distance = hypot(candidate.cx - previous.cx, candidate.cy - previous.cy)
        gate = max(20.0, 1.15 * hypot(previous.w, previous.h)) * (1.0 + min(state.missed, 5) * 0.1)
        # Permit limited motion during confirmation, while remaining near the
        # last observed location and consistent with the preceding candidate.
        if ((state.lost or state.recovery_uses_history) and state.recovery_candidate is not None
                and SeededCandidateTracker._recovery_continues(state.recovery_candidate, candidate)):
            gate *= 1.25
        if distance > gate:
            return None
        aspect_change = width_ratio / height_ratio
        return distance / gate + 0.35 * abs(log(relative_area)) + 0.15 * abs(log(aspect_change))


def draw_detection(frame: np.ndarray, detection: Detection) -> None:
    color = {
        "marmoset": (0, 220, 255),
        "green": (50, 215, 80),
        "red": (50, 60, 235),
        "yellow": (15, 220, 255),
        "saturated": (255, 165, 35),
    }.get(detection.label, (255, 165, 35))
    x2 = detection.x + detection.w
    y2 = detection.y + detection.h
    cv2.rectangle(frame, (detection.x, detection.y), (x2, y2), color, 3)
    center = (int(round(detection.cx)), int(round(detection.cy)))
    cv2.drawMarker(frame, center, color, cv2.MARKER_CROSS, 24, 3)
    cv2.circle(frame, center, 7, color, 2)
    cv2.putText(
        frame,
        f"{detection.label} {detection.area}",
        (detection.x, max(22, detection.y - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2,
        cv2.LINE_AA,
    )
