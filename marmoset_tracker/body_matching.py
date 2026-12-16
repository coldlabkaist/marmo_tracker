"""Resolve competing body masks using adjacent images and calibrated camera pairs."""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product
from math import dist, hypot, inf, log2

import numpy as np

from .calibration import body_pair_reprojection_error, cage_cameras, stereo_lenses, triangulate_pair
from .mask_detection import Detection


def _same_fragment(a, b):
    return (a.view == b.view and a.label == b.label
            and hypot(a.cx - b.cx, a.cy - b.cy) <= 0.5 * min(a.w, a.h, b.w, b.h))


def candidate_switches(previous_detections, previous_candidates, detections, candidates, support_check=None):
    """Find handoffs between separate visible patches while the other view stays put."""
    before = {(d.view, d.label): d for d in previous_detections}
    now = {(d.view, d.label): d for d in detections}
    switches = set()
    for (view, label), end in now.items():
        start = before.get((view, label))
        other = ("up" if view == "side" else "side", label)
        if start is None or other not in before or other not in now:
            continue
        other_start, other_end = before[other], now[other]
        other_shift = hypot(other_end.cx - other_start.cx, other_end.cy - other_start.cy)
        other_size = min(other_start.w, other_start.h, other_end.w, other_end.h)
        if other_shift > 0.25 * other_size:
            continue
        if any(d.return_anchor is not None and dist(d.return_anchor, (neighbor.cx, neighbor.cy))
               <= 0.20 * min(neighbor.w, neighbor.h) for d, neighbor in ((start, end), (end, start))):
            switches.add(label)
            continue
        shift = hypot(end.cx - start.cx, end.cy - start.cy)
        overlapping = (start.x < end.x + end.w and end.x < start.x + start.w
                       and start.y < end.y + end.h and end.y < start.y + start.h)
        if overlapping:
            # A disappearing lobe can move the centroid *inside* the old box.
            # Require an abrupt area change and a nearly stationary silhouette
            # in this view as well as a stationary observation in the other.
            if (support_check is not None and not (start.overlap_estimated or end.overlap_estimated)
                    and shift >= 0.25 * min(start.w, start.h, end.w, end.h)
                    and min(start.area, end.area) < 0.75 * max(start.area, end.area)
                    and other_shift <= 0.10 * other_size
                    and min(other_start.area, other_end.area) >= 0.8 * max(other_start.area, other_end.area)
                    and support_check(start, end)):
                switches.add(label)
            continue
        if shift <= (max(start.w, start.h) + max(end.w, end.h)) / 2:
            continue
        # Either the destination fragment already existed before the jump, or
        # the origin is still visible after it. A large displacement alone is
        # not evidence of a switch, including motion along a camera's axis.
        if (any(not d.overlap_estimated and _same_fragment(d, end) for d in previous_candidates)
                or any(not d.overlap_estimated and _same_fragment(d, start) for d in candidates)
                or (support_check is not None
                    and min(other_start.area, other_end.area) >= 0.6 * max(other_start.area, other_end.area)
                    and support_check(start, end))):
            switches.add(label)
    return switches


def _plausible(candidates, neighbors=()):
    groups = {}
    for d in candidates:
        groups.setdefault((d.view, d.label), []).append(d)
    # Small isolated patches should not compete with a clearly dominant body.
    for key, group in groups.items():
        minimum = 0.5 * max(d.area for d in group)
        # Keep a smaller observed fragment if the same location was a body
        # candidate in an adjacent frame. Occlusion can briefly halve its area.
        nearby = [n for g in neighbors for n in g.get(key, ())]
        groups[key] = [d for d in group if d.area >= minimum or any(_same_fragment(d, n) for n in nearby)]
    return groups


def _reprojection_cost(cameras, side, top, lenses):
    h = triangulate_pair(cameras, side, top, lenses)
    return body_pair_reprojection_error(cameras, h, side, top, lenses)


def resolve_bodies(groups, neighbors, cameras, lenses=None):
    """Return observed boxes. An unresolved view contributes no 3D evidence."""
    selected = []
    contested = set()
    for label in sorted({label for _, label in groups}):
        options = [groups.get((view, label), []) for view in ("side", "up")]
        if all(len(items) <= 1 for items in options):
            selected.extend(d for items in options for d in items)
            continue
        contested.update((items[0].view, label) for items in options if len(items) > 1)
        # Normalize temporal displacement by one common scale per view.
        # Reprojection is checked against each candidate's own visible size.
        radii = [max((0.5 * max(d.w, d.h) for d in items), default=1) for items in options]
        candidate_cost = {}
        for items, radius in zip(options, radii):
            largest = max((d.area for d in items), default=1)
            for d in items:
                supports = [g.get((d.view, label), []) for g in neighbors]
                distances = [min(hypot(d.cx - n.cx, d.cy - n.cy) for n in nearby) / radius
                             for nearby in supports if nearby]
                cost = sum(min(v, 3) for v in distances) / max(1, len(distances))
                if cameras is not None:
                    # A twofold area difference is a half-radius preference.
                    # Neighbor and stereo evidence can still favor a smaller body.
                    cost += 0.5 * log2(largest / d.area)
                candidate_cost[id(d)] = cost
        scores = {}
        for side, top in product(options[0] or [None], options[1] or [None]):
            error = (_reprojection_cost(cameras, side, top, lenses)
                     if cameras is not None and side is not None and top is not None else 0.0)
            # A triangulation landing outside either visible body is poor support.
            if error > 1:
                continue
            score = error + sum(candidate_cost[id(d)] for d in (side, top) if d is not None)
            for d in (side, top):
                if d is not None:
                    scores[id(d)] = min(scores.get(id(d), inf), score)
        for items in options:
            if len(items) <= 1:
                selected.extend(items)
                continue
            ranked = sorted((d for d in items if id(d) in scores), key=lambda d: scores[id(d)])
            # Require separation by a quarter of a body radius in the combined
            # score. Persistent ties are occlusions, not positional measurements.
            if ranked and (len(ranked) == 1 or scores[id(ranked[1])] - scores[id(ranked[0])] >= 0.25):
                selected.append(ranked[0])
    return selected, contested


@dataclass
class BodyFrame:
    side_image: np.ndarray
    top_image: np.ndarray
    candidates: list[Detection]
    selected: list[Detection]
    contested: set[tuple[str, str]]

    @property
    def hints(self):
        return [d for d in self.selected if d.overlap_estimated or (d.view, d.label) in self.contested]

    def status(self, label):
        views = {v for v, name in self.contested if name == label}
        missing = views - {d.view for d in self.selected if d.label == label}
        return ("ambiguous_" + "_".join(sorted(missing)) if missing
                else "candidate_association" if views else "")


def _local_silhouettes(bodies, regions, padding=0):
    if any(r is None for r in regions):
        return None
    bounds = (min(d.x for d in bodies) - padding, min(d.y for d in bodies) - padding,
              max(d.x + d.w for d in bodies) + padding, max(d.y + d.h for d in bodies) + padding)
    local = [r.clipped(*bounds) for r in regions]
    return local if all(r is not None for r in local) else None


def _supported_center(bodies, regions, *, minimum_iou=0.7, merged=False):
    """Transport two observed centers by the movement of their local color silhouette."""
    a, middle, b = bodies
    size = min(a.w, a.h, b.w, b.h)
    # In a merged mask the neighboring lobe must not pull the local silhouette's centroid.
    local = _local_silhouettes((a, b), regions, round(0.12 * size)) if merged else _local_silhouettes(bodies, regions)
    if local is None:
        return None
    first, current, last = local
    if min(first.iou(current), current.iou(last)) < minimum_iou:
        return None
    predictions = [(d.cx + current.cx - r.cx, d.cy + current.cy - r.cy)
                   for d, r in ((a, first), (b, last))]
    if dist(*predictions) > 0.4 * size:
        return None
    cx, cy = np.mean(predictions, axis=0)
    # Keep the historical body extent and report only visible pixels inside it.
    x = round(cx + (a.x - a.cx + b.x - b.cx) / 2)
    y = round(cy + (a.y - a.cy + b.y - b.cy) / 2)
    region = regions[1].clipped(x, y, x + round((a.w + b.w) / 2), y + round((a.h + b.h) / 2))
    if region is None or region.area < 0.5 * min(a.area, b.area):
        return None
    radius = max(1 / region.scale, 0.1 * size)
    if region.clipped(cx - radius, cy - radius, cx + radius, cy + radius) is None:
        return None
    x, y, w, h = (round(v / region.scale) for v in
                  (region.x, region.y, region.mask.shape[1], region.mask.shape[0]))
    if not (x <= cx < x + w and y <= cy < y + h):
        return None
    return Detection(middle.view, middle.label, round(region.area), cx, cy, x, y, w, h, overlap_estimated=True)


class BodyFrameWindow:
    """A bounded camera window shared by playback, seeking and batch builds."""

    def __init__(self, detector, side_reader, top_reader, syncer, exclusions, guide_version, pool=None, *, lens_correction=True,
                 lens_profiles=None):
        self.syncer = syncer
        self.pool = pool
        self.detector = detector
        self.exclusions = exclusions
        shapes = [(getattr(reader, "height", None), getattr(reader, "width", None))
                  for reader in (side_reader, top_reader)]
        self.lenses = stereo_lenses(*shapes, lens_correction, lens_profiles)
        self.cameras = (cage_cameras(detector.roi_points, lenses=self.lenses)
                        if guide_version >= 1 else None)

        def reader(view, source, polygons):
            @lru_cache(maxsize=8)
            def read(index):
                image = source.read(index, False)
                return image, detector.detect_candidates(image, view, polygons)
            return read

        self.side = reader("side", side_reader, None)
        self.top = reader("up", top_reader, exclusions)
        self.top_reader = top_reader

    def _pair_error(self, body, other):
        side, top = (body, other) if body.view == "side" else (other, body)
        return _reprojection_cost(self.cameras, side, top, self.lenses)

    def _read(self, index):
        top_index = self.syncer.side_to_up_if_available(index)
        if self.pool is not None and top_index is not None:
            future = self.pool.submit(self.top, top_index)
            side = self.side(index)
            top = future.result()
        else:
            side = self.side(index)
            top = self.top(top_index) if top_index is not None else (None, [])
        return side, top

    def same_silhouette_handoff(self, index, start, end):
        """Both center patches must already exist in the same local color silhouette."""
        if self.cameras is None or index <= 0:
            return False
        previous_top = self.syncer.side_to_up_if_available(index - 1)
        next_top = self.syncer.side_to_up_if_available(index)
        if previous_top is None or next_top != previous_top + 1:
            return False
        if start.view == "side":
            images = self.side(index - 1)[0], self.side(index)[0]
            exclusions = None
        else:
            images = self.top(previous_top)[0], self.top(next_top)[0]
            exclusions = self.exclusions
        regions = [self.detector.body_support(image, d.view, d.label, d, exclusions)
                   for image, d in zip(images, (start, end))]
        return self._same_visible_patches(start, end, regions)

    @staticmethod
    def _same_visible_patches(start, end, regions):
        if any(r is None for r in regions):
            return False
        union = (min(start.x, end.x), min(start.y, end.y),
                 max(start.x + start.w, end.x + end.w), max(start.y + start.h, end.y + end.h))
        previous, current = (r.clipped(*union) for r in regions)
        if previous is None or current is None:
            return False
        overlapping = (start.x < end.x + end.w and end.x < start.x + start.w
                       and start.y < end.y + end.h and end.y < start.y + start.h)
        if previous.iou(current) < (0.92 if overlapping else 0.7):
            return False
        if overlapping and hypot(previous.cx - current.cx, previous.cy - current.cy) > (
                0.06 * min(start.w, start.h, end.w, end.h)):
            return False
        for d in (start, end):
            radius = max(1 / previous.scale, 0.15 * min(d.w, d.h))
            for box, minimum_area in (
                ((d.x, d.y, d.x + d.w, d.y + d.h), 0.5 * d.area),
                ((d.cx - radius, d.cy - radius, d.cx + radius, d.cy + radius), 0.5 * (2 * radius)**2),
            ):
                p, q = (r.clipped(*box) for r in regions)
                if p is None or q is None or min(p.area, q.area) < minimum_area or p.iou(q) < 0.6:
                    return False
        return True

    def _recover_centers(self, index, selected, contested, neighbors, images):
        current = {(d.view, d.label): d for d in selected}
        estimates = []
        history = None
        for pos, mid in enumerate(selected):
            side = mid.view == "side"
            key = mid.view, mid.label
            opposite = ("up" if side else "side", mid.label)
            if (opposite not in current or opposite in contested
                    or any(len(g.get(k, ())) != 1 for g in neighbors for k in (key, opposite))):
                continue
            a, b = (g[key][0] for g in neighbors)
            size = min(a.w, a.h, b.w, b.h)
            if (hypot(a.cx - b.cx, a.cy - b.cy) > 0.25 * size
                    or min(hypot(mid.cx - d.cx, mid.cy - d.cy) for d in (a, b)) < 0.4 * size):
                continue
            other = current[opposite]
            oa, ob = (g[opposite][0] for g in neighbors)
            if any(hypot(d.cx - other.cx, d.cy - other.cy) > 0.25 * min(d.w, d.h, other.w, other.h)
                   or min(d.area, other.area) < 0.6 * max(d.area, other.area) for d in (oa, ob)):
                continue
            # Two successive A-B-A reversals must not just trade places on playback.
            # Confirm which fragment the trajectory approached before the reversal.
            if history is None:
                (_, ds), (_, dt) = self._read(index - 2)
                history = _plausible(ds + dt)
            older = history.get(key, ())
            if len(older) != 1 or not _same_fragment(older[0], a):
                continue
            if max(self._pair_error(a, oa), self._pair_error(b, ob)) > 1:
                continue
            bodies = (a, mid, b)
            regions = [self.detector.body_support(img[0 if side else 1], mid.view, mid.label,
                                                  body, None if side else self.exclusions)
                       for img, body in zip(images, bodies)]
            estimate = _supported_center(bodies, regions)
            if estimate is not None and self._pair_error(estimate, other) <= 1:
                selected[pos] = estimate
                estimates.append(estimate)
        return estimates

    def _merged_body(self, mid, other, neighbors, images):
        """Check that two separate patches on both sides of a merge identify the same lobe."""
        anchors = []
        key, opposite = (mid.view, mid.label), (other.view, other.label)
        for group in neighbors:
            parts, others = group.get(key, ()), group.get(opposite, ())
            if len(parts) != 2 or len(others) != 1:
                return None
            o = others[0]
            if (hypot(o.cx - other.cx, o.cy - other.cy) > 0.15 * min(o.w, o.h, other.w, other.h)
                    or min(o.area, other.area) < 0.75 * max(o.area, other.area)
                    or any(not (mid.x <= d.cx < mid.x + mid.w and mid.y <= d.cy < mid.y + mid.h) for d in parts)
                    or mid.area < 1.5 * max(d.area for d in parts)):
                return None
            ranked = sorted(((self._pair_error(d, o), d) for d in parts), key=lambda item: item[0])
            if ranked[0][0] > 1 or ranked[1][0] - ranked[0][0] < 0.25:
                return None
            anchors.append(ranked[0][1])
        a, b = anchors
        size = min(a.w, a.h, b.w, b.h)
        if (hypot(a.cx - b.cx, a.cy - b.cy) > 0.20 * size or min(a.area, b.area) < 0.75 * max(a.area, b.area)
                or min(hypot(d.cx - mid.cx, d.cy - mid.cy) for d in anchors) < 0.20 * size):
            return None
        side = mid.view == "side"
        bodies = a, mid, b
        regions = [self.detector.body_support(img[0 if side else 1], mid.view, mid.label, d,
                                              None if side else self.exclusions) for img, d in zip(images, bodies)]
        estimate = _supported_center(bodies, regions, minimum_iou=0.85, merged=True)
        return estimate if estimate is not None and self._pair_error(estimate, other) <= 1 else None

    def _recover_fragmented_bodies(self, index, start, stop, selected, contested, top_index, neighbors, images):
        """Bracket a brief run of truncated cores with two intact observed bodies."""
        observed = {(d.view, d.label): d for d in selected}
        estimates = []
        nearby = {index - 1: neighbors[0], index + 1: neighbors[1]}
        rejected = set()

        def find_anchor(direction, mid, other):
            key, opposite = (mid.view, mid.label), (other.view, other.label)
            for offset in range(1, 4):
                j = index + direction * offset
                if not start <= j < stop or self.syncer.side_to_up_if_available(j) != top_index + direction * offset:
                    break
                if j not in nearby:
                    (_, ds), (_, dt) = self._read(j)
                    nearby[j] = _plausible(ds + dt)
                group = nearby[j]
                if len(group.get(key, ())) != 1 or len(group.get(opposite, ())) != 1:
                    break
                d, o = group[key][0], group[opposite][0]
                if (hypot(o.cx - other.cx, o.cy - other.cy) > 0.15 * min(o.w, o.h, other.w, other.h)
                        or min(o.area, other.area) < 0.75 * max(o.area, other.area)):
                    break
                if mid.area <= 0.75 * d.area:
                    if (hypot(d.cx - mid.cx, d.cy - mid.cy) >= 0.20 * min(d.w, d.h)
                            and self._pair_error(d, o) <= 1):
                        return j, d
                    break
                if not _same_fragment(mid, d):
                    break
            return None

        for pos, mid in enumerate(selected):
            key = mid.view, mid.label
            opposite = ("up" if mid.view == "side" else "side", mid.label)
            other = observed.get(opposite)
            if mid.overlap_estimated or other is None or other.overlap_estimated or (
                    key in contested or opposite in contested):
                continue
            if all(len(g.get(key, ())) == 2 for g in neighbors):
                estimate = self._merged_body(mid, other, neighbors, images)
                if estimate is not None:
                    selected[pos] = estimate
                    estimates.append(estimate)
                continue
            before = find_anchor(-1, mid, other)
            if before is None:
                continue
            after = find_anchor(1, mid, other)
            if after is None:
                continue
            (left, a), (right, b) = before, after
            size = min(a.w, a.h, b.w, b.h)
            consistent = (hypot(a.cx - b.cx, a.cy - b.cy) <= 0.20 * size
                          and min(a.area, b.area) >= 0.75 * max(a.area, b.area))
            # A single abruptly truncated observation may be demonstrably
            # off-body even when its two reference centers disagree.
            if not consistent and (right - left != 2 or mid.area > 0.45 * max(a.area, b.area)):
                continue
            view_index = 0 if mid.view == "side" else 1
            exclusions = None if view_index == 0 else self.exclusions
            bodies = (a, mid, b)
            regions = [self.detector.body_support(self._read(j)[view_index][0], mid.view, mid.label, d, exclusions)
                       for j, d in zip((left, index, right), bodies)]
            if not consistent:
                local = _local_silhouettes(bodies, regions)
                if local is None:
                    continue
                first, current, last = local
                if any(r.iou(current) < 0.70 or hypot(r.cx - current.cx, r.cy - current.cy) > 0.08 * size
                       for r in (first, last)):
                    continue
                predictions = [(d.cx + current.cx - r.cx, d.cy + current.cy - r.cy)
                               for d, r in ((a, first), (b, last))]
                if (dist(*predictions) > 0.32 * size
                        and all(dist(p, (mid.cx, mid.cy)) > 0.30 * size for p in predictions)):
                    rejected.add(key)
                continue
            estimate = _supported_center(bodies, regions, minimum_iou=0.85)
            if estimate is not None and self._pair_error(estimate, other) <= 1:
                selected[pos] = estimate
                estimates.append(estimate)
        if rejected:
            selected[:] = [d for d in selected if (d.view, d.label) not in rejected]
            contested.update(rejected)
        return estimates

    def _check_isolated_fragments(self, selected, contested, neighbors, images, candidates):
        """Require two agreeing anchors, then inspect the pixels inside their body footprint."""
        observed = {(d.view, d.label): d for d in selected}
        for pos, mid in enumerate(selected):
            key = mid.view, mid.label
            opposite = ("up" if mid.view == "side" else "side", mid.label)
            other = observed.get(opposite)
            if (mid.overlap_estimated or other is None or other.overlap_estimated
                    or key in contested or opposite in contested
                    or any(len(g.get(k, ())) != 1 for g in neighbors for k in (key, opposite))):
                continue
            a, b = (g[key][0] for g in neighbors)
            size = min(a.w, a.h, b.w, b.h)
            shift = min(hypot(mid.cx - d.cx, mid.cy - d.cy) for d in (a, b))
            if (shift < 0.25 * size or hypot(a.cx - b.cx, a.cy - b.cy) > 0.15 * size
                    or min(a.area, b.area) < 0.85 * max(a.area, b.area)):
                continue
            remote = shift >= size
            if not remote and not (mid.area < 0.60 * min(a.area, b.area) or mid.area > 1.60 * max(a.area, b.area)):
                continue
            others = [g[opposite][0] for g in neighbors]
            if any(hypot(o.cx - other.cx, o.cy - other.cy) > 0.12 * min(o.w, o.h, other.w, other.h)
                   or min(o.area, other.area) < 0.8 * max(o.area, other.area) for o in others):
                continue
            if any(self._pair_error(d, o) > 1 for d, o in zip((a, b), others)):
                continue
            side = mid.view == "side"
            frames = [pair[0 if side else 1] for pair in images]
            exclusions = None if side else self.exclusions
            bodies = (a, mid, b)
            regions = [self.detector.body_support(frame, mid.view, mid.label, d, exclusions)
                       for frame, d in zip(frames, bodies)]
            local = _local_silhouettes((a, b), regions, round(0.12 * size))
            if local is None:
                continue
            first, current, last = local
            if (min(first.area, current.area, last.area) < 0.6 * min(a.area, b.area)
                    or any(hypot(r.cx - current.cx, r.cy - current.cy) > min(0.06 * size, 0.15 * shift)
                           for r in (first, last))):
                continue
            if remote:
                # The original lobe remains visible. A second lobe is visible in the
                # middle image and covered by another animal immediately before or after.
                radius = 0.2 * min(mid.w, mid.h)
                patch = regions[1].clipped(mid.cx-radius, mid.cy-radius, mid.cx+radius, mid.cy+radius)
                if (min(first.iou(current), last.iou(current)) < 0.90 or patch is None
                        or patch.area < 0.75 * (2 * radius)**2
                        or not any(self.detector.another_body_covers(f, mid, radius, exclusions, group)
                                   for f, group in zip((frames[0], frames[2]), neighbors))):
                    continue
                annotated = replace(mid, return_anchor=((a.cx+b.cx)/2, (a.cy+b.cy)/2))
                # Replace the raw candidate as well so seeded association keeps
                # the evidence only if it independently selects this same patch.
                candidates[candidates.index(mid)] = annotated
                selected[pos] = annotated
            else:
                # The extracted core changed size while the observed local mask
                # stayed in place. Both anchors must still predict the same center.
                # Preserve an existing handoff when pixels support both positions.
                if any(self._same_visible_patches(d, mid, (r, regions[1]))
                       for d, r in ((a, regions[0]), (b, regions[2]))):
                    continue
                estimate = _supported_center(bodies, regions, minimum_iou=0.78, merged=True)
                if estimate is not None and self._pair_error(estimate, other) <= 1:
                    selected[pos] = estimate
                    candidates.append(estimate)

    def frame(self, index, start, stop):
        (side_image, side), (top_image, top) = self._read(index)
        candidates = side + top
        groups = _plausible(candidates)
        neighbors = []
        top_index = self.syncer.side_to_up_if_available(index)
        recover = (self.cameras is not None and top_index is not None and start <= index - 2 and index + 1 < stop
                   and any(("up", d.label) in groups for d in side)
                   and all(self.syncer.side_to_up_if_available(index + offset) == top_index + offset
                           for offset in (-2, -1, 1)))
        adjacent_images = []
        has_alternatives = len(candidates) > len(groups)
        if has_alternatives or recover:
            for other in (index - 1, index + 1):
                if start <= other < stop:
                    (si, ds), (ti, dt) = self._read(other)
                    adjacent_images.append((si, ti))
                    # Repeated, skipped or reversed TOP frames are not immediate
                    # neighbors in that camera's timeline.
                    if top_index is None or self.syncer.side_to_up_if_available(other) != top_index + other - index:
                        dt = []
                    neighbors.append(_plausible(ds + dt))
            if self.cameras is not None and has_alternatives:
                groups = _plausible(candidates, neighbors)
        selected, contested = resolve_bodies(groups, neighbors, self.cameras, self.lenses)
        if recover:
            images = (adjacent_images[0], (side_image, top_image), adjacent_images[1])
            candidates += self._recover_centers(index, selected, contested, neighbors, images)
            candidates += self._recover_fragmented_bodies(index, start, stop, selected, contested,
                                                          top_index, neighbors, images)
            self._check_isolated_fragments(selected, contested, neighbors, images, candidates)
        if top_image is None:
            # The existing viewer uses a clamped image for dimensions only.
            top_image = self.top_reader.read(self.syncer.side_to_up(index), False)
        return BodyFrame(side_image, top_image, candidates, selected, contested)
