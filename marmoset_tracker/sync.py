from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from .config import SyncConfig


@dataclass(frozen=True)
class SyncAnchor:
    side_frame: int
    up_frame: int


class TailTrimSynchronizer:
    def __init__(self, config: SyncConfig | None = None) -> None:
        self.config = config or SyncConfig()
        self.anchors = self._load_anchors()

    def side_to_up(self, side_frame: int) -> int:
        up_frame = self._base_side_to_up(int(side_frame)) + int(self.config.up_offset)
        return max(0, min(up_frame, max(0, self.config.up_frames - 1)))

    def side_to_up_if_available(self, side_frame: int) -> int | None:
        """Return the mapped TOP frame only when both recordings contain it.

        Unlike ``side_to_up``, this does not clamp missing leading or trailing
        frames onto the first or last TOP image. Repeated in-range indices from
        anchor interpolation are valid and remain unchanged.
        """
        side_frame = int(side_frame)
        if side_frame < 0 or side_frame >= int(self.config.side_frames):
            return None
        up_frame = self._base_side_to_up(side_frame) + int(self.config.up_offset)
        if up_frame < 0 or up_frame >= int(self.config.up_frames):
            return None
        return up_frame

    def _base_side_to_up(self, side_frame: int) -> int:
        if not self.anchors:
            return side_frame
        if len(self.anchors) == 1:
            anchor = self.anchors[0]
            return side_frame + anchor.up_frame - anchor.side_frame
        if side_frame <= self.anchors[0].side_frame:
            anchor = self.anchors[0]
            return side_frame + anchor.up_frame - anchor.side_frame
        if side_frame >= self.anchors[-1].side_frame:
            anchor = self.anchors[-1]
            return side_frame + anchor.up_frame - anchor.side_frame
        for left, right in zip(self.anchors, self.anchors[1:]):
            if left.side_frame <= side_frame <= right.side_frame:
                span = max(1, right.side_frame - left.side_frame)
                ratio = (side_frame - left.side_frame) / span
                return int(round(left.up_frame + ratio * (right.up_frame - left.up_frame)))
        return side_frame

    def _load_anchors(self) -> list[SyncAnchor]:
        deduped: dict[int, int] = {}
        for item in self.config.anchors:
            try:
                side_frame = int(item["side_frame"])
                up_frame = int(item["up_frame"])
            except (KeyError, TypeError, ValueError):
                continue
            deduped[side_frame] = up_frame
        return [SyncAnchor(side, up) for side, up in sorted(deduped.items())]

    def iter_common_pairs(self):
        for side_frame in range(max(0, int(self.config.common_frames))):
            yield side_frame, self.side_to_up(side_frame)

    def export_csv(self, path: Path) -> None:
        with Path(path).open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["side_frame", "up_frame", "method", "up_offset", "anchor_count"])
            for side_frame, up_frame in self.iter_common_pairs():
                writer.writerow([side_frame, up_frame, self.config.method, self.config.up_offset, len(self.anchors)])
