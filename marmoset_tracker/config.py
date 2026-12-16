from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path


APP_ROOT = Path(__file__).resolve().parents[1]
SETTINGS_DIR = APP_ROOT / "settings"
PROJECT_ROOT = APP_ROOT.parent

FPS = 15
SIDE_FRAMES = 4506
UP_FRAMES = 4515
COMMON_FRAMES = SIDE_FRAMES
MASK_LABELS = ("red", "green", "yellow")
MASK_PRESETS = ("red + green + yellow", "red + green", "red + yellow", "green + yellow", *MASK_LABELS)
MASK_OFF = "off"
MARKERLESS = "markerless"


VIDEO_SOURCES = {
    "labeled": {
        "side": PROJECT_ROOT / "260617_side_labeling.mp4",
        "up": PROJECT_ROOT / "260617_up_labeling.mp4",
    },
    "raw": {
        "side": PROJECT_ROOT / "raw_vid" / "SIDE.mp4",
        "up": PROJECT_ROOT / "raw_vid" / "UP.mp4",
    },
}


@dataclass
class SyncConfig:
    method: str = "frame_map"
    fps: int = FPS
    side_frames: int = SIDE_FRAMES
    up_frames: int = UP_FRAMES
    common_frames: int = COMMON_FRAMES
    up_offset: int = 0
    anchors: list[dict[str, int]] = field(default_factory=list)

    @property
    def up_tail_trim(self) -> tuple[int, int] | None:
        extra = self.up_frames - self.side_frames
        if extra <= 0:
            return None
        return self.side_frames, self.up_frames - 1

    @property
    def dropped_up_frames(self) -> list[int]:
        tail = self.up_tail_trim
        if tail is None:
            return []
        start, end = tail
        return list(range(start, end + 1))

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class MaskConfig:
    preset: str = MASK_PRESETS[0]
    component_mode: str = "body_center"
    analysis_scale: float = 0.5
    hue_tolerance: int = 24
    saturation_min: int = 80
    value_min: int = 45
    dominance_min: int = 55
    min_area: int = 250

    @property
    def labels(self) -> tuple[str, ...]:
        if self.preset == MASK_OFF:
            return ()
        if self.preset == MARKERLESS:
            return ("marmoset",)
        return tuple(self.preset.split(" + ")) if self.preset in MASK_PRESETS else ("saturated",)

    def to_dict(self) -> dict:
        return asdict(self)
