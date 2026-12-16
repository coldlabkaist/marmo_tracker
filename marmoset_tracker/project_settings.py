from __future__ import annotations

from dataclasses import asdict, dataclass, field
from hashlib import sha1
import json
from math import isfinite
from pathlib import Path
import time

from .calibration import ROI_KEYS, migrate_landmarks_to_rois, normalize_roi_config, uses_top_planes
from .config import MASK_LABELS, SETTINGS_DIR


CONFIG_PATH = SETTINGS_DIR / "marmoset_project_config.json"
DEFAULT_CAGE_SIZE_MM = {"x": 816.0, "y": 700.0, "z": 1736.0}
DEFAULT_SIDE_Z_REFERENCE = "centroid"
DEFAULT_TOP_AXIS_MODE = "swap_xy"
DEFAULT_INTERPOLATION_ENABLED = True
DEFAULT_INTERPOLATION_METHOD = "linear"
DEFAULT_ROI_POINTS = {key: [] for key in ROI_KEYS}
CURRENT_GUIDE_MODEL_VERSION = 1


@dataclass
class VideoPairSettings:
    key: str
    source_name: str
    side_path: str
    up_path: str = ""
    cage_size_mm: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_CAGE_SIZE_MM))
    sync_anchors: list[dict[str, int]] = field(default_factory=list)
    up_offset: int = 0
    roi_points: dict[str, list[dict[str, float]]] = field(default_factory=lambda: {key: [] for key in DEFAULT_ROI_POINTS})
    top_green_exclusions: list[list[dict[str, float]]] = field(default_factory=list)
    subject_seeds: dict = field(default_factory=dict)
    subject_seeds_invalid: bool = False
    side_z_reference: str = DEFAULT_SIDE_Z_REFERENCE
    top_axis_mode: str = DEFAULT_TOP_AXIS_MODE
    interpolation_enabled: bool = DEFAULT_INTERPOLATION_ENABLED
    interpolation_method: str = DEFAULT_INTERPOLATION_METHOD
    guide_model_version: int = CURRENT_GUIDE_MODEL_VERSION
    updated_at: float = field(default_factory=time.time)
    lens_correction: bool = True
    lens_profiles: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict) -> "VideoPairSettings":
        profiles = data.get("lens_profiles", {})
        lens_enabled = bool(data.get("lens_correction", True))
        if not _valid_lens_profiles(profiles):
            # A damaged manual calibration must not silently select the 807 preset.
            profiles, lens_enabled = {}, False
        raw_seeds = data.get("subject_seeds", {})
        seeds = _normalize_subject_seeds(raw_seeds)
        seeds_invalid = bool(data.get("subject_seeds_invalid", False)) or (raw_seeds != {} and not seeds)
        cage = dict(DEFAULT_CAGE_SIZE_MM)
        cage.update({k: float(v) for k, v in data.get("cage_size_mm", {}).items() if k in cage})
        roi_points = normalize_roi_config(data.get("roi_points", {}))
        if not any(roi_points.values()):
            roi_points = migrate_landmarks_to_rois(data.get("calibration_points", {}))
        side_z_reference = str(data.get("side_z_reference", DEFAULT_SIDE_Z_REFERENCE))
        if side_z_reference not in {"bbox_bottom", "centroid"}:
            side_z_reference = DEFAULT_SIDE_Z_REFERENCE
        top_axis_mode = str(data.get("top_axis_mode", DEFAULT_TOP_AXIS_MODE))
        if top_axis_mode not in {"standard", "swap_xy"}:
            top_axis_mode = DEFAULT_TOP_AXIS_MODE
        interpolation_method = str(data.get("interpolation_method", DEFAULT_INTERPOLATION_METHOD))
        if interpolation_method not in {"linear", "nearest", "previous"}:
            interpolation_method = DEFAULT_INTERPOLATION_METHOD
        return cls(
            key=str(data.get("key", "")),
            source_name=str(data.get("source_name", "")),
            side_path=str(data.get("side_path", "")),
            up_path=str(data.get("up_path", "")),
            cage_size_mm=cage,
            sync_anchors=_normalize_sync_anchors(data.get("sync_anchors", [])),
            up_offset=int(data.get("up_offset", 0)),
            roi_points=roi_points,
            top_green_exclusions=_normalize_exclusions(data.get("top_green_exclusions", [])),
            subject_seeds=seeds,
            subject_seeds_invalid=seeds_invalid,
            side_z_reference=side_z_reference,
            top_axis_mode=top_axis_mode,
            interpolation_enabled=bool(data.get("interpolation_enabled", DEFAULT_INTERPOLATION_ENABLED)),
            interpolation_method=interpolation_method,
            guide_model_version=int(data.get("guide_model_version", 0)),
            lens_correction=lens_enabled,
            lens_profiles=profiles,
            updated_at=float(data.get("updated_at", time.time())),
        )

    def to_dict(self) -> dict:
        data = asdict(self)
        if not self.lens_profiles:
            data.pop("lens_profiles")
        # Keep historical single-plane settings snapshots comparable.
        if self.lens_correction and not uses_top_planes(self.roi_points):
            data.pop("lens_correction")
        for key in ("up_floor", "up_ceiling"):
            if not data["roi_points"].get(key):
                data["roi_points"].pop(key, None)
        return data


def _valid_lens_profiles(profiles) -> bool:
    if not isinstance(profiles, dict) or not set(profiles).issubset({"side", "up"}):
        return False
    try:
        for profile in profiles.values():
            w, h = profile["width"], profile["height"]
            if not (isinstance(w, int) and isinstance(h, int) and min(w, h) > 1):
                return False
            if not abs(profile["k"]) * ((w-1)**2 + (h-1)**2) / 4e6 < .65:
                return False
            if not all(isfinite(profile[key]) for key in ("before_px", "after_px")):
                return False
            for lines in (profile["strokes"], profile.get("refined_strokes", [])):
                if not all(len(line) == 65 and all(0 <= x <= w and 0 <= y <= h for x, y in line)
                           for line in lines):
                    return False
            if not profile["strokes"] or len(profile.get("refined_strokes", [])) > len(profile["strokes"]):
                return False
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    return True


def _normalize_subject_seeds(value) -> dict:
    """Validate paired SIDE/TOP clicks at SIDE frame 0 without guessing."""
    if not isinstance(value, dict) or not value:
        return {}
    top_frame = value.get("top_frame")
    if isinstance(top_frame, bool) or not isinstance(top_frame, int) or top_frame < 0:
        return {}
    views = {}
    for view in ("side", "up"):
        points = value.get(view)
        if not isinstance(points, dict) or not points or not set(points).issubset(MASK_LABELS):
            return {}
        normalized = {}
        for label, point in points.items():
            if not isinstance(point, dict):
                return {}
            try:
                raw_x, raw_y = point["x"], point["y"]
                if isinstance(raw_x, bool) or isinstance(raw_y, bool):
                    return {}
                x, y = float(raw_x), float(raw_y)
            except (KeyError, TypeError, ValueError, OverflowError):
                return {}
            if not isfinite(x) or not isfinite(y) or x < 0 or y < 0:
                return {}
            normalized[label] = {"x": x, "y": y}
        views[view] = normalized
    if set(views["side"]) != set(views["up"]):
        return {}
    return {"side": views["side"], "up": views["up"], "top_frame": top_frame}


def _normalize_exclusions(value) -> list[list[dict[str, float]]]:
    if not isinstance(value, list):
        return []
    polygons = []
    for polygon in value:
        if not isinstance(polygon, list):
            continue
        points = []
        try:
            for point in polygon:
                x, y = float(point["x"]), float(point["y"])
                if not isfinite(x) or not isfinite(y):
                    raise ValueError("Invalid exclusion point")
                points.append({"x": x, "y": y})
        except (KeyError, TypeError, ValueError):
            continue
        if len(points) >= 3:
            polygons.append(points)
    return polygons


class ProjectSettingsStore:
    def __init__(self, path: Path = CONFIG_PATH) -> None:
        self.path = Path(path)
        self.recent_key: str | None = None
        self.pairs: dict[str, VideoPairSettings] = {}
        self.load()

    def load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return
        self.recent_key = data.get("recent_key")
        self.pairs = {}
        for key, item in data.get("pairs", {}).items():
            setting = VideoPairSettings.from_dict(item)
            setting.key = key
            self.pairs[key] = setting

    def save(self) -> None:
        payload = {
            "recent_key": self.recent_key,
            "pairs": {key: setting.to_dict() for key, setting in self.pairs.items()},
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def get_pair(self, source_name: str, side_path: Path, up_path: Path) -> VideoPairSettings:
        key = video_pair_key(side_path, up_path)
        if key not in self.pairs:
            migrated = self._find_side_only_setting(source_name, side_path, exclude_key=key)
            if migrated is None:
                self.pairs[key] = VideoPairSettings(
                    key=key,
                    source_name=source_name,
                    side_path=str(Path(side_path)),
                    up_path=str(Path(up_path)),
                )
            else:
                self.pairs[key] = VideoPairSettings(
                    key=key,
                    source_name=source_name,
                    side_path=str(Path(side_path)),
                    up_path=str(Path(up_path)),
                    cage_size_mm=dict(migrated.cage_size_mm),
                    sync_anchors=list(migrated.sync_anchors),
                    up_offset=int(migrated.up_offset),
                    roi_points={roi_key: list(points) for roi_key, points in migrated.roi_points.items()},
                    side_z_reference=migrated.side_z_reference,
                    top_axis_mode=migrated.top_axis_mode,
                    interpolation_enabled=migrated.interpolation_enabled,
                    interpolation_method=migrated.interpolation_method,
                    guide_model_version=migrated.guide_model_version,
                    lens_correction=migrated.lens_correction,
                )
        setting = self.pairs[key]
        if not setting.roi_points.get("up") and not uses_top_planes(setting.roi_points):
            migrated = self._find_side_only_setting(source_name, side_path, exclude_key=key)
            if migrated is not None:
                setting.cage_size_mm = dict(migrated.cage_size_mm)
                setting.roi_points["side_front"] = list(migrated.roi_points.get("side_front", []))
                setting.roi_points["side_back"] = list(migrated.roi_points.get("side_back", []))
                setting.side_z_reference = migrated.side_z_reference
                setting.top_axis_mode = migrated.top_axis_mode
                setting.interpolation_enabled = migrated.interpolation_enabled
                setting.interpolation_method = migrated.interpolation_method
                setting.guide_model_version = migrated.guide_model_version
        setting.source_name = source_name
        setting.side_path = str(Path(side_path))
        setting.up_path = str(Path(up_path))
        setting.updated_at = time.time()
        self.recent_key = key
        self.save()
        return setting

    def _find_side_only_setting(self, source_name: str, side_path: Path, exclude_key: str | None = None) -> VideoPairSettings | None:
        normalized_side = str(Path(side_path))
        if self.recent_key and self.recent_key != exclude_key:
            recent = self.pairs.get(self.recent_key)
            if recent is not None and not recent.up_path and recent.source_name == source_name and recent.side_path == normalized_side:
                return recent
        candidates = [
            setting
            for key, setting in self.pairs.items()
            if key != exclude_key
            and not setting.up_path
            and setting.source_name == source_name
            and setting.side_path == normalized_side
        ]
        if candidates:
            return max(candidates, key=lambda setting: setting.updated_at)
        legacy_key = video_key(side_path)
        if legacy_key == exclude_key:
            return None
        legacy = self.pairs.get(legacy_key)
        return legacy if legacy is not None and not legacy.up_path else None

    def update_pair(self, setting: VideoPairSettings) -> None:
        setting.updated_at = time.time()
        self.pairs[setting.key] = setting
        self.recent_key = setting.key
        self.save()


def video_pair_key(side_path: Path, up_path: Path) -> str:
    raw = f"{_video_file_id(side_path)}|{_video_file_id(up_path)}"
    return sha1(raw.encode("utf-8")).hexdigest()[:16]


def video_key(side_path: Path) -> str:
    raw = _video_file_id(side_path)
    return sha1(raw.encode("utf-8")).hexdigest()[:16]


def _video_file_id(path: Path) -> str:
    path = Path(path)
    try:
        stat = path.stat()
        return f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
    except FileNotFoundError:
        return str(path.resolve())


def _normalize_sync_anchors(raw_anchors: object) -> list[dict[str, int]]:
    if not isinstance(raw_anchors, list):
        return []
    normalized = []
    for item in raw_anchors:
        if not isinstance(item, dict):
            continue
        try:
            normalized.append({"side_frame": int(item["side_frame"]), "up_frame": int(item["up_frame"])})
        except (KeyError, TypeError, ValueError):
            continue
    normalized.sort(key=lambda item: item["side_frame"])
    return normalized
