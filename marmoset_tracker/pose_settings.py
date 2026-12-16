from __future__ import annotations

from dataclasses import asdict, dataclass, field
from hashlib import sha1
import json
from pathlib import Path
import time

from .calibration import normalize_roi_points
from .config import PROJECT_ROOT, SETTINGS_DIR


CONFIG_PATH = SETTINGS_DIR / "marmoset_pose_config.json"


@dataclass
class PoseVideoSettings:
    key: str
    dataset_path: str
    video_path: str = ""
    roi_points: list[dict[str, float]] = field(default_factory=list)
    updated_at: float = field(default_factory=time.time)
    subject_id: str = ""
    condition: str | None = None

    @classmethod
    def from_dict(cls, data: dict) -> "PoseVideoSettings":
        return cls(
            key=str(data.get("key", "")),
            dataset_path=str(data.get("dataset_path", "")),
            video_path=str(data.get("video_path", "")),
            roi_points=normalize_roi_points(data.get("roi_points", [])),
            updated_at=float(data.get("updated_at", time.time())),
            subject_id=str(data.get("subject_id") or ""),
            condition=str(data["condition"]) if data.get("condition") is not None else None,
        )

    def to_dict(self) -> dict:
        return asdict(self)


class PoseSettingsStore:
    def __init__(self, path: Path = CONFIG_PATH) -> None:
        self.path = Path(path)
        self.cache_dir = (PROJECT_ROOT if self.path == CONFIG_PATH else self.path.parent) / ".marmoset_cache" / "pose"
        self.global_settings = {
            "confidence": 0.5,
            "centroid": "Body_C",
            "interpolate": True,
            "overlay": True,
        }
        self.recent_key: str | None = None
        self.videos: dict[str, PoseVideoSettings] = {}
        self.load()

    def load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return
        if isinstance(data.get("global_settings"), dict):
            self.global_settings.update(data["global_settings"])
        self.recent_key = data.get("recent_key")
        self.videos = {}
        for key, item in data.get("videos", {}).items():
            setting = PoseVideoSettings.from_dict(item)
            setting.key = key
            self.videos[key] = setting

    def save(self) -> None:
        payload = {
            "global_settings": self.global_settings,
            "recent_key": self.recent_key,
            "videos": {key: setting.to_dict() for key, setting in self.videos.items()},
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def update_global(self, confidence: float, centroid: str, interpolate: bool, overlay: bool) -> None:
        self.global_settings.update(
            {
                "confidence": float(confidence),
                "centroid": str(centroid),
                "interpolate": bool(interpolate),
                "overlay": bool(overlay),
            }
        )
        self.save()

    def saved_video_path(self, dataset_path: Path) -> Path | None:
        saved = self._find_dataset_setting(dataset_path, None)
        return Path(saved.video_path) if saved and saved.video_path else None

    def get_video(self, dataset_path: Path, video_path: Path | None) -> PoseVideoSettings:
        key = pose_video_key(dataset_path, video_path)
        if key in self.videos:
            return self.videos[key]
        # Opening a CSV must not create a newer match or overwrite saved settings.
        setting = PoseVideoSettings(
            key=key,
            dataset_path=str(dataset_path),
            video_path=str(video_path) if video_path else "",
        )
        migrated = self._find_dataset_setting(dataset_path, video_path)
        if migrated:
            if video_path and migrated.video_path:
                setting.roi_points = list(migrated.roi_points)
            setting.subject_id = migrated.subject_id
            setting.condition = migrated.condition
        return setting

    def update_video(self, setting: PoseVideoSettings) -> None:
        setting.updated_at = time.time()
        setting.roi_points = normalize_roi_points(setting.roi_points)
        self.videos[setting.key] = setting
        self.recent_key = setting.key
        self.save()

    def _find_dataset_setting(
        self,
        dataset_path: Path,
        video_path: Path | None,
    ) -> PoseVideoSettings | None:
        candidates = [
            setting
            for setting in self.videos.values()
            if Path(setting.dataset_path) == dataset_path
            and (not video_path or not setting.video_path or Path(setting.video_path) == video_path)
        ]
        if not candidates:
            return None
        # Legacy CSV-only entries may be newer than the last actual video selection.
        return max(candidates, key=lambda s: (bool(s.video_path), s.updated_at))


def pose_video_key(dataset_path: Path, video_path: Path | None) -> str:
    raw = f"{_file_id(dataset_path)}|{_file_id(video_path) if video_path is not None else ''}"
    return sha1(raw.encode("utf-8")).hexdigest()[:16]


def _file_id(path: Path | None) -> str:
    if path is None:
        return ""
    path = Path(path)
    try:
        stat = path.stat()
        return f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
    except FileNotFoundError:
        return str(path.resolve())
