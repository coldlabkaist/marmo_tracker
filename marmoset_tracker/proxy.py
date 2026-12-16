from __future__ import annotations

from pathlib import Path

import cv2

from .config import PROJECT_ROOT


PROXY_DIR = PROJECT_ROOT / ".marmoset_cache" / "proxies"


def proxy_path(source_path: Path) -> Path:
    source_path = Path(source_path)
    stat = source_path.stat()
    stamp = f"{stat.st_size}_{stat.st_mtime_ns}"
    return PROXY_DIR / f"{source_path.stem}_{stamp}_intra.mp4"


def existing_proxy_path(source_path: Path) -> Path | None:
    path = proxy_path(source_path)
    if path.exists() and is_readable_video(path):
        return path
    if path.exists():
        path.unlink(missing_ok=True)
    return None


def read_path_for(source_path: Path) -> Path:
    return existing_proxy_path(source_path) or Path(source_path)


def temp_proxy_path(output_path: Path) -> Path:
    return output_path.with_name(f"{output_path.stem}.building{output_path.suffix}")


def is_readable_video(path: Path) -> bool:
    path = Path(path)
    if not path.exists() or path.stat().st_size <= 0:
        return False
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            return False
        if int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) <= 0:
            return False
        ok, frame = capture.read()
        return bool(ok and frame is not None)
    finally:
        capture.release()


def ffmpeg_proxy_args(source_path: Path, output_path: Path) -> list[str]:
    return [
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source_path),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "30",
        "-g",
        "1",
        "-keyint_min",
        "1",
        "-sc_threshold",
        "0",
        str(output_path),
    ]
