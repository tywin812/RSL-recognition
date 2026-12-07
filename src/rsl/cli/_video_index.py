from pathlib import Path

VIDEO_EXTENSIONS = (".mp4", ".webm", ".mov", ".avi", ".mkv")


def index_videos(root: str | Path) -> dict[str, Path]:
    """Map attachment_id (file stem) -> path for every video below `root`."""
    return {p.stem: p for p in Path(root).rglob("*") if p.suffix.lower() in VIDEO_EXTENSIONS}
