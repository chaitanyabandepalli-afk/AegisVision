from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

import pandas as pd
from PIL import Image


IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}


def resolve_image_path(project_root: Path, value: object) -> Path | None:
    if value is None or pd.isna(value):
        return None

    path = Path(str(value).strip())
    if not path.is_absolute():
        path = project_root / path

    return path if path.is_file() else None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_image(path: Path) -> dict:
    result = {
        "exists": path.is_file() if path is not None else False,
        "readable": False,
        "width": None,
        "height": None,
        "format": None,
        "mode": None,
        "sha256": None,
        "file_size_bytes": path.stat().st_size if path is not None and path.is_file() else None,
        "error": None,
    }
    if not result["exists"]:
        result["error"] = "missing"
        return result

    try:
        with Image.open(path) as image:
            result["width"], result["height"] = image.size
            result["format"] = image.format
            result["mode"] = image.mode
            image.verify()
        result["readable"] = True
        result["sha256"] = sha256_file(path)
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"

    return result


def supported_image_files(root: Path) -> Iterable[Path]:
    if not root.exists():
        return []
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def find_duplicate_hashes(frame: pd.DataFrame) -> set[str]:
    hashes = frame.loc[
        frame["sha256"].notna() & (frame["sha256"] != ""),
        "sha256",
    ]
    return set(hashes[hashes.duplicated(keep=False)].unique())
