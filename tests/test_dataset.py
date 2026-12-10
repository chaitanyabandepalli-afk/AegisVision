from __future__ import annotations

from pathlib import Path

from PIL import Image

from aegisvision.dataset import (
    find_duplicate_hashes,
    inspect_image,
    resolve_image_path,
    supported_image_files,
)


def test_inspect_valid_png(tmp_path: Path):
    path = tmp_path / "valid.png"
    Image.new("RGB", (16, 12), (255, 0, 0)).save(path, format="PNG")

    result = inspect_image(path)

    assert result["exists"] is True
    assert result["readable"] is True
    assert result["width"] == 16
    assert result["height"] == 12
    assert result["sha256"]


def test_inspect_missing_and_corrupt(tmp_path: Path):
    missing = inspect_image(tmp_path / "missing.png")
    corrupt_path = tmp_path / "corrupt.png"
    corrupt_path.write_bytes(b"not an image")
    corrupt = inspect_image(corrupt_path)

    assert missing["exists"] is False
    assert missing["readable"] is False
    assert corrupt["exists"] is True
    assert corrupt["readable"] is False
    assert corrupt["error"]


def test_duplicate_hash_detection(tmp_path: Path):
    import pandas as pd

    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    Image.new("RGB", (8, 8), (1, 2, 3)).save(first)
    Image.new("RGB", (8, 8), (1, 2, 3)).save(second)

    first_result = inspect_image(first)
    second_result = inspect_image(second)
    frame = pd.DataFrame(
        [
            {"sha256": first_result["sha256"]},
            {"sha256": second_result["sha256"]},
        ]
    )

    assert find_duplicate_hashes(frame) == {first_result["sha256"]}


def test_resolve_image_path_and_supported_files(tmp_path: Path):
    image_path = tmp_path / "nested" / "sample.jpg"
    image_path.parent.mkdir(parents=True)
    Image.new("RGB", (8, 8), (10, 20, 30)).save(image_path, format="JPEG")
    (tmp_path / "notes.txt").write_text("ignore", encoding="utf-8")

    assert resolve_image_path(tmp_path, "nested/sample.jpg") == image_path
    assert resolve_image_path(tmp_path, str(image_path)) == image_path
    assert resolve_image_path(tmp_path, "nested/missing.jpg") is None
    assert resolve_image_path(tmp_path, None) is None

    assert supported_image_files(tmp_path) == [image_path]
    assert supported_image_files(tmp_path / "does_not_exist") == []
