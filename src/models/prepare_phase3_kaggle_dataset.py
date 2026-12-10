from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import pandas as pd
from PIL import Image
import torch
from torchvision import models


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data" / "manifests" / "aegisvision_group_experiment_preprocessed_manifest.csv"
IMAGE_ROOT = ROOT / "data" / "processed" / "group_experiment_rgb"
DEFAULT_OUTPUT = ROOT.parent / "AegisVision_phase3_kaggle_dataset.zip"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_path(value: object) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else ROOT / path


def inspect_manifest(manifest_path: Path) -> tuple[pd.DataFrame, list[tuple[str, Path]]]:
    frame = pd.read_csv(manifest_path)
    required = {
        "image_id",
        "label",
        "experiment_split",
        "generator_group",
        "processed_path",
        "processed_sha256",
        "processing_status",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Manifest is missing required columns: {sorted(missing)}")
    if frame.empty or frame["image_id"].duplicated().any():
        raise ValueError("Manifest must be nonempty and image_id values must be unique.")
    if not frame["processing_status"].eq("success").all():
        raise ValueError("All experiment manifest rows must have successful preprocessing.")
    if not frame["label"].isin([0, 1]).all():
        raise ValueError("Labels must be encoded as 0=real and 1=fake.")
    if not frame["experiment_split"].isin(["train", "validation", "test"]).all():
        raise ValueError("Manifest contains an unsupported split.")
    if frame[["generator_group", "processed_sha256"]].isna().any().any():
        raise ValueError("Generator group and processed SHA256 are required on every row.")
    if frame["processed_sha256"].duplicated().any():
        raise ValueError("Duplicate processed image hashes exist in the manifest.")

    splits = {
        name: frame[frame["experiment_split"] == name]
        for name in ("train", "validation", "test")
    }
    if any(part.empty for part in splits.values()):
        raise ValueError("Train, validation, and test metadata must all be present.")
    for left, right in (
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ):
        left_frame, right_frame = splits[left], splits[right]
        if set(left_frame["generator_group"]) & set(right_frame["generator_group"]):
            raise ValueError(f"Generator group leakage between {left} and {right}.")
        if set(left_frame["processed_sha256"]) & set(right_frame["processed_sha256"]):
            raise ValueError(f"Image hash leakage between {left} and {right}.")

    package_files: list[tuple[str, Path]] = []
    for row in frame[frame["experiment_split"].isin(["train", "validation"])].itertuples():
        source = resolve_path(row.processed_path)
        if not source.is_file():
            raise FileNotFoundError(f"Missing train/validation image: {source}")
        if source.parent.resolve() != IMAGE_ROOT.resolve():
            raise ValueError(f"Image is outside the expected processed dataset: {source}")
        if sha256_file(source) != row.processed_sha256:
            raise ValueError(f"SHA256 mismatch for {source}")
        try:
            with Image.open(source) as image:
                image.verify()
        except Exception as error:
            raise ValueError(f"Unreadable image {source}: {error}") from error
        archive_name = f"data/processed/group_experiment_rgb/{source.name}"
        package_files.append((archive_name, source))

    return frame, package_files


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a minimal Kaggle ZIP with group-split train/validation images."
    )
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate inputs and report expected archive contents without writing the ZIP.",
    )
    args = parser.parse_args()
    manifest_path = args.manifest if args.manifest.is_absolute() else ROOT / args.manifest
    output_path = args.output if args.output.is_absolute() else ROOT / args.output

    frame, package_files = inspect_manifest(manifest_path)
    weights = models.ResNet18_Weights.DEFAULT
    weights_path = Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name
    if not weights_path.is_file():
        raise FileNotFoundError(
            f"Required pretrained ResNet18 weights are missing: {weights_path}"
        )

    relative_manifest = frame.copy()
    if "original_path" in relative_manifest:
        relative_manifest["original_path"] = ""
    relative_paths: list[str] = []
    for row in relative_manifest.itertuples():
        if row.experiment_split in ("train", "validation"):
            relative_paths.append(
                f"data/processed/group_experiment_rgb/{Path(row.processed_path).name}"
            )
        else:
            relative_paths.append("")
    relative_manifest["processed_path"] = relative_paths
    manifest_archive_name = "data/manifests/phase3_kaggle_manifest.csv"

    package_bytes = sum(path.stat().st_size for _, path in package_files)
    package_bytes += weights_path.stat().st_size + manifest_path.stat().st_size
    summary = {
        "rows_by_split": {
            split: int((frame["experiment_split"] == split).sum())
            for split in ("train", "validation", "test")
        },
        "labels_by_split": {
            split: {
                str(int(label)): int(count)
                for label, count in frame[frame["experiment_split"] == split][
                    "label"
                ].value_counts().sort_index().items()
            }
            for split in ("train", "validation", "test")
        },
        "train_validation_images_in_archive": len(package_files),
        "test_images_in_archive": 0,
        "generator_and_hash_leakage": False,
        "pretrained_weights": weights_path.name,
        "approximate_uncompressed_bytes": package_bytes,
    }
    print(json.dumps(summary, indent=2))

    if args.check_only:
        return
    if output_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite an existing archive: {output_path}. "
            "Choose a new --output path."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    package_manifest = relative_manifest.to_csv(index=False).encode("utf-8")
    package_metadata = json.dumps(summary, indent=2).encode("utf-8")
    with zipfile.ZipFile(
        output_path, mode="x", compression=zipfile.ZIP_DEFLATED, compresslevel=1
    ) as archive:
        archive.writestr(manifest_archive_name, package_manifest)
        archive.writestr("data/phase3_dataset_metadata.json", package_metadata)
        archive.write(weights_path, f"pretrained/{weights_path.name}")
        for archive_name, path in package_files:
            archive.write(path, archive_name)
    print(f"Created Kaggle dataset archive: {output_path}")
    print(f"Archive size: {output_path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
