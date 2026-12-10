from hashlib import sha256
from pathlib import Path
import json

import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_ROOT = ROOT / "data" / "external"
MANIFEST_PATH = (
    ROOT / "data" / "manifests" / "phase3_external_dataset_manifest.csv"
)
REPORT_PATH = ROOT / "reports" / "phase3a_external_dataset_audit.csv"

DATASET_NAMES = ["genimage", "community_forensics", "wildfake"]
IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}

MANIFEST_COLUMNS = [
    "image_id",
    "dataset_source",
    "file_path",
    "label",
    "sha256",
    "width",
    "height",
    "format",
    "mode",
    "source_split",
]

REPORT_COLUMNS = [
    "dataset_source",
    "image_entries",
    "readable_images",
    "zero_byte_images",
    "unreadable_images",
    "valid_real_images",
    "valid_fake_images",
    "exact_overlap_with_project",
    "status",
]


def infer_label(path):
    parts = {part.lower().replace("-", "_") for part in path.parts}
    if "nature" in parts or "real" in parts:
        return 0
    if "ai" in parts or "fake" in parts:
        return 1
    return None


def sha256_file(path):
    digest = sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


print("=" * 60)
print("AEGISVISION - PHASE 3 EXTERNAL DATASET AUDIT")
print("=" * 60)

for dataset_name in DATASET_NAMES:
    (EXTERNAL_ROOT / dataset_name).mkdir(parents=True, exist_ok=True)

MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

manifest_records = []
audit_records = []

project_hashes = set()
unified_manifest = ROOT / "data" / "manifests" / "aegisvision_unified_manifest.csv"
if unified_manifest.exists():
    unified = pd.read_csv(unified_manifest)
    project_hashes = set(
        unified.loc[
            unified["sha256"].notna() & (unified["sha256"] != ""),
            "sha256",
        ].unique()
    )

for dataset_name in DATASET_NAMES:
    dataset_root = EXTERNAL_ROOT / dataset_name

    image_paths = sorted(
        path
        for path in dataset_root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    print(f"\n{dataset_name}: {len(image_paths)} image entries")
    readable = 0
    zero_byte = 0
    unreadable = 0
    valid_real = 0
    valid_fake = 0
    overlap = 0

    for path in image_paths:
        relative_path = path.relative_to(ROOT)
        label = infer_label(path.relative_to(dataset_root))

        if not path.is_file():
            unreadable += 1
            continue
        if path.stat().st_size == 0:
            zero_byte += 1
            continue

        try:
            digest = sha256_file(path)
            with Image.open(path) as image:
                width, height = image.size
                image_format = image.format
                image_mode = image.mode
                image.verify()
        except Exception:
            unreadable += 1
            continue

        readable += 1
        if label == 0:
            valid_real += 1
        elif label == 1:
            valid_fake += 1
        if digest in project_hashes:
            overlap += 1

        manifest_records.append(
            {
                "image_id": f"{dataset_name}_{digest[:12]}_{path.stem}",
                "dataset_source": dataset_name,
                "file_path": str(relative_path),
                "label": label,
                "sha256": digest,
                "width": width,
                "height": height,
                "format": image_format,
                "mode": image_mode,
                "source_split": "train" if "train" in path.parts else "val"
                if "val" in path.parts
                else "unknown",
            }
        )

    status = (
        "validated"
        if readable > 0
        else "blocked_no_valid_external_images"
    )
    audit_records.append(
        {
            "dataset_source": dataset_name,
            "image_entries": len(image_paths),
            "readable_images": readable,
            "zero_byte_images": zero_byte,
            "unreadable_images": unreadable,
            "valid_real_images": valid_real,
            "valid_fake_images": valid_fake,
            "exact_overlap_with_project": overlap,
            "status": status,
        }
    )

manifest = pd.DataFrame(manifest_records, columns=MANIFEST_COLUMNS)
audit = pd.DataFrame(audit_records, columns=REPORT_COLUMNS)

manifest.to_csv(MANIFEST_PATH, index=False)
audit.to_csv(REPORT_PATH, index=False)

print("\n========== AUDIT SUMMARY ==========")
print("Manifest rows:", len(manifest))
print("Readable images:", int(audit["readable_images"].sum()))
print("Zero-byte images:", int(audit["zero_byte_images"].sum()))
print("Unreadable images:", int(audit["unreadable_images"].sum()))
print("Project hash overlap:", int(audit["exact_overlap_with_project"].sum()))

print("\nDataset counts:")
print(audit.groupby("dataset_source")[["readable_images", "zero_byte_images", "unreadable_images"]].sum().to_string())

print("\nLabel distribution:")
if manifest.empty:
    print("No validated external labels")
else:
    print(manifest["label"].value_counts(dropna=False).sort_index().to_string())

hashes = manifest["sha256"] if not manifest.empty else pd.Series(dtype=str)
duplicate_hash_count = (
    int(hashes[hashes.duplicated(keep=False)].nunique())
    if not hashes.empty
    else 0
)
print("Exact duplicate hash groups:", duplicate_hash_count)

print("\nManifest saved to:", MANIFEST_PATH)
print("Audit saved to:", REPORT_PATH)
