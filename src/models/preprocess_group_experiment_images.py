
from pathlib import Path
import pandas as pd
from PIL import Image, ImageOps
import hashlib

ROOT = Path(__file__).resolve().parents[2]

MANIFEST_PATH = (
    ROOT / "data" / "manifests" /
    "aegisvision_group_experiment_manifest.csv"
)

OUTPUT_DIR = ROOT / "data" / "processed" / "group_experiment_rgb"
OUTPUT_MANIFEST = (
    ROOT / "data" / "manifests" /
    "aegisvision_group_experiment_preprocessed_manifest.csv"
)

REPORT_PATH = (
    ROOT / "reports" /
    "task2j_preprocessing_audit.csv"
)

IMAGE_SIZE = (256, 256)
BACKGROUND = (127, 127, 127)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(MANIFEST_PATH)

df = df[df["experiment_split"].isin(
    ["train", "validation", "test"]
)].copy()

def resolve_path(path):
    p = Path(str(path))
    if p.is_absolute():
        return p
    return ROOT / p

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

records = []
failures = 0

print("Starting controlled preprocessing...")
print("Images requested:", len(df))

for index, row in df.iterrows():

    source_path = resolve_path(row["file_path"])

    output_name = str(row["image_id"]) + ".jpg"
    output_path = OUTPUT_DIR / output_name

    try:
        with Image.open(source_path) as original:

            original_format = original.format
            original_mode = original.mode
            original_size = original.size

            # Apply orientation metadata
            img = ImageOps.exif_transpose(original)

            # Convert transparency/palette modes to RGBA
            if (
                img.mode in ("RGBA", "LA")
                or "transparency" in img.info
            ):
                rgba = img.convert("RGBA")

                background = Image.new(
                    "RGBA",
                    rgba.size,
                    BACKGROUND + (255,)
                )

                img = Image.alpha_composite(
                    background,
                    rgba
                ).convert("RGB")

            else:
                img = img.convert("RGB")

            # Resize and crop consistently to 256x256
            img = ImageOps.fit(
                img,
                IMAGE_SIZE,
                method=Image.Resampling.LANCZOS,
                centering=(0.5, 0.5)
            )

            # Save standardized JPEG
            img.save(
                output_path,
                format="JPEG",
                quality=95,
                subsampling=0
            )

        output_hash = sha256_file(output_path)

        records.append({
            "image_id": row["image_id"],
            "label": int(row["label"]),
            "experiment_split": row["experiment_split"],
            "generator_group": row["generator_group"],
            "original_path": str(source_path),
            "processed_path": str(output_path),
            "original_format": original_format,
            "original_mode": original_mode,
            "original_width": original_size[0],
            "original_height": original_size[1],
            "processed_width": IMAGE_SIZE[0],
            "processed_height": IMAGE_SIZE[1],
            "processed_format": "JPEG",
            "processed_mode": "RGB",
            "processed_sha256": output_hash,
            "processing_status": "success"
        })

    except Exception as e:
        failures += 1

        records.append({
            "image_id": row["image_id"],
            "label": int(row["label"]),
            "experiment_split": row["experiment_split"],
            "generator_group": row["generator_group"],
            "original_path": str(source_path),
            "processed_path": "",
            "processing_status": "failed",
            "error": str(e)
        })

    if len(records) % 500 == 0:
        print("Processed:", len(records), "/", len(df))

audit = pd.DataFrame(records)
audit.to_csv(OUTPUT_MANIFEST, index=False)
audit.to_csv(REPORT_PATH, index=False)

success = audit[
    audit["processing_status"] == "success"
]

print("\n========== TASK 2J SUMMARY ==========")
print("Manifest rows:", len(df))
print("Successful:", len(success))
print("Failures:", failures)

print("\nSplit counts:")
print(success["experiment_split"].value_counts())

print("\nLabel counts:")
print(success["label"].value_counts())

print("\nProcessed image properties:")
print("Unique sizes:", success[
    ["processed_width", "processed_height"]
].drop_duplicates().shape[0])

print("Unique formats:", success["processed_format"].unique())
print("Unique modes:", success["processed_mode"].unique())

print("\nOutput folder:", OUTPUT_DIR)
print("Output manifest:", OUTPUT_MANIFEST)
print("Audit report:", REPORT_PATH)

print("\nTask 2J preprocessing complete.")
